#!/usr/bin/env python3
"""Check the migration without starting a server or using the process environment."""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
GUARD = "src/old_env_names.zig"
OLD = re.compile(r"mlx[-_]?serve|\[m\]lx-serve|(?<![-\w])mlx serve\b", re.I)
UPSTREAM = {
    "CLAUDE.md": ("Derived from",),
    "README.md": ("Lesto starts from", "- Text only,", "| mlx-serve ", "In that comparison", "Lesto builds on"),
    "docs/changes-from-mlx-serve.md": ("# Changes from", "Lesto starts from", "- **The base"),
    "docs/benchmark.md": ("The same set measures the other Mac engines",),
}
NEW_ONLY = {"TIMING_TESTS"}  # Lesto names that never had an old spelling
HARNESS = {"BINARY", "MODEL_ROOTS", "TEST_EXTRA_ARGS", "TEST_MODEL"}
REMOVED = {
    "ADD_RMSNORM_FUSED", "ATTN_GATE_FUSED", "DECODE_ATTN_QUANT", "DECODE_ATTN_QUANT_NVFP4_FROM",
    "DECODE_ATTN_QUANT_REQUANT", "DFLASH_COPY", "DFLASH_ROWS", "FUSED_QKV", "HC_PREFILL",
    "MOE_BANK_VIEWS", "QSA_HISTORY_SHARE", "SKIP_MEM_PREFLIGHT", "VISION_CHUNKED",
}


def files():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    )
    for name in paths.decode().split("\0"):
        path = ROOT / name
        if not name or path.is_symlink() or not path.is_file():
            continue
        if name.startswith(("docs/_inbox/", "docs/_specs/", "changelog/")):
            continue
        data = path.read_bytes()
        if b"\0" not in data:
            yield name, data.decode(errors="replace")


def without_exceptions(path, line):
    """Remove only the permitted references, not other names on the same line."""
    if path == "CHANGELOG.md" and line.startswith("- **Breaking change:**"):
        if "Eleven environment switches" in line:
            for suffix in REMOVED:
                line = line.replace("`MLX_SERVE_" + suffix + "`", "")
        if "environment variables are now" in line:
            for old in ("MLX_SERVE_*", "~/.mlx-serve", "mlx-serve-<port>.log", "mlx_serve:*", "mlx-serve"):
                line = line.replace(f"`{old}`", "")
    if path == "README.md":
        if line.startswith("**Updating?**"):
            line = line.replace("mv ~/.mlx-serve ~/.lesto", "").replace("or mlx-serve on", "")
        line = line.replace("docs/changes-from-mlx-serve.md", "")
        line = line.replace("the mlx-serve release it is based on", "")
    if path in ("LICENSE", "NOTICE") or any(marker in line for marker in UPSTREAM.get(path, ())):
        line = re.sub(r"(?<![\w.])mlx-serve(?![-\w])", "", line)  # upstream credit or comparison
    if path in ("scripts/bench-config.json", "tests/fixtures/general70/missing-checkpoint.json"):
        line = re.sub(r'(?<![\w.])mlx-serve(?= |"|-26\.|-macos-)', "", line)  # comparison engine
    if path == "tests/test_bench_general.py":
        line = re.sub(r"\bMLX_SERVE_(STDOUT|BOTH)\b", "", line)
        line = re.sub(r"(?<![\w.])mlx-serve(?= |:|-26\.|-macos-)", "", line)  # upstream version probes
    if path in ("tests/api/contract.py", "tests/api/test_contract_offline.py"):
        line = line.replace("[m]lx-serve serve", "")  # detect a separate upstream process
    if path in ("src/version.zig", "docs/benchmark.md", "scripts/bench.py",
                "tests/test_bench_general.py", "tests/test_bench_units.py",
                "tests/test_release_bench_contract.py", "tests/test_quality.py"):
        line = re.sub(r"\(base mlx-serve (?:26\.10\.3|<base>)\)", "", line)
    if path in ("tests/test_first_token_early.sh", "tests/test_format_matrix.sh"):
        # Third-party checkpoint IDs, not names of our server.
        line = re.sub(r"ddalcu/Qwen3\.8-27B-MLX-Serve-(?:4bit|iQ-MLX-3\.8bpw)", "", line)
    return line


def source_switches(text):
    # A complete Zig string literal also covers keys passed through helpers,
    # fields and switch expressions. Skip quoted source embedded in tests,
    # diagnostics, and names used only to set up a test environment.
    for line in text.splitlines():
        if line.lstrip().startswith(("//", r"\\")) or re.search(r"\b(?:setenv|unsetenv|cur\.at)\(", line):
            continue
        yield from re.findall(r'(?<!\\)"LESTO_([A-Z0-9_]+)"', line.split("//", 1)[0])


class OldNames(unittest.TestCase):
    def test_no_old_names(self):
        bad = []
        for path, text in files():
            if path in (GUARD, "tests/test_old_names.py"):
                continue
            if path == "CHANGELOG.md":
                text = re.split(r"^## \d", text, maxsplit=1, flags=re.M)[0]
            if not OLD.search(text):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if OLD.search(line) and OLD.search(without_exceptions(path, line)):
                    bad.append(f"{path}:{number}: {line.strip()[:160]}")
        self.assertFalse(bad, "\n" + "\n".join(bad))

    def table(self, name):
        guard = (ROOT / GUARD).read_text()
        entries = guard.split(f"const {name} = ", 1)[1].split("};", 1)[0]
        names = re.findall(r'"([A-Z0-9_]+)"', entries)
        self.assertEqual(len(names), len(set(names)), f"duplicate in {name}")
        return set(names)

    def test_startup_tables(self):
        reads = set()
        for path, text in files():
            if path.startswith("src/") and path != GUARD:
                reads.update(source_switches(text))
        renamed = self.table("renamed")
        self.assertLessEqual(NEW_ONLY, reads)
        self.assertTrue(reads.isdisjoint(HARNESS))
        self.assertSetEqual(renamed, (reads - NEW_ONLY) | HARNESS)
        self.assertSetEqual(self.table("removed"), REMOVED)
        self.assertTrue(renamed.isdisjoint(REMOVED))

    def test_documented_and_tested_switches(self):
        switches = (self.table("renamed") - HARNESS) | NEW_ONLY
        constants = {
            "scripts/bench.py": {"VERSION_PREFIX"},
            "tests/test_bench_general.py": {"NAMED", "UNNAMED", "TAGGED"},
        }
        for path, text in files():
            if path in ("README.md", "src/main.zig") or path.startswith(("tests/", "scripts/", "docs/")):
                used = set(re.findall(r"\bLESTO_([A-Z0-9_]+)", text))
                if path.startswith("tests/"):
                    used -= HARNESS
                unknown = used - switches - constants.get(path, set())
                self.assertFalse(unknown, f"{path}: unknown LESTO_ switches: {sorted(unknown)}")


if __name__ == "__main__":
    unittest.main()
