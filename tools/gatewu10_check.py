#!/usr/bin/env python3
"""Laptop structure check for the drafter runtime gate's block-2 warm-up change.

The laptop compiles nothing (no zig build, no zig test), so the M4 build and its filtered unit tests (names holding
`runtimeGate`) are the real judge. This catches what a text read and `zig ast-check` can:
  - only src/generate.zig, src/drafter.zig and README.md differ from the base (git diff against the base commit when it
    is reachable, else against the worktree's root commit), and nothing is untracked outside them;
  - src/generate.zig still reads SPEC_GATE_WARMUP and keeps the 0.50 per-draft line, the DFlash and yield gates'
    constants as the base has them;
  - at least one test whose name holds `runtimeGate` was added or changed in src/generate.zig or src/drafter.zig;
  - the changed lines hold no em dash, no lab row id (the word mac and an id in square brackets) and no data set name
    (`general-<n>-self`);
  - `zig ast-check` passes on src/generate.zig and src/drafter.zig (Zig from --zig, $ZIG, .zig-toolchain/zig, a sibling
    worktree's .zig-toolchain/zig, then PATH; the M4 uses Zig 0.17). With no Zig found the ast-check is reported as not
    run and does not fail the check unless --require-zig is given.
Run from the Lesto worktree root: python3 tools/gatewu10_check.py [--zig PATH] [--require-zig]. Exit 0 on pass, 1 on a
failed check.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

BASE_COMMIT = "47a94474"
ALLOWED = {"src/generate.zig", "src/drafter.zig", "README.md"}
SELF = "tools/gatewu10_check.py"
KEEP = [
    ('src/generate.zig', 'readEnvUsize("SPEC_GATE_WARMUP"', "reads SPEC_GATE_WARMUP"),
    ('src/generate.zig', "pub const RUNTIME_GATE_MIN_PER_DRAFT_RATE: f32 = 0.50;", "keeps the 0.50 per-draft line"),
    ('src/generate.zig', "pub const DFLASH_GATE_WARMUP: u64 = 8;", "keeps the DFlash gate warm-up"),
    ('src/generate.zig', "pub const YIELD_GATE_WARMUP: u64 = 8;", "keeps the PLD yield gate warm-up"),
]
TEST_RE = re.compile(r'^\+\s*test\s+"[^"]*runtimeGate[^"]*"')


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.returncode, r.stdout


def find_zig(arg):
    for c in [arg, os.environ.get("ZIG"), ".zig-toolchain/zig"]:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    sib = sorted(glob.glob(str(Path.cwd().parent / "*" / ".zig-toolchain" / "zig")))
    if sib:
        return sib[0]
    return shutil.which("zig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", help="path to Zig 0.17")
    ap.add_argument("--require-zig", action="store_true", help="fail when no Zig is found for the ast-check")
    a = ap.parse_args()
    if not Path("build.zig").is_file() or not Path("src/generate.zig").is_file():
        print("FAIL run from the Lesto worktree root (no build.zig or src/generate.zig)")
        return 1
    fails = []
    rc, _ = git("rev-parse", "--is-inside-work-tree")
    if rc != 0:
        print("FAIL not a git worktree: the diff against the base cannot be read")
        return 1
    if git("cat-file", "-e", BASE_COMMIT + "^{commit}")[0] == 0:
        ref, note = BASE_COMMIT, f"diffed against the base {BASE_COMMIT}"
    else:
        _, roots = git("rev-list", "--max-parents=0", "HEAD")
        ref = roots.split()[0] if roots.split() else "HEAD"
        note = f"base commit not in this repository: diffed against the root commit {ref[:8]}"
    _, d = git("diff", "--name-only", ref)
    _, u = git("ls-files", "--others", "--exclude-standard")
    changed = sorted(set(d.split()) | set(u.split()))
    for f in changed:
        if f not in ALLOWED and f != SELF:
            fails.append(f"{f}: changed or added, outside the allowed files {sorted(ALLOWED)}")
    for path, text, why in KEEP:
        if text not in Path(path).read_text():
            fails.append(f"{path}: no longer {why} (`{text}`)")
    _, diff = git("diff", "-U0", ref, "--", *sorted(ALLOWED))
    added = [ln for ln in diff.split("\n") if ln.startswith("+") and not ln.startswith("+++")]
    if not any(TEST_RE.match(ln) for ln in added):
        fails.append("no test whose name holds `runtimeGate` was added or changed (the M4 build filters on it)")
    for ln in added:
        if chr(0x2014) in ln:
            fails.append(f"a changed line holds an em dash: {ln[:120]}")
        if re.search(r"\[mac [^\]]*\]", ln):
            fails.append(f"a changed line holds a lab row id: {ln[:120]}")
        if re.search(r"general-\d+-self", ln):
            fails.append(f"a changed line holds a data set name: {ln[:120]}")
    zig = find_zig(a.zig)
    zig_note = f"zig {zig}"
    if zig is None:
        zig_note = "zig ast-check NOT RUN (no Zig found)"
        if a.require_zig:
            fails.append("no Zig found for ast-check (pass --zig or set ZIG)")
    else:
        for p in ("src/generate.zig", "src/drafter.zig"):
            r = subprocess.run([zig, "ast-check", p], capture_output=True, text=True)
            if r.returncode != 0:
                fails.append(f"{p}: zig ast-check failed: {(r.stderr or r.stdout).strip()[:600]}")
    for f in fails:
        print("FAIL", f)
    print(f"{len(fails)} failed; changed {changed}; {note}; {zig_note}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
