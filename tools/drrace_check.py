#!/usr/bin/env python3
"""Laptop structure check for the MoE down race (the race hook src/moe_downred_race.zig).

The laptop has no Metal compiler and runs no zig build, so nothing here compiles a kernel; the M4 build and its Bf16Tally
identity test ("drrace identity") are the real judge. This catches what a text read and `zig ast-check` can:
  - src/moe_downred_race.zig is the race base's byte for byte outside the bodies of `downredRowsRace` and `ideasUsed` (so
    the signatures and doc comments are unchanged), and each signature appears exactly once;
  - the body of `ideasUsed` is one of the eight literal forms
    `{ return .{ .union_rows = <true|false>, .split_slots = <true|false>, .wide_loads = <true|false> }; }` (whitespace aside);
  - when either body differs from the base's, the contestant's kernel file src/moe_downred_race_kernel.zig exists, and its
    first line is exactly `//! IDEAS USED: union_rows=<yes|no> split_slots=<yes|no> wide_loads=<yes|no>`, matching `ideasUsed`;
  - every other file under src/ is the race base's (one digest over their paths and contents), and, where git can see
    it, no file outside the allowed ones differs from the race base or is untracked;
  - the hook bodies and the kernel file's Zig code (Metal text in `\\\\` lines left out) call nothing forbidden: no eval or
    synchronization, no host read of an array, no environment, file, process or thread access, no C import, no write to
    the race seams, no recursion into the MoE entry points, and imports only std, mlx.zig, moe_affine4.zig and
    moe_downred_race_kernel.zig;
  - braces, parentheses and brackets balance in each block of Metal text in the kernel file;
  - the two allowed files hold no em dash and no lab row id (the word mac and an id inside square brackets);
  - `zig ast-check` passes on every allowed .zig file present (Zig from --zig, $ZIG, .zig-toolchain/zig, a sibling
    worktree's .zig-toolchain/zig, then PATH; the M4 uses Zig 0.17). With no Zig found the ast-check is reported as not
    run and does not fail the check unless --require-zig is given.
Run from the Lesto worktree root: python3 tools/drrace_check.py [--zig PATH] [--require-zig]. Exit 0 on pass, 1 on a failed
check.
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HOOK = Path("src/moe_downred_race.zig")
KERNEL = Path("src/moe_downred_race_kernel.zig")
ALLOWED = {str(HOOK), str(KERNEL)}
SIG_RACE = "pub fn downredRowsRace(in: *const ma.DownredRowsIn, ideas: ma.DownRaceIdeas) !?mlx.mlx_array"
SIG_IDEAS = "pub fn ideasUsed() ma.DownRaceIdeas"
IDEAS_RE = re.compile(
    r"\{return\.\{\.union_rows=(true|false),\.split_slots=(true|false),\.wide_loads=(true|false)\};\}"
)
LINE_RE = re.compile(r"//! IDEAS USED: union_rows=(yes|no) split_slots=(yes|no) wide_loads=(yes|no)")

# The race base: its commit (git diff reference when reachable), the hook file's sha256 with both bodies replaced by
# "{RACE}" and "{IDEAS}", the base bodies' sha256, and one digest over every other file under src/ (sorted
# "path\0sha256\n" lines).
BASE_COMMIT = "701ec0a83857cdb83111826850f22b1dbe10be17"
BASE_SHELL_SHA = "bcb573e6a97c510bc1b2e813f151857891c300edb6477d7dfc6cca6f4b8117e0"
BASE_RACE_SHA = "667f3ac9911dc29928ae6a570fd0033d43f30e20705bf1c69c70a15a887efdfd"
BASE_IDEAS_SHA = "e8e1a5ea843c6479c75fd0dbffecefae561cd83d496b43dfa414c73a0dff0ecc"
BASE_SRC_DIGEST = "0a4d06fc9bba1b27de578a87158dc55bd5e57d1826ddff17b557c6be78b032ec"

FORBIDDEN = [
    (r"getenv", "reads the environment"),
    (r"std\.(process|fs|posix|Thread|os)\b", "process, file, OS or thread access"),
    (r"@cImport|@cInclude", "a C import"),
    (r"\bmlx_(eval|async_eval|array_eval|synchronize)\b", "an eval or a synchronization"),
    (r"\bmlx_array_item_|\bmlx_array_data_", "a host read of an array"),
    (r"\b(drrace_override|drrace_ideas|drrace_taken|drrace_declined|race_override|race_ideas|race_taken|race_declined|gateup_rows_swap_override)\b", "touches a race or routing seam"),
    (r"\bma\.override\b", "touches the MoE kernels' switch"),
    (r"\bma\.(downredRowsRun|gateupRowsRun|decodeRowsAct|decodeAct|decode)\s*\(", "re-enters the MoE entry points"),
    (r"\bxfm\b|transformer\.zig", "reaches into transformer.zig"),
]
IMPORTS_OK = {"std", "mlx.zig", "moe_affine4.zig", "moe_downred_race_kernel.zig"}


def strip_zig(text):
    """Zig code with comments, the insides of string and char literals and `\\\\` multiline-string lines blanked to
    spaces: every offset still points at the same character of the original."""
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("\\\\"):
            out.append(" " * len(line))
            continue
        res, i, n = [], 0, len(line)
        while i < n:
            c = line[i]
            if line.startswith("//", i):
                res.append(" " * (n - i))
                break
            if c == '"' or c == "'":
                j = i + 1
                while j < n and line[j] != c:
                    j += 2 if line[j] == "\\" else 1
                if j >= n:  # unterminated on this line: blank the rest
                    res.append(c + " " * (n - i - 1))
                    break
                res.append(c + " " * (j - i - 1) + line[j])
                i = j + 1
                continue
            res.append(c)
            i += 1
        out.append("".join(res))
    return "\n".join(out)


def body_span(text, sig):
    """(start, end) of the body after `sig`: from the `{` after the signature to its matching `}` inclusive, or None."""
    i = text.find(sig)
    if i < 0:
        return None
    src = strip_zig(text)
    b = src.find("{", i + len(sig))
    if b < 0:
        return None
    depth = 0
    for j in range(b, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return b, j + 1
    return None


def sha(b):
    return hashlib.sha256(b).hexdigest()


def shell_of(hook, rs, ids):
    """The hook file with both bodies replaced by placeholders (the bodies do not overlap)."""
    spans = sorted([(rs, "{RACE}"), (ids, "{IDEAS}")])
    out, last = [], 0
    for (a, b), tag in spans:
        out.append(hook[last:a])
        out.append(tag)
        last = b
    out.append(hook[last:])
    return "".join(out)


def src_digest():
    lines = []
    for p in sorted(Path("src").rglob("*")):
        if p.is_file() and str(p) not in ALLOWED:
            lines.append(f"{p}\0{sha(p.read_bytes())}\n")
    return sha("".join(lines).encode())


def find_zig(arg):
    for c in [arg, os.environ.get("ZIG"), ".zig-toolchain/zig"]:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    sib = sorted(glob.glob(str(Path.cwd().parent / "*" / ".zig-toolchain" / "zig")))
    if sib:
        return sib[0]
    return shutil.which("zig")


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.returncode, r.stdout


def balance(text, where, fails):
    for o, c in ("{}", "()", "[]"):
        if text.count(o) != text.count(c):
            fails.append(f"{where}: {text.count(o)} '{o}' against {text.count(c)} '{c}'")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zig", help="path to Zig 0.17")
    ap.add_argument("--require-zig", action="store_true", help="fail when no Zig is found for the ast-check")
    ap.add_argument("--print-base", action="store_true", help="print this tree's base constants and exit")
    a = ap.parse_args()
    if not Path("build.zig").is_file() or not HOOK.is_file():
        print(f"FAIL run from the Lesto worktree root (no build.zig or {HOOK})")
        return 1
    hook = HOOK.read_text()
    rs = body_span(hook, SIG_RACE)
    ids = body_span(hook, SIG_IDEAS)
    if a.print_base:
        if rs is None or ids is None:
            print("no hook bodies")
            return 1
        print("BASE_SHELL_SHA =", sha(shell_of(hook, rs, ids).encode()))
        print("BASE_RACE_SHA =", sha(hook[rs[0]: rs[1]].encode()))
        print("BASE_IDEAS_SHA =", sha(hook[ids[0]: ids[1]].encode()))
        print("BASE_SRC_DIGEST =", src_digest())
        return 0

    fails = []
    for sig in (SIG_RACE, SIG_IDEAS):
        if hook.count(sig) != 1:
            fails.append(f"{HOOK}: the signature `{sig}` appears {hook.count(sig)} times, not once")
    race_body = ideas_body = ""
    if rs is None or ids is None:
        fails.append(f"{HOOK}: no body found for downredRowsRace or ideasUsed")
    else:
        race_body = hook[rs[0]: rs[1]]
        ideas_body = hook[ids[0]: ids[1]]
        if sha(shell_of(hook, rs, ids).encode()) != BASE_SHELL_SHA:
            fails.append(f"{HOOK}: changed outside the bodies of downredRowsRace and ideasUsed (only the bodies may change)")
    changed = rs is not None and ids is not None and (
        sha(race_body.encode()) != BASE_RACE_SHA or sha(ideas_body.encode()) != BASE_IDEAS_SHA
    )

    # ideasUsed: one of the eight literal forms; the kernel file's first line says the same
    used = None
    m = IDEAS_RE.fullmatch(re.sub(r"\s+", "", strip_zig(ideas_body))) if ideas_body else None
    if ideas_body and m is None:
        fails.append(f"{HOOK}: the body of ideasUsed is not one literal "
                     "`return .{ .union_rows = <true|false>, .split_slots = <true|false>, .wide_loads = <true|false> };`")
    elif m is not None:
        used = tuple(v == "true" for v in m.groups())
    if changed and not KERNEL.is_file():
        fails.append(f"{KERNEL}: missing (a hook body changed, so the new kernel goes in this file)")
    kernel_text = KERNEL.read_text() if KERNEL.is_file() else ""
    if kernel_text:
        first = kernel_text.split("\n", 1)[0]
        lm = LINE_RE.fullmatch(first)
        if lm is None:
            fails.append(f"{KERNEL}: the first line is not exactly "
                         "`//! IDEAS USED: union_rows=<yes|no> split_slots=<yes|no> wide_loads=<yes|no>`")
        elif used is not None and tuple(v == "yes" for v in lm.groups()) != used:
            fails.append(f"{KERNEL}: the IDEAS USED line does not match the body of ideasUsed")
    if used is not None:
        names = ("union_rows", "split_slots", "wide_loads")
        print("ideas used: " + " ".join(f"{n}={'yes' if u else 'no'}" for n, u in zip(names, used)))

    got = src_digest()
    if got != BASE_SRC_DIGEST:
        fails.append(f"src/: a file other than {HOOK} and {KERNEL} differs from the race base (digest {got[:12]})")

    rc, _ = git("rev-parse", "--is-inside-work-tree")
    git_note = "git not available"
    if rc == 0:
        rc_b, _ = git("cat-file", "-e", BASE_COMMIT + "^{commit}")
        if rc_b == 0:
            ref = BASE_COMMIT
            git_note = f"diffed against the race base {BASE_COMMIT[:8]}"
        else:
            # a history-free worktree: its root commit is the race base's snapshot
            _, roots = git("rev-list", "--max-parents=0", "HEAD")
            ref = roots.split()[0] if roots.split() else "HEAD"
            git_note = f"race base commit not in this repository: diffed against the root commit {ref[:8]}"
        _, d = git("diff", "--name-only", ref)
        _, u = git("ls-files", "--others", "--exclude-standard")
        for f in sorted(set(d.split()) | set(u.split())):
            # this checker is committed after the base commit it names, so it is the one file that differs from it
            # a coder's own cache folder is never committed by its skill, so it is not a change
            if f.startswith(".codex-code-cache/"):
                continue
            if f not in ALLOWED and f != "tools/drrace_check.py":
                fails.append(f"{f}: changed or added, outside the allowed files {sorted(ALLOWED)}")

    sources = [(f"{HOOK} (hook bodies)", strip_zig(race_body) + "\n" + strip_zig(ideas_body))]
    if kernel_text:
        sources.append((str(KERNEL), strip_zig(kernel_text)))
        block = []
        blocks = []
        for line in kernel_text.split("\n") + [""]:
            s = line.lstrip()
            if s.startswith("\\\\"):
                block.append(s[2:])
            elif block:
                blocks.append("\n".join(block))
                block = []
        for i, b in enumerate(blocks):
            no_c = re.sub(r"//[^\n]*", "", re.sub(r"/\*.*?\*/", "", b, flags=re.S))
            balance(no_c, f"{KERNEL} Metal text block {i + 1}", fails)
    for where, text in sources:
        for pat, why in FORBIDDEN:
            for mm in re.finditer(pat, text):
                fails.append(f"{where}: `{mm.group(0)}` {why}")
    for where, raw in [(f"{HOOK} (hook bodies)", race_body + ideas_body), (str(KERNEL), kernel_text)]:
        for imp in re.findall(r'@import\(\s*"([^"]*)"\s*\)', raw):
            if imp not in IMPORTS_OK:
                fails.append(f"{where}: imports {imp!r} (allowed: {sorted(IMPORTS_OK)})")
    for p in (HOOK, KERNEL):
        if p.is_file():
            t = p.read_text()
            if chr(0x2014) in t:
                fails.append(f"{p}: holds an em dash")
            if re.search(r"\[mac [^\]]*\]", t):
                fails.append(f"{p}: holds a lab row id")

    zig = find_zig(a.zig)
    zig_note = f"zig {zig}"
    if zig is None:
        zig_note = "zig ast-check NOT RUN (no Zig found)"
        if a.require_zig:
            fails.append("no Zig found for ast-check (pass --zig or set ZIG)")
    else:
        for p in (HOOK, KERNEL):
            if p.is_file():
                r = subprocess.run([zig, "ast-check", str(p)], capture_output=True, text=True)
                if r.returncode != 0:
                    fails.append(f"{p}: zig ast-check failed: {(r.stderr or r.stdout).strip()[:600]}")

    for f in fails:
        print("FAIL", f)
    mode = "contestant (a hook body changed)" if changed else "race base (hook bodies unchanged)"
    print(f"{len(fails)} failed; {mode}; {git_note}; {zig_note}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
