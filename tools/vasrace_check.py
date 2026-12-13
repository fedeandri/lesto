#!/usr/bin/env python3
"""Laptop structure check for the verify attention pass 1 race (a second-version race).

The laptop has no Metal compiler and runs no zig build, so nothing here compiles a kernel; the M4 build and its Bf16Tally
identity test ("vasrace identity") are the real judge. This catches what a text read and `zig ast-check` can:
  - src/verify_attn_race.zig is the race base's byte for byte outside the body of `verifyAttnPass1Race` (so the hook's
    signature and doc comment are unchanged), and the signature appears exactly once;
  - when the body differs from the base's, the contestant's kernel file src/verify_attn_race_kernel.zig exists;
  - every other file under src/ is the race base's (one digest over their paths and contents), and, where git can see
    it, no file outside the two allowed ones differs from the race base or is untracked;
  - the hook body and the kernel file's Zig code (Metal text in `\\\\` lines left out) call nothing forbidden: no eval or
    synchronization, no host read of an array, no environment, file, process or thread access, no C import, no write to
    the race seams, no recursion into the verify attention entry points, and imports only std, mlx.zig,
    verify_attn_rows.zig and verify_attn_race_kernel.zig;
  - braces, parentheses and brackets balance in each block of Metal text in the kernel file;
  - the two allowed files hold no em dash and no lab row id (the word mac and an id inside square brackets);
  - `zig ast-check` passes on every allowed .zig file present (Zig from --zig, $ZIG, .zig-toolchain/zig, a sibling
    worktree's .zig-toolchain/zig, then PATH; the M4 uses Zig 0.17).
Run from the Lesto worktree root: python3 tools/vasrace_check.py [--zig PATH]. Exit 0 on pass, 1 on a failed check.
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

HOOK = Path("src/verify_attn_race.zig")
KERNEL = Path("src/verify_attn_race_kernel.zig")
ALLOWED = {str(HOOK), str(KERNEL)}
SIG = "pub fn verifyAttnPass1Race(in: *const vr.Pass1In, out: *vr.Pass1Out) !bool"

# The race base: its commit (git diff reference when reachable), the hook file's sha256 with the body replaced by
# "{BODY}", the base body's sha256, and one digest over every other file under src/ (sorted "path\0sha256\n" lines).
BASE_COMMIT = "a87cc9976c3f5b135eeb3ea67a2abb991a3fd7ae"
BASE_SHELL_SHA = "41ee70380a47f82ba7dfe9f7babad8086cda3b8ce574887aa1538fa732be1a88"
BASE_BODY_SHA = "71d8887e556cf69eb25afa09a27a33d858c915b95ab8ff038aa66dc0cb7af230"
BASE_SRC_DIGEST = "630624cd46840fd6ae696855d5d17cf36e5008fa6f8bc3628b497f94ba6cec6e"

FORBIDDEN = [
    (r"getenv", "reads the environment"),
    (r"std\.(process|fs|posix|Thread|os)\b", "process, file, OS or thread access"),
    (r"@cImport|@cInclude", "a C import"),
    (r"\bmlx_(eval|async_eval|array_eval|synchronize)\b", "an eval or a synchronization"),
    (r"\bmlx_array_item_|\bmlx_array_data_", "a host read of an array"),
    (r"\b(race_override|race_taken|race_declined|devc_override)\b", "touches a race or routing seam"),
    (r"\bvr\.(sdpa|run|runPass1|runPass2|plan)\s*\(", "re-enters the verify attention entry points"),
    (r"\bxfm\b|transformer\.zig", "reaches into transformer.zig"),
]
IMPORTS_OK = {"std", "mlx.zig", "verify_attn_rows.zig", "verify_attn_race_kernel.zig"}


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


def body_span(text):
    """(start, end) of the hook body: from the `{` after the signature to its matching `}` inclusive, or None."""
    i = text.find(SIG)
    if i < 0:
        return None
    src = strip_zig(text)
    b = src.find("{", i + len(SIG))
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
    ap.add_argument("--print-base", action="store_true", help="print this tree's base constants and exit")
    a = ap.parse_args()
    if not Path("build.zig").is_file() or not HOOK.is_file():
        print(f"FAIL run from the Lesto worktree root (no build.zig or {HOOK})")
        return 1
    hook = HOOK.read_text()
    span = body_span(hook)
    if a.print_base:
        if span is None:
            print("no hook body")
            return 1
        print("BASE_SHELL_SHA =", sha((hook[: span[0]] + "{BODY}" + hook[span[1]:]).encode()))
        print("BASE_BODY_SHA =", sha(hook[span[0]: span[1]].encode()))
        print("BASE_SRC_DIGEST =", src_digest())
        return 0

    fails = []
    if hook.count(SIG) != 1:
        fails.append(f"{HOOK}: the signature `{SIG}` appears {hook.count(SIG)} times, not once")
    body = ""
    if span is None:
        fails.append(f"{HOOK}: no body found for verifyAttnPass1Race")
    else:
        body = hook[span[0]: span[1]]
        shell = hook[: span[0]] + "{BODY}" + hook[span[1]:]
        if sha(shell.encode()) != BASE_SHELL_SHA:
            fails.append(f"{HOOK}: changed outside the body of verifyAttnPass1Race (only the body may change)")
    changed_body = span is not None and sha(body.encode()) != BASE_BODY_SHA
    if changed_body and not KERNEL.is_file():
        fails.append(f"{KERNEL}: missing (the hook body changed, so the new kernel goes in this file)")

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
            if f not in ALLOWED and f != "tools/vasrace_check.py":
                fails.append(f"{f}: changed or added, outside the allowed files {sorted(ALLOWED)}")

    code = strip_zig(body)
    kernel_text = KERNEL.read_text() if KERNEL.is_file() else ""
    sources = [(f"{HOOK} (hook body)", code)]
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
            for m in re.finditer(pat, text):
                fails.append(f"{where}: `{m.group(0)}` {why}")
    for where, raw in [(f"{HOOK} (hook body)", body), (str(KERNEL), kernel_text)]:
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
    if zig is None:
        fails.append("no Zig found for ast-check (pass --zig or set ZIG)")
    else:
        for p in (HOOK, KERNEL):
            if p.is_file():
                r = subprocess.run([zig, "ast-check", str(p)], capture_output=True, text=True)
                if r.returncode != 0:
                    fails.append(f"{p}: zig ast-check failed: {(r.stderr or r.stdout).strip()[:600]}")

    for f in fails:
        print("FAIL", f)
    mode = "contestant (hook body changed)" if changed_body else "race base (hook body unchanged)"
    print(f"{len(fails)} failed; {mode}; {git_note}; zig {zig}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
