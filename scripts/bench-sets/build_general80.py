#!/usr/bin/python3
"""Build and check the general-80 public conversation set (bench.py method 4's paired serving units).

  build_general80.py build --data <data dir> --out <set dir> [--general70 <general-70 dir>] [--cache <file>]
  build_general80.py check --out <set dir>

The data dir is not in this repository (`check` does not need it): six conversation files (1k, 8k and 16k, English and
Italian, each pinned by sha256) and the two manifests `manifest.json` (Italian) and `manifest_en.json` (English), each
with a `conversation_articles` map from a conversation id to its Wikipedia page ids. The set takes the first 15 1k,
10 8k and 15 16k conversations of each language in file order: general-70's 70 conversations (the first 15, 10 and 10)
and the 11th to 15th 16k conversation of each language. Each one is the file's system prompt and first turn, and its
second and third turns as follow-ups, copied unchanged; the build refuses unless every general-70 conversation comes
out identical to the published general-70 file (pinned by sha256), so the text and its cleaning are general-70's.

The file lists the conversations in serving order, each with its `unit` (docs/benchmark.md, Method 4): three 16k units
then one mixed unit, ten times (40 units). Mixed unit j holds the next 3 1k then the next 2 8k conversations of its
language (English when j is even), 16k unit k conversation k // 2 of its language (English when k is even). The set
folder gets `conversations.jsonl`, `SOURCES.md` (every article with its revision at 2023-11-01, the modification
notice of general-70) and `LICENSE` (general-70's, byte for byte). `check` refuses a folder whose three files differ from
the built ones (OUTPUT_PINS) or whose records leave the plan. Exit 0 ok, 1 a check failed, 2 an input or an
environment problem. Standard library only.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("build_general70", os.path.join(HERE, "build_general70.py"))
g70 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g70)

Fail = g70.Fail
EM_DASH = g70.EM_DASH
sha256_file = g70.sha256_file

DATA_FILES = {("en", "1k"): "conversations_1k_en.jsonl", ("it", "1k"): "conversations_1k.jsonl",
              ("en", "8k"): "conversations_8k_en.jsonl", ("it", "8k"): "conversations_8k.jsonl",
              ("en", "16k"): "conversations_16k_en.jsonl", ("it", "16k"): "conversations_16k.jsonl"}
# sha256 of each input, as general-70 was built from them (2026-12-16)
PINS = {"conversations_1k_en.jsonl": "3c338d53b8f8353a5dc9d275fa7ab12229596f5a1c953e440e31ee13b74d7ecc",
        "conversations_1k.jsonl": "885e93740efde67752ca21778921747d0f99c2e2f7ebd78b231951d6622f2687",
        "conversations_8k_en.jsonl": "98d37abbdbe98b1f922ab21df6bf2af53fa033463642cce00777788c11b56aab",
        "conversations_8k.jsonl": "14e80ce50776ca29f71de11adc014cfefe7382655ce04f393eb85af8b4403cfa",
        "conversations_16k_en.jsonl": "f3600ca59c07af6d85e4e61dfaf213b4d07624e035700dadbc3c9377964be9d9",
        "conversations_16k.jsonl": "5a19d2b73ad461cb8ec8de42b23aee7493141c33a510596aabfc2fa16f6150f8",
        "manifest.json": "93619ff237c5d0a260b19a9b026f0b91764ed699b2c65a232fcba51f7db5dbc8",
        "manifest_en.json": "ef2996600cec3f7c83ab42f9b3bd51fd185f8aeac7aeac9264f47633cd11b656",
        "general-70": "82edd95dd87a6bf99c8b20f07118169c34f83d8d3bfa6538d16ef5c3116aa791"}
PER_LANG = {"1k": 15, "8k": 10, "16k": 15}
PER_LANG_70 = {"1k": 15, "8k": 10, "16k": 10}
PROMPT_TOKENS_16K = 15001  # each 16k conversation's turn-1 prompt, as the data file records it
UNIT_COUNT = 40
MIXED_SHAPE = (("1k", 3), ("8k", 2))
KEYS = ["id", "lang", "size", "unit", "messages", "followups"]
# sha256 of the built folder's files (scripts/bench-sets/general-80, 2026-12-16); bench.py's GENERAL_80_SHA256 is the first
OUTPUT_FILES = ("conversations.jsonl", "SOURCES.md", "LICENSE")
OUTPUT_PINS = {"conversations.jsonl": "4a6aae163cd82404ca833fabd8314ecb4b9e081767430d7dee33b9fca9eef4a1",
               "SOURCES.md": "416084981e1c59fdb3fd8cd58b33ec5d02a853c3131b670f902679d521dacb76",
               "LICENSE": "28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5"}


def unit_kind(g):
    """(kind, index within its kind) of global unit g: three 16k units, then one mixed unit, ten times."""
    return ("mixed", g // 4) if g % 4 == 3 else ("16k", 3 * (g // 4) + g % 4)


def plan():
    """[(global unit, lang, size, index of the conversation within its language and size)], in serving order."""
    out, nxt = [], {}
    for g in range(UNIT_COUNT):
        kind, index = unit_kind(g)
        lang = "en" if index % 2 == 0 else "it"
        for size, n in (MIXED_SHAPE if kind == "mixed" else (("16k", 1),)):
            for _ in range(n):
                i = nxt.get((lang, size), 0)
                nxt[(lang, size)] = i + 1
                out.append((g, lang, size, i))
    return out


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def conversation(row, lang, size, unit):
    turns = row.get("turns")
    if not isinstance(turns, list) or len(turns) != 3 or not all(isinstance(t, str) and t for t in turns):
        raise Fail("%s %s %s: not three turns" % (lang, size, row.get("id")))
    if not isinstance(row.get("system"), str) or not row["system"]:
        raise Fail("%s %s %s: no system prompt" % (lang, size, row.get("id")))
    if size == "16k" and row.get("prompt_tokens") != PROMPT_TOKENS_16K:
        raise Fail("%s 16k %s: prompt_tokens %r, the set wants %d" % (lang, row.get("id"), row.get("prompt_tokens"), PROMPT_TOKENS_16K))
    # messages keep general-70's key order (content, role), so its conversations come out byte-identical
    return {"id": "%s-%s-%s" % (lang, size, row["id"]), "lang": lang, "size": size, "unit": unit,
            "messages": [{"content": row["system"], "role": "system"}, {"content": turns[0], "role": "user"}],
            "followups": [turns[1], turns[2]]}


def dump_set(convs):
    return "".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in convs)


def plan_id(lang, size, i):
    """The id of the i-th conversation (0-based, file order) of one language and size: the data rows are `<size>-NN`."""
    return "%s-%s-%s-%02d" % (lang, size, size, i)


def nonempty_str(x):
    return isinstance(x, str) and x != ""


def check_layout(convs):
    """Every record, in file order, is the plan's: its id, lang, size and integer unit, the six keys in order, a system and a
    user message and two follow-ups, all non-empty strings, and no em dash in any of them."""
    want = plan()
    if len(convs) != len(want):
        raise Fail("%d conversations, the plan has %d" % (len(convs), len(want)))
    for n, (c, (g, lang, size, i)) in enumerate(zip(convs, want)):
        exp = (plan_id(lang, size, i), lang, size, g)
        if not isinstance(c, dict) or list(c.keys()) != KEYS:
            raise Fail("conversation %d: not a record with the keys %s" % (n + 1, ", ".join(KEYS)))
        if type(c["unit"]) is not int or (c["id"], c["lang"], c["size"], c["unit"]) != exp:
            raise Fail("conversation %d is %r, the plan wants %s" % (n + 1, (c["id"], c["lang"], c["size"], c["unit"]), exp))
        msgs, fol = c["messages"], c["followups"]
        if not isinstance(msgs, list) or len(msgs) != 2 or not all(isinstance(m, dict) and list(m) == ["content", "role"] for m in msgs) \
                or [m["role"] for m in msgs] != ["system", "user"] or not all(nonempty_str(m["content"]) for m in msgs):
            raise Fail("%s: messages are not a system and a user message with text" % c["id"])
        if not isinstance(fol, list) or len(fol) != 2 or not all(nonempty_str(x) for x in fol):
            raise Fail("%s: followups are not two questions" % c["id"])
        if any(EM_DASH in s for s in [m["content"] for m in msgs] + fol):
            raise Fail("%s: an em dash in its text" % c["id"])


def check_against_general70(convs, set70):
    """Every general-70 conversation equals the general-80 one with its id (block and unit aside), and general-80 adds only
    the 11th to 15th 16k conversation of each language."""
    by_id = {c["id"]: c for c in convs}
    old = read_jsonl(set70)
    if len(old) != 70:
        raise Fail("general-70 holds %d conversations, not 70" % len(old))
    for c in old:
        n = by_id.get(c["id"])
        if n is None:
            raise Fail("general-70's %s is not in general-80" % c["id"])
        for k in ("lang", "size", "messages", "followups"):
            if n[k] != c[k]:
                raise Fail("%s: %s differs from general-70" % (c["id"], k))
        # byte-level too: the same json text for the shared fields
        if json.dumps(n["messages"], ensure_ascii=False) != json.dumps(c["messages"], ensure_ascii=False):
            raise Fail("%s: messages differ from general-70 in key order" % c["id"])
    added = sorted(set(by_id) - {c["id"] for c in old})
    new =[c for c in convs if c["id"] in added]
    if len(new) != 10 or any(c["size"] != "16k" for c in new):
        raise Fail("general-80 adds %d conversations (%s), not 10 16k ones" % (len(new), ", ".join(added)))
    return new


def articles_of(convs, data, pins):
    articles = {}
    for lang, name in (("it", "manifest.json"), ("en", "manifest_en.json")):
        path = os.path.join(data, name)
        if not os.path.isfile(path):
            raise Fail("no manifest at %s" % path)
        if sha256_file(path) != pins[name]:
            raise Fail("%s sha256 is %s, expected %s" % (name, sha256_file(path), pins[name]))
        with open(path, encoding="utf-8") as f:
            ca = json.load(f)["conversation_articles"]
        for c in convs:
            if c["lang"] != lang:
                continue
            source_id = c["id"].split("-", 2)[2]
            if source_id not in ca or not ca[source_id]:
                raise Fail("%s: no entry in %s conversation_articles" % (c["id"], name))
            articles.setdefault(c["id"], [])
            for pid in ca[source_id]:
                articles[c["id"]].append((lang, str(pid)))
    return articles


def sources_text(digest, by_lang, counts, added):
    head = ["# Sources of the general-80 set", "",
            "Set file `conversations.jsonl`, sha256: `%s`" % digest, "",
            "%d conversations, %d turns, %d articles (%s)." % (counts["conversations"], counts["turns"], counts["articles"],
                                                           ", ".join("%d %s" % (len(by_lang[l]), l) for l in ("it", "en") if l in by_lang)), "",
            "general-80 is general-70 (`../general-70/`) with ten more 16k conversations, the 11th to 15th of each language,",
            "taken from the same files, the same dump and the same cleaning; general-70's conversations are unchanged.", "",
            "## Licence", "",
            "The text is from Wikipedia (c) Wikipedia contributors, taken from the `wikimedia/wikipedia` dataset on the Hugging",
            "Face Hub (configs `20231101.it` and `20231101.en`), and is licensed under CC BY-SA 4.0:",
            "<%s>. The full legal code is in `LICENSE` in this folder." % g70.LEGAL_CODE_URL,
            "ShareAlike applies to this set, an adapted work, and not to the MIT-licensed code beside it.", "",
            g70.NOTICE_TEXT,
            "## Conversations added to general-70", "",
            "The ten conversations general-80 adds, with their articles (each also listed below):", ""]
    for cid, arts in added:
        head.append("- `%s`: %s" % (cid, ", ".join("%s curid %s" % (lang, pid) for lang, pid in arts)))
    out = head + ["", "## Articles", "",
                  "One line per article: the page, its title, and its revision id at 2023-11-01 (the dump's date), read from the",
                  "MediaWiki API.", ""]
    for lang in ("it", "en"):
        if lang not in by_lang:
            continue
        out += ["### %s.wikipedia.org" % lang, ""]
        for pid in sorted(by_lang[lang], key=int):
            title, rev = by_lang[lang][pid]
            out.append("- https://%s.wikipedia.org/?curid=%s - %s - revision %s" % (lang, pid, title, rev))
        out.append("")
    return "\n".join(out)


def build_convs(data, pins):
    rows = {}
    for key, name in DATA_FILES.items():
        path = os.path.join(data, name)
        if not os.path.isfile(path):
            raise Fail("no data file at %s" % path)
        got = sha256_file(path)
        if got != pins[name]:
            raise Fail("%s sha256 is %s, expected %s" % (name, got, pins[name]))
        rows[key] = read_jsonl(path)
        if len(rows[key]) < PER_LANG[key[1]]:
            raise Fail("%s holds %d conversations, the set needs %d" % (name, len(rows[key]), PER_LANG[key[1]]))
    convs = []
    for g, lang, size, i in plan():
        row = rows[(lang, size)][i]
        if row.get("id") != "%s-%02d" % (size, i):
            raise Fail("%s row %d has id %r, not %s-%02d" % (DATA_FILES[(lang, size)], i + 1, row.get("id"), size, i))
        convs.append(conversation(row, lang, size, g))
    return convs


def cmd_build(args, fetch, pause, pins):
    set70_dir = args.general70
    set70 = os.path.join(set70_dir, "conversations.jsonl")
    lic70 = os.path.join(set70_dir, "LICENSE")
    for p in (set70, lic70):
        if not os.path.isfile(p):
            raise Fail("no general-70 file at %s" % p)
    if sha256_file(set70) != pins["general-70"]:
        raise Fail("general-70 sha256 is %s, expected %s" % (sha256_file(set70), pins["general-70"]))
    convs = build_convs(args.data, pins)
    check_layout(convs)
    new = check_against_general70(convs, set70)
    body = dump_set(convs)
    if EM_DASH in body:
        raise Fail("an em dash is in the set text")
    arts = articles_of(convs, args.data, pins)
    pages = {}
    for cid in sorted(arts):
        for lang, pid in arts[cid]:
            pages.setdefault(lang, set()).add(pid)
    by_lang, first = {}, True
    for lang in ("it", "en"):
        for pid in sorted(pages.get(lang, ()), key=int):
            if not first and pause:
                time.sleep(pause)
            first = False
            by_lang.setdefault(lang, {})[pid] = g70.lookup_revision(lang, pid, fetch)
    # every check runs before the first write, so a refused build leaves the folder as it was
    data = body.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    counts = {"conversations": len(convs), "turns": 3 * len(convs), "articles": sum(len(v) for v in by_lang.values())}
    added = [(c["id"], arts[c["id"]]) for c in new]
    text = sources_text(digest, by_lang, counts, added)
    if EM_DASH in text:
        raise Fail("an em dash is in SOURCES.md")
    with open(lic70, "rb") as f:
        lic = f.read()
    os.makedirs(args.out, exist_ok=True)
    for name, content in (("conversations.jsonl", data), ("LICENSE", lic), ("SOURCES.md", text.encode("utf-8"))):
        path = os.path.join(args.out, name)
        with open(path + ".tmp", "wb") as f:
            f.write(content)
        os.replace(path + ".tmp", path)
    print("conversations.jsonl sha256 %s" % digest)
    print("conversations %d, turns %d, articles %d (%s); added %s" % (
        counts["conversations"], counts["turns"], counts["articles"],
        ", ".join("%d %s" % (len(v), l) for l, v in sorted(by_lang.items())), ", ".join(c for c, _ in added)))
    return 0


def cmd_check(args, out_pins):
    """The folder's three files are the built ones (each pinned by sha256), SOURCES.md names the set's digest, and every
    record is the plan's. Exit 1 with a FAIL line per problem found (the first layout problem only: the pins already refuse
    any edit)."""
    problems = []
    for name in OUTPUT_FILES:
        path = os.path.join(args.out, name)
        if not os.path.isfile(path):
            problems.append("missing %s" % path)
        elif sha256_file(path) != out_pins[name]:
            problems.append("%s sha256 is %s, the built set's is %s" % (name, sha256_file(path), out_pins[name]))
    convs = []
    set_path, src_path = os.path.join(args.out, "conversations.jsonl"), os.path.join(args.out, "SOURCES.md")
    # each file present is read on its own, so one file's problem never hides another's
    if os.path.isfile(src_path):
        try:
            with open(src_path, encoding="utf-8") as f:
                src = f.read()
            if os.path.isfile(set_path) and "sha256: `%s`" % sha256_file(set_path) not in src:
                problems.append("SOURCES.md does not name conversations.jsonl's sha256")
            if EM_DASH in src:
                problems.append("an em dash in SOURCES.md")
        except ValueError as e:  # UnicodeDecodeError
            problems.append("SOURCES.md: %s" % e)
    if os.path.isfile(set_path):
        try:
            with open(set_path, encoding="utf-8") as f:
                convs = [json.loads(l) for l in f.read().splitlines() if l.strip()]
            check_layout(convs)
        except (Fail, ValueError, KeyError, TypeError, AttributeError) as e:  # UnicodeDecodeError is a ValueError
            problems.append(str(e))
    for p in problems:
        print("FAIL: " + p, file=sys.stderr)
    if problems:
        return 1
    print("ok: %d conversations, sha256 %s" % (len(convs), out_pins["conversations.jsonl"]))
    return 0


def main(argv=None, fetch=None, pause=1.0, pins=None, out_pins=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--general70", default=os.path.join(HERE, "general-70"), help="the general-70 set folder")
    b.add_argument("--cache", help="JSON file of API replies, written as they arrive, so a stopped build resumes")
    c = sub.add_parser("check")
    c.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            f = fetch or g70.default_fetch
            if args.cache:
                f = g70.cached_fetch(f, args.cache)
            return cmd_build(args, f, pause, pins or PINS)
        return cmd_check(args, out_pins or OUTPUT_PINS)
    except (Fail, OSError) as e:  # an unreadable input, cache or output folder is an environment problem
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
