#!/usr/bin/python3
"""Build and check the general-70 public conversation set.

  build_general70.py build --sessions <session file> --data <data dir> --out <set dir>
  build_general70.py check --out <set dir>

The session file is a gzipped JSON-lines file of 210 records (70 conversations, three turns each, in set order).
The data dir holds `manifest.json` (Italian) and `manifest_en.json` (English), each with a `conversation_articles`
map from a conversation id to its Wikipedia page ids. The turns are copied byte for byte, never rebuilt. The set
folder gets `conversations.jsonl` and `SOURCES.md` (one line per article, its revision at 2023-11-01, the
modification notice). Exit 0 ok, 1 a check failed, 2 an input or an environment problem. Standard library only.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PINNED_SESSIONS_SHA = "003b5be131a877ea02776f00558856f47a34e12d916d47739119a0e1195429a4"
USER_AGENT = "build_general70.py"
REV_DATE = "2023-11-01T00:00:00Z"
LEGAL_CODE_URL = "https://creativecommons.org/licenses/by-sa/4.0/legalcode"
EM_DASH = "\u2014"
STORED_REPLY_MARK = "(this engine's own earlier reply"

# Seven blocks of ten: five blocks of 3 en-1k, 3 it-1k, 2 en-8k, 2 it-8k, then two blocks of 5 en-16k and 5 it-16k.
BLOCK_SHORT = [("en", "1k")] * 3 + [("it", "1k")] * 3 + [("en", "8k")] * 2 + [("it", "8k")] * 2
BLOCK_LONG = [("en", "16k")] * 5 + [("it", "16k")] * 5
PLAN = BLOCK_SHORT * 5 + BLOCK_LONG * 2
KEYS = ["id", "lang", "size", "block", "messages", "followups"]


class Fail(Exception):
    """An input or environment problem (exit 2)."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sessions(path):
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def group_conversations(rows):
    """Records grouped by session_id, in file order: [(session_id, {turn_index: record})]."""
    order, by = [], {}
    for r in rows:
        sid = r["session_id"]
        if sid not in by:
            by[sid] = {}
            order.append(sid)
        by[sid][r["turn_index"]] = r
    return [(sid, by[sid]) for sid in order]


def conversation_from_turns(sid, turns, index):
    if sorted(turns) != [0, 1, 2]:
        raise Fail("%s: turns %s, expected 0, 1, 2" % (sid, sorted(turns)))
    t0, t1, t2 = turns[0], turns[1], turns[2]
    m = re.match(r"^(en|it)-(1k|8k|16k)$", t0["category"])
    if not m:
        raise Fail("%s: category %r" % (sid, t0["category"]))
    lang, size = m.group(1), m.group(2)
    source_id = t0["bench_id"]
    if sid != "general-%s-%s-%s" % (lang, size, source_id):
        raise Fail("%s: does not match category %s and conversation id %s" % (sid, t0["category"], source_id))
    msgs = t0["messages"]
    if [x["role"] for x in msgs] != ["system", "user"]:
        raise Fail("%s: turn 0 roles %s" % (sid, [x["role"] for x in msgs]))
    for turn, n in ((t1, 4), (t2, 6)):
        tm = turn["messages"]
        if len(tm) != n or tm[:2] != msgs or tm[-1]["role"] != "user":
            raise Fail("%s: turn %d messages do not extend turn 0" % (sid, turn["turn_index"]))
        for x in tm[2:-1]:
            if x["role"] == "assistant" and not x["content"].startswith(STORED_REPLY_MARK):
                raise Fail("%s: a stored reply in turn %d" % (sid, turn["turn_index"]))
    return {"id": "%s-%s-%s" % (lang, size, source_id), "lang": lang, "size": size, "block": index // 10 + 1,
            "messages": msgs, "followups": [t1["messages"][-1]["content"], t2["messages"][-1]["content"]]}


def check_layout(convs):
    kinds = [(c["lang"], c["size"]) for c in convs]
    if len(convs) != 70:
        raise Fail("%d conversations, expected 70" % len(convs))
    if kinds != PLAN:
        for i, (a, b) in enumerate(zip(kinds, PLAN)):
            if a != b:
                raise Fail("conversation %d is %s-%s, the plan wants %s-%s" % (i + 1, a[0], a[1], b[0], b[1]))
    if len({c["id"] for c in convs}) != len(convs):
        raise Fail("duplicate conversation ids")


def dump_set(convs):
    return "".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in convs)


def default_fetch(url):
    last = None
    wait = 0
    for attempt in range(6):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        wait = 10 * (attempt + 1)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                break
            retry_after = e.headers.get("Retry-After", "") if e.headers else ""
            if retry_after.isdigit():
                wait = max(wait, int(retry_after))
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            last = e
        time.sleep(wait)
    raise Fail("API call failed: %s (%s)" % (url, last))


def cached_fetch(fetch, path):
    """Wrap fetch with a JSON file of replies by url, so an interrupted build resumes where it stopped."""
    cache = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            cache = json.load(f)

    def wrapped(url):
        if url not in cache:
            cache[url] = fetch(url)
            print("fetched %d: %s" % (len(cache), url.split("pageids=")[1].split("&")[0]), file=sys.stderr, flush=True)
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(cache, f)
            os.replace(path + ".tmp", path)
        return cache[url]
    return wrapped


def revision_url(lang, pid):
    q = [("action", "query"), ("prop", "revisions"), ("pageids", pid), ("rvprop", "ids|timestamp"),
         ("rvstart", REV_DATE), ("rvdir", "older"), ("rvlimit", "1"), ("format", "json")]
    return "https://%s.wikipedia.org/w/api.php?%s" % (lang, "&".join("%s=%s" % (k, urllib.parse.quote(v, safe="|:")) for k, v in q))


def lookup_revision(lang, pid, fetch):
    reply = fetch(revision_url(lang, pid))
    page = (reply.get("query") or {}).get("pages", {}).get(str(pid))
    if not page or "missing" in page or not page.get("revisions"):
        raise Fail("%s page %s: no revision at 2023-11-01 in the API reply" % (lang, pid))
    return page["title"].replace(EM_DASH, " - "), page["revisions"][0]["revid"]


NOTICE_TEXT = """## Modification notice

The texts are adapted from Wikipedia article text. The changes, all made before the set was stored, are:

- each article is cut to an excerpt, at a token boundary of the model's tokenizer, so most are partial;
- carriage returns are removed;
- whitespace inside each line is collapsed to single spaces;
- every remaining line break becomes a paragraph break (one blank line), and empty lines are dropped;
- every em dash is written as " - ";
- no other change is made to the article text.

The excerpts are then placed in conversations: a system prompt ("answer only from the text"), a first user message
that holds the excerpts and a task (summarize in three sentences), and two follow-up questions. Those prompts were
written for this set and are released under the same licence. The files store the first turn and the two follow-up
questions of each conversation; the assistant replies between them are not stored: the benchmark fills them with the
engine's own replies when it runs.

## Quotation limit

Every text in the set is Wikipedia article text redistributed under CC BY-SA 4.0 with the attribution above, this
modification notice and the licence file. Quotations inside the articles are reproduced as Wikipedia publishes them.
The Wikimedia Terms of Use exclude content contributed under "fair use", and this set makes no separate check of the
quotations it contains.
"""


def sources_text(digest, by_lang, counts):
    out = ["# Sources of the general-70 set", "",
           "Set file `conversations.jsonl`, sha256: `%s`" % digest, "",
           "%d conversations, %d turns, %d articles (%s)." % (counts["conversations"], counts["turns"], counts["articles"],
                                                          ", ".join("%d %s" % (len(by_lang[l]), l) for l in ("it", "en") if l in by_lang)), "",
           "## Licence", "",
           "The text is from Wikipedia (c) Wikipedia contributors, taken from the `wikimedia/wikipedia` dataset on the Hugging",
           "Face Hub (configs `20231101.it` and `20231101.en`), and is licensed under CC BY-SA 4.0:",
           "<%s>. The full legal code is in `LICENSE` in this folder." % LEGAL_CODE_URL,
           "ShareAlike applies to this set, an adapted work, and not to the MIT-licensed code beside it.", "",
           NOTICE_TEXT,
           "## Articles", "",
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


def cmd_build(args, fetch, pause):
    if not os.path.isfile(args.sessions):
        raise Fail("no session file at %s" % args.sessions)
    got = sha256_file(args.sessions)
    if got != args.expect_sha:
        raise Fail("session file sha256 is %s, expected %s" % (got, args.expect_sha))
    groups = group_conversations(read_sessions(args.sessions))
    convs = [conversation_from_turns(sid, turns, i) for i, (sid, turns) in enumerate(groups)]
    if not args.allow_small:
        check_layout(convs)
    elif len({c["id"] for c in convs}) != len(convs):
        raise Fail("duplicate conversation ids")
    body = dump_set(convs)
    if EM_DASH in body:
        raise Fail("an em dash is in the set text")
    # articles of the conversations used, per language
    articles = {}
    for lang, name in (("it", "manifest.json"), ("en", "manifest_en.json")):
        path = os.path.join(args.data, name)
        if not os.path.isfile(path):
            raise Fail("no manifest at %s" % path)
        with open(path, encoding="utf-8") as f:
            ca = json.load(f)["conversation_articles"]
        for c in convs:
            if c["lang"] != lang:
                continue
            source_id = c["id"].split("-", 2)[2]
            if source_id not in ca:
                raise Fail("%s: no entry in %s conversation_articles" % (c["id"], name))
            for pid in ca[source_id]:
                articles.setdefault(lang, {})[str(pid)] = None
    by_lang = {}
    first = True
    for lang in ("it", "en"):
        for pid in sorted(articles.get(lang, {}), key=int):
            if not first and pause:
                time.sleep(pause)
            first = False
            by_lang.setdefault(lang, {})[pid] = lookup_revision(lang, pid, fetch)
    os.makedirs(args.out, exist_ok=True)
    set_path = os.path.join(args.out, "conversations.jsonl")
    with open(set_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    digest = sha256_file(set_path)
    counts = {"conversations": len(convs), "turns": 3 * len(convs), "articles": sum(len(v) for v in by_lang.values())}
    with open(os.path.join(args.out, "SOURCES.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(sources_text(digest, by_lang, counts))
    print("conversations.jsonl sha256 %s" % digest)
    print("conversations %d, turns %d, articles %d (%s)" % (counts["conversations"], counts["turns"], counts["articles"],
                                                            ", ".join("%d %s" % (len(v), l) for l, v in sorted(by_lang.items()))))
    return 0


def cmd_check(args):
    set_path = os.path.join(args.out, "conversations.jsonl")
    src_path = os.path.join(args.out, "SOURCES.md")
    problems = []
    for p in (set_path, src_path, os.path.join(args.out, "LICENSE")):
        if not os.path.isfile(p):
            problems.append("missing %s" % p)
    if problems:
        for p in problems:
            print("FAIL: " + p, file=sys.stderr)
        return 1
    with open(src_path, encoding="utf-8") as f:
        src = f.read()
    m = re.search(r"sha256: `([0-9a-f]{64})`", src)
    digest = sha256_file(set_path)
    if not m:
        problems.append("SOURCES.md has no set digest")
    elif m.group(1) != digest:
        problems.append("conversations.jsonl sha256 is %s, SOURCES.md says %s" % (digest, m.group(1)))
    with open(set_path, encoding="utf-8") as f:
        text = f.read()
    if EM_DASH in text or EM_DASH in src:
        problems.append("an em dash in the set or SOURCES.md")
    try:
        convs = [json.loads(l) for l in text.splitlines() if l.strip()]
        for c in convs:
            if list(c.keys()) != KEYS or len(c["followups"]) != 2 or [x["role"] for x in c["messages"]] != ["system", "user"]:
                raise Fail("bad record %s" % c.get("id"))
        if not args.allow_small:
            check_layout(convs)
        want = {(c["lang"]) for c in convs}
        n_lines = len(re.findall(r"^- https://(?:en|it)\.wikipedia\.org/\?curid=\d+ - ", src, re.M))
        if n_lines == 0 or not want:
            problems.append("no article lines in SOURCES.md")
    except (Fail, ValueError, KeyError) as e:
        problems.append(str(e))
    for p in problems:
        print("FAIL: " + p, file=sys.stderr)
    if problems:
        return 1
    print("ok: %d conversations, sha256 %s" % (len(convs), digest))
    return 0


def main(argv=None, fetch=None, pause=1.0):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--sessions", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--expect-sha", default=PINNED_SESSIONS_SHA)
    b.add_argument("--allow-small", action="store_true", help="skip the 70-conversation layout check (tests)")
    b.add_argument("--cache", help="JSON file of API replies, written as they arrive, so a stopped build resumes")
    c =sub.add_parser("check")
    c.add_argument("--out", required=True)
    c.add_argument("--allow-small", action="store_true", help="skip the 70-conversation layout check (tests)")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            f = fetch or default_fetch
            if args.cache:
                f = cached_fetch(f, args.cache)
            return cmd_build(args, f, pause)
        return cmd_check(args)
    except Fail as e:
        print("error: %s" % e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
