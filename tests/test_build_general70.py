#!/usr/bin/python3
"""Tests of scripts/bench-sets/build_general70.py against tiny fixtures and a fake API. No network."""
import gzip
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "tests", "fixtures", "general70")
spec = importlib.util.spec_from_file_location("build_general70", os.path.join(ROOT, "scripts", "bench-sets", "build_general70.py"))
bg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bg)

SELF = "(this engine's own earlier reply)"


def write_gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class FakeApi:
    """fetch(url) -> dict, answering from the canned reply file; records every call."""

    def __init__(self):
        with open(os.path.join(FIX, "api_replies.json"), encoding="utf-8") as f:
            self.replies = json.load(f)
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        m = re.match(r"https://(en|it)\.wikipedia\.org/w/api\.php\?", url)
        assert m, url
        pid = re.search(r"pageids=([^&]*)", url).group(1)
        key = m.group(1) + ":" + pid
        if key in self.replies:
            return self.replies[key]
        # a synthetic page (the 70-entry test): any id resolves
        return {"query": {"pages": {pid: {"pageid": int(pid), "title": "Page " + pid, "revisions": [{"revid": 7}]}}}}


def run(argv, fetch):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = bg.main(argv, fetch=fetch, pause=0)
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="g70test")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.sessions = os.path.join(self.tmp, "sessions.jsonl.gz")
        with open(os.path.join(FIX, "sessions.jsonl"), encoding="utf-8") as f:
            self.fix_rows = [json.loads(l) for l in f]
        write_gz(self.sessions, self.fix_rows)
        self.data = FIX
        self.out = os.path.join(self.tmp, "out")

    def build(self, fetch=None, sessions=None, expect=None, extra=()):
        sessions = sessions or self.sessions
        res = run(["build", "--sessions", sessions, "--data", self.data, "--out", self.out,
                   "--expect-sha", expect or sha(sessions), "--allow-small"] + list(extra), fetch or FakeApi())
        self.add_license()
        return res

    def add_license(self):
        if os.path.isdir(self.out):
            with open(os.path.join(self.out, "LICENSE"), "w") as f:
                f.write("legal code stand-in\n")


class SmallSet(Base):
    def test_copies_turns_verbatim(self):
        code, out, err = self.build()
        self.assertEqual(code, 0, err)
        with open(os.path.join(self.out, "conversations.jsonl"), encoding="utf-8") as f:
            got = [json.loads(l) for l in f]
        self.assertEqual(len(got), 3)
        by_sid = {}
        for r in self.fix_rows:
            by_sid.setdefault(r["session_id"], {})[r["turn_index"]] = r["messages"]
        for conv in got:
            t = by_sid["general-%s-%s-%s" % (conv["lang"], conv["size"], conv["id"].split("-", 2)[2])]
            self.assertEqual(conv["messages"], t[0])
            self.assertEqual(conv["followups"], [t[1][-1]["content"], t[2][-1]["content"]])
            self.assertEqual([m["role"] for m in conv["messages"]], ["system", "user"])
        ids = [c["id"] for c in got]
        self.assertEqual(ids, ["en-1k-1k-00", "it-1k-1k-00", "en-16k-16k-00"])
        it = got[1]
        self.assertIn("città è già così", it["messages"][1]["content"])

    def test_refuses_wrong_session_hash(self):
        code, out, err = self.build(expect="0" * 64)
        self.assertEqual(code, 2)
        self.assertFalse(os.path.exists(os.path.join(self.out, "conversations.jsonl")))

    def test_sources_lists_every_article(self):
        api = FakeApi()
        code, out, err = self.build(fetch=api)
        self.assertEqual(code, 0, err)
        with open(os.path.join(self.out, "SOURCES.md"), encoding="utf-8") as f:
            text = f.read()
        digest = sha(os.path.join(self.out, "conversations.jsonl"))
        self.assertIn(digest, text)
        self.assertIn(digest, out)
        for lang, pid, title, rev in (("en", "101", "Alpha Town", 1001), ("en", "202", "Beta Lake", 2002), ("en", "203", "Gamma Ridge", 2003),
                                      ("it", "301", "Città già così", 3001)):
            lines = [l for l in text.splitlines() if "https://%s.wikipedia.org/?curid=%s" % (lang, pid) in l]
            self.assertEqual(len(lines), 1, (lang, pid))
            self.assertIn(title, lines[0])
            self.assertIn(str(rev), lines[0])
        self.assertNotIn("curid=999", text)  # articles of conversations not in the set
        self.assertNotIn("curid=302", text)
        self.assertEqual(len(re.findall(r"\?curid=", text)), 4)
        for word in ("carriage returns", "whitespace", "paragraph break", "em dash", "CC BY-SA 4.0", "quotation"):
            self.assertIn(word, text)
        self.assertNotRegex(text, r"coaching|\[mac ")
        self.assertNotIn("\u2014", text)
        # one page id per API call, with the revision window the spec names
        self.assertEqual(len(api.urls), 4)
        for u in api.urls:
            pid = re.search(r"pageids=([^&]*)", u).group(1)
            self.assertRegex(pid, r"^\d+$")
            self.assertIn("rvstart=2023-11-01T00:00:00Z", u)
            self.assertIn("rvdir=older", u)
            self.assertIn("rvlimit=1", u)

    def test_check_detects_edit(self):
        self.assertEqual(self.build()[0], 0)
        code, out, err = run(["check", "--out", self.out, "--allow-small"], None)
        self.assertEqual(code, 0, err)
        p = os.path.join(self.out, "conversations.jsonl")
        with open(p, "rb") as f:
            b = bytearray(f.read())
        b[10] = ord("X") if b[10] != ord("X") else ord("Y")
        with open(p, "wb") as f:
            f.write(bytes(b))
        code, out, err = run(["check", "--out", self.out, "--allow-small"], None)
        self.assertEqual(code, 1)

    def test_em_dash_in_a_turn_stops_the_build(self):
        rows = json.loads(json.dumps(self.fix_rows))
        rows[0]["messages"][1]["content"] += " a \u2014 b"
        p = os.path.join(self.tmp, "dash.jsonl.gz")
        write_gz(p, rows)
        code, out, err = self.build(sessions=p)
        self.assertEqual(code, 2)


class FullPlan(Base):
    def synthetic(self):
        rows, counters = [], {}
        pages = {"en": 1000, "it": 5000}
        ca = {"en": {}, "it": {}}

        def conv(lang, size):
            n = counters.get((lang, size), 0)
            counters[(lang, size)] = n + 1
            cid = "%s-%02d" % (size, n)
            sid = "general-%s-%s-%s" % (lang, size, cid)
            base = [{"role": "system", "content": "sys " + sid}, {"role": "user", "content": "text " + sid}]
            t1 = base + [{"role": "assistant", "content": SELF}, {"role": "user", "content": "f1 " + sid}]
            t2 = t1 + [{"role": "assistant", "content": SELF}, {"role": "user", "content": "f2 " + sid}]
            for i, m in enumerate((base, t1, t2)):
                rows.append({"bench_id": cid, "category": lang + "-" + size, "messages": m, "prompt_tokens_target": 1,
                             "session_id": sid, "turn_index": i})
            pages[lang] += 1
            ca[lang][cid] = [str(pages[lang])]
        for block in range(7):
            if block < 5:
                plan = [("en", "1k")] * 3 + [("it", "1k")] * 3 + [("en", "8k")] * 2 + [("it", "8k")] * 2
            else:
                plan = [("en", "16k")] * 5 + [("it", "16k")] * 5
            for lang, size in plan:
                conv(lang, size)
        return rows, ca

    def test_order_and_ids(self):
        rows, ca = self.synthetic()
        self.assertEqual(len(rows), 210)
        self.sessions = os.path.join(self.tmp, "s70.jsonl.gz")
        write_gz(self.sessions, rows)
        self.data = os.path.join(self.tmp, "data")
        os.makedirs(self.data)
        for name, lang in (("manifest.json", "it"), ("manifest_en.json", "en")):
            with open(os.path.join(self.data, name), "w") as f:
                json.dump({"conversation_articles": ca[lang], "articles": {}}, f)
        code, out, err = run(["build", "--sessions", self.sessions, "--data", self.data, "--out", self.out,
                              "--expect-sha", sha(self.sessions)], FakeApi())
        self.assertEqual(code, 0, err)
        self.add_license()
        with open(os.path.join(self.out, "conversations.jsonl"), encoding="utf-8") as f:
            got = [json.loads(l) for l in f]
        self.assertEqual(len(got), 70)
        self.assertEqual(len({c["id"] for c in got}), 70)
        for b in range(1, 8):
            blk = [c for c in got if c["block"] == b]
            self.assertEqual(len(blk), 10)
            kinds = [(c["lang"], c["size"]) for c in blk]
            if b <= 5:
                self.assertEqual(kinds, [("en", "1k")] * 3 + [("it", "1k")] * 3 + [("en", "8k")] * 2 + [("it", "8k")] * 2)
            else:
                self.assertEqual(kinds, [("en", "16k")] * 5 + [("it", "16k")] * 5)
        self.assertEqual([c["block"] for c in got], sorted(c["block"] for c in got))
        self.assertEqual(got[0]["id"], "en-1k-1k-00")
        self.assertEqual(got[-1]["id"], "it-16k-16k-09")
        self.assertEqual(run(["check", "--out", self.out], None)[0], 0)

    def test_wrong_order_is_refused(self):
        rows, ca = self.synthetic()
        # swap the first two conversations' kinds by moving an Italian conversation first
        first_it = next(i for i, r in enumerate(rows) if r["category"] == "it-1k")
        moved = rows[first_it:first_it + 3]
        rows = moved + rows[:first_it] + rows[first_it + 3:]
        self.sessions = os.path.join(self.tmp, "bad.jsonl.gz")
        write_gz(self.sessions, rows)
        self.data = os.path.join(self.tmp, "data")
        os.makedirs(self.data)
        for name, lang in (("manifest.json", "it"), ("manifest_en.json", "en")):
            with open(os.path.join(self.data, name), "w") as f:
                json.dump({"conversation_articles": ca[lang], "articles": {}}, f)
        code, out, err = run(["build", "--sessions", self.sessions, "--data", self.data, "--out", self.out,
                              "--expect-sha", sha(self.sessions)], FakeApi())
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
