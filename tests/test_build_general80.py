#!/usr/bin/python3
"""Tests of scripts/bench-sets/build_general80.py against synthetic data and a fake API; no network, no lab files.
Run: python3 tests/test_build_general80.py"""
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("build_general80", os.path.join(ROOT, "scripts", "bench-sets", "build_general80.py"))
b80 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b80)
_spec = importlib.util.spec_from_file_location("bench", os.path.join(ROOT, "scripts", "bench.py"))
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)

SYSTEM = {"en": "Answer in English, only from the text.", "it": "Rispondi in italiano, solo dal testo."}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class FakeApi:
    """fetch(url) -> dict: any page id resolves; records every call."""

    def __init__(self):
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        m = re.match(r"https://(en|it)\.wikipedia\.org/w/api\.php\?", url)
        assert m, url
        pid = re.search(r"pageids=([^&]*)", url).group(1)
        return {"query": {"pages": {pid: {"pageid": int(pid), "title": "Page %s %s" % (m.group(1), pid), "revisions": [{"revid": 7}]}}}}


def run(argv, fetch=None, pins=None, out_pins=None):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = b80.main(argv, fetch=fetch or FakeApi(), pause=0, pins=pins, out_pins=out_pins)
    return code, out.getvalue(), err.getvalue()


class Synthetic(unittest.TestCase):
    """Six 20-conversation data files, two manifests and a general-70 folder built from the first 15, 10 and 10 of each."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="g80test")
        self.data = os.path.join(self.tmp, "data")
        self.g70 = os.path.join(self.tmp, "general-70")
        self.out = os.path.join(self.tmp, "general-80")
        os.makedirs(self.data)
        os.makedirs(self.g70)
        self.rows = {}
        ca = {"en": {}, "it": {}}
        pid = 100
        for (lang, size), name in b80.DATA_FILES.items():
            rows = []
            for i in range(20):
                cid = "%s-%02d" % (size, i)
                rows.append({"id": cid, "length": size, "prompt_tokens": 15001 if size == "16k" else 1001,
                             "system": SYSTEM[lang], "target_tokens": 1,
                             "turns": ["%s %s text %d\n\nSummarize it." % (lang, size, i), "Why? %d" % i, "What else? %d" % i]})
                ca[lang][cid] = [str(pid), str(pid + 1)]
                pid += 2
            self.rows[(lang, size)] = rows
            self.write_rows(name, rows)
        for name, lang in (("manifest.json", "it"), ("manifest_en.json", "en")):
            with open(os.path.join(self.data, name), "w") as f:
                json.dump({"conversation_articles": ca[lang], "articles": {}}, f)
        self.ca = ca
        # general-70 in its own format (block, not unit), its 70 conversations in its own order
        g70 = []
        for lang, size in b80.DATA_FILES:
            for r in self.rows[(lang, size)][:b80.PER_LANG_70[size]]:
                g70.append({"id": "%s-%s-%s" % (lang, size, r["id"]), "lang": lang, "size": size, "block": 1,
                            "messages": [{"content": r["system"], "role": "system"}, {"content": r["turns"][0], "role": "user"}],
                            "followups": r["turns"][1:3]})
        with open(os.path.join(self.g70, "conversations.jsonl"), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in g70))
        with open(os.path.join(self.g70, "LICENSE"), "w") as f:
            f.write("Attribution-ShareAlike 4.0 International (test copy)\n")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def write_rows(self, name, rows):
        with open(os.path.join(self.data, name), "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    def pins(self):
        p = {name: sha(os.path.join(self.data, name)) for name in list(b80.DATA_FILES.values()) + ["manifest.json", "manifest_en.json"]}
        p["general-70"] = sha(os.path.join(self.g70, "conversations.jsonl"))
        return p

    def build(self, fetch=None, pins=None):
        return run(["build", "--data", self.data, "--out", self.out, "--general70", self.g70], fetch, pins or self.pins())

    def built(self):
        with open(os.path.join(self.out, "conversations.jsonl"), encoding="utf-8") as f:
            return [json.loads(l) for l in f]


class BuildTests(Synthetic):
    def test_bench_accepts_the_set_and_its_plan(self):
        code, out, err = self.build()
        self.assertEqual(code, 0, err)
        units, digest = bench.load_unit_set(self.out)
        self.assertEqual(digest, sha(os.path.join(self.out, "conversations.jsonl")))
        self.assertEqual(len(units), 40)
        convs = self.built()
        self.assertEqual(len(convs), 80)
        self.assertEqual([list(c) for c in convs], [b80.KEYS] * 80)
        # serving order: three 16k units then one mixed unit, ten times; languages alternate within each kind
        self.assertEqual([c["unit"] for c in convs], sorted(c["unit"] for c in convs))
        self.assertEqual([convs[i]["size"] for i in range(8)], ["16k", "16k", "16k", "1k", "1k", "1k", "8k", "8k"])
        self.assertEqual([c["lang"] for c in convs[:3]], ["en", "it", "en"])
        self.assertEqual({c["lang"] for c in convs[3:8]}, {"en"})
        self.assertEqual({c["lang"] for c in convs if c["unit"] == 7}, {"it"})
        for c in convs:
            lang, size, i = c["lang"], c["size"], int(c["id"].rsplit("-", 1)[1])
            self.assertEqual(c["unit"], bench.expected_unit(lang, size, i), c["id"])
        # file order inside each language and size: the i-th one served is the file's i-th row
        for lang in ("en", "it"):
            for size, n in b80.PER_LANG.items():
                ids = [c["id"] for c in convs if (c["lang"], c["size"]) == (lang, size)]
                self.assertEqual(ids, ["%s-%s-%s" % (lang, size, r["id"]) for r in self.rows[(lang, size)][:n]])
        self.assertEqual(sum(1 for c in convs if c["size"] == "16k"), 30)

    def test_copies_turns_verbatim(self):
        code, _, err = self.build()
        self.assertEqual(code, 0, err)
        for c in self.built():
            r = next(x for x in self.rows[(c["lang"], c["size"])] if c["id"] == "%s-%s-%s" % (c["lang"], c["size"], x["id"]))
            self.assertEqual(c["messages"], [{"content": r["system"], "role": "system"}, {"content": r["turns"][0], "role": "user"}])
            self.assertEqual(c["followups"], r["turns"][1:])
        with open(os.path.join(self.out, "LICENSE"), "rb") as a, open(os.path.join(self.g70, "LICENSE"), "rb") as b:
            self.assertEqual(a.read(), b.read())

    def test_adds_the_11th_to_15th_16k(self):
        code, out, err = self.build()
        self.assertEqual(code, 0, err)
        with open(os.path.join(self.g70, "conversations.jsonl")) as f:
            old = {json.loads(l)["id"] for l in f}
        added = sorted(c["id"] for c in self.built() if c["id"] not in old)
        self.assertEqual(added, sorted("%s-16k-16k-%02d" % (l, i) for l in ("en", "it") for i in range(10, 15)))

    def test_sources_list_every_article_one_page_per_call(self):
        api = FakeApi()
        code, out, err = self.build(fetch=api)
        self.assertEqual(code, 0, err)
        with open(os.path.join(self.out, "SOURCES.md"), encoding="utf-8") as f:
            src = f.read()
        want = set()
        for c in self.built():
            for pid in self.ca[c["lang"]][c["id"].split("-", 2)[2]]:
                want.add((c["lang"], pid))
        lines = re.findall(r"^- https://(en|it)\.wikipedia\.org/\?curid=(\d+) - Page \1 \2 - revision 7$", src, re.M)
        self.assertEqual(sorted(lines), sorted(want))  # one line per article, none twice
        self.assertEqual(len(re.findall(r"^- https://", src, re.M)), len(want))
        self.assertEqual(len(api.urls), len(want))
        for u in api.urls:
            self.assertEqual(len(re.search(r"pageids=([^&]*)", u).group(1).split("|")), 1)
        self.assertIn("sha256: `%s`" % sha(os.path.join(self.out, "conversations.jsonl")), src)
        self.assertIn("## Modification notice", src)
        self.assertIn("## Quotation limit", src)
        self.assertIn("## Conversations added to general-70", src)
        added = re.findall(r"^- `((?:en|it)-16k-16k-1[0-4])`: (.*)$", src, re.M)
        self.assertEqual(sorted(a for a, _ in added), sorted("%s-16k-16k-%02d" % (l, i) for l in ("en", "it") for i in range(10, 15)))
        for cid, text in added:
            lang = cid[:2]
            self.assertEqual(text, ", ".join("%s curid %s" % (lang, pid) for pid in self.ca[lang][cid.split("-", 2)[2]]))
        self.assertNotIn("\u2014", src)

    def out_pins(self):
        return {n: sha(os.path.join(self.out, n)) for n in b80.OUTPUT_FILES}

    def rewrite(self, edit):
        """Apply edit(convs) to the built set, refresh SOURCES.md's digest, and return check's exit with pins of the new files."""
        path = os.path.join(self.out, "conversations.jsonl")
        old = sha(path)
        convs = self.built()
        edit(convs)
        with open(path, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in convs))
        src = os.path.join(self.out, "SOURCES.md")
        with open(src, encoding="utf-8") as f:
            text = f.read().replace(old, sha(path))
        with open(src, "w", encoding="utf-8") as f:
            f.write(text)
        return run(["check", "--out", self.out], out_pins=self.out_pins())

    def test_check_passes_then_detects_an_edit(self):
        self.assertEqual(self.build()[0], 0)
        pins = self.out_pins()
        self.assertEqual(run(["check", "--out", self.out], out_pins=pins)[0], 0)
        path = os.path.join(self.out, "conversations.jsonl")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace("What else? 3", "What else? 4", 1))  # still valid JSON: only the pin catches it
        code, _, err = run(["check", "--out", self.out], out_pins=pins)
        self.assertEqual(code, 1)
        self.assertIn("conversations.jsonl sha256", err)

    def test_check_refuses_a_licence_off_its_pin(self):
        self.assertEqual(self.build()[0], 0)
        pins = self.out_pins()
        with open(os.path.join(self.out, "LICENSE"), "a") as f:
            f.write("x")
        self.assertEqual(run(["check", "--out", self.out], out_pins=pins)[0], 1)

    def test_check_refuses_records_off_the_plan_even_with_fresh_pins(self):
        self.assertEqual(self.build()[0], 0)
        self.assertEqual(self.rewrite(lambda cs: None)[0], 0)
        edits = {
            "bool unit": lambda cs: cs[0].update(unit=False),
            "float unit": lambda cs: cs[1].update(unit=1.0),
            "swapped 1k": lambda cs: cs.__setitem__(slice(3, 5), [cs[4], cs[3]]),
            "wrong id": lambda cs: cs[0].update(id="en-16k-16k-19"),
            "empty content": lambda cs: cs[2]["messages"][1].update(content=""),
            "followups string": lambda cs: cs[2].update(followups="ab"),
            "followup null": lambda cs: cs[2].update(followups=["Why?", None]),
            "em dash": lambda cs: cs[2].update(followups=["Why \u2014?", "And?"]),
            "one short": lambda cs: cs.pop(),
        }
        for name, edit in edits.items():
            self.tearDown()
            self.setUp()
            self.assertEqual(self.build()[0], 0)
            code, _, err = self.rewrite(edit)
            self.assertEqual(code, 1, name)

    def test_check_reports_every_problem(self):
        self.assertEqual(self.build()[0], 0)
        pins = self.out_pins()
        os.remove(os.path.join(self.out, "LICENSE"))
        with open(os.path.join(self.out, "SOURCES.md"), "a", encoding="utf-8") as f:
            f.write("\u2014\n")
        with open(os.path.join(self.out, "conversations.jsonl"), "a", encoding="utf-8") as f:
            f.write("{}\n")
        code, _, err = run(["check", "--out", self.out], out_pins=pins)
        self.assertEqual(code, 1)
        for text in ("missing", "an em dash in SOURCES.md", "81 conversations"):
            self.assertIn(text, err)

    def test_check_reports_bad_utf8(self):
        self.assertEqual(self.build()[0], 0)
        pins = self.out_pins()
        with open(os.path.join(self.out, "conversations.jsonl"), "ab") as f:
            f.write(b"\xff\n")
        self.rewrite_digest(pins)
        code, _, err = run(["check", "--out", self.out], out_pins=pins)
        self.assertEqual(code, 1)
        self.assertIn("codec can't decode", err)  # the decode failure itself, not a stale digest
        self.assertNotIn("sha256", err)

    def rewrite_digest(self, pins):
        """Write conversations.jsonl's current digest into SOURCES.md and refresh both pins."""
        path, src = os.path.join(self.out, "conversations.jsonl"), os.path.join(self.out, "SOURCES.md")
        with open(src, encoding="utf-8") as f:
            text = re.sub(r"sha256: `[0-9a-f]{64}`", "sha256: `%s`" % sha(path), f.read())
        with open(src, "w", encoding="utf-8") as f:
            f.write(text)
        pins["conversations.jsonl"], pins["SOURCES.md"] = sha(path), sha(src)

    def test_refuses_a_data_file_off_its_pin(self):
        pins = self.pins()
        pins["conversations_16k.jsonl"] = "0" * 64
        code, _, err = self.build(pins=pins)
        self.assertEqual(code, 2)
        self.assertIn("conversations_16k.jsonl sha256", err)

    def test_refuses_general70_off_its_pin(self):
        pins = self.pins()
        pins["general-70"] = "0" * 64
        self.assertEqual(self.build(pins=pins)[0], 2)

    def test_refuses_a_conversation_that_differs_from_general70(self):
        rows = self.rows[("it", "8k")]
        rows[3]["turns"][1] = "Changed?"
        self.write_rows(b80.DATA_FILES[("it", "8k")], rows)
        code, _, err = self.build()
        self.assertEqual(code, 2)
        self.assertIn("it-8k-8k-03", err)

    def test_refuses_a_16k_conversation_off_15001_tokens(self):
        rows = self.rows[("en", "16k")]
        rows[12]["prompt_tokens"] = 15000
        self.write_rows(b80.DATA_FILES[("en", "16k")], rows)
        code, _, err = self.build()
        self.assertEqual(code, 2)
        self.assertIn("prompt_tokens", err)

    def test_refuses_a_short_data_file(self):
        self.write_rows(b80.DATA_FILES[("it", "16k")], self.rows[("it", "16k")][:14])
        self.assertEqual(self.build()[0], 2)

    def test_refuses_an_em_dash(self):
        rows = self.rows[("en", "16k")]
        rows[11]["turns"][0] = "text \u2014 more"
        self.write_rows(b80.DATA_FILES[("en", "16k")], rows)
        code, _, err = self.build()
        self.assertEqual(code, 2)
        self.assertIn("em dash", err)

    def test_refuses_a_manifest_off_its_pin(self):
        pins = self.pins()
        pins["manifest_en.json"] = "0" * 64
        code, _, err = self.build(pins=pins)
        self.assertEqual(code, 2)
        self.assertIn("manifest_en.json sha256", err)

    def test_a_refused_build_leaves_the_folder_as_it_was(self):
        self.assertEqual(self.build()[0], 0)
        before = {n: sha(os.path.join(self.out, n)) for n in b80.OUTPUT_FILES}
        rows = self.rows[("en", "16k")]
        rows[13]["turns"][2] = "Another question?"
        self.write_rows(b80.DATA_FILES[("en", "16k")], rows)

        def em_dash_title(url):  # the set text passes; SOURCES.md would hold an em dash, so nothing may be written
            reply = FakeApi()(url)
            for page in reply["query"]["pages"].values():
                page["title"] = "A \u2013 title"
            return reply
        b80.EM_DASH, saved = "\u2013", b80.EM_DASH
        try:
            code, _, err = self.build(fetch=em_dash_title)
        finally:
            b80.EM_DASH = saved
        self.assertEqual(code, 2, err)
        self.assertEqual({n: sha(os.path.join(self.out, n)) for n in b80.OUTPUT_FILES}, before)

    def test_refuses_a_missing_manifest_entry(self):
        with open(os.path.join(self.data, "manifest.json")) as f:
            m = json.load(f)
        del m["conversation_articles"]["16k-13"]
        with open(os.path.join(self.data, "manifest.json"), "w") as f:
            json.dump(m, f)
        code, _, err = self.build()
        self.assertEqual(code, 2)
        self.assertIn("it-16k-16k-13", err)


if __name__ == "__main__":
    unittest.main(verbosity=1)
