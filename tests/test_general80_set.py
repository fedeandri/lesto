#!/usr/bin/python3
"""The committed general-80 set: it passes its builder's check and bench.py's method 4 loader, and bench.py pins its
digest. No network. Run: python3 tests/test_general80_set.py"""
import importlib.util
import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SET = os.path.join(ROOT, "scripts", "bench-sets", "general-80")
SET70 = os.path.join(ROOT, "scripts", "bench-sets", "general-70")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


b80 = load("build_general80", os.path.join(ROOT, "scripts", "bench-sets", "build_general80.py"))
bench = load("bench", os.path.join(ROOT, "scripts", "bench.py"))


class CommittedSet(unittest.TestCase):
    def test_builder_check(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = b80.main(["check", "--out", SET])
        self.assertEqual(code, 0, err.getvalue())

    def test_bench_loads_it_and_pins_its_digest(self):
        units, digest = bench.load_unit_set(SET)
        self.assertEqual(digest, bench.GENERAL_80_SHA256)
        self.assertEqual(bench.DEFAULT_SET_80.resolve(), bench.Path(SET).resolve())
        self.assertEqual(len(units), bench.UNIT_COUNT)
        self.assertEqual(sum(len(u["convs"]) for u in units.values()), 80)

    def test_general70_inside_unchanged(self):
        with open(os.path.join(SET, "conversations.jsonl"), encoding="utf-8") as f:
            new = {c["id"]: c for c in map(json.loads, f)}
        with open(os.path.join(SET70, "conversations.jsonl"), encoding="utf-8") as f:
            old = [json.loads(l) for l in f]
        for c in old:
            n = new[c["id"]]
            self.assertEqual((n["lang"], n["size"], n["messages"], n["followups"]), (c["lang"], c["size"], c["messages"], c["followups"]))
        added = sorted(set(new) - {c["id"] for c in old})
        self.assertEqual(added, sorted("%s-16k-16k-%02d" % (l, i) for l in ("en", "it") for i in range(10, 15)))

    def test_builder_pins_match_bench(self):
        self.assertEqual(b80.OUTPUT_PINS["conversations.jsonl"], bench.GENERAL_80_SHA256)

    def test_exact_scope_names_only_what_was_served(self):
        def scope(**meta):
            meta.setdefault("smoke", False)
            meta.update(set={"name": "general-80", "sha256": bench.GENERAL_80_SHA256, "conversations": 80},
                        cells=[{"name": "C", "checkpoint": "standard", "env": {}}])
            return bench.units_scope(meta)
        self.assertIn("byte-identical on general-80 (English and Italian, 1k to 16k)", scope(kinds="both"))
        self.assertIn("mixed units (English and Italian, 1k and 8k)", scope(kinds="mixed"))
        self.assertIn("16k units (English and Italian, 16k)", scope(kinds="16k"))
        self.assertIn("one unit of general-80 (a smoke)", scope(kinds="both", smoke=True))

    def test_licence_is_general70s(self):
        with open(os.path.join(SET, "LICENSE"), "rb") as a, open(os.path.join(SET70, "LICENSE"), "rb") as b:
            self.assertEqual(a.read(), b.read())


if __name__ == "__main__":
    unittest.main(verbosity=1)
