#!/usr/bin/env python3
"""The contract of scripts/release_bench.py (method 5, the release benchmark), against a stand-in Lesto binary; no model, no GPU.
Run: python3 tests/test_release_bench_contract.py"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "bench_fake_server.py"
SET_SHA = "82edd95dd87a6bf99c8b20f07118169c34f83d8d3bfa6538d16ef5c3116aa791"
QUALITY_TOOL_0302 = "08f206040b052a3bab24a378ec940ddb47ec1fed6ccd3aa04a76630ff9a54e50"
QUALITY_TOOL_0310 = "000618b29f4e088eeddb7ce925642b7befc0a3412026379220b4ca78ee851d6c"
MIXED = "ROD ODR ORD DRO ODR ROD DOR RDO DRO ORD".split()
LONG = "ROD ODR DRO ORD DOR ROD DOR RDO ODR ROD DRO ORD RDO ODR RDO DOR ORD DRO ORD DRO".split()
LOW_RANK = "[drafter-low-rank-head] engaged: a greedy draft took its token from the low-rank pick (LESTO_DRAFTER_LOW_RANK_HEAD)"
WIDE = "[head-wide-rows] the 2-bit shortlist scan's 1 to 3 rows take MLX's qmv_wide, decode and verify alike (LESTO_HEAD_WIDE_ROWS=0 restores qmv)"
FREE = {"state": "free", "share": 0.0, "min": 90000, "start": 90000}
CAPPED = {"state": "capped", "share": 0.8, "min": 30000, "start": 90000}


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rb = load("release_bench")
quality = load("quality")
bench = rb.bench


class StubClock:
    """A TimedClock stand-in with a different clock for every call: clock gaps must change nothing."""
    calls = 0

    def __init__(self, _path):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def busy_median(self, t0, t1):
        StubClock.calls += 1
        return 1578.0 if StubClock.calls % 2 else 1400.0


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


STAND_IN = '''#!{python}
import json, os, sys
argv = sys.argv[1:]
if argv == ["--version"]:
    print("lesto 0.31.0-cbbe3862 (base mlx-serve 26.10.3)")
    sys.exit(0)
here = os.path.dirname(os.path.abspath(__file__))
knobs = json.load(open(os.path.join(here, "knobs.json")))
cell = "O" if os.environ.get("LESTO_HEAD_SHORTLIST") else "R" if "--no-drafter" in argv else "D"
with open(os.path.join(here, "starts.txt"), "a") as f:
    f.write(cell + "\\n")
flags = ["--port", argv[argv.index("--port") + 1], "--record", os.path.join(here, "record.jsonl"), "--general", "--reply-tokens", "30"]
lines = ["Hot prefix cache: ENABLED (capacity=32, mem-cap=2048.0 MB)"]
if cell == "R":
    lines.append("[args] drafter: <none>")
if cell == "O":
    lines.append({wide!r})
if cell in ("D", "O"):
    lines.append({low_rank!r})
for line in lines:
    if line not in knobs.get("drop_lines", []) + knobs.get("drop_lines_" + cell, []):
        flags += ["--log-line", line]
flags += knobs.get(cell, [])
os.execv(sys.executable, [sys.executable, {fake!r}] + flags)
'''


class Setup:
    """A folder with a stand-in Lesto binary, the shipped bench config on stand-in checkpoints, and the machine stubs."""

    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        self.lesto = self.bin / "lesto"
        self.lesto.write_text(STAND_IN.format(python=sys.executable, wide=WIDE, low_rank=LOW_RANK, fake=str(FAKE)))
        self.lesto.chmod(0o755)
        self.knobs()
        config = json.loads((ROOT / "scripts" / "bench-config.json").read_text())
        for group in ("checkpoints", "drafters"):
            for name in config[group]:
                folder = self.dir / group / name
                folder.mkdir(parents=True)
                (folder / "config.json").write_text(json.dumps({"name": f"{group}-{name}"}))
                config[group][name] = str(folder)
        self.config = self.dir / "config.json"
        self.config.write_text(json.dumps(config))
        self.names = ("TimedClock", "find_macmon", "macmon_gpu_temp", "machine_state", "swap_used", "thermal_pressure", "read_power_log",
                      "START_POLL_S", "POWER_LOG_DELAY_S")
        self.saved = {n: getattr(bench, n) for n in self.names}
        bench.TimedClock, bench.find_macmon, bench.macmon_gpu_temp = StubClock, (lambda: "/fake/macmon"), (lambda p: 50.0)
        bench.machine_state = lambda: {"chip": "Apple M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "26.7.2"}
        bench.swap_used, bench.thermal_pressure = (lambda: 0), (lambda: 0)
        bench.START_POLL_S, bench.POWER_LOG_DELAY_S = 0.02, 0
        self.power(lambda a, b, *x, **k: [(a * 1000, 2, 0, 90000)])

    def power(self, read):
        bench.read_power_log = read

    def knobs(self, **k):
        (self.bin / "knobs.json").write_text(json.dumps(k))

    def starts(self):
        path = self.bin / "starts.txt"
        return path.read_text().split() if path.exists() else []

    def close(self):
        for n, v in self.saved.items():
            setattr(bench, n, v)
        self.tmp.cleanup()

    def main(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = rb.main([str(a) for a in argv])
        return rc, buf.getvalue()

    def run(self, out, *argv):
        rc, text = self.main("run", "--lesto", self.lesto, "--out", self.dir / out, "--config", self.config, "--port", free_port(), *argv)
        return rc, text, self.dir / out


def report(folder):
    return (folder / "report.txt").read_text().splitlines()


def lines_with(folder, start):
    return [line for line in report(folder) if line.startswith(start)]


def meta_of(folder):
    return json.loads((folder / "meta.json").read_text())


class Pure(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((list(rb.MIXED_ORDERS), list(rb.LONG_ORDERS), rb.MARGIN_PCT), (MIXED, LONG, 1.0))

    def test_capped_units_reads_the_state_only(self):
        low_start = {"state": "touched", "share": 0.1, "min": 30000, "start": 45000}
        windows = {0: {"R": FREE, "D": FREE, "O": FREE}, 1: {"R": FREE, "D": CAPPED, "O": FREE},
                   2: {"R": low_start, "D": FREE}, 3: {"R": dict(FREE, start=None, min=None)}, 4: {"R": dict(CAPPED, share=0.5)}}
        self.assertEqual(rb.capped_units(windows), {1, 4})

    def length(self, value, n=10, capped=(), of=None, first=None):
        units = {g: [value(g)] * 6 for g in range(n)}
        return rb.read_length(units, first or {g: g % 2 == 0 for g in units}, set(capped), of or n)

    def test_verdicts_at_the_boundaries(self):
        for change, want in ((1.0, "LEVEL"), (1.0001, "FASTER"), (-1.0, "LEVEL"), (-1.0001, "SLOWER"), (0.0, "LEVEL"), (12.0, "FASTER")):
            r = self.length(lambda g: change)
            self.assertEqual((r["verdict"], r["reason"]), (want, None), change)
            self.assertAlmostEqual(r["change"], change)
            self.assertAlmostEqual(r["lo"], change)
            self.assertAlmostEqual(r["hi"], change)
            self.assertAlmostEqual(r["with_capped"], change)
            self.assertEqual((r["kept"], r["of"]), (10, 10))

    def test_wide_interval_is_no_verdict(self):
        r = self.length(lambda g: 8.0 if g % 4 < 2 else 0.2)
        self.assertEqual((r["verdict"], r["reason"]), ("NO VERDICT", "interval crosses the margin"))
        self.assertLess(r["lo"], 1.0)
        self.assertGreater(r["hi"], 1.0)

    def test_numbers_are_method_4s_statistics(self):
        units = {g: [3.0 + ((g * 7 + i * 5) % 11) / 10 for i in range(6)] for g in range(10)}
        first = {g: g % 3 != 0 for g in units}
        r = rb.read_length(units, first, {4}, 10)
        kept = [g for g in range(10) if g != 4]
        groups, strata = [units[g] for g in kept], [first[g] for g in kept]
        lo, hi, _ = bench.unit_bootstrap(groups, seed=0, strata=strata)
        self.assertEqual((r["change"], r["lo"], r["hi"]), (bench.order_change(groups, strata), lo, hi))
        self.assertEqual(r["with_capped"], bench.order_change([units[g] for g in range(10)], [first[g] for g in range(10)]))
        self.assertEqual((r["kept"], r["of"], r["verdict"]), (9, 10, "FASTER"))

    def test_the_order_of_the_dict_does_not_matter(self):
        units = {g: [float(g % 4), 2.0 + g / 7] for g in range(10)}
        first = {g: g % 2 == 0 for g in units}
        self.assertEqual(rb.read_length(units, first, set(), 10),
                         rb.read_length(dict(sorted(units.items(), reverse=True)), first, set(), 10))

    def test_coverage(self):
        r = self.length(lambda g: 9.0, capped=range(5))
        self.assertEqual((r["verdict"], r["kept"]), ("FASTER", 5))
        r = self.length(lambda g: 9.0, capped=range(6))
        self.assertEqual((r["verdict"], r["reason"], r["kept"], r["of"]), ("NO VERDICT", "units kept: 4 of 10", 4, 10))
        self.assertAlmostEqual(r["change"], 9.0)
        r = self.length(lambda g: 9.0, n=20, capped=range(10))
        self.assertEqual((r["verdict"], r["kept"], r["of"]), ("FASTER", 10, 20))

    def test_serving_orders(self):
        first = {g: g == 0 for g in range(10)}
        r = self.length(lambda g: 9.0, first=first)
        self.assertEqual((r["verdict"], r["reason"]), ("NO VERDICT", "serving orders: 1 R-first and 9 candidate-first units"))
        self.assertAlmostEqual(r["change"], 9.0)
        self.assertIsNone(r["lo"])
        units = {g: [9.0] for g in range(10)}  # two R-first units, one of them without a valid change
        units[0] = []
        r = rb.read_length(units, {g: g < 2 for g in units}, set(), 10)
        self.assertEqual((r["verdict"], r["reason"], r["kept"]), ("NO VERDICT", "serving orders: 1 R-first and 8 candidate-first units", 10))
        r = rb.read_length({g: [] for g in range(10)}, {g: g % 2 == 0 for g in range(10)}, set(), 10)
        self.assertEqual((r["verdict"], r["change"], r["lo"], r["hi"], r["with_capped"]), ("NO VERDICT", None, None, None, None))


class Runs(unittest.TestCase):
    """One full three-cell run on the real general-70, then stored-run edits read again by `score`."""

    @classmethod
    def setUpClass(cls):
        cls.s = Setup()
        cls.addClassCleanup(cls.s.close)
        cls.rc, cls.out, cls.full = cls.s.run("full")
        if cls.rc != 0:
            raise AssertionError(f"the full run exited {cls.rc}:\n{cls.out[-4000:]}")
        cls.starts = cls.s.starts()

    def copy(self, name, edit_meta=None, speed=None):
        """The full run's folder copied, its meta.json edited and its decode speeds replaced (cell, unit, size, turn -> tok/s or None)."""
        dest = self.s.dir / name
        shutil.copytree(self.full, dest, symlinks=True)
        if edit_meta:
            meta = meta_of(dest)
            edit_meta(meta)
            (dest / "meta.json").write_text(json.dumps(meta))
        if speed:
            turns = [json.loads(x) for x in (dest / "turns.jsonl").read_text().splitlines()]
            for t in turns:
                t["decode_tok_s"] = speed(t["cell"], t["unit"], t["size"], t["turn"])
            (dest / "turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
        return dest

    @staticmethod
    def steady(cell, unit, size, turn):
        return {"R": 100.0, "D": 110.0, "O": 98.0 if size == "16k" else 100.2}[cell]

    def test_plan_and_order(self):
        meta = meta_of(self.full)
        self.assertEqual(meta["method_version"], 5)
        self.assertEqual(meta["set"]["sha256"], SET_SHA)
        self.assertEqual([(c["name"], c["engine"], c["checkpoint"]) for c in meta["cells"]],
                         [("R", "lesto-plain", "lesto"), ("D", "lesto-drafter", "lesto"), ("O", "lesto-opt-shortlist", "lesto")])
        units = meta["units"]
        self.assertEqual([u["kind"] for u in units], ["16k", "16k", "mixed"] * 10)
        self.assertEqual([u["order"] for u in units if u["kind"] == "mixed"], MIXED)
        self.assertEqual([u["order"] for u in units if u["kind"] == "16k"], LONG)
        self.assertEqual("".join(self.starts)[:90], "".join(u["order"] for u in units))
        rows = [json.loads(x) for x in (ROOT / "scripts" / "bench-sets" / "general-70" / "conversations.jsonl").read_text().splitlines()]
        by_id = {c["id"]: c for c in rows}
        served = [i for u in units for i in u["convs"]]
        self.assertEqual(sorted(served), sorted(by_id))
        for kind in ("mixed", "16k"):
            for n, u in enumerate(u for u in units if u["kind"] == kind):
                convs = [by_id[i] for i in u["convs"]]
                self.assertEqual({c["lang"] for c in convs}, {"en" if n % 2 == 0 else "it"})
                self.assertEqual([c["size"] for c in convs], ["1k", "1k", "1k", "8k", "8k"] if kind == "mixed" else ["16k"])
        for lang in ("en", "it"):
            for size in ("1k", "8k", "16k"):
                want = [c["id"] for c in rows if c["lang"] == lang and c["size"] == size]
                self.assertEqual([i for i in served if i in want], want)

    def test_files_and_exact(self):
        turns = [json.loads(x) for x in (self.full / "turns.jsonl").read_text().splitlines()]
        self.assertEqual(len(turns), 630)
        self.assertFalse([t for t in turns if "text" in t or "first_event_text" in t])
        self.assertEqual({(t["unit"], t["cell"]) for t in turns}, {(g, c) for g in range(30) for c in "RDO"})
        hashes = json.loads((self.full / "reply-hashes.json").read_text())
        self.assertEqual({k: len(v["hashes"]) for k, v in hashes.items()}, {"R": 210, "D": 210, "O": 210})
        self.assertEqual(len(lines_with(self.full, "EXACT PASS D")), 1)
        text = "\n".join(report(self.full))
        self.assertIn("identical to plain decoding with the same Latin-script head", text)
        self.assertIn("SAME QUALITY NONE (no quality run given)", text)
        self.assertEqual(len(lines_with(self.full, "SPEED ")), 6)
        self.assertNotIn(str(Path.home()), (self.full / "meta.json").read_text())

    def test_score_repeats_the_report(self):
        dest = self.copy("again")
        rc, out = self.s.main("score", dest)
        self.assertEqual(rc, 0)
        self.assertEqual(out, (self.full / "report.txt").read_text())
        self.assertEqual((dest / "report.txt").read_text(), (self.full / "report.txt").read_text())

    def test_speed_lines(self):
        dest = self.copy("steady", speed=self.steady)
        self.assertEqual(self.s.main("score", dest)[0], 0)
        self.assertEqual(lines_with(dest, "SPEED "), [
            "SPEED D 1k FASTER +10.00% [+10.00, +10.00], 10 of 10 units, with capped units kept +10.00%",
            "SPEED D 8k FASTER +10.00% [+10.00, +10.00], 10 of 10 units, with capped units kept +10.00%",
            "SPEED D 16k FASTER +10.00% [+10.00, +10.00], 20 of 20 units, with capped units kept +10.00%",
            "SPEED O 1k LEVEL +0.20% [+0.20, +0.20], 10 of 10 units, with capped units kept +0.20%",
            "SPEED O 8k LEVEL +0.20% [+0.20, +0.20], 10 of 10 units, with capped units kept +0.20%",
            "SPEED O 16k SLOWER -2.00% [-2.00, -2.00], 20 of 20 units, with capped units kept -2.00%"])

    def test_a_capped_unit_leaves_every_cell_and_length(self):
        def cap(meta):
            meta["servings"]["2"]["cells"]["O"]["power"] = CAPPED
        dest = self.copy("capped", cap, lambda c, g, size, turn: {"R": 100.0, "D": 300.0 if g == 2 else 110.0, "O": 100.0}[c])
        self.assertEqual(self.s.main("score", dest)[0], 0)
        text = "\n".join(lines_with(dest, "SPEED "))
        self.assertIn("SPEED D 1k FASTER +10.00% [+10.00, +10.00], 9 of 10 units, with capped units kept +", text)
        self.assertIn("SPEED D 8k FASTER +10.00% [+10.00, +10.00], 9 of 10 units", text)
        self.assertIn("SPEED O 1k LEVEL +0.00% [+0.00, +0.00], 9 of 10 units", text)
        self.assertIn("SPEED D 16k FASTER +10.00% [+10.00, +10.00], 20 of 20 units", text)
        self.assertEqual(len(lines_with(dest, "EXACT PASS D")), 1)  # its replies still count

    def test_one_length_below_coverage_leaves_the_others(self):
        def cap(meta):
            for g in range(2, 20, 3):
                meta["servings"][str(g)]["cells"]["R"]["power"] = CAPPED
        dest = self.copy("coverage", cap, self.steady)
        self.assertEqual(self.s.main("score", dest)[0], 0)
        self.assertEqual(lines_with(dest, "SPEED D 1k"), ["SPEED D 1k NO VERDICT (units kept: 4 of 10); not a result: +10.00%"])
        self.assertTrue(lines_with(dest, "SPEED D 16k FASTER"))

    def test_paired_turns(self):
        dest = self.copy("paired", speed=lambda c, g, size, turn: None if c == "D" and size == "1k" and g < 12 and turn == 2
                         else self.steady(c, g, size, turn))  # units 2, 5, 8 and 11: 12 of 90 turns without a speed
        self.assertEqual(self.s.main("score", dest)[0], 0)
        self.assertEqual(lines_with(dest, "SPEED D 1k"), ["SPEED D 1k NO VERDICT (paired turns: 78 of 90); not a result: +10.00%"])
        self.assertTrue(lines_with(dest, "SPEED O 1k LEVEL"))
        self.assertTrue(lines_with(dest, "SPEED D 8k FASTER"))

    def test_swap_stops_every_speed_line_and_not_exact(self):
        dest = self.copy("swap", lambda m: m["swap_flag"].update(O=True), self.steady)
        self.assertEqual(self.s.main("score", dest)[0], 0)
        self.assertEqual(len([x for x in lines_with(dest, "SPEED ") if "NO VERDICT (swap flag); not a result: " in x]), 6)
        self.assertEqual(len(lines_with(dest, "EXACT PASS D")), 1)

    def test_exact_fail(self):
        dest = self.copy("differ")
        turns = [json.loads(x) for x in (dest / "turns.jsonl").read_text().splitlines()]
        next(t for t in turns if t["cell"] == "D" and t["unit"] == 7)["sha256"] = "0" * 64
        (dest / "turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
        self.assertEqual(self.s.main("score", dest)[0], 0)
        self.assertFalse(lines_with(dest, "EXACT PASS D"))
        self.assertEqual(len(lines_with(dest, "EXACT FAIL D (1 of 210 differ")), 1)

    # -- the fill --

    @staticmethod
    def lose_mixed(n):
        def cap(meta):
            for g in range(2, 2 + 3 * n, 3):
                meta["servings"][str(g)]["cells"]["R"]["power"] = CAPPED
        return cap

    def test_a_fill_serves_the_mixed_units_once_and_names_both_runs(self):
        first = self.copy("short", lambda m: (self.lose_mixed(6)(m), m.update(run_id="short")), self.steady)
        self.assertEqual(self.s.main("score", first)[0], 0)
        long_lines = [x for x in report(first) if x.startswith(("SPEED D 16k", "SPEED O 16k", "EXACT "))]
        self.assertEqual(len(long_lines), 3)
        old = report(first)
        meta = meta_of(first)  # as a stop between the power reading and the report leaves it: the fill must not repeat these lines
        meta["verdicts"] = ["POWER not read", "SPEED D 16k NO VERDICT (stale)"]
        (first / "meta.json").write_text(json.dumps(meta))
        (first / "report.txt").write_text("\n".join(meta["verdicts"]) + "\n")
        before = len(self.s.starts())
        rc, out, fill = self.s.run("fill", "--fill", first)
        self.assertEqual(rc, 0, out[-3000:])
        named = lines_with(first, "FILLED BY fill: 1k and 8k come only from that run's report")
        self.assertEqual(len(named), 1)  # already there, with nothing else in the first run's report changed
        self.assertEqual([x for x in report(first) if x not in named], old)
        self.assertEqual("".join(self.s.starts()[before:])[:30], "".join(MIXED))
        self.assertLessEqual(len(self.s.starts()) - before, 31)  # token counting may start one more server
        meta = meta_of(fill)
        self.assertEqual(meta["serving_order"], list(range(2, 30, 3)))
        turns = [json.loads(x) for x in (fill / "turns.jsonl").read_text().splitlines()]
        self.assertEqual((len(turns), {t["size"] for t in turns}, {t["cell"] for t in turns}), (450, {"1k", "8k"}, set("RDO")))
        self.assertEqual({(t["conv"], t["turn"]) for t in turns},
                         {(t["conv"], t["turn"]) for t in map(json.loads, (first / "turns.jsonl").read_text().splitlines()) if t["size"] != "16k"})
        self.assertEqual([" ".join(x.split()[:3]) for x in lines_with(fill, "SPEED ")], ["SPEED D 1k", "SPEED D 8k", "SPEED O 1k", "SPEED O 8k"])
        self.assertEqual(lines_with(fill, "FROM "), [f"FROM short: {x}" for x in report(first) if x in long_lines])
        self.assertEqual(len(lines_with(fill, "FILL fill: 1k and 8k come only from this run. 16k comes from run short")), 1)
        self.assertEqual(len(lines_with(fill, "EXACT PASS D")), 1)
        self.assertIn("on general-70's 1k and 8k conversations", lines_with(fill, "SCOPE D ")[0])
        self.assertNotIn("1k to 16k", "\n".join(report(fill)))
        self.assertNotIn("SAME QUALITY", "\n".join(report(fill)))
        self.assertEqual(self.s.main("score", fill), (0, out))
        self.assertEqual(self.s.main("score", fill, "--quality-from", "a", "b")[0], 2)
        # judged on its own ten units and its own replies: every speed differs from the first run's, and one D reply from R's
        gain = {("R", "1k"): 100.0, ("R", "8k"): 100.0, ("D", "1k"): 120.0, ("D", "8k"): 130.0, ("O", "1k"): 140.0, ("O", "8k"): 150.0}
        for t in turns:
            t["decode_tok_s"] = gain[t["cell"], t["size"]]
        next(t for t in turns if t["cell"] == "D")["sha256"] = "0" * 64
        (fill / "turns.jsonl").write_text("".join(json.dumps(t) + "\n" for t in turns))
        self.assertEqual(self.s.main("score", fill)[0], 0)
        self.assertEqual(lines_with(fill, "SPEED "), [f"SPEED {c} {ctx} FASTER +{n}.00% [+{n}.00, +{n}.00], 10 of 10 units, with capped units kept +{n}.00%"
                                                      for c, ctx, n in (("D", "1k", 20), ("D", "8k", 30), ("O", "1k", 40), ("O", "8k", 50))])
        self.assertEqual(len(lines_with(fill, "EXACT FAIL D (1 of 150 differ")), 1)
        self.assertEqual(self.s.main("score", first)[0], 0)
        self.assertEqual(report(first), old[:old.index(next(x for x in old if x.startswith("Cells: "))) + 1] + named
                         + old[old.index(next(x for x in old if x.startswith("Cells: "))) + 1:])
        # one attempt, and never a fill of a fill
        starts = len(self.s.starts())
        for i, (source, why) in enumerate(((first, "already had its fill, fill"), (fill, "--fill needs a full run"))):
            rc, out, folder = self.s.run(f"again{i}", "--fill", source)
            self.assertEqual((rc, folder.exists()), (2, False), out)
            self.assertIn(why, out)
        self.assertEqual(len(self.s.starts()), starts)

    def test_a_fill_is_refused_before_any_server(self):
        def edited(**k):
            return lambda m: (self.lose_mixed(6)(m), m.update(k))
        cells = meta_of(self.full)["cells"]
        power = "needs a run with a power reading and no swap flag"
        sources = {"enough": (self.lose_mixed(5), "kept 5 of 10 mixed units"),
                   "long": (lambda m: [m["servings"][str(g)]["cells"]["R"].update(power=CAPPED) for g in range(30) if g % 3 != 2], "kept 10 of 10 mixed units"),
                   "unread": (edited(power_read=False), power), "swapped": (edited(swap_flag={"R": False, "D": True, "O": False}), power),
                   "macos": (edited(macos="26.8"), "the first run's macos"), "version": (edited(lesto_versions={}), "the first run's lesto_versions"),
                   "cells": (edited(cells=[dict(c, checkpoint_fingerprint="0" * 64) for c in cells]), "the first run's cells"),
                   "unfinished": (edited(finished_utc=None), "not a finished method 5 run"), "same-name-fill": (edited(run_id="no-same-name-fill-fill"), "named differently")}
        starts = len(self.s.starts())
        for name, (change, why) in sources.items():
            source = self.copy(f"no-{name}", change)
            before = (source / "meta.json").read_text()
            rc, out, folder = self.s.run(f"no-{name}-fill", "--fill", source)
            self.assertEqual((rc, folder.exists()), (2, False), (name, out))
            self.assertIn(why, out)
            self.assertEqual((source / "meta.json").read_text(), before, name)
        self.assertEqual(len(self.s.starts()), starts)
        rc, out, smoke = self.s.run("no-smoke", "--smoke")
        self.assertEqual(rc, 0, out)
        starts = len(self.s.starts())
        rc, out, folder = self.s.run("no-smoke-fill", "--fill", smoke)
        self.assertEqual((rc, folder.exists()), (2, False), out)
        self.assertIn("--fill needs a full run", out)
        good = self.copy("yes", self.lose_mixed(6))
        saved, bench.cooldown = bench.cooldown, lambda *a, **k: {"end_c": None}
        try:  # a machine that never cools has served nothing: the fill is not spent
            rc, out, folder = self.s.run("no-cool", "--fill", good)
        finally:
            bench.cooldown = saved
        self.assertEqual(rc, 2, out)
        self.assertIn("GPU did not read 65 C", out)
        for extra in (["--smoke"], ["--optin", "none"], ["--checkpoint", "standard", "--optin", "none"], ["--quality-from", "a", "b"], ["--quality-check", ""]):
            rc, out, folder = self.s.run("no-extra", "--fill", good, *extra)
            self.assertEqual((rc, folder.exists()), (2, False), (extra, out))
        self.assertNotIn("filled_by", meta_of(good))
        self.assertEqual(len(self.s.starts()), starts)

    def test_a_fill_that_stops_was_the_one_attempt(self):
        first = self.copy("crashed", self.lose_mixed(6))
        self.s.knobs(D=["--crash-at", "2"])
        starts = len(self.s.starts())
        try:
            rc, out, folder = self.s.run("crash-fill", "--fill", first)
        finally:
            self.s.knobs()
        self.assertEqual(rc, 2, out)
        self.assertEqual(meta_of(first)["filled_by"], "crash-fill")
        self.assertIn("D", self.s.starts()[starts:])
        self.assertFalse((folder / "report.txt").exists())
        self.assertEqual(len(lines_with(first, "FILLED BY crash-fill: 1k and 8k come only from that run's report, and have no claim if it has none.")), 1)
        starts = len(self.s.starts())
        rc, out, again = self.s.run("second-fill", "--fill", first)
        self.assertEqual((rc, again.exists(), len(self.s.starts())), (2, False, starts), out)
        self.assertIn("already had its fill, crash-fill", out)

    # -- the quality label --

    def quality_run(self, name, engine, sha, n, **edit):
        """A stand-in quality.py run folder that matches the full run's cell of that engine."""
        meta = meta_of(self.full)
        spec = json.loads((ROOT / "scripts" / "bench-config.json").read_text())["engines"][engine]
        cell = next((c for c in meta["cells"] if c["engine"] == engine), None)
        q = {"method": 3, "kind": "quality", "engine": engine, "engine_command": spec["command"], "checkpoint": "lesto", "smoke": False,
             "checkpoint_fingerprint": meta["cells"][0]["checkpoint_fingerprint"], "drafter_fingerprint": cell and cell["drafter_fingerprint"],
             "lesto_sha": sha, "lesto_version": f"lesto 0.0.0-{sha}", "env": dict(spec.get("env") or {}), "prompts_sha256": "p" * 64, "sets_sha256": "s" * 64,
             "tool_sha256": "c" * 64, "quality_method": 1, "n": {"math": n[0], "know": n[1]}, "dropped": {}, "finished_utc": "2026-12-16T04:22:00+00:00"}
        q.update(edit.pop("meta", {}))
        q = {k: v for k, v in q.items() if v != "absent"}
        items = [{"part": p, "id": str(i), "correct": True, "sha256": hashlib.sha256(f"{p}{i}".encode()).hexdigest(), "completion_tokens": 9}
                 for p, k in (("math", n[0]), ("know-en", n[1]), ("know-it", n[1])) for i in range(k)]
        for at, change in edit.pop("items", {}).items():
            items[at] = dict(items[at], **change)
        folder = self.s.dir / name
        folder.mkdir()
        (folder / "meta.json").write_text(json.dumps(q))
        (folder / "quality-items.json").write_text(json.dumps({"smoke": False, "items": items}))
        return folder

    def test_quality_label_and_reference_check(self):
        n = (80, 50)
        old = {"tool_sha256": QUALITY_TOOL_0302, "quality_method": "absent", "env": "absent"}
        ref = self.quality_run("q-ref", "lesto-ref", "8b423021", n, meta=old)
        good = self.quality_run("q-o", "lesto-opt-shortlist", "cbbe3862", n)
        dest = self.copy("labelled")
        rc, out = self.s.main("score", dest, "--quality-from", good, ref)
        self.assertEqual(rc, 0)
        self.assertEqual(out.count("SAME QUALITY PASS"), 1, out)
        self.assertIn("0.0.0-8b423021", out)  # each side's Lesto version is named
        self.assertIn("if plain decoding itself changed between the two releases", out)
        self.assertEqual(self.s.main("score", dest)[1], out)  # the folders are recorded
        check = self.quality_run("q-check", "lesto-ref", "cbbe3862", (60, 40))
        rc, out = self.s.main("score", dest, "--quality-check", check)
        self.assertIn("QUALITY REFERENCE CHECK PASS (140 of 140 replies identical)", out)
        self.assertIn("SAME QUALITY PASS", out)
        self.assertNotIn("if plain decoding itself changed between the two releases", out)
        bad = self.quality_run("q-check-bad", "lesto-ref", "cbbe3862", (60, 40), items={139: {"sha256": "0" * 64}})
        out = self.s.main("score", dest, "--quality-check", bad)[1]
        self.assertIn("QUALITY REFERENCE CHECK FAIL (139 of 140 replies identical)", out)
        self.assertIn("SAME QUALITY NONE (quality reference check failed)", out)
        self.assertNotIn("SAME QUALITY PASS", out)
        # a check that is not this release's plain reference on this checkpoint, or not the reference's first items, is no pass
        for i, (edit, items) in enumerate((({"lesto_sha": "8b423021"}, {}), ({"engine": "lesto-plain"}, {}), ({"checkpoint_fingerprint": "0" * 64}, {}),
                                           ({"env": {}}, {}), ({"prompts_sha256": "q" * 64}, {}), ({}, {0: {"id": "79"}}))):
            folder = self.quality_run(f"q-check-{i}", "lesto-ref", "cbbe3862", (60, 40), meta=edit, items=items)
            out = self.s.main("score", dest, "--quality-check", folder)[1]
            self.assertNotIn("QUALITY REFERENCE CHECK PASS", out, edit)
            self.assertNotIn("SAME QUALITY PASS", out, edit)
        fresh = self.copy("empty-path")  # no earlier check recorded; an empty path asks for a check too
        out = self.s.main("score", fresh, "--quality-from", good, ref, "--quality-check", "")[1]
        self.assertIn("QUALITY REFERENCE CHECK NONE (", out)
        self.assertNotIn("SAME QUALITY PASS", out)
        for size in ((1, 1), (59, 40), (61, 40)):  # only the 60 and 40 first items, all identical, replace the limit
            folder = self.quality_run(f"q-check-size{size[0]}", "lesto-ref", "cbbe3862", size)
            out = self.s.main("score", dest, "--quality-check", folder)[1]
            self.assertIn("QUALITY REFERENCE CHECK NONE (", out, size)
            self.assertIn("SAME QUALITY NONE (quality reference check not made)", out, size)

    def test_quality_run_of_another_cell_is_refused(self):
        n = (40, 30)
        ref = self.quality_run("r-ref", "lesto-ref", "8b423021", n)
        dest = self.copy("unlabelled")
        for i, edit in enumerate(({"engine": "lesto-drafter"}, {"lesto_sha": "8b423021"}, {"env": {}}, {"checkpoint_fingerprint": "0" * 64},
                                  {"drafter_fingerprint": None}, {"quality_method": 2}, {"quality_method": "absent"})):
            folder = self.quality_run(f"r-o-{i}", "lesto-opt-shortlist", "cbbe3862", n, meta=edit)
            out = self.s.main("score", dest, "--quality-from", folder, ref)[1]
            self.assertIn("SAME QUALITY NONE (", out, edit)
            self.assertNotIn("SAME QUALITY PASS", out, edit)

    def test_quality_method_table(self):
        new = self.quality_run("t-new", "lesto-opt-shortlist", "cbbe3862", (4, 4))
        for i, (edit, same) in enumerate((({"tool_sha256": QUALITY_TOOL_0302, "quality_method": "absent"}, True),
                                          ({"tool_sha256": QUALITY_TOOL_0310, "quality_method": "absent"}, True),
                                          ({"tool_sha256": "d" * 64, "quality_method": "absent"}, False),
                                          ({"quality_method": 2}, False), ({"quality_method": True}, False), ({"quality_method": "1"}, False))):
            ref = self.quality_run(f"t-ref-{i}", "lesto-ref", "8b423021", (4, 4), meta=edit)
            problem = quality.same_method_problem(str(new), str(ref))
            self.assertEqual(problem is None, same, (edit, problem))
        self.assertEqual(quality.QUALITY_METHOD, 1)


class OtherRuns(unittest.TestCase):
    def setUp(self):
        self.s = Setup()
        self.addCleanup(self.s.close)

    def test_refused_before_any_server(self):
        for argv in (["--checkpoint", "standard"], ["--optin", "none", "--quality-from", "a", "b"], ["--optin", "none", "--quality-check", "a"]):
            rc, out, folder = self.s.run("refused", *argv)
            self.assertEqual(rc, 2, argv)
            self.assertFalse(folder.exists(), argv)
        self.assertEqual(self.s.starts(), [])

    def test_smoke(self):
        rc, out, folder = self.s.run("smoke", "--smoke")
        self.assertEqual(rc, 0, out[-3000:])
        self.assertEqual(self.s.starts()[:6], list(LONG[0] + MIXED[0]))  # token counting may start one more server
        self.assertEqual(report(folder)[0], "SMOKE: not a result")
        speed = lines_with(folder, "SPEED ")
        self.assertEqual((len(speed), len([x for x in speed if "NO VERDICT (smoke)" in x])), (6, 6))
        self.assertIn("EXACT NONE D (smoke: 18 of 18 turns served were identical)", report(folder))
        self.assertNotIn("PASS", "\n".join(report(folder)))
        before = (folder / "report.txt").read_text()
        rc, out = self.s.main("score", folder)
        self.assertEqual((rc, out), (0, before))

    def test_failed_power_read_then_reread_on_the_standard_checkpoint(self):
        def fail(*a, **k):
            raise bench.CouldNotMeasure("power: log exited 1")
        self.s.power(fail)
        rc, out, folder = self.s.run("two", "--checkpoint", "standard", "--optin", "none")
        self.assertEqual(rc, 2, out[-3000:])
        meta = meta_of(folder)
        self.assertEqual("".join(self.s.starts())[:60], "".join(o.replace("O", "") for u in range(10) for o in (LONG[2 * u], LONG[2 * u + 1], MIXED[u])))
        speed = lines_with(folder, "SPEED ")
        self.assertEqual((len(speed), len([x for x in speed if "NO VERDICT (power not read); not a result: " in x])), (3, 3))
        self.assertEqual(len(lines_with(folder, "EXACT PASS D")), 1)
        self.assertNotIn("with the same Latin-script head", "\n".join(report(folder)))
        self.assertNotIn("SAME QUALITY", "\n".join(report(folder)))
        n = len(self.s.starts())
        rc, out = self.s.main("power-reread", folder)  # it fails again: the run is unchanged
        self.assertEqual(rc, 2)
        self.assertEqual(meta_of(folder)["power_read"], False)
        cells = meta["servings"]["2"]["cells"].values()
        t0, t1 = min(c["t0_ms"] for c in cells), max(c["t1_ms"] for c in cells)
        self.s.power(lambda a, b, *x, **k: [(a * 1000, 2, 0, 90000), (t0 - 0.5, 2, 0, 30000), (t1 + 0.5, 2, 0, 90000)])
        rc, out = self.s.main("power-reread", folder)
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(self.s.starts()), n)  # nothing was served
        meta = meta_of(folder)
        self.assertIs(meta["power_read"], True)
        self.assertEqual([g for g, s in meta["servings"].items() if any(c["power"]["state"] == "capped" for c in s["cells"].values())], ["2"])
        self.assertNotIn("power not read", "\n".join(report(folder)))
        self.assertEqual(self.s.main("score", folder)[1], (folder / "report.txt").read_text())

    def test_a_failure_stops_the_run_without_a_verdict(self):
        for name, knobs in (("log", {"drop_lines": [WIDE]}), ("head", {"drop_lines_D": [LOW_RANK]}), ("opt-head", {"drop_lines_O": [LOW_RANK]}), ("prompt", {"D": ["--prompt-offset", "3"]}), ("crash", {"D": ["--crash-at", "2"]}),
                            ("start", {"O": ["--fail-load"]}), ("cache", {"D": ["--log-line", "Hot prefix cache: ENABLED (capacity=8, mem-cap=512.0 MB)"],
                                                                         "drop_lines": []})):
            with self.subTest(name):
                self.s.knobs(**knobs)
                before = len(self.s.starts())
                rc, out, folder = self.s.run(name)
                self.assertEqual(rc, 2, out[-1500:])
                self.assertLessEqual(len(self.s.starts()) - before, 3)  # stopped in the first unit
                cell, line = {"log": ("O", WIDE), "head": ("D", LOW_RANK), "opt-head": ("O", LOW_RANK)}.get(name, (None, ""))
                if cell:  # that cell started last, and its missing line is the reason given
                    self.assertEqual(self.s.starts()[-1], cell)
                    self.assertIn(line, out)
                for word in ("FASTER", "SLOWER", "LEVEL", "EXACT PASS"):
                    self.assertNotIn(word, out)
                rc, out = self.s.main("score", folder)
                self.assertEqual(rc, 2)
                self.assertNotIn("EXACT PASS", out)

    def test_an_existing_folder_is_never_overwritten(self):
        (self.s.dir / "there").mkdir()
        rc, out, folder = self.s.run("there")
        self.assertEqual((rc, list(folder.iterdir()), self.s.starts()), (2, [], []))


if __name__ == "__main__":
    unittest.main()
