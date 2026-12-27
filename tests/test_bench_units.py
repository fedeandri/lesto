#!/usr/bin/env python3
"""scripts/bench.py method 4 (paired serving units) against a fake server; no model, no GPU. Run: python3 tests/test_bench_units.py"""
import contextlib
import importlib.util
import io
import json
import math
import random
import re
import socket
import statistics
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.START_POLL_S = 0.05
POWER_LOG_DELAY_S = getattr(bench, "POWER_LOG_DELAY_S", 0)
bench.POWER_LOG_DELAY_S = 0  # only fake-clock jobs use the real interval
bench.find_macmon = lambda: None
bench.machine_state = lambda: {"chip": "Fake M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "26.7.2"}
bench.swap_used = lambda: 0
bench.thermal_pressure = lambda: 0
FAKE = ROOT / "tests" / "bench_fake_server.py"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def conv(lang, size, i, unit):
    return {"id": f"{lang}-{size}-{i:02d}", "lang": lang, "size": size, "unit": unit,
            "messages": [{"role": "system", "content": "Answer only from the text."}, {"role": "user", "content": f"{lang} {size} text {i}"}],
            "followups": ["Why?", "What is missing?"]}


def set_80_rows():
    """The general-80 plan as file rows, in serving order."""
    rows, nxt = [], {}
    for g in range(bench.UNIT_COUNT):
        kind, index = bench.unit_kind(g)
        lang = "en" if index % 2 == 0 else "it"
        shape = bench.MIXED_SHAPE if kind == "mixed" else (("16k", 1),)
        for size, n in shape:
            for _ in range(n):
                i = nxt.get((lang, size), 0)
                nxt[(lang, size)] = i + 1
                rows.append(conv(lang, size, i, g))
    return rows


def write_set(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "conversations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return folder


class StubClock:
    """A TimedClock stand-in: busy_median(t0, t1) answers from mhz(t0), 1578 MHz by default."""
    mhz = staticmethod(lambda t0: 1578.0)

    def __init__(self, _path):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def busy_median(self, t0, t1):
        return StubClock.mhz(t0)


class JobClock:
    """Wall time and local servers for jobs that exercise the full log delivery delay without sleeping."""
    start = 1_800_000_000

    def __init__(self, serving_s=60, tokenize_s=0):
        self.now = self.start
        self.serving_s, self.tokenize_s = serving_s, tokenize_s
        self.tokenizations = []

    def time(self):
        return self.now

    monotonic = time

    def sleep(self, seconds):
        self.now += seconds

    def server(self, name, command, port, log_path, env):
        log_path.touch()
        return contextlib.nullcontext(SimpleNamespace(model="fake"))

    def post(self, port, model, messages, *args, **kwargs):
        # Two cells, each with three turns per conversation and one or five conversations.
        self.sleep(self.serving_s / (6 if "16k" in messages[1]["content"] else 30))
        return dict(text="ok", tokens=30, prompt_tokens=100, cached_tokens=0, events=10,
                    first_event_text="o", event_times=list(range(1, 11)))

    def count_tokens(self, port, records):
        self.tokenizations.append(self.now)
        self.sleep(self.tokenize_s)
        for record in records:
            record["first_event_tokens"] = 1


class FakeFollower:
    """A started budget follower. With a list, latest() returns its next budget (the last one repeats; cycle=True starts the
    list again); with None, it returns what prime() gave. alive is fixed."""

    def __init__(self, budgets=None, cycle=False, alive=True):
        self.budgets, self.cycle, self.is_alive = budgets, cycle, alive
        self.reads, self.primed, self.stopped = 0, "unprimed", False

    def prime(self, budget):
        self.primed = budget

    def latest(self):
        if self.budgets is None:
            return self.primed
        i = self.reads % len(self.budgets) if self.cycle else min(self.reads, len(self.budgets) - 1)
        self.reads += 1
        return self.budgets[i]

    def alive(self):
        """alive: a bool, or an int: alive until that many latest() reads have been made."""
        return self.is_alive if isinstance(self.is_alive, bool) else self.reads < self.is_alive

    def stop(self):
        self.stopped = True


CPMS = ("ApplePPMPolicyCPMS::setDetailedThermalPowerBudget:setDetailedThermalPowerBudget: "
        "clientId {c}, details {d}, Thermal Budget {b}")


class GateTests(unittest.TestCase):
    """Method 4 revision 1's budget gate, without a log stream."""

    def test_parse_budget_line(self):
        rec = lambda c, d, b: json.dumps({"timestamp": "2026-12-16 18:04:20.000000+0100", "eventMessage": CPMS.format(c=c, d=d, b=b)})
        self.assertEqual(bench.parse_budget_line(rec(2, 0, 36807)), 36807)
        self.assertEqual(bench.parse_budget_line(rec(2, 0, 36807) + "\n"), 36807)
        up = json.dumps({"timestamp": "2026-12-16 22:07:55.030461+0100", "eventMessage": "[22159.865876]: " + CPMS.format(c=2, d=0, b=86151)})
        self.assertEqual(bench.parse_budget_line(up), 86151)  # the kernel's uptime prefix, seen on the M4 2026-12-16
        for bad in ("[22159]: ", "[2.5] ", "x[1.5]: ", "[1.5]: [1.5]: "):
            with self.subTest(bad):
                self.assertIsNone(bench.parse_budget_line(json.dumps({"eventMessage": bad + CPMS.format(c=2, d=0, b=5)})))
        for line in (rec(1, 0, 5000), rec(2, 3, 5000), "Filtering the log data using \"process == kernel\"", "[1, 2]",
                     json.dumps({"eventMessage": 7}), json.dumps({"eventMessage": CPMS.format(c=2, d=0, b=1) + " more"}), ""):
            with self.subTest(line):
                self.assertIsNone(bench.parse_budget_line(line))

    def test_newest_budget(self):
        self.assertEqual(bench.newest_budget([(1.0, 2, 0, 30000), (2.0, 1, 0, 9), (3.0, 2, 0, 50000), (4.0, 2, 3, 7)]), 50000)
        self.assertIsNone(bench.newest_budget([(1.0, 1, 0, 9)]))
        self.assertIsNone(bench.newest_budget([]))

    def clock(self):
        t = [0.0]
        return t, (lambda: t[0]), (lambda s: t.__setitem__(0, t[0] + s))

    def test_gate_passes_at_once_and_after_a_wait(self):
        t, now, sleep = self.clock()
        res = bench.budget_gate(FakeFollower([50000]), 100, sleep=sleep, now=now)
        self.assertEqual(res, {"budget_start": 50000, "budget_end": 50000, "waited_s": 0.0, "ok": True})
        t, now, sleep = self.clock()
        res = bench.budget_gate(FakeFollower([30000, 45000, 49999, 50000]), 100, sleep=sleep, now=now)
        self.assertEqual((res["budget_start"], res["budget_end"], res["ok"]), (30000, 50000, True))
        self.assertAlmostEqual(res["waited_s"], 3 * bench.GATE_POLL_S)

    def test_revision_4_gate_is_50000_mw(self):
        self.assertEqual((bench.UNITS_METHOD_REVISION, bench.GATE_MW, bench.GATE_WAIT_TOTAL_S), (4, 50000, 1620))
        t, now, sleep = self.clock()  # revision 2's 45,000 no longer passes
        res = bench.budget_gate(FakeFollower([45000, 50000]), 100, sleep=sleep, now=now)
        self.assertEqual((res["budget_start"], res["budget_end"], res["ok"]), (45000, 50000, True))
        self.assertAlmostEqual(res["waited_s"], bench.GATE_POLL_S)

    def test_no_budget_in_force_passes(self):
        t, now, sleep = self.clock()
        self.assertEqual(bench.budget_gate(FakeFollower([None]), 100, sleep=sleep, now=now),
                         {"budget_start": None, "budget_end": None, "waited_s": 0.0, "ok": True})

    def test_a_held_budget_is_still_in_force(self):
        """The kernel logs nothing while a budget holds: an old record under the line keeps the gate closed."""
        t, now, sleep = self.clock()
        res = bench.budget_gate(FakeFollower([36217]), 30, sleep=sleep, now=now)
        self.assertEqual((res["budget_end"], res["ok"], res["waited_s"]), (36217, False, 30.0))

    def test_a_read_at_the_deadline_does_not_pass(self):
        t, now, sleep = self.clock()
        res = bench.budget_gate(FakeFollower([30000, 50000]), bench.GATE_POLL_S, sleep=sleep, now=now)
        self.assertEqual((res["budget_end"], res["ok"]), (50000, False))

    def test_a_stopped_stream_fails_the_gate(self):
        t, now, sleep = self.clock()
        with self.assertRaises(bench.CouldNotMeasure):
            bench.budget_gate(FakeFollower([30000], alive=False), 100, sleep=sleep, now=now)
        with self.assertRaises(bench.CouldNotMeasure):  # checked before the first read too: a dead stream holds its last budget
            bench.budget_gate(FakeFollower([50000], alive=False), 100, sleep=sleep, now=now)
        t, now, sleep = self.clock()
        with self.assertRaises(bench.CouldNotMeasure) as cm:  # stopped during the wait: its next value, a passing one, never passes
            bench.budget_gate(FakeFollower([30000, 50000], alive=2), 100, sleep=sleep, now=now)  # dies as it gives 50000
        self.assertEqual(cm.exception.waited_s, bench.GATE_POLL_S)  # the interrupted wait, for the job's total

    def test_a_spent_allowance_passes_nothing(self):
        for left in (0, -1):
            t, now, sleep = self.clock()
            res = bench.budget_gate(FakeFollower([50000]), left, sleep=sleep, now=now)
            self.assertEqual((res["budget_end"], res["ok"]), (50000, False))

    def test_follower_reads_the_stream(self):
        lines = ["Filtering the log data using \"...\"\n",
                 json.dumps({"eventMessage": CPMS.format(c=2, d=0, b=36000)}) + "\n",
                 json.dumps({"eventMessage": CPMS.format(c=1, d=0, b=9)}) + "\n"]

        class Proc:
            def __init__(self, argv, **kw):
                Proc.argv, self.stdout, self.code = argv, iter(lines), None

            def poll(self):
                return self.code

            def terminate(self):
                self.code = -15

            def wait(self, timeout=None):
                return self.code
        f = bench.BudgetFollower(popen=Proc)
        self.assertIsNone(f.latest())
        f.prime(90000)
        self.assertEqual(f.latest(), 90000)  # primed: the budget in force before the stream started
        f.start()
        for _ in range(200):
            if f.ended:
                break
            time.sleep(0.01)
        self.assertEqual(f.latest(), 36000)
        f.prime(90000)
        self.assertEqual(f.latest(), 36000)  # a streamed record is newer than any primed one
        self.assertFalse(f.alive())  # the stream ended
        self.assertEqual(Proc.argv[:4], ["/usr/bin/log", "stream", "--style", "ndjson"])
        self.assertIn(bench.POWER_PREDICATE, Proc.argv)
        f.stop()


class PlanTests(unittest.TestCase):
    def test_global_order_is_three_16k_then_one_mixed_ten_times(self):
        kinds = [bench.unit_kind(g) for g in range(40)]
        self.assertEqual([g for g in range(40) if kinds[g][0] == "mixed"], list(range(3, 40, 4)))
        self.assertEqual([k[1] for k in kinds if k[0] == "16k"], list(range(30)))
        self.assertEqual([k[1] for k in kinds if k[0] == "mixed"], list(range(10)))
        for g in range(40):
            self.assertEqual(bench.unit_global(*kinds[g]), g)

    def test_abba_order_each_cell_first_in_half(self):
        self.assertEqual([bench.r_first(i) for i in range(4)], [True, False, False, True])
        self.assertEqual(sum(bench.r_first(i) for i in range(30)), 15)
        self.assertEqual(sum(bench.r_first(i) for i in range(10)), 5)
        self.assertEqual([bench.r_first(i) for i in (8, 9, 28, 29)], [True, False, True, False])

    def test_load_accepts_the_plan(self):
        with tempfile.TemporaryDirectory() as d:
            units, sha = bench.load_unit_set(write_set(Path(d), set_80_rows()))
        self.assertEqual(len(units), 40)
        self.assertEqual([c["size"] for c in units[3]["convs"]], ["1k", "1k", "1k", "8k", "8k"])
        self.assertEqual([c["id"] for c in units[3]["convs"]], ["en-1k-00", "en-1k-01", "en-1k-02", "en-8k-00", "en-8k-01"])
        self.assertEqual([c["id"] for c in units[7]["convs"]][0], "it-1k-00")
        self.assertEqual(units[0]["convs"][0]["id"], "en-16k-00")
        self.assertEqual(units[1]["convs"][0]["id"], "it-16k-00")
        self.assertEqual(units[38]["convs"][0]["id"], "it-16k-14")
        self.assertEqual(len(sha), 64)

    def test_load_refuses_a_wrong_unit_an_order_or_a_shape(self):
        rows = set_80_rows()
        bad_unit = [dict(r) for r in rows]
        bad_unit[0]["unit"] = 1
        swapped = list(rows)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        no_block = [dict(r, block=1) for r in rows]
        short = rows[:-1]
        for name, case in (("unit", bad_unit), ("order", swapped), ("keys", no_block), ("short", short)):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                with self.assertRaises(bench.CouldNotMeasure):
                    bench.load_unit_set(write_set(Path(d), case))

    def test_served_units(self):
        self.assertEqual(bench.served_units("both", False), list(range(40)))
        self.assertEqual(bench.served_units("mixed", False), list(range(3, 40, 4)))
        self.assertEqual(len(bench.served_units("16k", False)), 30)
        self.assertEqual(bench.served_units("both", True), [0])
        self.assertEqual(bench.served_units("both", "7"), [7])


class StatTests(unittest.TestCase):
    def test_trimmed_mean_drops_floor_40_percent_each_end(self):
        self.assertEqual(bench.trimmed_mean([1, 2, 3, 4, 100]), 3)  # floor(2.0) = 2 from each end
        self.assertEqual(bench.trimmed_mean([5, 1, 9, 3]), 4)  # floor(1.6) = 1
        self.assertEqual(bench.trimmed_mean([7]), 7)
        self.assertEqual(bench.trimmed_mean([1, 2]), 1.5)
        self.assertIsNone(bench.trimmed_mean([]))

    def test_unit_bootstrap_is_seeded_and_reads_order_statistics(self):
        groups = [[random.Random(i).gauss(0, 1) for _ in range(3)] for i in range(12)]
        lo, hi, sd = bench.unit_bootstrap(groups)
        rng = random.Random(0)
        draws = sorted(bench.trimmed_mean([x for g in rng.choices(groups, k=12) for x in g]) for _ in range(2000))
        self.assertEqual((lo, hi), (draws[49], draws[1949]))
        self.assertAlmostEqual(sd, statistics.pstdev(draws))
        self.assertEqual(bench.unit_bootstrap(groups), (lo, hi, sd))

    def test_order_change_averages_each_orders_trimmed_mean(self):
        groups = [[1.0, 2.0, 9.0], [0.0], [5.0, 5.0], [7.0]]
        # order True pools 1, 2, 9, 5, 5: two dropped from each end leaves 5; order False pools 0, 7: none dropped, 3.5
        self.assertAlmostEqual(bench.order_change(groups, [True, False, True, False]), (5.0 + 3.5) / 2)
        self.assertAlmostEqual(bench.order_change(groups, [True] * 4), bench.trimmed_mean([1.0, 2.0, 9.0, 0.0, 5.0, 5.0, 7.0]))
        self.assertIsNone(bench.order_change([[], []], [True, False]))
        self.assertIsNone(bench.order_change([[1.0], []], [True, False]))  # one order alone never stands for the set
        with self.assertRaises(ValueError):
            bench.order_change(groups, [True])

    def test_stratified_bootstrap_resamples_each_order_on_its_own(self):
        groups = [[random.Random(i).gauss(0, 1) for _ in range(3)] for i in range(10)]
        strata = [True, False, False, True, True, False, False, True, True, False]  # r_first over mixed indices 0 to 9
        lo, hi, sd = bench.unit_bootstrap(groups, seed=0, strata=strata)
        a = [g for g, s in zip(groups, strata) if s]
        b = [g for g, s in zip(groups, strata) if not s]
        ta = bench.trimmed_mean([x for g in a for x in g])
        tb = bench.trimmed_mean([x for g in b for x in g])
        c = math.sqrt(5 / 4)
        rng = random.Random(0)
        draws = []
        for _ in range(2000):
            sa = bench.trimmed_mean([x for g in rng.choices(a, k=5) for x in g])
            sb = bench.trimmed_mean([x for g in rng.choices(b, k=5) for x in g])
            draws.append((ta + c * (sa - ta) + tb + c * (sb - tb)) / 2)
        draws.sort()
        self.assertEqual((lo, hi), (draws[49], draws[1949]))
        self.assertAlmostEqual(sd, statistics.pstdev(draws))
        with self.assertRaises(ValueError):
            bench.unit_bootstrap(groups, strata=strata[:-1])
        with self.assertRaises(ValueError):  # one unit in an order: no rescale and no spread to resample
            bench.unit_bootstrap(groups[:3], strata=[True, False, False])

    def test_stratified_bootstrap_sd_matches_a_known_sd(self):
        """The small-sample rescale: over many simulated A/A lines of 5 units an order (each unit 6 turns, turn noise of sd 0.1
        with a small unit effect of sd 0.02, an A/A's mix), the bootstrap sd averages near the sd of the set change across the
        simulated lines, where the unrescaled draws (the same draws over sqrt(5 / 4)) read about 0.9 of it. Where unit effects
        dominate instead, the trimmed mean's own bootstrap already reads high and the rescale errs wide (a larger floor), never
        narrow."""
        strata = [bench.r_first(i) for i in range(10)]

        def line(rng):
            return [[u + rng.gauss(0, 0.1) for _ in range(6)] for u in (rng.gauss(0, 0.02) for _ in range(10))]
        rng = random.Random(7)
        true_sd = statistics.pstdev(bench.order_change(line(rng), strata) for _ in range(4000))
        boot = [bench.unit_bootstrap(line(rng), seed=k, strata=strata)[2] for k in range(80)]
        ratio = statistics.mean(boot) / true_sd
        self.assertGreater(ratio, 0.94, ratio)
        self.assertLess(ratio, 1.08, ratio)
        self.assertLess(ratio / math.sqrt(5 / 4), 0.94)  # without the rescale the floor would read narrow

    def test_stratified_bootstrap_keeps_a_balanced_order_shift_out_of_the_sd(self):
        # every R-first unit reads -0.4, every C-first unit +0.4, plus a little noise: the pooled mean is 0
        strata = [bench.r_first(i) for i in range(10)]
        groups = [[(-0.4 if s else 0.4) + random.Random(i).gauss(0, 0.02) for _ in range(6)] for i, s in enumerate(strata)]
        _, _, sd_plain = bench.unit_bootstrap(groups)
        _, _, sd_strat = bench.unit_bootstrap(groups, strata=strata)
        self.assertGreater(sd_plain, 0.1)
        self.assertLess(sd_strat, 0.02)

    def test_floor_minimum(self):
        self.assertEqual(bench.aa_floor({"change": 0, "lo": -0.01, "hi": 0.02}), 0.10)
        self.assertEqual(bench.aa_floor({"change": 0, "lo": -0.25, "hi": 0.12}), 0.25)
        self.assertIsNone(bench.aa_floor({"none": "x"}))

    def test_spread_factor_ratio(self):
        self.assertEqual(bench.spread_factor_ratio([1, 2, 3], [1, 2, 3]), (1.0, None))
        self.assertEqual(bench.spread_factor_ratio([1, 1], [1, 1]), (1.0, None))
        self.assertEqual(bench.spread_factor_ratio([1, 2], [1, 1]), (None, "spread factor undefined"))
        self.assertAlmostEqual(bench.spread_factor_ratio([0, 4], [0, 2])[0], 2.0)
        self.assertEqual(bench.spread_factor_ratio([0, 1], [0, 2])[0], 1.0)


class PowerTests(unittest.TestCase):
    EVENT = "ApplePPMPolicyCPMS::setDetailedThermalPowerBudget:setDetailedThermalPowerBudget: clientId {c}, details {d}, Thermal Budget {b}"

    def rec(self, stamp, b, c=2, d=0):
        return json.dumps({"timestamp": stamp, "eventMessage": self.EVENT.format(c=c, d=d, b=b), "process": "kernel"})

    def test_complete_read(self):
        text = "\n".join([self.rec("2026-12-16 10:00:00.000000+0100", 30000), self.rec("2026-12-16 10:00:01.500000+0100", 90000, d=7),
                          '{"count":2,"finished":1}']) + "\n"
        recs = bench.parse_power_ndjson(text)
        t0 = datetime(2026, 12, 16, 9, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
        self.assertEqual(recs, [(t0, 2, 0, 30000), (t0 + 1500, 2, 7, 90000)])

    def test_uptime_prefix(self):
        line = json.dumps({"timestamp": "2026-12-16 22:07:55.030461+0100", "eventMessage": "[22159.865876]: " + self.EVENT.format(c=2, d=0, b=86151)})
        recs = bench.parse_power_ndjson(line + '\n{"count":1,"finished":1}\n')
        self.assertEqual([r[1:] for r in recs], [(2, 0, 86151)])

    def test_refuses_a_partial_read(self):
        good = self.rec("2026-12-16 10:00:00.000000+0100", 30000)
        for name, text in (("no count", good + "\n"), ("count differs", good + '\n{"count":2,"finished":1}\n'),
                           ("other form", self.rec("2026-12-16 10:00:00.000000+0100", 3).replace("Thermal Budget", "Budget") + '\n{"count":1,"finished":1}\n'),
                           ("stamp", self.rec("2026-12-16 10:00:00+0100", 3) + '\n{"count":1,"finished":1}\n'), ("empty", "")):
            with self.subTest(name), self.assertRaises(bench.CouldNotMeasure):
                bench.parse_power_ndjson(text)

    def test_window_states(self):
        recs = [(1000, 2, 0, 30000), (2000, 2, 0, 80000), (2500, 2, 5, 1000)]
        self.assertEqual(bench.power_window(recs, 0, 500)["state"], "free")  # before the first record none is in force
        self.assertEqual(bench.power_window(recs, 1000, 2000)["state"], "capped")
        self.assertEqual(bench.power_window(recs, 1000, 3000)["state"], "capped")  # exactly half
        self.assertEqual(bench.power_window(recs, 1500, 4000)["state"], "touched")
        self.assertEqual(bench.power_window(recs, 2000, 4000)["state"], "free")  # other details never decide
        self.assertEqual(bench.power_window(recs, 1500, 1500)["state"], "capped")  # zero length: the budget at t0

    def test_read_refuses_a_failed_log(self):
        with self.assertRaises(bench.CouldNotMeasure):
            bench.read_power_log(1765900000, 1765900100, run=lambda argv: (1, ""))
        seen = []
        bench.read_power_log(1765900000, 1765900100, run=lambda argv: (seen.append(argv), (0, '{"count":0,"finished":1}\n'))[1])
        self.assertEqual(seen[0][:2], ["/usr/bin/log", "show"])
        self.assertEqual(seen[0][-1], bench.POWER_PREDICATE)
        self.assertIn("ndjson", seen[0])


class ClockTests(unittest.TestCase):
    def test_unit_clock_flag(self):
        self.assertIsNone(bench.unit_clock_flag(1578, 1570, "R", "C"))
        self.assertTrue(bench.unit_clock_flag(1578, 1550, "R", "C").startswith("CLOCK FLAG"))
        self.assertEqual(bench.unit_clock_flag(None, 1550, "R", "C"), "CLOCK not read (R)")

    def test_timed_clock_busy_only(self):
        c = bench.TimedClock(None)
        for t, mhz, active in ((10, 1000, 0.1), (20, 1578, 0.9), (30, 1500, 0.6), (40, 1400, 1.0)):
            c.add({"mhz": mhz, "active": active}, t_ms=t)
        self.assertEqual(c.busy_median(0, 30), 1539)
        self.assertIsNone(c.busy_median(0, 15))
        for bad in ({"mhz": float("nan"), "active": 0.9}, {"mhz": 0.0, "active": 0.9}, {"mhz": 1578.0, "active": 2.0}):
            c.add(bad, t_ms=25)
        self.assertEqual(c.busy_median(0, 30), 1539)  # readings that are not real are never counted

    def test_drafter_attempts(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "s.log"
            log.write_text("  [spec-stats] mode=drafter attempts=12 accepts=3\n  > \"  [spec-stats] mode=drafter attempts=99 \"\n")
            self.assertEqual(bench.drafter_attempts(log, 0), 12)
            log.write_text("[spec-stats] mode=drafter attempts=12 x\n")
            self.assertIsNone(bench.drafter_attempts(log, 0))


def synth_meta(job="aa", units=range(40), flagged=(), **over):
    servings = {}
    for g in units:
        servings[str(g)] = [{"serving": 0, "order": ["R", "C"], "cells": {}, "clock_flag": "CLOCK FLAG x" if g in flagged else None, "power_flag": False}]
    meta = {"method": 4, "job": job, "units": sorted(units), "servings": servings}
    meta.update(over)
    return meta


def synth_turns(meta, cand, change_of, seed=0):
    """Turns for every served unit: R at 100 tok/s, cand at 100 x (1 + change/100)."""
    rng = random.Random(seed)
    out = []
    for g in meta["units"]:
        kind, _ = bench.unit_kind(g)
        sizes = ["1k", "1k", "1k", "8k", "8k"] if kind == "mixed" else ["16k"]
        for slot, size in enumerate(sizes):
            for turn in (1, 2, 3):
                ch = change_of(g, slot, turn, size, rng)
                base = {"unit": g, "slot": slot, "turn": turn, "size": size, "serving": 0, "conv": f"c{g}-{slot}", "sha256": "x"}
                out.append(dict(base, cell="R", decode_tok_s=100.0))
                out.append(dict(base, cell=cand, decode_tok_s=None if ch is None else 100.0 * (1 + ch / 100)))
    return out


class ScoreTests(unittest.TestCase):
    def test_line_needs_90_percent_paired(self):
        meta = synth_meta()
        turns = synth_turns(meta, "R2", lambda g, s, t, z, rng: None if (z == "16k" and g % 5 == 0) else rng.gauss(0, 0.2))
        ln = bench.score_line(meta, turns, "R2", "16k", "all", aa_rule=True)
        self.assertTrue(ln["none"].startswith("paired turns: "))
        self.assertIn("change", bench.score_line(meta, turns, "R2", "1k", "all", aa_rule=True))

    def test_keep_rules(self):
        meta = synth_meta(flagged=(0, 1, 2, 4, 5))  # five of 30 16k units flagged
        turns = synth_turns(meta, "R2", lambda *a: a[-1].gauss(0, 0.2))
        self.assertEqual(bench.score_line(meta, turns, "R2", "16k", "all", aa_rule=True)["none"], "units kept: 25 of 30")
        meta = synth_meta(flagged=(0, 1, 2, 4))
        self.assertIn("change", bench.score_line(meta, turns, "R2", "16k", "all", aa_rule=True))
        # revision 2: a candidate keeps a length at the A/A's 85% too (the drop certificate is units_report's)
        cturns = synth_turns(meta, "C", lambda *a: a[-1].gauss(0, 0.2))
        self.assertIn("change", bench.score_line(meta, cturns, "C", "16k", "all", aa_rule=False))
        meta5 = synth_meta(flagged=(0, 1, 2, 4, 5))
        self.assertEqual(bench.score_line(meta5, cturns, "C", "16k", "all", aa_rule=False)["none"], "units flagged: 5 of 30")
        self.assertEqual(bench.kind_dropped(meta5, "16k")[1], [0, 1, 2, 4, 5])
        self.assertIn("change", bench.score_line(meta, turns, "R2", "1k", "all", aa_rule=False))

    def test_drop_certificate(self):
        # units' own gains spread from +1 to +6%: a clear FASTER at floor 0.5 whatever two dropped units would read in that range
        cand = synth_meta(job="pair", flagged=(0, 1))
        cturns = synth_turns(cand, "C", lambda g, s, t, z, rng: 1 + 5 * (g % 7) / 6 + rng.gauss(0, 0.1))
        ln = bench.score_line(cand, cturns, "C", "16k", "all", aa_rule=False)
        dropped = bench.kind_dropped(cand, "16k")[1]
        fills = dict(bench.drop_fills(ln, dropped))
        self.assertLess(fills["lowest"], ln["change"])
        self.assertGreater(fills["highest"], ln["change"])
        self.assertEqual(bench.drop_certificate(ln, dropped, 0.5, "FASTER"), [])
        self.assertEqual(bench.drop_certificate(ln, [], 0.5, "SLOWER"), [])  # nothing dropped: nothing to certify
        # the bound holds for any dropped values within the kept range place by place: 300 random fills land between the two
        at = {}
        for g in ln["groups"]:
            for s, t, c in ln["groups"][g]:
                at.setdefault((s, t), []).append(c)
        kept = sorted(ln["groups"])
        base = [[c for _, _, c in ln["groups"][g]] for g in kept]
        orders = [bench.r_first(bench.unit_kind(g)[1]) for g in kept + list(dropped)]
        rng = random.Random(5)
        for _ in range(300):
            fill = [[rng.uniform(min(v), max(v)) for _, v in sorted(at.items())] for _ in dropped]
            m = bench.order_change(base + fill, orders)
            self.assertTrue(fills["lowest"] <= m <= fills["highest"], m)
        # a gain near the floor: the lowest fill pulls it under, so the dropped conversations could change the label
        near = synth_turns(cand, "C", lambda g, s, t, z, rng: (0.2 if g % 2 else 1.4) + rng.gauss(0, 0.05))
        ln2 = bench.score_line(cand, near, "C", "16k", "all", aa_rule=False)
        cfloor = ln2["change"] * 0.997  # FASTER on kept units, by 0.3% (the lowest fill moves the change about 0.7%)
        self.assertEqual(bench.line_word(ln2["change"], cfloor), "FASTER")
        out = bench.drop_certificate(ln2, dropped, cfloor, "FASTER")
        self.assertEqual(len(out), 1)
        self.assertRegex(out[0], r"^lowest fill WITHIN NOISE at [-+][0-9.]+%$")

    def test_drop_certificate_bounds_an_inner_unit(self):
        """A unit with the lowest own trimmed mean is not the lowest fill. Nine kept mixed-like units of
        three turns, one dropped; the dropped unit read as the middle kept unit must lie between the per-place fills."""
        triples = [[-0.9, -0.9, 0.9]] + [[-0.9, 0.0, 0.0]] * 2 + [[-0.9, 0.9, 0.9]] * 6
        groups = {g: [(0, t + 1, c) for t, c in enumerate(tr)] for g, tr in enumerate(triples)}
        orders = [bench.r_first(bench.unit_kind(g)[1]) for g in range(10)]
        ln = {"groups": groups, "change": bench.order_change(triples, orders[:9])}
        lo, hi = (c for _, c in bench.drop_fills(ln, [9]))
        inner = bench.order_change(triples + [[-0.9, 0.0, 0.0]], orders)
        self.assertLessEqual(lo, inner)
        self.assertLessEqual(inner, hi)
        # the fills are the per-place extremes, never a whole kept unit: the lowest is (-0.9, -0.9, 0.0), which no kept unit is,
        # and it reads under a copy of the unit with the lowest own trimmed mean (the first), which the bound above alone missed
        self.assertAlmostEqual(lo, bench.order_change(triples + [[-0.9, -0.9, 0.0]], orders))
        self.assertAlmostEqual(hi, bench.order_change(triples + [[-0.9, 0.9, 0.9]], orders))
        self.assertLess(lo, bench.order_change(triples + [triples[0]], orders))

    def test_arm_flag_split(self):
        self.assertAlmostEqual(bench.binom_two_sided(0, 6), 2 / 64)
        self.assertAlmostEqual(bench.binom_two_sided(6, 6), 2 / 64)
        self.assertEqual(bench.binom_two_sided(3, 6), 1.0)
        self.assertAlmostEqual(bench.binom_two_sided(1, 7), 2 * 8 / 128)

        def rec(r, c, flag=True):
            return {"cells": {"R": {"mhz": r}, "C": {"mhz": c}}, "clock_flag": "CLOCK FLAG R x C y" if flag else None}
        meta = {"servings": {"0": [rec(1578, 1540), rec(1578, 1578, False)], "1": [rec(1578, 1500)], "2": [rec(1500, 1578)],
                             "3": [{"cells": {}, "clock_flag": "CLOCK not read (C)"}]}}
        self.assertEqual(bench.arm_flag_split(meta, "C")[:2], (2, 3))
        six = {"servings": {str(g): [rec(1578, 1540)] for g in range(6)}}
        slower, n, p = bench.arm_flag_split(six, "C")
        self.assertEqual((slower, n), (6, 6))
        self.assertLessEqual(p, bench.ARM_FLAG_P)
        self.assertEqual(bench.arm_flag_split({"servings": {}}, "C"), (0, 0, 1.0))

    def test_final_serving_is_a_passing_retry_else_the_first(self):
        ok = {"serving": 1, "clock_flag": None, "power_flag": False}
        bad0 = {"serving": 0, "clock_flag": "CLOCK FLAG x", "power_flag": False}
        bad1 = {"serving": 1, "clock_flag": None, "power_flag": True}
        final = bench.final_servings({"servings": {"3": [bad0, ok], "7": [bad0, bad1], "11": [{"serving": 0}]}})
        self.assertEqual(final[3], (ok, True))
        self.assertEqual(final[7], (bad0, False))
        self.assertEqual(final[11][1], False)  # no guard fields: flagged

    def test_report_refused(self):
        for line in ("FAILED the GPU read 80.0 C", "NOT FINISHED (x)", "NO VERDICT (x)", "NOT MEASURED (x)", "DETERMINISM FAIL (x)"):
            self.assertTrue(bench.report_refused(["# head", line]), line)
        self.assertFalse(bench.report_refused(["16k NONE (units flagged: 1 of 30)", "WITHIN NOISE 1k +0.01%"]))

    def test_units_all_none(self):
        self.assertTrue(bench.units_all_none(["# head", "1k NONE (no A/A floor)", "ORDER 1k n/a", "16k NONE (x)", "HEADLINE NO (x)"]))
        self.assertTrue(bench.units_all_none(["A/A 1k NONE (units kept: 5 of 10)", "ORDER 1k n/a"]))
        self.assertFalse(bench.units_all_none(["16k NONE (units flagged: 1 of 30)", "WITHIN NOISE 1k +0.01%"]))
        self.assertFalse(bench.units_all_none(["A/A 1k NONE (x)", "A/A 8k -0.01% [-0.07, +0.02] sd 0.026 floor 0.10% units 10"]))
        self.assertFalse(bench.units_all_none(["SAME QUALITY NONE (env not recorded)", "FASTER 8k +0.48%"]))
        self.assertFalse(bench.units_all_none(["# head", "SMOKE: no verdicts"]))

    def test_dropped_job_without_turns_loads(self):
        # a job dropped before its first turn keeps its reason readable; only a clean finished job needs turns
        with tempfile.TemporaryDirectory() as d:
            meta = {"method": bench.UNITS_METHOD_VERSION, "finished_utc": "2026-12-16T00:00:00Z", "dropped": {"R": "server did not start"}}
            (Path(d) / "meta.json").write_text(json.dumps(meta))
            self.assertEqual(bench.load_units_run(d)[0]["dropped"], {"R": "server did not start"})
            (Path(d) / "meta.json").write_text(json.dumps(dict(meta, dropped={})))
            with self.assertRaises(bench.CouldNotMeasure):
                bench.load_units_run(d)

    def test_cold_and_warm_lines(self):
        meta = synth_meta()
        turns = synth_turns(meta, "C", lambda g, s, t, z, rng: 1.0 if t == 1 else 3.0)
        self.assertAlmostEqual(bench.score_line(meta, turns, "C", "8k", "cold", aa_rule=False)["change"], 1.0)
        self.assertAlmostEqual(bench.score_line(meta, turns, "C", "8k", "warm", aa_rule=False)["change"], 3.0)

    def test_spread_factor_narrow_near_one_spread_above(self):
        aa = synth_meta()
        aa_turns = synth_turns(aa, "R2", lambda *a: a[-1].gauss(0, 0.3), seed=1)
        donors, ctx_of, orders = bench.donor_units(aa, aa_turns, "16k")
        self.assertEqual(len(donors), 30)
        pair = synth_meta(job="pair")
        narrow = bench.score_line(pair, synth_turns(pair, "C", lambda *a: 0.5 + a[-1].gauss(0, 0.3), seed=2), "C", "16k", "all", aa_rule=False)
        wide = bench.score_line(pair, synth_turns(pair, "C", lambda *a: 0.5 + a[-1].gauss(0, 6.0), seed=3), "C", "16k", "all", aa_rule=False)
        f_narrow, _ = bench.spread_factor(narrow, donors, ctx_of, orders)
        f_wide, _ = bench.spread_factor(wide, donors, ctx_of, orders)
        self.assertLess(f_narrow, 1.75)  # an A/A-like candidate reads about 1.2 to 1.4
        self.assertGreater(f_wide, 2)
        self.assertEqual(bench.spread_factor(narrow, [], ctx_of, []), (None, "spread factor: no donor turns"))
        self.assertEqual(bench.spread_factor(narrow, donors, ctx_of, orders), (f_narrow, None))  # seeded: the same factor again

    def test_spread_factor_draws_only_for_the_lines_turns(self):
        """The generator's calls: per draw, per unit of T in global order, one donor choice, then one pool choice per turn of T
        the donor lacks, the donor drawn among those served in the unit's order. A cold line has one turn a unit, so a donor lacking turn 2 costs no pool draw."""
        aa = synth_meta()
        aa_turns = synth_turns(aa, "R2", lambda g, s, t, z, rng: None if t == 2 else rng.gauss(0, 0.3), seed=1)
        donors, ctx_of, orders = bench.donor_units(aa, aa_turns, "16k")
        pair = synth_meta(job="pair")
        # a candidate wide enough that the factor sits above the clamp of 1, so the comparison reads the raw ratio: an extra
        # generator call would change it
        cold = bench.score_line(pair, synth_turns(pair, "C", lambda *a: a[-1].gauss(0, 6.0), seed=2), "C", "16k", "cold", aa_rule=False)
        factor, _ = bench.spread_factor(cold, donors, ctx_of, orders)
        rng = random.Random(1)
        units = sorted(cold["groups"])
        a, b = [], []
        for _ in range(2000):
            x = {}
            for g in units:
                d = rng.choice([dd for dd, o in zip(donors, orders) if o == bench.r_first(bench.unit_kind(g)[1])])
                for s, t, _c in sorted(cold["groups"][g]):
                    x[(g, s, t)] = d[(s, t)]
            uo = [bench.r_first(bench.unit_kind(g)[1]) for g in units]
            a.append(bench.order_change([[c + x[(g, s, t)] for s, t, c in cold["groups"][g]] for g in units], uo))
            b.append(bench.order_change([[x[(g, s, t)] for s, t, _c in cold["groups"][g]] for g in units], uo))
        raw = statistics.pstdev(a) / statistics.pstdev(b)
        self.assertGreater(raw, 1.0)
        self.assertEqual(factor, raw)

    def test_spread_factor_fills_from_the_units_own_order(self):
        """A donor lacking a turn is filled from the pool of donors served in the unit's own order: R-first donors read -0.4 and
        C-first +0.4 with turn 2 missing everywhere, and the factor equals the replica that draws each fill from that order's
        pool (a pool mixing both orders would put the shift into the noise)."""
        aa = synth_meta()
        aa_turns = synth_turns(aa, "R2", lambda g, s, t, z, rng: None if t == 2 else
                               (-0.4 if bench.r_first(bench.unit_kind(g)[1]) else 0.4) + rng.gauss(0, 0.05), seed=1)
        donors, ctx_of, orders = bench.donor_units(aa, aa_turns, "16k")
        pair = synth_meta(job="pair")
        ln = bench.score_line(pair, synth_turns(pair, "C", lambda *a: a[-1].gauss(0, 6.0), seed=2), "C", "16k", "all", aa_rule=False)
        factor, _ = bench.spread_factor(ln, donors, ctx_of, orders)
        pool = {o: {} for o in (True, False)}
        for d, o in zip(donors, orders):
            for (s, t), v in sorted(d.items()):
                if ctx_of.get((s, t)) == "16k":
                    pool[o].setdefault(t, []).append(v)
        flat = {o: [v for d, o2 in zip(donors, orders) if o2 == o for (s, t), v in sorted(d.items()) if ctx_of.get((s, t)) == "16k"]
                for o in (True, False)}
        rng = random.Random(1)
        units = sorted(ln["groups"])
        uo = [bench.r_first(bench.unit_kind(g)[1]) for g in units]
        a, b = [], []
        for _ in range(2000):
            x = {}
            for g, o in zip(units, uo):
                d = rng.choice([dd for dd, o2 in zip(donors, orders) if o2 == o])
                for s, t, _c in sorted(ln["groups"][g]):
                    v = d.get((s, t))
                    x[(g, s, t)] = v if v is not None else rng.choice(pool[o].get(t) or flat[o])
            a.append(bench.order_change([[c + x[(g, s, t)] for s, t, c in ln["groups"][g]] for g in units], uo))
            b.append(bench.order_change([[x[(g, s, t)] for s, t, _c in ln["groups"][g]] for g in units], uo))
        raw = statistics.pstdev(a) / statistics.pstdev(b)
        self.assertGreater(raw, 1.0)
        self.assertEqual(factor, raw)

    def test_spread_factor_pool_fill(self):
        aa = synth_meta()
        aa_turns = synth_turns(aa, "R2", lambda g, s, t, z, rng: None if t == 2 else rng.gauss(0, 0.3), seed=1)
        donors, ctx_of, orders = bench.donor_units(aa, aa_turns, "16k")
        pair = synth_meta(job="pair")
        ln = bench.score_line(pair, synth_turns(pair, "C", lambda *a: a[-1].gauss(0, 0.3), seed=2), "C", "16k", "all", aa_rule=False)
        factor, why = bench.spread_factor(ln, donors, ctx_of, orders)  # turn 2 has no donor change anywhere: the context pool fills it
        self.assertIsNotNone(factor, why)


    def test_spread_factor_draws_donors_of_the_units_order(self):
        aa = synth_meta()
        aa_turns = synth_turns(aa, "R2", lambda *a: a[-1].gauss(0, 0.3), seed=1)
        donors, ctx_of, orders = bench.donor_units(aa, aa_turns, "16k")
        self.assertEqual(orders, [bench.r_first(i) for i in range(30)])
        pair = synth_meta(job="pair")
        ln = bench.score_line(pair, synth_turns(pair, "C", lambda *a: a[-1].gauss(0, 0.3), seed=2), "C", "16k", "all", aa_rule=False)
        only_r = [d for d, o in zip(donors, orders) if o]
        self.assertEqual(bench.spread_factor(ln, only_r, ctx_of, [True] * len(only_r)),
                         (None, "spread factor: no donor served in a unit's order"))
        with self.assertRaises(ValueError):
            bench.spread_factor(ln, donors, ctx_of, orders[:-1])


def rev4_rec(serving=0, r=1540.0, c=1578.0, gate_end=60000, r_start=60000, c_start=60000, power_flag=False, power=True):
    """One serving of R and C with its real clock flag, its gate (passed at gate_end) and power windows starting at r_start and
    c_start (power False: the job's power was not read)."""
    win = lambda b: {"state": "free", "share": 0.0, "min": b, "start": b}
    return {"serving": serving, "order": ["R", "C"], "cells": {"R": {"mhz": r}, "C": {"mhz": c}},
            "clock_flag": bench.unit_clock_flag(r, c, "R", "C"), "power_flag": power_flag,
            "gate": {"start_c": 50.0, "budget_start": gate_end, "budget_end": gate_end, "waited_s": 0.0},
            "power": {"R": win(r_start), "C": win(c_start)} if power else None}


def rev4_meta(recs, outside=True, revision=4, job="pair"):
    """A candidate job's meta over the units of recs ({g: [serving records]}): R the Lesto engine ref, C cand, a Lesto engine
    only when outside is False."""
    versions = {"ref": {"version": "lesto 0.30.2-8b423021", "sha": "8b423021"}}
    if not outside:
        versions["cand"] = {"version": "lesto 0.30.2-8b423021", "sha": "8b423021"}
    return {"method": 4, "job": job, "method_revision": revision, "units": sorted(recs),
            "cells": [{"name": "R", "engine": "ref"}, {"name": "C" if job == "pair" else "R2", "engine": "cand" if job == "pair" else "ref"}],
            "lesto_versions": versions, "gate": {"on": True, "mw": 50000, "total_s": 1620, "waited_s": 0.0},
            "servings": {str(g): v for g, v in recs.items()}}


class Revision4Tests(unittest.TestCase):
    """Revision 4: an outside candidate keeps a clock-flagged serving whose gate and both sides' budgets read the gate or more."""

    def test_outside_candidate_keeps_a_flag_at_the_gate(self):
        recs = {g: [rev4_rec()] for g in range(3, 40, 4)}
        meta = rev4_meta(recs)
        rec = recs[3][0]
        self.assertTrue(rec["clock_flag"].startswith("CLOCK FLAG R 1540 C 1578"))
        self.assertTrue(bench.outside_candidate(meta))
        self.assertTrue(bench.kept_clock_flag(meta, rec))
        self.assertFalse(bench.serving_flagged(rec, meta))
        self.assertTrue(bench.serving_flagged(rec))  # without meta: the flag as revision 3 reads it
        self.assertTrue(all(kept for _, kept in bench.final_servings(meta).values()))
        self.assertEqual(bench.kind_dropped(meta, "mixed")[1], [])
        self.assertEqual(bench.retry_batch(meta, sorted(recs), 0), [])
        self.assertEqual(bench.arm_flag_split(meta, "C"), (0, 0, 1.0))  # ten flags on one arm, all kept: no arm problem
        self.assertEqual(bench.kept_flag_count(meta), 10)
        self.assertEqual(bench.clock_gap_note(meta, "mixed"),
                         "; clock gap C minus R +38 MHz (+2.47%), median over 10 kept clock-flagged servings")
        self.assertIn("clock flag kept (revision 4", "\n".join(bench.unit_guard_lines(meta)))
        # no budget in force at the gate or at a side's start passes like the gate does
        self.assertTrue(bench.kept_clock_flag(meta, rev4_rec(gate_end=None, r_start=None, c_start=None)))
        self.assertTrue(bench.kept_clock_flag(meta, rev4_rec(gate_end=50000, r_start=50000, c_start=50000)))

    def test_a_side_under_the_gate_is_dropped(self):
        for name, rec in (("R under", rev4_rec(r_start=49999)), ("C under", rev4_rec(c_start=40000)),
                          ("gate under", rev4_rec(gate_end=49999)), ("power not read", rev4_rec(power=False)),
                          ("power flag", rev4_rec(power_flag=True, r_start=30000))):
            with self.subTest(name):
                meta = rev4_meta({3: [rec], 7: [rev4_rec()]})
                self.assertFalse(bench.kept_clock_flag(meta, rec))
                self.assertTrue(bench.serving_flagged(rec, meta))
                self.assertEqual(bench.kind_dropped(meta, "mixed")[1], [3])
                self.assertEqual(bench.retry_batch(meta, [3, 7], 0), [3])
                self.assertEqual(bench.arm_flag_split(meta, "C")[:2], (0, 1))  # the dropped flag counts, the kept one does not
                self.assertIn("over 1 kept clock-flagged servings", bench.clock_gap_note(meta, "mixed"))
        # a gate that was off keeps nothing
        meta = rev4_meta({3: [rev4_rec()]})
        meta["gate"] = {"on": False, "why": "the chip Fake M4 Pro is not known to log the CPMS record"}
        self.assertFalse(bench.kept_clock_flag(meta, meta["servings"]["3"][0]))
        # a missing clock reading is never kept
        rec = rev4_rec(c=0.0)
        self.assertTrue(rec["clock_flag"].startswith("CLOCK not read"))
        self.assertFalse(bench.kept_clock_flag(rev4_meta({3: [rec]}), rec))

    def test_lesto_candidate_unchanged(self):
        recs = {g: [rev4_rec()] for g in range(3, 40, 4)}
        meta = rev4_meta(recs, outside=False)
        self.assertFalse(bench.outside_candidate(meta))
        self.assertFalse(any(bench.kept_clock_flag(meta, r[0]) for r in recs.values()))
        self.assertEqual(len(bench.kind_dropped(meta, "mixed")[1]), 10)
        self.assertEqual(bench.retry_batch(meta, sorted(recs), 0), sorted(recs))
        slower, n, p = bench.arm_flag_split(meta, "C")
        self.assertEqual((slower, n), (0, 10))
        self.assertLessEqual(p, bench.ARM_FLAG_P)
        self.assertEqual(bench.clock_gap_note(meta, "mixed"), "")
        self.assertNotIn("clock flag kept", "\n".join(bench.unit_guard_lines(meta)))

    def test_revision_3_and_aa_jobs_keep_their_rules(self):
        recs = {g: [rev4_rec()] for g in range(3, 40, 4)}
        aa_recs = {g: [dict(r, cells={"R": r["cells"]["R"], "R2": r["cells"]["C"]}, power={"R": r["power"]["R"], "R2": r["power"]["C"]},
                            clock_flag=bench.unit_clock_flag(1540.0, 1578.0, "R", "R2")) for r in v] for g, v in recs.items()}
        for name, meta, cand in (("revision 3", rev4_meta(recs, revision=3), "C"), ("revision 2", rev4_meta(recs, revision=2), "C"),
                                 ("A/A", rev4_meta(aa_recs, job="aa"), "R2")):
            with self.subTest(name):
                self.assertFalse(bench.outside_candidate(meta))
                self.assertEqual(len(bench.kind_dropped(meta, "mixed")[1]), 10)
                self.assertEqual(bench.retry_batch(meta, sorted(recs), 0), sorted(recs))
                self.assertEqual(bench.arm_flag_split(meta, cand)[:2], (0, 10))

    def test_a_later_read_never_flips_the_decision(self):
        """The first read decides a serving's kept status; a later read that would decide otherwise changes nothing."""
        def served(rec, t0):
            for n, c in rec["cells"].items():
                c.update(t0_ms=t0, t1_ms=t0 + 1000)
            for k in ("power", "clock_kept"):
                rec.pop(k, None)
            return rec
        kept, dropped = served(rev4_rec(), 10_000), served(rev4_rec(serving=0), 20_000)
        meta = rev4_meta({3: [kept], 7: [dropped]})
        bench.apply_power(meta, [(0, 2, 0, 90000), (19_000, 2, 0, 45000)])  # unit 7 starts under the gate
        self.assertEqual((kept["clock_kept"], dropped["clock_kept"]), (True, False))
        self.assertEqual(bench.retry_batch(meta, [3, 7], 0), [7])
        later = [(0, 2, 0, 45000), (19_000, 2, 0, 90000)]  # read again: the budgets swap, both still over the 40,000 line
        bench.apply_power(meta, later)
        self.assertEqual(kept["power"]["R"]["start"], 45000)
        self.assertEqual((kept["clock_kept"], dropped["clock_kept"]), (True, False))
        self.assertTrue(bench.kept_clock_flag(meta, kept))
        self.assertFalse(bench.kept_clock_flag(meta, dropped))
        self.assertEqual(bench.retry_batch(meta, [3, 7], 0), [7])
        self.assertEqual(bench.kept_clock_decision(meta, kept), False)  # the later read alone would have dropped it
        # a power flag from a later read still drops the serving, its clock decision unchanged
        bench.apply_power(meta, [(0, 2, 0, 30000)])
        self.assertTrue(kept["clock_kept"])
        self.assertTrue(bench.serving_flagged(kept, meta))
        # a serving whose power was never read records False and keeps it
        unread = served(rev4_rec(), 30_000)
        m2 = rev4_meta({3: [unread]})
        bench.apply_power(m2, None)
        bench.apply_power(m2, [(0, 2, 0, 90000)])
        self.assertIs(unread["clock_kept"], False)
        # no decision is recorded for a Lesto candidate or a revision 3 job
        for m in (rev4_meta({3: [served(rev4_rec(), 1)]}, outside=False), rev4_meta({3: [served(rev4_rec(), 1)]}, revision=3)):
            bench.apply_power(m, [(0, 2, 0, 90000)])
            self.assertNotIn("clock_kept", m["servings"]["3"][0])

    def test_replay_follows_the_revision_4_rule(self):
        """A revision 4 outside job retries only the servings its rule flags: unit 3 (R started under the gate), then passes."""
        recs = {g: [rev4_rec()] for g in range(3, 40, 4)}
        recs[3] = [rev4_rec(r_start=45000), rev4_rec(serving=1, r=1578.0)]
        meta = dict(rev4_meta(recs), serving_order=sorted(recs))
        self.assertEqual(bench.replay_retries(meta), [3])
        self.assertEqual(bench.final_servings(meta)[3], (recs[3][1], True))


class Jobs(unittest.TestCase):
    """End to end: a method A/A job, then a candidate job reading its floor, on fake servers."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.ckpt = self.dir / "ckpt"
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text("{}")
        self.set_dir = write_set(self.dir / "set", set_80_rows())
        flags = "--general --reply-tokens 30 --log-line 'Hot prefix cache: ENABLED (capacity=32, mem-cap=2048.0 MB)'"
        eng = lambda extra="": {"command": f"{sys.executable} {FAKE} --port {{port}} --record {self.dir}/rec.jsonl {flags} {extra}",
                                "version": f"{sys.executable} -c \"print('fake 1.0.0')\"", "version_prefix": "fake "}
        self.config = self.dir / "config.json"
        self.config.write_text(json.dumps({"checkpoints": {"standard": str(self.ckpt)}, "engines": {
            "ref": eng(), "cand": dict(eng("--spec-stats 7"), env={"SWITCH": "1"})}}))
        self.saved = (bench.TimedClock, bench.find_macmon, bench.macmon_gpu_temp)
        bench.TimedClock, bench.find_macmon, bench.macmon_gpu_temp = StubClock, (lambda: "/fake/macmon"), (lambda p: 50.0)
        StubClock.mhz = staticmethod(lambda t0: 1578.0)
        self.addCleanup(self.restore)

    def restore(self):
        bench.TimedClock, bench.find_macmon, bench.macmon_gpu_temp = self.saved
        StubClock.mhz = staticmethod(lambda t0: 1578.0)

    def go(self, *argv, out):
        args = bench.build_parser().parse_args(["run", "--checkpoint", "standard", "--config", str(self.config), "--out", str(self.dir / out),
                                                "--set", str(self.set_dir), "--port", str(free_port()), "--rest", "0", *argv])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.run(args)
        return rc, buf.getvalue(), self.dir / out

    def set_engine(self, name, log_line, lesto):
        """Rewrite one engine of the config: its server's prefix-cache line (None for none) and whether it is a Lesto engine."""
        cfg = json.loads(self.config.read_text())
        flags = "--general --reply-tokens 30" + (f" --log-line '{log_line}'" if log_line else "")
        word = "lesto 0.30.2-8b423021 (base mlx-serve 26.10.3)" if lesto else "fake 1.0.0"
        cfg["engines"][name] = {"command": f"{sys.executable} {FAKE} --port {{port}} --record {self.dir}/rec.jsonl {flags}",
                                "version": f"{sys.executable} -c \"print('{word}')\"",
                                "version_prefix": "lesto " if lesto else "fake "}
        self.config.write_text(json.dumps(cfg))

    HOT = "Hot prefix cache: ENABLED (capacity=32, mem-cap=2048.0 MB)"

    def test_field_candidate_beside_a_lesto_reference_is_kept(self):
        self.set_engine("ref", self.HOT, lesto=True)
        self.set_engine("cand", None, lesto=False)
        rc, out, pair = self.go("--mode", "units-pair", "--ref", "ref", "--cand", "cand", "--smoke", out="field")
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((pair / "meta.json").read_text())
        cells = meta["servings"]["0"][0]["cells"]
        self.assertIsNone(cells["C"]["prefix_cache"])
        self.assertEqual(cells["R"]["prefix_cache"], "capacity=32, mem-cap=2048.0 MB")
        self.assertEqual(meta["dropped"], {})
        self.assertNotIn("NOT MEASURED", (pair / "report.txt").read_text())

    def test_lesto_candidate_with_another_budget_is_dropped(self):
        self.set_engine("ref", self.HOT, lesto=True)
        self.set_engine("cand", "Hot prefix cache: ENABLED (capacity=8, mem-cap=512.0 MB)", lesto=True)
        rc, out, pair = self.go("--mode", "units-pair", "--ref", "ref", "--cand", "cand", "--smoke", out="lesto2")
        self.assertNotEqual(rc, 0)
        self.assertIn("C unit 0: prefix cache capacity=8, mem-cap=512.0 MB, the reference cell R logged capacity=32, mem-cap=2048.0 MB",
                      (pair / "report.txt").read_text())

    def test_lesto_candidate_without_a_budget_is_dropped(self):
        self.set_engine("ref", self.HOT, lesto=True)
        self.set_engine("cand", None, lesto=True)
        rc, out, pair = self.go("--mode", "units-pair", "--ref", "ref", "--cand", "cand", "--smoke", out="lesto")
        self.assertNotEqual(rc, 0)
        self.assertIn("the server log has 0 prefix cache lines", (pair / "report.txt").read_text())

    def test_aa_then_candidate(self):
        rc, out, aa = self.go("--mode", "units-aa", "--ref", "ref", out="aa")
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((aa / "meta.json").read_text())
        self.assertEqual(meta["units"], list(range(40)))
        self.assertEqual(meta["kept_units"], {"1k": [10, 10], "8k": [10, 10], "16k": [30, 30]})
        self.assertEqual(meta["determinism"], {"identical": 240, "of": 240})
        self.assertIs(meta["power_read"], False)
        self.assertEqual(meta["power_reads"], [])
        self.assertEqual(meta["method_revision"], 4)
        self.assertEqual(meta["gate"], {"on": False, "why": "the chip Fake M4 Pro is not known to log the CPMS record"})
        self.assertEqual(meta["servings"]["0"][0]["gate"], {"start_c": 50.0})  # the start temperature is logged without the gate
        report = (aa / "report.txt").read_text()
        self.assertIn("Method 4 revision 4 (method not yet accepted)", report)
        self.assertIn("method not yet accepted", report)
        self.assertIn("DETERMINISM PASS (240 of 240)", report)
        self.assertIn("POWER not read (the chip Fake M4 Pro", report)
        for label in ("1k", "8k", "16k", "1k cold", "16k warm", "16k (first 20 units)"):
            self.assertRegex(report, rf"(?m)^A/A {re.escape(label)} [-+]")
        turns = [json.loads(l) for l in (aa / "turns.jsonl").read_text().splitlines()]
        self.assertEqual(len(turns), 480)
        self.assertTrue(all(t["start_ms"] <= t["end_ms"] for t in turns))
        order = [(t["unit"], t["cell"]) for t in turns if t["slot"] == 0 and t["turn"] == 1]
        self.assertEqual(order[:4], [(0, "R"), (0, "R2"), (1, "R2"), (1, "R")])
        self.assertEqual(len(json.loads((aa / "reply-hashes.json").read_text())["R"]["hashes"]), 240)
        # the candidate reads the A/A's floor
        rc, out, pair = self.go("--mode", "units-pair", "--ref", "ref", "--cand", "cand", "--noise-from", str(aa), out="pair")
        self.assertEqual(rc, 0, out[-3000:])
        report = (pair / "report.txt").read_text()
        self.assertIn("EXACT PASS C", report)
        self.assertIn("SCOPE C byte-identical on the set 'set'", report)
        self.assertRegex(report, r"(?m)^(FASTER|SLOWER|WITHIN NOISE) 16k [-+][0-9.]+% floor [0-9.]+% \(spread factor [0-9.]+\); spread over conversations")
        self.assertRegex(report, r"(?m)^ORDER( FLAG)? 1k R first")
        self.assertIn("HEADLINE", report)
        pt = [json.loads(l) for l in (pair / "turns.jsonl").read_text().splitlines()]
        self.assertEqual({t["drafter_attempts"] for t in pt if t["cell"] == "C"}, {7})
        self.assertEqual({t["drafter_attempts"] for t in pt if t["cell"] == "R"}, {None})
        self.assertEqual(json.loads((pair / "meta.json").read_text())["cells"][1]["env"], {"SWITCH": "1"})
        # the null check: the A/A job scored as a candidate against another A/A job's floor
        rc, out, aa2 = self.go("--mode", "units-aa", "--ref", "ref", "--kinds", "both", out="aa2")
        self.assertEqual(rc, 0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bench.score_command(bench.build_parser().parse_args(["score", str(aa2), "--noise-from", str(aa)]))
        self.assertRegex(buf.getvalue(), r"(?m)^(FASTER|SLOWER|WITHIN NOISE) 8k ")
        self.assertNotIn("EXACT", buf.getvalue())
        self.assertRegex(buf.getvalue(), r"(?m)^NULL CHECK 16k (WITHIN NOISE|FASTER|SLOWER) spread factor [0-9.]+: (met|missed)$")
        # an exact failure and a one-kind job refused against an A/A of other units
        rc, out, _ = self.go("--mode", "units-pair", "--ref", "ref", "--cand", "cand", "--kinds", "mixed", "--noise-from", str(aa), out="onekind")
        self.assertEqual(rc, 2)
        self.assertIn("units differs", out)

    def test_one_kind_job_and_retries(self):
        calls = []

        # one call per serving: units 3, 11, 15, 19 and 23 flagged in the first pass (calls 1 to 10); round 1 serves all five
        # again (calls 11 to 15) and 3 and 19 stay flagged; round 2 (16, 17) leaves 19 flagged; round 3 (18) passes it
        def flag(ref_mhz, cand_mhz, ref, cand):
            calls.append(1)
            return "CLOCK FLAG test" if len(calls) in (1, 3, 4, 5, 6, 11, 14, 17) else None
        saved = bench.unit_clock_flag
        bench.unit_clock_flag = flag
        try:
            rc, out, aa = self.go("--mode", "units-aa", "--ref", "ref", "--kinds", "mixed", out="aa")
        finally:
            bench.unit_clock_flag = saved
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((aa / "meta.json").read_text())
        self.assertEqual(meta["units"], list(range(3, 40, 4)))
        self.assertEqual(meta["retried"], [3, 11, 15, 19, 23, 3, 19, 19])
        self.assertEqual([r["serving"] for r in meta["servings"]["19"]], [0, 1, 2, 3])
        self.assertEqual(meta["kept_units"], {"1k": [10, 10], "8k": [10, 10]})
        report = (aa / "report.txt").read_text()
        self.assertNotRegex(report, r"(?m)^A/A 16k")
        self.assertNotIn("DROPPED UNITS", report)
        self.assertRegex(report, r"(?m)^A/A 1k [-+]")
        self.assertEqual(len(calls), 18)
        self.assertEqual(bench.replay_retries(meta), meta["retried"])

    def test_retry_servings_are_capped(self):
        """Every serving flagged: round 1 serves the 10 units again, round 2 the first 6 of them, then the 16 are spent."""
        saved = bench.unit_clock_flag
        bench.unit_clock_flag = lambda *a: "CLOCK FLAG test"
        try:
            rc, out, aa = self.go("--mode", "units-aa", "--ref", "ref", "--kinds", "mixed", out="aa")
        finally:
            bench.unit_clock_flag = saved
        meta = json.loads((aa / "meta.json").read_text())
        units = list(range(3, 40, 4))
        self.assertEqual(meta["retried"], units + units[:6])
        self.assertEqual(meta["kept_units"], {"1k": [0, 10], "8k": [0, 10]})
        self.assertIn("DROPPED UNITS " + ", ".join(map(str, units)), (aa / "report.txt").read_text())
        self.assertEqual(bench.replay_retries(meta), meta["retried"])

    def test_smoke(self):
        rc, out, smoke = self.go("--mode", "units-aa", "--ref", "ref", "--smoke", out="smoke")
        self.assertEqual(rc, 0, out[-2000:])
        report = (smoke / "report.txt").read_text()
        self.assertIn("SMOKE: no verdicts", report)
        self.assertRegex(report, r"SERVER START R [0-9.]+ s")
        self.assertFalse((smoke / "reply-hashes.json").exists())
        # a candidate smoke reads no floor, so a full command plus --smoke runs as is
        rc, out, _ = self.go("--mode", "units-pair", "--ref", "ref", "--cand", "cand", "--noise-from", str(smoke), "--smoke", out="smoke2")
        self.assertEqual(rc, 0, out[-2000:])
        # an unfinished job is never scored
        meta = json.loads((smoke / "meta.json").read_text())
        self.assertEqual(meta["power_reads"], [])
        del meta["finished_utc"]
        (smoke / "meta.json").write_text(json.dumps(meta))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.score_command(bench.build_parser().parse_args(["score", str(smoke)]))
        self.assertEqual(rc, 2)
        self.assertIn("NOT FINISHED", buf.getvalue())

    def timed_m4(self, clock, log, follower=None, kinds="both", **over):
        with patch(__name__ + ".free_port", return_value=8000):
            return self.m4(follower or FakeFollower(), mode=("--mode", "units-aa", "--ref", "ref", "--kinds", kinds),
                           time=clock, Server=clock.server, post_stream=clock.post, count_first_event_tokens=clock.count_tokens,
                           read_power_log=log, POWER_LOG_DELAY_S=POWER_LOG_DELAY_S, **over)

    def test_late_power_records(self):
        """One unit, two 30 s segments. The budget drops 10 s into the last segment and recovers before the retry."""
        clock = JobClock()
        start = clock.start
        reads = []
        budgets = [(start - 300, 60000), (start + 40, 30000), (start + 190, 60000)]

        def log(from_s, to_s, run=None):
            reads.append(clock.now)
            return [(stamp * 1000, 2, 0, mw) for stamp, mw in budgets
                    if from_s <= stamp < to_s and stamp + 120 <= clock.now]

        _, _, run = self.timed_m4(clock, log, kinds="16k", served_units=lambda kinds, smoke: [0])
        servings = json.loads((run / "meta.json").read_text())["servings"]["0"]
        self.assertIs(servings[0]["power_flag"], True)
        self.assertEqual(len(servings), 2)
        self.assertIs(servings[1]["power_flag"], False)
        self.assertEqual(reads, [start, start + 60 + 180, start + 60 + 180 + 60 + 180])

    def test_power_read_elapsed(self):
        clock = JobClock()
        durations = iter([2.34, 1.09, 900, 12.78, 4.12, 3.99])
        flags = iter(["CLOCK FLAG test", "CLOCK FLAG test", None])

        def log(from_s, to_s):
            seconds = next(durations)
            clock.sleep(seconds)
            if seconds in (2.34, 900):
                raise bench.CouldNotMeasure("power: log exited 1")
            return [(0, 2, 0, 90000)]

        _, _, job = self.timed_m4(clock, log, kinds="16k", served_units=lambda kinds, smoke: [0],
                                  unit_clock_flag=lambda *args: next(flags))
        meta = json.loads((job / "meta.json").read_text())
        self.assertEqual(meta["power_reads"], [
            {"phase": "gate", "attempt": 1, "elapsed_s": 2.3, "ok": False, "error": "power: log exited 1"},
            {"phase": "gate", "attempt": 2, "elapsed_s": 1.1, "ok": True},
            {"phase": "first_pass", "attempt": 1, "elapsed_s": 900.0, "ok": False, "error": "power: log exited 1"},
            {"phase": "first_pass", "attempt": 2, "elapsed_s": 12.8, "ok": True},
            {"phase": "retry", "attempt": 1, "round": 1, "elapsed_s": 4.1, "ok": True},
            {"phase": "retry", "attempt": 1, "round": 2, "elapsed_s": 4.0, "ok": True},
        ])

    def timed_reread_job(self, clock):
        def log(from_s, to_s):
            if clock.now == clock.start:
                return [(0, 2, 0, 90000)]
            clock.sleep(5.67)
            raise bench.CouldNotMeasure("power: log exited 1")

        _, _, job = self.timed_m4(clock, log, kinds="mixed")
        path = job / "meta.json"
        meta = json.loads(path.read_text())
        meta["finished_utc"] = datetime.fromtimestamp(clock.now, timezone.utc).isoformat()
        path.write_text(json.dumps(meta))
        return job, log

    def test_power_reread_elapsed(self):
        clock = JobClock()
        job, log = self.timed_reread_job(clock)
        path = job / "meta.json"
        original = path.read_bytes()
        meta = json.loads(original)
        report = (job / "report.txt").read_bytes()
        attempts = job / "power-reread-attempts.json"

        def success(from_s, to_s):
            clock.sleep(8.42)
            return [(from_s * 1000, 2, 0, 90000)]

        with patch.object(bench, "time", clock):
            self.assertEqual(bench.power_reread(job, read=log)[0], 2)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual((job / "report.txt").read_bytes(), report)
            self.assertFalse((job / "meta.before-power-reread.json").exists())
            self.assertFalse((job / "report.before-power-reread.txt").exists())
            failed, = json.loads(attempts.read_text())
            self.assertEqual((failed["elapsed_s"], failed["ok"], failed["error"]), (5.7, False, "power: log exited 1"))
            self.assertEqual(failed["outcome"], "refused: log read failed")
            self.assertEqual(datetime.fromisoformat(failed["utc"]).tzinfo, timezone.utc)
            code, lines = bench.power_reread(job, read=success)
        self.assertEqual(code, 0, lines)
        self.assertEqual((job / "meta.before-power-reread.json").read_bytes(), original)
        self.assertEqual((job / "report.before-power-reread.txt").read_bytes(), report)
        result = json.loads(path.read_text())
        self.assertEqual(result["power_reads"], meta["power_reads"])
        entry = result["power_reread"]
        self.assertEqual((entry["elapsed_s"], entry["ok"], entry["records"]), (8.4, True, 1))
        self.assertNotIn("error", entry)
        self.assertEqual((failed["from_s"], failed["to_s"]), (entry["from_s"], entry["to_s"]))
        self.assertEqual(json.loads(attempts.read_text()), [failed, dict(entry, outcome="applied")])

    def test_power_reread_apply_failed(self):
        clock = JobClock()
        job, _ = self.timed_reread_job(clock)

        def success(from_s, to_s):
            return [(from_s * 1000, 2, 0, 90000)]

        with patch.object(bench, "time", clock), patch.object(bench, "finish_units", side_effect=RuntimeError("finish failed")):
            with self.assertRaisesRegex(RuntimeError, "finish failed"):
                bench.power_reread(job, read=success)
        attempt, = json.loads((job / "power-reread-attempts.json").read_text())
        self.assertTrue(attempt["ok"])
        self.assertEqual(attempt["outcome"], "apply failed: RuntimeError: finish failed")
        self.assertFalse(json.loads((job / "meta.json").read_text())["power_read"])

    def test_power_reread_refused_after_read(self):
        clock = JobClock()
        job, _ = self.timed_reread_job(clock)
        original = (job / "meta.json").read_bytes()
        report = (job / "report.txt").read_bytes()
        attempts = job / "power-reread-attempts.json"
        capped = self.capped_at(json.loads(original), 7)

        def empty(from_s, to_s):
            clock.sleep(1.23)
            return []

        with patch.object(bench, "time", clock):
            code, lines = bench.power_reread(job, read=empty)
            self.assertEqual(code, 2)
            self.assertIn("no clientId 2", lines[0])
            missing, = json.loads(attempts.read_text())
            self.assertEqual((missing["elapsed_s"], missing["ok"], missing["records"]), (1.2, True, 0))
            self.assertEqual(missing["outcome"], "refused: no clientId 2, details 0 record in the window")
            self.assertNotIn("error", missing)
            self.assertEqual((job / "meta.json").read_bytes(), original)
            code, lines = bench.power_reread(job, read=lambda a, b: capped)
        self.assertEqual(code, 2)
        self.assertIn("choose retries", lines[0])
        first, mismatch = json.loads(attempts.read_text())
        self.assertEqual(first, missing)
        self.assertEqual((mismatch["ok"], mismatch["records"], mismatch["outcome"]), (True, 3, "refused: different retries"))
        self.assertEqual((job / "meta.json").read_bytes(), original)
        self.assertEqual((job / "report.txt").read_bytes(), report)
        self.assertFalse((job / "meta.before-power-reread.json").exists())
        self.assertFalse((job / "report.before-power-reread.txt").exists())

    def test_power_read_timeouts(self):
        timeouts = []
        run_command = bench.subprocess.run

        def run(argv, **kwargs):
            if argv[:2] != ["/usr/bin/log", "show"]:
                return run_command(argv, **kwargs)
            timeouts.append(kwargs["timeout"])
            if len(timeouts) in (1, 3):  # exercise both attempts at the gate and after the first pass
                return SimpleNamespace(returncode=1, stdout="")
            return SimpleNamespace(returncode=0, stdout='{"count":0,"finished":1}\n')

        # Exercise the real reader at the gate, after the first pass and after a clock retry.
        clock = JobClock()
        clock.localtime, clock.strftime = time.localtime, time.strftime
        flags = iter(["CLOCK FLAG test", None])
        with patch.object(bench.subprocess, "run", run):
            _, _, job = self.timed_m4(clock, bench.read_power_log, kinds="16k", served_units=lambda kinds, smoke: [0],
                                      unit_clock_flag=lambda *args: next(flags))
            meta = json.loads((job / "meta.json").read_text())
            self.assertEqual(meta["retried"], [0])
            self.assertEqual(timeouts, [900] * 5)

            # Model a refused read, keeping both window bounds on the fake clock.
            meta.update(power_read=False, power_note="POWER not read (power: log exited 1)",
                        finished_utc=datetime.fromtimestamp(clock.now, timezone.utc).isoformat())
            (job / "meta.json").write_text(json.dumps(meta))
            code, lines = bench.power_reread(job)
            self.assertEqual(code, 2)
            self.assertIn("no clientId 2", lines[0])
            self.assertEqual(timeouts, [900] * 6)

    def test_worst_case_job_minutes(self):
        """Spend the gate before serving, then cap unit 0 alone through all 16 rounds. No gate recovery to overlap."""
        clock = JobClock(serving_s=1.9 * 60, tokenize_s=45)
        reads = []

        def cool(path, limit_s, rest_s):
            clock.sleep(limit_s)
            return {"start_c": 80, "end_c": 65, "waited_s": limit_s}

        def log(from_s, to_s, run=None):
            reads.append(clock.now)
            clock.sleep(bench.POWER_READ_TIMEOUT_S)
            if len(reads) in (1, 3):  # prime and first pass each need their immediate second attempt
                raise bench.CouldNotMeasure("power: log exited 1")
            if len(reads) == 2:
                return [(0, 2, 0, 90000)]
            servings = json.loads((self.dir / "gate" / "meta.json").read_text())["servings"]
            last_ms = max(c["t1_ms"] for group in servings.values() for c in group[-1]["cells"].values())
            self.assertGreaterEqual(reads[-1], last_ms / 1000 + 180)
            # The first unit and every retry are capped, the other 39 first servings are free.
            first_end = max(c["t1_ms"] for c in servings["0"][0]["cells"].values())
            pass_end = max(c["t1_ms"] for c in servings["39"][0]["cells"].values())
            return [(0, 2, 0, 30000), (first_end, 2, 0, 90000), (pass_end + 1, 2, 0, 30000)]

        # A reading exactly at the gate deadline fails. Pass just inside it, rounding to the full 27 min in meta.
        gate = bench.budget_gate
        rc, out, run = self.timed_m4(clock, log, FakeFollower([30000, 90000]), cooldown=cool,
                                     budget_gate=lambda f, left: gate(f, left, sleep=clock.sleep, now=clock.time),
                                     GATE_POLL_S=bench.GATE_WAIT_TOTAL_S - 0.01)
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["gate"]["waited_s"], 1620)
        self.assertEqual(meta["cooldown"]["waited_s"], 600)
        self.assertEqual(meta["retried"], [0] * 16)
        self.assertTrue(meta["servings"]["0"][-1]["power_flag"])
        self.assertEqual(len(reads), 20)
        self.assertEqual(clock.tokenizations, [reads[-1] - 180])  # the 45 s are inside the last wait
        self.assertEqual(bench.POWER_READ_TIMEOUT_S, 900)
        seconds = 56 * 1.9 * 60 + 1620 + 600 + 17 * 180 + 20 * bench.POWER_READ_TIMEOUT_S
        self.assertAlmostEqual(clock.now - clock.start, seconds - 0.01, places=3)
        self.assertLessEqual(clock.now - clock.start, bench.UNITS_WORST_CASE_MIN * 60)
        # Budget 21 s more per serving and all 15 minutes of tokenization outside delivery.
        budget_s = seconds + 56 * 21 + 15 * 60
        self.assertEqual(bench.UNITS_WORST_CASE_MIN, math.ceil(budget_s / 60))
        self.assertEqual(meta["minimum_hard_stop_minutes"], bench.UNITS_WORST_CASE_MIN)
        docs = (ROOT / "docs" / "benchmark.md").read_text()
        worst = next(line for line in docs.splitlines() if "UNITS_WORST_CASE_MIN" in line)
        self.assertIn(f"at least {bench.UNITS_WORST_CASE_MIN} minutes", worst)

    def test_power_retries_beyond_four_rounds(self):
        """The base rule retries every still-capped unit in serving order, even in rounds five and six."""
        clock = JobClock()
        caps = {0: 1, 1: 6, 3: 2, 8: 4}
        rounds = [[0, 1, 3, 8], [1, 3, 8], [1, 8], [1, 8], [1], [1]]
        read_sizes = []

        def log(from_s, to_s, run=None):
            servings = json.loads((self.dir / "gate" / "meta.json").read_text())["servings"]
            read_sizes.append(sum(map(len, servings.values())))
            records = [(0, 2, 0, 90000)]
            for g, count in caps.items():
                for rec in servings.get(str(g), [])[:count]:
                    cells = rec["cells"].values()
                    records.append((min(c["t0_ms"] for c in cells) + 1, 2, 0, 30000))
                    records.append((max(c["t1_ms"] for c in cells), 2, 0, 90000))
            return sorted(records)

        rc, out, run = self.timed_m4(clock, log)
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(read_sizes, [0, 40, 44, 47, 49, 51, 52, 53])
        self.assertEqual(meta["retried"], [g for batch in rounds for g in batch])
        self.assertEqual(bench.replay_retries(meta), meta["retried"])
        self.assertEqual(meta["kept_units"], {"1k": [10, 10], "8k": [10, 10], "16k": [30, 30]})

    def test_failed_retry_read_keeps_caps(self):
        """A failed round read ends retries, with the same flags whether or not tokenization has already run."""
        for fail_round in (1, 16):
            with self.subTest(fail_round=fail_round):
                clock = JobClock(tokenize_s=200)
                reads = []

                def log(from_s, to_s, run=None):
                    reads.append(clock.now)
                    if len(reads) == 1:  # prime
                        return [(0, 2, 0, 90000)]
                    if len(reads) == 2 + fail_round:
                        raise bench.CouldNotMeasure("power: log exited 1")
                    # The first mixed unit (3) and its retries are capped, the other nine pass.
                    return [(0, 2, 0, 30000), ((clock.start + 60) * 1000, 2, 0, 90000),
                            ((clock.start + 600) * 1000, 2, 0, 30000)]

                rc, out, run = self.timed_m4(clock, log, kinds="mixed", out=f"failed{fail_round}")
                self.assertEqual(rc, 0, out[-3000:])
                meta = json.loads((run / "meta.json").read_text())
                self.assertEqual(meta["retried"], [3] * fail_round)
                self.assertEqual(len(reads), 2 + fail_round)
                self.assertEqual(meta["power_reads"][-1], {"phase": "retry", "round": fail_round, "attempt": 1,
                                                           "elapsed_s": 0.0, "ok": False, "error": "power: log exited 1"})
                self.assertTrue(meta["power_read"])
                self.assertNotIn("power_note", meta)
                servings = meta["servings"]["3"]
                self.assertTrue(all(s["power_flag"] for s in servings))
                self.assertIsNotNone(servings[0]["power"])
                self.assertIsNone(servings[-1]["power"])
                self.assertEqual(len(clock.tokenizations), 1)
                if fail_round == 16:  # counting took longer than delivery, so no sleep remains
                    self.assertEqual(reads[-1], clock.tokenizations[0] + 200)

    def test_power_reads_on_an_m4_pro(self):
        """First read fails, the immediate second succeeds and finds the first unit's segments capped; the capped unit is
        retried, and the read after the retries finds nothing capped, so the retry replaces the unit. The gate's prime read
        comes first (no serving yet) and passes every serving, the retry included."""
        reads = []

        def fake_log(from_s, to_s, run=None):
            first = json.loads((self.dir / "aa" / "meta.json").read_text())["servings"].get("3")
            if not first:
                return [(0.0, 2, 0, 90000)]  # the gate's prime read, before any serving
            reads.append((from_s, to_s))
            if len(reads) == 1:
                raise bench.CouldNotMeasure("power: log exited 1")
            # a 30,000 mW budget from long before the job to the end of the first unit's segments; the log keeps it, so the
            # read after the retries returns the same records
            end = max(c["t1_ms"] for c in first[0]["cells"].values())
            return [(0.0, 2, 0, 30000), (end + 1, 2, 0, 90000)]
        saved = (bench.read_power_log, bench.machine_state, bench.start_budget_follower)
        bench.read_power_log = fake_log
        bench.machine_state = lambda: {"chip": "Apple M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "26.7.2"}
        follower = FakeFollower()
        bench.start_budget_follower = lambda: follower
        try:
            rc, out, aa = self.go("--mode", "units-aa", "--ref", "ref", "--kinds", "mixed", out="aa")
        finally:
            bench.read_power_log, bench.machine_state, bench.start_budget_follower = saved
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((aa / "meta.json").read_text())
        self.assertEqual(len(reads), 3)
        self.assertIs(meta["power_read"], True)
        self.assertNotIn("power_note", meta)
        self.assertEqual(meta["retried"], [3])
        self.assertTrue(meta["servings"]["3"][0]["power_flag"])
        self.assertFalse(meta["servings"]["3"][1]["power_flag"])
        self.assertEqual(meta["kept_units"], {"1k": [10, 10], "8k": [10, 10]})
        self.assertEqual(meta["gate"]["primed_mw"], 90000)
        for rec in meta["servings"]["3"]:  # the retry passes the gate too
            self.assertEqual(rec["gate"], {"start_c": 50.0, "budget_start": 90000, "budget_end": 90000, "waited_s": 0.0})
        first_t0_s = meta["servings"]["3"][0]["cells"]["R"]["t0_ms"] / 1000
        self.assertLess(abs(first_t0_s - 86400 - reads[0][0]), 120)  # the window starts 24 h before the first server

    def refused_power_job(self, out):
        """A mixed-units M4 Pro A/A job whose first servings of units 3, 11, 15, 19 and 23 are clock-flagged (all five retried
        once and passed) and whose power reads after the prime are refused as the log's record form was on 2026-12-16."""
        calls = []

        def flag(ref_mhz, cand_mhz, ref, cand):
            calls.append(1)
            return "CLOCK FLAG test" if len(calls) in (1, 3, 4, 5, 6) else None

        def log(from_s, to_s, run=None):
            if not json.loads((self.dir / out / "meta.json").read_text())["servings"]:
                return [(0.0, 2, 0, 90000)]
            raise bench.CouldNotMeasure("power: a record in another form")
        saved = {k: getattr(bench, k) for k in ("read_power_log", "machine_state", "start_budget_follower", "unit_clock_flag")}
        bench.read_power_log, bench.unit_clock_flag = log, flag
        bench.machine_state = lambda: {"chip": "Apple M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "26.7.2"}
        bench.start_budget_follower = lambda: FakeFollower()
        try:
            rc, text, run = self.go("--mode", "units-aa", "--ref", "ref", "--kinds", "mixed", out=out)
        finally:
            for k, v in saved.items():
                setattr(bench, k, v)
        self.assertEqual(rc, 0, text[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertIs(meta["power_read"], False)
        self.assertEqual(meta["power_note"], "POWER not read (power: a record in another form)")
        self.assertEqual(meta["retried"], [3, 11, 15, 19, 23])
        return run, meta

    def capped_at(self, meta, unit):
        """Records holding a 30,000 mW budget over the first serving of unit, 90,000 mW before and after."""
        cells = meta["servings"][str(unit)][0]["cells"].values()
        t0, t1 = min(c["t0_ms"] for c in cells), max(c["t1_ms"] for c in cells)
        first = min(c["t0_ms"] for s in meta["servings"].values() for r in s for c in r["cells"].values())
        return [(first - 3600_000, 2, 0, 90000), (t0 - 1, 2, 0, 30000), (t1 + 1, 2, 0, 90000)]

    def test_power_reread(self):
        run, meta = self.refused_power_job("pr")
        before = (run / "meta.json").read_text()
        windows = []
        # a cap on unit 7, not clock-flagged: the read would have retried 7 too, so only the attempt is written
        code, lines = bench.power_reread(run, read=lambda a, b: (windows.append((a, b)), self.capped_at(meta, 7))[1])
        self.assertEqual(code, 2)
        self.assertIn("choose retries [3, 7], the job served [3, 11, 15, 19, 23]", lines[0])
        self.assertEqual((run / "meta.json").read_text(), before)
        self.assertFalse((run / "meta.before-power-reread.json").exists())
        first_t0 = min(c["t0_ms"] for s in meta["servings"].values() for r in s for c in r["cells"].values()) / 1000
        self.assertEqual(windows[0][0], math.ceil(first_t0 - 86400))
        # no budget record between the read's start and the first serving (or the log no longer holds the window): refused
        for name, recs in (("empty", []), ("before the window", [(windows[0][0] * 1000 - 1, 2, 0, 90000)]),
                           ("other client", [(first_t0 * 1000 - 5, 1, 0, 90000)]), ("after", [(first_t0 * 1000 + 5, 2, 0, 90000)])):
            with self.subTest(name):
                code, lines = bench.power_reread(run, read=lambda a, b: recs)
                self.assertEqual(code, 2)
                self.assertIn("no clientId 2, details 0 record in the 24 h before the first serving", lines[0])
        self.assertEqual((run / "meta.json").read_text(), before)
        # a cap on the first serving of unit 19, already clock-flagged and retried: the same retries, so the read stands
        code, lines = bench.power_reread(run, read=lambda a, b: self.capped_at(meta, 19))
        self.assertEqual(code, 0, lines)
        self.assertIn("power-flagged units [19]", lines[0])
        new = json.loads((run / "meta.json").read_text())
        self.assertIs(new["power_read"], True)
        self.assertNotIn("power_note", new)
        self.assertEqual(new["kept_units"], {"1k": [10, 10], "8k": [10, 10]})
        self.assertEqual(new["power_reread"]["records"], 3)
        self.assertEqual((run / "meta.before-power-reread.json").read_text(), before)
        report = (run / "report.txt").read_text()
        self.assertNotIn("DROPPED UNITS", report)
        self.assertNotIn("POWER not read", report)
        self.assertIn("POWER not read", (run / "report.before-power-reread.txt").read_text())
        self.assertEqual(new["verdicts"], report.rstrip("\n").split("\n"))
        self.assertEqual(lines[1:], new["verdicts"])
        # once only
        code, lines = bench.power_reread(run, read=lambda a, b: self.capped_at(meta, 27))
        self.assertEqual(code, 2)
        self.assertIn("read again already", lines[0])

    def test_power_reread_refuses_other_jobs(self):
        run, meta = self.refused_power_job("pr2")
        for name, change, want in (("read", {"power_read": True}, "was not refused by the log"),
                                   ("note", {"power_note": "POWER not read (the chip X is not known to log the CPMS record)"}, "was not refused"),
                                   ("smoke", {"smoke": True}, "not a finished job"), ("dropped", {"dropped": {"job": "x"}}, "not a finished job"),
                                   ("chip", {"chip": "Apple M3 Pro"}, "not known to log"), ("revision", {"method_revision": 3}, "revision 4")):
            with self.subTest(name):
                (run / "meta.json").write_text(json.dumps(dict(meta, **change)))
                code, lines = bench.power_reread(run, read=lambda a, b: self.fail("read"))
                self.assertEqual(code, 2)
                self.assertIn(want, lines[0])

        # a refusal message holding parentheses of its own is still the log refusing the read
        nested = dict(meta, power_note="POWER not read (power: the log printed nothing (no closing count line))")
        (run / "meta.json").write_text(json.dumps(nested))
        self.assertEqual(bench.power_reread(run, read=lambda a, b: [])[0], 2)
        self.assertIn("no clientId 2", bench.power_reread(run, read=lambda a, b: [])[1][0])

        def broken(a, b):
            raise bench.CouldNotMeasure("power: log exited 1")
        (run / "meta.json").write_text(json.dumps(meta))
        self.assertEqual(bench.power_reread(run, read=broken), (2, ["POWER REREAD REFUSED (power: log exited 1)"]))
        self.assertFalse((run / "meta.before-power-reread.json").exists())

    def m4(self, follower, prime=((0.0, 2, 0, 90000),), out="gate", mode=("--mode", "units-aa", "--ref", "ref", "--kinds", "mixed"),
           **consts):
        """Run a mixed-units A/A job (or the job mode names) as an M4 Pro with no capped record, a given follower and gate
        constants. prime: the records every log read returns, or an exception to raise."""
        saved = {k: getattr(bench, k) for k in ("read_power_log", "machine_state", "start_budget_follower", *consts)}

        def log(from_s, to_s, run=None):
            if isinstance(prime, Exception):
                raise prime
            return list(prime)
        bench.read_power_log = log
        bench.machine_state = lambda: {"chip": "Apple M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "26.7.2"}
        bench.start_budget_follower = lambda: follower
        for k, v in consts.items():
            setattr(bench, k, v)
        try:
            return self.go(*mode, out=out)
        finally:
            for k, v in saved.items():
                setattr(bench, k, v)

    def test_revision_4_outside_and_lesto_candidates(self):
        """Every candidate serving reads C at 1,578 MHz and R at 1,540 (one arm, as LiteRT-LM read beside Lesto), at a 90,000 mW
        budget. The outside candidate keeps all ten units, gives lines with the clock gap and no arm verdict; a Lesto candidate
        with the same flags retries them all and has no verdict (arm-dependent clock flags), as in revision 3."""
        self.set_engine("ref", self.HOT, lesto=True)
        follower = FakeFollower()
        rc, out, aa = self.m4(follower)
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((aa / "meta.json").read_text())
        self.assertEqual((meta["method_revision"], meta["power_read"], meta["retried"]), (4, True, []))

        def cell_clock(out):
            turns = self.dir / out / "turns.jsonl"

            class CellClock(StubClock):
                def busy_median(self, t0, t1):
                    for line in turns.read_text().splitlines():
                        t = json.loads(line)
                        if t["start_ms"] == t0:
                            return {"R": 1540.0, "C": 1578.0}[t["cell"]]
                    raise AssertionError(f"no turn starts at {t0}")
            return CellClock
        for name, lesto in (("outside", False), ("lesto", True)):
            self.set_engine("cand", self.HOT if lesto else None, lesto=lesto)
            bench.TimedClock = cell_clock(name)
            rc, out, run = self.m4(FakeFollower(), out=name, mode=("--mode", "units-pair", "--ref", "ref", "--cand", "cand",
                                                                     "--kinds", "mixed", "--noise-from", str(aa)))
            pm = json.loads((run / "meta.json").read_text())
            report = (run / "report.txt").read_text()
            self.assertIs(pm["power_read"], True)
            flags = [r["clock_flag"] for s in pm["servings"].values() for r in s]
            self.assertTrue(all(f.startswith("CLOCK FLAG R 1540 C 1578") for f in flags), flags)
            if not lesto:
                self.assertEqual(rc, 0, out[-3000:])
                self.assertEqual(pm["retried"], [])
                self.assertEqual(pm["kept_units"], {"1k": [10, 10], "8k": [10, 10]})
                self.assertIn("ARM FLAGS C slower on 0 of 0 clock-flagged servings, p 1.000; 10 more kept", report)
                self.assertNotIn("NO VERDICT", report)
                self.assertNotIn("arm-dependent", report)
                gap = r"; clock gap C minus R \+38 MHz \(\+2\.47%\), median over 10 kept clock-flagged servings$"
                for label in ("1k", "8k", "1k cold", "8k warm"):
                    self.assertRegex(report, rf"(?m)^(FASTER|SLOWER|WITHIN NOISE) {label} [-+][0-9.]+% floor .*{gap}")
                self.assertIn("clock flag kept (revision 4", report)
            else:
                self.assertEqual(rc, 2, out[-3000:])
                self.assertEqual(len(pm["retried"]), bench.MAX_RETRY_SERVINGS)
                self.assertEqual(pm["kept_units"], {"1k": [0, 10], "8k": [0, 10]})
                self.assertIn("NO VERDICT (arm-dependent clock flags: C slower on 0 of 26", report)
                self.assertNotIn("clock gap", report)
                self.assertNotIn("clock flag kept", report)

    def test_gate_logs_every_serving(self):
        follower = FakeFollower()
        rc, out, run = self.m4(follower)
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["gate"], {"on": True, "mw": 50000, "total_s": 1620, "waited_s": 0.0, "primed_mw": 90000})
        self.assertEqual(sorted(meta["servings"], key=int), [str(g) for g in range(3, 40, 4)])
        for g, servings in meta["servings"].items():
            for rec in servings:
                self.assertEqual(rec["gate"], {"start_c": 50.0, "budget_start": 90000, "budget_end": 90000, "waited_s": 0.0})
        self.assertTrue(follower.stopped)
        self.assertIn("start 50.0 C; gate budget 90000 mW -> 90000 mW after 0.0 s", (run / "report.txt").read_text())

    def test_no_record_in_the_lookback_passes(self):
        rc, out, run = self.m4(FakeFollower(), prime=())
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertIsNone(meta["gate"]["primed_mw"])
        self.assertIsNone(meta["servings"]["3"][0]["gate"]["budget_end"])
        self.assertIn("gate budget none in force -> none in force after 0.0 s", (run / "report.txt").read_text())

    def test_gate_waits_then_serves(self):
        rc, out, run = self.m4(FakeFollower([30000, 30000, 51000]), GATE_POLL_S=0.05)
        self.assertEqual(rc, 0, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        first = meta["servings"]["3"][0]["gate"]
        self.assertEqual((first["budget_start"], first["budget_end"]), (30000, 51000))
        self.assertGreater(meta["gate"]["waited_s"], 0)

    def test_the_allowance_is_shared_by_every_unit(self):
        """Each unit waits about 2 polls; the 0.5 s allowance runs out after a few units, not at the first."""
        follower = FakeFollower([30000, 30000, 51000], cycle=True)
        rc, out, run = self.m4(follower, GATE_WAIT_TOTAL_S=0.5, GATE_POLL_S=0.1)
        self.assertEqual(rc, 2, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        stopped = meta["gate"]["stopped_at"]["unit"]
        self.assertGreater(stopped, 3)
        self.assertEqual(len(meta["servings"]), (stopped - 3) // 4)  # every unit before it served
        self.assertTrue(meta["failed"].startswith(f"FAILED the budget gate's waits passed 0.5 s before unit {stopped} serving 0"))
        self.assertIn("could not test", meta["failed"])
        self.assertIsNone(meta["finished_utc"])
        self.assertFalse((run / "report.txt").exists())
        self.assertTrue(follower.stopped)

    def test_gate_exhausted_at_the_first_unit(self):
        follower = FakeFollower([30000])
        rc, out, run = self.m4(follower, GATE_WAIT_TOTAL_S=0.3, GATE_POLL_S=0.05)
        self.assertEqual(rc, 2, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertTrue(meta["failed"].startswith("FAILED the budget gate's waits passed 0.3 s before unit 3 serving 0"), meta["failed"])
        self.assertEqual(meta["gate"]["stopped_at"]["budget_end"], 30000)
        self.assertEqual(meta["servings"], {})
        self.assertEqual((run / "turns.jsonl").read_text(), "")
        self.assertTrue(follower.stopped)

    def test_a_stream_that_stops_mid_job_drops_the_job(self):
        follower = FakeFollower([90000], alive=4)  # alive for the gates of units 3, 7 and 11 (liveness is read after each value)
        rc, out, run = self.m4(follower)
        self.assertEqual(rc, 2, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["dropped"], {"job": "budget gate: log stream stopped"})
        self.assertEqual(sorted(meta["servings"], key=int), ["3", "7", "11"])
        self.assertTrue(follower.stopped)

    def test_a_stream_stopped_at_the_start_starts_no_server(self):
        follower = FakeFollower([90000], alive=False)
        rc, out, run = self.m4(follower)
        self.assertEqual(rc, 2, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["failed"], "FAILED budget gate: log stream stopped: no server started")
        self.assertIsNone(meta["finished_utc"])
        self.assertEqual(meta["servings"], {})
        self.assertTrue(follower.stopped)

    def test_a_failed_prime_read_starts_no_server(self):
        follower = FakeFollower()
        rc, out, run = self.m4(follower, prime=bench.CouldNotMeasure("power: log exited 1"))
        self.assertEqual(rc, 2, out[-3000:])
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["failed"], "FAILED budget gate: power: log exited 1: no server started")
        self.assertEqual(meta["servings"], {})
        self.assertTrue(follower.stopped)

    def test_no_macmon_refused_before_any_server(self):
        bench.find_macmon = lambda: None
        rc, out, run = self.go("--mode", "units-aa", "--ref", "ref", out="nomacmon")
        self.assertEqual(rc, 2)
        self.assertIn("refused: no macmon", out)
        self.assertFalse(list(run.glob("server-*.log")))

    def test_hot_gpu_fails_before_any_server(self):
        bench.macmon_gpu_temp = lambda p: 80.0
        saved = bench.cooldown
        bench.cooldown = lambda *a, **k: {"start_c": 80.0, "end_c": 80.0, "waited_s": 600}
        try:
            rc, out, run = self.go("--mode", "units-aa", "--ref", "ref", out="hot")
        finally:
            bench.cooldown = saved
        self.assertEqual(rc, 2)
        self.assertIn("FAILED the GPU read 80.0 C", out)
        self.assertFalse(list(run.glob("server-*.log")))


class FloorSourceTests(unittest.TestCase):
    def aa_meta(self, **over):
        cell = {"name": "R", "engine": "ref", "env": {}, "checkpoint": "standard", "checkpoint_fingerprint": "f", "drafter_fingerprint": None}
        meta = {"method": 4, "job": "aa", "chip": "M", "gpu_cores": "20", "memory_gb": 64, "units": list(range(40)),
                "finished_utc": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds"), "smoke": False,
                "swap_flag": {"R": False, "R2": False}, "kept_units": {"1k": [10, 10], "8k": [9, 10], "16k": [26, 30]}, "determinism": {"identical": 240, "of": 240},
                "power_read": True, "cells": [cell, dict(cell, name="R2")], "engines": {"ref": {"command": "x"}}, "dropped": {},
                "lesto_versions": {"ref": {"sha": "abc1234"}}, "set": {"name": "general-80", "sha256": "s1"}, "determinism_fail": False}
        meta.update(over)
        return meta

    def cand(self, **over):
        meta = self.aa_meta(job="pair", started_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        for k in ("finished_utc", "kept_units", "determinism", "determinism_fail"):
            meta.pop(k)
        meta.update(over)
        return meta

    def problem(self, aa, cand):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "meta.json").write_text(json.dumps(aa))
            return bench.units_floor_source_problem(d, cand_meta=cand)

    def test_accepts_and_refuses_each_field(self):
        self.assertIsNone(self.problem(self.aa_meta(), self.cand()))
        cases = {
            "chip": (self.aa_meta(chip="X"), self.cand()),
            "units": (self.aa_meta(units=list(range(3, 40, 4))), self.cand()),
            "old": (self.aa_meta(finished_utc=(datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")), self.cand()),
            "after": (self.aa_meta(finished_utc=(datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(timespec="seconds")), self.cand()),
            "smoke": (self.aa_meta(smoke=True), self.cand()),
            "swap": (self.aa_meta(swap_flag={"R": False, "R2": True}), self.cand()),
            "swap not recorded": (self.aa_meta(swap_flag={"R": False}), self.cand()),
            "kept shape": (self.aa_meta(kept_units={"1k": [11, 10], "8k": [10, 10], "16k": [30, 30]}), self.cand()),
            "kept missing": (self.aa_meta(kept_units={"1k": [10, 10], "8k": [10, 10]}), self.cand()),
            "determinism": (self.aa_meta(determinism={"identical": 239, "of": 240}), self.cand()),
            "power": (self.aa_meta(power_read=False), self.cand()),
            "power type": (self.aa_meta(power_read="true"), self.cand(power_read="true")),
            "env": (self.aa_meta(), self.cand(cells=[{"name": "R", "engine": "ref", "env": {"X": "1"}, "checkpoint": "standard",
                                                      "checkpoint_fingerprint": "f", "drafter_fingerprint": None}])),
            "command": (self.aa_meta(engines={"ref": {"command": "y"}}), self.cand()),
            "sha": (self.aa_meta(lesto_versions={"ref": {"sha": "def5678"}}), self.cand()),
            "method 3": (self.aa_meta(method=3), self.cand()),
            "set": (self.aa_meta(set={"name": "general-80", "sha256": "s2"}), self.cand()),
            "cores unread": (self.aa_meta(gpu_cores="unknown"), self.cand(gpu_cores="unknown")),
            "sha unread": (self.aa_meta(lesto_versions={"ref": {}}), self.cand(lesto_versions={"ref": {}})),
            "decode note": (self.aa_meta(decode_note="first-event tokens not counted"), self.cand()),
            "no dropped field": ({k: v for k, v in self.aa_meta().items() if k != "dropped"}, self.cand()),
            "lesto sha missing both": (self.aa_meta(engines={"ref": {"command": "{lesto} serve"}}, lesto_versions={}),
                                       self.cand(engines={"ref": {"command": "{lesto} serve"}}, lesto_versions={})),
            "determinism failed": (self.aa_meta(determinism_fail=True), self.cand()),
            "missing": ({k: v for k, v in self.aa_meta().items() if k != "determinism"}, self.cand()),
            "revision": (self.aa_meta(), self.cand(method_revision=1)),  # an A/A from before the budget gate
            "revision newer": (self.aa_meta(method_revision=1), self.cand()),
            "revision 2 A/A, revision 3 job": (self.aa_meta(method_revision=2), self.cand(method_revision=3)),
            "revision 2 A/A, revision 4 job": (self.aa_meta(method_revision=2), self.cand(method_revision=4)),
            "revision 4 A/A, revision 3 job": (self.aa_meta(method_revision=4), self.cand(method_revision=3)),
            "revision 3 A/A, revision 5 job": (self.aa_meta(method_revision=3), self.cand(method_revision=5)),
        }
        self.assertIsNone(self.problem(self.aa_meta(method_revision=1), self.cand(method_revision=1)))
        # revision 4 left the A/A job unchanged: a revision 4 job takes a revision 3 A/A's floor
        self.assertIsNone(self.problem(self.aa_meta(method_revision=3), self.cand(method_revision=4)))
        self.assertIsNone(self.problem(self.aa_meta(kept_units={"1k": [8, 10], "8k": [10, 10], "16k": [30, 30]}), self.cand()))  # per length
        for name, (aa, cand) in cases.items():
            with self.subTest(name):
                self.assertIsNotNone(self.problem(aa, cand))


class QualityTests(unittest.TestCase):
    def test_fields_must_match_c(self):
        meta = {"cells": [{"name": "R"}, {"name": "C", "engine": "e", "checkpoint": "lesto", "checkpoint_fingerprint": "f",
                                           "drafter_fingerprint": "d", "env": {"LESTO_HEAD_SHORTLIST": "1"}}],
                "engines": {"e": {"command": "{lesto} serve"}}, "lesto_versions": {"e": {"sha": "abc1234"}}}
        q = {"engine": "e", "engine_command": "{lesto} serve", "checkpoint": "lesto", "checkpoint_fingerprint": "f", "drafter_fingerprint": "d",
             "lesto_sha": "abc1234", "env": {"LESTO_HEAD_SHORTLIST": "1"}}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cand"
            path.mkdir()
            for name, over, want in (("no env", {"env": None}, "SAME QUALITY NONE (env not recorded)"),
                                     ("env", {"env": {}}, "SAME QUALITY NONE (env)"), ("sha", {"lesto_sha": "x"}, "SAME QUALITY NONE (lesto_sha)")):
                with self.subTest(name):
                    m = {k: v for k, v in dict(q, **over).items() if v is not None}
                    (path / "meta.json").write_text(json.dumps(m))
                    self.assertEqual(bench.same_quality_line(meta, (path, path)), want)


if __name__ == "__main__":
    unittest.main()
