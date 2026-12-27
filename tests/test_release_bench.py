#!/usr/bin/env python3
"""Method 5 checks beyond the contract, using method 4's in-process servers and clock."""
import contextlib
import importlib.util
import io
import json
import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_bench_units import JobClock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("release_bench", ROOT / "scripts" / "release_bench.py")
rb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rb)
bench = rb.bench


class Reading(unittest.TestCase):
    def test_orders_balance_each_pair_and_language(self):
        for orders in (rb.MIXED_ORDERS, rb.LONG_ORDERS):
            for name in "RDO":
                for slot in range(3):
                    count = sum(o[slot] == name for o in orders)
                    self.assertIn(count, (3, 4) if len(orders) == 10 else (6, 7, 8))
            for cand in "DO":
                first = [o.index("R") < o.index(cand) for o in orders]
                for en, it in zip(first[::2], first[1::2]):
                    self.assertNotEqual(en, it)
                self.assertLessEqual(abs(sum(first[::2]) - sum(first[1::2])), 1)

    def test_interval_comparisons_before_rounding(self):
        groups = {i: [0.0] for i in range(4)}
        for lo, hi, verdict in ((-1, 1, "LEVEL"), (1, 1.1, "NO VERDICT"), (-1.1, -1, "NO VERDICT"),
                                (1.00001, 1.1, "FASTER"), (-1.1, -1.00001, "SLOWER")):
            with patch.object(bench, "unit_bootstrap", return_value=(lo, hi, 0)):
                reading = rb.read_length(groups, {i: i < 2 for i in groups}, set(), 4)
                self.assertEqual(reading["verdict"], verdict)

    def test_paired_share_uses_only_eligible_kept_turns_and_precedes_interval(self):
        meta = {"units": rb.load_plan("shortlist"), "serving_order": rb.served(False),
                "power_read": True, "smoke": False, "swap_flag": {"O": False}}
        turns = []
        for g in range(2, 30, 3):
            for i in range(6):
                for cell in "RD":
                    speed = 100 if cell == "R" else 110
                    if g == 2 or (g == 5 and i < 4):
                        speed = None if cell == "D" or g == 5 else speed
                    if g == 8 and i < 5 and cell == "D":
                        speed = None
                    turns.append(dict(unit=g, slot=i // 3, turn=1 + i % 3, size="8k", cell=cell, decode_tok_s=speed))
        self.assertIn("FASTER", rb.speed_line(meta, turns, "D", "8k", {2}))  # exactly 45 of 50
        turns[-1]["decode_tok_s"] = None
        with patch.object(bench, "unit_bootstrap", return_value=(0.9, 2, 1)):
            self.assertIn("paired turns: 44 of 50", rb.speed_line(meta, turns, "D", "8k", {2}))
        meta.update(swap_flag={"O": True}, power_read=False)
        self.assertIn("swap flag", rb.speed_line(meta, turns, "D", "8k", set()))


class Release(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.config = json.loads((ROOT / "scripts" / "bench-config.json").read_text())
        model = self.root / "model"
        model.mkdir()
        for key in ("checkpoints", "drafters"):
            self.config[key] = {name: str(model) for name in self.config[key]}
        self.config_path = self.root / "config.json"
        self.config_path.write_text(json.dumps(self.config))
        self.folder = self.root / "run"
        self.job = JobClock(tokenize_s=120)
        self.active = []
        self.clock = Mock()
        self.clock.busy_median.side_effect = lambda a, b: (1600, 1200, 1500)[self.names.index(self.last)]
        self.names = "RDO"
        self.reads = []
        self.swap = 0
        stack.enter_context(patch.object(rb, "time", self.job))
        stack.enter_context(patch.multiple(bench, time=self.job, machine_state=lambda: {
            "chip": "Apple M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "test"},
            load_state=dict, swap_used=lambda: self.swap, thermal_pressure=lambda: 0, find_macmon=lambda: "macmon",
            macmon_gpu_temp=lambda path: 50, TimedClock=lambda path: self.clock, read_power_log=self.power,
            read_engine_version=lambda spec, values: ("lesto 1.0.0-1234567", "1234567"),
            Server=self.server, post_stream=self.post, count_first_event_tokens=self.job.count_tokens))

    @contextlib.contextmanager
    def server(self, name, command, port, log_path, env, **kwargs):
        self.last = name
        self.assertFalse(self.active)
        self.active.append(name)
        try:
            spec = self.config["engines"][rb.ENGINES[name]]
            with log_path.open("a") as log:
                print("Hot prefix cache: ENABLED (capacity=32, mem-cap=2048.0 MB)", file=log)
                for line in spec.get("log_must", []):
                    print(line, file=log)
            with self.job.server(name, command, port, log_path, env) as server:
                yield server
        finally:
            self.active.pop()

    def post(self, *args, **kwargs):
        start = self.job.now
        result = self.job.post(*args, **kwargs)
        self.job.now = start + 10  # three turns of 10 seconds per cell at 16k
        if self.last == "D" and self.job.now <= self.job.start + 90:
            result["text"] = "different"
        return result

    def power(self, start, end):
        self.reads.append(self.job.now)
        self.window = (start, end)
        return [(start * 1000, 2, 0, 30000), ((self.job.start + 90) * 1000, 2, 0, 48000)]

    def call(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rb.main([str(arg) for arg in args])
        self.assertEqual(self.active, [])
        return code, buf.getvalue()

    def measure(self, *args):
        return self.call("run", "--lesto", sys.executable, "--out", self.folder, "--config", self.config_path, *args)

    def test_late_power_and_capped_difference_with_large_clock_gap(self):
        code, out = self.measure()
        self.assertEqual(code, 0, out)
        self.assertEqual(self.reads, [self.job.tokenizations[0] + 180])
        self.assertIn("gap 25.00%", out)
        self.assertIn("CLOCK D median busy GPU clock: 1200 MHz", out)
        self.assertIn("UNIT 0 ROD capped", out)
        self.assertIn("SPEED D 16k LEVEL", out)
        self.assertIn("19 of 20 units", out)
        self.assertIn("EXACT FAIL D (3 of 210 differ", out)
        self.assertIn("IDENTICAL O 210 of 210", out)
        self.assertEqual(out, (self.folder / "report.txt").read_text())
        self.clock.stop.assert_called_once()
        self.assertEqual(self.call("power-reread", self.folder)[0], 2)
        self.assertEqual(len(self.reads), 1)

    def test_a_pause_splits_the_run_and_changes_nothing_it_serves(self):
        idle, sleep = [], self.job.sleep

        def watched(seconds):
            if seconds == 300:
                idle.append(list(self.active))  # the servers running when a pause starts
            sleep(seconds)

        def served():
            rows = [json.loads(line) for line in (self.folder / "turns.jsonl").read_text().splitlines()]
            return [(r["unit"], r["cell"], r["conv"], r["turn"]) for r in rows]
        with patch.object(self.job, "sleep", watched):
            plain_code, plain = self.measure()
        self.assertEqual(idle, [])
        first_served = served()
        first = json.loads((self.folder / "meta.json").read_text())
        self.assertNotIn("pauses", first)
        self.assertNotIn("PAUSES", plain)
        self.folder = self.root / "paused"
        with patch.object(self.job, "sleep", watched):
            code, out = self.measure("--pause", "5")
        self.assertEqual(idle, [[], [], [], []])
        self.assertEqual((plain_code, code), (0, 0), out)
        meta = json.loads((self.folder / "meta.json").read_text())
        self.assertEqual([p["before_unit"] for p in meta["pauses"]["taken"]], [6, 12, 18, 24])
        for p in meta["pauses"]["taken"]:
            self.assertEqual(p["to_s"] - p["from_s"], 300)
            last = max(c["t1_ms"] for c in meta["servings"][str(p["before_unit"] - 1)]["cells"].values()) / 1000
            then = min(c["t0_ms"] for c in meta["servings"][str(p["before_unit"])]["cells"].values()) / 1000
            self.assertLessEqual(last, p["from_s"])
            self.assertGreaterEqual(then, p["to_s"])
        self.assertEqual(served(), first_served)
        cells = [c for unit in meta["servings"].values() for c in unit["cells"].values()]
        self.assertLess(self.window[0], min(c["t0_ms"] for c in cells) / 1000)
        self.assertGreaterEqual(self.window[1], max(c["t1_ms"] for c in cells) / 1000)
        self.assertEqual(meta["serving_order"], first["serving_order"])
        self.assertEqual(meta["units"], first["units"])
        self.assertIn("PAUSES: 4 of 5 min, one after every 6 units.", out)
        self.assertEqual(self.call("score", self.folder), (0, out))

    def test_a_pause_is_refused_outside_a_full_run_or_its_range(self):
        for extra in (("--pause", "5", "--smoke"), ("--pause", "5", "--fill", self.root / "first"),
                      ("--pause", "0"), ("--pause", "31"), ("--pause", "nan"), ("--pause", "five")):
            code, out = self.measure(*extra)
            self.assertEqual(code, 2, extra)
            self.assertIn("--pause", out)
            self.assertFalse(self.folder.exists())

    def test_smoke_goes_through_tokenization_and_power_despite_swap(self):
        with patch.object(bench, "swap_used", side_effect=[0, 1] + [1] * 6):
            code, out = self.measure("--smoke", "--optin", "none")
        self.assertEqual(code, 0, out)
        meta = json.loads((self.folder / "meta.json").read_text())
        self.assertEqual(meta["swap_flag"], {"R": True, "D": False})
        self.assertEqual(self.reads, [self.job.tokenizations[0] + 180])
        self.assertIn("EXACT NONE D (smoke: 15 of 18", out)
        self.assertNotIn("swap flag", out)
        self.assertNotIn("SAME QUALITY", out)
        self.assertEqual(self.call("score", self.folder, "--quality-from", "a", "b")[0], 2)
        meta["smoke"] = False
        (self.folder / "meta.json").write_text(json.dumps(meta))
        self.assertEqual(self.call("score", self.folder)[0], 2)

    def test_token_count_failure_and_truncated_run_never_score(self):
        with patch.object(bench, "count_first_event_tokens", side_effect=bench.CouldNotMeasure("token count failed")):
            code, text = self.measure("--smoke")
        self.assertEqual((code, len(text.splitlines())), (2, 1))
        self.assertFalse(self.reads)
        self.assertFalse((self.folder / "report.txt").exists())
        self.assertEqual(self.call("power-reread", self.folder)[0], 2)
        self.folder = self.root / "truncated"
        self.assertEqual(self.measure("--smoke")[0], 0)
        path = self.folder / "turns.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]))
        self.assertEqual(self.call("score", self.folder)[0], 2)

    def test_interrupts_unwind_the_server_and_sampler(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous = signal.getsignal(sig)
            self.folder = self.root / sig.name
            with patch.object(bench, "post_stream", side_effect=lambda *a, **k: os.kill(os.getpid(), sig)):
                code, text = self.measure()
            self.assertEqual((code, len(text.splitlines())), (2, 1))
            self.assertIn(sig.name, text)
            self.assertEqual(signal.getsignal(sig), previous)
            self.clock.stop.assert_called_once()
            self.clock.reset_mock()
            self.assertEqual(self.call("score", self.folder)[0], 2)

    def test_stop_during_the_power_wait_keeps_a_finished_run(self):
        with patch.object(rb, "read_power", side_effect=KeyboardInterrupt("SIGTERM")):
            code, text = self.measure()
        self.assertEqual((code, len(text.splitlines())), (2, 1))
        code, out = self.call("score", self.folder)
        self.assertEqual(code, 0, out)
        self.assertIn("POWER not read (stopped before the read)", out)
        self.assertEqual(out.count("NO VERDICT (power not read)"), 6)
        self.assertTrue((self.folder / "reply-hashes.json").exists())
        meta = json.loads((self.folder / "meta.json").read_text())
        last = max(s["t1_ms"] for u in meta["servings"].values() for s in u["cells"].values()) / 1000
        self.assertLess(self.job.now, last + bench.POWER_LOG_DELAY_S)
        code, out = self.call("power-reread", self.folder)
        self.assertEqual(code, 0, out)
        self.assertEqual(len(self.reads), 1)
        self.assertGreaterEqual(self.reads[0], last + bench.POWER_LOG_DELAY_S - 0.001)  # late records had time to arrive
        self.assertNotIn("power not read", out)

    def test_a_power_reading_outlives_a_failed_report(self):
        for command in ("run", "power-reread"):
            self.folder = self.root / command
            if command == "power-reread":
                with patch.object(bench, "read_power_log", side_effect=bench.CouldNotMeasure("log failed")):
                    self.assertEqual(self.measure("--smoke")[0], 2)
            with patch.object(rb, "report", side_effect=AttributeError("report failed")):
                code, text = self.measure("--smoke") if command == "run" else self.call("power-reread", self.folder)
            self.assertEqual((code, len(text.splitlines())), (2, 1), text)
            meta = json.loads((self.folder / "meta.json").read_text())
            self.assertTrue(meta["power_read"])
            self.assertTrue(all(s["power"] for u in meta["servings"].values() for s in u["cells"].values()))
            code, out = self.call("score", self.folder)
            self.assertEqual(code, 0, out)
            self.assertNotIn("POWER not read", out)

    def test_a_first_read_without_any_budget_record_is_not_a_reading(self):
        other = [(self.job.now * 1000, bench.POWER_CLIENT, bench.POWER_DETAILS + 1, 30000)]
        for i, records in enumerate(([], other)):
            self.folder = self.root / f"empty{i}"
            with patch.object(bench, "read_power_log", return_value=records):
                code, out = self.measure()
            self.assertEqual(code, 2, out)
            self.assertIn("POWER not read (no budget record in the whole window)", out)
            self.assertEqual(out.count("NO VERDICT (power not read)"), 6)
        self.assertEqual(self.call("power-reread", self.folder)[0], 0)
        # records after the start only: the servings before them are not capped, and the read counts
        self.folder = self.root / "late"
        with patch.object(bench, "read_power_log", side_effect=lambda a, b: [((b - 2) * 1000, bench.POWER_CLIENT, bench.POWER_DETAILS, 48000)]):
            code, out = self.measure()
        self.assertEqual(code, 0, out)
        self.assertNotIn("power not read", out)

    def test_failure_note_progress_and_drafted_turns(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code, out = self.measure("--smoke")
        self.assertEqual(code, 0, out)
        self.assertIn("R unit 0 ", err.getvalue())
        self.assertNotIn(" unit 0 en", out)
        meta = json.loads((self.folder / "meta.json").read_text())
        turns = [dict(cell=n, drafter_attempts=a) for n, a in (("R", None), ("D", 7), ("D", None), ("O", None))]
        self.assertEqual(rb.drafter_lines(meta, turns), ["DRAFTER D drafted on 1 of 2 turns", "DRAFTER O drafted on 0 of 1 turns"])
        self.folder = self.root / "failed"
        with patch.object(bench, "post_stream", side_effect=OSError("connection lost")):
            self.assertEqual(self.measure("--smoke")[0], 2)
        meta = json.loads((self.folder / "meta.json").read_text())
        self.assertIn("connection lost", meta["failed"])
        self.assertIsNone(meta["finished_utc"])

    def test_interrupt_during_sampler_start_waits_for_the_handle(self):
        events = []

        def start():
            os.kill(os.getpid(), signal.SIGTERM)
            events.append("started")

        self.clock.start.side_effect = start
        self.clock.stop.side_effect = lambda: events.append("stopped")
        code, text = self.measure()
        self.assertEqual(code, 2)
        self.assertIn("SIGTERM", text)
        self.assertEqual(events, ["started", "stopped"])
        self.assertFalse(self.reads)

    def test_reference_slice_requires_a_pair_and_all_parts(self):
        self.assertEqual(self.measure("--quality-check", "slice")[0], 2)
        self.assertFalse(self.folder.exists())
        self.assertEqual(self.measure()[0], 0)
        self.assertEqual(self.call("score", self.folder, "--quality-check", "slice")[0], 2)
        meta = json.loads((self.folder / "meta.json").read_text())
        base = dict(meta["quality_reference"], kind="quality", quality_method=1, smoke=False, dropped={},
                    finished_utc=meta["finished_utc"], tool_sha256="a" * 64, sets_sha256="s" * 64, prompts_sha256="p" * 64,
                    lesto_version=meta["lesto_version"], n={"math": 60, "know": 40})
        items = [dict(part=p, id=str(i), sha256=str(i), correct=True) for p in rb.quality.PARTS for i in range(60 if p == "math" else 40)]

        def side(folder, details, rows):
            folder.mkdir(exist_ok=True)
            (folder / "meta.json").write_text(json.dumps(details))
            (folder / "quality-items.json").write_text(json.dumps({"items": rows, "smoke": False}))
            return folder

        ref = side(self.root / "ref", base, items)
        o = meta["cells"][2]
        command = meta["engines"][o["engine"]]["command"]
        candidate = side(self.root / "candidate", dict(base, **o, engine_command=command), [dict(x, correct=False) for x in items])
        for bad in ({"engine_command": "changed"}, {"quality_method": 2}, {"sets_sha256": "z" * 64}, {"smoke": True}, {}):
            check = side(self.root / "check", dict(base, **bad), items if bad else items[:-1])
            code, out = self.call("score", self.folder, "--quality-from", candidate, ref, "--quality-check", check)
            self.assertEqual(code, 0)
            self.assertIn("QUALITY REFERENCE CHECK NONE (", out)
            self.assertIn("SAME QUALITY NONE (quality reference check not made)", out)
        side(check, base, items)
        code, out = self.call("score", self.folder)
        self.assertEqual(code, 0)
        self.assertIn("SAME QUALITY FAIL", out)
        side(candidate, dict(base, **o, engine_command="wrong"), items)
        self.assertIn("SAME QUALITY NONE (engine_command)", self.call("score", self.folder)[1])

        # A run with the links supplied up front must also remember them for score.
        self.folder = self.root / "linked"
        result = self.measure("--quality-from", candidate, ref, "--quality-check", check)
        self.assertIn("SAME QUALITY NONE (engine_command)", result[1])
        self.assertEqual(self.call("score", self.folder), result)


if __name__ == "__main__":
    unittest.main()
