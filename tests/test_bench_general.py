#!/usr/bin/env python3
"""scripts/bench.py method 3 (the general set) against a fake server; no model, no GPU. Run: python3 tests/test_bench_general.py"""
import contextlib
import hashlib
import importlib.util
import io
import json
import shlex
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
HOT_CACHE_2GB = "Hot prefix cache: ENABLED (capacity=32, mem-cap=2048.0 MB)"  # the line Lesto logs at its 2 GB default (src/server.zig)
spec = importlib.util.spec_from_file_location("bench", ROOT / "scripts" / "bench.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
bench.START_POLL_S = 0.05  # the fake server answers within a poll or two
bench.find_macmon = lambda: None  # a laptop run has no macmon; a test that wants one patches it
bench.machine_state = lambda: {"chip": "Fake M4 Pro", "gpu_cores": "20", "memory_bytes": str(64 << 30), "macos": "26.7.2"}
real_swap_used = bench.swap_used
bench.swap_used = lambda: 0
FAKE = ROOT / "tests" / "bench_fake_server.py"
REAL_SET = ROOT / "scripts" / "bench-sets" / "general-70"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if Path(path).exists() else []


def make_set(path, blocks=2, per_block=2):
    """A small set in the real set's format: blocks of conversations with a system prompt, a user turn and two follow-ups."""
    path.mkdir(parents=True)
    rows = []
    for b in range(1, blocks + 1):
        for i in range(per_block):
            lang = "en" if i % 2 == 0 else "it"
            rows.append({"id": f"{lang}-1k-b{b}-{i:02d}", "lang": lang, "size": "1k", "block": b,
                         "messages": [{"role": "system", "content": "Answer only from the text."},
                                      {"role": "user", "content": f"Text {b}.{i}: " + "alpha beta gamma " * (20 + 7 * i + b) + "\n\nSummarize."}],
                         "followups": [f"First follow-up {b}.{i}?", f"Second follow-up {b}.{i}?"]})
    (path / "conversations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def assert_env_is(case, env, expected):
    """env equals expected, compared so that a failure prints key names and the expected keys' values only: an environment
    can hold the shell's secrets, and a test's failure message must never print them."""
    case.assertEqual(sorted(env), sorted(expected), "the environment's variable names differ")
    case.assertEqual({k: env[k] for k in expected}, expected)


class Setup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.ckpt = self.dir / "ckpt"
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text("{}")
        self.set_dir = self.dir / "set"
        self.convs = make_set(self.set_dir)
        self.engines = {}

    def engine(self, name, flags="", **extra):
        """An engine whose fake server records its requests in its own file, so a test can tell the cells apart."""
        record = self.dir / f"rec-{name}.jsonl"
        spec = {"command": f"{sys.executable} {FAKE} --port {{port}} --record {record} --general --reply-tokens 30 {flags}",
                "version": f"{sys.executable} -c \"print('fake 1.0.0')\"", "version_prefix": "fake "}
        spec.update(extra)
        self.engines[name] = spec
        return record

    def config(self, modes):
        path = self.dir / "config.json"
        path.write_text(json.dumps({"checkpoints": {"standard": str(self.ckpt), "lesto": str(self.ckpt)}, "engines": self.engines, "modes": modes}))
        return path

    def release(self, *cells):
        """A general-release mode on the standard checkpoint: cells are (name, engine) pairs."""
        return self.config({"general-release": {"standard": [{"name": n, "engine": e, "checkpoint": "standard"} for n, e in cells]}})

    def go(self, config, *argv, mode="general-release", out="run", checkpoint="standard"):
        args = bench.build_parser().parse_args(["run", "--mode", mode, "--checkpoint", checkpoint, "--config", str(config), "--out", str(self.dir / out),
                                                "--set", str(self.set_dir), "--port", str(free_port()), "--rest", "0", *argv])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.run(args)
        return rc, buf.getvalue(), self.dir / out

    def noise_source(self, name="noise", **over):
        """A folder that is a valid noise source for a job started now on this machine; over replaces or (with None) removes a meta key."""
        folder = self.dir / name
        folder.mkdir(exist_ok=True)
        meta = {"method": 3, "method_version": 3, "run_id": f"release-standard-{name}", "mode": "general-release", "checkpoint": "standard", "smoke": False,
                "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "macmon": True, "clock_flags": [], "swap_flag": {}, "dropped": {},
                "verdicts": ["DETERMINISM PASS", "EXACT PASS S1"], "noise_gap_pct": 0.4, **bench.machine_identity(bench.machine_state())}
        meta.update(over)
        meta = {k: v for k, v in meta.items() if v is not None}
        (folder / "meta.json").write_text(json.dumps(meta))
        return folder

    def measured(self, record):
        return [r for r in jsonl(record) if r["messages"][0]["content"] != "Say OK."]


class CellTests(unittest.TestCase):
    CONFIG = {
        "engines": {"lesto-ref": {"command": "x", "env": {"LESTO_LATIN_HEAD_OFF": "1"}}, "lesto-drafter": {"command": "x", "env": {}},
                    "lesto-plain": {"command": "x"}, "lesto-pld": {"command": "x"}, "optin-a": {"command": "x", "env": {"A": "1"}},
                    "mlx-lm": {"command": "x"}},
        "modes": {
            "general-release": {
                "standard": [{"name": "S0", "engine": "lesto-ref", "checkpoint": "standard"}, {"name": "S1", "engine": "lesto-drafter", "checkpoint": "standard"},
                             {"name": "S0-again", "engine": "lesto-ref", "checkpoint": "standard"}],
                "lesto": [{"name": "L0ref", "engine": "lesto-ref", "checkpoint": "lesto"}, {"name": "L0", "engine": "lesto-plain", "checkpoint": "lesto"},
                          {"name": "L1", "engine": "lesto-drafter", "checkpoint": "lesto"}]},
            "general-pld": {
                "standard": [{"name": "S0", "engine": "lesto-ref", "checkpoint": "standard"}, {"name": "S0-pld", "engine": "lesto-pld", "checkpoint": "standard"}],
                "lesto": [{"name": "L0ref", "engine": "lesto-ref", "checkpoint": "lesto"}, {"name": "L0-pld", "engine": "lesto-pld", "checkpoint": "lesto"}]},
            "general-optin": {"short": [{"name": "L0ref", "engine": "lesto-ref", "checkpoint": "lesto"}, {"name": "opt-{optin}", "engine": "optin-a", "checkpoint": "lesto"}]},
            "general-field": {"field": [{"name": "S0", "engine": "lesto-ref", "checkpoint": "standard"}, {"name": "{engine}", "engine": "{engine}", "checkpoint": "standard"}]},
        }}

    def names(self, *a, **kw):
        return [c["name"] for c in bench.general_cells(self.CONFIG, *a, **kw)]

    def test_cell_names_follow_the_spec(self):
        self.assertEqual(self.names("general-release", "standard"), ["S0", "S1", "S0-again"])
        self.assertEqual(self.names("general-release", "lesto"), ["L0ref", "L0", "L1"])
        self.assertEqual(self.names("general-pld", "standard"), ["S0", "S0-pld"])
        self.assertEqual(self.names("general-pld", "lesto"), ["L0ref", "L0-pld"])
        self.assertEqual(self.names("general-optin", "lesto", optin="short"), ["L0ref", "opt-short"])
        self.assertEqual(self.names("general-field", "standard", engine="mlx-lm"), ["S0", "mlx-lm"])

    def test_a_cell_carries_its_engine_checkpoint_and_switches(self):
        cells = bench.general_cells(self.CONFIG, "general-optin", "lesto", optin="short")
        self.assertEqual(cells[0], {"name": "L0ref", "engine": "lesto-ref", "checkpoint": "lesto", "env": {"LESTO_LATIN_HEAD_OFF": "1"}})
        self.assertEqual(cells[1]["env"], {"A": "1"})
        self.assertEqual(bench.general_cells(self.CONFIG, "general-field", "standard", engine="mlx-lm")[1]["env"], {})

    def test_a_request_the_config_cannot_serve_is_an_error(self):
        for args, kw in ((("general-release", "nothing"), {}), (("general-optin", "lesto"), {"optin": "missing"}), (("general-field", "standard"), {"engine": "nope"}),
                         (("general-release", "standard"), {"engine": "mlx-lm"}), (("general-optin", "standard"), {"optin": "short"}), (("not-a-mode", "standard"), {})):
            with self.assertRaises(ValueError, msg=(args, kw)):
                bench.general_cells(self.CONFIG, *args, **kw)


class RunTests(Setup):
    def test_rounds_rotate(self):
        recs = {n: self.engine(n) for n in ("e0", "e1", "e2")}
        cfg = self.release(("S0", "e0"), ("S1", "e1"), ("S0-again", "e2"))
        rc, out, run = self.go(cfg)
        self.assertEqual(rc, 0, out)
        served = [(w[0], w[1].rstrip(":")) for w in (line.split() for line in out.splitlines()) if len(w) > 1 and w[0] in ("S0", "S1", "S0-again") and not w[1].startswith("block")]
        b1, b2 = [c["id"] for c in self.convs if c["block"] == 1], [c["id"] for c in self.convs if c["block"] == 2]
        order1, order2 = ["S0", "S1", "S0-again"], ["S1", "S0-again", "S0"]  # round 2 is round 1 shifted by one
        expected = [(n, i) for n in order1 for i in b1] + [(n, i) for n in order2 for i in b2]
        self.assertEqual(served, expected)
        for n, rec in recs.items():
            requests = jsonl(rec)
            ok_at = [i for i, r in enumerate(requests) if r["messages"][0]["content"] == "Say OK." and r["max_tokens"] == 8]
            extra = 1 if n == "e0" else 0  # the reference cell's server starts once more after the last round (first-event tokens)
            self.assertEqual(ok_at, [0, 1 + 2 * 3] + [2 * (1 + 2 * 3)] * extra, n)  # a fresh server per round, each warmed up first, then 2 conversations of 3 turns
            self.assertEqual(len(requests), 2 * (1 + 2 * 3) + extra, n)

    def test_request_shape(self):
        rec0, rec1 = self.engine("e0"), self.engine("e1")
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 0, out)
        for rec in (rec0, rec1):
            requests = self.measured(rec)
            self.assertEqual(len(requests), 12)
            for r in requests:
                self.assertEqual(r["temperature"], 0)
                self.assertEqual(r["max_tokens"], 1024)
                self.assertIs(r["stream"], True)
                self.assertEqual(r["stream_options"], {"include_usage": True})
                self.assertEqual(r["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(r["keys"], sorted(["model", "messages", "temperature", "max_tokens", "stream", "stream_options", "chat_template_kwargs"]))
                self.assertFalse(any(m["content"].startswith("Run ") for m in r["messages"]))
            firsts = [r["messages"] for r in requests if len(r["messages"]) == 2]
            self.assertEqual(firsts, [c["messages"] for c in sorted(self.convs, key=lambda c: c["block"])])  # the set's own messages
        warm = [r for r in jsonl(rec0) if r["messages"][0]["content"] == "Say OK."]
        self.assertTrue(all(r["max_tokens"] == 8 for r in warm))

    def test_own_history(self):
        rec = self.engine("e0")
        rc, out, run = self.go(self.release(("S0", "e0")))
        self.assertEqual(rc, 0, out)
        conv = self.convs[0]
        requests = [r["messages"] for r in self.measured(rec)][:3]
        replies = {r["turn"]: r["text"] for r in jsonl(run / "replies.local.jsonl") if r["conv"] == conv["id"]}
        self.assertEqual(requests[0], conv["messages"])
        self.assertEqual(requests[1], conv["messages"] + [{"role": "assistant", "content": replies[1]}, {"role": "user", "content": conv["followups"][0]}])
        self.assertEqual(requests[2], requests[1] + [{"role": "assistant", "content": replies[2]}, {"role": "user", "content": conv["followups"][1]}])

    def test_hash_is_streamed_text(self):
        self.engine("e0", "--tokens-per-event 3")
        rc, out, run = self.go(self.release(("S0", "e0")))
        self.assertEqual(rc, 0, out)
        turns, replies = jsonl(run / "turns.jsonl"), jsonl(run / "replies.local.jsonl")
        self.assertEqual(len(turns), 12)
        for t, r in zip(turns, replies):
            self.assertEqual((t["cell"], t["conv"], t["turn"]), (r["cell"], r["conv"], r["turn"]))
            self.assertEqual(t["sha256"], hashlib.sha256(r["text"].encode("utf-8")).hexdigest())
            self.assertEqual(len(r["text"].split()), 30)
            self.assertEqual(t["completion_tokens"], 30)
            self.assertEqual(t["events"], 10)

    def test_text_event_definition(self):
        record = self.engine("e0", "--tokens-per-event 4")
        port = free_port()
        conv = self.convs[0]
        with bench.Server("e0", bench.fill_argv(self.engines["e0"]["command"], {"port": port}), port, self.dir / "s.log") as server:
            records = bench.serve_conversation(port, server.model, conv, 1024)
        self.assertEqual([r["turn"] for r in records], [1, 2, 3])
        self.assertTrue(all(r["events"] == 8 and r["completion_tokens"] == 30 for r in records))  # role-only, empty-content and usage chunks do not count
        keys = {"cell", "block", "conv", "lang", "size", "turn", "sha256", "completion_tokens", "prompt_tokens", "cached_tokens", "first_text_s", "reply_s", "events",
                "first_event_text", "first_event_t", "last_event_t", "decode_tok_s"}
        for r in records:
            self.assertEqual(set(r), keys)
            self.assertIsNone(r["decode_tok_s"])
            self.assertEqual((r["block"], r["conv"], r["lang"], r["size"]), (conv["block"], conv["id"], conv["lang"], conv["size"]))
            self.assertTrue(r["first_event_text"].endswith(" ") and len(r["first_event_text"].split()) == 4)
            self.assertTrue(0 <= r["first_event_t"] <= r["last_event_t"] and r["first_text_s"] == r["first_event_t"] and r["reply_s"] == r["last_event_t"])
        self.assertEqual(records[1]["prompt_tokens"] > records[0]["prompt_tokens"], True)

    def test_prompt_token_mismatch_drops_cell(self):
        self.engine("e0")
        self.engine("e1", "--prompt-offset 7")
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 2, out)
        meta = json.loads((run / "meta.json").read_text())
        ref = [t for t in jsonl(run / "turns.jsonl") if t["cell"] == "S0" and t["turn"] == 1][0]
        self.assertEqual(list(meta["dropped"]), ["S1"])
        self.assertIn(str(ref["prompt_tokens"]), meta["dropped"]["S1"])
        self.assertIn(str(ref["prompt_tokens"] + 7), meta["dropped"]["S1"])
        self.assertIn(ref["conv"], meta["dropped"]["S1"])
        self.assertEqual({t["block"] for t in jsonl(run / "turns.jsonl") if t["cell"] == "S1"}, {1})  # dropped whole: no second round
        self.assertEqual({t["block"] for t in jsonl(run / "turns.jsonl") if t["cell"] == "S0"}, {1, 2})

    def test_reasoning_drops_cell(self):
        self.engine("e0")
        self.engine("e1", "--reasoning")
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 2, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertIn("reasoning", meta["dropped"]["S1"])
        self.assertFalse(any(t["cell"] == "S1" for t in jsonl(run / "turns.jsonl")))
        self.assertEqual(len([t for t in jsonl(run / "turns.jsonl") if t["cell"] == "S0"]), 12)

    def test_a_crash_drops_the_cell_and_the_run_goes_on(self):
        self.engine("e0")
        self.engine("e1", "--crash-at 4")  # in the second conversation's turn 1
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 2, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(list(meta["dropped"]), ["S1"])
        self.assertEqual(len([t for t in jsonl(run / "turns.jsonl") if t["cell"] == "S0"]), 12)
        self.assertIn("dropped: S1", out)
        self.assertTrue(meta["finished_utc"])

    def test_out_must_be_new(self):
        rec = self.engine("e0")
        cfg = self.release(("S0", "e0"))
        (self.dir / "run").mkdir()
        (self.dir / "run" / "meta.json").write_text("earlier run")
        rc, out, run = self.go(cfg)
        self.assertEqual(rc, 2, out)
        self.assertIn("already exists", out)
        self.assertEqual((run / "meta.json").read_text(), "earlier run")
        self.assertFalse(rec.exists())

    def test_smoke_serves_named_conversation(self):
        self.engine("e0")
        self.engine("e1")
        self.convs[:] = []
        rows = make_set(self.dir / "set2", blocks=2, per_block=2)
        self.set_dir = self.dir / "set2"
        cfg = self.release(("S0", "e0"), ("S1", "e1"))
        target = rows[3]["id"]  # block 2, second conversation
        rc, out, run = self.go(cfg, "--smoke", target)
        self.assertEqual(rc, 0, out)
        turns = jsonl(run / "turns.jsonl")
        self.assertEqual({(t["cell"], t["conv"], t["turn"]) for t in turns}, {(c, target, t) for c in ("S0", "S1") for t in (1, 2, 3)})
        meta = json.loads((run / "meta.json").read_text())
        self.assertIs(meta["smoke"], True)
        self.assertEqual(meta["smoke_conversation"], target)
        rc2, out2, run2 = self.go(cfg, "--smoke", out="run2")  # no id: block 1's first conversation
        self.assertEqual({t["conv"] for t in jsonl(run2 / "turns.jsonl")}, {rows[0]["id"]})
        rc3, out3, _ = self.go(cfg, "--smoke", "no-such-conversation", out="run3")
        self.assertEqual(rc3, 2)
        self.assertFalse((self.dir / "run3").exists())

    def test_noise_from_required(self):
        rec = self.engine("e0")
        cfg = self.config({"general-field": {"field": [{"name": "S0", "engine": "e0", "checkpoint": "standard"}, {"name": "{engine}", "engine": "{engine}", "checkpoint": "standard"}]}})
        rc, out, run = self.go(cfg, "--engine", "e0", mode="general-field")
        self.assertEqual(rc, 2, out)
        self.assertIn("--noise-from", out)
        self.assertFalse(run.exists())
        self.assertFalse(rec.exists())
        source = self.noise_source()  # the standard release job needs none
        rc, out, run = self.go(cfg, "--engine", "e0", "--noise-from", str(source), mode="general-field", out="run2")
        self.assertNotIn("--noise-from", out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual((meta["noise_from"], meta["noise_gap_pct"]), ("release-standard-noise", 0.4))  # the source's run id, never a path
        rc, out, run = self.go(self.release(("S0", "e0")), out="run3")
        self.assertEqual(rc, 0, out)

    def test_options_belong_to_their_mode(self):
        rec = self.engine("e0")
        cfg = self.release(("S0", "e0"))
        for extra in (("--engine", "e0"), ("--optin", "short")):
            rc, out, run = self.go(cfg, *extra)
            self.assertEqual(rc, 2, out)
            self.assertFalse(run.exists())
        self.assertFalse(rec.exists())

    def test_log_must_missing_drops_cell(self):
        self.engine("e0", "--log-line 'mode on'", log_must=["mode on"])
        self.engine("e1", log_must=["mode on"])
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 2, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(list(meta["dropped"]), ["S1"])
        self.assertIn("mode did not run", meta["dropped"]["S1"])
        self.assertEqual({t["block"] for t in jsonl(run / "turns.jsonl") if t["cell"] == "S0"}, {1, 2})

    def test_meta_holds_what_is_known_now(self):
        self.engine("e0")
        rc, out, run = self.go(self.release(("S0", "e0")))
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual((meta["method_version"], meta["mode"], meta["checkpoint"]), (3, "general-release", "standard"))
        self.assertRegex(meta["run_id"], r"^release-standard-\d{8}T\d{4}Z$")
        cell = meta["cells"][0]
        self.assertEqual({k: cell[k] for k in ("name", "engine", "checkpoint", "env")}, {"name": "S0", "engine": "e0", "checkpoint": "standard", "env": {}})
        self.assertEqual((cell["engine_version"], cell["dropped"], cell["swap_flag"], cell["complete"]), ("fake 1.0.0", None, False, True))
        self.assertIn("{port}", cell["flags"])
        self.assertRegex(cell["engine_version_read_utc"], r"^\d{4}-\d\d-\d\dT")
        self.assertEqual(len(meta["checkpoints"]["standard"]["fingerprint"]), 64)
        self.assertIn("{port}", meta["engines"]["e0"]["command"])  # the template, placeholders unfilled
        self.assertNotIn(str(self.ckpt), json.dumps(meta["engines"]))  # nothing filled in: no model path
        self.assertEqual(meta["checkpoints"]["standard"]["path"], str(self.ckpt))  # the config's own text
        self.assertIs(meta["smoke"], False)
        self.assertEqual(meta["set"]["name"], "set")
        self.assertEqual(meta["set"]["sha256"], hashlib.sha256((self.set_dir / "conversations.jsonl").read_bytes()).hexdigest())
        self.assertTrue(meta["finished_utc"])
        first = jsonl(run / "first-events.local.jsonl")
        self.assertEqual(len(first), 12)
        self.assertEqual(set(first[0]), {"cell", "conv", "turn", "first_event_text"})
        self.assertNotIn("first_event_text", jsonl(run / "turns.jsonl")[0])

    def test_run_id_default_form(self):
        self.engine("e0")
        cfg = self.release(("S0", "e0"))
        args = bench.build_parser().parse_args(["run", "--mode", "general-release", "--checkpoint", "standard", "--config", str(cfg), "--set", str(self.set_dir)])
        self.assertRegex(bench.default_run_id(args), r"^release-standard-\d{8}T\d{4}Z$")
        args.mode, args.engine = "general-field", "mlx-lm"
        self.assertRegex(bench.default_run_id(args), r"^field-mlx-lm-\d{8}T\d{4}Z$")

    def test_seven_rounds(self):
        rec0, rec1 = self.engine("e0", "--reply-tokens 25"), self.engine("e1", "--reply-tokens 25")  # at least 20: decode validity needs a speed per block
        self.set_dir = REAL_SET
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 0, out)
        turns = jsonl(run / "turns.jsonl")
        for cell in ("S0", "S1"):
            mine = [t for t in turns if t["cell"] == cell]
            self.assertEqual(len(mine), 210, cell)
            self.assertEqual(sorted({t["block"] for t in mine}), [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(len([r for r in jsonl(rec0) if r["messages"][0]["content"] == "Say OK."]), 7 + 1)  # the reference cell's extra start at the end


def turn(**kw):
    rec = {"completion_tokens": 40, "events": 20, "first_event_tokens": 2, "first_event_t": 1.0, "last_event_t": 2.0, "decode_tok_s": None}
    rec.update(kw)
    return rec


class FakeClock:
    """Time and sleep for cooldown tests: a sleep moves the clock, nothing really waits."""

    def __init__(self):
        self.t = 0.0

    def now(self):
        return self.t

    def sleep(self, s):
        self.t += s


class DecodeTests(unittest.TestCase):
    def test_decode_speed_formula(self):
        self.assertEqual(bench.decode_speed(turn()), 38.0)
        self.assertIsNone(bench.decode_speed(turn(completion_tokens=19, events=19)))
        self.assertIsNone(bench.decode_speed(turn(completion_tokens=0, events=0)))  # an empty reply: no speed, no division by zero
        self.assertIsNone(bench.decode_speed(turn(events=5)))  # 5 events for 40 tokens: under 0.25 per token
        self.assertEqual(bench.decode_speed(turn(events=10)), 38.0)  # exactly 0.25 counts
        self.assertIsNone(bench.decode_speed(turn(last_event_t=1.0)))  # no time between the first and last event
        self.assertIsNone(bench.decode_speed(turn(first_event_tokens=None)))

    def test_decode_speed_chunked_stream_with_five_events_after_the_first(self):
        # LiteRT-LM MTP: 207 tokens in 48 events (0.23 per token) gets a speed; so does the floor of 6 events (5 after the first)
        self.assertEqual(bench.decode_speed(turn(completion_tokens=207, events=48, last_event_t=3.0)), 102.5)
        self.assertEqual(bench.decode_speed(turn(completion_tokens=40, events=6)), 38.0)
        self.assertIsNone(bench.decode_speed(turn(completion_tokens=40, events=5)))  # 4 after the first, under 0.25: none

    def test_decode_speed_short_few_event_turn_keeps_its_status(self):
        self.assertIsNone(bench.decode_speed(turn(completion_tokens=20, events=3)))  # 0.15 per token, 2 after the first
        self.assertIsNone(bench.decode_speed(turn(completion_tokens=19, events=19)))  # under 20 tokens, whatever the events
        self.assertIsNone(bench.decode_speed(turn(completion_tokens=19, events=10)))  # 9 after the first: still under 20 tokens
        self.assertEqual(bench.decode_speed(turn(completion_tokens=20, events=5)), 18.0)  # the ratio alone admits it (4 after)

    def test_decode_speed_every_turn_the_ratio_admits_is_unchanged(self):
        def old(rec):
            tokens, first = rec["completion_tokens"], rec.get("first_event_tokens")
            if tokens < 20 or rec["events"] / tokens < 0.25 or first is None:
                return None
            span = rec["last_event_t"] - rec["first_event_t"]
            return (tokens - first) / span if span > 0 else None
        for tokens in sorted(set(range(1, 300, 7)) | set(range(16, 25))):
            for events in sorted(set(range(1, tokens + 1, 3)) | set(range(1, min(tokens, 12) + 1))):
                for first in (None, 1, 3):
                    rec = turn(completion_tokens=tokens, events=events, first_event_tokens=first)
                    if old(rec) is not None or events - 1 < 5:
                        self.assertEqual(bench.decode_speed(rec), old(rec), (tokens, events, first))

    def test_cell_dropped_on_missing_speeds(self):
        def cell(missing):
            rows = [turn(block=1 + i % 7, decode_tok_s=None if i < missing else 30.0) for i in range(100)]
            return bench.cell_decode_valid(rows)
        ok, why = cell(10)
        self.assertTrue(ok, why)
        ok, why = cell(11)
        self.assertFalse(ok)
        self.assertIn("11 of 100", why)

    def test_turns_under_20_tokens_do_not_count_and_a_block_without_a_speed_drops(self):
        short = [turn(block=1, completion_tokens=5, decode_tok_s=None) for _ in range(50)]
        ok, why = bench.cell_decode_valid([turn(block=1, decode_tok_s=30.0)] * 10 + short)
        self.assertTrue(ok, why)
        ok, why = bench.cell_decode_valid([turn(block=1, decode_tok_s=30.0)] * 10 + [turn(block=2, decode_tok_s=None, completion_tokens=5)])
        self.assertFalse(ok)
        self.assertIn("block 2", why)


class GuardTests(Setup):
    def test_closed_env_function(self):
        parent = {"PATH": "/bin", "HOME": "/h", "TMPDIR": "/t", "USER": "u", "LANG": "x", "LESTO_HEAD_SHORTLIST": "1", "LC_ALL": "en_US"}
        with mock.patch.dict(os.environ, parent, clear=True):
            env = bench.closed_env({"LESTO_LATIN_HEAD_OFF": "1"})
        self.assertEqual(env, {"PATH": "/bin", "HOME": "/h", "TMPDIR": "/t", "USER": "u", "LC_ALL": "C", "LESTO_KERNEL_TABLE": "off", "LESTO_LATIN_HEAD_OFF": "1"})
        with mock.patch.dict(os.environ, {"PATH": "/bin"}, clear=True):
            self.assertEqual(bench.closed_env({}), {"PATH": "/bin", "LC_ALL": "C", "LESTO_KERNEL_TABLE": "off"})  # a variable the parent lacks is not invented

    VERSION_OUT = ("[mem] MLX buffer-pool cap 1024 MB (was 0 MB)", "lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "mlx 0.31.0",
                   "mlx-c 0123456789abcdef0123456789abcdef01234567", "nax off")

    def version_command(self, lines):
        """A version command that prints `lines`, as `lesto --version` would (read from a file, so no shell quoting is involved)."""
        path = self.dir / f"version-{len(list(self.dir.glob('version-*')))}.txt"
        path.write_text("".join(line + "\n" for line in lines))
        return f"/bin/cat {shlex.quote(str(path))}"

    def lesto_engine(self, name, flags="", version_lines=None, cache_line=HOT_CACHE_2GB):
        env_file = self.dir / f"env-{name}.json"
        cache = f"--log-line {shlex.quote(cache_line)} " if cache_line else ""
        self.engines[name] = {"command": f"{{lesto}} {FAKE} --port {{port}} --record {self.dir / ('rec-' + name + '.jsonl')} --general --reply-tokens 30 "
                                         f"--env-file {env_file} {cache}{flags}", "env": {"LESTO_LATIN_HEAD_OFF": "1"},
                              "version": self.version_command(self.VERSION_OUT if version_lines is None else version_lines), "version_prefix": "lesto "}
        return env_file

    def test_the_version_line_is_read_by_its_prefix_after_a_mem_line(self):
        self.lesto_engine("e0")
        rc, out, run = self.go(self.release(("S0", "e0")), "--lesto", sys.executable)
        self.assertEqual(rc, 0, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual((meta["lesto_version"], meta["lesto_sha"]), ("lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "c074bb80"))

    def test_the_version_line_is_found_after_many_log_lines(self):
        self.lesto_engine("e0", version_lines=[f"[mem] line {i}" for i in range(20)] + ["lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)"])
        rc, out, run = self.go(self.release(("S0", "e0")), "--lesto", sys.executable)
        self.assertEqual(rc, 0, out)
        self.assertEqual(json.loads((run / "meta.json").read_text())["lesto_sha"], "c074bb80")

    def go_counting_starts(self, config, *argv, out="run", on_start=None):
        """go() with every server start recorded by cell name; on_start(name) runs before each start. Returns (rc, out, run, starts)."""
        real_enter, starts = bench.Server.__enter__, []

        def enter(server):
            starts.append(server.name)
            if on_start:
                on_start(server.name)
            return real_enter(server)
        with mock.patch.object(bench.Server, "__enter__", enter):
            rc, text, run = self.go(config, *argv, out=out)
        return rc, text, run, starts

    def test_a_missing_or_sha_less_version_line_refuses_the_run(self):
        cases = (("[mem] MLX buffer-pool cap 1024 MB (was 0 MB)", "mlx-c 0123456789abcdef0123456789abcdef01234567"),  # no version line
                 ("[mem] MLX buffer-pool cap 1024 MB (was 0 MB)", "lesto 0.29.0 (base mlx-serve 26.10.3)",  # a version line with no sha;
                  "mlx-c 0123456789abcdef0123456789abcdef01234567"),  # the mlx-c line's sha must not stand in for it
                 ("lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "lesto 0.29.0-d5821e63 (base mlx-serve 26.10.3)"))  # two version lines
        for i, lines in enumerate(cases):
            self.lesto_engine(f"e{i}", version_lines=lines)
            rc, out, run, starts = self.go_counting_starts(self.release(("S0", f"e{i}")), "--lesto", sys.executable, out=f"run{i}")
            self.assertEqual(rc, 2, out)
            self.assertIn("refused: ", out)
            self.assertEqual(starts, [])  # no server started
            self.assertIn("refused", json.loads((run / "meta.json").read_text()))

    def test_every_lesto_engine_names_its_commit(self):
        self.lesto_engine("e0")
        self.lesto_engine("e1", version_lines=("lesto 0.29.0-d5821e63 (base mlx-serve 26.10.3)",))
        rc, out, run, starts = self.go_counting_starts(self.release(("S0", "e0"), ("S1", "e1")), "--lesto", sys.executable)
        self.assertEqual(rc, 0, out)
        self.assertEqual(starts, ["S0", "S1", "S1", "S0", "S0"])  # the record sees every start (blocks in ABBA order, then the extra start), so an empty one below means none
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["lesto_versions"], {"e0": {"version": "lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "sha": "c074bb80"},
                                                  "e1": {"version": "lesto 0.29.0-d5821e63 (base mlx-serve 26.10.3)", "sha": "d5821e63"}})
        self.assertEqual(meta["lesto_sha"], "c074bb80")
        self.assertEqual(meta["dropped"], {})
        self.lesto_engine("e2", version_lines=("lesto 0.29.0 (base mlx-serve 26.10.3)",))  # the second Lesto engine names no commit
        rc, out, run, starts = self.go_counting_starts(self.release(("S0", "e0"), ("S1", "e2")), "--lesto", sys.executable, out="run-e2")
        self.assertEqual(rc, 2, out)
        self.assertIn("refused: e2: the version '0.29.0' carries no commit sha", out)
        self.assertEqual(starts, [])

    def test_a_cell_whose_build_changed_since_the_job_read_it_is_dropped(self):
        for i, swapped in enumerate((("lesto 0.29.0-d5821e63 (base mlx-serve 26.10.3)",), ("lesto 0.29.0 (base mlx-serve 26.10.3)",))):
            self.lesto_engine(f"a{i}")
            self.lesto_engine(f"b{i}")
            b_file = Path(shlex.split(self.engines[f"b{i}"]["version"])[1])

            def swap(name, b_file=b_file, swapped=swapped):  # after the job's own read, before S1's first server
                if name == "S0":
                    b_file.write_text("".join(line + "\n" for line in swapped))
            rc, out, run, starts = self.go_counting_starts(self.release(("S0", f"a{i}"), ("S1", f"b{i}")), "--lesto", sys.executable, out=f"run{i}", on_start=swap)
            meta = json.loads((run / "meta.json").read_text())
            self.assertEqual(list(meta["dropped"]), ["S1"], out)
            self.assertNotIn("S1", starts)  # dropped before its server started
            self.assertIn(("now reads 'lesto 0.29.0-d5821e63" if i == 0 else "carries no commit sha"), meta["dropped"]["S1"])
            self.assertEqual(meta["lesto_versions"][f"b{i}"]["sha"], "c074bb80")  # the job's own read stays recorded

    # Real version outputs of the six engines as installed on the rented M4, read read-only over ssh on 2026-12-13.
    # mlx-serve: `~/engines-pub/mlx-serve-26.12.2/mlx-serve-macos-arm64/mlx-serve --version`, stdout as printed (the [mem] line
    # came on stderr; MLX_SERVE_BOTH is both streams together).
    MLX_SERVE_STDOUT = ("mlx-serve 26.12.2 (fast)", "mlx 0.33.0", "mlx-c a26f2d584a14", "nax off (requires M5-class GPU)",
                        "ggml 1.1.1 (171527522)", "llama.cpp b12774", "gguf 3", "ds4 9139e2a")
    MLX_SERVE_BOTH = ("[mem] MLX buffer-pool cap 4096 MB (was 62259 MB)",) + MLX_SERVE_STDOUT
    # mlx-lm, mlx-vlm, vllm-mlx and oMLX: each venv's python run as `env -i <venv>/bin/python -I -c <PACKAGE_VERSION_CODE> <dist>`,
    # stdout exactly (one line and its newline).
    PACKAGE_STDOUT = {"mlx-lm": "0.32.2\n", "mlx-vlm": "0.8.4\n", "vllm-mlx": "0.6.0\n", "omlx": "0.8.5\n"}
    # Lesto: `zig-out/bin/lesto --version` stdout of M4 builds made without -Dversion (the release tree at the 0.29.0 merge, and an
    # older tagged tree, its first line), which name no commit; LESTO_NAMED is the line a -Dversion=<version>-<sha> build prints
    # (src/version.zig writeReport), the shape the bench needs.
    LESTO_UNNAMED = ("lesto 26.10.3-lesto (base mlx-serve 26.10.3)", "mlx 0.32.3", "mlx-c 2038db3ca670", "nax off (requires M5-class GPU)")
    LESTO_TAGGED = ("lesto 0.21.0 (base mlx-serve 26.10.3)",)
    LESTO_NAMED = ("lesto 0.30.0-70a19141 (base mlx-serve 26.10.3)", "mlx 0.32.3", "mlx-c 2038db3ca670", "nax off (requires M5-class GPU)")

    def prefix_spec(self, lines, prefix="mlx-serve ", command="mlx-serve serve --model {model}"):
        return {"command": command, "version": self.version_command(lines), "version_prefix": prefix}

    def fake_python(self, stdout, rc=0):
        """An absolute 'python' that records its arguments and environment and prints stdout, as the venv's python printed it."""
        folder = self.dir / f"venv-{len(list(self.dir.glob('venv-*')))}"
        folder.mkdir()
        (folder / "out.txt").write_text(stdout)
        script = folder / "python"
        script.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(folder / 'argv.txt'))}\n"
                          f"/usr/bin/env > {shlex.quote(str(folder / 'env.txt'))}\n/bin/cat {shlex.quote(str(folder / 'out.txt'))}\nexit {rc}\n")
        script.chmod(0o755)
        return script

    def package_spec(self, dist, python):
        return {"command": "x serve --model {model}", "version_package": {"python": str(python), "dist": dist}}

    def test_the_six_engines_real_outputs_are_read_by_their_rules(self):
        for lines in (self.MLX_SERVE_STDOUT, self.MLX_SERVE_BOTH):
            self.assertEqual(bench.read_engine_version(self.prefix_spec(lines), {}), ("mlx-serve 26.12.2 (fast)", None))
        for dist, stdout in self.PACKAGE_STDOUT.items():
            python = self.fake_python(stdout)
            self.assertEqual(bench.read_engine_version(self.package_spec(dist, python), {}), (f"{dist} {stdout[:-1]}", None))
            self.assertEqual((python.parent / "argv.txt").read_text().split("\n")[:-1], ["-I", "-c", bench.PACKAGE_VERSION_CODE, dist])
            env = [line for line in (python.parent / "env.txt").read_text().split("\n") if line and not line.startswith(("__CF_USER_TEXT_ENCODING=", "PWD=", "SHLVL=", "_="))]
            self.assertEqual(env, [])  # an empty environment: no PATH, no PYTHONPATH
        named = self.prefix_spec(self.LESTO_NAMED, "lesto ", "{lesto} serve --model {model}")
        self.assertEqual(bench.read_engine_version(named, {}), ("lesto 0.30.0-70a19141 (base mlx-serve 26.10.3)", "70a19141"))
        previous = dict(named, command="{previous} serve --model {model}")
        self.assertEqual(bench.read_engine_version(previous, {})[1], "70a19141")

    def test_a_lesto_build_that_names_no_commit_is_refused_and_only_lesto_takes_a_sha(self):
        for lines in (self.LESTO_UNNAMED, self.LESTO_TAGGED):
            for command in ("{lesto} serve --model {model}", "{previous} serve --model {model}"):
                with self.assertRaises(bench.CouldNotMeasure, msg=(lines[0], command)):
                    bench.read_engine_version(self.prefix_spec(lines, "lesto ", command), {})
        for word in ("0.29.0-C074BB80", "0.29.0-c074bb8x", "0.29.0-c07", "0.29.0-20261213-c074bb80", "0.29-c074bb80", "0.29.0c074bb80"):
            with self.assertRaises(bench.CouldNotMeasure, msg=word):
                bench.read_engine_version(self.prefix_spec((f"lesto {word} (base mlx-serve 26.10.3)",), "lesto ", "{lesto} serve"), {})
        with self.assertRaises(bench.CouldNotMeasure, msg="a sha on another engine"):
            bench.read_engine_version(self.prefix_spec(("mlx-serve 26.12.2-9139e2a (fast)",)), {})
        with self.assertRaises(bench.CouldNotMeasure, msg="a sha in package metadata"):
            bench.read_engine_version(self.package_spec("mlx-lm", self.fake_python("0.32.2-c074bb80\n")), {})

    def test_the_release_word_is_three_or_four_numbers_and_nothing_else(self):
        for word in ("26.12.2", "0.8.5", "1.2.3.4", "10.0.0"):
            self.assertEqual(bench.read_engine_version(self.prefix_spec((f"mlx-serve {word} (fast)",)), {})[0], f"mlx-serve {word} (fast)")
        for word in ("1.0", "1", "1.2.3.4.5", "0.8.5.dev1", "1.0rc1", "v1.2.3", "1..2.3", "1.2.3.", ".1.2.3", "1.2.3+local", "unknown", "", "(fast)"):
            with self.assertRaises(bench.CouldNotMeasure, msg=word):
                bench.read_engine_version(self.prefix_spec((f"mlx-serve {word} (fast)",)), {})
        start = time.monotonic()
        with self.assertRaises(bench.CouldNotMeasure):  # an anchored pattern with no ambiguous repeat: a long near-miss is refused at once
            bench.release_and_sha("1." * 20000 + "x", False)
        self.assertLess(time.monotonic() - start, 1.0)

    def test_an_empty_or_unrecognised_version_output_is_refused(self):
        cases = ((),  # empty output
                 ("mlx 0.33.0", "mlx-c a26f2d584a14"),  # no line with the prefix
                 ("  mlx-serve 26.12.2 (fast)",),  # not at column 0
                 ("mlx-serve 26.12.2 (fast)", "mlx-serve 26.12.3 (fast)"))  # two version lines
        for lines in cases:
            with self.assertRaises(bench.CouldNotMeasure, msg=repr(lines)):
                bench.read_engine_version(self.prefix_spec(lines), {})
        failing = dict(self.prefix_spec(self.MLX_SERVE_STDOUT), version=f"{sys.executable} -c \"print('mlx-serve 26.12.2'); raise SystemExit(1)\"")
        with self.assertRaises(bench.CouldNotMeasure, msg="non-zero exit"):
            bench.read_engine_version(failing, {})
        for stdout in ("", "\n", "unknown\n", "0.32.2 extra\n", "0.32.2", "0.32.2\n0.32.3\n"):
            with self.assertRaises(bench.CouldNotMeasure, msg=repr(stdout)):
                bench.read_engine_version(self.package_spec("mlx-lm", self.fake_python(stdout)), {})
        with self.assertRaises(bench.CouldNotMeasure, msg="not installed: the python exits 1"):
            bench.read_engine_version(self.package_spec("mlx-lm", self.fake_python("", rc=1)), {})
        with self.assertRaises(bench.CouldNotMeasure, msg="no python"):
            bench.read_engine_version(self.package_spec("mlx-lm", self.dir / "no-python"), {})

    def test_package_metadata_is_read_in_the_venv_alone(self):
        """A real venv: its own metadata is read, and a PYTHONPATH in the bench's environment never reaches the reading."""
        venv = self.dir / "real venv's dir"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True, timeout=120)
        site = next(venv.glob("lib/python*/site-packages"))
        stray = self.dir / "stray-site"

        def dist(where, name, version):
            info = where / f"{name.replace('-', '_')}-{version}.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        dist(site, "fake-engine", "0.32.2")
        dist(stray, "fake-engine", "9.9.9")
        dist(stray, "only-stray", "1.2.3")
        with mock.patch.dict(os.environ, {"PYTHONPATH": str(stray)}):
            self.assertEqual(bench.read_engine_version(self.package_spec("fake-engine", venv / "bin" / "python"), {}), ("fake-engine 0.32.2", None))
            with self.assertRaises(bench.CouldNotMeasure):
                bench.read_engine_version(self.package_spec("only-stray", venv / "bin" / "python"), {})

    def test_an_engine_without_exactly_one_version_rule_is_refused(self):
        python = self.fake_python("0.32.2\n")
        base = {"command": "x serve", "version": "/bin/echo x 1.0.0"}
        lesto = {"command": "{lesto} serve", "version": self.version_command(self.LESTO_NAMED)}
        for spec in (base, dict(base, version_prefix="x ", version_package={"python": str(python), "dist": "x"}),
                     dict(base, version_package={"python": str(python)}), dict(base, version_prefix=""), dict(base, version_prefix="x"),
                     dict(base, version_package={"python": "python3", "dist": "x"}),  # not an absolute path
                     lesto, dict(lesto, version_prefix="lesto ", version_package={"python": str(python), "dist": "lesto"}),
                     dict(lesto, version_package={"python": str(python), "dist": "lesto"})):
            with self.assertRaises(bench.CouldNotMeasure, msg=repr(spec)):
                bench.read_engine_version(spec, {})

    def test_a_run_records_another_engines_version_by_its_rule(self):
        self.engine("e0", version=self.version_command(self.MLX_SERVE_BOTH), version_prefix="mlx-serve ")
        rc, out, run, starts = self.go_counting_starts(self.release(("S0", "e0")))
        self.assertEqual(rc, 0, out)
        self.assertTrue(starts)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["engines"]["e0"]["version"], "mlx-serve 26.12.2 (fast)")
        self.assertEqual(meta["cells"][0]["engine_version"], "mlx-serve 26.12.2 (fast)")
        self.assertEqual(meta["lesto_versions"], {})

    def test_a_run_whose_engine_version_is_unrecognised_or_unruled_is_refused(self):
        bad = {"version": self.version_command(("mlx-serve (fast)",)), "version_prefix": "mlx-serve "}
        for i, extra in enumerate((bad, {"version_prefix": None})):
            self.engine(f"e{i}", **extra)
            if extra.get("version_prefix", "") is None:
                del self.engines[f"e{i}"]["version_prefix"]  # the fixture's own rule removed: no rule at all
            rc, out, run, starts = self.go_counting_starts(self.release(("S0", f"e{i}")), out=f"run{i}")
            self.assertEqual(rc, 2, out)
            self.assertIn(f"refused: e{i}: ", out)
            self.assertEqual(starts, [])

    def test_a_missing_engine_binary_is_refused_before_any_server_starts(self):
        self.engine("e0")
        self.engines["e1"] = dict(self.engines["e0"], command="/no/such/folder/engine --port {port}")
        rc, out, run, starts = self.go_counting_starts(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 2, out)
        self.assertIn("refused: e1: '/no/such/folder/engine' is not an executable file", out)
        self.assertEqual(starts, [])
        self.lesto_engine("e2")
        rc, out, run, starts = self.go_counting_starts(self.release(("S0", "e2")), "--lesto", str(self.dir / "no-lesto"), out="run-lesto")
        self.assertEqual(rc, 2, out)
        self.assertIn("is not an executable file", out)
        self.assertEqual(starts, [])

    def test_paths_with_spaces_and_an_apostrophe_stay_one_argument(self):
        folder = self.dir / "Federico's builds" / "lesto build"
        folder.mkdir(parents=True)
        vfile = folder / "version out.txt"
        vfile.write_text("".join(line + "\n" for line in self.LESTO_NAMED))
        lesto = folder / "lesto"
        lesto.write_text(f"#!/bin/sh\nif [ \"$1\" = --version ]; then /bin/cat {shlex.quote(str(vfile))}; exit 0; fi\n"
                         f"exec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE))} \"$@\"\n")
        lesto.chmod(0o755)
        env_file = self.dir / "env-e0.json"
        self.engines["e0"] = {"command": f"{{lesto}} --port {{port}} --record {self.dir / 'rec-e0.jsonl'} --general --reply-tokens 30 --env-file {env_file} "
                                         f"--log-line {shlex.quote(HOT_CACHE_2GB)}",
                              "env": {"LESTO_LATIN_HEAD_OFF": "1"}, "version": "{lesto} --version", "version_prefix": "lesto "}
        rc, out, run, starts = self.go_counting_starts(self.release(("S0", "e0")), "--lesto", str(lesto))
        self.assertEqual(rc, 0, out)
        self.assertTrue(starts)
        self.assertEqual(json.loads((run / "meta.json").read_text())["lesto_sha"], "70a19141")

    def test_a_lesto_cell_records_its_logged_prefix_cache_budget(self):
        self.lesto_engine("e0")
        self.lesto_engine("e1")
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")), "--lesto", sys.executable)
        self.assertEqual(rc, 0, out)
        meta = json.loads((run / "meta.json").read_text())
        budget = "capacity=32, mem-cap=2048.0 MB"
        self.assertEqual(meta["prefix_cache"], {"S0": {"1": budget, "2": budget}, "S1": {"1": budget, "2": budget}})

    def test_a_lesto_cell_whose_budget_differs_from_the_reference_is_dropped(self):
        self.lesto_engine("e0")
        self.lesto_engine("e1", cache_line="Hot prefix cache: ENABLED (capacity=32, mem-cap=1536.0 MB)")  # a clamped ask
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")), "--lesto", sys.executable)
        self.assertEqual(rc, 2, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["dropped"], {"S1": "S1 block 1: prefix cache capacity=32, mem-cap=1536.0 MB, the reference cell S0 logged capacity=32, mem-cap=2048.0 MB"})
        self.assertEqual({t["block"] for t in jsonl(run / "turns.jsonl") if t["cell"] == "S1"}, {1})  # dropped whole: no second round

    def test_a_lesto_cell_with_no_ram_budget_line_is_dropped(self):
        for i, line in enumerate((None, "Prefix cache: SSD ONLY (RAM retention disabled, disk cap=100.0 MB)", "  " + HOT_CACHE_2GB)):
            self.lesto_engine("e0", cache_line=line)
            rc, out, run = self.go(self.release(("S0", "e0")), "--lesto", sys.executable, out=f"run{i}")
            self.assertEqual(rc, 2, (line, out))
            self.assertIn("prefix cache", json.loads((run / "meta.json").read_text())["dropped"]["S0"], line)

    def test_logged_cache_budget_reads_one_whole_line(self):
        log = self.dir / "cache.log"
        log.write_text(f"[args] x\n  > \"{HOT_CACHE_2GB}\"\n{HOT_CACHE_2GB}\n")
        self.assertEqual(bench.logged_cache_budget(log, 0), "capacity=32, mem-cap=2048.0 MB")  # the indented preview does not count
        log.write_text("Hot prefix cache: ENABLED (capacity=32, mem-cap=unlimited)\n")
        self.assertEqual(bench.logged_cache_budget(log, 0), "capacity=32, mem-cap=unlimited")
        for text in ("", f"{HOT_CACHE_2GB}\n{HOT_CACHE_2GB}\n", "Hot prefix cache: requested capacity=32 but disabled by scheduler\n",
                     "Hot prefix cache: ENABLED (capacity=32, mem-cap=2048.0 MB) extra\n"):
            log.write_text(text)
            with self.assertRaises(bench.CouldNotMeasure, msg=text):
                bench.logged_cache_budget(log, 0)
        log.write_text(f"{HOT_CACHE_2GB}\n[x]\n")
        with self.assertRaises(bench.CouldNotMeasure):
            bench.logged_cache_budget(log, len(HOT_CACHE_2GB) + 1)  # a line before the start offset is another block's server

    def test_every_lesto_engine_pins_the_release_default_prefix_cache(self):
        """Every Lesto engine in bench-config.json, the reference included, ends with the same explicit --prefix-cache-mem: the
        release's default (PREFIX_CACHE_MEM_DEFAULT in src/server.zig) written out, so no cell takes a grown or other budget."""
        m = re.search(r"pub const PREFIX_CACHE_MEM_DEFAULT: u64 = ([0-9]+) \* 1024 \* 1024 \* 1024;", (ROOT / "src" / "server.zig").read_text())
        self.assertIsNotNone(m)
        want = f"--prefix-cache-mem {m.group(1)}GB"
        config = json.loads((ROOT / "scripts" / "bench-config.json").read_text())
        lesto = {n: s for n, s in config["engines"].items() if bench.is_lesto_engine(s)}
        self.assertIn("lesto-ref", lesto)
        self.assertIn("lesto-previous", lesto)
        for name, spec in lesto.items():
            self.assertTrue(spec["command"].endswith(" " + want), name)
            self.assertEqual(spec["command"].count("--prefix-cache-mem"), 1, name)
        for name, spec in config["engines"].items():
            if name not in lesto:
                self.assertNotIn("--prefix-cache-mem", spec["command"], name)

    def test_closed_env_drops_shell_switches(self):
        env_file = self.lesto_engine("e0")
        shell = {"LESTO_HEAD_SHORTLIST": "1", "SPEC_GATE_WARMUP": "3", "MLX_LESTO_X": "1", "MLX_MAX_OPS_PER_BUFFER": "0", "LC_ALL": "en_US.UTF-8"}
        with mock.patch.dict(os.environ, shell):
            rc, out, run = self.go(self.release(("S0", "e0")), "--lesto", sys.executable)
        self.assertEqual(rc, 0, out)
        env = json.loads(env_file.read_text())
        for k in ("LESTO_HEAD_SHORTLIST", "SPEC_GATE_WARMUP", "MLX_LESTO_X", "MLX_MAX_OPS_PER_BUFFER"):
            self.assertNotIn(k, set(env))  # names only: a failure never prints a value
        self.assertEqual((env["LESTO_KERNEL_TABLE"], env["LC_ALL"], env["LESTO_LATIN_HEAD_OFF"]), ("off", "C", "1"))
        env.pop("__CF_USER_TEXT_ENCODING", None)  # macOS adds this one to every process itself
        self.assertTrue(set(env) <= {"PATH", "HOME", "TMPDIR", "USER", "LC_ALL", "LESTO_KERNEL_TABLE", "LESTO_LATIN_HEAD_OFF"}, sorted(env))

    def test_a_previous_release_is_a_lesto_engine_by_its_rule(self):
        """{previous} served in method 3: the closed environment, and its line and sha under lesto_versions."""
        env_file = self.lesto_engine("e0")
        self.engines["e0"]["command"] = self.engines["e0"]["command"].replace("{lesto}", "{previous}", 1)
        # a controlled shell: the four kept variables at known values, plus switches that must never reach the server
        path = "/usr/sbin:/usr/bin:/bin"  # values unlike the real shell's, so a kept variable can only come from the controlled one
        shell = {"PATH": path, "HOME": "/controlled/home", "TMPDIR": "/controlled/tmp", "USER": "bench-test", "LESTO_HEAD_SHORTLIST": "1",
                 "SPEC_GATE_WARMUP": "3", "MLX_LESTO_X": "1", "MLX_MAX_OPS_PER_BUFFER": "0", "LC_ALL": "en_US.UTF-8"}
        with mock.patch.dict(os.environ, shell, clear=True):  # only the controlled shell: nothing else can reach a server
            rc, out, run = self.go(self.release(("S0", "e0")), "--previous", sys.executable)
        self.assertEqual(rc, 0, out)
        env = json.loads(env_file.read_text())  # what the server process itself saw, written by the fake server
        env.pop("__CF_USER_TEXT_ENCODING", None)  # macOS adds this one to every process itself
        assert_env_is(self, env, {"PATH": path, "HOME": "/controlled/home", "TMPDIR": "/controlled/tmp", "USER": "bench-test", "LC_ALL": "C",
                               "LESTO_KERNEL_TABLE": "off", "LESTO_LATIN_HEAD_OFF": "1"})
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["lesto_versions"], {"e0": {"version": "lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "sha": "c074bb80"}})
        self.assertEqual((meta["lesto_version"], meta["lesto_sha"]), (None, None))  # a previous release is not the build under test
        self.lesto_engine("e1", version_lines=("lesto 0.21.0 (base mlx-serve 26.10.3)",))  # a published release built without -Dversion
        self.engines["e1"]["command"] = self.engines["e1"]["command"].replace("{lesto}", "{previous}", 1)
        rc, out, run = self.go(self.release(("S0", "e1")), "--previous", sys.executable, out="run-e1")
        self.assertEqual(rc, 2, out)
        self.assertIn("refused: e1: the version '0.21.0' carries no commit sha", out)

    def test_the_lesto_rule_decides_not_the_command_text(self):
        # an engine reading 'lesto ' is a Lesto engine whatever its command: closed environment, sha required
        env_file = self.lesto_engine("e0")
        self.engines["e0"]["command"] = self.engines["e0"]["command"].replace("{lesto}", shlex.quote(sys.executable), 1)
        with mock.patch.dict(os.environ, {"LESTO_HEAD_SHORTLIST": "1"}):
            rc, out, run = self.go(self.release(("S0", "e0")))
        self.assertEqual(rc, 0, out)
        self.assertNotIn("LESTO_HEAD_SHORTLIST", set(json.loads(env_file.read_text())))  # names only
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual((meta["lesto_versions"]["e0"]["sha"], meta["lesto_sha"]), ("c074bb80", None))  # no build under test here
        # an engine served from {lesto} or {previous} with any other rule is refused
        for command in ("{lesto} serve", "{previous} serve"):
            for rule in ({"version_prefix": "fake ", "version": "/bin/echo fake 1.0.0"},
                         {"version_package": {"python": sys.executable, "dist": "x"}}):
                with self.assertRaisesRegex(bench.CouldNotMeasure, "must state version_prefix 'lesto '", msg=(command, rule)):
                    bench.version_rule(dict(rule, command=command))

    def test_method2_env_unchanged(self):
        """Method 2's Server, and a method 3 engine that is not a Lesto one, keep inheriting the parent's environment."""
        env_file = self.dir / "env-direct.json"
        port = free_port()
        with mock.patch.dict(os.environ, {"LESTO_HEAD_SHORTLIST": "1"}):
            command = f"{sys.executable} {FAKE} --port {port} --record {self.dir / 'r.jsonl'} --env-file {env_file}"
            with bench.Server("e", shlex.split(command), port, self.dir / "s.log"):
                pass
            self.assertEqual(json.loads(env_file.read_text())["LESTO_HEAD_SHORTLIST"], "1")
            other = self.dir / "env-other.json"
            self.engine("e0", f"--env-file {other}")
            rc, out, run = self.go(self.release(("S0", "e0")))
            self.assertEqual(rc, 0, out)
            self.assertEqual(json.loads(other.read_text())["LESTO_HEAD_SHORTLIST"], "1")

    def test_cooldown_waits_for_65(self):
        clock, temps = FakeClock(), iter([80.0, 70.0, 64.0, 50.0])
        got = bench.cooldown("macmon", read_temp=lambda: next(temps), sleep=clock.sleep, now=clock.now)
        self.assertEqual((got["start_c"], got["end_c"]), (80.0, 64.0))
        self.assertEqual(got["waited_s"], 2 * bench.COOLDOWN_POLL_S)
        self.assertEqual(next(temps), 50.0)  # it stopped reading at the third sample

    def test_cooldown_gives_up_at_the_limit(self):
        clock = FakeClock()
        got = bench.cooldown("macmon", read_temp=lambda: 80.0, sleep=clock.sleep, now=clock.now)
        self.assertEqual((got["start_c"], got["end_c"]), (80.0, 80.0))
        self.assertEqual(got["waited_s"], 60)
        self.assertEqual(clock.t, 60)

    def test_cooldown_falls_back_to_the_rest_when_macmon_reads_no_temperature(self):
        clock = FakeClock()
        got = bench.cooldown("macmon", rest_s=15, read_temp=lambda: None, sleep=clock.sleep, now=clock.now)
        self.assertEqual((got["start_c"], got["end_c"], got["waited_s"]), (None, None, 15))
        self.assertEqual(clock.t, 15)
        clock = FakeClock()
        temps = iter([80.0, None])  # the reading is lost halfway through the wait
        got = bench.cooldown("macmon", rest_s=15, read_temp=lambda: next(temps), sleep=clock.sleep, now=clock.now)
        self.assertEqual(clock.t, bench.COOLDOWN_POLL_S + 15)
        clock = FakeClock()  # a macmon that reads a temperature never takes the rest
        bench.cooldown("macmon", rest_s=15, read_temp=lambda: 60.0, sleep=clock.sleep, now=clock.now)
        self.assertEqual(clock.t, 0)

    def test_cooldown_never_sleeps_or_samples_past_its_deadline(self):
        clock, reads = FakeClock(), []
        sleeps = []

        def sleep(s):
            sleeps.append(s)
            clock.sleep(s)

        def read():
            reads.append(clock.t)
            return 80.0
        got = bench.cooldown("macmon", limit_s=5, read_temp=read, sleep=sleep, now=clock.now)
        self.assertEqual((clock.t, got["waited_s"]), (5, 5))  # a poll of 2 s does not carry it to 6
        self.assertEqual(sleeps, [2, 2, 1])
        self.assertEqual(reads, [0, 2, 4])  # no sample at the deadline
        clock = FakeClock()  # the complement: a limit that is a multiple of the poll behaves as before
        got = bench.cooldown("macmon", limit_s=4, read_temp=lambda: 80.0, sleep=clock.sleep, now=clock.now)
        self.assertEqual(clock.t, 4)

    def test_cooldown_without_macmon_rests(self):
        clock = FakeClock()
        got = bench.cooldown(None, rest_s=15, sleep=clock.sleep, now=clock.now)
        self.assertEqual(got, {"start_c": None, "end_c": None, "waited_s": 15})
        self.assertEqual(clock.t, 15)

    def test_default_temperature_reader_parses_macmon_json(self):
        fake = self.dir / "macmon"
        fake.write_text("#!/bin/sh\necho '{\"temp\": {\"cpu_temp_avg\": 40.0, \"gpu_temp_avg\": 71.5}, \"gpu_freq_mhz\": 1578, \"gpu_active_ratio\": 1.0}'\n")
        fake.chmod(0o755)
        self.assertEqual(bench.macmon_gpu_temp(str(fake)), 71.5)
        self.assertEqual(bench.parse_clock_sample('{"temp": {"gpu_temp_avg": 70}, "gpu_freq_mhz": 1578, "gpu_active_ratio": 0.9}'), {"mhz": 1578.0, "active": 0.9})
        self.assertEqual(bench.parse_clock_sample('{"gpu_usage": [1450, 0.8]}'), {"mhz": 1450.0, "active": 0.8})
        self.assertIsNone(bench.parse_clock_sample("not json"))

    def test_clock_sampler_busy_only(self):
        s = bench.ClockSampler("macmon")
        s.add({"mhz": 1000.0, "active": 1.0})  # no block is being served: dropped
        s.set_block(("S0", 1))
        for mhz, active in ((1578, 1.0), (1500, 0.9), (1578, 0.8), (600, 0.05), (400, 0.0)):  # the idle samples read low and are left out
            s.add({"mhz": float(mhz), "active": active})
        s.set_block(("S1", 1))
        for mhz, active in ((1470, 1.0), (1470, 1.0), (1300, 0.2)):
            s.add({"mhz": float(mhz), "active": active})
        s.set_block(("S1", 2))
        for mhz in (600.0, 500.0):  # served, but never busy
            s.add({"mhz": mhz, "active": 0.1})
        s.set_block(None)
        s.add({"mhz": 1578.0, "active": 1.0})
        self.assertEqual(s.block_median_mhz(("S0", 1)), 1578.0)
        self.assertEqual(s.block_median_mhz(("S1", 1)), 1470.0)
        self.assertIsNone(s.block_median_mhz(("S1", 2)))
        self.assertIsNone(s.block_median_mhz(("S0", 2)))
        self.assertIn("no busy", bench.clock_flag(("S1", 2), None))
        self.assertIsNone(bench.clock_flag(("S1", 1), 1470.0))

    def test_swap_used_reads_vm_swapusage(self):
        read = lambda: "total = 2048.00M  used = 1.50G  free = 548.00M  (encrypted)"
        self.assertEqual(real_swap_used(read), int(1.5 * 1024 ** 3))
        self.assertEqual(real_swap_used(lambda: "total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)"), 0)
        with self.assertRaises(bench.CouldNotMeasure):
            real_swap_used(lambda: "(could not run: nope)")

    def test_load_and_swap_are_recorded_per_cell_and_block(self):
        self.engine("e0")
        self.engine("e1")
        loads, swaps = iter([0.5, 1.1, 1.2, 0.9]), iter([10, 11, 12, 13, 14, 15, 16, 17])  # one load before each server; swap before and after each serving
        with mock.patch.object(bench, "load_1m", lambda: next(loads)), mock.patch.object(bench, "swap_used", lambda: next(swaps)):
            rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 0, out)
        state = json.loads((run / "meta.json").read_text())["cell_state"]
        # the servings run S0 b1, S1 b1, S1 b2, S0 b2 (the order rotates each round)
        self.assertEqual(state["S0"], {"1": {"load_1m": 0.5, "swap_used_before": 10, "swap_used_after": 11}, "2": {"load_1m": 0.9, "swap_used_before": 16, "swap_used_after": 17}})
        self.assertEqual(state["S1"], {"1": {"load_1m": 1.1, "swap_used_before": 12, "swap_used_after": 13}, "2": {"load_1m": 1.2, "swap_used_before": 14, "swap_used_after": 15}})

    class QuietSampler:
        def __init__(self, path):
            pass

        def start(self):
            pass

        def stop(self):
            pass

        def set_block(self, label):
            pass

        def block_median_mhz(self, label):
            return 1578.0

    def rests_and_starts(self, temperature):
        """Run a two-cell release job with --rest 7 through the real cooldown, macmon reading `temperature` (None: no reading);
        returns the events in order: ("rest", seconds slept) for each cooldown and "start" for each server start, the reference
        cell's extra start at the end included."""
        self.engine("e0")
        self.engine("e1")
        real_cool, real_enter, events = bench.cooldown, bench.Server.__enter__, []

        def cool(path, **kw):
            mine = []
            result = real_cool(path, read_temp=lambda: temperature, sleep=mine.append, **kw)
            events.append(("rest", sum(mine)))
            return result

        def enter(server):
            events.append("start")
            return real_enter(server)
        with mock.patch.object(bench, "find_macmon", lambda: "/fake/macmon"), mock.patch.object(bench, "cooldown", cool), \
                mock.patch.object(bench, "ClockSampler", self.QuietSampler), mock.patch.object(bench.Server, "__enter__", enter):
            rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")), "--rest", "7")
        self.assertEqual(rc, 0, out)
        return events

    def test_no_temperature_rests_before_every_server_start_the_first_included(self):
        self.assertEqual(self.rests_and_starts(None), [("rest", 7), "start"] * 5)  # four servings, then the reference cell's extra start

    def test_a_cool_temperature_rests_before_no_server_start(self):
        self.assertEqual(self.rests_and_starts(50.0), [("rest", 0), "start"] * 5)

    def test_a_negative_rest_is_refused_at_parsing(self):
        for bad in ("-1", "x"):
            with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
                bench.build_parser().parse_args(["run", "--mode", "general-release", "--rest", bad])
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(bench.build_parser().parse_args(["run", "--mode", "general-release", "--rest", "0"]).rest, 0)
        out = self.dir / "never-made"
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "bench.py"), "run", "--mode", "general-release", "--checkpoint", "standard", "--lesto", "/bin/echo",
                            "--rest", "-1", "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertFalse(out.exists())

    def test_load_1m_reads_the_one_minute_average(self):
        with mock.patch.object(os, "getloadavg", lambda: (1.234, 2.0, 3.0)):
            self.assertEqual(bench.load_1m(), 1.23)
        with mock.patch.object(os, "getloadavg", mock.Mock(side_effect=OSError)):
            self.assertIsNone(bench.load_1m())

    def test_log_must_splits_on_newlines_only(self):
        log = self.dir / "s.log"
        log.write_bytes("[x] a\x0b[x] b\n[x] c\u2028[x] d\n[x] e\x0c\n[x] f\n".encode("utf-8"))
        # a vertical tab, a form feed and U+2028 do not end a line: the text after one is not at column zero
        self.assertEqual(bench.missing_log_lines(log, 0, ["[x] a", "[x] b", "[x] c", "[x] d", "[x] e", "[x] f"]), ["[x] a", "[x] b", "[x] c", "[x] d"])

    def test_rest_has_an_upper_bound(self):
        for good in ("0", "3600"):
            self.assertEqual(bench.build_parser().parse_args(["run", "--mode", "general-release", "--rest", good]).rest, int(good))
        for bad in ("3601", "99999999999999999999"):
            with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
                bench.build_parser().parse_args(["run", "--mode", "general-release", "--rest", bad])
            self.assertEqual(caught.exception.code, 2)
        self.assertIn("0 to 3600", " ".join(bench.build_parser()._subparsers._group_actions[0].choices["run"].format_help().split()))

    def test_an_empty_set_is_refused(self):
        folder = self.dir / "empty-set"
        folder.mkdir()
        (folder / "conversations.jsonl").write_text("\n")
        with self.assertRaises(bench.CouldNotMeasure) as caught:
            bench.load_set(folder)
        self.assertIn("no conversation", str(caught.exception))
        convs, _ = bench.load_set(REAL_SET)  # the complement: the published set loads
        self.assertEqual(len(convs), 70)

    def test_determinism_with_no_compared_turn_is_none(self):
        out = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(out, ignore_errors=True))
        (out / "turns.jsonl").write_text("")
        meta = {"mode": "general-release", "checkpoint": "standard", "dropped": {}, "cells": [], "swap_flag": {}, "clock_mhz": {}, "checkpoints": {}, "engines": {}, "drafters": {}}
        bench.finish_general(meta, out, synth_convs(), {"applies": True, "fail": None, "compared": 0}, ["S0"], {}, False)
        self.assertEqual(meta["determinism"], "DETERMINISM NONE (no turn was compared)")
        meta2 = dict(meta)
        bench.finish_general(meta2, out, synth_convs(), {"applies": True, "fail": None, "compared": 12}, ["S0"], {}, False)  # the complement: turns were compared
        self.assertEqual(meta2["determinism"], "DETERMINISM PASS")

    def test_log_must_matches_whole_lines_at_column_zero(self):
        log = self.dir / "s.log"
        log.write_bytes(b"[x] a\n  [x] b\n\t[x] c\n[x] d  \r\n[x] e\n")
        self.assertEqual(bench.missing_log_lines(log, 0, ["[x] a", "[x] b", "[x] c", "[x] d", "[x] e", "[x] f"]), ["[x] b", "[x] c", "[x] f"])
        self.assertEqual(bench.missing_log_lines(log, len(b"[x] a\n"), ["[x] a"]), ["[x] a"])  # lines before the start offset do not count
        config = json.loads((ROOT / "scripts" / "bench-config.json").read_text())
        for name, spec in config["engines"].items():
            for line in spec.get("log_must") or []:
                self.assertEqual(line, line.lstrip(), name)

    def test_an_indented_copy_of_a_log_line_does_not_satisfy_log_must(self):
        self.engine("e0", "--log-line '  mode on'", log_must=["mode on"])
        rc, out, run = self.go(self.release(("S0", "e0")))
        self.assertEqual(rc, 2, out)
        self.assertIn("mode did not run", json.loads((run / "meta.json").read_text())["dropped"]["S0"])

    def test_swap_flag(self):
        self.engine("e0")
        self.engine("e1")
        readings = iter([0, 0, 0, 0, 0, 4096, 4096, 4096])  # before and after each of the four servings; the third one (S1, block 2) grows
        with mock.patch.object(bench, "swap_used", lambda: next(readings)):
            rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 0, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["swap_flag"], {"S1": True})

    def test_first_event_tokens_counted_at_end(self):
        tok0, tok1 = self.dir / "tok0.jsonl", self.dir / "tok1.jsonl"
        rec0 = self.engine("e0", f"--tokenize-record {tok0}")
        rec1 = self.engine("e1", f"--tokenize-record {tok1} --tokens-per-event 2")
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 0, out)
        warm = [i for i, r in enumerate(jsonl(rec0)) if r["messages"][0]["content"] == "Say OK."]
        self.assertEqual(warm, [0, 7, 14])  # two rounds, then one more start; nothing measured after the last start
        self.assertEqual(len(jsonl(rec0)), 15)  # 2 rounds of (warm-up + 6 turns), then the extra start's warm-up
        self.assertEqual(len(jsonl(rec1)), 14)  # the other cell is not started again
        self.assertEqual(len(jsonl(tok0)), 24)  # 2 cells x 2 blocks x 2 conversations x 3 turns, all through the reference cell's server
        self.assertFalse(tok1.exists())
        turns = jsonl(run / "turns.jsonl")
        self.assertEqual(len(turns), 24)
        for t in turns:
            self.assertIsInstance(t["first_event_tokens"], int)
            self.assertIsNotNone(t["decode_tok_s"], t)
            self.assertAlmostEqual(t["decode_tok_s"], bench.decode_speed(t))
            self.assertNotIn("first_event_text", t)
        self.assertEqual({t["first_event_tokens"] for t in turns if t["cell"] == "S0"}, {1})  # "xxxx12 " is 7 bytes: one token

    def test_a_cell_without_enough_speeds_is_dropped(self):
        self.engine("e0")
        self.engine("e1", "--tokens-per-event 8")  # 4 events for 30 tokens: under 0.25 per token, so no turn has a speed
        rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 2, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(list(meta["dropped"]), ["S1"])
        self.assertIn("decode", meta["dropped"]["S1"])

    def test_macmon_records_in_meta(self):
        self.engine("e0")
        self.engine("e1")
        calls, made = [], []

        class StubSampler:
            def __init__(self, path):
                self.path, self.label, self.mhz = path, None, {}
                made.append(self)

            def start(self):
                self.started = True

            def stop(self):
                self.stopped = True

            def set_block(self, label):
                self.label = label
                if label is not None:
                    self.mhz.setdefault(label, 1578.0 if label[0] == "S0" else None)

            def block_median_mhz(self, label):
                return self.mhz.get(label)

        def cool(path, **kw):
            calls.append((path, kw))
            return {"start_c": 70.0, "end_c": 64.0, "waited_s": 6}
        with mock.patch.object(bench, "find_macmon", lambda: "/fake/macmon"), mock.patch.object(bench, "cooldown", cool), mock.patch.object(bench, "ClockSampler", StubSampler):
            rc, out, run = self.go(self.release(("S0", "e0"), ("S1", "e1")))
        self.assertEqual(rc, 0, out)
        meta = json.loads((run / "meta.json").read_text())
        self.assertIs(meta["macmon"], True)
        self.assertEqual(len(calls), 5)  # before every server start, the reference cell's extra one at the end included
        self.assertEqual(len(meta["cooldown"]), 4)  # the extra one is not a block
        self.assertEqual([c["cell"] for c in meta["cooldown"]], ["S0", "S1", "S1", "S0"])
        self.assertEqual(meta["cooldown"][0], {"cell": "S0", "block": 1, "start_c": 70.0, "end_c": 64.0, "waited_s": 6})
        self.assertEqual(meta["clock_mhz"], {"S0": {"1": 1578.0, "2": 1578.0}, "S1": {"1": None, "2": None}})
        self.assertEqual(len(meta["clock_flags"]), 2)
        self.assertTrue(made[0].started and made[0].stopped)
        rc, out, run = self.go(self.release(("S0", "e0")), out="run2")
        meta = json.loads((run / "meta.json").read_text())
        self.assertIs(meta["macmon"], False)
        self.assertEqual((meta["cooldown"], meta["clock_mhz"]), ([], {}))


def synth_convs(blocks=7, per_block=10):
    return [{"id": f"c{b}-{i:02d}", "block": b, "followups": ["a", "b"]} for b in range(1, blocks + 1) for i in range(per_block)]


def synth_turns(convs, speeds, differ=()):
    """Turn records for the cells in speeds ({cell: speed or {block: speed}}); a (cell, conv, turn) in differ gets another hash."""
    rows = []
    for cell, speed in speeds.items():
        for c in convs:
            for t in (1, 2, 3):
                h = hashlib.sha256(f"{c['id']}/{t}{'x' if (cell, c['id'], t) in differ else ''}".encode()).hexdigest()
                rows.append({"cell": cell, "block": c["block"], "conv": c["id"], "turn": t, "sha256": h,
                             "decode_tok_s": speed[c["block"]] if isinstance(speed, dict) else speed})
    return rows


def synth_meta(names, mode="general-release", checkpoint="standard", clock=None, **over):
    clock = clock or {}
    meta = {"mode": mode, "checkpoint": checkpoint, "smoke": False, "cells": [{"name": n} for n in names], "dropped": {}, "macmon": True,
            "clock_mhz": {n: {str(b): clock.get((n, b), 1578.0) for b in range(1, 8)} for n in names}, "clock_flags": [], "swap_flag": {}, "noise_from": None,
            "set": {"name": "general-70", "sha256": bench.GENERAL_70_SHA256, "conversations": 70}}
    meta.update(over)
    return meta


class VerdictTests(unittest.TestCase):
    CONVS = synth_convs()
    NAMES = ["S0", "S1", "S0-again"]

    def verdicts(self, speeds, det="DETERMINISM PASS", differ=(), **meta):
        lines, gap = bench.general_verdicts(synth_meta(self.NAMES, **meta), synth_turns(self.CONVS, speeds, differ), self.CONVS, det)
        return lines, gap

    def test_exact_pass_and_fail_on_a_full_size_set(self):
        self.assertEqual(len(bench.turn_keys(self.CONVS)), 210)
        lines, _ = self.verdicts({"S0": 100.0, "S1": 106.0, "S0-again": 100.0})
        self.assertIn("EXACT PASS S1", lines)
        lines, _ = self.verdicts({"S0": 100.0, "S1": 106.0, "S0-again": 100.0}, differ={("S1", "c3-04", 2)})
        self.assertIn("EXACT FAIL S1 (1 of 210 differ, first at c3-04 turn 2; 0 of them with cached tokens unlike the reference's)", lines)
        self.assertIn("HEADLINE NO (not exact S1)", lines)

    def test_exact_pass_carries_its_scope_line(self):
        lines, _ = self.verdicts({"S0": 100.0, "S1": 106.0, "S0-again": 100.0})
        at = lines.index("EXACT PASS S1")
        self.assertEqual(lines[at + 1], f"SCOPE S1 {bench.EXACT_SCOPE}")
        self.assertEqual(bench.EXACT_SCOPE, "byte-identical on general-70 (English and Italian, 1k to 16k) on this machine, for this request order and prefix-cache budget")
        lines, _ = self.verdicts({"S0": 100.0, "S1": 106.0, "S0-again": 100.0}, differ={("S1", "c3-04", 2)})
        self.assertFalse(any(l.startswith("SCOPE S1") for l in lines))  # a failed row has no scope to state
        # the Lesto checkpoint with its Latin head on adds the head's scope; with LESTO_LATIN_HEAD_OFF=1 it does not
        names = ["L0ref", "L0", "L1"]
        turns = synth_turns(self.CONVS, {"L0ref": 100.0, "L0": 100.2, "L1": 107.0})
        cells = [{"name": "L0ref", "checkpoint": "lesto", "env": {"LESTO_LATIN_HEAD_OFF": "1"}}, {"name": "L0", "checkpoint": "lesto", "env": {}}, {"name": "L1", "checkpoint": "lesto", "env": {}}]
        lines, _ = bench.general_verdicts(synth_meta(names, checkpoint="lesto", cells=cells, noise_gap_pct=0.8, noise_from="x"), turns, self.CONVS)
        for cell in ("L0", "L1"):
            self.assertIn(f"SCOPE {cell} {bench.EXACT_SCOPE}; {bench.EXACT_SCOPE_LATIN_HEAD}", lines)
        cells[1]["env"] = {"LESTO_LATIN_HEAD_OFF": "1"}
        lines, _ = bench.general_verdicts(synth_meta(names, checkpoint="lesto", cells=cells, noise_gap_pct=0.8, noise_from="x"), turns, self.CONVS)
        self.assertIn(f"SCOPE L0 {bench.EXACT_SCOPE}", lines)
        self.assertIn(f"SCOPE L1 {bench.EXACT_SCOPE}; {bench.EXACT_SCOPE_LATIN_HEAD}", lines)

    def test_exact_fail_counts_differing_turns_with_other_cached_tokens(self):
        keys = [("c", 1), ("c", 2), ("c", 3)]
        hashes = {"S0": {k: "a" for k in keys}, "S1": {("c", 1): "a", ("c", 2): "b", ("c", 3): "b"}}
        cached = {"S0": {("c", 1): 0, ("c", 2): 400, ("c", 3): 900}, "S1": {("c", 1): 0, ("c", 2): 400, ("c", 3): 512}}
        self.assertEqual(bench.exact_line("S1", "S0", keys, hashes, {}, cached),
                         "EXACT FAIL S1 (2 of 3 differ, first at c turn 2; 1 of them with cached tokens unlike the reference's)")
        cached["S1"][("c", 1)] = 7  # a matching turn with other cached tokens is not counted: only differing turns are
        self.assertEqual(bench.exact_line("S1", "S0", keys, hashes, {}, cached),
                         "EXACT FAIL S1 (2 of 3 differ, first at c turn 2; 1 of them with cached tokens unlike the reference's)")
        turns = [{"cell": c, "block": 1, "conv": "c", "turn": t, "sha256": hashes[c][("c", t)], "cached_tokens": cached[c][("c", t)], "decode_tok_s": 100.0}
                 for c in ("S0", "S1") for t in (1, 2, 3)]
        convs = [{"id": "c", "block": 1, "followups": ["x", "y"]}]
        lines, _ = bench.general_verdicts(synth_meta(["S0", "S1"], noise_gap_pct=0.5, noise_from="x"), turns, convs)
        self.assertIn("EXACT FAIL S1 (2 of 3 differ, first at c turn 2; 1 of them with cached tokens unlike the reference's)", lines)

    def test_a_set_with_no_turns_is_never_exact(self):
        self.assertEqual(bench.exact_line("S1", "S0", [], {}, {}, {}), "EXACT NONE S1 (the set has no turns, so no hash was compared)")
        keys = [("c", 1)]
        hashes = {"S0": {("c", 1): "a"}, "S1": {("c", 1): "a"}}
        self.assertEqual(bench.exact_line("S1", "S0", keys, hashes, {}, {}), "EXACT PASS S1")  # the complement
        lines, _ = bench.general_verdicts(synth_meta(self.NAMES), synth_turns([], {"S0": 1.0, "S1": 1.0, "S0-again": 1.0}), [], "DETERMINISM PASS")
        self.assertFalse(any(l.startswith("EXACT PASS") or l.startswith("SCOPE") for l in lines), lines)
        self.assertIn("EXACT NONE S1 (the set has no turns, so no hash was compared)", lines)

    def test_the_published_digest_is_a_pinned_constant(self):
        self.assertEqual(bench.GENERAL_70_SHA256, "82edd95dd87a6bf99c8b20f07118169c34f83d8d3bfa6538d16ef5c3116aa791")
        self.assertEqual(bench.GENERAL_70_SHA256, hashlib.sha256((REAL_SET / "conversations.jsonl").read_bytes()).hexdigest())  # the committed file is the pinned one
        self.assertEqual(bench.published_set_sha(), bench.GENERAL_70_SHA256)
        speeds = {"S0": 100.0, "S1": 106.0, "S0-again": 100.0}
        edited = {"name": "general-70", "sha256": hashlib.sha256(b"a file with other bytes").hexdigest(), "conversations": 70}
        lines, _ = self.verdicts(speeds, set=edited)  # a repository file with other bytes is not the published set, whatever it is called
        self.assertIn("SCOPE S1 byte-identical on the set 'general-70' (sha256 " + edited["sha256"][:12] + ", 70 conversations), not the published general-70, on this machine, for this request order and prefix-cache budget", lines)
        self.assertNotIn(f"SCOPE S1 {bench.EXACT_SCOPE}", lines)

    def test_the_scope_names_a_set_that_is_not_the_published_one(self):
        speeds = {"S0": 100.0, "S1": 106.0, "S0-again": 100.0}
        other = {"name": "tiny", "sha256": "ab" * 32, "conversations": 4}
        lines, _ = self.verdicts(speeds, set=other)
        scope = lines[lines.index("EXACT PASS S1") + 1]
        self.assertEqual(scope, "SCOPE S1 byte-identical on the set 'tiny' (sha256 abababababab, 4 conversations), not the published general-70, on this machine, for this request order and prefix-cache budget")
        lines, _ = self.verdicts(speeds, set=None)  # no recorded set: the claim is not made either
        self.assertIn("SCOPE S1 byte-identical on a set that was not recorded, not the published general-70, on this machine, for this request order and prefix-cache budget", lines)
        lines, _ = self.verdicts(speeds)  # the published set: the pinned text
        self.assertIn(f"SCOPE S1 {bench.EXACT_SCOPE}", lines)

    def test_the_latin_head_is_off_whenever_the_variable_is_present(self):
        names = ["L0ref", "L0", "L1"]
        turns = synth_turns(self.CONVS, {"L0ref": 100.0, "L0": 100.2, "L1": 107.0})
        for env, head_note in (({}, True), ({"LESTO_LATIN_HEAD_OFF": "1"}, False), ({"LESTO_LATIN_HEAD_OFF": "0"}, False), ({"LESTO_LATIN_HEAD_OFF": ""}, False)):
            cells = [{"name": n, "checkpoint": "lesto", "env": dict(env)} for n in names]
            lines, _ = bench.general_verdicts(synth_meta(names, checkpoint="lesto", cells=cells, noise_gap_pct=0.8, noise_from="x"), turns, self.CONVS)
            scope = next(l for l in lines if l.startswith("SCOPE L0 "))
            self.assertEqual(bench.EXACT_SCOPE_LATIN_HEAD in scope, head_note, (env, scope))

    def test_no_noise_gap_without_a_passed_determinism_check(self):
        speeds = {"S0": 100.0, "S1": 106.0, "S0-again": 100.5}
        lines, gap = self.verdicts(speeds, det="DETERMINISM NONE (S0 or S0-again dropped)")
        self.assertIsNone(gap)
        self.assertIn("SPEED S1 vs S0 NONE (no noise gap: determinism not passed)", lines)
        self.assertFalse(any("FASTER" in l and "NOT" not in l for l in lines), lines)
        self.assertIn("HEADLINE NO (determinism)", lines)
        lines, gap = self.verdicts(speeds)  # the complement
        self.assertEqual(gap, 0.5)
        self.assertIn("SPEED S1 vs S0 +6.0% gap 0.5% FASTER", lines)

    def test_a_swap_or_clock_flagged_job_gives_no_noise_gap(self):
        speeds = {"S0": 100.0, "S1": 106.0, "S0-again": 100.5}
        for over, why in (({"swap_flag": {"S1": True}}, "swap flag"), ({"swap_flag": {"S0-again": True}}, "swap flag"), ({"clock_flags": ["S1 block 2: no busy GPU clock sample"]}, "clock flag"),
                          ({"clock": {("S1", 3): 1578.0 * 1.02}}, "clock flag")):
            lines, gap = self.verdicts(speeds, **over)
            self.assertIsNone(gap, over)
            self.assertIn(f"SPEED S1 vs S0 NONE (no noise gap: {why})", lines)
            self.assertIn(f"HEADLINE NO ({why})", lines)  # one reason: the speed rule is not repeated for a withheld gap
        lines, gap = self.verdicts(speeds)  # the complement: no flag, a gap
        self.assertEqual(gap, 0.5)

    def test_a_determinism_fail_line_with_its_round_keeps_the_noise_gap_unset(self):
        """The real line is `DETERMINISM FAIL round <n> conv <id> turn <t>`: finish_general must treat it as a failure."""
        out = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(out, ignore_errors=True))
        (out / "turns.jsonl").write_text("")
        meta = {"mode": "general-release", "checkpoint": "standard", "dropped": {}, "cells": [], "noise_gap_pct": 7.0, "swap_flag": {}, "clock_mhz": {}, "checkpoints": {}, "engines": {}, "drafters": {}}
        bench.finish_general(meta, out, self.CONVS, {"applies": True, "fail": (2, "c3-04", 2)}, [], {}, False)
        self.assertEqual(meta["determinism"], "DETERMINISM FAIL round 2 conv c3-04 turn 2")
        self.assertEqual(meta["noise_gap_pct"], 7.0)  # a failed job computes no gap and leaves the field alone

    def test_exact_none_for_a_dropped_cell_or_reference(self):
        convs = self.CONVS
        lines, _ = bench.general_verdicts(synth_meta(self.NAMES, dropped={"S1": "crashed"}), [t for t in synth_turns(convs, {"S0": 100.0, "S1": 106.0, "S0-again": 100.0}) if t["cell"] != "S1"], convs, "DETERMINISM PASS")
        self.assertIn("EXACT NONE S1 (dropped: crashed)", lines)
        self.assertIn("EXACT PASS S0-again", lines)
        lines, _ = bench.general_verdicts(synth_meta(self.NAMES, dropped={"S0": "crashed"}), [t for t in synth_turns(convs, {"S0": 100.0, "S1": 106.0, "S0-again": 100.0}) if t["cell"] != "S0"], convs, "DETERMINISM NONE (S0 or S0-again dropped)")
        self.assertIn("EXACT NONE S1 (reference S0 dropped)", lines)

    def test_speed_rule(self):
        base = {"S0": 100.0, "S0-again": 101.0}
        lines, gap = self.verdicts({**base, "S1": 106.0})
        self.assertEqual(gap, 1.0)
        self.assertIn("SPEED S1 vs S0 +6.0% gap 1.0% FASTER", lines)
        self.assertIn("HEADLINE OK", lines)
        lines, _ = self.verdicts({**base, "S1": {**{b: 106.0 for b in range(1, 8)}, 3: 99.0}})
        self.assertTrue(any(l.startswith("SPEED S1 vs S0 +") and l.endswith("NOT FASTER (not higher in block 3)") for l in lines), lines)
        lines, _ = self.verdicts({**base, "S1": 104.0})
        self.assertIn("SPEED S1 vs S0 +4.0% gap 1.0% NOT FASTER (below 5%)", lines)
        lines, gap = self.verdicts({"S0": 100.0, "S0-again": 107.0, "S1": 106.0})
        self.assertEqual(gap, 7.0)
        self.assertIn("SPEED S1 vs S0 +6.0% gap 7.0% NOT FASTER (not above the noise gap)", lines)

    def test_headline_needs_speed_rule(self):
        lines, _ = self.verdicts({"S0": 100.0, "S0-again": 100.5, "S1": 104.0})
        self.assertIn("HEADLINE NO (speed rule)", lines)
        self.assertEqual([l for l in lines if l.startswith("HEADLINE")], ["HEADLINE NO (speed rule)"])

    def test_clock_flag_pairs(self):
        speeds = {"S0": 100.0, "S0-again": 100.5, "S1": 106.0}
        lines, _ = self.verdicts(speeds, clock={("S1", 3): 1578.0 * 1.011})
        self.assertIn("CLOCK FLAG block 3 S1 1595 S0 1578", lines)
        self.assertEqual(len([l for l in lines if l.startswith("CLOCK FLAG")]), 1)
        self.assertIn("HEADLINE NO (clock flag)", lines)
        lines, _ = self.verdicts(speeds, clock={("S1", 3): 1578.0 * 1.009})
        self.assertFalse(any(l.startswith("CLOCK FLAG") for l in lines))
        self.assertIn("HEADLINE OK", lines)
        lines, _ = self.verdicts(speeds, clock={("S0-again", 5): 1500.0})  # the noise pair is compared too
        self.assertTrue(any(l.startswith("CLOCK FLAG block 5 S0-again") for l in lines))

    def test_headline_conditions(self):
        speeds = {"S0": 100.0, "S0-again": 100.5, "S1": 106.0}
        for over, reason in (({"swap_flag": {"S1": True}}, "swap flag"), ({"macmon": False}, "no macmon"), ({"clock_flags": ["S1 block 2: no busy GPU clock sample"]}, "clock flag")):
            lines, _ = self.verdicts(speeds, **over)
            self.assertIn(f"HEADLINE NO ({reason})", lines)
        lines, _ = self.verdicts(speeds, det="DETERMINISM NONE (S0 or S0-again dropped)")
        self.assertIn("HEADLINE NO (determinism)", lines)
        self.assertIn("SWAP FLAG S1", self.verdicts(speeds, swap_flag={"S1": True})[0])

    def test_lesto_job_lines(self):
        names = ["L0ref", "L0", "L1"]
        convs = self.CONVS
        turns = synth_turns(convs, {"L0ref": 100.0, "L0": 100.2, "L1": 107.0})
        lines, gap = bench.general_verdicts(synth_meta(names, checkpoint="lesto", noise_gap_pct=0.8, noise_from="release-standard-x"), turns, convs)
        self.assertEqual(gap, 0.8)
        self.assertIn("EXACT PASS L0", lines)
        self.assertIn("EXACT PASS L1", lines)
        self.assertTrue(any(l.startswith("SPEED L1 vs L0 +6.") and l.endswith("FASTER") for l in lines), lines)
        self.assertEqual(lines[-2:], ["HEADLINE OK", bench.LIMIT_LINE])
        lines, _ = bench.general_verdicts(synth_meta(names, checkpoint="lesto", noise_gap_pct=0.8, noise_from="x"), synth_turns(convs, {"L0ref": 100.0, "L0": 100.2, "L1": 107.0}, differ={("L0", "c1-00", 1)}), convs)
        self.assertIn("HEADLINE NO (not exact L0)", lines)
        lines, _ = bench.general_verdicts(synth_meta(self.NAMES), synth_turns(convs, {"S0": 100.0, "S0-again": 100.0, "S1": 106.0}), convs, "DETERMINISM PASS")
        self.assertFalse(any(l.startswith("LIMIT") for l in lines))

    def test_other_modes_print_no_headline(self):
        convs = self.CONVS
        for mode, names, checkpoint in (("general-pld", ["S0", "S0-pld"], "standard"), ("general-optin", ["L0ref", "opt-x"], "lesto"), ("general-field", ["S0", "mlx-lm"], "standard")):
            lines, _ = bench.general_verdicts(synth_meta(names, mode=mode, checkpoint=checkpoint, noise_gap_pct=0.5, noise_from="x"), synth_turns(convs, {names[0]: 100.0, names[1]: 110.0}), convs)
            self.assertFalse(any(l.startswith("HEADLINE") or l.startswith("LIMIT") for l in lines), (mode, lines))
            self.assertTrue(any(l.startswith(f"SPEED {names[1]} vs {names[0]} +10.0% gap 0.5% FASTER") for l in lines), lines)
            self.assertEqual(any(l.startswith("EXACT") for l in lines), mode != "general-field", mode)

    def test_a_smoke_has_no_verdict_but_determinism(self):
        lines, _ = bench.general_verdicts(synth_meta(self.NAMES, smoke=True), synth_turns(self.CONVS, {"S0": 100.0, "S1": 100.0, "S0-again": 100.0}), self.CONVS, "DETERMINISM PASS")
        self.assertEqual(lines, ["DETERMINISM PASS"])


class RunVerdictTests(Setup):
    def three(self, differ_again=None, differ_s1=None, convs=True):
        self.engine("e0")
        self.engine("e1", f"--differ-on '{differ_s1}'" if differ_s1 else "")
        self.engine("e2", f"--differ-on '{differ_again}'" if differ_again else "")
        return self.release(("S0", "e0"), ("S1", "e1"), ("S0-again", "e2"))

    def test_a_real_run_on_a_small_set_does_not_claim_general_70(self):
        rc, out, run = self.go(self.three())
        self.assertEqual(rc, 0, out)
        verdicts = json.loads((run / "meta.json").read_text())["verdicts"]
        scopes = [l for l in verdicts if l.startswith("SCOPE")]
        self.assertEqual(len(scopes), 2)
        for s in scopes:
            self.assertIn("on the set 'set' (sha256 ", s)
            self.assertNotIn("general-70 (English", s)

    def test_determinism_stops_run(self):
        self.set_dir = self.dir / "set3"
        make_set(self.set_dir, blocks=3, per_block=2)
        cfg = self.three(differ_again="Text 2.1: ")
        rc, out, run = self.go(cfg)
        self.assertEqual(rc, 2, out)
        self.assertIn("DETERMINISM FAIL round 2 conv it-1k-b2-01 turn 1", out.splitlines())
        turns = jsonl(run / "turns.jsonl")
        self.assertEqual({t["block"] for t in turns}, {1, 2})  # nothing was served after round 2
        self.assertEqual(len([t for t in turns if t["block"] == 2]), 3 * 6)  # round 2 finished for every cell
        meta = json.loads((run / "meta.json").read_text())
        self.assertEqual(meta["verdicts"], ["DETERMINISM FAIL round 2 conv it-1k-b2-01 turn 1", "HEADLINE NO (determinism)"])
        self.assertFalse((run / "reply-hashes.json").exists())
        self.assertEqual((run / "report.txt").read_text().rstrip("\n").splitlines()[-2], "DETERMINISM FAIL round 2 conv it-1k-b2-01 turn 1")

    def test_exact_in_a_run_and_exit_codes(self):
        cfg = self.three(differ_s1="Text 2.1: ")
        rc, out, run = self.go(cfg)
        self.assertEqual(rc, 0, out)  # an EXACT FAIL is a verdict, not an invalid run
        lines = out.splitlines()
        self.assertIn("DETERMINISM PASS", lines)
        self.assertIn("EXACT PASS S0-again", lines)
        self.assertIn("EXACT FAIL S1 (3 of 12 differ, first at it-1k-b2-01 turn 1; 0 of them with cached tokens unlike the reference's)", lines)
        self.assertTrue(any(l.startswith("SPEED S1 vs S0 ") for l in lines))
        self.assertFalse(any(l.startswith("SPEED S0-again") for l in lines))
        self.assertTrue(any(l.startswith("HEADLINE NO (") for l in lines))
        self.assertEqual(json.loads((run / "meta.json").read_text())["verdicts"], [l for l in lines if l.split(" ")[0] in ("DETERMINISM", "EXACT", "SCOPE", "SPEED", "CLOCK", "SWAP", "HEADLINE", "LIMIT")])
        report = (run / "report.txt").read_text()
        for line in json.loads((run / "meta.json").read_text())["verdicts"]:
            self.assertIn(line + "\n", report)
        self.assertNotIn("LIMIT", out)

    def test_reply_hashes_json(self):
        cfg = self.three()
        rc, out, run = self.go(cfg)
        self.assertEqual(rc, 0, out)
        hashes = json.loads((run / "reply-hashes.json").read_text())
        self.assertEqual(list(hashes), ["S0", "S1", "S0-again"])
        turns = jsonl(run / "turns.jsonl")
        keys = [(c["id"], t) for c in self.convs for t in (1, 2, 3)]
        for cell, entry in hashes.items():
            by = {(t["conv"], t["turn"]): t["sha256"] for t in turns if t["cell"] == cell}
            self.assertEqual(entry["hashes"], [by[k] for k in keys])
            self.assertEqual(entry["digest"], hashlib.sha256("\n".join(entry["hashes"]).encode()).hexdigest())
        self.assertEqual(hashes["S0"], hashes["S1"])

    def test_dropped_cell_gives_no_verdict(self):
        for n, flags in (("e0", ""), ("e1", ""), ("e2", "--crash-at 4")):
            self.engine(n, flags)
        cfg = self.config({"general-release": {"lesto": [{"name": "L0ref", "engine": "e0", "checkpoint": "lesto"}, {"name": "L0", "engine": "e1", "checkpoint": "lesto"},
                                                         {"name": "L1", "engine": "e2", "checkpoint": "lesto"}]}})
        rc, out, run = self.go(cfg, "--noise-from", str(self.noise_source()), checkpoint="lesto")
        self.assertEqual(rc, 2, out)
        lines = out.splitlines()
        self.assertTrue(any(l.startswith("EXACT NONE L1 (dropped: ") for l in lines), out)
        self.assertIn("EXACT PASS L0", lines)
        self.assertIn(bench.LIMIT_LINE, lines)
        self.assertTrue(any(l.startswith("HEADLINE NO (") for l in lines))
        meta = json.loads((run / "meta.json").read_text())
        hashes = json.loads((run / "reply-hashes.json").read_text())
        self.assertEqual(list(hashes), ["L0ref", "L0"])  # the dropped cell is incomplete in meta and absent here
        self.assertIs(meta["cells"][2]["complete"], False)
        self.assertEqual((meta["method"], meta["method_version"], meta["noise_from"]), (3, 3, "release-standard-noise"))

    def test_noise_from_refusals(self):
        rec = self.engine("e0")
        cfg = self.config({"general-field": {"field": [{"name": "S0", "engine": "e0", "checkpoint": "standard"}, {"name": "{engine}", "engine": "{engine}", "checkpoint": "standard"}]}})
        old = (datetime.now(timezone.utc) - timedelta(hours=25)).isoformat(timespec="seconds")
        ident = bench.machine_identity(bench.machine_state())
        cases = {"smoke": {"smoke": True}, "another method": {"method": 2}, "another mode": {"mode": "general-pld"}, "another checkpoint": {"checkpoint": "lesto"},
                 "unfinished": {"finished_utc": None}, "older than 24 h": {"finished_utc": old}, "another chip": {"chip": ident["chip"] + " X"},
                 "another core count": {"gpu_cores": "99"}, "another memory": {"memory_gb": 9999}, "clock flag": {"clock_flags": ["S1 block 1: no busy GPU clock sample"]},
                 "clock verdict": {"verdicts": ["DETERMINISM PASS", "CLOCK FLAG block 1 S1 1600 S0 1578"]}, "swap flag": {"swap_flag": {"S1": True}},
                 "no macmon": {"macmon": False}, "failed determinism": {"verdicts": ["DETERMINISM FAIL round 2 conv x turn 1"]},
                 "S0 dropped": {"dropped": {"S0": "x"}}, "S0-again dropped": {"dropped": {"S0-again": "x"}}, "no gap": {"noise_gap_pct": None}}
        for i, (why, over) in enumerate(cases.items()):
            source = self.noise_source(f"src{i}", **over)
            rc, out, run = self.go(cfg, "--engine", "e0", "--noise-from", str(source), mode="general-field", out=f"run{i}")
            self.assertEqual(rc, 2, (why, out))
            self.assertIn("not a valid noise source", out, why)
            self.assertFalse(run.exists(), why)
            self.assertFalse(rec.exists(), why)  # refused before the first server
        rc, out, run = self.go(cfg, "--engine", "e0", "--noise-from", str(self.dir / "nowhere"), mode="general-field", out="runx")
        self.assertEqual(rc, 2, out)
        self.assertFalse(rec.exists())
        rc, out, run = self.go(cfg, "--engine", "e0", "--noise-from", str(self.noise_source("good")), mode="general-field", out="rungood")
        self.assertEqual(rc, 0, out)

    def test_lesto_job_prints_determinism_limit(self):
        for n in ("e0", "e1", "e2"):
            self.engine(n)
        cfg = self.config({"general-release": {"lesto": [{"name": "L0ref", "engine": "e0", "checkpoint": "lesto"}, {"name": "L0", "engine": "e1", "checkpoint": "lesto"},
                                                         {"name": "L1", "engine": "e2", "checkpoint": "lesto"}]}})
        rc, out, run = self.go(cfg, "--noise-from", str(self.noise_source()), checkpoint="lesto")
        self.assertEqual(rc, 0, out)
        self.assertIn(bench.LIMIT_LINE, out.splitlines())
        self.assertIn(bench.LIMIT_LINE + "\n", (run / "report.txt").read_text())
        self.assertFalse(any(l.startswith("DETERMINISM") for l in out.splitlines()))
        rc, out, run = self.go(self.three(), out="std")
        self.assertNotIn("LIMIT", out)

    def test_meta_has_no_absolute_path(self):
        cfg = self.three()
        rc, out, run = self.go(cfg)
        meta = json.loads((run / "meta.json").read_text())
        strings = []

        def walk(v):
            if isinstance(v, str):
                strings.append(v)
            elif isinstance(v, dict):
                [walk(x) for x in v.values()]
            elif isinstance(v, list):
                [walk(x) for x in v]
        walk(meta)
        self.assertTrue(strings)
        self.assertFalse([s for s in strings if "/Users/" in s or "/home/" in s], [s for s in strings if "/Users/" in s or "/home/" in s])
        for key in ("method", "mode", "checkpoint", "run_id", "started_utc", "finished_utc", "lesto_version", "lesto_sha", "chip", "gpu_cores", "memory_gb", "macos", "macmon",
                    "smoke", "noise_from", "noise_gap_pct", "cells", "verdicts"):
            self.assertIn(key, meta)
        self.assertEqual(meta["noise_from"], None)
        self.assertEqual(meta["noise_gap_pct"], abs(bench.pct(meta["cells"][2]["decode_median"], meta["cells"][0]["decode_median"])))

    def test_smoke_writes_no_hashes(self):
        cfg = self.three()
        rc, out, run = self.go(cfg, "--smoke")
        self.assertEqual(rc, 0, out)
        self.assertFalse((run / "reply-hashes.json").exists())
        self.assertEqual(json.loads((run / "meta.json").read_text())["verdicts"], ["DETERMINISM PASS"])
        self.assertIn("SMOKE", (run / "report.txt").read_text())

    def test_report_subcommand_and_compare_hashes(self):
        cfg = self.three()
        rc, out, run = self.go(cfg)
        self.assertEqual(rc, 0, out)
        self.assertEqual(bench.report_run(run), (run / "report.txt").read_text().rstrip("\n"))
        ref = self.dir / "ref.json"
        ref.write_text((run / "reply-hashes.json").read_text())
        self.assertEqual(bench.compare_hashes(run, ref), (0, "SAME DIGEST S0\nSAME DIGEST S1\nSAME DIGEST S0-again"))
        changed = json.loads(ref.read_text())
        changed["S1"]["hashes"][5] = "0" * 64
        changed["S1"]["digest"] = bench.reply_digest(changed["S1"]["hashes"])
        del changed["S0-again"]
        ref.write_text(json.dumps(changed))
        self.assertEqual(bench.compare_hashes(run, ref), (0, "SAME DIGEST S0\nDIFFER S1 1\nNOT IN REFERENCE S0-again"))
        self.assertEqual(bench.compare_hashes(run, self.dir / "none.json")[0], 2)
        # a reference cell the rerun lacks is reported, one line per cell, and fails the command
        extra = json.loads(ref.read_text())
        extra["L0"], extra["L1"] = extra["S0"], extra["S0"]
        ref.write_text(json.dumps(extra))
        self.assertEqual(bench.compare_hashes(run, ref), (1, "SAME DIGEST S0\nDIFFER S1 1\nNOT IN REFERENCE S0-again\nMISSING IN RUN L0\nMISSING IN RUN L1"))
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["bench.py", "compare-hashes", str(run), str(ref)]), contextlib.redirect_stdout(buf):
            self.assertEqual(bench.main(), 1)
        self.assertIn("MISSING IN RUN L1", buf.getvalue())
        del extra["L0"], extra["L1"]
        ref.write_text(json.dumps(extra))
        buf = io.StringIO()
        with mock.patch.object(sys, "argv", ["bench.py", "compare-hashes", str(run), str(ref)]), contextlib.redirect_stdout(buf):
            self.assertEqual(bench.main(), 0)
        self.assertIn("DIFFER S1 1", buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=1)
