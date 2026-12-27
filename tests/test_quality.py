#!/usr/bin/env python3
"""scripts/quality.py against a fake server and stand-in data; no model, no network, no pyarrow. Run: python3 tests/test_quality.py"""
import contextlib
import hashlib
import importlib.util
import inspect
import io
import json
import os
import shlex
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("quality", ROOT / "scripts" / "quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)
FAKE = ROOT / "tests" / "quality_fake_server.py"
FIXTURES = ROOT / "tests" / "fixtures" / "quality"
SCRIPT = ROOT / "scripts" / "quality.py"
MATH_IDS = quality.seed_order([str(i) for i in range(6)])
KNOW_IDS = quality.seed_order([str(i) for i in range(10, 16)])
PARQUET = {"math": ["main/a.parquet"], "know-en": ["en/a.parquet", "en/b.parquet"], "know-it": ["it/a.parquet", "it/b.parquet"]}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assert_env_is(case, env, expected):
    """env equals expected, compared so that a failure prints key names and the expected keys' values only: an environment
    can hold the shell's secrets, and a test's failure message must never print them."""
    case.assertEqual(sorted(env), sorted(expected), "the environment's variable names differ")
    case.assertEqual({k: env[k] for k in expected}, expected)


class Cache(unittest.TestCase):
    """A cache folder of stand-in parquet files and the fixtures' JSON lines, and a sets file that pins them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.cache = self.dir / "cache"
        self.sets = {"seed": quality.SEED, "parts": {}}
        for part in quality.PARTS:
            files = []
            for path in PARQUET[part]:
                dest = quality.part_file(self.cache, part, path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f"stand-in parquet {part} {path}".encode())
                files.append({"path": path, "sha256": sha(dest.read_bytes())})
            shutil.copy(FIXTURES / f"{part}.jsonl", quality.jsonl_path(self.cache, part))
            self.sets["parts"][part] = {"dataset": "x/y", "config": "c", "revision": "r" * 40, "files": files,
                                        "jsonl_sha256": sha((FIXTURES / f"{part}.jsonl").read_bytes()), "items_total": 6, "items_used": 6,
                                        "ids": MATH_IDS if part == "math" else KNOW_IDS}
        self.sets_path = self.dir / "sets.json"
        self.write_sets()

    def write_sets(self):
        self.sets_path.write_text(json.dumps(self.sets))


class ParserTests(unittest.TestCase):
    def test_math_parser_commas(self):
        self.assertEqual(quality.parse_math("so\nAnswer: 1,234"), Decimal(1234))
        for bad in ("Answer: 12,34", "Answer:1234", "answer: 5", "Answer: 5\nthat is all", "Answer: $5", "Answer: 5 apples", "Answer: ,5",
                    "  Answer: 5", "Answer: 5.", "", "\n \n"):
            self.assertIsNone(quality.parse_math(bad), bad)
        self.assertEqual(quality.parse_math("x\nAnswer: -12.50  \t\r\n\n  \t\n"), Decimal("-12.5"))
        self.assertEqual(quality.parse_math("a\r\nAnswer: 7\r\n"), Decimal(7))
        self.assertEqual(quality.parse_math("Answer: 1,234,567.25"), Decimal("1234567.25"))
        self.assertTrue(quality.score_math("Answer: 12.0", "12"))
        self.assertTrue(quality.score_math("Answer: 1,234", "1234"))
        self.assertFalse(quality.score_math("Answer: 1,235", "1234"))
        self.assertEqual(quality.MATH_ANSWER, r"^Answer: (-?([0-9]{1,3}(,[0-9]{3})+|[0-9]+)(\.[0-9]+)?)$")

    def test_knowledge_parser(self):
        self.assertTrue(quality.score_know("because\nAnswer: C", "C"))
        self.assertFalse(quality.score_know("Answer: C", "D"))
        for bad in ("Answer: K", "Answer: (C)", "Answer: c", "Answer: CD", "Answer:C", "Answer: C\nmore", "no line"):
            self.assertIsNone(quality.parse_know(bad), bad)
        self.assertEqual(quality.parse_know("Answer: J \t\r"), "J")
        self.assertEqual(quality.KNOW_ANSWER, r"^Answer: ([A-J])$")

    def test_prompts_describe_the_line_and_show_no_answer(self):
        math = quality.build_prompt("math", {"question": "QUESTION TEXT"})
        self.assertTrue(math.endswith("QUESTION TEXT"))
        know = quality.build_prompt("know-en", {"question": "QQ", "options": ["o1", "o2", "o3"]})
        self.assertTrue(know.endswith("A. o1\nB. o2\nC. o3"))
        for prompt in (quality.MATH_PROMPT, quality.KNOW_PROMPT):
            self.assertIn("`Answer: <", prompt)
            self.assertNotIn(chr(0x2014), prompt)
        self.assertIsNone(re.search(r"Answer: [0-9A-J]", quality.MATH_PROMPT + quality.KNOW_PROMPT))


class MethodPin(unittest.TestCase):
    """The prompts, the items' order and the scoring as they were for each QUALITY_METHOD. When this fails: raise QUALITY_METHOD
    if a prompt, an item, a request or a score can differ, then store the new hash. run_quality and post_stream are pinned
    whole, since they send the requests: a change there that alters none of the four only stores a new hash."""
    HASHES = {1: "f19e7a14b723dccc0e630c59adb00684b474aa5173e63038f61d86d683e52328"}
    FUNCTIONS = ('last_line', 'parse_math', 'parse_know', 'score_math', 'score_know', 'build_prompt', 'score_item', 'seed_order', 'load_items', 'run_quality')
    VALUES = ('SEED', 'PARTS', 'MAX_TOKENS', 'MATH_ANSWER', 'KNOW_ANSWER', 'MATH_PROMPT', 'KNOW_PROMPT', 'KNOW_OPTIONS')

    def test_scoring_code_matches_its_method_number(self):
        text = "".join(inspect.getsource(getattr(quality, n)) for n in self.FUNCTIONS)
        text += inspect.getsource(quality.load_bench().post_stream) + json.dumps([getattr(quality, n) for n in self.VALUES])
        self.assertEqual(hashlib.sha256(text.encode()).hexdigest(), self.HASHES.get(quality.QUALITY_METHOD))


class IntervalTests(unittest.TestCase):
    def reference(self, lists, resamples=10000):
        """The interval written out by hand: draws of math indices, then of question indices, taking en and it together."""
        rng = random.Random(20261212)
        m, en, it = lists["math"], lists["know-en"], lists["know-it"]
        pooled = []
        for _ in range(resamples):
            im = rng.choices(range(len(m)), k=len(m))
            iq = rng.choices(range(len(en)), k=len(en))
            total = sum(m[i] for i in im) + sum(en[i] + it[i] for i in iq)
            pooled.append(100.0 * total / (len(m) + 2 * len(en)))
        pooled.sort()
        return pooled[249], pooled[9749]

    def test_bootstrap_pairs_languages(self):
        lists = {"math": [1, 0, 0, -1, 0, 1, 0, 0], "know-en": [1, 0, -1, 1, 0, 0], "know-it": [1, 1, -1, 0, 0, -1]}
        got = quality.bootstrap(lists)
        lo, hi = self.reference(lists)
        self.assertEqual((got["pooled"][1], got["pooled"][2]), (lo, hi))
        self.assertAlmostEqual(got["pooled"][0], 100.0 * (sum(lists["math"]) + sum(lists["know-en"]) + sum(lists["know-it"])) / 20)

    def test_a_question_takes_both_languages_in_one_draw(self):
        # English gains and Italian loses on every question: drawn together the pooled difference is 0 in every resample
        lists = {"math": [0, 0, 0, 0], "know-en": [1] * 5, "know-it": [-1] * 5}
        got = quality.bootstrap(lists)
        self.assertEqual(got["pooled"], (0.0, 0.0, 0.0))
        self.assertEqual(got["know-en"][1:], (100.0, 100.0))
        self.assertEqual(got["know-it"][1:], (-100.0, -100.0))

    def test_math_is_stratified_by_itself(self):
        lists = {"math": [1] * 6, "know-en": [0] * 3, "know-it": [0] * 3}
        got = quality.bootstrap(lists)
        self.assertEqual(got["pooled"], (100.0 * 6 / 12, 50.0, 50.0))

    def test_margin_rule(self):
        self.assertTrue(quality.margin_passes(-1.9, [-3.0, -3.5, -2.0]))
        self.assertFalse(quality.margin_passes(-2.1, [-3.0, -3.5, -2.0]))
        self.assertFalse(quality.margin_passes(-1.9, [-3.0, -4.1, -2.0]))
        self.assertFalse(quality.margin_passes(-2.0, [-1.0, -1.0, -1.0]))  # strictly above
        self.assertFalse(quality.margin_passes(-1.0, [-4.0, -1.0, -1.0]))

    def test_projection_cut(self):
        counts = {"math": 500, "know": 658, "know-en": 658, "know-it": 658}
        timing = {"math": {"mean_s": 2.0}, "know-en": {"mean_s": 3710 / 1316}, "know-it": {"mean_s": 3710 / 1316}}
        projected, n_math, n_know = quality.projection(timing, counts)
        self.assertAlmostEqual(projected, 80.0, places=6)
        self.assertEqual((n_math, n_know), (int(500 * 58.5 / 78.5), int(658 * 58.5 / 78.5)))
        self.assertEqual((n_math, n_know), (372, 490))
        fast = {p: {"mean_s": 1.0} for p in quality.PARTS}
        self.assertEqual(quality.projection(fast, counts)[1:], (500, 658))

    def test_n_form(self):
        self.assertEqual(quality.parse_n("math=372,know=490"), (372, 490))
        for bad in ("know=490,math=372", "math=372", "math=0,know=3", "math=3,know=4,x=1", "math=3, know=4", "", "math=a,know=1"):
            with self.assertRaises(ValueError):
                quality.parse_n(bad)

    def test_seed_order_is_fixed_by_the_seed(self):
        ids = [str(i) for i in range(50)]
        self.assertEqual(quality.seed_order(ids), quality.seed_order(list(reversed(ids))))
        self.assertNotEqual(quality.seed_order(ids), ids)
        self.assertEqual(sorted(quality.seed_order(ids), key=int), ids)


class ConvertTests(unittest.TestCase):
    def test_math_rows(self):
        rows = [[{"question": "q1", "answer": "step <<1+1=2>>2\n#### 1,250", "cleaning_status": "consensus"},
                 {"question": "q2", "answer": "x\n#### -3.5", "cleaning_status": "consensus"}]]
        got = quality.convert_rows("math", rows)
        self.assertEqual([r["answer"] for r in got], ["1250", "-3.5"])
        self.assertEqual([r["id"] for r in got], ["0", "1"])
        with self.assertRaises(quality.CouldNotMeasure):
            quality.convert_rows("math", [[{"question": "q", "answer": "#### $5"}]])

    def test_knowledge_rows_drop_null_options_and_join_files(self):
        def row(qid, n, idx):
            r = {"question_id": qid, "question": f"q{qid}", "answer": "ABCDEFGHIJ"[idx], "answer_index": idx}
            r.update({f"option_{k}": (f"o{k}" if k < n else None) for k in range(10)})
            return r
        got = quality.convert_rows("know-en", [[row(7, 4, 2)], [row(3, 10, 9)]])
        self.assertEqual([r["id"] for r in got], ["7", "3"])
        self.assertEqual(got[0]["options"], ["o0", "o1", "o2", "o3"])
        self.assertEqual(got[1]["answer"], "J")
        with self.assertRaises(quality.CouldNotMeasure):
            quality.convert_rows("know-en", [[row(7, 4, 5)]])


class FetchTests(Cache):
    def setUp(self):
        super().setUp()
        self.fetch_dir = self.dir / "fresh"
        self.saved = (quality.download, quality.run_converter)
        quality.download = lambda url, dest: (Path(dest).parent.mkdir(parents=True, exist_ok=True), Path(dest).write_bytes(b"stand-in parquet " + Path(dest).parent.name.encode() + b" " + url.rsplit("/", 2)[-2].encode() + b"/" + url.rsplit("/", 1)[-1].encode()))
        quality.run_converter = lambda converter, part, files, out: Path(out).write_bytes((FIXTURES / f"{part}.jsonl").read_bytes())
        self.addCleanup(lambda: setattr(quality, "download", self.saved[0]) or setattr(quality, "run_converter", self.saved[1]))

    def args(self, check, fetch_dir=None):
        return type("A", (), {"dir": str(fetch_dir or self.fetch_dir), "check": check, "converter": "unused", "sets": str(self.sets_path)})()

    def blank(self):
        for part in quality.PARTS:
            for f in self.sets["parts"][part]["files"]:
                f["sha256"] = None
            self.sets["parts"][part]["jsonl_sha256"] = None
            self.sets["parts"][part]["ids"] = []
        self.write_sets()

    def test_first_fetch_records_then_check_passes_on_a_fresh_folder(self):
        self.blank()
        self.assertEqual(quality.fetch(self.args(check=True)), 2)  # nothing pinned yet: --check never records
        self.assertEqual(quality.fetch(self.args(check=False)), 0)
        recorded = json.loads(self.sets_path.read_text())
        for part in quality.PARTS:
            self.assertTrue(all(len(f["sha256"]) == 64 for f in recorded["parts"][part]["files"]))
            self.assertEqual(len(recorded["parts"][part]["jsonl_sha256"]), 64)
            self.assertEqual(sorted(recorded["parts"][part]["ids"], key=int), sorted((x["id"] for x in map(json.loads, (FIXTURES / f"{part}.jsonl").read_text().splitlines())), key=int))
        self.assertEqual(recorded["parts"]["math"]["ids"], quality.seed_order(["0", "1", "2", "3", "4", "5"]))
        self.assertEqual(quality.fetch(self.args(check=True, fetch_dir=self.dir / "fresh2")), 0)

    def test_a_changed_pin_fails_the_check(self):
        self.assertEqual(quality.fetch(self.args(check=True, fetch_dir=self.cache)), 0)
        self.sets["parts"]["math"]["jsonl_sha256"] = "0" * 64
        self.write_sets()
        self.assertEqual(quality.fetch(self.args(check=True, fetch_dir=self.cache)), 2)


class RunTests(Cache):
    def setUp(self):
        super().setUp()
        self.ckpt = self.dir / "ckpt"
        self.ckpt.mkdir()
        (self.ckpt / "config.json").write_text("{}")
        self.record = self.dir / "requests.jsonl"
        script = [["QM0 ", "Ann has 5.\nAnswer: 5"], ["QM1 ", "total\nAnswer: 1,234"], ["QM2 ", "Answer: 7"], ["QM3 ", "half\nAnswer: 12.5"],
                  ["QM4 ", "Answer:100"], ["QM5 ", "Answer: 8"],
                  ["QK10 ", "Answer: A"], ["QK11 en", "Answer: C"], ["QK11 it", "Answer: B"], ["QK12 ", "Answer: C"], ["QK14 it", "Answer: J"]]
        self.script = self.dir / "script.json"
        self.script.write_text(json.dumps(script))
        self.port = free_port()

    def config(self, flags="", log_must=None, version_lines=None):
        """The config with one engine, fake. With version_lines it is a Lesto engine ({lesto} first, --lesto names python) whose
        version command prints those lines."""
        engine = {"command": f"{sys.executable} {FAKE} --port {{port}} --record {self.record} --script {self.script} {flags}",
                  "version": f"{sys.executable} -c \"print('fake 1.0.0')\"", "version_prefix": "fake ", "log_must": log_must or []}
        if version_lines is not None:
            vfile = self.dir / "version.txt"
            vfile.write_text("".join(line + "\n" for line in version_lines))
            engine.update(command=f"{{lesto}} {FAKE} --port {{port}} --record {self.record} --script {self.script} {flags}", version=f"/bin/cat {shlex.quote(str(vfile))}", version_prefix="lesto ")
        path = self.dir / "config.json"
        path.write_text(json.dumps({"checkpoints": {"c": str(self.ckpt)}, "engines": {"fake": engine}}))
        return path

    def run_quality(self, *extra, flags="", log_must=None, out="run", sets=None, cli=False, version_lines=None):
        """The run command, in this process (fast: the server's start polling is shortened and the machine is not probed) or, with
        cli=True, as a command line."""
        cmd = ["run", "--cell", "S0", "--engine", "fake", "--checkpoint", "c", "--config", str(self.config(flags, log_must, version_lines)),
               "--cache", str(self.cache), "--out", str(self.dir / out), "--port", str(self.port), "--macmon", "/nonexistent/macmon",
               "--sets", str(sets or self.sets_path), *extra]
        if cli:
            return subprocess.run([sys.executable, str(SCRIPT), *cmd], capture_output=True, text=True, timeout=120), self.dir / out
        bench = quality.load_bench()
        saved = (bench.START_POLL_S, bench.machine_state, bench.fingerprint, signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
        bench.START_POLL_S = 0.1
        bench.machine_state = lambda: {"chip": "fake chip", "gpu_cores": "10", "memory_bytes": str(16 << 30), "macos": "0.0"}
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                try:
                    code = quality.run_quality(quality.build_parser().parse_args(cmd))
                except SystemExit as e:  # an argument error
                    code = e.code
        finally:
            bench.START_POLL_S, bench.machine_state, bench.fingerprint = saved[:3]
            signal.signal(signal.SIGINT, saved[3])
            signal.signal(signal.SIGTERM, saved[4])
        return subprocess.CompletedProcess(cmd, code, buf.getvalue(), ""), self.dir / out

    def requests(self):
        return [json.loads(line) for line in open(self.record)] if self.record.exists() else []

    def test_run_scores_and_writes_the_three_outputs(self):
        p, out = self.run_quality()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        data = json.loads((out / "quality-items.json").read_text())
        by = lambda part: [x for x in data["items"] if x["part"] == part]
        self.assertEqual([x["id"] for x in by("math")], MATH_IDS)
        self.assertEqual({x["id"]: x["correct"] for x in by("math")}, {"0": True, "1": True, "2": False, "3": True, "4": False, "5": True})
        self.assertEqual({x["id"]: x["correct"] for x in by("know-en")}, {"10": True, "11": False, "12": True, "13": False, "14": False, "15": False})
        self.assertEqual({x["id"]: x["correct"] for x in by("know-it")}, {"10": True, "11": True, "12": True, "13": False, "14": True, "15": False})
        self.assertEqual(set(by("math")[0]), {"part", "id", "correct", "sha256", "completion_tokens"})
        replies = [json.loads(line) for line in open(out / "replies.local.jsonl")]
        self.assertEqual(len(replies), 18)
        self.assertEqual(by("math")[0]["sha256"], hashlib.sha256(replies[0]["text"].encode()).hexdigest())
        self.assertEqual(replies[0]["text"], {"0": "Ann has 5.\nAnswer: 5", "1": "total\nAnswer: 1,234", "2": "Answer: 7", "3": "half\nAnswer: 12.5",
                                              "4": "Answer:100", "5": "Answer: 8"}[replies[0]["id"]])
        self.assertEqual([r["id"] for r in replies[:6]], MATH_IDS)
        meta = json.loads((out / "meta.json").read_text())
        for key in ("chip", "gpu_cores", "memory_gb", "macos", "method", "run_id", "started_utc", "finished_utc", "checkpoint_fingerprint", "tool_sha256", "dropped"):
            self.assertIn(key, meta)
        self.assertEqual(meta["method"], 3)
        self.assertIs(type(meta["quality_method"]), int)
        self.assertEqual(meta["quality_method"], 1)
        self.assertEqual(meta["tool_sha256"], sha(SCRIPT.read_bytes()))
        self.assertIn(meta["tool_sha256"], p.stdout)
        self.assertEqual(meta["dropped"], {})
        self.assertEqual(meta["timing"]["math"]["items"], 6)
        self.assertTrue(meta["run_id"].startswith("quality-s0-"))
        self.assertFalse(any(str(Path.home()) in line for line in (out / "meta.json").read_text().splitlines()))

    def test_requests(self):
        p, _ = self.run_quality("--n", "math=2,know=1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        measured = [r for r in self.requests() if r["messages"][0]["content"] != "Say OK."]
        self.assertEqual(len(measured), 2 + 1 + 1)
        for r in measured:
            self.assertEqual(r["temperature"], 0)
            self.assertEqual(len(r["messages"]), 1)
            self.assertEqual(r["messages"][0]["role"], "user")
            self.assertEqual(r["chat_template_kwargs"], {"enable_thinking": False})
            self.assertTrue(r["stream"])
        self.assertEqual([r["max_tokens"] for r in measured], [512, 512, 256, 256])
        self.assertIn(f"QM{MATH_IDS[0]} ", measured[0]["messages"][0]["content"])  # the first ids of the seeded order
        self.assertIn(f"QM{MATH_IDS[1]} ", measured[1]["messages"][0]["content"])
        self.assertIn("Options:\nA. ", measured[2]["messages"][0]["content"])
        self.assertIn(f"QK{KNOW_IDS[0]} en", measured[2]["messages"][0]["content"])
        self.assertIn(f"QK{KNOW_IDS[0]} it", measured[3]["messages"][0]["content"])

    def rests_and_starts(self, temperature):
        """Run the suite with --rest 5 through the real cooldown, macmon reading `temperature` (None: no reading); returns the
        events in order: ("rest", seconds slept) for each cooldown and "start" for each server start."""
        bench = quality.load_bench()
        real_cool, real_enter, events = bench.cooldown, bench.Server.__enter__, []

        def cool(path, **kw):
            mine = []
            result = real_cool(path, read_temp=lambda: temperature, sleep=mine.append, **kw)
            events.append(("rest", sum(mine)))
            return result

        def enter(server):
            events.append("start")
            return real_enter(server)
        with mock.patch.object(bench, "cooldown", cool), mock.patch.object(bench.Server, "__enter__", enter):
            p, _ = self.run_quality("--n", "math=1,know=1", "--rest", "5")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return events

    def test_no_temperature_rests_before_the_first_server_too(self):
        self.assertEqual(self.rests_and_starts(None), [("rest", 5), "start"] * 3)

    def test_a_cool_temperature_rests_before_no_server(self):
        self.assertEqual(self.rests_and_starts(50.0), [("rest", 0), "start"] * 3)

    def counting_starts(self, *args, **kw):
        """run_quality with every server start recorded: returns (process, folder, the started servers' names)."""
        bench = quality.load_bench()
        real_enter, starts = bench.Server.__enter__, []

        def enter(server):
            starts.append(server.name)
            return real_enter(server)
        with mock.patch.object(bench.Server, "__enter__", enter):
            p, out = self.run_quality(*args, **kw)
        return p, out, starts

    def test_a_lesto_version_line_after_a_mem_line_is_recorded(self):
        lines = ("[mem] MLX buffer-pool cap 1024 MB (was 0 MB)", "lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "mlx-c 0123456789abcdef0123456789abcdef01234567")
        p, out, starts = self.counting_starts("--n", "math=1,know=1", "--lesto", sys.executable, version_lines=lines)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(starts, ["S0"] * 3)  # the start record sees every server, so an empty one below means none started
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual((meta["lesto_version"], meta["lesto_sha"]), ("lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)", "c074bb80"))

    def test_a_previous_release_is_a_lesto_engine_by_its_rule(self):
        """{previous}: its line and sha recorded as lesto_version and lesto_sha, and its server given the closed environment."""
        lines = ("lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)",)
        real_config, bench = self.config, quality.load_bench()

        def config(*a, **kw):
            path = real_config(*a, **kw)
            data = json.loads(path.read_text())
            data["engines"]["fake"]["command"] = data["engines"]["fake"]["command"].replace("{lesto}", "{previous}", 1)
            path.write_text(json.dumps(data))
            return path
        real_popen, launches = subprocess.Popen, []

        def popen(argv, *a, **kw):  # the launch seam: the env each server process is actually given
            if str(FAKE) in argv:
                launches.append(dict(kw["env"]) if kw.get("env") is not None else None)
            return real_popen(argv, *a, **kw)
        # a controlled shell: the four kept variables at known values, plus switches that must never reach the server
        path = "/usr/sbin:/usr/bin:/bin"  # values unlike the real shell's, so a kept variable can only come from the controlled one
        shell = {"PATH": path, "HOME": "/controlled/home", "TMPDIR": "/controlled/tmp", "USER": "quality-test",
                 "LESTO_HEAD_SHORTLIST": "1", "SPEC_GATE_WARMUP": "3", "MLX_LESTO_X": "1", "MLX_MAX_OPS_PER_BUFFER": "0",
                 "LC_ALL": "en_US.UTF-8"}
        expected = {"PATH": path, "HOME": "/controlled/home", "TMPDIR": "/controlled/tmp", "USER": "quality-test",
                    "LC_ALL": "C", "LESTO_KERNEL_TABLE": "off"}
        with mock.patch.object(self, "config", config), mock.patch.object(subprocess, "Popen", popen), \
                mock.patch.dict(os.environ, shell, clear=True):  # only the controlled shell: nothing else can reach a server
            p, out, starts = self.counting_starts("--n", "math=1,know=1", "--previous", sys.executable, version_lines=lines)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        meta = json.loads((out / "meta.json").read_text())
        self.assertEqual((meta["lesto_version"], meta["lesto_sha"]), (lines[0], "c074bb80"))
        self.assertEqual(len(launches), 3)  # one server per part, each launched with exactly the closed environment
        for env in launches:
            assert_env_is(self, env, expected)

        unnamed = (self.dir / "run-unnamed").resolve()
        real_mkdir, real_makedirs, made = Path.mkdir, os.makedirs, []

        def mkdir(path, *a, **kw):
            made.append(Path(path).resolve())
            return real_mkdir(path, *a, **kw)

        def makedirs(path, *a, **kw):
            made.append(Path(path).resolve())
            return real_makedirs(path, *a, **kw)
        with mock.patch.object(self, "config", config), mock.patch.object(Path, "mkdir", mkdir), mock.patch.object(os, "makedirs", makedirs):
            p, out, starts = self.counting_starts("--n", "math=1,know=1", "--previous", sys.executable, out="run-unnamed",
                                                  version_lines=("lesto 0.21.0 (base mlx-serve 26.10.3)",))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("refused: the version '0.21.0' carries no commit sha", p.stdout)
        self.assertEqual(starts, [])
        self.assertEqual([m for m in made if m == unnamed or unnamed in m.parents], [])  # the run folder was never made

    def test_a_missing_or_sha_less_lesto_version_line_refuses_the_run(self):
        for i, lines in enumerate((("[mem] MLX buffer-pool cap 1024 MB (was 0 MB)", "mlx-c 0123456789abcdef0123456789abcdef01234567"),
                                   ("lesto 0.29.0 (base mlx-serve 26.10.3)", "mlx-c 0123456789abcdef0123456789abcdef01234567"))):
            p, out, starts = self.counting_starts("--n", "math=1,know=1", "--lesto", sys.executable, version_lines=lines, out=f"run{i}")
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("refused: ", p.stdout)
            self.assertFalse(out.exists())  # refused before the folder is made
            self.assertEqual(starts, [])  # and before any server starts

    def test_another_engines_version_is_read_by_its_rule_or_the_run_is_refused(self):
        p, out, starts = self.counting_starts("--n", "math=1,know=1")  # the fake engine: version_prefix "fake ", prints "fake 1.0.0"
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(json.loads((out / "meta.json").read_text())["engine_version"], "fake 1.0.0")
        real_config = self.config
        for i, change in enumerate(({"version_prefix": "other "}, {"version": f"{sys.executable} -c \"print('fake')\""}, {"version_prefix": None})):
            def config(*a, change=change, **kw):
                path = real_config(*a, **kw)
                data = json.loads(path.read_text())
                data["engines"]["fake"].update(change)
                data["engines"]["fake"] = {k: v for k, v in data["engines"]["fake"].items() if v is not None}
                path.write_text(json.dumps(data))
                return path
            with mock.patch.object(self, "config", config):
                p, out, starts = self.counting_starts("--n", "math=1,know=1", out=f"run{i}")
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("refused: ", p.stdout)
            self.assertFalse(out.exists())
            self.assertEqual(starts, [])

    def test_a_version_that_changes_after_the_rest_drops_the_run(self):
        """The version is read again after each part's rest, right before its server, as bench does per cell."""
        lines = ("lesto 0.29.0-c074bb80 (base mlx-serve 26.10.3)",)
        bench = quality.load_bench()
        real_enter, real_cooldown, starts, rests = bench.Server.__enter__, bench.cooldown, [], []

        def enter(server):
            starts.append(server.name)
            return real_enter(server)

        def cooldown(*args, **kw):  # the build on disk changes during the rest between the two parts, after part 1 served
            rests.append(len(starts))
            if len(rests) == 2:
                (self.dir / "version.txt").write_text("lesto 0.29.0-d5821e63 (base mlx-serve 26.10.3)\n")
            return real_cooldown(*args, **kw)
        with mock.patch.object(bench.Server, "__enter__", enter), mock.patch.object(bench, "cooldown", cooldown):
            p, out = self.run_quality("--n", "math=1,know=1", "--lesto", sys.executable, version_lines=lines)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertEqual(rests, [0, 1])  # the swap came in the second rest, once part 1's server had served
        self.assertEqual(starts, ["S0"])  # the second part's server never started
        meta = json.loads((out / "meta.json").read_text())
        self.assertIn("the version now reads 'lesto 0.29.0-d5821e63", meta["dropped"]["S0"])
        self.assertEqual(meta["lesto_sha"], "c074bb80")

    def test_a_missing_engine_binary_is_refused_before_any_server_starts(self):
        real_config = self.config

        def config(*a, **kw):
            path = real_config(*a, **kw)
            data = json.loads(path.read_text())
            data["engines"]["fake"]["command"] = "/no/such/folder/engine --port {port}"
            path.write_text(json.dumps(data))
            return path
        with mock.patch.object(self, "config", config):
            p, out, starts = self.counting_starts("--n", "math=1,know=1")
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("refused: '/no/such/folder/engine' is not an executable file", p.stdout)
        self.assertFalse(out.exists())
        self.assertEqual(starts, [])

    def test_a_server_that_fails_to_start_drops_the_run_with_exit_2(self):
        p, out = self.run_quality("--n", "math=1,know=1", flags="--no-such-flag")  # the fake server exits on the unknown flag
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("dropped: S0: S0 exited with 2 before answering", p.stdout)
        meta = json.loads((out / "meta.json").read_text())
        self.assertIn("before answering", meta["dropped"]["S0"])
        self.assertIn("finished_utc", meta)
        self.assertFalse((out / "quality-items.json").exists())

    def test_the_command_line_runs(self):
        p, out = self.run_quality("--smoke", "2", cli=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(len(json.loads((out / "quality-items.json").read_text())["items"]), 6)

    def test_n_per_part_form_runs_and_project_prints_it(self):
        p, out = self.run_quality("--smoke", "4")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        data = json.loads((out / "quality-items.json").read_text())
        self.assertTrue(data["smoke"])
        self.assertEqual(len(data["items"]), 12)
        proj = subprocess.run([sys.executable, str(SCRIPT), "project", str(out), "--sets", str(self.sets_path)], capture_output=True, text=True)
        self.assertEqual(proj.returncode, 0, proj.stdout + proj.stderr)
        line = [x for x in proj.stdout.splitlines() if x.startswith("--n ")]
        self.assertEqual(len(line), 1, proj.stdout)
        self.assertEqual(line[0], "--n math=6,know=6")
        n = line[0][len("--n "):]
        p2, out2 = self.run_quality("--n", n, out="run2")
        self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
        self.assertIn("projected minutes", proj.stdout)
        p3, _ = self.run_quality("--n", "know=3,math=3", out="run3")
        self.assertEqual(p3.returncode, 2)
        p4, _ = self.run_quality("--n", "math=7,know=3", out="run4")
        self.assertEqual(p4.returncode, 2)

    def test_project_refuses_a_full_run(self):
        p, out = self.run_quality()
        proj = subprocess.run([sys.executable, str(SCRIPT), "project", str(out), "--sets", str(self.sets_path)], capture_output=True, text=True)
        self.assertEqual(proj.returncode, 2)

    def test_sha_mismatch_refuses(self):
        quality.part_file(self.cache, "know-it", "it/b.parquet").write_bytes(b"another file")
        p, out = self.run_quality()
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("sha256", p.stdout)
        self.assertEqual(self.requests(), [])  # no server started
        self.assertFalse(out.exists())

    def test_a_changed_json_lines_file_refuses_too(self):
        quality.jsonl_path(self.cache, "math").write_text("{}\n")
        p, out = self.run_quality()
        self.assertEqual(p.returncode, 2)
        self.assertEqual(self.requests(), [])

    def test_log_must_missing_drops_the_cell(self):
        p, out = self.run_quality(log_must=["the mode is on"])
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        meta = json.loads((out / "meta.json").read_text())
        self.assertIn("mode did not run", meta["dropped"]["S0"])
        self.assertFalse((out / "quality-items.json").exists())
        ok, out_ok = self.run_quality(flags="--log-line 'the mode is on'", log_must=["the mode is on"], out="run-ok")
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

    def test_reasoning_drops_the_cell(self):
        p, out = self.run_quality(flags="--reasoning")
        self.assertEqual(p.returncode, 2)
        self.assertIn("reasoning", json.loads((out / "meta.json").read_text())["dropped"]["S0"])
        self.assertFalse((out / "quality-items.json").exists())

    def test_out_must_be_new(self):
        (self.dir / "run").mkdir()
        p, _ = self.run_quality()
        self.assertEqual(p.returncode, 2)
        self.assertEqual(self.requests(), [])


class PairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def side(self, name, correct, ids=None, smoke=False, same_text=True, meta=True):
        """correct: {part: list of bools}; every reply's sha256 is the item's id, or its id and the side's name when same_text is off.
        meta: the keys of the side's meta.json (None writes no file; True the shared ones); a value None removes that key."""
        ids = ids or {"math": [str(i) for i in range(len(correct["math"]))], "know-en": [str(100 + i) for i in range(len(correct["know-en"]))]}
        ids["know-it"] = ids["know-en"]
        items = []
        for part in quality.PARTS:
            for i, ok in zip(ids[part], correct[part]):
                items.append({"part": part, "id": i, "correct": ok, "sha256": f"{part}-{i}" + ("" if same_text else name), "completion_tokens": 10})
        folder = self.dir / name
        folder.mkdir()
        (folder / "quality-items.json").write_text(json.dumps({"run_id": name, "smoke": smoke, "items": items}))
        if meta is not None:
            keys = {"engine": "lesto-ref", "engine_command": "{lesto} serve --model {model} --port {port}", "lesto_sha": "c074bb80",
                    "prompts_sha256": "p" * 64, "tool_sha256": "t" * 64, "quality_method": 1, "sets_sha256": "s" * 64,
                    "checkpoint": "standard", "checkpoint_fingerprint": "f" * 64}
            keys.update({} if meta is True else meta)
            (folder / "meta.json").write_text(json.dumps({k: v for k, v in keys.items() if v is not None}))
        return folder

    def pair(self, cand, ref, *extra):
        return subprocess.run([sys.executable, str(SCRIPT), "pair", str(cand), str(ref), *extra], capture_output=True, text=True)

    def equal_sides(self, n_math=40, n_q=50, cand_loses=0):
        ref = {"math": [True] * n_math, "know-en": [True] * n_q, "know-it": [True] * n_q}
        cand = {k: list(v) for k, v in ref.items()}
        for i in range(cand_loses):
            cand["math"][i] = False
        return cand, ref

    def test_identical_sides_pass(self):
        cand, ref = self.equal_sides()
        p = self.pair(self.side("cand", cand), self.side("ref", ref))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("SAME QUALITY PASS", p.stdout.splitlines())
        self.assertIn("discordant items: 0", p.stdout)
        self.assertIn("identical replies: 140 of 140", p.stdout)
        self.assertIn("pooled difference +0.0000 points", p.stdout)
        for part in quality.PARTS:
            self.assertIn(f"{part}: candidate 100.0% reference 100.0%", p.stdout)

    def test_a_large_loss_fails(self):
        cand, ref = self.equal_sides(cand_loses=40)  # every math item lost: the interval is a point, so a label is given
        p = self.pair(self.side("cand", cand, same_text=False), self.side("ref", ref, same_text=False))
        self.assertEqual(p.returncode, 0, p.stdout)
        self.assertIn("SAME QUALITY FAIL", p.stdout.splitlines())
        self.assertIn("discordant items: 40 (candidate right 0, reference right 40)", p.stdout)
        self.assertIn("identical replies: 0 of 140", p.stdout)

    def test_a_wide_interval_gives_none_not_pass_or_fail(self):
        """The pooled half-width above HALF_WIDTH_LIMIT: no label (one SAME QUALITY line, NONE, exit 2), for a clean pass and a clear loss alike."""
        for loses in (3, 30):
            cand, ref = self.equal_sides(cand_loses=loses)
            p = self.pair(self.side(f"cand{loses}", cand, same_text=False), self.side(f"ref{loses}", ref, same_text=False))
            self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
            labels = [l for l in p.stdout.splitlines() if l.startswith("SAME QUALITY")]
            self.assertEqual(len(labels), 1, p.stdout)
            self.assertRegex(labels[0], r"^SAME QUALITY NONE \(pooled interval half-width [0-9.]+ points is above the limit of 1\.35")
            self.assertNotIn("PASS", p.stdout)
            self.assertNotIn("FAIL", p.stdout)
            self.assertIn("pooled difference", p.stdout)  # the numbers are still printed

    def test_the_half_width_limit_is_compared_after_rounding(self):
        self.assertFalse(quality.half_width_exceeds(1.35))
        self.assertFalse(quality.half_width_exceeds(1.35 + 3e-13))  # float noise on the limit itself
        self.assertFalse(quality.half_width_exceeds(1.3500004))  # inside the sixth decimal
        self.assertTrue(quality.half_width_exceeds(1.350001))
        self.assertTrue(quality.half_width_exceeds(1.36))
        self.assertFalse(quality.half_width_exceeds(0.0))

    def pair_with_pooled(self, lo, hi):
        cand, ref = self.equal_sides()
        args = type("A", (), {"candidate": str(self.side(f"c{lo}{hi}", cand)), "reference": str(self.side(f"r{lo}{hi}", ref)), "no_verdict": False, "across_checkpoints": False})()
        fake = lambda diffs: {**{p: (0.0, -1.0, 1.0) for p in quality.PARTS}, "pooled": (0.0, lo, hi)}
        buf = io.StringIO()
        with mock.patch.object(quality, "bootstrap", fake), contextlib.redirect_stdout(buf):
            code = quality.pair_command(args)
        return code, buf.getvalue()

    def test_a_half_width_at_the_limit_still_gets_a_label_and_just_above_gets_none(self):
        code, out = self.pair_with_pooled(-1.35, 1.35)
        self.assertEqual((code, "SAME QUALITY PASS" in out.splitlines()), (0, True), out)
        code, out = self.pair_with_pooled(-1.35, 1.35 + 4e-13)  # (hi - lo) / 2 is a hair above 1.35 in floats
        self.assertEqual((code, "SAME QUALITY PASS" in out.splitlines()), (0, True), out)
        code, out = self.pair_with_pooled(-1.36, 1.36)
        self.assertEqual(code, 2, out)
        self.assertIn("SAME QUALITY NONE", out)

    def test_a_negative_rest_is_refused(self):
        base = ["run", "--cell", "S0", "--engine", "e", "--checkpoint", "standard", "--cache", "c", "--out", "o"]
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
            quality.build_parser().parse_args(base + ["--rest", "-5"])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(quality.build_parser().parse_args(base + ["--rest", "0"]).rest, 0)

    def test_a_rest_above_the_bound_is_refused(self):
        base = ["run", "--cell", "S0", "--engine", "e", "--checkpoint", "standard", "--cache", "c", "--out", "o"]
        for bad in ("3601", "99999999999999999999"):
            with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
                quality.build_parser().parse_args(base + ["--rest", bad])
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(quality.build_parser().parse_args(base + ["--rest", "3600"]).rest, 3600)

    def test_a_refused_side_prints_the_label_line(self):
        cand, ref = self.equal_sides()
        smoke = self.side("smoke", cand, smoke=True)
        p = self.pair(smoke, self.side("ref", ref))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertRegex(p.stdout.strip(), r"^SAME QUALITY NONE \(.+\)$")
        q = self.pair(self.side("smoke2", cand, smoke=True), self.side("ref2", ref), "--no-verdict")
        self.assertEqual(q.returncode, 2, q.stdout)
        self.assertRegex(q.stdout.strip(), r"^NOT PAIRED \(.+\)$")

    def test_the_half_width_message_shows_the_value_the_comparison_used(self):
        self.assertEqual(quality.format_half(1.3500004), "1.35")  # rounds to the limit's own text; the comparison says above it only past 6 places
        self.assertEqual(quality.format_half(1.3500009), "1.350001")
        self.assertEqual(quality.format_half(2.0), "2")
        self.assertTrue(quality.half_width_exceeds(1.3500009))
        self.assertFalse(quality.half_width_exceeds(1.3500004))

    def test_two_checkpoints_are_not_paired_unless_asked(self):
        cand, ref = self.equal_sides()
        c = self.side("c-lesto", cand, meta={"checkpoint": "lesto", "checkpoint_fingerprint": "l" * 64})
        r = self.side("r-std", ref)
        p = self.pair(c, r)
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertRegex(p.stdout.strip(), r"^SAME QUALITY NONE \(the runs served different checkpoints")
        q = self.pair(c, r, "--across-checkpoints")  # the checkpoint line: asked for by name
        self.assertEqual(q.returncode, 0, q.stdout)
        same = self.pair(self.side("c2", cand), self.side("r2", ref), "--across-checkpoints")  # asked for, but both runs served one checkpoint
        self.assertEqual(same.returncode, 2, same.stdout)
        self.assertIn("pairs two different checkpoints", same.stdout)

    def test_one_checkpoint_name_with_two_fingerprints_is_not_paired(self):
        cand, ref = self.equal_sides()
        p = self.pair(self.side("c", cand, meta={"checkpoint_fingerprint": "g" * 64}), self.side("r", ref))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("another fingerprint", p.stdout)

    def test_a_side_without_a_checkpoint_record_is_refused(self):
        cand, ref = self.equal_sides()
        for key in ("checkpoint", "checkpoint_fingerprint"):
            p = self.pair(self.side(f"c-{key}", cand, meta={key: None}), self.side(f"r-{key}", ref))
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn(f"candidate's meta.json has no {key}", p.stdout)

    def test_no_verdict_ignores_the_half_width(self):
        cand, ref = self.equal_sides(cand_loses=3)
        p = self.pair(self.side("cand", cand), self.side("ref", ref), "--no-verdict")
        self.assertEqual(p.returncode, 0, p.stdout)

    def test_different_prompts_or_sets_refuse(self):
        cand, ref = self.equal_sides()
        for key in ("prompts_sha256", "sets_sha256"):
            p = self.pair(self.side(f"c-{key}", cand, meta={key: "x" * 64}), self.side(f"r-{key}", ref))
            self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
            self.assertEqual(p.stdout.strip(), f"SAME QUALITY NONE ({key} differs: candidate {'x' * 12}, reference {key[0] * 12})")
            q = self.pair(self.side(f"c2-{key}", cand, meta={key: "x" * 64}), self.side(f"r2-{key}", ref), "--no-verdict")
            self.assertEqual(q.returncode, 2, q.stdout)
            self.assertTrue(q.stdout.startswith("NOT PAIRED ("), q.stdout)
            self.assertNotIn("SAME QUALITY", q.stdout)

    def test_quality_method_not_tool_version(self):
        cand, ref = self.equal_sides()
        current = self.side("current", cand)
        other = self.side("other", ref, meta={"tool_sha256": "a" * 64})
        self.assertIn("SAME QUALITY PASS", self.pair(current, other).stdout)
        for i, method in enumerate((True, 1.0, "1", 2)):
            different = self.side(f"method{i}", ref, meta={"quality_method": method})
            for extra in ([], ["--no-verdict"]):
                result = self.pair(current, different, *extra)
                self.assertEqual(result.returncode, 2)
                self.assertIn("quality_method", result.stdout)

    def test_only_the_two_known_legacy_tools_are_method_one(self):
        cand, ref = self.equal_sides()
        current = self.side("current", cand)
        for i, digest in enumerate(("08f206040b052a3bab24a378ec940ddb47ec1fed6ccd3aa04a76630ff9a54e50",
                                    "000618b29f4e088eeddb7ce925642b7befc0a3412026379220b4ca78ee851d6c")):
            legacy = self.side(f"legacy{i}", ref, meta={"quality_method": None, "tool_sha256": digest})
            self.assertIsNone(quality.same_method_problem(current, legacy))
            self.assertIsNone(quality.same_method_problem(legacy, current))
            explicit = self.side(f"explicit{i}", ref, meta={"quality_method": False, "tool_sha256": digest})
            self.assertIsNotNone(quality.same_method_problem(current, explicit))
            unknown = self.side(f"unknown{i}", ref, meta={"quality_method": None, "tool_sha256": digest[:-1] + "a"})
            self.assertIsNotNone(quality.same_method_problem(current, unknown))
            self.assertIsNotNone(quality.same_method_problem(unknown, unknown))

    def test_a_side_without_the_keys_or_without_meta_refuses(self):
        cand, ref = self.equal_sides()
        for i, (cmeta, rmeta, why) in enumerate((({"prompts_sha256": None}, True, "candidate's meta.json has no prompts_sha256"),
                                                  ({"sets_sha256": None}, True, "candidate's meta.json has no sets_sha256"),
                                                  (True, {"tool_sha256": None}, "reference's meta.json has no tool_sha256"),
                                                  (None, True, "meta.json"))):
            p = self.pair(self.side(f"cm{i}", cand, meta=cmeta), self.side(f"rm{i}", ref, meta=rmeta))
            self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
            self.assertRegex(p.stdout, r"^SAME QUALITY NONE \(.*" + re.escape(why))
            self.assertNotIn("PASS", p.stdout)

    def test_different_id_lists_give_none(self):
        cand, ref = self.equal_sides()
        other = {"math": [str(i + 5) for i in range(40)], "know-en": [str(100 + i) for i in range(50)]}
        p = self.pair(self.side("cand", cand, ids=other), self.side("ref", ref))
        self.assertEqual(p.returncode, 2)
        self.assertRegex(p.stdout, r"^SAME QUALITY NONE \(.*math.*\)$")
        short = {"math": [str(i) for i in range(39)], "know-en": [str(100 + i) for i in range(50)]}
        cand2, _ = self.equal_sides(n_math=39)
        p = self.pair(self.side("cand2", cand2, ids=short), self.side("ref2", ref))
        self.assertRegex(p.stdout, r"SAME QUALITY NONE")

    def test_pair_no_verdict_prints_no_label(self):
        cand, ref = self.equal_sides(cand_loses=3)
        p = self.pair(self.side("cand", cand), self.side("ref", ref), "--no-verdict")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertNotIn("SAME QUALITY", p.stdout)
        self.assertNotIn("PASS", p.stdout)
        self.assertNotIn("FAIL", p.stdout)
        self.assertRegex(p.stdout, r"math: candidate 92\.5000% \[[0-9]+\.[0-9]{4}, [0-9]+\.[0-9]{4}\], reference 100\.0000% \[100\.0000, 100\.0000\]")
        self.assertIn("pooled difference", p.stdout)
        self.assertRegex(p.stdout, r"math difference -7\.5000 points, 95% interval \[-[0-9]+\.[0-9]{4}, ")

    def test_a_reference_that_ran_the_reference_engine_pairs(self):
        cand, ref = self.equal_sides()
        p = self.pair(self.side("c", cand, meta={"engine": "lesto-opt-topk"}), self.side("r", ref))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("SAME QUALITY PASS", p.stdout.splitlines())

    def test_a_reference_that_ran_another_engine_is_refused(self):
        cand, ref = self.equal_sides()
        for i, extra in enumerate(((), ("--no-verdict",))):
            p = self.pair(self.side(f"c{i}", cand, meta={"engine": "lesto-opt-topk"}), self.side(f"r{i}", ref, meta={"engine": "lesto-opt-topk"}), *extra)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertEqual(p.stdout.strip(), f"{'NOT PAIRED' if extra else 'SAME QUALITY NONE'} (the reference ran the engine 'lesto-opt-topk', not the reference engine lesto-ref)")
        p = self.pair(self.side("c-none", cand), self.side("r-none", ref, meta={"engine": None}))
        self.assertEqual(p.returncode, 2, p.stdout)
        self.assertIn("the reference's meta.json has no engine", p.stdout)
        self.assertNotIn("PASS", p.stdout)

    def test_a_candidate_that_is_not_a_named_lesto_build_gets_no_label(self):
        cand, ref = self.equal_sides()
        cases = ({"engine": "mlx-lm", "engine_command": "mlx_lm.server --model {model} --port {port}", "lesto_sha": None},  # another engine
                 {"engine": "lesto-previous", "engine_command": "{previous} serve --model {model}", "lesto_sha": "c074bb80"},  # a named previous release: not the build under test
                 {"engine": "lesto", "lesto_sha": None},  # a Lesto command with no named commit
                 {"engine": "mlx-lm", "engine_command": None})  # no command recorded
        for i, meta in enumerate(cases):
            c, r = self.side(f"c{i}", cand, meta=meta), self.side(f"r{i}", ref)
            p = self.pair(c, r)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertEqual(p.stdout, f"SAME QUALITY NONE (the candidate ran the engine '{meta['engine']}', not the Lesto build under test with a named commit: "
                                       "another engine is paired with --no-verdict)\n")
            p = self.pair(c, r, "--no-verdict")  # the same pair, unlabelled, is allowed
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertFalse([l for l in p.stdout.splitlines() if l.startswith("SAME QUALITY")], p.stdout)
            self.assertIn("pooled difference +0.0000 points", p.stdout)
        p = self.pair(self.side("c-lesto", cand, meta={"engine": "lesto"}), self.side("r-lesto", ref))  # the default meta: {lesto} with a sha
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("SAME QUALITY PASS", p.stdout.splitlines())

    def test_a_folder_name_with_a_control_character_is_refused_and_not_printed(self):
        cand, ref = self.equal_sides()
        for i, bad in enumerate(("x\nSAME QUALITY PASS", "x\rSAME QUALITY PASS", "x\x1b[2Ky", "x SAME QUALITY PASS")):
            for side_is_ref in (False, True):
                c = self.side(f"c{i}{side_is_ref}" + ("" if side_is_ref else bad), cand)
                r = self.side(f"r{i}{side_is_ref}" + (bad if side_is_ref else ""), ref)
                p = self.pair(c, r)
                self.assertEqual(p.returncode, 2, repr(p.stdout))
                self.assertEqual(p.stdout, "SAME QUALITY NONE (a run folder path holds a control character or a line break; rename the folder)\n")
                self.assertEqual(p.stderr, "")

    def test_a_folder_name_with_spaces_and_accents_pairs_and_is_printed(self):
        cand, ref = self.equal_sides()
        p = self.pair(self.side("run è 1", cand), self.side("rif à 2", ref))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("Quality pair: candidate run è 1 against reference rif à 2", p.stdout)
        self.assertIn("SAME QUALITY PASS", p.stdout.splitlines())

    PART_LOS = {"math": -1.25, "know-en": -2.5, "know-it": -3.75}  # distinct, each clear of the -4.0 part margin

    def pair_with_bounds(self, pooled_lo, part_los=None):
        """pair's printed report and exit status with the bootstrap stubbed: pooled lower bound pooled_lo, each part's lower bound
        from part_los (PART_LOS by default)."""
        los = dict(self.PART_LOS, **(part_los or {}))
        cand, ref = self.equal_sides()
        tag = f"{pooled_lo}{sorted(los.items())}"
        args = type("A", (), {"candidate": str(self.side(f"c{tag}", cand)), "reference": str(self.side(f"r{tag}", ref)), "no_verdict": False, "across_checkpoints": False})()
        fake = lambda diffs: {**{p: (0.0, los[p], 1.0) for p in quality.PARTS}, "pooled": (0.0, pooled_lo, 0.5)}  # half-width at most 1.25: a label is given
        buf = io.StringIO()
        with mock.patch.object(quality, "bootstrap", fake), contextlib.redirect_stdout(buf):
            code = quality.pair_command(args)
        return code, buf.getvalue()

    def test_a_pooled_bound_that_prints_above_the_margin_passes(self):
        for lo, shown in ((-1.9989, "-1.9989"), (-1.99994, "-1.9999")):
            code, out = self.pair_with_bounds(lo)
            self.assertEqual(code, 0, out)
            self.assertIn(f"pooled difference +0.0000 points, 95% interval [{shown}, +0.5000]", out)
            self.assertIn("SAME QUALITY PASS", out.splitlines())

    def test_a_pooled_bound_that_prints_at_the_margin_fails(self):
        for lo in (-1.99996, -2.0, -2.00004):
            code, out = self.pair_with_bounds(lo)
            self.assertEqual(code, 0, out)
            self.assertIn("pooled difference +0.0000 points, 95% interval [-2.0000, +0.5000]", out)
            self.assertIn("SAME QUALITY FAIL", out.splitlines())
            self.assertNotIn("PASS", out)

    def test_each_part_bound_is_decided_as_printed_on_its_own(self):
        """One part at a time moves to the -4.0 margin while the other two keep their distinct bounds: each part alone decides."""
        for part in quality.PARTS:
            code, out = self.pair_with_bounds(-1.0, {part: -3.99994})
            self.assertEqual(code, 0, out)
            self.assertIn(f"{part} difference +0.0000 points, 95% interval [-3.9999, +1.0000]", out)
            for other in quality.PARTS:
                if other != part:
                    self.assertIn(f"{other} difference +0.0000 points, 95% interval [{self.PART_LOS[other]:+.4f}, +1.0000]", out)
            self.assertIn("SAME QUALITY PASS", out.splitlines())
            code, out = self.pair_with_bounds(-1.0, {part: -3.99996})
            self.assertEqual(code, 0, out)
            self.assertIn(f"{part} difference +0.0000 points, 95% interval [-4.0000, +1.0000]", out)
            self.assertIn("SAME QUALITY FAIL", out.splitlines())
            self.assertNotIn("PASS", out)

    def test_across_checkpoints_refuses_two_names_with_one_fingerprint(self):
        cand, ref = self.equal_sides()
        c = self.side("c-alias", cand, meta={"checkpoint": "lesto"})  # the reference's fingerprint under another name
        for i, extra in enumerate((("--across-checkpoints",), ("--across-checkpoints", "--no-verdict"))):
            p = self.pair(c, self.side(f"r-alias{i}", ref), *extra)
            self.assertEqual(p.returncode, 2, p.stdout)
            self.assertIn("have the same fingerprint", p.stdout)
            self.assertNotIn("PASS", p.stdout)

    def test_across_checkpoints_pairs_two_names_with_two_fingerprints(self):
        cand, ref = self.equal_sides()
        c = self.side("c-other", cand, meta={"checkpoint": "lesto", "checkpoint_fingerprint": "l" * 64})
        p = self.pair(c, self.side("r-other", ref), "--across-checkpoints")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("SAME QUALITY PASS", p.stdout.splitlines())

    def test_a_smoke_is_not_a_result(self):
        cand, ref = self.equal_sides()
        p = self.pair(self.side("cand", cand, smoke=True), self.side("ref", ref))
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("SAME QUALITY PASS", p.stdout)


if __name__ == "__main__":
    unittest.main()
