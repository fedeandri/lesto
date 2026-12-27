"""The LiteRT-LM field engines: their bench-config.json entries, the server environment's "~/" expansion and the homes script
(docs/benchmark.md, Other engines)."""
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = load("bench", ROOT / "scripts" / "bench.py")
homes = load("litert_homes", ROOT / "scripts" / "litert_homes.py")
LITERT = ("litert-unified-mtp-off", "litert-unified-mtp-adaptive", "litert-gpu", "litert-gpu-mtp-adaptive")


class ConfigEntries(unittest.TestCase):
    def setUp(self):
        self.engines = json.loads((ROOT / "scripts" / "bench-config.json").read_text())["engines"]

    def test_each_engine_has_one_package_rule_its_own_home_and_thinking_off(self):
        for name in LITERT:
            spec = self.engines[name]
            rule = bench.version_rule(spec)
            self.assertEqual((rule[0], rule[2]), ("package", "litert-lm"), name)
            self.assertEqual(spec["env"], {"LITERT_LM_DIR": f"~/engines-pub/litertlm-0.21.0/homes/{name}", "PYTHONUNBUFFERED": "1"})  # bench.py reads log_must after a TERM, which skips a buffered flush
            self.assertEqual(spec["thinking_off"], {"reasoning_effort": "none"})
            self.assertNotIn("{lesto}", spec["command"])
            kind, mtp = homes.HOMES[name]
            self.assertEqual(spec["log_must"], [f"Using speculative_decoding from config for model '{homes.MODEL_IDS[kind]}': {mtp}"])
            self.assertEqual(bench.fill_argv(spec["command"], {"port": 8090})[1:], ["serve", "--host", "127.0.0.1", "--port", "8090"])

    def test_the_homes_script_makes_exactly_the_configured_homes(self):
        self.assertEqual(set(homes.HOMES), set(LITERT))


class ServerEnv(unittest.TestCase):
    def test_a_leading_tilde_is_expanded_and_other_values_kept(self):
        with mock.patch.dict(os.environ, {"HOME": "/h"}, clear=False):
            env = bench.server_env({"env": {"A": "~/x/y", "B": "a~/b", "C": "~", "D": "plain"}})
        self.assertEqual((env["A"], env["B"], env["C"], env["D"]), ("/h/x/y", "a~/b", "~", "plain"))
        self.assertEqual(env["HOME"], "/h")


class Homes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.unified, self.gpu = self.d / "u.litertlm", self.d / "g.litertlm"
        self.unified.write_bytes(b"U")
        self.gpu.write_bytes(b"G")
        self.engine = self.d / "engine"

    def tearDown(self):
        self.tmp.cleanup()

    def run_main(self):
        return homes.main(["--engine-dir", str(self.engine), "--unified", str(self.unified), "--gpu", str(self.gpu)])

    def test_homes_hold_one_hard_linked_model_and_their_mtp_mode(self):
        self.assertEqual(self.run_main(), 0)
        for name, (kind, mtp) in homes.HOMES.items():
            model = self.engine / "homes" / name / "models" / homes.MODEL_IDS[kind] / "model.litertlm"
            self.assertTrue(os.path.samefile(model, self.unified if kind == "unified" else self.gpu), name)
            cfg = json.loads((self.engine / "homes" / name / "config.json").read_text())
            self.assertEqual(cfg, {"default": {"backend": "gpu", "speculative_decoding": mtp, "thinking": False,
                                               "max_num_tokens": homes.MAX_NUM_TOKENS}})
        self.assertEqual(self.run_main(), 0)  # a second run finds every home in place

    def test_a_home_holding_something_else_is_refused_and_kept(self):
        model_dir = self.engine / "homes" / "litert-gpu" / "models" / homes.MODEL_IDS["gpu"]
        model_dir.mkdir(parents=True)
        (model_dir / "model.litertlm").write_bytes(b"other")
        self.assertEqual(self.run_main(), 2)
        self.assertEqual((model_dir / "model.litertlm").read_bytes(), b"other")

    def test_a_second_model_in_a_home_is_refused(self):
        self.assertEqual(self.run_main(), 0)
        (self.engine / "homes" / "litert-gpu" / "models" / "extra").mkdir()
        self.assertEqual(self.run_main(), 2)

    def test_a_missing_input_file_is_refused(self):
        self.gpu.unlink()
        self.assertEqual(self.run_main(), 2)
        self.assertFalse(self.engine.exists())


if __name__ == "__main__":
    unittest.main()
