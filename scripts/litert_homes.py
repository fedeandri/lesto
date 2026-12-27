#!/usr/bin/env python3
"""Set up the LiteRT-LM homes that scripts/bench-config.json's litert-* engines serve from (docs/benchmark.md, Other engines).

LiteRT-LM's server lists and serves the models of one home folder (the LITERT_LM_DIR environment variable): `models/<id>/
model.litertlm` and the home's `config.json`, whose "default" block sets the backend, the speculative decoding (MTP) mode and
thinking. bench.py reads a server's one model from `/v1/models`, so each engine gets a home of its own holding one model:

    litert-unified-mtp-off       the unified file (gemma-4-26B-A4B-it.litertlm), MTP off
    litert-unified-mtp-adaptive  the unified file, MTP adaptive
    litert-gpu                   the GPU-specific file (gemma-4-26B-A4B-it-gpu.litertlm), MTP off
    litert-gpu-mtp-adaptive      the GPU-specific file, MTP adaptive

Each model is a hard link to the downloaded file (the same volume is required: no copy is made), as `litert-lm import` does.

    python3 scripts/litert_homes.py --engine-dir ~/engines-pub/litertlm-0.21.0 \
        --unified <path>/gemma-4-26B-A4B-it.litertlm --gpu <path>/gemma-4-26B-A4B-it-gpu.litertlm

Exit 0 when every home is in place, 2 when an input is missing or a home already holds something else (nothing is replaced).
"""
import argparse
import json
import os
import sys

MODEL_IDS = {"unified": "gemma-4-26b-a4b-unified", "gpu": "gemma-4-26b-a4b-gpu"}  # the id names the file, so the log line proves it
MAX_NUM_TOKENS = 32768  # the KV size: a general-80 16k conversation's three turns with their replies fit
HOMES = {
    "litert-unified-mtp-off": ("unified", "off"),
    "litert-unified-mtp-adaptive": ("unified", "adaptive"),
    "litert-gpu": ("gpu", "off"),
    "litert-gpu-mtp-adaptive": ("gpu", "adaptive"),
}


def home_config(mtp):
    """A home's config.json: GPU backend, the MTP mode, thinking off (bench.py also sends reasoning_effort "none")."""
    return {"default": {"backend": "gpu", "speculative_decoding": mtp, "thinking": False, "max_num_tokens": MAX_NUM_TOKENS}}


def set_up(engine_dir, files):
    """Make every home under engine_dir/homes; returns a list of problems (empty when all are in place)."""
    problems = []
    for name, (kind, mtp) in HOMES.items():
        src = files[kind]
        model_dir = os.path.join(engine_dir, "homes", name, "models", MODEL_IDS[kind])
        model = os.path.join(model_dir, "model.litertlm")
        config = os.path.join(engine_dir, "homes", name, "config.json")
        want = json.dumps(home_config(mtp), indent=2) + "\n"
        os.makedirs(model_dir, exist_ok=True)
        if os.path.lexists(model):
            if not os.path.samefile(model, src):
                problems.append(f"{model} exists and is not a link to {src}")
        else:
            try:
                os.link(src, model)
            except OSError as e:
                problems.append(f"cannot hard-link {src} to {model}: {e}")
        if os.path.lexists(config):
            with open(config, encoding="utf-8") as f:
                if f.read() != want:
                    problems.append(f"{config} exists with other content")
        else:
            with open(config, "w", encoding="utf-8") as f:
                f.write(want)
        others = sorted(set(os.listdir(os.path.join(engine_dir, "homes", name, "models"))) - {MODEL_IDS[kind]})
        if others:
            problems.append(f"{name} serves more than one model: {', '.join(others)}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine-dir", required=True, help="the LiteRT-LM install folder; homes go in its homes/ folder")
    ap.add_argument("--unified", required=True, help="gemma-4-26B-A4B-it.litertlm")
    ap.add_argument("--gpu", required=True, help="gemma-4-26B-A4B-it-gpu.litertlm")
    a = ap.parse_args(argv)
    files = {"unified": os.path.expanduser(a.unified), "gpu": os.path.expanduser(a.gpu)}
    for kind, path in files.items():
        if not os.path.isfile(path):
            print(f"litert_homes: no {kind} file at {path}", file=sys.stderr)
            return 2
    problems = set_up(os.path.expanduser(a.engine_dir), files)
    for p in problems:
        print(f"litert_homes: {p}", file=sys.stderr)
    if problems:
        return 2
    for name in HOMES:
        print(f"{name}: ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
