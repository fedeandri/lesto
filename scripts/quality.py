#!/usr/bin/env python3
"""Lesto's quality suite for the Same quality label (docs/benchmark.md). Standard library only.

    scripts/quality.py fetch --dir <cache> --converter <a python that has pyarrow>     download, convert, record or check the hashes
    scripts/quality.py fetch --check --dir <cache> --converter <python with pyarrow>   the same, but only check against the pinned hashes
    scripts/quality.py run --cell S0 --engine lesto-ref --checkpoint standard --lesto <bin> --cache <cache> --out <new folder> --smoke 20
    scripts/quality.py project <smoke folder>                                          the projected minutes and the --n string
    scripts/quality.py run ... --n math=<a>,know=<b>
    scripts/quality.py pair <candidate folder> <reference folder> [--no-verdict] [--across-checkpoints]

Three parts: math (GSM8K-Platinum, English), know-en and know-it (MMLU-ProX-Lite, the same questions in English and Italian).
The datasets are downloaded at pinned revisions, never redistributed; quality-sets.json pins each file's sha256, the sha256 of the
JSON lines it is converted to, and the ordered item id lists. Each item is one greedy request with one user turn, thinking off,
and its last non-empty line is parsed by the fixed form in MATH_ANSWER and KNOW_ANSWER.

Exit 0: measured (pair: PASS and FAIL both). Exit 2: could not measure or compare (a hash differs, a server did not start, a reply
could not be taken, the id lists differ); what could not be measured is never scored.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import signal
import subprocess
import sys
import unicodedata
import urllib.request
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
SETS_PATH = HERE / "quality-sets.json"
QUALITY_METHOD = 1  # raise for any change that could alter a prompt, an item, a request or a score
LEGACY_METHODS = {
    "08f206040b052a3bab24a378ec940ddb47ec1fed6ccd3aa04a76630ff9a54e50": 1,
    "000618b29f4e088eeddb7ce925642b7befc0a3412026379220b4ca78ee851d6c": 1,
}
SEED = 20261212
PARTS = ("math", "know-en", "know-it")
KNOW_PARTS = ("know-en", "know-it")
MAX_TOKENS = {"math": 512, "know-en": 256, "know-it": 256}
RESAMPLES = 10000
POOLED_MARGIN, PART_MARGIN = -2.0, -4.0  # a lower bound must be above these, in percentage points
HALF_WIDTH_LIMIT = 1.35  # a pooled interval wider than this (half-width, points) gives no label (docs/benchmark.md, The quality suite)
POINT_DECIMALS = 4  # pair prints differences and bounds to this many places, and decides the margin on the printed value
REFERENCE_ENGINE = "lesto-ref"  # the engine the reference side of a pair must have run (docs/benchmark.md, The reference cell)
RUN_CAP_MIN, SERVER_START_MIN = 60.0, 1.5
MATH_ANSWER = r"^Answer: (-?([0-9]{1,3}(,[0-9]{3})+|[0-9]+)(\.[0-9]+)?)$"
KNOW_ANSWER = r"^Answer: ([A-J])$"
USER_AGENT = "lesto-quality/1"

# The prompts are frozen at the commit that adds them: a change voids every stored suite result. The final line is read by
# the parser above, so each prompt describes that line's form and shows no worked answer.
MATH_PROMPT = ("Solve the math problem below. Work through it in a few short lines of reasoning. Then finish with one last line "
               "of the form `Answer: <number>`, where <number> is the final numeric value alone: an optional minus sign, digits, "
               "an optional decimal part, and commas only as thousands separators; the line holds no unit, currency sign or other "
               "word. Write nothing after that line.\n\nProblem:\n")
KNOW_PROMPT = ("Answer the multiple-choice question below. Reason through it in a few short lines. Then finish with one last line "
               "of the form `Answer: <letter>`, where <letter> is the single capital letter of the best option from the lettered "
               "list, and the line holds nothing else. Write nothing after that line.\n\nQuestion:\n")
KNOW_OPTIONS = "\n\nOptions:\n"
LETTERS = "ABCDEFGHIJ"


class CouldNotMeasure(Exception):
    pass


_bench = []


def load_bench():
    """scripts/bench.py as a module (its Server, closed_env, cooldown and machine records), loaded the way tests/test_bench.py does."""
    if not _bench:
        spec = importlib.util.spec_from_file_location("bench", HERE / "bench.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _bench.append(module)
    return _bench[0]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_sets(path=None):
    return json.loads(Path(path or SETS_PATH).read_text())


# ---- the answer lines -------------------------------------------------------------------------------------------------------

def last_line(reply):
    """The reply's last non-empty line with trailing spaces, tabs and carriage returns removed, or None."""
    for line in reversed(reply.split("\n")):
        line = line.rstrip(" \t\r")
        if line:
            return line
    return None


def parse_math(reply) -> Optional[Decimal]:
    """The number on the reply's last non-empty line when it is exactly the answer line, else None."""
    line = last_line(reply)
    m = re.fullmatch(MATH_ANSWER, line) if line is not None else None
    return Decimal(m.group(1).replace(",", "")) if m else None


def parse_know(reply) -> Optional[str]:
    line = last_line(reply)
    m = re.fullmatch(KNOW_ANSWER, line) if line is not None else None
    return m.group(1) if m else None


def score_math(reply, gold):
    value = parse_math(reply)
    return value is not None and value == Decimal(str(gold))


def score_know(reply, gold):
    return parse_know(reply) == gold


def build_prompt(part, item):
    if part == "math":
        return MATH_PROMPT + item["question"]
    options = "\n".join(f"{LETTERS[i]}. {text}" for i, text in enumerate(item["options"]))
    return KNOW_PROMPT + item["question"] + KNOW_OPTIONS + options


def score_item(part, item, reply):
    return score_math(reply, item["answer"]) if part == "math" else score_know(reply, item["answer"])


# ---- the interval and the label -----------------------------------------------------------------------------------------------

def bootstrap(lists, resamples=RESAMPLES, seed=SEED):
    """Paired percentile interval over three per-item lists {"math", "know-en", "know-it"} (a difference of correctness, or a
    side's own 0/1 correctness). Math items are resampled by themselves; a knowledge question is one draw that takes its English
    and its Italian item together. Each resample draws the math indices, then the question indices, with random.Random(seed)
    .choices; the interval is the 250th and 9,750th smallest of 10,000 (2.5 and 97.5 percent). Returns {name: (point, lo, hi)}
    in percent for each part and for "pooled" (every item weighted equally)."""
    m, en, it = lists["math"], lists["know-en"], lists["know-it"]
    if len(en) != len(it):
        raise ValueError("know-en and know-it differ in length")
    n_m, n_q = len(m), len(en)
    total = n_m + 2 * n_q
    rng = random.Random(seed)
    draws = {name: [] for name in ("math", "know-en", "know-it", "pooled")}
    rm, rq = range(n_m), range(n_q)
    for _ in range(resamples):
        im, iq = rng.choices(rm, k=n_m), rng.choices(rq, k=n_q)
        sm, se, si = sum(m[i] for i in im), sum(en[i] for i in iq), sum(it[i] for i in iq)
        draws["math"].append(100.0 * sm / n_m)
        draws["know-en"].append(100.0 * se / n_q)
        draws["know-it"].append(100.0 * si / n_q)
        draws["pooled"].append(100.0 * (sm + se + si) / total)
    point = {"math": 100.0 * sum(m) / n_m, "know-en": 100.0 * sum(en) / n_q, "know-it": 100.0 * sum(it) / n_q,
             "pooled": 100.0 * (sum(m) + sum(en) + sum(it)) / total}
    lo_i, hi_i = resamples * 25 // 1000 - 1, resamples * 975 // 1000 - 1
    out = {}
    for name, values in draws.items():
        values.sort()
        out[name] = (point[name], values[lo_i], values[hi_i])
    return out


def points(value):
    """A difference or a bound as pair prints it: signed, POINT_DECIMALS places."""
    return f"{value:+.{POINT_DECIMALS}f}"


def margin_passes(pooled_lo, part_los):
    """The margin rule (docs/benchmark.md, The quality suite): the pooled lower bound above -2.0 points and every part's lower
    bound above -4.0. Each bound is decided as pair prints it (points()), so a PASS never sits beside a printed bound at the
    margin."""
    shown = lambda v: float(points(v))
    return shown(pooled_lo) > POOLED_MARGIN and all(shown(lo) > PART_MARGIN for lo in part_los)


# ---- the run time cut ---------------------------------------------------------------------------------------------------------

def parse_n(text):
    """'math=<a>,know=<b>' exactly, both positive whole numbers; returns (a, b)."""
    m = re.fullmatch(r"math=([1-9][0-9]*),know=([1-9][0-9]*)", text or "")
    if not m:
        raise ValueError(f"--n is '{text}': the form is math=<a>,know=<b>")
    return int(m.group(1)), int(m.group(2))


def projection(timing, counts):
    """(projected minutes, n math, n knowledge) from a smoke's mean seconds an item per part. Over the cap, each count is cut
    by (60 - 1.5) / (projected - 1.5), rounded down, the two knowledge parts sharing one n (docs/benchmark.md, The quality suite)."""
    seconds = sum(counts[p] * timing[p]["mean_s"] for p in PARTS)
    projected = SERVER_START_MIN + seconds / 60.0
    if projected <= RUN_CAP_MIN:
        return projected, counts["math"], counts["know"]
    f = (RUN_CAP_MIN - SERVER_START_MIN) / (projected - SERVER_START_MIN)
    return projected, max(1, int(counts["math"] * f)), max(1, int(counts["know"] * f))


# ---- the datasets ---------------------------------------------------------------------------------------------------------------

def seed_order(ids, seed=SEED):
    """The seeded order of a part's item ids: the ids sorted as numbers, then shuffled by random.Random(seed)."""
    order = sorted(ids, key=int)
    random.Random(seed).shuffle(order)
    return order


def dump_line(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def read_parquet_rows(path):
    """The rows of a parquet file as dicts. The only function that needs pyarrow, so only the converter python runs it."""
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def convert_rows(part, rows_per_file):
    """The JSON-lines records of a part from its parquet files' rows, in file order. Math: the answer is the number after ####
    with commas removed; knowledge: the options that are not null, the answer letter, checked against the answer index."""
    out = []
    for rows in rows_per_file:
        for row in rows:
            if part == "math":
                gold = row["answer"].rsplit("####", 1)[1].strip().replace(",", "")
                if not re.fullmatch(r"-?[0-9]+(\.[0-9]+)?", gold):
                    raise CouldNotMeasure(f"math answer '{gold}' is not a plain number")
                out.append({"id": str(len(out)), "question": row["question"], "answer": gold})
            else:
                opts = [row[f"option_{k}"] for k in range(10)]
                n = sum(1 for o in opts if o is not None)
                if any(o is None for o in opts[:n]) or not 0 <= row["answer_index"] < n or LETTERS[row["answer_index"]] != row["answer"]:
                    raise CouldNotMeasure(f"question {row['question_id']}: options or answer not in the expected form")
                out.append({"id": str(row["question_id"]), "question": row["question"], "options": opts[:n], "answer": row["answer"]})
    return out


def convert_command(args):
    """The hidden subcommand the converter python runs: parquet files in, one JSON-lines file out."""
    rows = [read_parquet_rows(p) for p in args.parquet]
    records = convert_rows(args.part, rows)
    Path(args.out).write_bytes("".join(dump_line(r) for r in records).encode("utf-8"))
    return 0


def part_file(cache, part, path):
    return Path(cache) / part / path.replace("/", "_")


def jsonl_path(cache, part):
    return Path(cache) / f"{part}.jsonl"


def check_hashes(cache, sets):
    """Every parquet file and every JSON-lines file in the cache against quality-sets.json; the first problem as text, or None."""
    for part in PARTS:
        spec = sets["parts"][part]
        for f in spec["files"]:
            p = part_file(cache, part, f["path"])
            if not p.is_file():
                return f"{p} is missing (run fetch first)"
            if f.get("sha256") is None or sha256_file(p) != f["sha256"]:
                return f"{part}: {f['path']} has sha256 {sha256_file(p)}, quality-sets.json pins {f.get('sha256')}"
        j = jsonl_path(cache, part)
        if not j.is_file():
            return f"{j} is missing (run fetch first)"
        if spec.get("jsonl_sha256") is None or sha256_file(j) != spec["jsonl_sha256"]:
            return f"{part}: {j.name} has sha256 {sha256_file(j)}, quality-sets.json pins {spec.get('jsonl_sha256')}"
    return None


def load_items(cache, part, ids):
    """The JSON-lines records of a part by id; the ids named must all exist."""
    by_id = {}
    for line in jsonl_path(cache, part).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        by_id[rec["id"]] = rec
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise CouldNotMeasure(f"{part}: item {missing[0]} is not in the converted file")
    return [by_id[i] for i in ids], by_id


def download(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = resp.read()
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    Path(dest).write_bytes(data)


def run_converter(converter, part, parquet_files, out):
    """Convert with a python that has pyarrow, in isolated mode so nothing beside the script is imported."""
    cmd = [converter, "-I", str(Path(__file__).resolve()), "_convert", "--part", part, "--out", str(out)] + [str(p) for p in parquet_files]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise CouldNotMeasure(f"the converter failed for {part} (exit {p.returncode}): {p.stderr.strip()[-400:]}")


def fetch(args):
    sets_path = Path(args.sets)
    sets = load_sets(sets_path)
    record = not args.check
    changed = False
    try:
        for part in PARTS:
            spec = sets["parts"][part]
            files = []
            was_unpinned = spec.get("jsonl_sha256") is None or any(f.get("sha256") is None for f in spec["files"]) or not spec.get("ids")
            for f in spec["files"]:
                dest = part_file(args.dir, part, f["path"])
                if not dest.is_file():
                    url = f"https://huggingface.co/datasets/{spec['dataset']}/resolve/{spec['revision']}/{f['path']}"
                    print(f"{part}: downloading {f['path']} at {spec['revision'][:8]}", flush=True)
                    download(url, dest)
                digest = sha256_file(dest)
                if f.get("sha256") is None:
                    if not record:
                        raise CouldNotMeasure(f"{part}: {f['path']} has no pinned sha256 in {sets_path.name}")
                    f["sha256"], changed = digest, True
                elif f["sha256"] != digest:
                    raise CouldNotMeasure(f"{part}: {f['path']} has sha256 {digest}, quality-sets.json pins {f['sha256']}")
                files.append(dest)
            out = jsonl_path(args.dir, part)
            run_converter(args.converter, part, files, out)
            digest = sha256_file(out)
            if spec.get("jsonl_sha256") is None:
                if not record:
                    raise CouldNotMeasure(f"{part}: no pinned JSON-lines sha256 in {sets_path.name}")
                spec["jsonl_sha256"], changed = digest, True
            elif spec["jsonl_sha256"] != digest:
                raise CouldNotMeasure(f"{part}: the converted file has sha256 {digest}, quality-sets.json pins {spec['jsonl_sha256']}")
            records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            if len(records) != spec["items_total"]:
                raise CouldNotMeasure(f"{part}: {len(records)} items, quality-sets.json says {spec['items_total']}")
            order = seed_order([r["id"] for r in records])[: spec["items_used"]]
            if not spec.get("ids"):
                if not record:
                    raise CouldNotMeasure(f"{part}: no item id list in {sets_path.name}")
                spec["ids"], changed = order, True
            elif spec["ids"] != order:
                raise CouldNotMeasure(f"{part}: the pinned id list is not the first {spec['items_used']} of the seeded order")
            print(f"{part}: {len(records)} items, {len(spec['ids'])} used, parquet and JSON lines hashes {'recorded' if was_unpinned else 'match'}", flush=True)
    except CouldNotMeasure as e:
        print(e, flush=True)
        return 2
    if sets["parts"]["know-en"]["ids"] != sets["parts"]["know-it"]["ids"]:
        print("know-en and know-it do not hold the same question ids in the same order", flush=True)
        return 2
    if changed:
        sets_path.write_text(json.dumps(sets, indent=1, ensure_ascii=False) + "\n")
        print(f"recorded the hashes and id lists in {sets_path}", flush=True)
    print("FETCH OK" if not changed else "FETCH OK (recorded)", flush=True)
    return 0


# ---- run ---------------------------------------------------------------------------------------------------------------------

def read_jsonl_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if os.path.exists(path) else []


def run_quality(args):
    bench = load_bench()
    signal.signal(signal.SIGTERM, bench.stop_on_signal)  # unwinds through Server.__exit__: no server outlives the run
    signal.signal(signal.SIGINT, bench.stop_on_signal)
    try:
        sets = load_sets(args.sets)
        counts_all = {"math": len(sets["parts"]["math"]["ids"]), "know": len(sets["parts"]["know-en"]["ids"])}
        if args.smoke and args.n:
            raise ValueError("--smoke and --n do not go together")
        if args.n:
            n_math, n_know = parse_n(args.n)
            if n_math > counts_all["math"] or n_know > counts_all["know"]:
                raise ValueError(f"--n {args.n} is above the id lists ({counts_all['math']} math, {counts_all['know']} knowledge)")
        elif args.smoke:
            n_math, n_know = min(args.smoke, counts_all["math"]), min(args.smoke, counts_all["know"])
        else:
            n_math, n_know = counts_all["math"], counts_all["know"]
        config = json.loads(Path(args.config).read_text())
        spec = (config.get("engines") or {}).get(args.engine)
        if spec is None:
            raise ValueError(f"engine '{args.engine}' is not in the config")
        checkpoint_path = os.path.abspath(os.path.expanduser((config.get("checkpoints") or {}).get(args.checkpoint, "")))
        if not os.path.isdir(checkpoint_path):
            raise ValueError(f"no checkpoint '{args.checkpoint}' at '{checkpoint_path}'")
        for key in ("lesto", "previous"):
            if "{" + key + "}" in spec["command"] and not getattr(args, key):
                raise ValueError(f"{args.engine} needs --{key}")
        drafter_path = ""
        if spec.get("drafter"):
            named = (config.get("drafters") or {}).get(spec["drafter"])
            drafter_path = os.path.abspath(os.path.expanduser(named)) if named else ""
            if not named or not os.path.isdir(drafter_path):
                raise ValueError(f"{args.engine}: drafter '{spec['drafter']}' not in the config, or no folder at '{drafter_path}'")
    except (ValueError, KeyError, OSError) as e:
        print(e, flush=True)
        return 2
    problem = check_hashes(args.cache, sets)  # before any server starts
    if problem:
        print(problem, flush=True)
        return 2
    take = {"math": n_math, "know-en": n_know, "know-it": n_know}
    try:
        items = {p: load_items(args.cache, p, sets["parts"][p]["ids"][: take[p]])[0] for p in PARTS}
    except CouldNotMeasure as e:
        print(e, flush=True)
        return 2
    now = datetime.now(timezone.utc)
    run_id = args.run_id or f"quality-{args.cell.lower()}-{now.strftime('%Y%m%dT%H%MZ')}"
    out_dir = Path(args.out)
    if out_dir.exists():
        print(f"{out_dir} already exists: a run never overwrites another", flush=True)
        return 2
    values = {"lesto": os.path.abspath(args.lesto) if args.lesto else "", "previous": os.path.abspath(args.previous) if args.previous else ""}
    is_lesto = bench.is_lesto_engine(spec)  # the closed rule decides: a previous release is a Lesto engine too
    model_dir = out_dir / "model-dirs" / args.checkpoint
    # Refused before its folder is made: a server program that is not an executable file, or a version that fails the engine's
    # one closed rule (a Lesto build with no named commit included).
    try:
        command = bench.fill_argv(spec["command"], dict(values, model=checkpoint_path, model_dir=model_dir, drafter=drafter_path, port=args.port))
        bench.check_executable(command[0])
        version_text, lesto_sha = bench.read_engine_version(spec, values)
    except bench.CouldNotMeasure as e:
        print(f"refused: {e}", flush=True)
        return 2
    lesto_version = version_text if is_lesto else None
    out_dir.mkdir(parents=True)
    machine = bench.machine_state()
    model_dir.mkdir(parents=True)
    (model_dir / Path(checkpoint_path).name).symlink_to(checkpoint_path)
    env = bench.closed_env(spec.get("env")) if is_lesto else dict(os.environ, **(spec.get("env") or {}))
    macmon_path = args.macmon or bench.find_macmon()
    meta = {"method": bench.GENERAL_METHOD_VERSION, "kind": "quality", "mode": "quality", "run_id": run_id, "cell": args.cell, "engine": args.engine,
            "checkpoint": args.checkpoint, "smoke": bool(args.smoke), "n": {"math": n_math, "know": n_know},
            **bench.machine_identity(machine), "macos": machine["macos"], "machine": machine,
            "started_utc": now.isoformat(timespec="seconds"), "tool_sha256": sha256_file(Path(__file__).resolve()), "quality_method": QUALITY_METHOD,
            "sets_sha256": sha256_file(args.sets), "prompts_sha256": hashlib.sha256((MATH_PROMPT + "\n--\n" + KNOW_PROMPT + KNOW_OPTIONS).encode()).hexdigest(),
            "max_tokens": MAX_TOKENS, "state_start": bench.load_state(), "engine_command": spec["command"], "engine_version": version_text,
            "lesto_version": lesto_version, "lesto_sha": lesto_sha,
            "checkpoint_fingerprint": bench.fingerprint(checkpoint_path),
            "drafter_fingerprint": bench.fingerprint(drafter_path) if drafter_path else None,
            "log_must": spec.get("log_must") or [], "thinking_off": spec.get("thinking_off") or {},
            "env": dict(spec.get("env") or {}),  # the cell's own switches, which bench.py method 4 compares with a job's C
            "macmon": bool(macmon_path), "cooldown": [], "timing": {}, "dropped": {}}
    write_meta = lambda: (out_dir / "meta.json").write_text(json.dumps(bench.scrub_home(meta), indent=1) + "\n")
    write_meta()
    print(f"quality_method {QUALITY_METHOD}, tool_sha256 {meta['tool_sha256']}", flush=True)
    print(f"{args.cell}: {bench.shlex.join(command)}", flush=True)
    results, replies = [], open(out_dir / "replies.local.jsonl", "w")
    log_path = out_dir / f"server-{args.cell}.log"
    try:
        for part in PARTS:
            cool = bench.cooldown(macmon_path, rest_s=args.rest)  # the rest applies only when no GPU temperature is read, the first start too
            if macmon_path:
                meta["cooldown"].append(dict(part=part, **cool))
            # read again after the rest, right before this part's server, as bench does per cell: a changed version drops the run
            now_reads = bench.read_engine_version(spec, values)[0]
            if now_reads != version_text:
                raise CouldNotMeasure(f"the version now reads '{now_reads}', the run started with '{version_text}'")
            log_start = log_path.stat().st_size if log_path.exists() else 0
            total_s = tokens = 0
            with bench.Server(args.cell, command, args.port, log_path, env=env) as server:
                print(f"{args.cell}: {part} ready", flush=True)
                for item in items[part]:
                    try:
                        r = bench.post_stream(args.port, server.model, [{"role": "user", "content": build_prompt(part, item)}],
                                              MAX_TOKENS[part], extra=spec.get("thinking_off"))
                    except CouldNotMeasure:
                        raise
                    except Exception as e:
                        raise CouldNotMeasure(f"{part} item {item['id']}: {e}")
                    results.append({"part": part, "id": item["id"], "correct": bool(score_item(part, item, r["text"])),
                                    "sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest(), "completion_tokens": r["tokens"]})
                    replies.write(json.dumps({"part": part, "id": item["id"], "text": r["text"]}) + "\n")
                    replies.flush()
                    total_s += r["ttft"] + r["decode_s"]
                    tokens += r["tokens"]
            meta["timing"][part] = {"items": len(items[part]), "mean_s": total_s / len(items[part]), "mean_tokens": tokens / len(items[part])}
            write_meta()
            missing = bench.missing_log_lines(log_path, log_start, spec.get("log_must") or [])
            if missing:
                raise CouldNotMeasure(f"mode did not run: the server log lacks the line '{missing[0]}'")
            print(f"{args.cell}: {part}: {sum(1 for x in results if x['part'] == part and x['correct'])} of {len(items[part])} right", flush=True)
    except (CouldNotMeasure, bench.CouldNotMeasure) as e:  # bench's: a server that fails to start, a port in use
        meta["dropped"][args.cell] = str(e)
        print(f"dropped: {args.cell}: {e}", flush=True)
    finally:
        replies.close()
    meta["state_end"] = bench.load_state()
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_meta()
    if meta["dropped"]:
        return 2
    (out_dir / "quality-items.json").write_text(json.dumps({"run_id": run_id, "cell": args.cell, "smoke": bool(args.smoke), "n": meta["n"], "items": results}, indent=1) + "\n")
    print(f"{args.cell}: {len(results)} items written to {out_dir / 'quality-items.json'}", flush=True)
    return 0


def project(args):
    try:
        meta = json.loads((Path(args.dir) / "meta.json").read_text())
        sets = load_sets(args.sets)
    except (OSError, ValueError) as e:
        print(f"cannot read the smoke run: {e}", flush=True)
        return 2
    if not meta.get("smoke") or meta.get("dropped") or not meta.get("finished_utc") or any(p not in meta.get("timing", {}) for p in PARTS):
        print(f"{args.dir} is not a finished, undropped smoke run with all three parts timed", flush=True)
        return 2
    counts = {"math": len(sets["parts"]["math"]["ids"]), "know": len(sets["parts"]["know-en"]["ids"])}
    counts.update({"know-en": counts["know"], "know-it": counts["know"]})
    projected, n_math, n_know = projection(meta["timing"], counts)
    print(f"projected minutes: {projected:.1f} (server starts {SERVER_START_MIN} minutes; mean seconds an item: " +
          ", ".join(f"{p} {meta['timing'][p]['mean_s']:.2f}" for p in PARTS) + ")", flush=True)
    print(f"cap {RUN_CAP_MIN:.0f} minutes: " + ("within it, no cut" if projected <= RUN_CAP_MIN else "over it, counts cut"), flush=True)
    print(f"--n math={n_math},know={n_know}", flush=True)
    return 0


# ---- pair --------------------------------------------------------------------------------------------------------------------

def load_side(folder):
    try:
        data = json.loads((Path(folder) / "quality-items.json").read_text())
    except (OSError, ValueError) as e:
        raise CouldNotMeasure(f"cannot read {folder}/quality-items.json: {e}")
    if data.get("smoke"):
        raise CouldNotMeasure(f"{folder} is a smoke run, not a result")
    return {p: [x for x in data["items"] if x["part"] == p] for p in PARTS}


MAX_REST_S = 3600  # the longest --rest accepted (the same rule as bench.py's --rest)


def rest_seconds(text):
    """argparse type for a rest: a whole number of seconds from 0 to MAX_REST_S."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number")
    if not 0 <= value <= MAX_REST_S:
        raise argparse.ArgumentTypeError(f"{value} is outside 0 to {MAX_REST_S} seconds")
    return value


def format_half(half):
    """A half-width as the comparison reads it: rounded to 6 decimals, trailing zeros dropped, so a message never shows a value that
    prints as the limit while the comparison calls it above."""
    return f"{round(half, 6):.6f}".rstrip("0").rstrip(".")


def half_width_exceeds(half):
    """True when a pooled half-width is above HALF_WIDTH_LIMIT. Compared after rounding to 6 decimals, so a float that is the
    limit up to arithmetic noise does not read as above it."""
    return round(half, 6) > HALF_WIDTH_LIMIT


def has_control_character(text):
    """True when text holds a control character (Unicode category Cc: newline, carriage return, escape, and the rest) or a line
    or paragraph separator (Zl, Zp), any of which could break or forge a line of pair's report."""
    return any(unicodedata.category(ch) in ("Cc", "Zl", "Zp") for ch in text)


def quality_method(meta):
    """Only runs predating the method field use the closed table of known script hashes."""
    if "quality_method" in meta:
        value = meta["quality_method"]
        return value if type(value) is int else None
    return LEGACY_METHODS.get(meta.get("tool_sha256"))


def same_method_problem(candidate, reference, across_checkpoints=False, verdict=True):
    """A reason the runs do not share prompts, sets, method and checkpoint, or None.
    With verdict (no --no-verdict), the candidate must
    be the Lesto build under test ({lesto}) with a named commit: another engine, a previous release included, is paired with
    --no-verdict."""
    metas = {}
    for name, folder in (("candidate", candidate), ("reference", reference)):
        try:
            metas[name] = json.loads((Path(folder) / "meta.json").read_text())
        except (OSError, ValueError) as e:
            return f"cannot read {folder}/meta.json: {e}"
    for name in ("candidate", "reference"):
        if not isinstance(metas[name], dict) or not metas[name].get("engine"):
            return f"the {name}'s meta.json has no engine"
    if metas["reference"]["engine"] != REFERENCE_ENGINE:
        return f"the reference ran the engine '{metas['reference']['engine']}', not the reference engine {REFERENCE_ENGINE}"
    # The label is for the build under test ({lesto}) only: a previous release is a Lesto engine with a named commit, and is paired
    # with --no-verdict like any other engine.
    if verdict and not (isinstance(metas["candidate"].get("engine_command"), str) and load_bench().is_lesto_command(metas["candidate"]["engine_command"])
                        and metas["candidate"].get("lesto_sha")):
        return (f"the candidate ran the engine '{metas['candidate']['engine']}', not the Lesto build under test with a named commit: "
                "another engine is paired with --no-verdict")
    for key in ("prompts_sha256", "sets_sha256"):
        for name in ("candidate", "reference"):
            if not metas[name].get(key):
                return f"the {name}'s meta.json has no {key}"
        if metas["candidate"][key] != metas["reference"][key]:
            return f"{key} differs: candidate {metas['candidate'][key][:12]}, reference {metas['reference'][key][:12]}"
    for name, meta in metas.items():
        if not meta.get("tool_sha256"):
            return f"the {name}'s meta.json has no tool_sha256"
        if quality_method(meta) is None:
            return f"the {name}'s meta.json has no known quality_method"
    if quality_method(metas["candidate"]) != quality_method(metas["reference"]):
        return "quality_method differs"
    for key in ("checkpoint", "checkpoint_fingerprint"):
        for name in ("candidate", "reference"):
            if not metas[name].get(key):
                return f"the {name}'s meta.json has no {key}"
    names = (metas["candidate"]["checkpoint"], metas["reference"]["checkpoint"])
    prints = (metas["candidate"]["checkpoint_fingerprint"], metas["reference"]["checkpoint_fingerprint"])
    if names[0] == names[1] and prints[0] != prints[1]:
        return f"the checkpoint '{names[0]}' has another fingerprint in each run: candidate {prints[0][:12]}, reference {prints[1][:12]}"
    if names[0] != names[1] and prints[0] == prints[1]:
        return f"the checkpoints '{names[0]}' and '{names[1]}' have the same fingerprint {prints[0][:12]}: they are one checkpoint under two names"
    if names[0] != names[1] and not across_checkpoints:
        return f"the runs served different checkpoints (candidate '{names[0]}', reference '{names[1]}'); pass --across-checkpoints for the checkpoint line"
    if names[0] == names[1] and across_checkpoints:
        return f"--across-checkpoints pairs two different checkpoints, and both runs served '{names[0]}'"
    return None


def pair_command(args):
    label = "NOT PAIRED" if args.no_verdict else "SAME QUALITY NONE"
    if any(has_control_character(str(folder)) for folder in (args.candidate, args.reference)):
        # never copied into the report: a newline in a name could otherwise print a line that reads as a label
        print(f"{label} (a run folder path holds a control character or a line break; rename the folder)", flush=True)
        return 2
    try:
        cand, ref = load_side(args.candidate), load_side(args.reference)
    except CouldNotMeasure as e:
        print(f"{label} ({e})", flush=True)
        return 2
    problem = same_method_problem(args.candidate, args.reference, args.across_checkpoints, verdict=not args.no_verdict)
    if problem:
        print(f"{label} ({problem})", flush=True)
        return 2
    for p in PARTS:
        if [x["id"] for x in cand[p]] != [x["id"] for x in ref[p]]:
            print(f"{label} (the id lists differ in {p}: candidate {len(cand[p])} items, reference {len(ref[p])})", flush=True)
            return 2
    if [x["id"] for x in ref["know-en"]] != [x["id"] for x in ref["know-it"]] or not all(ref[p] for p in PARTS):
        print(f"{label} (know-en and know-it do not hold the same questions, or a part is empty)", flush=True)
        return 2
    diffs = {p: [int(c["correct"]) - int(r["correct"]) for c, r in zip(cand[p], ref[p])] for p in PARTS}
    diff = bootstrap(diffs)
    out = [f"Quality pair: candidate {Path(args.candidate).name} against reference {Path(args.reference).name}"]
    if args.no_verdict:
        sides = {name: bootstrap({p: [int(x["correct"]) for x in side[p]] for p in PARTS}) for name, side in (("candidate", cand), ("reference", ref))}
        for p in PARTS + ("pooled",):
            out.append(f"{p}: " + ", ".join(f"{name} {sides[name][p][0]:.{POINT_DECIMALS}f}% [{sides[name][p][1]:.{POINT_DECIMALS}f}, {sides[name][p][2]:.{POINT_DECIMALS}f}]" for name in sides) +
                       f" (n={len(cand[p]) if p != 'pooled' else sum(len(cand[q]) for q in PARTS)})")
    else:
        for p in PARTS:
            acc = lambda side: 100.0 * sum(1 for x in side[p] if x["correct"]) / len(side[p])
            out.append(f"{p}: candidate {acc(cand):.1f}% reference {acc(ref):.1f}% (n={len(cand[p])})")
    for p in PARTS:
        out.append(f"{p} difference {points(diff[p][0])} points, 95% interval [{points(diff[p][1])}, {points(diff[p][2])}]")
    pooled = diff["pooled"]
    out.append(f"pooled difference {points(pooled[0])} points, 95% interval [{points(pooled[1])}, {points(pooled[2])}]")
    discordant = [(c["correct"], r["correct"]) for p in PARTS for c, r in zip(cand[p], ref[p]) if c["correct"] != r["correct"]]
    out.append(f"discordant items: {len(discordant)} (candidate right {sum(1 for c, _ in discordant if c)}, reference right {sum(1 for _, r in discordant if r)})")
    same = sum(1 for p in PARTS for c, r in zip(cand[p], ref[p]) if c["sha256"] == r["sha256"])
    out.append(f"identical replies: {same} of {sum(len(cand[p]) for p in PARTS)}")
    if not args.no_verdict:
        half = (pooled[2] - pooled[1]) / 2
        if half_width_exceeds(half):
            out.append(f"SAME QUALITY NONE (pooled interval half-width {format_half(half)} points is above the limit of {HALF_WIDTH_LIMIT}: "
                       "the method gives no label until the math part is raised toward all its items and the reference suite rerun)")
            print("\n".join(out), flush=True)
            return 2
        ok = margin_passes(pooled[1], [diff[p][1] for p in PARTS])
        out.append("SAME QUALITY PASS" if ok else "SAME QUALITY FAIL")
    print("\n".join(out), flush=True)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download the datasets at their pinned revisions, convert them, record or check the hashes")
    f.add_argument("--dir", required=True, help="the cache folder")
    f.add_argument("--check", action="store_true", help="check against the pinned hashes and id lists, record nothing")
    f.add_argument("--converter", default=sys.executable, help="a python that has pyarrow (default: this one)")
    f.add_argument("--sets", default=str(SETS_PATH))
    r = sub.add_parser("run", help="serve the suite on one engine and cell into a new folder")
    r.add_argument("--cell", required=True, help="the cell's name, for example S0")
    r.add_argument("--engine", required=True, help="an engine of the config")
    r.add_argument("--checkpoint", required=True, help="a checkpoint of the config")
    r.add_argument("--config", default=str(HERE / "bench-config.json"))
    r.add_argument("--lesto")
    r.add_argument("--previous")
    r.add_argument("--cache", required=True, help="the folder fetch filled")
    r.add_argument("--out", required=True, help="a new folder")
    r.add_argument("--run-id")
    r.add_argument("--smoke", type=int, metavar="N", help="the first N items of each part; never a result")
    r.add_argument("--n", help="items to serve: math=<a>,know=<b> (the form project prints)")
    r.add_argument("--port", type=int, default=8321)
    r.add_argument("--rest", type=rest_seconds, default=0, help="seconds between servers when there is no macmon, 0 to 3600")
    r.add_argument("--macmon")
    r.add_argument("--sets", default=str(SETS_PATH))
    j = sub.add_parser("project", help="from a smoke run: the projected minutes and the --n string")
    j.add_argument("dir")
    j.add_argument("--sets", default=str(SETS_PATH))
    p = sub.add_parser("pair", help="the candidate's quality against the reference's, and the label")
    p.add_argument("candidate")
    p.add_argument("reference")
    p.add_argument("--across-checkpoints", action="store_true", help="the checkpoint line: pair a run on one checkpoint with a run on another (without it the two runs must serve the same checkpoint)")
    p.add_argument("--no-verdict", action="store_true", help="other engines: each side's accuracy with its interval and the paired difference, no label")
    c = sub.add_parser("_convert")
    c.add_argument("--part", required=True, choices=PARTS)
    c.add_argument("--out", required=True)
    c.add_argument("parquet", nargs="+")
    return ap


def main():
    args = build_parser().parse_args()
    return {"fetch": fetch, "run": run_quality, "project": project, "pair": pair_command, "_convert": convert_command}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
