#!/usr/bin/env python3
"""Method 5: the release benchmark on general-70. See docs/benchmark.md."""
import argparse
import contextlib
import importlib.util
import json
import math
import signal
import statistics
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("quality", HERE / "quality.py")
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)
bench = quality.load_bench()

METHOD_VERSION = 5
MIXED_ORDERS = "ROD ODR ORD DRO ODR ROD DOR RDO DRO ORD".split()
LONG_ORDERS = "ROD ODR DRO ORD DOR ROD DOR RDO ODR ROD DRO ORD RDO ODR RDO DOR ORD DRO ORD DRO".split()
MARGIN_PCT = 1.0
SITTING_UNITS = 6  # with --pause: about 12 minutes of load, always 4 long units and 2 mixed ones
FILL_SCOPE = f"byte-identical on general-70's 1k and 8k conversations (English and Italian) on this machine, {bench.EXACT_SCOPE_ORDER}"
REFERENCE_SLICE = {"math": 60, "know": 40}  # know: questions, each asked in English and in Italian
ENGINES = {"R": "lesto-plain", "D": "lesto-drafter", "O": "lesto-opt-shortlist"}


def capped_units(windows):
    """Drop the whole unit if any of its cells was capped. No start-budget or clock test."""
    return {g for g, cells in windows.items() if any(w["state"] == "capped" for w in cells.values())}


def read_length(units, r_first, capped, unit_count):
    """Read both orders of one candidate at one length. Empty units still count toward coverage."""
    served = sorted(units)
    kept = [g for g in served if g not in capped]
    groups = [units[g] for g in kept]
    strata = [r_first[g] for g in kept]
    a, b = (sum(1 for g in kept if units[g] and r_first[g] == order) for order in (True, False))
    change = bench.order_change(groups, strata)
    with_capped = bench.order_change([units[g] for g in served], [r_first[g] for g in served])
    lo = hi = None
    if min(a, b) >= 2:
        lo, hi, _ = bench.unit_bootstrap(groups, seed=0, strata=strata)

    verdict, reason = "NO VERDICT", None
    if 2 * len(kept) < unit_count:
        reason = f"units kept: {len(kept)} of {unit_count}"
    elif min(a, b) < 2:
        reason = f"serving orders: {a} R-first and {b} candidate-first units"
    elif lo > MARGIN_PCT:
        verdict = "FASTER"
    elif hi < -MARGIN_PCT:
        verdict = "SLOWER"
    elif lo >= -MARGIN_PCT and hi <= MARGIN_PCT:
        verdict = "LEVEL"
    else:
        reason = "interval crosses the margin"
    return {"verdict": verdict, "reason": reason, "change": change, "lo": lo, "hi": hi,
            "kept": len(kept), "of": unit_count, "with_capped": with_capped}


def speed_line(meta, turns, cand, ctx, capped):
    plan = meta["units"]
    kind = "16k" if ctx == "16k" else "mixed"
    units = {g: [] for g in meta["serving_order"] if plan[g]["kind"] == kind}
    first = {g: plan[g]["order"].index("R") < plan[g]["order"].index(cand) for g in units}
    eligible = paired = 0
    for g, _, _, change in bench.eligible_turns((t for t in turns if t["size"] == ctx), cand):
        if change is not None:
            units[g].append(change)
        if g not in capped:
            eligible += 1
            paired += change is not None
    reading = read_length(units, first, capped, sum(u["kind"] == kind for u in plan))
    reason = reading["reason"]
    if meta["smoke"]:
        reason = "smoke"
    elif any(meta["swap_flag"].values()):
        reason = "swap flag"
    elif not meta["power_read"]:
        reason = "power not read"
    elif reason in (None, "interval crosses the margin") and paired < bench.PAIRED_SHARE * eligible:
        reason = f"paired turns: {paired} of {eligible}"

    label = f"SPEED {cand} {ctx}"
    change = reading["change"]
    if reason:
        note = f"; not a result: {bench.fmt_pct(change)}" if change is not None else ""
        return f"{label} NO VERDICT ({reason}){note}"
    return (f"{label} {reading['verdict']} {bench.fmt_pct(change)} [{reading['lo']:+.2f}, {reading['hi']:+.2f}], "
            f"{reading['kept']} of {reading['of']} units, with capped units kept {bench.fmt_pct(reading['with_capped'])}")


def load_plan(optin):
    """Keep the original file order within each language and length."""
    convs, digest = bench.load_set(bench.DEFAULT_SET)
    if digest != bench.published_set_sha():
        raise bench.CouldNotMeasure("the conversations are not the published general-70")
    queues = {}
    for conv in convs:
        queues.setdefault((conv["lang"], conv["size"]), []).append(conv)
    units = []

    def add(kind, i, order, shape):
        lang = ("en", "it")[i % 2]
        group = []
        for size, n in shape:
            start = (i // 2) * n
            group.extend(queues[lang, size][start:start + n])
        if optin == "none":
            order = order.replace("O", "")
        units.append({"kind": kind, "order": order, "convs": group})

    for i, mixed in enumerate(MIXED_ORDERS):
        for j in (2 * i, 2 * i + 1):
            add("16k", j, LONG_ORDERS[j], (("16k", 1),))
        add("mixed", i, mixed, bench.MIXED_SHAPE)
    return units


def stored_plan(units):
    return [dict(unit, convs=[c["id"] for c in unit["convs"]]) for unit in units]


def served(smoke, fill=False):
    if fill:  # the mixed units alone: every 1k and 8k conversation, in the full run's order
        return list(range(2, len(LONG_ORDERS) + len(MIXED_ORDERS), 3))
    return [0, 2] if smoke else list(range(len(LONG_ORDERS) + len(MIXED_ORDERS)))


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_file(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def write_meta(folder, meta):
    write_file(folder / "meta.json", json.dumps(bench.scrub_home(meta), indent=1) + "\n")


SAME_IN_A_FILL = ("checkpoint", "optin", "checkpoints", "cells", "engines", "drafters", "lesto_versions", "max_tokens", "units",
                  "chip", "gpu_cores", "memory_gb", "macos")


def fill_source(folder, meta):
    """The finished run whose 1k and 8k lines a fill measures again, or a refusal. Only lost units allow a fill, and only once."""
    first, units = finished_run(folder)
    if first["smoke"] or first.get("fills"):
        raise bench.CouldNotMeasure("--fill needs a full run")
    if first.get("filled_by"):
        raise bench.CouldNotMeasure(f"that run already had its fill, {first['filled_by']}")
    if meta["run_id"] == first["run_id"]:
        raise bench.CouldNotMeasure("--fill needs an --out folder named differently from the first run's: reports name runs by folder")
    if not first["power_read"] or any(first["swap_flag"].values()):
        raise bench.CouldNotMeasure("--fill needs a run with a power reading and no swap flag")
    mixed = served(False, fill=True)
    kept = len(mixed) - len(run_capped(first).intersection(mixed))
    if 2 * kept >= len(mixed):
        raise bench.CouldNotMeasure(f"that run kept {kept} of {len(mixed)} mixed units: nothing to fill")
    now = json.loads(json.dumps(bench.scrub_home(meta)))
    planned = [{k: cell.get(k) for k in new} for cell, new in zip(first["cells"], now["cells"])]  # serving adds keys to a cell
    for key in SAME_IN_A_FILL:
        if now[key] != (planned if key == "cells" else first[key]):
            raise bench.CouldNotMeasure(f"--fill needs the first run's {key}")
    first["verdicts"] = report(first, *read_turns(folder, first, units))  # a stop may have left older lines than its power reading
    return first


def quality_paths(meta, args):
    if meta.get("fills") and (args.quality_from or args.quality_check is not None):
        raise bench.CouldNotMeasure("a fill has no quality label: give the quality folders to the first run")
    if (args.quality_from or args.quality_check is not None) and meta["optin"] == "none":
        raise bench.CouldNotMeasure("--quality-from and --quality-check need the opt-in cell O")
    if args.quality_from:
        meta["quality_from"] = [str(Path(p).expanduser().resolve()) for p in args.quality_from]
    if args.quality_check is not None:  # an empty path (an unset variable in a job) is a check that is not made, never no check
        if not meta.get("quality_from"):
            raise bench.CouldNotMeasure("--quality-check needs --quality-from")
        meta["quality_check"] = str(Path(args.quality_check).expanduser().resolve())


def model_folder(path):
    folder = Path(path).expanduser().resolve()
    if not path or not folder.is_dir():
        raise bench.CouldNotMeasure(f"no model folder at '{path}'")
    return folder


def prepare(args, units, config, values):
    """Resolve the release's engines and fingerprint each model once, before serving."""
    names = "RD" if args.optin == "none" else "RDO"
    checkpoint = args.checkpoint
    order = served(args.smoke, args.fill is not None)
    meta = {"method": METHOD_VERSION, "method_version": METHOD_VERSION, "run_id": args.out.name, "mode": "release",
            "checkpoint": checkpoint, "optin": args.optin, "smoke": args.smoke, "started_utc": utc_now(), "finished_utc": None,
            "tool_sha256": quality.sha256_file(__file__), "max_tokens": bench.GENERAL_MAX_TOKENS,
            "set": {"name": bench.DEFAULT_SET.name, "sha256": bench.published_set_sha(),
                    "conversations": sum(len(units[g]["convs"]) for g in order)},
            "cells": [], "reference_cell": "R", "engines": {}, "lesto_versions": {}, "drafters": {},
            "units": stored_plan(units), "serving_order": order, "servings": {}, "dropped": {},
            "swap_flag": {name: False for name in names}, "power_read": False, "power_reads": []}
    if args.pause:
        meta["pauses"] = {"minutes": args.pause, "every_units": SITTING_UNITS, "taken": []}
    quality_paths(meta, args)
    machine = bench.machine_state()
    meta.update(bench.machine_identity(machine), machine=machine, macos=machine["macos"], state_start=bench.load_state())
    if meta["chip"] not in bench.POWER_CHIPS or meta["memory_gb"] != 64:
        raise bench.CouldNotMeasure("method 5 needs an M4 Pro with 64 GB")
    model = model_folder(config["checkpoints"][checkpoint])
    fingerprint = bench.fingerprint(model)
    meta["checkpoints"] = {checkpoint: {"path": config["checkpoints"][checkpoint], "fingerprint": fingerprint}}
    commands = {}
    for name in names:
        engine = ENGINES[name]
        spec = config["engines"][engine]
        if not bench.is_lesto_command(spec["command"]):
            raise bench.CouldNotMeasure(f"{engine} must use the release's own binary")
        drafter = spec.get("drafter")
        path = ""
        if drafter:
            path = model_folder(config["drafters"][drafter])
            if drafter not in meta["drafters"]:
                meta["drafters"][drafter] = {"path": config["drafters"][drafter], "fingerprint": bench.fingerprint(path)}
        commands[name] = bench.fill_argv(spec["command"], dict(values, model=model, drafter=path, port=args.port))
        bench.check_executable(commands[name][0])
        version, sha = bench.read_engine_version(spec, values)
        meta["engines"][engine] = {"command": spec["command"], "version": version, "drafter": drafter,
                                   "log_must": spec.get("log_must") or [], "thinking_off": spec.get("thinking_off") or {}}
        meta["lesto_versions"][engine] = {"version": version, "sha": sha}
        meta["cells"].append({"name": name, "engine": engine, "checkpoint": checkpoint, "env": spec.get("env") or {},
                              "checkpoint_fingerprint": fingerprint,
                              "drafter_fingerprint": meta["drafters"][drafter]["fingerprint"] if drafter else None})
    meta["lesto_version"] = meta["lesto_versions"][ENGINES["R"]]["version"]
    meta["lesto_sha"] = meta["lesto_versions"][ENGINES["R"]]["sha"]
    if "O" in names:
        ref = config["engines"][quality.REFERENCE_ENGINE]
        meta["quality_reference"] = {"engine": quality.REFERENCE_ENGINE, "engine_command": ref["command"], "env": ref["env"],
                                     "checkpoint": checkpoint, "checkpoint_fingerprint": fingerprint,
                                     "drafter_fingerprint": None, "lesto_sha": meta["lesto_sha"]}
    return meta, commands


def progress(*args, **kwargs):
    """Progress goes to stderr: stdout holds the report, or one line that says what stopped the run."""
    print(*args, file=sys.stderr, **kwargs)


def interrupt(signum, frame):
    raise KeyboardInterrupt(signal.Signals(signum).name)


@contextlib.contextmanager
def defer_interrupts():
    """Finish acquiring a child handle or reaping the child before unwinding."""
    pending = []

    def remember(signum, frame):
        pending.append(signum)

    handlers = {sig: signal.signal(sig, remember) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        yield
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    if pending:
        interrupt(pending[0], None)


@contextlib.contextmanager
def sample_clocks(macmon):
    clock = bench.TimedClock(macmon)
    try:
        with defer_interrupts():
            clock.start()
        yield clock
    finally:
        with defer_interrupts():
            clock.stop()


def serve(args, meta, units, engines, commands, values, macmon, before_first=lambda: None):
    meta["cooldown"] = bench.cooldown(macmon, limit_s=bench.COOL_LIMIT_S)
    temp = meta["cooldown"]["end_c"]
    if temp is None or not math.isfinite(temp) or temp > 65:
        raise bench.CouldNotMeasure(f"GPU did not read 65 C or lower at the cool wait (read {temp})")
    server = partial(bench.Server, protect=defer_interrupts)
    with contextlib.ExitStack() as stack, sample_clocks(macmon) as clock:
        files = {name: stack.enter_context((args.out / f"{name}.jsonl").open("w"))
                 for name in ("turns", "first-events.local", "replies.local")}
        servers = bench.UnitServers(args.port, args.out, meta, engines, commands, values, files, clock,
                                    progress=progress, server_factory=server)
        before_first()
        meta["first_server_s"] = time.time()
        for i, g in enumerate(meta["serving_order"]):
            if args.pause and i and i % SITTING_UNITS == 0:
                # A fixed wait with no server running. It never looks at the power or the temperature, so it is not a gate.
                progress(f"pausing {args.pause:g} min before unit {g}", flush=True)
                began = time.time()
                time.sleep(args.pause * 60)
                meta["pauses"]["taken"].append({"before_unit": g, "from_s": began, "to_s": time.time()})
            unit = units[g]
            record = {"cells": {}}
            meta["servings"][str(g)] = record
            for name in unit["order"]:
                segment = servers.serve_cell(name, g, unit, 0)
                segment["power"] = None
                record["cells"][name] = segment
                # Check a pair as soon as both have served, even if R was last.
                for cand in record["cells"]:
                    if cand != "R" and "R" in record["cells"] and name in ("R", cand):
                        servers.check_pair(g, unit, record, cand)
                write_meta(args.out, meta)
    note = bench.units_decode_speeds(args.out, commands["R"], servers.cell_env("R"), args.port, server_factory=server)
    if note:
        raise bench.CouldNotMeasure(note)


def read_power(meta, reread=False):
    """One read after delivery. A reread never replaces a successful reading."""
    segments = [s for u in meta["servings"].values() for s in u["cells"].values()]
    if reread and meta["power_read"]:
        raise bench.CouldNotMeasure("power was already read")
    remaining = max(s["t1_ms"] for s in segments) / 1000 + bench.POWER_LOG_DELAY_S - time.time()
    if remaining > 0:
        progress(f"waiting {remaining:.0f} s for the kernel's power records", flush=True)
        time.sleep(remaining)
    if reread:
        first = min(s["t0_ms"] for s in segments)
        start = math.ceil(first / 1000 - bench.POWER_LOOKBACK_S)
        end = int(datetime.fromisoformat(meta["finished_utc"]).timestamp()) + 2
    else:
        start = int(meta["first_server_s"] - bench.POWER_LOOKBACK_S)
        end = int(time.time()) + 2
    entry = {"from_s": start, "to_s": end}
    meta["power_reads"].append(entry)
    try:
        records = bench.timed_power_read(start, end, entry)
    except bench.CouldNotMeasure as e:
        if reread:
            raise
        meta["power_note"] = f"POWER not read ({e})"
        return
    budgets = [t for t, client, details, _ in records if client == bench.POWER_CLIENT and details == bench.POWER_DETAILS]
    if not reread and not budgets:  # a working log holds many in this window: none means it is gone or its format changed
        entry.update(ok=False, error="no budget record in the whole window")
        meta["power_note"] = "POWER not read (no budget record in the whole window)"
        return
    if reread:
        if not any(start * 1000 <= t <= first for t in budgets):
            raise bench.CouldNotMeasure("no budget record in the 24 h before the first serving")
        meta["power_reread"] = dict(entry, utc=utc_now(), records=len(records))
    for segment in segments:
        segment["power"] = bench.power_window(records, segment["t0_ms"], segment["t1_ms"])
    meta["power_read"] = True
    meta.pop("power_note", None)


def quality_meta(folder):
    data = json.loads((folder / "meta.json").read_text())
    if data["kind"] != "quality" or data["smoke"] is not False or data["dropped"] or not data["finished_utc"]:
        raise quality.CouldNotMeasure("not a finished quality run")
    return data


def reference_check(meta, check, reference):
    """Compare the release's full-head slice with the first requests of each stored part."""
    prefix = "QUALITY REFERENCE CHECK"
    try:
        slice_meta = quality_meta(check)
        quality_meta(reference)
        for key, value in meta["quality_reference"].items():
            if key not in slice_meta or slice_meta[key] != value:
                raise quality.CouldNotMeasure(f"the slice does not match this release's lesto-ref on {key}")
        problem = quality.same_method_problem(check, reference)
        if problem:
            raise quality.CouldNotMeasure(problem)
        if slice_meta["n"] != REFERENCE_SLICE:
            raise quality.CouldNotMeasure("the slice must hold --n math=60,know=40")
        got, ref = quality.load_side(check), quality.load_side(reference)
        same = total = 0
        for part in quality.PARTS:
            n = slice_meta["n"]["math" if part == "math" else "know"]
            first = ref[part][:n]
            if not n or len(got[part]) != n or [r["id"] for r in got[part]] != [r["id"] for r in first]:
                raise quality.CouldNotMeasure(f"not the first items of {part}")
            total += n
            same += sum(a["sha256"] == b["sha256"] for a, b in zip(got[part], first))
    except (quality.CouldNotMeasure, OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        return f"{prefix} NONE ({e})", "quality reference check not made"
    count = f"({same} of {total} replies identical)"
    if same != total:
        return f"{prefix} FAIL {count}", "quality reference check failed"
    return f"{prefix} PASS {count}", None


def quality_lines(meta):
    if not meta.get("quality_from"):
        return ["SAME QUALITY NONE (no quality run given)"]
    candidate, reference = (Path(p).expanduser() for p in meta["quality_from"])
    lines = []
    check = meta.get("quality_check")
    if check:
        line, problem = reference_check(meta, Path(check).expanduser(), reference)
        lines.append(line)
        if problem:
            return lines + [f"SAME QUALITY NONE ({problem})"]
    try:
        a, b = quality_meta(candidate), quality_meta(reference)
        ref_label = "reference reused" if check else "reference"
        lines.append(f"QUALITY VERSIONS O: {a['lesto_version']}, {ref_label}: {b['lesto_version']}")
        lines.append(bench.same_quality_line(meta, (candidate, reference), cell="O"))
    except (quality.CouldNotMeasure, OSError, ValueError, TypeError, KeyError, AttributeError) as e:
        lines.append(f"SAME QUALITY NONE ({e})")
    if not check:
        lines.append("LIMIT if plain decoding itself changed between the two releases, the pair measures that change together with the opt-in mode.")
    return lines


def run_capped(meta):
    return capped_units({int(g): {name: seg["power"] for name, seg in rec["cells"].items()} for g, rec in meta["servings"].items()})


def clock_lines(meta, names, capped):
    """Median of the serving medians per cell, and all the serving medians and gaps, including capped units."""
    lines = []
    samples = {name: [] for name in names}
    for g in meta["serving_order"]:
        cells = meta["servings"][str(g)]["cells"]
        clocks = []
        values = []
        for name in names:
            mhz = cells[name]["mhz"]
            if not mhz or not math.isfinite(mhz) or mhz < 0:
                clocks.append(f"{name} not read")
            else:
                clocks.append(f"{name} {mhz:.0f} MHz")
                values.append(mhz)
                samples[name].append(mhz)
        gap = "not read"
        if len(values) == len(names):
            gap = f"{100 * (max(values) - min(values)) / max(values):.2f}%"
        state = "power not read" if not meta["power_read"] else "capped" if g in capped else "kept"
        therm = ", ".join(f"{n} {cells[n]['therm']}" for n in names)
        lines.append(f"UNIT {g} {meta['units'][g]['order']} {state}: {', '.join(clocks)}, gap {gap}; thermal pressure {therm}")
    for name, readings in samples.items():
        median = f"{statistics.median(readings):.0f} MHz" if readings else "not read"
        lines.append(f"CLOCK {name} median busy GPU clock: {median}")
    return lines


def drafter_lines(meta, turns):
    """How many of each drafter cell's turns the engine logged drafting on. A cell that never drafted is not a drafter row."""
    lines = []
    for cell in meta["cells"]:
        if cell["drafter_fingerprint"]:
            mine = [t for t in turns if t["cell"] == cell["name"]]
            lines.append(f"DRAFTER {cell['name']} drafted on {sum(bool(t.get('drafter_attempts')) for t in mine)} of {len(mine)} turns")
    return lines


def read_turns(folder, meta, units):
    """Require one complete serving per planned cell. Neither clock nor power selects hashes."""
    turns = bench.read_jsonl(folder / "turns.jsonl")
    keys = bench.turn_keys([conv for g in meta["serving_order"] for conv in units[g]["convs"]])
    hashes = {c["name"]: {} for c in meta["cells"]}
    cached = {name: {} for name in hashes}
    for t in turns:
        name, g = t["cell"], t["unit"]
        key = (t["conv"], t["turn"])
        conv = units[g]["convs"][t["slot"]]
        if (str(g) not in meta["servings"] or t["slot"] < 0 or t["conv"] != conv["id"] or t["size"] != conv["size"]
                or t["kind"] != units[g]["kind"] or key in hashes[name] or not t["sha256"] or "decode_tok_s" not in t):
            raise bench.CouldNotMeasure(f"invalid or duplicate turn for {name} unit {g}")
        hashes[name][key], cached[name][key] = t["sha256"], t["cached_tokens"]
    if any(set(got) != set(keys) for got in hashes.values()):
        raise bench.CouldNotMeasure("turns.jsonl does not hold every turn of the run")
    return turns, keys, hashes, cached


def report(meta, turns, keys, hashes, cached):
    names = list(hashes)
    lines = ["SMOKE: not a result"] if meta["smoke"] else []
    lines.append(f"Method {METHOD_VERSION}, {meta['set']['name']}, {meta['checkpoint']} checkpoint; {meta['chip']}, "
                 f"{meta['gpu_cores']} GPU cores, {meta['memory_gb']} GB, macOS {meta['macos']}.")
    lines.append("Cells: " + ", ".join(f"{name} {ENGINES[name]}" for name in names) + f"; {meta['lesto_version']}.")
    if meta.get("pauses"):
        lines.append(f"PAUSES: {len(meta['pauses']['taken'])} of {meta['pauses']['minutes']:g} min, one after every "
                     f"{meta['pauses']['every_units']} units.")
    fills = meta.get("fills")
    if fills:
        lines.append(f"FILL {meta['run_id']}: 1k and 8k come only from this run. 16k comes from run {fills['run_id']}, whose lines are repeated here:")
        lines.extend(f"FROM {fills['run_id']}: {line}" for line in fills["lines"])
    if meta.get("filled_by"):
        lines.append(f"FILLED BY {meta['filled_by']}: 1k and 8k come only from that run's report, and have no claim if it has none. Only 16k comes from this run. D needs Exact in both runs.")
    lines.extend(f"SWAP FLAG {name}" for name in names if meta["swap_flag"][name])
    if meta["power_read"]:
        capped = run_capped(meta)
    else:
        capped = set()
        lines.append(meta.get("power_note", "POWER not read"))
    lines.append("Sensitivity only: the change with capped units kept does not decide a verdict.")
    for name in names[1:]:
        for ctx in bench.CONTEXTS[:2] if fills else bench.CONTEXTS:
            lines.append(speed_line(meta, turns, name, ctx, capped))

    lines.extend(drafter_lines(meta, turns))

    def identical(name):
        return sum(hashes[name][key] == hashes["R"][key] for key in keys)

    if meta["smoke"]:
        lines.append(f"EXACT NONE D (smoke: {identical('D')} of {len(keys)} turns served were identical)")
    else:
        exact = bench.exact_line("D", "R", keys, hashes, {}, cached)
        lines.append(exact)
        if exact == "EXACT PASS D":
            scope = bench.exact_scope(meta, "D")
            if fills:
                scope = scope.replace(bench.EXACT_SCOPE, FILL_SCOPE)
            if meta["checkpoint"] == "lesto":
                scope += "; identical to plain decoding with the same Latin-script head, not compared with the full head"
            lines.append(f"SCOPE D {scope}")
    if "O" in names:
        lines.append(f"IDENTICAL O {identical('O')} of {len(keys)} replies identical to R (information only)")
        lines.extend([] if fills else quality_lines(meta))
    lines.extend(clock_lines(meta, names, capped))
    return bench.scrub_home(lines)


def publish(folder, meta, units, show=True):
    turns, keys, hashes, cached = read_turns(folder, meta, units)
    lines = report(meta, turns, keys, hashes, cached)
    if not (folder / "reply-hashes.json").exists():
        written = {}
        for name, got in hashes.items():
            ordered = [got[k] for k in keys]
            written[name] = {"hashes": ordered, "digest": bench.reply_digest(ordered)}
        write_file(folder / "reply-hashes.json", json.dumps(written, indent=1) + "\n")
    meta["verdicts"] = lines
    text = "\n".join(lines) + "\n"
    write_meta(folder, meta)  # first: a stop between the two leaves a power reading that score turns into the report
    write_file(folder / "report.txt", text)
    if show:
        print(text, end="", flush=True)


def run(args):
    if args.checkpoint == "standard" and args.optin != "none":
        raise bench.CouldNotMeasure("--checkpoint standard needs --optin none")
    if args.fill is not None and (args.smoke or args.quality_from or args.quality_check is not None):
        raise bench.CouldNotMeasure("--fill takes neither --smoke nor a quality folder")
    if args.pause is not None and (args.smoke or args.fill is not None):
        raise bench.CouldNotMeasure("--pause is for a full run: it takes neither --smoke nor --fill")
    if args.out.exists():
        raise bench.CouldNotMeasure(f"{args.out} already exists: a run never overwrites another")
    units = load_plan(args.optin)
    config = json.loads(args.config.read_text())
    values = {"lesto": str(args.lesto.expanduser().absolute())}
    meta, commands = prepare(args, units, config, values)
    macmon = args.macmon or bench.find_macmon()
    if not macmon:
        raise bench.CouldNotMeasure("no macmon for the GPU temperature and clocks")
    meta["macmon"] = True
    first = None

    def spend_fill():  # just before the first server: a fill that then stops was still the one attempt
        if first:
            first["filled_by"] = meta["run_id"]
            publish(args.fill, first, units, show=False)

    if args.fill is not None:
        first = fill_source(args.fill, meta)
        meta["fills"] = {"run_id": first["run_id"], "tool_sha256": first["tool_sha256"],
                         "lines": [x for x in first["verdicts"] if x.startswith(("EXACT ", "SPEED D 16k ", "SPEED O 16k "))]}
    args.out.mkdir(parents=True)
    write_meta(args.out, meta)
    try:
        serve(args, meta, units, config["engines"], commands, values, macmon, spend_fill)
    except BaseException as e:
        meta["failed"] = " ".join(str(e).split()) or type(e).__name__
        write_meta(args.out, meta)
        raise
    # Everything is served: a stop during the power wait leaves a finished run that power-reread can complete.
    meta.update(state_end=bench.load_state(), finished_utc=utc_now(), power_note="POWER not read (stopped before the read)")
    write_meta(args.out, meta)
    read_power(meta)
    write_meta(args.out, meta)  # before the report: whatever stops it, a power reading is kept
    publish(args.out, meta, units)
    return 0 if meta["power_read"] else 2


def finished_run(folder):
    """A finished run's meta.json and its units, or a refusal."""
    meta = json.loads((folder / "meta.json").read_text())
    if (meta.get("method_version") != METHOD_VERSION or meta.get("method") != METHOD_VERSION or not meta.get("finished_utc")
            or meta.get("failed") or meta.get("refused") or meta.get("dropped") != {} or meta.get("decode_note")
            or type(meta.get("smoke")) is not bool or type(meta.get("power_read")) is not bool):
        raise bench.CouldNotMeasure("not a finished method 5 run")
    order = served(meta["smoke"], bool(meta.get("fills")))
    names = "RD" if meta["optin"] == "none" else "RDO"
    units = load_plan(meta["optin"])
    if (meta["set"]["sha256"] != bench.published_set_sha() or meta["units"] != stored_plan(units)
            or meta["serving_order"] != order or set(meta["servings"]) != {str(g) for g in order}
            or [(c["name"], c["engine"]) for c in meta["cells"]] != [(n, ENGINES[n]) for n in names]
            or set(meta["swap_flag"]) != set(names) or any(set(u["cells"]) != set(names) for u in meta["servings"].values())):
        raise bench.CouldNotMeasure("not a complete method 5 plan")
    return meta, units


def score(args):
    meta, units = finished_run(args.run)
    if args.command == "power-reread":
        read_power(meta, reread=True)
        write_meta(args.run, meta)
    else:
        quality_paths(meta, args)
    publish(args.run, meta, units)
    return 0


def pause_minutes(text):
    value = float(text)
    if not 1 <= value <= 30:  # false for nan too
        raise argparse.ArgumentTypeError("must be 1 to 30 minutes")
    return value


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise bench.CouldNotMeasure(message)


def parse_args(argv):
    parser = Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", allow_abbrev=False)
    r.add_argument("--lesto", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--checkpoint", choices=bench.CHECKPOINTS, default="lesto")
    r.add_argument("--optin", choices=("shortlist", "none"), default="shortlist")
    r.add_argument("--config", type=Path, default=HERE / "bench-config.json")
    r.add_argument("--port", type=int, default=8321)
    r.add_argument("--macmon")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--fill", type=Path, metavar="FIRST_RUN")
    r.add_argument("--pause", type=pause_minutes, metavar="MINUTES",
                   help=f"an idle pause after every {SITTING_UNITS} units, 1 to 30 minutes (default: none)")
    s = sub.add_parser("score", allow_abbrev=False)
    s.add_argument("run", type=Path)
    for cmd in (r, s):
        cmd.add_argument("--quality-from", nargs=2, metavar=("CANDIDATE_RUN", "REFERENCE_RUN"))
        cmd.add_argument("--quality-check", metavar="SLICE_RUN")
    sub.add_parser("power-reread", allow_abbrev=False).add_argument("run", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        args = parse_args(argv)
        return run(args) if args.command == "run" else score(args)
    except KeyboardInterrupt as e:
        print(f"could not measure: interrupted ({e or 'Ctrl-C'})")
    except (bench.CouldNotMeasure, ValueError, OSError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as e:
        print("could not measure: " + bench.scrub_home(" ".join(str(e).splitlines())))
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
    return 2


if __name__ == "__main__":
    sys.exit(main())
