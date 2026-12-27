#!/usr/bin/env python3
"""Lesto's benchmark: the same tests, the same way, every time. Standard library only. See docs/benchmark.md.

    scripts/bench.py run --mode release --lesto zig-out/bin/lesto --previous ../old/zig-out/bin/lesto
    scripts/bench.py run --mode field --lesto zig-out/bin/lesto
    scripts/bench.py report bench-results/<run>
    scripts/bench.py compare bench-results/<old> bench-results/<new>

The prompts, sizes, rounds and reply length are constants here, not options, so one run cannot quietly differ from the last;
changing them means raising METHOD_VERSION, and compare refuses runs of different versions. Engines and checkpoints come from
a JSON config (scripts/bench-config.json by default).

Exit 0: everything measured (compare: the runs are comparable). Exit 2: could not measure or compare (a server did not start, a request failed, a reply was short, reported no token count or
spent tokens on reasoning, or the runs differ in machine or method, or one did not finish); what could not be measured is never
scored, and an unfinished run makes no claim.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import random
import re
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

METHOD_VERSION = 2
GENERAL_METHOD_VERSION = 3  # method 3: the general set (docs/benchmark.md); method 2 above is unchanged
QUESTION = ("Summarise the text above in detail, as a numbered list of its main points, explaining each point in two or three "
            "sentences.")
FOLLOW_UPS = ("Which of these points matters most, and why? Answer in three sentences.",
              "Now name one thing the text leaves out. Answer in two sentences.")
SIZE_CHARS = {"1k": 4800, "8k": 32000}  # a prompt takes whole leading paragraphs of bench-text.txt up to this length
SIZES = SIZE_CHARS  # the sizes, about 1.2k and 8k prompt tokens
PROMPT_TOKENS = {"1k": (1000, 1500), "8k": (7000, 9000)}  # a cell with a first prompt outside its range is dropped (exit 2)
# the prompt text is part of the method: changing bench-text.txt means changing this hash and METHOD_VERSION
BENCH_TEXT_SHA256 = "ca53aed54624272b352f0d161227f2475a6dc7689eae682ca0c6427159368603"
ROUNDS, REQUESTS, MAX_TOKENS = 3, 5, 200
WARM_CONVERSATIONS, WARM_MAX_TOKENS = 3, 64
# Decode speed is timed from the first text event to the last, so tokens held back before the first event inflate it.
# The stream gives no token count per event, so the first event's share of the characters stands in: at most 2%, about 4
# tokens of ordinary text in 200, which keeps the error well under the 5% a claim needs. It is a guard against buffering,
# not a proof: a first event of many one-character tokens could slip through, and the 200-token reply time is immune to
# it. Later batching only coarsens the timing (one real engine sends about 8 tokens per event, first token alone), so it
# is allowed down to one event per 20 tokens.
MIN_EVENTS_PER_TOKEN, MAX_FIRST_EVENT_SHARE = 0.05, 0.02
GOOD_FINISH = ("stop", "length")
CLAIM_PCT = 5.0  # a speed claim needs at least this gap, above the same-versus-same gap, in every round
START_TIMEOUT_S = 600
START_POLL_S = 3  # seconds between a started server's first tries (a module value so a test can shorten it)


class CouldNotMeasure(Exception):
    pass


class GateExhausted(Exception):
    """Method 4's budget gate waited past GATE_WAIT_TOTAL_S: the job stops, could not test (no report)."""


def bench_text():
    """The paragraphs of bench-text.txt (public-domain text, beside this script), in order."""
    path = Path(__file__).resolve().parent / "bench-text.txt"
    try:
        data = path.read_bytes()
    except OSError as e:
        raise CouldNotMeasure(f"the prompt text cannot be read: {e}")
    if hashlib.sha256(data).hexdigest() != BENCH_TEXT_SHA256:
        raise CouldNotMeasure(f"{path} is not the method's prompt text (its hash differs)")
    text = data.decode("utf-8")
    return [p.strip("\n") for p in text.split("\n\n") if p.strip()]


def prompt_body(size):
    """The fewest whole leading paragraphs whose joined length reaches the size's character target."""
    chosen = []
    for paragraph in bench_text():
        chosen.append(paragraph)
        body = "\n\n".join(chosen)
        if len(body) >= SIZE_CHARS[size]:
            return body
    raise CouldNotMeasure(f"{size}: bench-text.txt is shorter than {SIZE_CHARS[size]} characters")


def check_prompt_tokens(cell, size, r):
    lo, hi = PROMPT_TOKENS[size]
    if not lo <= r["prompt_tokens"] <= hi:
        raise CouldNotMeasure(f"{cell} {size}: prompt of {r['prompt_tokens']} tokens, outside {lo}-{hi}")


def post_stream(port, model, messages, max_tokens, extra=None, detail=False):
    """One greedy streamed request. Returns its tokens, time to first text, decode time and text.

    extra: more request fields (an engine's own thinking-off switch). detail: also return each text event's time (seconds after
    the request was sent) and text, which method 3 needs; method 2's rows are written without them."""
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra or {})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first = last = usage = finish = None
    text, reasoning, stamps = [], 0, []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise CouldNotMeasure(f"error in the stream: {event['error']}")
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                reasoning += sum(len(delta.get(k) or "") for k in ("reasoning", "reasoning_content", "thinking"))
                if delta.get("content"):
                    text.append(delta["content"])
                    last = time.monotonic()
                    first = first or last
                    stamps.append(last - t0)
    if first is None or not usage:
        raise CouldNotMeasure(f"no text or no usage in the stream (usage={usage})")
    if finish not in GOOD_FINISH:
        raise CouldNotMeasure(f"the stream ended with finish reason {finish!r}")
    hidden = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    if reasoning or hidden:
        raise CouldNotMeasure(f"{reasoning} characters and {hidden} tokens of reasoning with thinking off")
    result = {"prompt_tokens": usage["prompt_tokens"], "tokens": usage["completion_tokens"], "ttft": first - t0,
              "decode_s": last - first, "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
              "events": len(text), "first_event_chars": len(text[0]), "text": "".join(text)}
    if detail:
        result.update(event_times=stamps, event_texts=text, first_event_text=text[0])
    return result


def model_id(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as resp:
        return json.load(resp)["data"][0]["id"]


class Server:
    """One engine resident: started on entry once it answers, its whole process group stopped on exit."""

    def __init__(self, name, command, port, log_path, env=None, *, protect=contextlib.nullcontext):
        self.name, self.command, self.port, self.log_path = name, command, port, log_path
        self.env = env  # None: the server inherits this process's environment (method 2)
        self.protect = protect  # method 5 defers interrupts during process creation and cleanup

    def __enter__(self):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise CouldNotMeasure(f"port {self.port} is already in use")
        if not isinstance(self.command, list):
            raise CouldNotMeasure(f"{self.name}: the server command must be an argv list (fill_argv), never a shell string")
        self.proc = None
        self.log = open(self.log_path, "a")
        try:
            with self.protect():
                try:
                    self.proc = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True, env=self.env)
                except OSError as e:
                    raise CouldNotMeasure(f"{self.name} could not start: {e}")
            deadline = time.monotonic() + START_TIMEOUT_S
            while True:
                if self.proc.poll() is not None:
                    raise CouldNotMeasure(f"{self.name} exited with {self.proc.returncode} before answering; see {self.log_path}")
                try:
                    self.model = model_id(self.port)
                    post_stream(self.port, self.model, [{"role": "user", "content": "Say OK."}], 8)  # not measured
                    return self
                except Exception as e:
                    if time.monotonic() > deadline:
                        raise CouldNotMeasure(f"{self.name} did not answer in {START_TIMEOUT_S} s ({e}); see {self.log_path}")
                    time.sleep(START_POLL_S)
        except BaseException:
            if self.proc is None:
                self.log.close()
            else:
                self.__exit__()
            raise

    def group_alive(self):
        try:
            os.killpg(self.proc.pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def __exit__(self, *_):
        with self.protect():
            self.stop()

    def stop(self):
        # the whole group, even when its leader has exited: a launcher can leave the real server behind
        if self.group_alive():
            os.killpg(self.proc.pid, signal.SIGTERM)
            deadline = time.monotonic() + 30
            while self.group_alive() and time.monotonic() < deadline:
                self.proc.poll()  # reaps the leader, or it would count as alive
                time.sleep(0.2)
            if self.group_alive():
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.proc.wait()
        self.log.close()


def cold_cell(server, cell, round_no, sizes, requests, run_id, counter, out):
    for size in sizes:
        for _ in range(requests):
            counter[0] += 1
            # the first line is unique to this run and request, so no prefix is reused, even one saved to disk by an earlier run
            content = f"Run {run_id}, request {counter[0]}.\n\n" + prompt_body(size) + "\n\n" + QUESTION
            try:
                r = post_stream(server.port, server.model, [{"role": "user", "content": content}], MAX_TOKENS)
            except CouldNotMeasure:
                raise
            except Exception as e:
                raise CouldNotMeasure(f"{cell} {size}: {e}")
            check_prompt_tokens(cell, size, r)
            if r["tokens"] != MAX_TOKENS:
                raise CouldNotMeasure(f"{cell} {size}: reply of {r['tokens']} tokens, not the fixed {MAX_TOKENS}")
            if (r["events"] < MIN_EVENTS_PER_TOKEN * r["tokens"] or r["first_event_chars"] > MAX_FIRST_EVENT_SHARE * len(r["text"])
                    or r["decode_s"] <= 0):
                raise CouldNotMeasure(f"{cell} {size}: {r['events']} text events for {r['tokens']} tokens, the first holding "
                                      f"{r['first_event_chars']} of {len(r['text'])} characters, so no decode speed")
            r.update(cell=cell, size=size, round=round_no, decode_tps=(r["tokens"] - 1) / r["decode_s"])
            out.write(json.dumps(r) + "\n")
            out.flush()
            print(f"{cell} {size}: prompt {r['prompt_tokens']}, reply {r['tokens']}, first text {r['ttft']:.2f} s, "
                  f"decode {r['decode_tps']:.1f} tok/s", flush=True)


def warm_cell(server, cell, sizes, conversations, run_id, counter, out):
    """Conversations of one document and two follow-ups: turn 0 is cold, the later turns can reuse what the engine processed."""
    for size in sizes:
        for conv in range(conversations):
            counter[0] += 1
            messages = [{"role": "user", "content": f"Run {run_id}, conversation {counter[0]}.\n\n" + prompt_body(size) +
                         "\n\nSummarise this in three sentences."}]
            for turn in range(len(FOLLOW_UPS) + 1):
                try:
                    r = post_stream(server.port, server.model, messages, WARM_MAX_TOKENS)
                except CouldNotMeasure:
                    raise
                except Exception as e:
                    raise CouldNotMeasure(f"{cell} {size} warm: {e}")
                if turn == 0:
                    check_prompt_tokens(cell, size, r)
                row = {k: r[k] for k in ("prompt_tokens", "tokens", "ttft", "cached_tokens")}
                row.update(cell=cell, size=size, conversation=conv, turn=turn)
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(f"{cell} {size} warm: turn {turn}, prompt {r['prompt_tokens']}, cached {r['cached_tokens']}, "
                      f"first text {r['ttft']:.2f} s", flush=True)
                messages.append({"role": "assistant", "content": r["text"]})
                if turn < len(FOLLOW_UPS):
                    messages.append({"role": "user", "content": FOLLOW_UPS[turn]})


GENERAL_MODES = {"general-release": "release", "general-pld": "pld", "general-optin": "optin", "general-field": "field"}  # mode: run id kind
CHECKPOINTS = ("standard", "lesto")
GENERAL_MAX_TOKENS = 1024
GENERAL_REST_S = 60  # seconds between servers in method 3 (method 2 keeps 15)
DEFAULT_SET = Path(__file__).resolve().parent / "bench-sets" / "general-70"
SET_KEYS = ["id", "lang", "size", "block", "messages", "followups"]


def general_cells(config, mode, checkpoint, engine=None, optin=None):
    """The cells a general mode serves, in the order bench-config.json lists them (the first is the reference cell).

    modes.<mode> maps a key to a list of {"name", "engine", "checkpoint"}: the checkpoint's name for general-release and
    general-pld, "field" for general-field ("{engine}" in a name or engine stands for --engine), the opt-in's name for
    general-optin ("{optin}" stands for --optin). Each cell also carries its engine's "env" switches."""
    if mode not in GENERAL_MODES:
        raise ValueError(f"'{mode}' is not a general mode ({', '.join(GENERAL_MODES)})")
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"checkpoint '{checkpoint}' is not one of {', '.join(CHECKPOINTS)}")
    if (mode == "general-field") != bool(engine):
        raise ValueError("--engine goes with --mode general-field, and only with it")
    if (mode == "general-optin") != bool(optin):
        raise ValueError("--optin goes with --mode general-optin, and only with it")
    entry = (config.get("modes") or {}).get(mode)
    if entry is None:
        raise ValueError(f"mode '{mode}' is not in the config")
    key = "field" if mode == "general-field" else optin if mode == "general-optin" else checkpoint
    rows = entry.get(key)
    if not rows:
        raise ValueError(f"mode '{mode}' lists no cells for '{key}'")
    sub = lambda text: text.replace("{engine}", engine or "").replace("{optin}", optin or "")
    cells = []
    for row in rows:
        name, engine_name, cell_checkpoint = sub(row["name"]), sub(row["engine"]), sub(row["checkpoint"])
        spec = (config.get("engines") or {}).get(engine_name)
        if spec is None:
            raise ValueError(f"cell {name}: engine '{engine_name}' is not in the config")
        if cell_checkpoint != checkpoint:
            raise ValueError(f"cell {name} serves the {cell_checkpoint} checkpoint, not {checkpoint}")
        if name in [c["name"] for c in cells]:
            raise ValueError(f"cell name {name} is listed twice")
        cells.append({"name": name, "engine": engine_name, "checkpoint": cell_checkpoint, "env": dict(spec.get("env") or {})})
    return cells


def load_set(path):
    """The conversations of a set folder in file order, and the sha256 of its file."""
    file = Path(path) / "conversations.jsonl"
    try:
        data = file.read_bytes()
        convs = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as e:
        raise CouldNotMeasure(f"the set cannot be read from {file}: {e}")
    for c in convs:
        if list(c) != SET_KEYS or len(c["followups"]) != len(FOLLOW_UPS) or [m["role"] for m in c["messages"]][-1:] != ["user"]:
            raise CouldNotMeasure(f"{file}: conversation {c.get('id')} is not in the set's format")
    if not convs:
        raise CouldNotMeasure(f"{file}: the set holds no conversation")
    if len({c["id"] for c in convs}) != len(convs):
        raise CouldNotMeasure(f"{file}: a conversation id is used twice")
    return convs, hashlib.sha256(data).hexdigest()


def serve_conversation(port, model, conv, max_tokens, extra=None, texts=None):
    """Serve a conversation's turns on a running server, each turn resending the server's own earlier replies.

    Returns one TurnRecord per turn (turn counts from 1). cell is None here and set by the caller; decode_tok_s is None until the
    run's decode validity is judged. texts, a list, receives each reply's (turn, text) for the local reply file."""
    messages = [dict(m) for m in conv["messages"]]
    records = []
    for turn in range(1, len(conv["followups"]) + 2):
        r = post_stream(port, model, messages, max_tokens, extra=extra, detail=True)
        records.append({"cell": None, "block": conv["block"], "conv": conv["id"], "lang": conv["lang"], "size": conv["size"], "turn": turn,
                        "sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest(), "completion_tokens": r["tokens"],
                        "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"], "first_text_s": r["event_times"][0],
                        "reply_s": r["event_times"][-1], "events": r["events"], "first_event_text": r["first_event_text"],
                        "first_event_t": r["event_times"][0], "last_event_t": r["event_times"][-1], "decode_tok_s": None})
        if texts is not None:
            texts.append((turn, r["text"]))
        messages.append({"role": "assistant", "content": r["text"]})
        if turn <= len(conv["followups"]):
            messages.append({"role": "user", "content": conv["followups"][turn - 1]})
    return records


def default_run_id(args):
    kind = GENERAL_MODES[args.mode]
    part = {"release": args.checkpoint, "pld": args.checkpoint, "optin": args.optin, "field": args.engine}[kind]
    return f"{kind}-{part}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%MZ')}"


def general_args_problem(args):
    """What is wrong with a method 3 command line, said before anything starts; None when it is fine."""
    if args.mode not in GENERAL_MODES:
        return f"'{args.mode}' is not a general mode ({', '.join(GENERAL_MODES)})"
    if args.checkpoint not in CHECKPOINTS:
        return f"--checkpoint is required: {' or '.join(CHECKPOINTS)}"
    if (args.mode == "general-field") != bool(args.engine):
        return "--engine goes with --mode general-field, and only with it"
    if (args.mode == "general-optin") != bool(args.optin):
        return "--optin goes with --mode general-optin, and only with it"
    if not args.noise_from and not (args.mode == "general-release" and args.checkpoint == "standard"):
        return "--noise-from <run folder> is required: only the standard release job has its own noise pair"
    return None


def server_env(cell):
    """The environment a cell's server starts with: the parent's, then the engine's "env", each value's leading "~/" expanded
    (an engine home such as LiteRT-LM's LITERT_LM_DIR is written as a home-relative path in bench-config.json). The closed
    environment replaces this for Lesto servers (method 3, docs/benchmark.md, What a job serves)."""
    return dict(os.environ, **{k: os.path.expanduser(v) if v.startswith("~/") else v for k, v in cell["env"].items()})


CLOSED_ENV_KEEP = ("PATH", "HOME", "TMPDIR", "USER")
COOLDOWN_POLL_S = 2  # seconds between temperature readings while the GPU cools
BUSY_ACTIVE = 0.5  # a clock sample counts only when the GPU was at least this active
CLOCK_GAP_PCT = 1.0  # the report flags two compared cells whose block median clocks differ by more than this
MIN_DECODE_TOKENS = 20  # a turn has a decode speed only from this many completion tokens
MIN_EVENTS_PER_TOKEN_M3 = 0.25
# or this many text events after the first: an engine that streams several accepted tokens per event (LiteRT-LM's MTP sends
# about 2 to 4) still has a span of several intervals; every turn the ratio admits keeps its status
MIN_DECODE_EVENTS_AFTER_FIRST = 5
MAX_MISSING_SPEED_SHARE = 0.10


def closed_env(cell_env):
    """A Lesto server's whole environment in method 3 (docs/benchmark.md, What a job serves): four variables from the parent, the locale and the kernel-table
    switch, then the cell's own switches. A switch left in the shell never reaches a cell."""
    env = {k: os.environ[k] for k in CLOSED_ENV_KEEP if k in os.environ}
    env.update({"LC_ALL": "C", "LESTO_KERNEL_TABLE": "off"})
    env.update(cell_env or {})
    return env


MAX_REST_S = 3600  # the longest --rest accepted: a larger number is a typo, and time.sleep overflows on a huge one


def rest_seconds(text):
    """argparse type for a rest: a whole number of seconds from 0 to MAX_REST_S."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a whole number")
    if not 0 <= value <= MAX_REST_S:
        raise argparse.ArgumentTypeError(f"{value} is outside 0 to {MAX_REST_S} seconds")
    return value


def find_macmon():
    for candidate in (shutil.which("macmon"), os.path.expanduser("~/homebrew/bin/macmon"), "/opt/homebrew/bin/macmon"):
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    return None


def parse_clock_sample(line):
    """{"mhz", "active"} from one line of `macmon pipe`, or None when the line is not a sample (macmon 0.10 names the fields
    gpu_freq_mhz and gpu_active_ratio; gpu_usage as [MHz, share] is read too)."""
    try:
        j = json.loads(line)
        if "gpu_freq_mhz" in j:
            return {"mhz": float(j["gpu_freq_mhz"]), "active": float(j["gpu_active_ratio"])}
        return {"mhz": float(j["gpu_usage"][0]), "active": float(j["gpu_usage"][1])}
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def macmon_gpu_temp(macmon_path):
    """The GPU temperature (C) from one macmon sample, or None when it cannot be read."""
    try:
        p = subprocess.run([macmon_path, "pipe", "-s", "1", "-i", "250"], capture_output=True, text=True, timeout=15)
        for line in p.stdout.splitlines():
            if line.strip():
                return float(json.loads(line)["temp"]["gpu_temp_avg"])
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        pass
    return None


def cooldown(macmon_path, limit_s=60, target_c=65.0, rest_s=0, read_temp=None, sleep=time.sleep, now=time.monotonic):
    """Wait until the GPU reads target_c or lower, at most limit_s seconds. Returns {"start_c", "end_c", "waited_s"}.
    Without macmon (macmon_path None) it rests rest_s seconds and the temperatures are None. read_temp, sleep and now are
    injectable so a test reads stubbed temperatures without waiting."""
    if not macmon_path:
        sleep(rest_s)
        return {"start_c": None, "end_c": None, "waited_s": rest_s}
    read_temp = read_temp or (lambda: macmon_gpu_temp(macmon_path))
    t0 = now()
    start = end = read_temp()
    while end is not None and end > target_c:
        remaining = limit_s - (now() - t0)
        if remaining <= 0:
            break
        sleep(min(COOLDOWN_POLL_S, remaining))  # never past the deadline
        if now() - t0 >= limit_s:
            break  # no sample at or after the deadline
        end = read_temp()
    if end is None:  # macmon runs but gives no temperature: the plain rest, as without macmon
        sleep(rest_s)
    return {"start_c": start, "end_c": end, "waited_s": round(now() - t0, 1)}


class ClockSampler:
    """The GPU clock during a cell's serving. macmon streams samples into add() on a thread; set_block(label) names the serving
    in progress (None between servings: those samples are dropped); block_median_mhz(label) is the median over busy samples
    only, since an idle sample reads a low clock that says nothing about the timed work (docs/benchmark.md, The machine)."""

    def __init__(self, macmon_path):
        self.macmon_path, self.label, self.proc, self.thread = macmon_path, None, None, None
        self.samples = {}
        self.lock = threading.Lock()

    def set_block(self, label):
        with self.lock:
            self.label = label

    def add(self, sample):
        with self.lock:
            if self.label is not None and sample["active"] >= BUSY_ACTIVE:
                self.samples.setdefault(self.label, []).append(sample["mhz"])

    def block_median_mhz(self, label):
        with self.lock:
            values = self.samples.get(label)
            return statistics.median(values) if values else None

    def start(self):
        self.proc = subprocess.Popen([self.macmon_path, "pipe", "-i", "250"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)

        def read():
            for line in self.proc.stdout:
                sample = parse_clock_sample(line)
                if sample:
                    self.add(sample)
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.thread.join(timeout=5)
            self.proc = None


def clock_flag(label, mhz):
    """Why a serving's clock cannot be compared, or None."""
    return f"{label[0]} block {label[1]}: no busy GPU clock sample" if mhz is None else None


def swap_used(read=None):
    """Bytes of swap in use, from `sysctl vm.swapusage`. read, a function returning that text, is injectable."""
    text = read() if read else shell_output("sysctl -n vm.swapusage")
    m = re.search(r"used = ([0-9.]+)([KMGT])", text)
    if not m:
        raise CouldNotMeasure(f"cannot read the swap in use from '{text}'")
    return int(float(m.group(1)) * 1024 ** ("KMGT".index(m.group(2)) + 1))


def count_first_event_tokens(port, records):
    """Fill each record's first_event_tokens: its first_event_text tokenized alone through the running server's /tokenize."""
    cache = {}
    for r in records:
        text = r["first_event_text"]
        if text not in cache:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", data=json.dumps({"content": text}).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    cache[text] = len(json.load(resp)["tokens"])
            except (OSError, ValueError, KeyError, TypeError) as e:
                raise CouldNotMeasure(f"/tokenize failed: {e}")
        r["first_event_tokens"] = cache[text]


def decode_speed(rec) -> Optional[float]:
    """A turn's decode tok/s, or None when it has none: under 20 completion tokens, under 0.25 text events per token unless
    it has at least 5 text events after the first, no first event count, or no time between the first and last text event.
    (tokens after the first event) / (first to last event)."""
    tokens, first = rec["completion_tokens"], rec.get("first_event_tokens")
    if tokens < MIN_DECODE_TOKENS or first is None:
        return None
    if rec["events"] / tokens < MIN_EVENTS_PER_TOKEN_M3 and rec["events"] - 1 < MIN_DECODE_EVENTS_AFTER_FIRST:
        return None
    span = rec["last_event_t"] - rec["first_event_t"]
    return (tokens - first) / span if span > 0 else None


def cell_decode_valid(records):
    """(valid, why) for one cell's turn records, each with its decode_tok_s filled: not valid when over 10% of its turns of 20 or
    more tokens have no speed, or any block has none."""
    qualifying = [r for r in records if r["completion_tokens"] >= MIN_DECODE_TOKENS]
    missing = [r for r in qualifying if r["decode_tok_s"] is None]
    if qualifying and len(missing) > MAX_MISSING_SPEED_SHARE * len(qualifying):
        return False, f"decode: {len(missing)} of {len(qualifying)} turns of {MIN_DECODE_TOKENS} or more tokens have no decode speed"
    for block in sorted({r["block"] for r in records}):
        if not any(r["block"] == block and r["decode_tok_s"] is not None for r in records):
            return False, f"decode: block {block} has no turn with a decode speed"
    return True, "ok"


NOISE_MAX_AGE_S = 24 * 3600  # a noise source finished at most this long before the reading job started
EXACT_SCOPE_ORDER = "for this request order and prefix-cache budget"  # Exact holds for one request sequence and one cache budget (docs/benchmark.md, Exact)
EXACT_SCOPE = f"byte-identical on general-70 (English and Italian, 1k to 16k) on this machine, {EXACT_SCOPE_ORDER}"
EXACT_SCOPE_LATIN_HEAD = "English and Italian; the Latin head changes other languages' output"
LIMIT_LINE = ("LIMIT L0ref determinism not checked (no second reference cell); "
              "the S0 repeat covers the standard checkpoint only")


def machine_identity(machine):
    """The three values two runs must share to be compared: chip, GPU core count and memory in GB (None when unreadable)."""
    try:
        gb = int(machine["memory_bytes"]) >> 30
    except (ValueError, TypeError, KeyError):
        gb = None
    return {"chip": machine.get("chip"), "gpu_cores": machine.get("gpu_cores"), "memory_gb": gb}


def noise_source_problem(folder, machine, now):
    """(problem, run_id, noise_gap_pct) for a --noise-from folder. problem is None when the folder is a valid noise source for a
    job starting at now on this machine (docs/benchmark.md, Speed and the noise gap): a finished, non-smoke method 3 standard release run, at most 24 hours old,
    from the same chip, GPU core count and memory, with no clock flag, no swap flag, macmon present, determinism passed and
    S0 and S0-again not dropped."""
    folder = Path(folder)
    try:
        meta = json.loads((folder / "meta.json").read_text())
    except (OSError, ValueError):
        return f"{folder.name}: no readable meta.json", None, None
    run_id = meta.get("run_id") or folder.name
    why = None
    verdicts = meta.get("verdicts") or []
    finished = None
    try:
        finished = datetime.fromisoformat(meta["finished_utc"])
    except (KeyError, ValueError, TypeError):
        pass
    if meta.get("method") != GENERAL_METHOD_VERSION or meta.get("mode") != "general-release" or meta.get("checkpoint") != "standard":
        why = "not a method 3 general-release standard run"
    elif meta.get("smoke"):
        why = "it is a smoke run"
    elif finished is None:
        why = "the run did not finish"
    elif not 0 <= (now - finished).total_seconds() <= NOISE_MAX_AGE_S:
        why = f"it finished {finished.isoformat()}, not within the 24 hours before this job"
    else:
        for key, value in machine_identity(machine).items():
            if meta.get(key) != value:
                why = f"{key} differs: the source has {meta.get(key)}, this machine {value}"
                break
        else:
            if not meta.get("macmon"):
                why = "the run had no macmon"
            elif meta.get("clock_flags") or any(v.startswith("CLOCK FLAG") for v in verdicts):
                why = "the run has a clock flag"
            elif any((meta.get("swap_flag") or {}).values()) or any(v.startswith("SWAP FLAG") for v in verdicts):
                why = "the run has a swap flag"
            elif "DETERMINISM PASS" not in verdicts:
                why = "its determinism check did not pass"
            elif {"S0", "S0-again"} & set(meta.get("dropped") or {}):
                why = "S0 or S0-again was dropped"
            elif not isinstance(meta.get("noise_gap_pct"), (int, float)):
                why = "it records no noise gap"
    if why:
        return f"{folder}: not a valid noise source: {why}", run_id, None
    return None, run_id, float(meta["noise_gap_pct"])


def turn_keys(convs):
    """Every (conversation id, turn) of the set in set order: 210 for the full set."""
    return [(c["id"], t) for c in convs for t in range(1, len(c["followups"]) + 2)]


def reply_digest(hashes):
    return hashlib.sha256("\n".join(hashes).encode()).hexdigest()


def exact_line(cell, ref, keys, hashes, dropped, cached):
    """EXACT PASS, FAIL or NONE for one cell against its reference cell (docs/benchmark.md, Exact). hashes: {cell: {(conv, turn): sha256}};
    cached: {cell: {(conv, turn): cached tokens}}. A FAIL counts its differing turns whose cached tokens differ from the reference
    cell's: those reused other prefix-cache rows (a cache-state difference), and they still fail."""
    if not keys:
        return f"EXACT NONE {cell} (the set has no turns, so no hash was compared)"
    if cell in dropped:
        return f"EXACT NONE {cell} (dropped: {dropped[cell]})"
    if ref in dropped:
        return f"EXACT NONE {cell} (reference {ref} dropped)"
    a, b = hashes.get(cell, {}), hashes.get(ref, {})
    for name, got in ((cell, a), (ref, b)):
        if any(k not in got for k in keys):
            return f"EXACT NONE {cell} ({name} did not serve every turn)"
    differ = [k for k in keys if a[k] != b[k]]
    if not differ:
        return f"EXACT PASS {cell}"
    ca, cb = cached.get(cell, {}), cached.get(ref, {})
    unlike = sum(1 for k in differ if ca.get(k) != cb.get(k))
    return (f"EXACT FAIL {cell} ({len(differ)} of {len(keys)} differ, first at {differ[0][0]} turn {differ[0][1]}; "
            f"{unlike} of them with cached tokens unlike the reference's)")


GENERAL_70_SHA256 = "82edd95dd87a6bf99c8b20f07118169c34f83d8d3bfa6538d16ef5c3116aa791"  # the published general-70 file, also in its SOURCES.md


def published_set_sha():
    """The sha256 of the published general-70 file: a pinned constant, so a replaced file in the repository is not the published set."""
    return GENERAL_70_SHA256


def exact_scope(meta, name):
    """The scope printed beside an EXACT PASS line. It claims general-70 only when the set the run served is the published
    file (by sha256); any other set is named by its recorded identity. A cell on the Lesto checkpoint whose environment sets
    LESTO_LATIN_HEAD_OFF at all (the server turns the head off whenever the variable is present) has the full head;
    without it the Latin-script head is on, and the scope says what that changes."""
    cell = next((c for c in meta["cells"] if c["name"] == name), {})
    used = meta.get("set") or {}
    published = published_set_sha()
    if used.get("sha256") and used.get("sha256") == published:
        scope = EXACT_SCOPE
    elif used.get("sha256"):
        scope = f"byte-identical on the set '{used.get('name')}' (sha256 {used['sha256'][:12]}, {used.get('conversations')} conversations), not the published general-70, on this machine, {EXACT_SCOPE_ORDER}"
    else:
        scope = f"byte-identical on a set that was not recorded, not the published general-70, on this machine, {EXACT_SCOPE_ORDER}"
    if cell.get("checkpoint", meta.get("checkpoint")) == "lesto" and "LESTO_LATIN_HEAD_OFF" not in (cell.get("env") or {}):
        scope += "; " + EXACT_SCOPE_LATIN_HEAD
    return scope


def speed_stats(turns, cell):
    """{"median": over the cell's turns that have a decode speed, "blocks": {block: median}, "n": turns with a speed}."""
    vals, by_block = [], {}
    for t in turns:
        if t["cell"] == cell and t.get("decode_tok_s") is not None:
            vals.append(t["decode_tok_s"])
            by_block.setdefault(t["block"], []).append(t["decode_tok_s"])
    return {"median": statistics.median(vals) if vals else None, "n": len(vals), "blocks": {b: statistics.median(v) for b, v in by_block.items()}}


def speed_line(a, b, stats, gap, blocks, dropped, gap_why=None):
    """(line, faster): the speed rule of docs/benchmark.md, Speed and the noise gap: at least CLAIM_PCT higher, above the noise gap, higher in every block."""
    head = f"SPEED {a} vs {b}"
    for name in (a, b):
        if name in dropped:
            return f"{head} NONE ({name} dropped)", False
    sa, sb = stats.get(a), stats.get(b)
    if not sa or not sb or sa["median"] is None or sb["median"] is None:
        return f"{head} NONE (no decode speed)", False
    if gap is None:
        return f"{head} NONE (no noise gap" + (f": {gap_why}" if gap_why else "") + ")", False
    p = pct(sa["median"], sb["median"])
    fails = []
    if p < CLAIM_PCT:
        fails.append(f"below {CLAIM_PCT:g}%")
    if not p > gap:
        fails.append("not above the noise gap")
    lower = [str(k) for k in blocks if not (k in sa["blocks"] and k in sb["blocks"] and sa["blocks"][k] > sb["blocks"][k])]
    if lower:
        fails.append("not higher in block " + ", ".join(lower))
    line = f"{head} {p:+.1f}% gap {gap:.1f}% "
    return (line + "FASTER", True) if not fails else (f"{line}NOT FASTER ({'; '.join(fails)})", False)


def clock_flag_lines(pairs, clock_mhz, blocks):
    """One CLOCK FLAG line per block of a compared pair whose median clocks differ by more than CLOCK_GAP_PCT (docs/benchmark.md, The machine)."""
    lines = []
    for a, b in pairs:
        for k in blocks:
            ma, mb = (clock_mhz.get(a) or {}).get(str(k)), (clock_mhz.get(b) or {}).get(str(k))
            if ma is not None and mb is not None and abs(pct(ma, mb)) > CLOCK_GAP_PCT:
                lines.append(f"CLOCK FLAG block {k} {a} {ma:.0f} {b} {mb:.0f}")
    return lines


def compared_pairs(mode, checkpoint, names):
    """The cell pairs the report compares, (cell, its reference): every other cell against the first, and in the release job's
    Lesto checkpoint L1 against L0 too (the headline ratio)."""
    pairs = [(n, names[0]) for n in names[1:]]
    if mode == "general-release" and checkpoint == "lesto" and "L1" in names and "L0" in names:
        pairs.insert(0, ("L1", "L0"))
    return pairs


def general_verdicts(meta, turns, convs, det_line=None):
    """(lines, noise_gap_pct) for a method 3 run (docs/benchmark.md, Speed and the noise gap, Exact, The rows). meta holds mode, checkpoint, smoke, cells (names in order),
    dropped, macmon, clock_mhz, clock_flags, swap_flag, decode_note, noise_from and noise_gap_pct (a standard release job
    computes its own gap from S0 and S0-again); turns are the turn records, convs the set's conversations; det_line the
    determinism line the run produced (standard release only)."""
    mode, checkpoint, dropped = meta["mode"], meta["checkpoint"], meta.get("dropped") or {}
    names = [c["name"] for c in meta["cells"]]
    lines = [det_line] if det_line else []
    headline_mode = mode == "general-release" and (("S1", "S0") if checkpoint == "standard" else ("L1", "L0")) and \
        all(n in names for n in (("S1", "S0") if checkpoint == "standard" else ("L1", "L0")))
    if det_line and det_line.startswith("DETERMINISM FAIL"):
        return lines + (["HEADLINE NO (determinism)"] if headline_mode else []), None
    if meta.get("smoke"):
        return lines, None
    keys, blocks = turn_keys(convs), sorted({c["block"] for c in convs})
    hashes, cached = {}, {}
    for t in turns:
        hashes.setdefault(t["cell"], {})[(t["conv"], t["turn"])] = t["sha256"]
        cached.setdefault(t["cell"], {})[(t["conv"], t["turn"])] = t.get("cached_tokens")
    exact = {}
    if mode != "general-field":
        for name in names[1:]:
            line = exact_line(name, names[0], keys, hashes, dropped, cached)
            exact[name] = line
            lines.append(line)
            if line.startswith("EXACT PASS"):
                lines.append(f"SCOPE {name} {exact_scope(meta, name)}")
    stats = {n: speed_stats(turns, n) for n in names}
    gap = meta.get("noise_gap_pct")
    own_pair = mode == "general-release" and checkpoint == "standard" and "S0-again" in names
    pairs = compared_pairs(mode, checkpoint, names)
    flags = clock_flag_lines(pairs, meta.get("clock_mhz") or {}, blocks)
    swaps = [n for n in names if (meta.get("swap_flag") or {}).get(n)]
    gap_why = None
    if own_pair:
        # the job's own noise pair gives a gap only when the reference reproduced itself and the job has no clock or swap flag
        gap = None
        a, b = stats["S0-again"], stats[names[0]]
        if det_line != "DETERMINISM PASS":
            gap_why = "determinism not passed"
        elif swaps:
            gap_why = "swap flag"
        elif flags or meta.get("clock_flags"):
            gap_why = "clock flag"
        elif not {"S0-again", names[0]} & set(dropped) and a["median"] is not None and b["median"] is not None:
            gap = abs(pct(a["median"], b["median"]))
    speed = {}
    for a, b in pairs:
        if own_pair and a == "S0-again":
            continue
        line, faster = speed_line(a, b, stats, gap, blocks, dropped, gap_why)
        speed[(a, b)] = faster
        lines.append(line)
    lines += flags
    lines += [f"SWAP FLAG {n}" for n in swaps]
    if headline_mode:
        top, base = ("S1", "S0") if checkpoint == "standard" else ("L1", "L0")
        reasons = []
        if flags or meta.get("clock_flags"):
            reasons.append("clock flag")
        if swaps:
            reasons.append("swap flag")
        if not meta.get("macmon"):
            reasons.append("no macmon")
        if own_pair:
            if det_line != "DETERMINISM PASS":
                reasons.append("determinism")
        elif not meta.get("noise_from"):
            reasons.append("determinism")
        needed = [top] if checkpoint == "standard" else [top, base]
        for name in needed:
            if not exact.get(name, "").startswith("EXACT PASS"):
                reasons.append(f"not exact {name}")
        if not speed.get((top, base)) and not gap_why:  # a withheld gap is already listed above
            reasons.append("speed rule")
        lines.append("HEADLINE OK" if not reasons else f"HEADLINE NO ({', '.join(reasons)})")
    if mode == "general-release" and checkpoint == "lesto":
        lines.append(LIMIT_LINE)
    return lines, gap


def missing_log_lines(log_path, start, must):
    """The whole lines of must that the server log did not gain after byte offset start. A line matches when it equals the
    required text once trailing whitespace is removed; leading whitespace never matches (a request preview quotes a line indented)."""
    with open(log_path, "rb") as f:
        f.seek(start)
        lines = {line.rstrip() for line in f.read().decode("utf-8", "replace").split("\n")}  # one line per newline only (splitlines also breaks on \x0b, \x0c, U+2028 ...); trailing whitespace and \r go: an indented copy is not the line
    return [m for m in must if m not in lines]


HOT_CACHE_LINE = re.compile(r"Hot prefix cache: ENABLED \((capacity=[0-9]+, mem-cap=(?:[0-9]+\.[0-9] MB|unlimited))\)")


def logged_cache_budget(log_path, start):
    """The hot prefix cache budget a Lesto server logged after byte offset start: 'capacity=<n>, mem-cap=<MB> MB' from its whole
    line `Hot prefix cache: ENABLED (capacity=<n>, mem-cap=<MB> MB)` (docs/benchmark.md, What a job serves). Lesto may clamp the
    --prefix-cache-mem ask against free GPU memory (a cell with a drafter loads more weights), so the logged line, not the flag,
    is the budget the cell served with. A line counts only at column 0 (a request preview quotes text indented). No such line,
    more than one, or a cache that is off or SSD only raises CouldNotMeasure."""
    with open(log_path, "rb") as f:
        f.seek(start)
        lines = [line.rstrip() for line in f.read().decode("utf-8", "replace").split("\n")]
    hits = [line for line in lines if line.startswith("Hot prefix cache: ") or line.startswith("Prefix cache: ")]
    if len(hits) != 1:
        raise CouldNotMeasure(f"the server log has {len(hits)} prefix cache lines, not one 'Hot prefix cache: ENABLED (...)'")
    m = HOT_CACHE_LINE.fullmatch(hits[0])
    if not m:
        raise CouldNotMeasure(f"the server's prefix cache is not a RAM budget: '{hits[0]}'")
    return m.group(1)


def run_general(args):
    config = json.loads(Path(args.config).read_text())
    problem = general_args_problem(args)
    if problem:
        print(problem, flush=True)
        return 2
    machine = machine_state()
    own_pair = args.mode == "general-release" and args.checkpoint == "standard"
    noise_id = noise_gap = None
    if args.noise_from and own_pair:
        print("--noise-from ignored: the standard release job uses its own noise pair", flush=True)
        args.noise_from = None
    elif args.noise_from:
        problem, noise_id, noise_gap = noise_source_problem(args.noise_from, machine, datetime.now(timezone.utc))
        if problem:
            print(problem, flush=True)
            return 2
    run_id = args.run_id or default_run_id(args)
    out_dir = Path(args.out or f"bench-results/{run_id}")
    if out_dir.exists():
        print(f"{out_dir} already exists: a run never overwrites another", flush=True)
        return 2
    try:
        cells = general_cells(config, args.mode, args.checkpoint, args.engine, args.optin)
        convs, set_sha = load_set(args.set)
        if args.smoke:
            wanted = args.smoke if isinstance(args.smoke, str) else min(convs, key=lambda c: c["block"])["id"]
            if wanted not in {c["id"] for c in convs}:
                raise CouldNotMeasure(f"--smoke {wanted}: no such conversation in the set")
            convs = [c for c in convs if c["id"] == wanted]
    except (ValueError, KeyError, CouldNotMeasure) as e:
        print(e, flush=True)
        return 2
    values = {"lesto": os.path.abspath(args.lesto) if args.lesto else "", "previous": os.path.abspath(args.previous) if args.previous else ""}
    specs = {}
    for cell in cells:
        spec = config["engines"][cell["engine"]]
        path = os.path.abspath(os.path.expanduser(config["checkpoints"].get(cell["checkpoint"], "")))
        if not os.path.isdir(path):
            print(f"{cell['name']}: no checkpoint '{cell['checkpoint']}' at '{path}'", flush=True)
            return 2
        if ("{lesto}" in spec["command"] and not args.lesto) or ("{previous}" in spec["command"] and not args.previous):
            print(f"{cell['engine']} needs {'--lesto' if '{lesto}' in spec['command'] else '--previous'}", flush=True)
            return 2
        drafter_path = ""
        if spec.get("drafter"):
            named = config.get("drafters", {}).get(spec["drafter"])
            drafter_path = os.path.abspath(os.path.expanduser(named)) if named else ""
            if not named or not os.path.isdir(drafter_path):
                print(f"{cell['engine']}: drafter '{spec['drafter']}' not in the config, or no folder at '{drafter_path}'", flush=True)
                return 2
        specs[cell["name"]] = (spec, path, drafter_path)
    macmon_path = getattr(args, "macmon", None) or find_macmon()
    out_dir.mkdir(parents=True)
    blocks = sorted({c["block"] for c in convs})
    used = {cell["checkpoint"] for cell in cells}
    meta = {"method": GENERAL_METHOD_VERSION, "method_version": GENERAL_METHOD_VERSION, "run_id": run_id, "mode": args.mode, "checkpoint": args.checkpoint, "engine": args.engine, "optin": args.optin,
            "smoke": bool(args.smoke), "noise_from": noise_id, "noise_gap_pct": noise_gap, **machine_identity(machine), "macos": machine["macos"],
            "set": {"name": Path(args.set).name, "sha256": set_sha, "conversations": len(convs), "blocks": blocks},
            "max_tokens": GENERAL_MAX_TOKENS, "rest_s": args.rest, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "machine": machine, "state_start": load_state(),
            "cells": cells, "reference_cell": cells[0]["name"],
            "checkpoints": {c: {"path": config["checkpoints"][c], "fingerprint": fingerprint(os.path.expanduser(config["checkpoints"][c]))} for c in sorted(used)},
            "drafters": {}, "engines": {}, "dropped": {}, "prompt_check_skipped": [],
            "macmon": bool(macmon_path), "cooldown": [], "clock_mhz": {}, "clock_flags": [], "swap_flag": {}, "cell_state": {},
            "prefix_cache": {}}  # per Lesto cell and block, the budget its server logged (logged_cache_budget)
    if isinstance(args.smoke, str):
        meta["smoke_conversation"] = args.smoke
    commands = {}
    for cell in cells:
        spec, path, drafter_path = specs[cell["name"]]
        model_dir = out_dir / "model-dirs" / cell["checkpoint"]
        model_dir.mkdir(parents=True, exist_ok=True)
        link = model_dir / Path(path).name
        if not link.exists():
            link.symlink_to(path)
        meta["engines"].setdefault(cell["engine"], {"version": None, "command": spec["command"], "drafter": spec.get("drafter"),
                                                    "log_must": spec.get("log_must") or [], "thinking_off": spec.get("thinking_off") or {}})
    write_meta = lambda: (out_dir / "meta.json").write_text(json.dumps(scrub_home(meta), indent=1) + "\n")

    def refuse(engine, why):
        meta["refused"] = f"{engine}: {why}"
        write_meta()
        print(f"refused: {engine}: {why}", flush=True)
        return 2
    # Before any server starts: every cell's server program is an executable file, every engine states one closed version rule
    # and passes it (a Lesto engine names its commit); each cell reads it again after its rest, right before its first server
    # (serve_block). lesto_versions holds every Lesto engine's line and sha (is_lesto_engine: the build under test and a previous
    # release); lesto_version and lesto_sha are the first build under test's ({lesto}).
    for cell in cells:
        spec, path, drafter_path = specs[cell["name"]]
        try:
            commands[cell["name"]] = fill_argv(spec["command"], dict(values, model=path, model_dir=out_dir / "model-dirs" / cell["checkpoint"],
                                                                     drafter=drafter_path, port=args.port))
            check_executable(commands[cell["name"]][0])
        except CouldNotMeasure as e:
            return refuse(cell["engine"], e)
        if drafter_path:
            meta["drafters"][spec["drafter"]] = {"path": config["drafters"][spec["drafter"]], "fingerprint": fingerprint(drafter_path)}
        print(f"{cell['name']}: {shlex.join(commands[cell['name']])}", flush=True)
    meta["lesto_version"] = meta["lesto_sha"] = None
    meta["lesto_versions"] = {}
    for engine in dict.fromkeys(c["engine"] for c in cells):
        try:
            version, sha = read_engine_version(config["engines"][engine], values)
        except CouldNotMeasure as e:
            return refuse(engine, e)
        meta["engines"][engine]["version"] = version
        if is_lesto_engine(config["engines"][engine]):
            meta["lesto_versions"][engine] = {"version": version, "sha": sha}
            if meta["lesto_sha"] is None and is_lesto_command(config["engines"][engine]["command"]):
                meta["lesto_version"], meta["lesto_sha"] = version, sha  # the build under test's, never a previous release's
    write_meta()
    files = {name: open(out_dir / f"{name}.jsonl", "w") for name in ("turns", "first-events.local", "replies.local")}
    dropped, turn_one_prompts = meta["dropped"], {c["name"]: {} for c in cells}
    order = [c["name"] for c in cells]
    by_name = {c["name"]: c for c in cells}
    hashes = {c["name"]: {} for c in cells}  # reply sha256 per cell and (conversation, turn), for the determinism check
    determinism = {"applies": own_pair and "S0-again" in by_name, "fail": None, "compared": 0}

    sampler = ClockSampler(macmon_path) if macmon_path else None

    def cell_env(name):
        """Lesto servers get the closed environment, every other engine the parent's (docs/benchmark.md, What a job serves)."""
        if is_lesto_engine(specs[name][0]):
            return closed_env(by_name[name]["env"])
        return server_env(by_name[name])

    def serve_block(name, block, block_convs):
        if name in dropped:
            return
        cell, spec = by_name[name], specs[name][0]
        log_path = out_dir / f"server-{name}.log"
        log_start = log_path.stat().st_size if log_path.exists() else 0
        cool = cooldown(macmon_path, rest_s=args.rest)  # the rest applies only when no GPU temperature is read, the first start too
        if macmon_path:
            meta["cooldown"].append(dict(cell=name, block=block, **cool))
            print(f"{name}: block {block}: GPU {cool['start_c']} C before, {cool['end_c']} C after {cool['waited_s']} s", flush=True)
        if "engine_version" not in cell:
            # read again after the rest, right before the cell's first server: a version that changed since the job's own read,
            # or that no longer passes its rule, drops the cell
            try:
                version, sha = read_engine_version(spec, values)
                want = meta["engines"][cell["engine"]]["version"]
                if version != want:
                    raise CouldNotMeasure(f"the version now reads '{version}', the job started with '{want}'")
            except CouldNotMeasure as e:
                dropped[name] = f"{name}: {e}"
                write_meta()
                print(f"dropped: {name}: {e}", flush=True)
                return
            cell["engine_version"] = version
            cell["engine_version_read_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        state = meta["cell_state"].setdefault(name, {})[str(block)] = {"load_1m": load_1m()}  # read right before the server starts
        try:
            swap_before = swap_used()
            state["swap_used_before"] = swap_before
            with Server(name, commands[name], args.port, log_path, env=cell_env(name)) as server:
                print(f"{name}: block {block} ready", flush=True)
                if sampler:
                    sampler.set_block((name, block))
                for conv in block_convs:
                    texts = []
                    try:
                        records = serve_conversation(args.port, server.model, conv, GENERAL_MAX_TOKENS, extra=spec.get("thinking_off"), texts=texts)
                    except CouldNotMeasure:
                        raise
                    except Exception as e:
                        raise CouldNotMeasure(f"{name} {conv['id']}: {e}")
                    for r, (_, text) in zip(records, texts):
                        r["cell"] = name
                        hashes[name][(r["conv"], r["turn"])] = r["sha256"]
                        first = r.pop("first_event_text")
                        files["turns"].write(json.dumps(r) + "\n")
                        files["first-events.local"].write(json.dumps({"cell": name, "conv": r["conv"], "turn": r["turn"], "first_event_text": first}) + "\n")
                        files["replies.local"].write(json.dumps({"cell": name, "conv": r["conv"], "turn": r["turn"], "text": text}) + "\n")
                    for f in files.values():
                        f.flush()
                    turn_one_prompts[name][conv["id"]] = records[0]["prompt_tokens"]
                    print(f"{name} {conv['id']}: prompt {records[0]['prompt_tokens']} tokens, replies {'/'.join(str(r['completion_tokens']) for r in records)} tokens, "
                          f"first text {records[0]['first_text_s']:.2f} s", flush=True)
                if sampler:
                    sampler.set_block(None)
                    mhz = sampler.block_median_mhz((name, block))
                    meta["clock_mhz"].setdefault(name, {})[str(block)] = mhz
                    flag = clock_flag((name, block), mhz)
                    if flag:
                        meta["clock_flags"].append(flag)
                        print(f"clock flag: {flag}", flush=True)
                swap_after = swap_used()
                state["swap_used_after"] = swap_after
                if swap_after > swap_before:
                    meta["swap_flag"][name] = True
                    print(f"swap flag: {name} block {block}: swap in use grew while it served", flush=True)
                write_meta()
            missing = missing_log_lines(log_path, log_start, spec.get("log_must") or [])
            if missing:
                raise CouldNotMeasure(f"mode did not run: the server log lacks the line '{missing[0]}'")
            if is_lesto_engine(spec):
                meta["prefix_cache"].setdefault(name, {})[str(block)] = logged_cache_budget(log_path, log_start)
                write_meta()
        except CouldNotMeasure as e:
            dropped[name] = str(e)
            write_meta()
            print(f"dropped: {name}: {e}", flush=True)
        finally:
            if sampler:
                sampler.set_block(None)

    def check_determinism(round_no, block_convs):
        """Standard release job: S0-again must match S0 on every turn of the round (docs/benchmark.md, The determinism check); the first difference stops the run."""
        ref, again = order[0], "S0-again"
        if not determinism["applies"] or determinism["fail"] or ref in dropped or again in dropped:
            return
        for conv in block_convs:
            for turn_no in range(1, len(conv["followups"]) + 2):
                key = (conv["id"], turn_no)
                if key in hashes[ref] and key in hashes[again]:
                    determinism["compared"] += 1
                    if hashes[ref][key] != hashes[again][key]:
                        determinism["fail"] = (round_no, conv["id"], turn_no)
                        print(f"DETERMINISM FAIL round {round_no} conv {conv['id']} turn {turn_no}", flush=True)
                        return

    def check_round(block, block_convs):
        """A cell whose turn-1 prompt token count differs from the reference cell's for the same messages is dropped whole, and so
        is a Lesto cell whose logged prefix cache budget for the block differs from the reference cell's (docs/benchmark.md)."""
        check_determinism(blocks.index(block) + 1, block_convs)
        ref = order[0]
        if ref in dropped:
            meta["prompt_check_skipped"].append(block)
            return
        for name in order[1:]:
            for conv in block_convs:
                a, b = turn_one_prompts[name].get(conv["id"]), turn_one_prompts[ref].get(conv["id"])
                if name not in dropped and a is not None and b is not None and a != b:
                    dropped[name] = f"{name} {conv['id']}: turn-1 prompt of {a} tokens, the reference cell {ref} has {b}"
                    write_meta()
                    print(f"dropped: {name}: {dropped[name]}", flush=True)
        want = meta["prefix_cache"].get(ref, {}).get(str(block))
        for name in order[1:]:
            got = meta["prefix_cache"].get(name, {}).get(str(block))
            if name not in dropped and want is not None and got is not None and got != want:
                dropped[name] = f"{name} block {block}: prefix cache {got}, the reference cell {ref} logged {want}"
                write_meta()
                print(f"dropped: {name}: {dropped[name]}", flush=True)

    def fill_decode_speeds():
        """After the last round: one more start of the reference cell's server counts each first text event's tokens through its
        /tokenize (never during a timed round), then each turn's decode speed and each cell's decode validity are set."""
        ref = order[0]
        if ref in dropped:
            meta["decode_note"] = f"the reference cell {ref} was dropped, so no first-event token count and no decode speed"
            print(meta["decode_note"], flush=True)
            return
        turns_path, first_path = out_dir / "turns.jsonl", out_dir / "first-events.local.jsonl"
        turns = read_jsonl(turns_path)
        texts = {(f["cell"], f["conv"], f["turn"]): f["first_event_text"] for f in read_jsonl(first_path)}
        live = [t for t in turns if t["cell"] not in dropped]
        for t in live:
            t["first_event_text"] = texts[(t["cell"], t["conv"], t["turn"])]
        cooldown(macmon_path, rest_s=args.rest)  # the same rest fallback as every server start before it
        try:
            with Server(ref, commands[ref], args.port, out_dir / f"server-{ref}.log", env=cell_env(ref)):
                count_first_event_tokens(args.port, live)
        except CouldNotMeasure as e:
            meta["decode_note"] = f"first-event tokens not counted: {e}"
            print(meta["decode_note"], flush=True)
            return
        for t in live:
            del t["first_event_text"]
            t["decode_tok_s"] = decode_speed(t)
        for t in turns:
            t.setdefault("first_event_tokens", None)
        tmp = out_dir / "turns.jsonl.tmp"
        tmp.write_text("".join(json.dumps(t) + "\n" for t in turns))
        tmp.replace(turns_path)
        for name in order:
            if name not in dropped:
                ok, why = cell_decode_valid([t for t in live if t["cell"] == name])
                if not ok:
                    dropped[name] = f"{name} {why}"
                    print(f"dropped: {name}: {dropped[name]}", flush=True)

    try:
        if sampler:
            sampler.start()
        for index, block in enumerate(blocks):
            block_convs = [c for c in convs if c["block"] == block]
            shift = index % len(order)  # the order rotates each round, as in method 2
            for name in order[shift:] + order[:shift]:
                serve_block(name, block, block_convs)
            check_round(block, block_convs)
            if determinism["fail"]:
                break  # the reference is not reproducible: the run is invalid and stops at this round
    finally:
        if sampler:
            sampler.stop()
        for f in files.values():
            f.close()
    if not determinism["fail"]:
        fill_decode_speeds()
    meta["state_end"] = load_state()
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    finish_general(meta, out_dir, convs, determinism, order, dropped, args.smoke)
    write_meta()
    report = general_report(meta, read_jsonl(out_dir / "turns.jsonl"))
    (out_dir / "report.txt").write_text(report + "\n")
    print(report, flush=True)
    return 2 if dropped or determinism["fail"] else 0


def scrub_home(value):
    """meta.json never holds the home folder's path: a path under it is written with a leading ~."""
    home = os.path.expanduser("~")
    if isinstance(value, str):
        return value.replace(home, "~") if len(home) > 1 else value
    if isinstance(value, dict):
        return {k: scrub_home(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_home(v) for v in value]
    return value


def finish_general(meta, out_dir, convs, determinism, order, dropped, smoke):
    """After the last round: the verdict lines, the per-cell records and reply-hashes.json, all into meta (the caller writes it)."""
    turns = [t for t in read_jsonl(out_dir / "turns.jsonl") if t["cell"] not in dropped]
    det_line = None
    if determinism["applies"]:
        if determinism["fail"]:
            det_line = "DETERMINISM FAIL round {} conv {} turn {}".format(*determinism["fail"])
        elif order[0] in dropped or "S0-again" in dropped:
            det_line = f"DETERMINISM NONE ({order[0]} or S0-again dropped)"
        elif not determinism.get("compared"):
            det_line = "DETERMINISM NONE (no turn was compared)"
        else:
            det_line = "DETERMINISM PASS"
    meta["determinism"] = det_line
    lines, gap = general_verdicts(meta, turns, convs, det_line)
    if determinism["applies"] and not (det_line or "").startswith("DETERMINISM FAIL"):
        meta["noise_gap_pct"] = gap
    meta["verdicts"] = lines
    keys = turn_keys(convs)
    complete = {}
    for cell in meta["cells"]:
        name = cell["name"]
        got = {(t["conv"], t["turn"]): t["sha256"] for t in turns if t["cell"] == name}
        complete[name] = name not in dropped and all(k in got for k in keys)
        stats = speed_stats(turns, name)
        cell.update({"checkpoint_fingerprint": meta["checkpoints"][cell["checkpoint"]]["fingerprint"],
                     "flags": meta["engines"][cell["engine"]]["command"], "dropped": dropped.get(name),
                     "swap_flag": bool(meta["swap_flag"].get(name)), "clock_mhz": meta["clock_mhz"].get(name, {}),
                     "decode_median": stats["median"], "turns_with_speed": stats["n"], "complete": complete[name]})
        spec_drafter = meta["engines"][cell["engine"]].get("drafter")
        cell["drafter_fingerprint"] = (meta["drafters"].get(spec_drafter) or {}).get("fingerprint") if spec_drafter else None
        if not (smoke or determinism["fail"]) and complete[name]:
            ordered = [got[k] for k in keys]
            meta.setdefault("_reply_hashes", {})[name] = {"hashes": ordered, "digest": reply_digest(ordered)}
    written = meta.pop("_reply_hashes", {})
    if written:
        (out_dir / "reply-hashes.json").write_text(json.dumps(written, indent=1) + "\n")


def fingerprint(path):
    """The name and content of every file, weights included, so any changed checkpoint is noticed."""
    h = hashlib.sha256()
    root = Path(path)
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        h.update(f"{f.relative_to(root)}\n".encode())
        with open(f, "rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


def is_lesto_command(command):
    """True for an engine whose server command starts with {lesto}: the build under test (docs/benchmark.md, What a job serves)."""
    return command.lstrip().startswith("{lesto}")


LESTO_VERSION_PREFIX = "lesto "  # src/version.zig writeReport: "lesto <version> (base mlx-serve <base>)"


def is_lesto_engine(spec):
    """True for a Lesto engine, the build under test or a previous release, decided by its closed version rule alone:
    version_prefix "lesto ", whose release word must carry -<sha>. A Lesto engine gets the closed server environment and is
    recorded under lesto_versions (method 3) or as lesto_version and lesto_sha (quality). An engine whose command starts with
    {lesto} or {previous} must state this rule (version_rule refuses it otherwise)."""
    return spec.get("version_prefix") == LESTO_VERSION_PREFIX


def uses_lesto_placeholder(spec):
    command = (spec.get("command") or "").lstrip()
    return command.startswith("{lesto}") or command.startswith("{previous}")


# The release word: three or four dot-separated digit runs. Each repeated group starts with a literal dot, so a match has one way
# through: no ambiguous repeat, so fullmatch runs in linear time on any input. The sha suffix is 7 to 40 lower-case hex characters.
RELEASE_WORD = re.compile(r"[0-9]+(?:\.[0-9]+){2,3}")
SHA_WORD = re.compile(r"[0-9a-f]{7,40}")
PACKAGE_VERSION_CODE = "import importlib.metadata as m, sys; print(m.version(sys.argv[1]))"


def fill_argv(template, values):
    """A command template as an argv list: split once, then each placeholder filled inside its own argument, so a filled path
    with spaces or an apostrophe stays one argument and is never parsed by a shell or by shlex. A leading ~ in the program is
    expanded."""
    try:
        argv = [fill(token, values) for token in shlex.split(template)]
    except ValueError as e:
        raise CouldNotMeasure(f"the command template cannot be split: {e}")
    if not argv:
        raise CouldNotMeasure("the command is empty")
    argv[0] = os.path.expanduser(argv[0])
    return argv


def check_executable(program):
    """CouldNotMeasure unless program is an executable file: a path when it holds a slash, else a name found on PATH."""
    found = program if "/" in program else shutil.which(program)
    if not found or not os.path.isfile(found) or not os.access(found, os.X_OK):
        raise CouldNotMeasure(f"'{program}' is not an executable file")


def version_rule(spec):
    """The engine's one version rule: ("prefix", <prefix>) or ("package", <absolute python>, <dist>). CouldNotMeasure when the
    engine states no rule or two, or a malformed one; a Lesto engine's rule must be version_prefix."""
    has_prefix, has_package = "version_prefix" in spec, "version_package" in spec
    if has_prefix == has_package:
        raise CouldNotMeasure("the engine must state exactly one version rule, version_prefix or version_package")
    if has_prefix:
        prefix = spec["version_prefix"]
        if not isinstance(prefix, str) or not prefix.endswith(" ") or not prefix.strip() or not isinstance(spec.get("version"), str):
            raise CouldNotMeasure("version_prefix must be a word followed by one space, beside a version command")
        if uses_lesto_placeholder(spec) and prefix != LESTO_VERSION_PREFIX:
            raise CouldNotMeasure(f"an engine served from {{lesto}} or {{previous}} must state version_prefix '{LESTO_VERSION_PREFIX}'")
        return ("prefix", prefix)
    if uses_lesto_placeholder(spec):
        raise CouldNotMeasure(f"an engine served from {{lesto}} or {{previous}} must state version_prefix '{LESTO_VERSION_PREFIX}'")
    package = spec["version_package"]
    if not (isinstance(package, dict) and set(package) == {"python", "dist"} and all(isinstance(v, str) and v for v in package.values())):
        raise CouldNotMeasure("version_package must be {\"python\": <absolute path>, \"dist\": <name>}")
    python = os.path.expanduser(package["python"])
    if not os.path.isabs(python):
        raise CouldNotMeasure(f"version_package's python '{package['python']}' is not an absolute path")
    return ("package", python, package["dist"])


def version_stdout(argv, env=None):
    """The whole stdout of a version command run as argv (no shell), unstripped; CouldNotMeasure when it cannot run, runs over
    60 s or exits non-zero."""
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=60, env=env)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        raise CouldNotMeasure(f"the version command could not run: {e}")
    if p.returncode != 0:
        raise CouldNotMeasure(f"the version command exited with {p.returncode}")
    return p.stdout


def release_and_sha(word, sha_required):
    """(release, sha or None) of a version word; CouldNotMeasure unless it is a release word, followed by -<sha> exactly when
    sha_required."""
    release, sha = word, None
    if sha_required:
        release, dash, sha = word.rpartition("-")
        if not dash or not SHA_WORD.fullmatch(sha):
            raise CouldNotMeasure(f"the version '{word}' carries no commit sha: build Lesto with -Dversion=<version>-<sha>")
    if not RELEASE_WORD.fullmatch(release):
        raise CouldNotMeasure(f"'{release}' is not a release number (three or four dot-separated numbers)")
    return release, sha


def read_engine_version(spec, values):
    """(the version recorded for an engine, its commit sha or None), by the engine's one closed rule (docs/benchmark.md, Other
    engines); CouldNotMeasure when the rule is missing, doubled or malformed, the command fails, or the version is empty or not
    recognised. The output is split on newline characters only.
    - version_prefix <prefix>: the one line of the "version" command's stdout that starts with <prefix>, whose next word (up to
      a space or the line's end) is a release word, with -<sha> for a Lesto engine; recorded as that line.
    - version_package: the venv python, run with -I and an empty environment, prints the distribution's installed version, one
      release word and a newline; recorded as "<dist> <version>"."""
    rule = version_rule(spec)
    if rule[0] == "prefix":
        prefix = rule[1]
        lines = [line for line in version_stdout(fill_argv(spec["version"], values)).split("\n") if line.startswith(prefix)]
        if len(lines) != 1:
            raise CouldNotMeasure(f"the version command printed {len(lines)} lines starting '{prefix}', not one version line")
        _, sha = release_and_sha(lines[0][len(prefix):].split(" ", 1)[0], is_lesto_engine(spec))
        return lines[0], sha
    _, python, dist = rule
    text = version_stdout([python, "-I", "-c", PACKAGE_VERSION_CODE, dist], env={})
    if text.count("\n") != 1 or not text.endswith("\n"):
        raise CouldNotMeasure(f"the installed {dist} reports '{text.strip()}', not one version line")
    release_and_sha(text[:-1], False)
    return f"{dist} {text[:-1]}", None


def method2_version(spec, values):
    """Method 2's version record, which never refuses a run: the closed rule's reading, or why it could not be read."""
    try:
        return read_engine_version(spec, values)[0]
    except CouldNotMeasure as e:
        return f"(not read: {e})"


def shell_output(command, keep=3):
    """A fixed system command's stdout (sysctl), its first keep lines."""
    try:
        p = subprocess.run(shlex.split(command), capture_output=True, text=True, timeout=60)
        return "\n".join(p.stdout.strip().splitlines()[:keep]) or f"(exit {p.returncode}, no output)"
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return f"(could not run: {e})"


def gpu_cores():
    try:
        p = subprocess.run(["system_profiler", "SPDisplaysDataType", "-json"], capture_output=True, text=True, timeout=60)
        return str(json.loads(p.stdout)["SPDisplaysDataType"][0]["sppci_cores"])
    except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
        return "unknown"


def machine_state():
    sysctl = lambda k: shell_output(f"sysctl -n {k}")
    return {"chip": sysctl("machdep.cpu.brand_string"), "gpu_cores": gpu_cores(), "memory_bytes": sysctl("hw.memsize"), "macos": platform.mac_ver()[0]}


def load_1m():
    """The one-minute load average, or None when the machine does not give one."""
    try:
        return round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        return None


def load_state():
    sysctl = lambda k: shell_output(f"sysctl -n {k}")
    return {"load": sysctl("vm.loadavg"), "swap": sysctl("vm.swapusage")}


def fill(template, values):
    for k, v in values.items():
        template = template.replace("{" + k + "}", str(v))
    return template


def stop_on_signal(signum, _frame):
    sys.exit(128 + signum)  # unwinds through Server.__exit__, so no server outlives the run


def run(args):
    signal.signal(signal.SIGTERM, stop_on_signal)
    signal.signal(signal.SIGINT, stop_on_signal)
    if getattr(args, "set", None) is None:
        args.set = str(DEFAULT_SET_80 if args.mode in UNIT_MODES else DEFAULT_SET)
    if args.mode in UNIT_MODES:
        args.rest = GENERAL_REST_S if args.rest is None else args.rest  # without macmon, the one wait before the first server
        return run_units(args)
    if args.mode.startswith("general-"):
        args.rest = GENERAL_REST_S if args.rest is None else args.rest
        return run_general(args)
    args.rest = 15 if args.rest is None else args.rest
    config = json.loads(Path(args.config).read_text())
    mode = config["modes"][args.mode]
    out_dir = Path(args.out or f"bench-results/{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{args.mode}")
    if out_dir.exists():
        print(f"{out_dir} already exists: a run never overwrites another", flush=True)
        return 2
    values = {"lesto": os.path.abspath(args.lesto) if args.lesto else "", "previous": os.path.abspath(args.previous) if args.previous else ""}
    cells = {}
    for engine, checkpoint in mode["cold"] + mode["warm"]:
        spec = config["engines"].get(engine)
        path = os.path.abspath(os.path.expanduser(config["checkpoints"].get(checkpoint, "")))
        if not spec or not os.path.isdir(path):
            print(f"{engine}/{checkpoint}: engine not in the config, or no checkpoint at '{path}'", flush=True)
            return 2
        if ("{lesto}" in spec["command"] and not args.lesto) or ("{previous}" in spec["command"] and not args.previous):
            print(f"{engine} needs {'--lesto' if '{lesto}' in spec['command'] else '--previous'}", flush=True)
            return 2
        drafter_path = ""
        if spec.get("drafter"):
            named = config.get("drafters", {}).get(spec["drafter"])
            drafter_path = os.path.abspath(os.path.expanduser(named)) if named else ""
            if not named or not os.path.isdir(drafter_path):
                print(f"{engine}: drafter '{spec['drafter']}' not in the config, or no folder at '{drafter_path}'", flush=True)
                return 2
        cells[f"{engine}/{checkpoint}"] = (spec, path, checkpoint, drafter_path)
    try:
        bench_text()  # before any server starts
    except CouldNotMeasure as e:
        print(e, flush=True)
        return 2
    out_dir.mkdir(parents=True)
    # some engines read a folder of model folders: {model_dir} is one holding only this checkpoint
    rounds, requests, sizes = (1, 1, ["1k"]) if args.smoke else (ROUNDS, REQUESTS, list(SIZES))
    meta = {"method_version": METHOD_VERSION, "mode": args.mode, "smoke": args.smoke, "rounds": rounds, "requests": requests, "sizes": sizes, "conversations": 1 if args.smoke else WARM_CONVERSATIONS, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "machine": machine_state(), "state_start": load_state(),
            "checkpoints": {c: {"path": os.path.expanduser(p), "fingerprint": fingerprint(os.path.expanduser(p))} for c, p in config["checkpoints"].items()
                            if any(k.split("/")[1] == c for k in cells)},
            "drafters": {}, "engines": {}, "cold_cells": ["/".join(c) for c in mode["cold"]], "warm_cells": ["/".join(c) for c in mode["warm"]],
            "compare_to": mode.get("compare_to"), "noise_pair": mode.get("noise_pair"), "dropped": {}, "dropped_warm": {}}
    commands = {}
    for cell, (spec, path, checkpoint, drafter_path) in cells.items():
        model_dir = out_dir / "model-dirs" / checkpoint
        model_dir.mkdir(parents=True, exist_ok=True)
        link = model_dir / Path(path).name
        if not link.exists():
            link.symlink_to(path)
        try:
            commands[cell] = fill_argv(spec["command"], dict(values, model=path, model_dir=model_dir, drafter=drafter_path, port=args.port))
            check_executable(commands[cell][0])
        except CouldNotMeasure as e:
            print(f"refused: {cell}: {e}", flush=True)
            return 2
        if drafter_path:
            meta["drafters"][spec["drafter"]] = {"path": drafter_path, "fingerprint": fingerprint(drafter_path)}
        print(f"{cell}: {shlex.join(commands[cell])}", flush=True)
        engine = cell.split("/")[0]
        meta["engines"].setdefault(engine, {"version": method2_version(spec, values), "command": spec["command"]})
    write_meta = lambda: (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    write_meta()
    run_id, counter = int(time.time()), [0]
    conversations = meta["conversations"]
    order = meta["cold_cells"]
    rows = open(out_dir / "cold.jsonl", "w")
    warm_rows = open(out_dir / "warm.jsonl", "w")

    def attempt(cell, kind, body, dropped):
        if cell in dropped:
            return
        try:
            with Server(cell, commands[cell], args.port, out_dir / f"server-{cell.replace('/', '-')}.log") as server:
                print(f"{cell}: {kind} ready", flush=True)
                body(server)
        except CouldNotMeasure as e:
            dropped[cell] = str(e)
            write_meta()
            print(f"dropped: {cell}: {e}", flush=True)
        time.sleep(args.rest)

    for round_no in range(rounds):
        turn = round_no % len(order)  # the order rotates, so no engine always follows the same one
        for cell in order[turn:] + order[:turn]:
            attempt(cell, f"round {round_no + 1}", lambda s, c=cell, r=round_no: cold_cell(s, c, r, sizes, requests, run_id, counter, rows), meta["dropped"])
    for cell in meta["warm_cells"]:
        attempt(cell, "warm", lambda s, c=cell: warm_cell(s, c, sizes, conversations, run_id, counter, warm_rows), meta["dropped_warm"])
    rows.close()
    warm_rows.close()
    meta["state_end"] = load_state()
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    write_meta()
    report_text = report_run(out_dir)
    (out_dir / "report.md").write_text(report_text + "\n")
    print(report_text, flush=True)
    return 2 if meta["dropped"] or meta["dropped_warm"] else 0


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()] if os.path.exists(path) else []


def load_run(path):
    """A dropped cell's rows stay on disk but are never scored, even those written before it failed."""
    run_dir = Path(path)
    meta = json.loads((run_dir / "meta.json").read_text())
    return {"meta": meta, "cold": [r for r in read_jsonl(run_dir / "cold.jsonl") if r["cell"] not in meta["dropped"]],
            "warm": [r for r in read_jsonl(run_dir / "warm.jsonl") if r["cell"] not in meta["dropped_warm"]]}


def is_result(meta):
    return bool(meta.get("finished_utc")) and not meta.get("smoke")


def median(rows, key):
    return statistics.median(r[key] for r in rows)


def cold_summary(data, cell, size):
    rows = [r for r in data["cold"] if r["cell"] == cell and r["size"] == size]
    if not rows:
        return None
    return {"n": len(rows), "decode": median(rows, "decode_tps"), "ttft": median(rows, "ttft"),
            "reply": statistics.median(r["ttft"] + r["decode_s"] for r in rows),
            "rounds": {k: statistics.median(r["decode_tps"] for r in rows if r["round"] == k) for k in sorted({r["round"] for r in rows})}}


def cold_complete(data, summary):
    return summary["n"] == data["meta"]["rounds"] * data["meta"]["requests"]


def warm_summary(data, cell, size):
    rows = [r for r in data["warm"] if r["cell"] == cell and r["size"] == size]
    first, later = [r for r in rows if r["turn"] == 0], [r for r in rows if r["turn"] > 0]
    if not first or not later:
        return None
    cached = [r["cached_tokens"] / r["prompt_tokens"] for r in later if r["cached_tokens"] is not None]
    if len(rows) != data["meta"]["conversations"] * (len(FOLLOW_UPS) + 1):
        return None
    return {"n": len(later), "first": median(first, "ttft"), "later": median(later, "ttft"), "cached": statistics.median(cached) if cached else None}


def pct(new, old):
    return 100.0 * (new - old) / old


def noise_gap(data, size="1k"):
    """The same-versus-same gap in percent: the largest over the checkpoints that ran the noise pair, None when none did."""
    pair = data["meta"].get("noise_pair")
    gaps = []
    if pair:
        for checkpoint in {c.split("/")[1] for c in data["meta"]["cold_cells"]}:
            a, b = (cold_summary(data, f"{e}/{checkpoint}", size) for e in pair)
            if a and b and cold_complete(data, a) and cold_complete(data, b):
                gaps.append(abs(pct(a["decode"], b["decode"])))
    return max(gaps) if gaps else None


def claims(data, size="1k"):
    """The written rule: faster only at CLAIM_PCT or more, above the same-versus-same gap, in every round, on a shared checkpoint."""
    if not is_result(data["meta"]):
        return []
    base = data["meta"].get("compare_to")
    pair = data["meta"].get("noise_pair") or []
    floor = noise_gap(data, size)
    lines = []
    for cell in data["meta"]["cold_cells"]:
        engine, checkpoint = cell.split("/")
        mine = cold_summary(data, f"{base}/{checkpoint}", size)
        other = cold_summary(data, cell, size)
        if engine == base or engine in pair or not mine or not other:
            continue
        if floor is None:
            lines.append(f"- {cell}: no same-versus-same run, no claim")
            continue
        gap = pct(mine["decode"], other["decode"])
        if not cold_complete(data, mine) or not cold_complete(data, other):
            lines.append(f"- {cell}: {other['n']} and {mine['n']} requests, not the full count, no claim")
            continue
        every_round = set(mine["rounds"]) == set(other["rounds"]) and all(mine["rounds"][k] > other["rounds"][k] for k in mine["rounds"])
        ok = gap >= CLAIM_PCT and gap > floor and every_round
        lines.append(f"- {base} against {cell}: {gap:+.1f}%, same-versus-same {floor:.1f}%, every round: {'yes' if every_round else 'no'}: "
                     + ("faster" if ok else "no claim"))
    return lines


def general_report(meta, turns=None):
    """The method 3 report: what ran, one row per cell, then the verdict lines (report.txt holds exactly this)."""
    flag = " (SMOKE: not a result)" if meta.get("smoke") else "" if meta.get("finished_utc") else " (UNFINISHED: not a result)"
    out = [f"# Bench report: {meta['run_id']}{flag}", "",
           f"Method {meta['method']}, {meta['mode']}, {meta['checkpoint']} checkpoint; {meta['chip']}, {meta['gpu_cores']} GPU cores, {meta['memory_gb']} GB, macOS {meta['macos']}.",
           f"Started {meta['started_utc']}, finished {meta.get('finished_utc')}; Lesto {meta.get('lesto_version')}.", "",
           "| Cell | Engine | Decode tok/s | Turns with a speed | Complete |", "|---|---|---:|---:|---|"]
    for c in meta["cells"]:
        median = c.get("decode_median")
        out.append(f"| {c['name']} | {c['engine']} | {'-' if median is None else format(median, '.1f')} | {c.get('turns_with_speed', 0)} | {'yes' if c.get('complete') else 'NO'} |")
    out += [""] + (meta.get("verdicts") or ["SMOKE: no verdicts" if meta.get("smoke") else "no verdicts"])
    if meta.get("dropped"):
        out += ["", "Not measured:"] + [f"- {n}: {why}" for n, why in meta["dropped"].items()]
    if meta.get("decode_note"):
        out += ["", meta["decode_note"]]
    return "\n".join(out)


def compare_hashes(run_dir, reference_path):
    """(exit code, text): per cell of the run's reply-hashes.json, SAME DIGEST or DIFFER <cell> <n turns> against the reference file."""
    try:
        mine = json.loads((Path(run_dir) / "reply-hashes.json").read_text())
        ref = json.loads(Path(reference_path).read_text())
    except (OSError, ValueError) as e:
        return 2, f"cannot read the hashes: {e}"
    out = []
    for cell, got in mine.items():
        want = ref.get(cell)
        if want is None:
            out.append(f"NOT IN REFERENCE {cell}")
        elif got["hashes"] == want["hashes"] and got["digest"] == want["digest"]:
            out.append(f"SAME DIGEST {cell}")
        else:
            n = sum(1 for a, b in zip(got["hashes"], want["hashes"]) if a != b) + abs(len(got["hashes"]) - len(want["hashes"]))
            out.append(f"DIFFER {cell} {max(n, 1)}")
    missing = [cell for cell in ref if cell not in mine]
    out += [f"MISSING IN RUN {cell}" for cell in missing]
    if not out:
        return 0, "no cell in the run's reply-hashes.json"
    return (1 if missing else 0), "\n".join(out)


def report_run(path):
    head = json.loads((Path(path) / "meta.json").read_text())
    if head.get("method") == UNITS_METHOD_VERSION:
        return "\n".join(units_report(path))
    if head.get("method") == GENERAL_METHOD_VERSION:
        return general_report(head)
    data = load_run(path)
    meta = data["meta"]
    out = [f"# Bench report: {meta['mode']}, {meta['started_utc']}" + (" (SMOKE: not a result)" if meta.get("smoke") else "") + ("" if meta.get("finished_utc") else " (UNFINISHED: not a result)"), "",
           f"Method {meta['method_version']}; {meta['machine']['chip']}, {meta['machine']['gpu_cores']} GPU cores, {int(meta['machine']['memory_bytes']) >> 30} GB, macOS {meta['machine']['macos']}.", "",
           "| Cell | Prompt | Requests | Decode tok/s | First text s | 200-token reply s |", "|---|---|---:|---:|---:|---:|"]
    for cell in meta["cold_cells"]:
        summaries = [(size, cold_summary(data, cell, size)) for size in SIZES]
        if not any(s for _, s in summaries):
            out.append(f"| {cell} | not measured | | | | |")
        for size, s in summaries:
            if s:
                out.append(f"| {cell} | {size} | {s['n']}{'' if cold_complete(data, s) else ' (INCOMPLETE)'} | {s['decode']:.1f} | {s['ttft']:.2f} | {s['reply']:.2f} |")
    warm_lines = []
    for cell in meta["warm_cells"]:
        for size in SIZES:
            s = warm_summary(data, cell, size)
            if s:
                share = "not reported" if s["cached"] is None else f"{100 * s['cached']:.0f}%"
                warm_lines.append(f"| {cell} | {size} | {s['first']:.2f} | {s['later']:.2f} | {share} |")
    if warm_lines:
        out += ["", "| Cell | Prompt | First turn, first text s | Later turns, first text s | Later turns, cached |", "|---|---|---:|---:|---:|"] + warm_lines
    verdicts = claims(data)
    if verdicts:
        out += ["", f"Speed claims at 1k (rule: {CLAIM_PCT:g}% or more, above the same-versus-same gap, in every round):"] + verdicts
    if meta["dropped"] or meta["dropped_warm"]:
        out += ["", "Not measured:"] + [f"- {c}: {why}" for c, why in meta["dropped"].items()] + [f"- {c}, conversations: {why}" for c, why in meta["dropped_warm"].items()]
    out += ["", "Versions:"] + [f"- {e}: {v['version'].splitlines()[0]}" for e, v in meta["engines"].items()]
    return "\n".join(out)


def compare_runs(old_path, new_path):
    """Returns (comparable, text). Runs of different machines or methods are not compared; a changed checkpoint skips its cells."""
    old, new = load_run(old_path), load_run(new_path)
    problems = []
    if old["meta"]["method_version"] != new["meta"]["method_version"]:
        problems.append(f"method {old['meta']['method_version']} against {new['meta']['method_version']}")
    for k in ("chip", "gpu_cores", "memory_bytes"):
        if old["meta"]["machine"][k] != new["meta"]["machine"][k]:
            problems.append(f"{k}: {old['meta']['machine'][k]} against {new['meta']['machine'][k]}")
    if not is_result(old["meta"]) or not is_result(new["meta"]):
        problems.append("a smoke or unfinished run is not a result")
    if problems:
        return False, "NOT COMPARABLE: " + "; ".join(problems)
    out = []
    if old["meta"]["machine"]["macos"] != new["meta"]["machine"]["macos"]:
        out.append(f"Note: macOS changed, {old['meta']['machine']['macos']} to {new['meta']['machine']['macos']}.")
    floor = noise_gap(new)
    out.append("Same-versus-same gap in the new run: " + (f"{floor:.1f}%" if floor is not None else "not measured") + ".")
    out += ["", "| Cell | Prompt | Measure | Old | New | Change |", "|---|---|---|---:|---:|---:|"]
    old_prints, new_prints = old["meta"]["checkpoints"], new["meta"]["checkpoints"]
    skipped = set()
    for cell in new["meta"]["cold_cells"] + new["meta"]["warm_cells"]:
        checkpoint = cell.split("/")[1]
        if checkpoint in old_prints and checkpoint in new_prints and old_prints[checkpoint]["fingerprint"] != new_prints[checkpoint]["fingerprint"]:
            skipped.add(checkpoint)
    seen, incomplete = set(), set()
    for cell in new["meta"]["cold_cells"]:
        if cell.split("/")[1] in skipped or cell in seen:
            continue
        seen.add(cell)
        for size in SIZES:
            a, b = cold_summary(old, cell, size), cold_summary(new, cell, size)
            if a and b and not (cold_complete(old, a) and cold_complete(new, b)):
                incomplete.add(cell)
            elif a and b:
                for key, label, unit in (("decode", "decode tok/s", ".1f"), ("ttft", "first text s", ".2f"), ("reply", "200-token reply s", ".2f")):
                    out.append(f"| {cell} | {size} | {label} | {a[key]:{unit}} | {b[key]:{unit}} | {pct(b[key], a[key]):+.1f}% |")
    for cell in new["meta"]["warm_cells"]:
        if cell.split("/")[1] in skipped:
            continue
        for size in SIZES:
            a, b = warm_summary(old, cell, size), warm_summary(new, cell, size)
            if a and b:
                out.append(f"| {cell} | {size} | later-turn first text s | {a['later']:.2f} | {b['later']:.2f} | {pct(b['later'], a['later']):+.1f}% |")
    if skipped:
        out += ["", "Skipped, the checkpoint changed between the runs: " + ", ".join(sorted(skipped)) + "."]
    if incomplete:
        out += ["", "Skipped, missing measurements: " + ", ".join(sorted(incomplete)) + "."]
    changed = [e for e, v in new["meta"]["engines"].items() if e in old["meta"]["engines"] and v.get("command") != old["meta"]["engines"][e].get("command")]
    if changed:
        out += ["", "Note: the start command changed for " + ", ".join(sorted(changed)) + "; check that its settings did not."]
    out += ["", "Versions, old to new:"]
    for engine, v in new["meta"]["engines"].items():
        before = old["meta"]["engines"].get(engine, {}).get("version", "(not in the old run)")
        out.append(f"- {engine}: {before.splitlines()[0]} to {v['version'].splitlines()[0]}")
    return True, "\n".join(out)


# ---- method 4: paired serving units (docs/benchmark.md, Method 4) -----------------------------------------------------------
#
# Every cell serves the same units, each from its own fresh server, back to back in an ABBA order; a turn's change is
# 100 x (C - R) / R on decode tok/s; a line's set change is the 40% trimmed mean of each serving-order group, averaged equally,
# its interval a unit bootstrap within the order groups; the floor comes from a method A/A job (R against R2) read with
# --noise-from. Clock and power guards flag a unit, which is served again in retry rounds.

UNITS_METHOD_VERSION = 4
UNIT_MODES = {"units-aa": "aa", "units-pair": "pair"}  # mode: run id kind
DEFAULT_SET_80 = Path(__file__).resolve().parent / "bench-sets" / "general-80"
GENERAL_80_SHA256 = "4a6aae163cd82404ca833fabd8314ecb4b9e081767430d7dee33b9fca9eef4a1"  # general-80/conversations.jsonl (build_general80.py)
SET_80_KEYS = ["id", "lang", "size", "unit", "messages", "followups"]
UNIT_COUNT = 40  # three 16k units then one mixed unit, ten times (docs/benchmark.md, Method 4, The units)
MIXED_UNITS, UNITS_16K = 10, 30
MIXED_SHAPE = (("1k", 3), ("8k", 2))  # a mixed unit: the next 3 1k, then the next 2 8k conversations of its language
PER_LANG = {"1k": 15, "8k": 10, "16k": 15}  # conversations of each size in each language
KINDS = ("mixed", "16k")
KIND_CONTEXTS = {"mixed": ("1k", "8k"), "16k": ("16k",)}
CONTEXTS = ("1k", "8k", "16k")
PARTS = ("all", "cold", "warm")
TRIM = 0.4
BOOT_DRAWS, BOOT_LO, BOOT_HI = 2000, 49, 1949  # order statistics of the sorted draws: the 2.5% and 97.5% points
FLOOR_MIN = 0.10  # the method's minimum floor, one value for every length
PAIRED_SHARE = 0.90  # a line gives a verdict only when at least this share of its eligible turns is paired
AA_KEEP_SHARE = 0.85  # a job keeps a context length when at least this share of its units is kept (a candidate: and the drop certificate)
ARM_FLAG_P = 0.05  # revision 2: a candidate job's clock flags falling on one arm at this sign-test p or under void its verdicts
NULL_FACTOR_MAX = 1.75  # the null check's spread-factor gate (an A/A run read as a candidate reads about 1.2 to 1.4)
MAX_RETRY_SERVINGS = 16  # revision 2: retries in rounds, at most this many servings in all
FIRST_16K_UNITS = 20  # the A/A job's `16k (first 20 units)` line
COOL_LIMIT_S = 600  # the one wait for a GPU at 65 C or lower, before the first server
POWER_CAP_MW, POWER_CAP_SHARE = 40000, 0.5
POWER_CLIENT, POWER_DETAILS = 2, 0
POWER_LOOKBACK_S = 24 * 3600
POWER_CHIPS = ("Apple M4 Pro",)  # chips whose unified log is known to carry the CPMS record
POWER_LOG_DELAY_S = 180  # log show can deliver CPMS records about two minutes after their timestamps
# Allow 900 s for every log show: a timeout can cost the job its power flags. Measured reads on the M4 Pro
# never approached that limit: 19 in-job reads over 25 to 27 h took at most 67.1 s, and a 72 h read took 154 s.
POWER_READ_TIMEOUT_S = 900
POWER_PREDICATE = 'process == "kernel" AND eventMessage CONTAINS "setDetailedThermalPowerBudget"'
# The kernel sometimes prefixes the record with its uptime in seconds, "[22159.865876]: " (1 of 50,777 records on the M4 in
# the 24 h to 2026-12-16 22:25 CET); the record is the same otherwise.
POWER_EVENT = re.compile(r"(?:\[[0-9]+\.[0-9]+\]: )?ApplePPMPolicyCPMS::setDetailedThermalPowerBudget:setDetailedThermalPowerBudget: "
                         r"clientId ([0-9]+), details ([0-9]+), Thermal Budget ([0-9]+)")
POWER_STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}[-+][0-9]{4}")
POWER_COUNT = re.compile(r'\{"count":([0-9]+),"finished":1\}')
# Revision 1 of method 4: the budget gate (docs/benchmark.md, Method 4, The budget gate). A unit's servers start only when the
# CPMS budget in force, followed live, reads GATE_MW or more; all gate waits of a job together are bounded. Revision 2: retries
# in rounds until no unit is flagged, at most MAX_RETRY_SERVINGS (docs/benchmark.md, Method 4, Retries). Revision 3: the gate
# reads 50,000 mW (45,000 before), so fewer units serve in the low-budget regime where A/A changes spread most. Revision 4: a
# candidate job whose C is not a Lesto engine keeps a clock-flagged serving when the gate and both sides' budgets read GATE_MW
# or more (kept_clock_flag), since the clock gap such an engine causes by its own lighter load is part of its speed.
UNITS_METHOD_REVISION = 4
GATE_MW = 50000  # a margin over POWER_CAP_MW: a serving drifts the budget down about 1 to 2k mW a minute in the slow regime
GATE_WAIT_TOTAL_S = 1620  # 27 min shared by all serving gates, not a job limit; a gate at the deadline fails
GATE_POLL_S = 1.0
# Method 4 runner sizing (docs/benchmark.md, Retries). The gate can spend its allowance before the first power wait.
# One retry per round maximizes the waits. Only the prime and first-pass reads get a second attempt, without another wait.
# Allow 2.25 min per serving (21 s over the slowest observed 1.9 min) and 15 min for final tokenization
# (10 to start the reference server, 5 to count all first events), taking no credit for overlap with delivery.
# Minimum hard stop: 126 serving + 15 tokenization + 10 cooldown + 27 gate + 51 delivery + 300 for 20 reads = 529 min.
UNITS_WORST_CASE_MIN = math.ceil(
    (UNIT_COUNT + MAX_RETRY_SERVINGS) * 2.25
    + (COOL_LIMIT_S + GATE_WAIT_TOTAL_S
       + START_TIMEOUT_S + 5 * 60
       + (1 + MAX_RETRY_SERVINGS) * POWER_LOG_DELAY_S
       + (2 + 2 + MAX_RETRY_SERVINGS) * POWER_READ_TIMEOUT_S) / 60)
start_budget_follower = None  # tests set a callable returning a started follower; None: a BudgetFollower on /usr/bin/log stream
DRAFTER_ATTEMPTS = re.compile(r"  \[spec-stats\] mode=drafter attempts=([0-9]+) ")  # the engine's own record, two spaces in
ACCEPTED_AA_RUNS = None  # set to the two accepted A/A run ids once the acceptance passes (docs/benchmark.md, Method 4)
NOT_ACCEPTED = "method not yet accepted"


def unit_kind(g):
    """(kind, index within its kind) of the unit at global index g: three 16k units, then one mixed unit, ten times."""
    if not 0 <= g < UNIT_COUNT:
        raise ValueError(f"unit {g} is outside 0 to {UNIT_COUNT - 1}")
    return ("mixed", g // 4) if g % 4 == 3 else ("16k", 3 * (g // 4) + g % 4)


def unit_global(kind, index):
    return 4 * index + 3 if kind == "mixed" else 4 * (index // 3) + index % 3


def r_first(kind_index):
    """R serves first when the unit's index within its kind is 0 or 3 mod 4, C first when 1 or 2 (an ABBA cycle per kind)."""
    return kind_index % 4 in (0, 3)


def expected_unit(lang, size, i):
    """The global unit of the i-th conversation (0-based, file order) of one language and size."""
    odd = 0 if lang == "en" else 1
    if size == "1k":
        return unit_global("mixed", 2 * (i // 3) + odd)
    if size == "8k":
        return unit_global("mixed", 2 * (i // 2) + odd)
    return unit_global("16k", 2 * i + odd)


def load_unit_set(path):
    """(units, sha256) for a general-80 set folder. units: {global index: {"kind", "index", "convs": [conversation, in serving
    order]}}. The file lists the conversations in serving order (unit by unit, a mixed unit's 1k ones then its 8k ones), and each
    conversation's `unit` must equal the published plan's (docs/benchmark.md, Method 4, The units); anything else is refused."""
    file = Path(path) / "conversations.jsonl"
    try:
        data = file.read_bytes()
        convs = [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]
    except (OSError, ValueError) as e:
        raise CouldNotMeasure(f"the set cannot be read from {file}: {e}")
    seen, units, ids = {}, {}, set()
    for c in convs:
        if not isinstance(c, dict) or list(c) != SET_80_KEYS or c["lang"] not in ("en", "it") or c["size"] not in PER_LANG \
                or not isinstance(c["unit"], int) or isinstance(c["unit"], bool) or len(c["followups"]) != len(FOLLOW_UPS) \
                or [m["role"] for m in c["messages"]][-1:] != ["user"]:
            raise CouldNotMeasure(f"{file}: conversation {c.get('id') if isinstance(c, dict) else c!r} is not in the general-80 format")
        if c["id"] in ids:
            raise CouldNotMeasure(f"{file}: the conversation id {c['id']} is used twice")
        ids.add(c["id"])
        i = seen.get((c["lang"], c["size"]), 0)
        seen[(c["lang"], c["size"])] = i + 1
        if i >= PER_LANG[c["size"]]:
            raise CouldNotMeasure(f"{file}: more than {PER_LANG[c['size']]} {c['lang']} {c['size']} conversations")
        want = expected_unit(c["lang"], c["size"], i)
        if c["unit"] != want:
            raise CouldNotMeasure(f"{file}: {c['id']} records unit {c['unit']}, the plan puts it in unit {want}")
        if units and c["unit"] < max(units):
            raise CouldNotMeasure(f"{file}: {c['id']} (unit {c['unit']}) comes after unit {max(units)}: the file is not in serving order")
        kind, index = unit_kind(c["unit"])
        units.setdefault(c["unit"], {"kind": kind, "index": index, "convs": []})["convs"].append(c)
    for g in range(UNIT_COUNT):
        kind, _ = unit_kind(g)
        sizes = [c["size"] for c in units.get(g, {"convs": []})["convs"]]
        want = [s for s, n in MIXED_SHAPE for _ in range(n)] if kind == "mixed" else ["16k"]
        if sizes != want:
            raise CouldNotMeasure(f"{file}: unit {g} holds {sizes or 'nothing'}, not {want}")
    return units, hashlib.sha256(data).hexdigest()


def trimmed_mean(values):
    """The 40% trimmed mean: sort, drop floor(0.4 n) from each end, average the rest. None for no value."""
    xs = sorted(values)
    if not xs:
        return None
    k = int(TRIM * len(xs))
    kept = xs[k:len(xs) - k]
    return sum(kept) / len(kept)


def order_change(groups, strata):
    """The set change of units grouped by serving order: the trimmed mean of each order group's pooled changes, then the plain
    average over the groups present (equal weight: the design serves the two orders equally). groups: each unit's changes;
    strata: each unit's order label, parallel. None when a label's units carry no change (so one order alone never stands for
    the set: the position effect would come back whole). Each group's trimmed mean never falls when one of its values grows,
    so neither does the average."""
    if len(strata) != len(groups):
        raise ValueError("order_change: strata and groups differ in length")
    pooled = {}
    for g, s in zip(groups, strata):
        pooled.setdefault(s, []).extend(g)
    if not pooled or any(not v for v in pooled.values()):
        return None
    means = [trimmed_mean(v) for v in pooled.values()]
    return sum(means) / len(means)


def unit_bootstrap(groups, seed=0, strata=None):
    """(lo, hi, sd) of the set change over BOOT_DRAWS unit resamples. groups: each unit's changes, in global index order;
    strata: each unit's serving order (True when R serves first), parallel to groups, or None for one group. One
    random.Random(seed) per line; a draw resamples each order group on its own, in the order its first unit appears, with one
    rng.choices(members, k=len(members)) (with strata None, one rng.choices(groups, k=len(groups)) and the trimmed mean of
    the pooled picks). The serving order is a balanced design factor, so a position effect shifts the two groups apart; the
    estimator averages the groups' own trimmed means and the bootstrap resamples within them, so the shift enters neither.
    A resample of n units understates the variance by (n - 1) / n, which at 5 units a group is 0.8, so each group's draw is
    rescaled about the group's own trimmed mean T: T + sqrt(n / (n - 1)) (T* - T), and the draw is the plain average of the
    rescaled groups (the standard small-sample correction of a stratified bootstrap). A group needs at least 2 units with a
    change (ValueError otherwise; score_line reads NONE first). lo and hi are order statistics 49 and 1,949 of the sorted
    draws, sd their population sd."""
    if strata is not None and len(strata) != len(groups):
        raise ValueError("unit_bootstrap: strata and groups differ in length")
    labels = [] if strata is None else list(dict.fromkeys(strata))
    members = [[g for g, s in zip(groups, strata) if s == lab and g] for lab in labels] if strata is not None else [groups]
    if strata is not None and any(len(m) < 2 for m in members):
        raise ValueError("unit_bootstrap: a serving-order group has fewer than 2 units with a change")
    centre = [trimmed_mean([x for g in m for x in g]) for m in members]
    scale = [math.sqrt(len(m) / (len(m) - 1)) for m in members] if strata is not None else []
    rng = random.Random(seed)
    draws = []
    for _ in range(BOOT_DRAWS):
        if strata is None:
            draws.append(trimmed_mean([x for g in rng.choices(groups, k=len(groups)) for x in g]))
            continue
        total = 0.0
        for m, t, c in zip(members, centre, scale):
            star = trimmed_mean([x for g in rng.choices(m, k=len(m)) for x in g])
            total += t + c * (star - t)
        draws.append(total / len(members))
    draws.sort()
    return draws[BOOT_LO], draws[BOOT_HI], statistics.pstdev(draws)


def spread_factor_ratio(cand_stats, noise_stats):
    """(factor, None) or (None, why): the spread factor from the two lists of draws (the trimmed mean of the candidate's changes
    plus one noise draw, and of the noise draw alone): pstdev of the first over pstdev of the second, at least 1; 1 when both
    are 0; undefined when only the second is 0."""
    a, b = statistics.pstdev(cand_stats), statistics.pstdev(noise_stats)
    if b == 0:
        return (1.0, None) if a == 0 else (None, "spread factor undefined")
    return max(1.0, a / b), None


# -- power: the kernel's CPMS thermal power budget, read from the unified log ---------------------------------------------------

def parse_power_ndjson(text):
    """[(t ms, clientId, details, budget mW)] from `log show --style ndjson` output, or CouldNotMeasure: every line but the last
    must be a record whose eventMessage is exactly the CPMS form and whose timestamp is `YYYY-MM-DD HH:MM:SS.ffffff+hhmm`; the
    last must be `{"count":N,"finished":1}` with N the records read. Never a partial read."""
    lines = text.split("\n")
    while lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise CouldNotMeasure("power: the log printed nothing (no closing count line)")
    m = POWER_COUNT.fullmatch(lines[-1])
    if not m:
        raise CouldNotMeasure("power: no closing count line")
    recs = []
    for line in lines[:-1]:
        try:
            j = json.loads(line)
            stamp, event = j["timestamp"], j["eventMessage"]
        except (ValueError, KeyError, TypeError):
            raise CouldNotMeasure("power: a line that is not a log record")
        e = POWER_EVENT.fullmatch(event) if isinstance(event, str) else None
        if not e or not isinstance(stamp, str) or not POWER_STAMP.fullmatch(stamp):
            raise CouldNotMeasure("power: a record in another form")
        try:
            t = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S.%f%z")
        except ValueError:
            raise CouldNotMeasure("power: a record with an impossible timestamp")
        delta = t - datetime(1970, 1, 1, tzinfo=timezone.utc)
        ms = ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) / 1000
        recs.append((ms, int(e[1]), int(e[2]), int(e[3])))
    if len(recs) != int(m[1]):
        raise CouldNotMeasure(f"power: the log counts {m[1]} records, {len(recs)} were read")
    return sorted(recs, key=lambda r: r[0])  # stable: records at one instant keep the log's order


def read_power_log(from_s, to_s, run=None, *, timeout_s=POWER_READ_TIMEOUT_S):
    """The CPMS records between two epoch seconds, read with /usr/bin/log in local time (no sudo). Refuses a window across a clock
    change or with a bound in a repeated local hour. run (argv -> (exit code, stdout)) is injectable for tests."""
    fmt = "%Y-%m-%d %H:%M:%S"
    local = lambda s: time.strftime(fmt, time.localtime(s))
    if time.localtime(from_s).tm_gmtoff != time.localtime(to_s).tm_gmtoff or \
            any(local(s + d) == local(s) for s in (from_s, to_s) for d in (-3600, 3600)):
        raise CouldNotMeasure("power: the window crosses a clock change or a repeated local hour")
    argv = ["/usr/bin/log", "show", "--start", local(from_s), "--end", local(to_s), "--style", "ndjson", "--predicate", POWER_PREDICATE]
    if run is None:
        def run(argv):
            try:
                p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
            except (OSError, subprocess.SubprocessError, UnicodeDecodeError) as e:
                raise CouldNotMeasure(f"power: log could not run or printed undecodable text: {e}")
            return p.returncode, p.stdout
    code, out = run(argv)
    if code != 0:
        raise CouldNotMeasure(f"power: log exited {code}")
    return parse_power_ndjson(out)


def timed_power_read(from_s, to_s, entry, read=None):
    """Time just one log read, not the delivery wait. Leave refusal handling to the caller."""
    start = time.monotonic()
    try:
        records = (read_power_log if read is None else read)(from_s, to_s)
    except CouldNotMeasure as e:
        entry["ok"] = False
        entry["error"] = "timeout" if isinstance(e.__context__, subprocess.TimeoutExpired) else str(e)[:120]
        raise
    else:
        entry["ok"] = True
        return records
    finally:
        entry["elapsed_s"] = round(time.monotonic() - start, 1)


def parse_budget_line(line):
    """The budget (mW) of one `log stream --style ndjson` line when it is a clientId 2, details 0 CPMS record, else None (the
    stream's plain-text header, another record, anything else)."""
    try:
        j = json.loads(line)
    except ValueError:
        return None
    event = j.get("eventMessage") if isinstance(j, dict) else None
    e = POWER_EVENT.fullmatch(event) if isinstance(event, str) else None
    if not e or int(e[1]) != POWER_CLIENT or int(e[2]) != POWER_DETAILS:
        return None
    return int(e[3])


class BudgetFollower:
    """Follows the CPMS budget live through `/usr/bin/log stream` (no sudo). The kernel logs the clientId 2, details 0 record
    only while a budget moves (about once a second) and nothing while it holds or none is set, so the budget in force is the
    newest record seen, of any age, as power_window reads it: latest() returns it, primed by prime() with the newest record
    before the stream started, or None (none in force). alive() is False once log stream has ended. popen is injectable."""

    def __init__(self, popen=subprocess.Popen):
        self.popen = popen
        self.proc, self.budget, self.seen, self.ended = None, None, False, False
        self.lock = threading.Lock()

    def start(self):
        argv = ["/usr/bin/log", "stream", "--style", "ndjson", "--predicate", POWER_PREDICATE]
        try:
            self.proc = self.popen(argv, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace")
        except OSError as e:
            raise CouldNotMeasure(f"budget gate: log stream could not start: {e}")
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                b = parse_budget_line(line)
                if b is not None:
                    with self.lock:
                        self.budget, self.seen = b, True
        finally:
            self.ended = True

    def prime(self, budget):
        """The newest record before the stream started; a record the stream already gave is newer and stays."""
        with self.lock:
            if not self.seen:
                self.budget = budget

    def latest(self):
        with self.lock:
            return self.budget

    def alive(self):
        return not self.ended and self.proc is not None and self.proc.poll() is None

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def newest_budget(records):
    """The budget of the newest clientId 2, details 0 record of a read (sorted by time), or None."""
    rs = [r for r in records if r[1] == POWER_CLIENT and r[2] == POWER_DETAILS]
    return rs[-1][3] if rs else None


def budget_gate(follower, remaining_s, target_mw=None, sleep=time.sleep, now=time.monotonic):
    """Wait until the budget in force (follower.latest()) is None (none in force) or target_mw (default GATE_MW) or more, for at
    most remaining_s: a read at or after the deadline never passes. Returns {"budget_start", "budget_end", "waited_s" (exact
    seconds), "ok"}. CouldNotMeasure when log stream has stopped, checked at every read (a dead stream would hold the last
    budget it gave for every later unit)."""
    target_mw = GATE_MW if target_mw is None else target_mw
    t0 = now()
    start = None
    while True:
        # each read: the value, then the stream's liveness after it (a value read from a stream that has since stopped never
        # passes), then one clock reading that decides the deadline and is the wait returned
        end = follower.latest()
        if start is None:
            start = end
        live = follower.alive()
        waited = now() - t0
        if not live:
            err = CouldNotMeasure("budget gate: log stream stopped")
            err.waited_s = waited  # the caller counts the interrupted wait into the job's total
            raise err
        if remaining_s <= 0 or waited >= remaining_s:  # the allowance is spent: no read passes, a passing one included
            return {"budget_start": start, "budget_end": end, "waited_s": waited, "ok": False}
        if end is None or end >= target_mw:
            return {"budget_start": start, "budget_end": end, "waited_s": waited, "ok": True}
        sleep(min(GATE_POLL_S, remaining_s - waited))


def power_window(records, t0, t1):
    """{"state": "capped" | "touched" | "free", "share", "min", "start"} for [t0, t1] (ms). The budget in force at an instant is the
    last clientId 2, details 0 record at or before it; before the first such record none is in force (start: the budget in force
    at t0, None for none). capped: under 40,000 mW for at least half of the window (a zero-length window: at t0); touched: under it
    at some instant, for less."""
    rs = []
    for r in records:
        if r[1] == POWER_CLIENT and r[2] == POWER_DETAILS:
            if rs and rs[-1][0] == r[0]:
                rs[-1] = r
            else:
                rs.append(r)
    start = None
    for r in rs:
        if r[0] <= t0:
            start = r[3]
    inside = [r for r in rs if t0 < r[0] <= t1]
    force = ([start] if start is not None else []) + [r[3] for r in inside]
    low = min(force) if force else None
    under = lambda v: v is not None and v < POWER_CAP_MW
    us = lambda t: round(t * 1000)
    if us(t1) <= us(t0):
        share = 1.0 if under(start) else 0.0
    else:
        pts = [(us(t0), start)] + [(us(r[0]), r[3]) for r in inside]
        span = sum(b - a for (a, v), (b, _) in zip(pts, pts[1:] + [(us(t1), None)]) if under(v))
        share = span / (us(t1) - us(t0))
    state = "capped" if share >= POWER_CAP_SHARE else "touched" if under(low) else "free"
    return {"state": state, "share": round(share, 4), "min": low, "start": start}


# -- clock: macmon samples with their wall-clock time -----------------------------------------------------------------------

class TimedClock:
    """Every macmon sample with its wall-clock time (epoch ms), so a serving segment's busy clock is read afterwards from the
    segment's own request stamps."""

    def __init__(self, macmon_path):
        self.macmon_path, self.proc, self.thread = macmon_path, None, None
        self.samples = []
        self.lock = threading.Lock()

    def add(self, sample, t_ms=None):
        mhz, active = sample["mhz"], sample["active"]
        if not (math.isfinite(mhz) and mhz > 0 and math.isfinite(active) and 0 <= active <= 1):
            return  # not a real reading: never counted
        with self.lock:
            self.samples.append((time.time() * 1000 if t_ms is None else t_ms, mhz, active))

    def busy_median(self, t0, t1):
        """The median GPU clock of the busy samples (active share at least 0.5) in [t0, t1] ms, or None."""
        with self.lock:
            xs = [mhz for t, mhz, active in self.samples if t0 <= t <= t1 and active >= BUSY_ACTIVE]
        return statistics.median(xs) if xs else None

    def start(self):
        try:
            self.proc = subprocess.Popen([self.macmon_path, "pipe", "-i", "250"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError as e:
            raise CouldNotMeasure(f"the clock sampler did not start: {e}")

        def read():
            for line in self.proc.stdout:
                sample = parse_clock_sample(line)
                if sample:
                    self.add(sample)
        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.thread.join(timeout=5)
            self.proc = None


def thermal_pressure():
    """The system thermal pressure level (notifyutil), or None. Printed per unit, never a drop."""
    try:
        p = subprocess.run(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], capture_output=True, text=True, timeout=10)
        m = re.fullmatch(r"com\.apple\.system\.thermalpressurelevel ([0-9]+)", p.stdout.strip())
        return int(m[1]) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


def unit_clock_flag(ref_mhz, cand_mhz, ref, cand):
    """Why a unit's two segments cannot be compared on clock, or None: a segment with no busy sample, or median busy clocks more
    than 1.0% apart, R's as the denominator."""
    missing = [n for n, v in ((ref, ref_mhz), (cand, cand_mhz)) if not v or not math.isfinite(v) or v < 0]  # no busy sample, or no real reading
    if missing:
        return f"CLOCK not read ({', '.join(missing)})"
    gap = pct(cand_mhz, ref_mhz)
    return f"CLOCK FLAG {ref} {ref_mhz:.0f} {cand} {cand_mhz:.0f} ({gap:+.2f}%)" if abs(gap) > CLOCK_GAP_PCT else None


# -- serving -----------------------------------------------------------------------------------------------------------------

def drafter_attempts(log_path, start):
    """The drafter round count of the one request whose log lines follow byte offset start: the `attempts=<n>` of the engine's
    `  [spec-stats] mode=drafter attempts=<n> ...` record, or None (drafter off, no record, or more than one)."""
    try:
        with open(log_path, "rb") as f:
            f.seek(start)
            lines = f.read().decode("utf-8", "replace").split("\n")
    except OSError:
        return None
    hits = [m for m in (DRAFTER_ATTEMPTS.match(line) for line in lines) if m]
    return int(hits[0][1]) if len(hits) == 1 else None


def serve_unit_conversation(port, model, conv, extra, log_path, texts):
    """One conversation on a running server, as serve_conversation, with each request's wall-clock start and end (epoch ms) and
    the engine's drafter round count."""
    messages = [dict(m) for m in conv["messages"]]
    records = []
    for turn in range(1, len(conv["followups"]) + 2):
        log_start = log_path.stat().st_size if log_path.exists() else 0
        start_ms = time.time() * 1000
        r = post_stream(port, model, messages, GENERAL_MAX_TOKENS, extra=extra, detail=True)
        end_ms = time.time() * 1000
        records.append({"conv": conv["id"], "lang": conv["lang"], "size": conv["size"], "turn": turn,
                        "sha256": hashlib.sha256(r["text"].encode("utf-8")).hexdigest(), "completion_tokens": r["tokens"],
                        "prompt_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"], "first_text_s": r["event_times"][0],
                        "reply_s": r["event_times"][-1], "events": r["events"], "first_event_text": r["first_event_text"],
                        "first_event_t": r["event_times"][0], "last_event_t": r["event_times"][-1], "start_ms": start_ms,
                        "end_ms": end_ms, "drafter_attempts": drafter_attempts(log_path, log_start), "decode_tok_s": None})
        texts.append(r["text"])
        messages.append({"role": "assistant", "content": r["text"]})
        if turn <= len(conv["followups"]):
            messages.append({"role": "user", "content": conv["followups"][turn - 1]})
    return records


def units_args_problem(args):
    if args.checkpoint not in CHECKPOINTS:
        return f"--checkpoint is required: {' or '.join(CHECKPOINTS)}"
    if not args.ref:
        return "--ref <engine> is required: the reference cell's engine"
    if (args.mode == "units-pair") != bool(args.cand):
        return "--cand <engine> goes with --mode units-pair, and only with it"
    if args.mode == "units-pair" and not args.noise_from and not args.smoke:
        return "--noise-from <method A/A run folder> is required for a candidate job"
    if args.mode == "units-aa" and args.noise_from:
        return "--noise-from goes with --mode units-pair: an A/A job is the floor source"
    if args.quality_from and args.mode != "units-pair":
        return "--quality-from goes with --mode units-pair"
    return None


def served_units(kinds, smoke):
    """The global indices a job serves, in serving order: all 40, or one kind's, or for a smoke one unit."""
    if smoke is not False:
        g = 0 if smoke is True else int(smoke)
        unit_kind(g)
        return [g]
    return [g for g in range(UNIT_COUNT) if kinds == "both" or unit_kind(g)[0] == kinds]


class UnitServers:
    """The fresh servers and serving checks shared by methods 4 and 5."""

    def __init__(self, port, out_dir, meta, engines, commands, values, files, clock, progress=print, server_factory=None):
        self.port, self.out_dir, self.meta = port, out_dir, meta
        self.engines, self.commands, self.values = engines, commands, values
        self.files, self.clock, self.progress = files, clock, progress
        self.server = server_factory or Server
        self.cells = {c["name"]: c for c in meta["cells"]}
        self.first_prompts = {name: {} for name in self.cells}

    def cell_env(self, name):
        cell = self.cells[name]
        return closed_env(cell["env"]) if is_lesto_engine(self.engines[cell["engine"]]) else server_env(cell)

    def serve_cell(self, name, g, unit, serving):
        """One cell's serving of unit g from a fresh server; returns the segment record."""
        cell = self.cells[name]
        spec = self.engines[cell["engine"]]
        files, clock = self.files, self.clock
        if "engine_version" not in cell:  # read again right before the cell's first server
            version, _ = read_engine_version(spec, self.values)
            want = self.meta["engines"][cell["engine"]]["version"]
            if version != want:
                raise CouldNotMeasure(f"the version now reads '{version}', the job started with '{want}'")
            cell["engine_version"] = version
        log_path = self.out_dir / f"server-{name}.log"
        log_start = log_path.stat().st_size if log_path.exists() else 0
        seg = {"load_1m": load_1m(), "swap_used_before": swap_used()}
        t_start = time.monotonic()
        with self.server(name, self.commands[name], self.port, log_path, env=self.cell_env(name)) as server:
            seg["server_start_s"] = round(time.monotonic() - t_start, 1)
            records = []
            for slot, conv in enumerate(unit["convs"]):
                texts = []
                try:
                    recs = serve_unit_conversation(self.port, server.model, conv, spec.get("thinking_off"), log_path, texts)
                except CouldNotMeasure:
                    raise
                except Exception as e:
                    raise CouldNotMeasure(f"{name} {conv['id']}: {e}")
                for r, text in zip(recs, texts):
                    r.update(cell=name, unit=g, kind=unit["kind"], slot=slot, serving=serving)
                    first = r.pop("first_event_text")
                    files["turns"].write(json.dumps(r) + "\n")
                    files["first-events.local"].write(json.dumps({"cell": name, "unit": g, "serving": serving, "conv": r["conv"], "turn": r["turn"], "first_event_text": first}) + "\n")
                    files["replies.local"].write(json.dumps({"cell": name, "unit": g, "serving": serving, "conv": r["conv"], "turn": r["turn"], "text": text}) + "\n")
                for f in files.values():
                    f.flush()
                records += recs
                self.first_prompts[name][conv["id"]] = recs[0]["prompt_tokens"]
                self.progress(f"{name} unit {g} {conv['id']}: prompt {recs[0]['prompt_tokens']} tokens, replies "
                              f"{'/'.join(str(r['completion_tokens']) for r in recs)} tokens", flush=True)
            seg["t0_ms"], seg["t1_ms"] = records[0]["start_ms"], records[-1]["end_ms"]
            seg["therm"] = thermal_pressure()
            seg["swap_used_after"] = swap_used()
        if seg["swap_used_after"] > seg["swap_used_before"]:
            self.meta["swap_flag"][name] = True
            self.progress(f"swap flag: {name} unit {g}: swap in use grew while it served", flush=True)
        missing = missing_log_lines(log_path, log_start, spec.get("log_must") or [])
        if missing:
            raise CouldNotMeasure(f"mode did not run: the server log lacks the line '{missing[0]}'")
        # a Lesto engine's logged budget; a field engine logs none of Lesto's form, recorded as None
        seg["prefix_cache"] = logged_cache_budget(log_path, log_start) if is_lesto_engine(spec) else None
        seg["mhz"] = clock.busy_median(seg["t0_ms"], seg["t1_ms"]) if clock else None
        return seg

    def check_pair(self, g, unit, record, second):
        first_prompts = self.first_prompts
        for conv in unit["convs"]:  # the turn-1 prompt and the prefix cache budget match the reference cell's
            a, b = first_prompts[second].get(conv["id"]), first_prompts["R"].get(conv["id"])
            if a != b:
                raise CouldNotMeasure(f"{second} {conv['id']}: turn-1 prompt of {a} tokens, the reference cell R has {b}")
        pa, pb = record["cells"][second].get("prefix_cache"), record["cells"]["R"].get("prefix_cache")
        # a Lesto candidate must have served with R's budget; a field engine's budget is not read (serve_cell records None), so
        # it is not compared, as method 3 compares only budgets both cells logged
        if is_lesto_engine(self.engines[self.cells[second]["engine"]]) and pa != pb:
            raise CouldNotMeasure(f"{second} unit {g}: prefix cache {pa}, the reference cell R logged {pb}")


def run_units(args):
    """A method 4 job: R against C (units-pair) or R against R2 (units-aa), every unit from fresh servers in the ABBA order."""
    problem = units_args_problem(args)
    if problem:
        print(problem, flush=True)
        return 2
    config = json.loads(Path(args.config).read_text())
    machine = machine_state()
    try:
        all_units, set_sha = load_unit_set(args.set)
        order_units = served_units(args.kinds, args.smoke)
    except (ValueError, CouldNotMeasure) as e:
        print(e, flush=True)
        return 2
    second = "C" if args.mode == "units-pair" else "R2"
    engines = config.get("engines") or {}
    cells = []
    for name, engine in (("R", args.ref), (second, args.cand or args.ref)):
        if engine not in engines:
            print(f"engine '{engine}' is not in the config", flush=True)
            return 2
        cells.append({"name": name, "engine": engine, "checkpoint": args.checkpoint, "env": dict(engines[engine].get("env") or {})})
    kind = UNIT_MODES[args.mode]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    run_id = args.run_id or f"units-{kind}-{args.checkpoint}-{args.cand or args.ref}-{stamp}"
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        print(f"--run-id '{run_id}' holds characters other than letters, digits, '.', '_' and '-'", flush=True)
        return 2
    out_dir = Path(args.out or f"bench-results/{run_id}")
    if out_dir.exists():
        print(f"{out_dir} already exists: a run never overwrites another", flush=True)
        return 2
    values = {"lesto": os.path.abspath(args.lesto) if args.lesto else "", "previous": os.path.abspath(args.previous) if args.previous else ""}
    specs = {}
    for cell in cells:
        spec = engines[cell["engine"]]
        path = os.path.abspath(os.path.expanduser((config.get("checkpoints") or {}).get(cell["checkpoint"], "")))
        if not os.path.isdir(path):
            print(f"{cell['name']}: no checkpoint '{cell['checkpoint']}' at '{path}'", flush=True)
            return 2
        for key in ("lesto", "previous"):
            if "{" + key + "}" in spec["command"] and not values[key]:
                print(f"{cell['engine']} needs --{key}", flush=True)
                return 2
        drafter_path = ""
        if spec.get("drafter"):
            named = (config.get("drafters") or {}).get(spec["drafter"])
            drafter_path = os.path.abspath(os.path.expanduser(named)) if named else ""
            if not named or not os.path.isdir(drafter_path):
                print(f"{cell['engine']}: drafter '{spec['drafter']}' not in the config, or no folder at '{drafter_path}'", flush=True)
                return 2
        specs[cell["name"]] = (spec, path, drafter_path)
    started = datetime.now(timezone.utc)
    meta = {"method": UNITS_METHOD_VERSION, "method_version": UNITS_METHOD_VERSION, "run_id": run_id, "mode": args.mode,
            "job": kind, "checkpoint": args.checkpoint, "smoke": args.smoke is not False, "kinds": args.kinds,
            "units": sorted(order_units), "serving_order": order_units, **machine_identity(machine), "macos": machine["macos"],
            "set": {"name": Path(args.set).name, "sha256": set_sha, "conversations": sum(len(all_units[g]["convs"]) for g in order_units)},
            "max_tokens": GENERAL_MAX_TOKENS, "started_utc": started.isoformat(timespec="seconds"),
            "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "machine": machine, "state_start": load_state(),
            "cells": cells, "reference_cell": "R", "noise_from": None, "checkpoints": {}, "drafters": {}, "engines": {},
            "dropped": {}, "macmon": False, "cooldown": None, "swap_flag": {c["name"]: False for c in cells}, "servings": {},
            "prefix_cache": {}, "power_read": False, "power_reads": [], "method_revision": UNITS_METHOD_REVISION, "gate": None,
            "minimum_hard_stop_minutes": UNITS_WORST_CASE_MIN}
    if args.smoke is not False:
        meta["smoke_unit"] = order_units[0]
    if args.noise_from and args.smoke is False:  # a smoke gives no verdict, so it reads no floor
        problem = units_floor_source_problem(args.noise_from, provisional=meta)
        if problem:
            print(problem, flush=True)
            return 2
        meta["noise_from"] = str(args.noise_from)
    macmon_path = getattr(args, "macmon", None) or find_macmon()
    meta["macmon"] = bool(macmon_path)
    out_dir.mkdir(parents=True)
    write_meta = lambda: (out_dir / "meta.json").write_text(json.dumps(scrub_home(meta), indent=1) + "\n")
    meta["checkpoints"] = {args.checkpoint: {"path": config["checkpoints"][args.checkpoint], "fingerprint": fingerprint(specs["R"][1])}}
    commands = {}

    def refuse(engine, why):
        meta["refused"] = f"{engine}: {why}"
        write_meta()
        print(f"refused: {engine}: {why}", flush=True)
        return 2
    for cell in cells:
        spec, path, drafter_path = specs[cell["name"]]
        model_dir = out_dir / "model-dirs" / cell["checkpoint"]
        model_dir.mkdir(parents=True, exist_ok=True)
        if not (model_dir / Path(path).name).exists():
            (model_dir / Path(path).name).symlink_to(path)
        meta["engines"].setdefault(cell["engine"], {"version": None, "command": spec["command"], "drafter": spec.get("drafter"),
                                                    "log_must": spec.get("log_must") or [], "thinking_off": spec.get("thinking_off") or {}})
        try:
            commands[cell["name"]] = fill_argv(spec["command"], dict(values, model=path, model_dir=model_dir, drafter=drafter_path, port=args.port))
            check_executable(commands[cell["name"]][0])
        except CouldNotMeasure as e:
            return refuse(cell["engine"], e)
        if drafter_path:
            meta["drafters"][spec["drafter"]] = {"path": config["drafters"][spec["drafter"]], "fingerprint": fingerprint(drafter_path)}
        print(f"{cell['name']}: {shlex.join(commands[cell['name']])}", flush=True)
    meta["lesto_version"] = meta["lesto_sha"] = None
    meta["lesto_versions"] = {}
    for engine in dict.fromkeys(c["engine"] for c in cells):
        try:
            version, sha = read_engine_version(engines[engine], values)
        except CouldNotMeasure as e:
            return refuse(engine, e)
        meta["engines"][engine]["version"] = version
        if is_lesto_engine(engines[engine]):
            meta["lesto_versions"][engine] = {"version": version, "sha": sha}
            if meta["lesto_sha"] is None and is_lesto_command(engines[engine]["command"]):
                meta["lesto_version"], meta["lesto_sha"] = version, sha
    for cell in cells:
        spec = specs[cell["name"]][0]
        cell["checkpoint_fingerprint"] = meta["checkpoints"][cell["checkpoint"]]["fingerprint"]
        cell["drafter_fingerprint"] = (meta["drafters"].get(spec.get("drafter")) or {}).get("fingerprint") if spec.get("drafter") else None
    write_meta()
    clock = TimedClock(macmon_path) if macmon_path else None
    files = {name: open(out_dir / f"{name}.jsonl", "w") for name in ("turns", "first-events.local", "replies.local")}
    servers = UnitServers(args.port, out_dir, meta, engines, commands, values, files, clock)

    def serve_unit(g, serving):
        kind, index = unit_kind(g)
        order = ["R", second] if r_first(index) else [second, "R"]
        nonlocal first_server_s
        record = {"serving": serving, "order": order, "cells": {}}
        gate = {}
        if follower:
            try:
                res = budget_gate(follower, GATE_WAIT_TOTAL_S - gate_spent[0])
            except CouldNotMeasure as err:
                gate_spent[0] += getattr(err, "waited_s", 0.0)
                meta["gate"]["waited_s"] = round(gate_spent[0], 1)
                raise
            gate_spent[0] += res["waited_s"]
            meta["gate"]["waited_s"] = round(gate_spent[0], 1)
            gate.update(budget_start=res["budget_start"], budget_end=res["budget_end"], waited_s=round(res["waited_s"], 1))
            if not res["ok"]:
                meta["gate"]["stopped_at"] = {"unit": g, "serving": serving, **gate}
                raise GateExhausted(f"FAILED the budget gate's waits passed {GATE_WAIT_TOTAL_S} s before unit {g} serving {serving} "
                                    f"(budget in force {res['budget_end']} mW, at least {GATE_MW} needed): could not test")
            print(f"unit {g}: gate budget {res['budget_start']} -> {res['budget_end']} mW after {gate['waited_s']} s", flush=True)
        if macmon_path:  # read after the gate, right before the first server
            gate = {"start_c": macmon_gpu_temp(macmon_path), **gate}
        if gate:
            record["gate"] = gate
        if first_server_s is None:
            first_server_s = time.time()
        meta["servings"].setdefault(str(g), []).append(record)
        for name in order:
            record["cells"][name] = servers.serve_cell(name, g, all_units[g], serving)
            write_meta()
        servers.check_pair(g, all_units[g], record, second)
        cr, cc = record["cells"]["R"], record["cells"][second]
        record["clock_flag"] = unit_clock_flag(cr["mhz"], cc["mhz"], "R", second)
        if record["clock_flag"]:
            print(f"unit {g}: {record['clock_flag']}", flush=True)
        write_meta()

    def read_attempt(from_s, to_s, phase, attempt, round_number=None):
        entry = {"phase": phase, "attempt": attempt}
        if round_number is not None:
            entry["round"] = round_number
        meta["power_reads"].append(entry)
        return timed_power_read(from_s, to_s, entry)

    def read_power(phase, attempt, round_number=None):
        """The CPMS records from 24 hours before the job's first server to now, or None (power not read)."""
        if meta["chip"] not in POWER_CHIPS:
            meta["power_note"] = f"POWER not read (the chip {meta['chip']} is not known to log the CPMS record)"
            return None
        # Wait once per pass, not per attempt: a failed read's immediate retry has the same deadline.
        end_ms = max(c["t1_ms"] for servings in meta["servings"].values() for c in servings[-1]["cells"].values())
        remaining_s = end_ms / 1000 + POWER_LOG_DELAY_S - time.time()
        if remaining_s > 0:
            time.sleep(remaining_s)
        try:
            return read_attempt(int(first_server_s - POWER_LOOKBACK_S), int(time.time()) + 2, phase, attempt, round_number)
        except CouldNotMeasure as e:
            meta["power_note"] = f"POWER not read ({e})"
            return None

    def read_retry_power(batch):
        """Judge a completed round. A failed read keeps earlier caps and rules out any further round."""
        records = read_power("retry", 1, retry_round)
        if records is not None:
            apply_power(meta, records)
            return True
        meta.pop("power_note", None)
        for g in batch:
            rec = meta["servings"][str(g)][-1]
            rec["power"], rec["power_flag"] = None, True
            record_clock_kept(meta, rec)
        return False

    if not macmon_path and not meta["smoke"]:
        meta["refused"] = "no macmon: the clock guard cannot read any unit, so every unit would be dropped"
        write_meta()
        print(f"refused: {meta['refused']}", flush=True)
        return 2
    exit_code = 0
    final_batch = None
    first_server_s = time.time()
    follower = None
    gate_spent = [0.0]  # exact seconds of every gate wait so far
    if meta["smoke"]:
        meta["gate"] = {"on": False, "why": "a smoke gives no verdict"}
    elif meta["chip"] not in POWER_CHIPS:
        meta["gate"] = {"on": False, "why": f"the chip {meta['chip']} is not known to log the CPMS record"}
    else:
        meta["gate"] = {"on": True, "mw": GATE_MW, "total_s": GATE_WAIT_TOTAL_S, "waited_s": 0.0}
        try:
            follower = start_budget_follower() if start_budget_follower else BudgetFollower()
            if start_budget_follower is None:
                follower.start()
            # the budget in force when the stream started: the newest record of the last POWER_LOOKBACK_S (a budget can hold,
            # unlogged, for hours), read like the job's power read: once, and once more at once when it fails
            now_s = time.time()
            try:
                prior = read_attempt(int(now_s - POWER_LOOKBACK_S), int(now_s) + 2, "gate", 1)
            except CouldNotMeasure:
                prior = read_attempt(int(now_s - POWER_LOOKBACK_S), int(time.time()) + 2, "gate", 2)
            follower.prime(newest_budget(prior))
            meta["gate"]["primed_mw"] = newest_budget(prior)
            if not follower.alive():
                raise CouldNotMeasure("log stream stopped")
        except CouldNotMeasure as e:
            if follower:
                follower.stop()
            meta["failed"] = f"FAILED budget gate: {e}: no server started"
            meta["finished_utc"] = None
            print(meta["failed"], flush=True)
            write_meta()
            for f in files.values():
                f.close()
            return 2
        write_meta()
    try:
        cool = cooldown(macmon_path, limit_s=COOL_LIMIT_S, rest_s=args.rest)
        meta["cooldown"] = cool
        end_c = cool["end_c"]
        if macmon_path and (not isinstance(end_c, (int, float)) or not math.isfinite(end_c) or end_c > 65.0):
            meta["failed"] = (f"FAILED the GPU read {cool['end_c']} C after {cool['waited_s']} s, over 65 C: no server started"
                              if cool["end_c"] is not None else "FAILED the GPU temperature was not read at the cool wait: no server started")
            print(meta["failed"], flush=True)
            write_meta()
            return 2
        if clock:
            clock.start()
        first_server_s = None  # set by serve_unit right before the first server, after the first gate wait
        for g in order_units:
            serve_unit(g, 0)
        if not meta["smoke"]:
            # Whether the job's power is read is settled here, before the retries are chosen: one read, and one more at once
            # when it fails. Read: its flags choose the first round, then each round's read chooses the next.
            # Not read: no serving carries a power flag, and only the clock chooses and judges the retries.
            power = read_power("first_pass", 1)
            if power is None and meta["chip"] in POWER_CHIPS:
                power = read_power("first_pass", 2)
            if power is not None:
                meta.pop("power_note", None)
            apply_power(meta, power)
            meta["power_read"] = power is not None  # recorded now, so a job the gate stops in a retry round keeps it too
            # Revision 2: rounds of retries. Each round serves again, in serving order, every unit whose latest serving is
            # flagged, until none is or MAX_RETRY_SERVINGS retries are spent; after each round a complete read sets every
            # serving's power flags again (one read covers every serving).
            retried = []
            meta["retried"] = retried
            retry_round = 0
            while True:
                batch = retry_batch(meta, order_units, len(retried))
                if not batch:
                    break
                retry_round += 1
                for g in batch:
                    print(f"unit {g}: served again", flush=True)
                    serve_unit(g, len(meta["servings"][str(g)]))
                    retried.append(g)
                if power is None:
                    apply_power(meta, None)
                    continue
                if len(retried) == MAX_RETRY_SERVINGS and POWER_LOG_DELAY_S > 0:
                    # Only now is the last serving known before the read. Stop the monitors and count first-event
                    # tokens during delivery, without starting an extra server between measured servings.
                    final_batch = batch
                    break
                if not read_retry_power(batch):
                    break
    except GateExhausted as e:
        meta["failed"] = str(e)
        print(meta["failed"], flush=True)
    except CouldNotMeasure as e:
        meta["dropped"]["job"] = str(e)
        print(f"dropped: {e}", flush=True)
        exit_code = 2
    finally:
        if clock:
            clock.stop()
        if follower:
            follower.stop()
        for f in files.values():
            f.close()
    if meta.get("failed"):
        meta["finished_utc"] = None
        write_meta()
        return 2
    if not exit_code:
        note = units_decode_speeds(out_dir, commands["R"], servers.cell_env("R"), args.port)
        if note:
            meta["decode_note"] = note
            exit_code = 2
    if final_batch is not None:
        read_retry_power(final_batch)  # waits only for the balance from the last segment, even if tokenization failed
    meta["state_end"] = load_state()
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    finish_units(meta, out_dir)
    write_meta()
    try:
        lines = units_report(out_dir, noise_from=None if meta["smoke"] else args.noise_from, quality_from=args.quality_from)
    except (CouldNotMeasure, KeyError, TypeError, ValueError) as e:
        lines = [f"NO SCORE ({e!r})"]
    meta["verdicts"] = lines
    write_meta()
    (out_dir / "report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 2 if exit_code or meta.get("determinism_fail") or report_refused(lines) or units_all_none(lines) else 0


def report_refused(lines):
    """True when a report made no comparison it was asked for: not measured, no score, or no verdict."""
    return any(line.startswith(("NOT MEASURED", "NO SCORE", "NO VERDICT", "NOT FINISHED", "FAILED", "DETERMINISM FAIL")) for line in lines)


def units_all_none(lines):
    """True when a units report scored no line: at least one scored line reads `<label> NONE (` (candidate, or `A/A <label>`)
    and none reads a value (FASTER, SLOWER, WITHIN NOISE, or an A/A line with its change). Lines of other kinds (ORDER, DROPS,
    HEADLINE, SAME QUALITY, DETERMINISM and the rest) count as neither."""
    word = ("FASTER ", "SLOWER ", "WITHIN NOISE ")
    other = ("ORDER ", "DROPS ", "HEADLINE ", "ARM FLAGS ", "EXACT ", "SCOPE ", "DETERMINISM ", "ACCEPTANCE ", "NULL CHECK ",
             "SAME QUALITY ")
    nones = [ln for ln in lines if " NONE (" in ln and not ln.startswith(word + other)]
    values = [ln for ln in lines if ln.startswith(word) or (ln.startswith("A/A ") and " NONE (" not in ln)]
    return bool(nones) and not values


def units_decode_speeds(out_dir, command, env, port, server_factory=None):
    """After the last serving: one more start of R's server counts each first text event's tokens through its /tokenize, then
    each turn's decode speed is set (method 3's rule). Returns a note when it could not."""
    turns_path = out_dir / "turns.jsonl"
    turns = read_jsonl(turns_path)
    texts = {(f["cell"], f["unit"], f["serving"], f["conv"], f["turn"]): f["first_event_text"] for f in read_jsonl(out_dir / "first-events.local.jsonl")}
    for t in turns:
        t["first_event_text"] = texts[(t["cell"], t["unit"], t["serving"], t["conv"], t["turn"])]
    try:
        with (server_factory or Server)("R", command, port, out_dir / "server-R.log", env=env):
            count_first_event_tokens(port, turns)
    except CouldNotMeasure as e:
        for t in turns:
            del t["first_event_text"]
        return f"first-event tokens not counted: {e}"
    for t in turns:
        del t["first_event_text"]
        t["decode_tok_s"] = decode_speed(t)
    tmp = out_dir / "turns.jsonl.tmp"
    tmp.write_text("".join(json.dumps(t) + "\n" for t in turns))
    tmp.replace(turns_path)
    return None


def apply_power(meta, records):
    """Each serving's power windows and power flag from one read (records), or none (records None: no power flag). Revision 4,
    an outside candidate: the first read that sets a serving's power also decides once whether its clock flag is kept
    (record_clock_kept); a later read or a power-reread never changes that decision."""
    for servings in meta["servings"].values():
        for rec in servings:
            if records is None:
                rec["power"], rec["power_flag"] = None, False
            else:
                rec["power"] = {n: power_window(records, c["t0_ms"], c["t1_ms"]) for n, c in rec["cells"].items()}
                rec["power_flag"] = any(w["state"] == "capped" for w in rec["power"].values())
            record_clock_kept(meta, rec)


def record_clock_kept(meta, rec):
    """Revision 4, an outside candidate: record in rec["clock_kept"] whether its clock flag is kept (kept_clock_decision), from the
    power read in rec now, unless a decision is recorded already. A serving whose power was never read records False."""
    if outside_candidate(meta) and "clock_kept" not in rec:
        rec["clock_kept"] = kept_clock_decision(meta, rec)


def outside_candidate(meta):
    """True in a revision 4 or later candidate job whose C is not a Lesto engine. The job records every Lesto engine of its cells
    (is_lesto_engine, the test that also leaves an outside candidate's prefix cache budget uncompared) under lesto_versions, so
    C is outside when its engine is not there."""
    rev = meta.get("method_revision")
    if meta.get("job") != "pair" or not isinstance(rev, int) or isinstance(rev, bool) or rev < 4:
        return False
    c = next((x for x in meta.get("cells") or [] if isinstance(x, dict) and x.get("name") == "C"), None)
    versions = meta.get("lesto_versions")
    return c is not None and isinstance(versions, dict) and c.get("engine") not in versions


def kept_clock_flag(meta, rec):
    """Revision 4: True when an outside candidate keeps a serving's clock flag (CLOCK FLAG, both clocks read): the decision the
    job recorded when the serving's power was first read (rec["clock_kept"]), else kept_clock_decision on the serving as it is."""
    if not outside_candidate(meta) or not str(rec.get("clock_flag") or "").startswith("CLOCK FLAG"):
        return False
    if "clock_kept" in rec:
        return rec["clock_kept"] is True
    return kept_clock_decision(meta, rec)


def kept_clock_decision(meta, rec):
    """Revision 4: True when a serving's only flag is a clock flag (CLOCK FLAG, both clocks read) that an outside candidate keeps:
    no power flag, the unit's gate passed at the job's gate (GATE_MW) or more (or with none in force), and the budget in force
    when each side's segment started, from the job's power read, also at the gate or more (or none in force). An outside engine
    loads the GPU less than Lesto, so beside it it keeps a higher clock; that gap is part of its speed, while a gap under a low
    budget is not (docs/benchmark.md, Method 4, Guards). Any missing field (gate off, power not read) leaves the flag dropping."""
    if not outside_candidate(meta):
        return False
    if not str(rec.get("clock_flag") or "").startswith("CLOCK FLAG") or rec.get("power_flag") is not False:
        return False
    gate_meta = meta.get("gate") or {}
    mw = gate_meta.get("mw") if gate_meta.get("on") is True else None
    if not isinstance(mw, int) or isinstance(mw, bool):
        return False

    def at_gate(budget):
        return budget is None or (isinstance(budget, (int, float)) and not isinstance(budget, bool) and budget >= mw)
    gate, power = rec.get("gate") or {}, rec.get("power")
    if "budget_end" not in gate or not at_gate(gate["budget_end"]):
        return False
    if not isinstance(power, dict) or set(power) != {"R", "C"}:
        return False
    return all(isinstance(w, dict) and "start" in w and at_gate(w["start"]) for w in power.values())


def serving_flagged(rec, meta=None):
    """True when a serving has a clock or power flag that drops or retries its unit (given meta, a revision 4 kept clock flag
    does not; a power flag always does)."""
    if rec.get("power_flag"):
        return True
    if not rec.get("clock_flag"):
        return False
    return not (meta is not None and kept_clock_flag(meta, rec))


def retry_batch(meta, order_units, spent):
    """The next round of retries: every unit, in serving order, whose latest serving is flagged, as many as the
    MAX_RETRY_SERVINGS - spent retries left allow."""
    pending = [g for g in order_units if serving_flagged(meta["servings"][str(g)][-1], meta)]
    return pending[:max(0, MAX_RETRY_SERVINGS - spent)]


def replay_retries(meta):
    """The retries a finished job's recorded flags choose, round by round as retry_batch chooses them, stopping at the first
    one the job did not serve (so a list that differs from meta retried means the flags would have run another job)."""
    order, at, out = meta["serving_order"], {}, []
    while True:
        pending = [g for g in order if serving_flagged(meta["servings"][str(g)][at.get(g, 0)], meta)]
        batch = pending[:max(0, MAX_RETRY_SERVINGS - len(out))]
        if not batch:
            return out
        for g in batch:
            out.append(g)
            if at.get(g, 0) + 1 >= len(meta["servings"][str(g)]):
                return out
            at[g] = at.get(g, 0) + 1


POWER_REREAD_NOTE = re.compile(r"POWER not read \(power: .*\)")


def power_reread(out_dir, read=None):
    """(exit code, lines): a finished method 4 job whose own power read was refused (meta power_note "POWER not read (power:
    ...)", power_read false), read again from the unified log now: from 24 h before its first serving to its finish. The job
    read from 24 h before its first server, a little earlier; the two reads give every served instant the same budget when a
    clientId 2, details 0 record lies between the re-read's start and the first serving, so the re-read is refused without
    one (also when the log no longer holds the window). Every log read is recorded in power-reread-attempts.json.
    The job files change only if the read succeeds, the window has that record and the flags of the read choose
    the same retries the job served (replay_retries: rounds of every flagged unit in serving order): the job chose them on its clock
    flags alone, and a different set would be a job the method never runs. On application, each serving's power and power flag,
    power_read, kept_units, reply-hashes.json, verdicts and report.txt are set as the job would have set them; the job's
    meta.json and report.txt are kept as meta.before-power-reread.json and report.before-power-reread.txt, and meta records
    the read under power_reread. read (from_s, to_s) -> records is injectable for tests."""
    out_dir = Path(out_dir)
    path, kept_path = out_dir / "meta.json", out_dir / "meta.before-power-reread.json"
    if kept_path.exists():
        return 2, [f"POWER REREAD REFUSED ({kept_path.name} exists: the job was read again already)"]
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        return 2, [f"POWER REREAD REFUSED (no readable meta.json: {e})"]
    why = None
    if meta.get("method") != UNITS_METHOD_VERSION or meta.get("method_revision") != UNITS_METHOD_REVISION:
        why = f"not a method 4 revision {UNITS_METHOD_REVISION} job"
    elif meta.get("smoke") is not False or not meta.get("finished_utc") or meta.get("failed") or meta.get("dropped") != {} \
            or meta.get("decode_note"):
        why = "not a finished job with every cell measured"
    elif meta.get("chip") not in POWER_CHIPS:
        why = f"the chip {meta.get('chip')} is not known to log the CPMS record"
    elif meta.get("power_read") is not False or not isinstance(meta.get("power_note"), str) \
            or not POWER_REREAD_NOTE.fullmatch(meta["power_note"]):
        why = f"its own read was not refused by the log (power_read {meta.get('power_read')!r}, note {meta.get('power_note')!r})"
    if why:
        return 2, [f"POWER REREAD REFUSED ({why})"]
    t0s = [c["t0_ms"] for servings in meta["servings"].values() for rec in servings for c in rec["cells"].values()]
    first_ms = min(t0s)
    from_s = math.ceil(first_ms / 1000 - POWER_LOOKBACK_S)
    to_s = int(datetime.fromisoformat(meta["finished_utc"]).timestamp()) + 2

    def write(target, data):
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(scrub_home(data), indent=1) + "\n")
        tmp.replace(target)

    reread = {"from_s": from_s, "to_s": to_s, "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

    def record_attempt(outcome):
        attempts_path = out_dir / "power-reread-attempts.json"
        attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
        attempts.append(dict(reread, outcome=outcome))
        write(attempts_path, attempts)

    try:
        records = timed_power_read(from_s, to_s, reread, read)
    except CouldNotMeasure as e:
        reread["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        record_attempt("refused: log read failed")
        return 2, [f"POWER REREAD REFUSED ({e})"]
    reread["records"] = len(records)
    reread["utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if not any(from_s * 1000 <= r[0] <= first_ms and r[1] == POWER_CLIENT and r[2] == POWER_DETAILS for r in records):
        record_attempt("refused: no clientId 2, details 0 record in the window")
        return 2, ["POWER REREAD REFUSED (no clientId 2, details 0 record in the 24 h before the first serving: the budget in "
                   "force there is not known, or the log no longer holds the window)"]
    trial = json.loads(json.dumps(meta))
    apply_power(trial, records)
    retry = replay_retries(trial)
    if retry != meta.get("retried"):
        record_attempt("refused: different retries")
        return 2, [f"POWER REREAD REFUSED (the read's flags choose retries {retry}, the job served {meta.get('retried')}: rerun the job)"]
    try:
        trial["power_read"] = True
        del trial["power_note"]
        trial["power_reread"] = reread
        kept_path.write_text(path.read_text())
        report_path = out_dir / "report.txt"
        if report_path.exists():
            (out_dir / "report.before-power-reread.txt").write_text(report_path.read_text())
        finish_units(trial, out_dir)

        write(path, trial)
        try:
            report = units_report(out_dir)
        except (CouldNotMeasure, KeyError, TypeError, ValueError) as e:
            report = [f"NO SCORE ({e!r})"]
        trial["verdicts"] = report
        write(path, trial)
        report_path.write_text("\n".join(report) + "\n")
    except Exception as e:
        record_attempt(f"apply failed: {type(e).__name__}: {str(e)[:120]}")
        raise
    record_attempt("applied")
    capped = sorted(int(g) for g, s in trial["servings"].items() if any(r["power_flag"] for r in s))
    return 2 if trial.get("determinism_fail") or report_refused(report) or units_all_none(report) else 0, [
        f"POWER REREAD {len(records)} records from {from_s} to {to_s}; power-flagged units {capped or 'none'}; "
        f"retries unchanged {retry}; kept_units {trial['kept_units']}; report.txt rewritten"] + report


def final_servings(meta):
    """{global index: (serving record, kept)}: a unit's latest serving when it passed its guards, else its first (a unit flagged on
    every serving is dropped and keeps its first serving's records; a unit is retried only while its latest serving is flagged, so
    every earlier one is flagged too); kept when that serving has no clock or power flag, or (revision 4) only a kept clock flag."""
    def passed(rec):
        return "clock_flag" in rec and "power_flag" in rec and not serving_flagged(rec, meta)  # missing fields: flagged
    out = {}
    for g, servings in (meta.get("servings") or {}).items():
        rec = servings[-1] if passed(servings[-1]) else servings[0]
        out[int(g)] = (rec, passed(rec))
    return out


def finish_units(meta, out_dir):
    """kept_units, determinism (an A/A job) and reply-hashes.json, from each unit's final serving."""
    final = final_servings(meta)
    served = {k: [g for g in meta.get("units") or [] if unit_kind(g)[0] == k] for k in KINDS}  # the plan, not the records
    kept = {}
    for k in KINDS:
        if served[k]:
            n = sum(1 for g in served[k] if g in final and final[g][1])
            for ctx in KIND_CONTEXTS[k]:
                kept[ctx] = [n, len(served[k])]
    meta["kept_units"] = kept
    turns = read_jsonl(out_dir / "turns.jsonl")
    hashes = final_hashes(meta, turns)
    names = [c["name"] for c in meta["cells"]]
    n_turns = sum(3 * (5 if unit_kind(g)[0] == "mixed" else 1) for g in meta.get("units") or [])
    if meta.get("job") == "aa" and not meta.get("dropped"):
        a, b = hashes.get("R", {}), hashes.get("R2", {})
        same = sum(1 for k in a if k in b and a[k] == b[k])
        meta["determinism"] = {"identical": same, "of": n_turns}
        meta["determinism_fail"] = not (same == n_turns and len(a) == len(b) == n_turns)
    if meta.get("smoke") or meta.get("dropped"):
        return
    written = {}
    for name in names:
        got = hashes.get(name, {})
        if len(got) == n_turns:
            ordered = [got[k] for k in sorted(got)]
            written[name] = {"hashes": ordered, "digest": reply_digest(ordered)}
    if written:
        (out_dir / "reply-hashes.json").write_text(json.dumps(written, indent=1) + "\n")


def final_hashes(meta, turns):
    """{cell: {(unit, slot, turn): sha256}} from each unit's final serving."""
    final = {g: rec["serving"] for g, (rec, _) in final_servings(meta).items()}
    out = {}
    for t in turns:
        if final.get(t["unit"]) == t["serving"]:
            out.setdefault(t["cell"], {})[(t["unit"], t["slot"], t["turn"])] = t["sha256"]
    return out


# -- scoring -----------------------------------------------------------------------------------------------------------------

def load_units_run(folder):
    folder = Path(folder)
    try:
        meta = json.loads((folder / "meta.json").read_text())
        turns = read_jsonl(folder / "turns.jsonl")
    except (OSError, ValueError) as e:
        raise CouldNotMeasure(f"{folder}: cannot read the run: {e}")
    if not isinstance(meta, dict) or meta.get("method") != UNITS_METHOD_VERSION:
        raise CouldNotMeasure(f"{folder}: not a method {UNITS_METHOD_VERSION} run")
    if meta.get("finished_utc") and meta.get("dropped") == {} and not meta.get("failed") and not meta.get("refused") and not turns:
        raise CouldNotMeasure(f"{folder}: a finished job with no turns.jsonl rows")
    for i, t in enumerate(turns):
        missing = [k for k in TURN_KEYS if k not in t]
        if missing:
            raise CouldNotMeasure(f"{folder}: turns.jsonl line {i + 1} lacks {', '.join(missing)}")
    return meta, turns


TURN_KEYS = ("unit", "slot", "turn", "size", "serving", "conv", "cell", "sha256", "decode_tok_s")


def eligible_turns(turns, cand):
    """Selected turns with an R speed, in unit order. A missing candidate speed gives no change."""
    by = {}
    for t in turns:
        by.setdefault((t["unit"], t["slot"], t["turn"]), {})[t["cell"]] = t
    for (g, slot, turn), cells in sorted(by.items()):
        r, c = cells.get("R"), cells.get(cand)
        if not r or r.get("decode_tok_s") is None:
            continue
        change = pct(c["decode_tok_s"], r["decode_tok_s"]) if c and c.get("decode_tok_s") is not None else None
        yield g, slot, turn, change


def line_turns(meta, turns, cand, ctx, part):
    """(per unit {g: [(slot, turn, change)]}, eligible, paired) for one line, over the final servings of kept units."""
    final = final_servings(meta)
    want = {"all": (1, 2, 3), "cold": (1,), "warm": (2, 3)}[part]
    selected = (t for t in turns if t["unit"] in final and final[t["unit"]][1] and final[t["unit"]][0]["serving"] == t["serving"]
                and t["size"] == ctx and t["turn"] in want)
    groups, eligible, paired = {}, 0, 0
    for g, slot, turn, change in eligible_turns(selected, cand):
        eligible += 1
        if change is not None:
            paired += 1
            groups.setdefault(g, []).append((slot, turn, change))
    return groups, eligible, paired


def kind_dropped(meta, kind):
    """(served, dropped) units of a kind: the plan's units, and those whose final serving is flagged, in global index order."""
    final = final_servings(meta)
    served = [g for g in meta.get("units") or [] if unit_kind(g)[0] == kind]  # the plan, not the records
    return served, [g for g in served if not (g in final and final[g][1])]


def kind_keep_problem(meta, kind, aa_rule):
    """Why a line of this kind gives no verdict for kept units, or None. Both job kinds need at least 85% of the kind's units kept
    (docs/benchmark.md, Method 4, Guards); a candidate line with a dropped unit must also pass the drop certificate in
    units_report."""
    served, dropped = kind_dropped(meta, kind)
    kept = len(served) - len(dropped)
    if kept >= AA_KEEP_SHARE * len(served):
        return None
    return f"units kept: {kept} of {len(served)}" if aa_rule else f"units flagged: {len(dropped)} of {len(served)}"


def drop_fills(line, dropped):
    """The candidate line's change (order_change) twice with each dropped unit filled in at every place (slot, turn) any kept
    unit of the line has: once with the lowest kept change at that place, once with the highest, as [(which, change)]. Each
    dropped unit joins its own serving-order group; each group's trimmed mean, and so their average, never decreases when one
    value grows, so any dropped conversations whose changes lie, place by place, within the kept units' range give a change
    between the two (docs/benchmark.md, Method 4, Guards)."""
    at = {}
    for g in sorted(line["groups"]):
        for slot, turn, c in line["groups"][g]:
            at.setdefault((slot, turn), []).append(c)
    kept = sorted(line["groups"])
    base = [[c for _, _, c in line["groups"][g]] for g in kept]
    orders = [r_first(unit_kind(g)[1]) for g in list(kept) + list(dropped)]
    out = []
    for which, pick in (("lowest", min), ("highest", max)):
        fill = [[pick(v) for _, v in sorted(at.items())] for _ in dropped]
        out.append((which, order_change(base + fill, orders)))
    return out


def line_word(change, cfloor):
    return "FASTER" if change > cfloor else "SLOWER" if change < -cfloor else "WITHIN NOISE"


def drop_certificate(line, dropped, cfloor, word):
    """The fills (drop_fills) whose label at the kept line's own floor cfloor differs from word, as ["<which> fill <label>"];
    empty when there is no dropped unit or both fills keep the label. The floor stays the kept line's (A/A floor times its spread
    factor): a spread factor recomputed per fill is not monotone in the fill, so it could not bound the fills between."""
    changed = []
    for which, change in drop_fills(line, dropped) if dropped else ():
        w2 = line_word(change, cfloor)
        if w2 != word:
            changed.append(f"{which} fill {w2} at {change:+.2f}%")
    return changed


def binom_two_sided(k, n):
    """Exact two-sided sign-test p value of k successes in n at p = 0.5 (twice the smaller tail, at most 1)."""
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def arm_flag_split(meta, cand):
    """(slower, n, p): of every serving with a clock flag that read both cells (first passes and retries alike), how many had the
    candidate cell's clock below R's, and the sign test's two-sided p. A flag drops or retries a unit, so flags that fall on one
    arm select the servings a verdict keeps. A revision 4 kept clock flag (kept_clock_flag) drops and retries nothing, so it
    selects nothing and is not counted."""
    slower = n = 0
    for recs in (meta.get("servings") or {}).values():
        for rec in recs:
            cells = rec.get("cells") or {}
            r, c = (cells.get("R") or {}).get("mhz"), (cells.get(cand) or {}).get("mhz")
            if not str(rec.get("clock_flag") or "").startswith("CLOCK FLAG") or not r or not c or kept_clock_flag(meta, rec):
                continue
            n += 1
            slower += c < r
    return slower, n, binom_two_sided(slower, n) if n else 1.0


def kept_flag_count(meta):
    """How many servings of the job (first passes and retries) carry a revision 4 kept clock flag."""
    return sum(1 for recs in (meta.get("servings") or {}).values() for rec in recs if kept_clock_flag(meta, rec))


def clock_gap_note(meta, kind):
    """'; clock gap ...' for the lines of a unit kind whose kept units' final servings include revision 4 kept clock flags: the
    median over those servings (every kept unit of the kind, whatever turns a line pairs) of C's minus R's median busy clock, in
    MHz and in % of R's, and how many; '' when there is none."""
    final = final_servings(meta)
    mhz, rel = [], []
    for g in kind_dropped(meta, kind)[0]:
        rec, kept = final.get(g, (None, False))
        if kept and kept_clock_flag(meta, rec):
            r, c = rec["cells"]["R"]["mhz"], rec["cells"]["C"]["mhz"]
            mhz.append(c - r)
            rel.append(pct(c, r))
    if not mhz:
        return ""
    return (f"; clock gap C minus R {statistics.median(mhz):+.0f} MHz ({statistics.median(rel):+.2f}%), median over "
            f"{len(mhz)} kept clock-flagged servings")


def score_line(meta, turns, cand, ctx, part, aa_rule, only=None):
    """{"label", "none" (a reason) or "change", "lo", "hi", "sd", "groups", "r_first", "c_first"} for one line."""
    kind = "mixed" if ctx in ("1k", "8k") else "16k"
    label = f"{ctx} {part}" if part != "all" else ctx
    out = {"label": label, "ctx": ctx, "part": part, "kind": kind}
    problem = kind_keep_problem(meta, kind, aa_rule) if only is None else None
    if problem:
        out["none"] = problem
        return out
    groups, eligible, paired = line_turns(meta, turns, cand, ctx, part)
    if only is not None:
        groups = {g: v for g, v in groups.items() if g in only}
        final = final_servings(meta)
        kept = [g for g in only if final.get(g, (None, False))[1]]
        if len(kept) < AA_KEEP_SHARE * len(only):
            out["none"] = f"units kept: {len(kept)} of {len(only)}"
            return out
        sub = line_turns({**meta, "servings": {str(g): meta["servings"][str(g)] for g in only if str(g) in meta["servings"]}}, turns, cand, ctx, part)
        eligible, paired = sub[1], sub[2]
    if eligible == 0:
        out["none"] = "no eligible turns"
        return out
    if paired < PAIRED_SHARE * eligible:
        out["none"] = f"paired turns: {paired} of {eligible}"
        return out
    ordered = [g for g in sorted(groups)]
    changes = [[c for _, _, c in groups[g]] for g in ordered]
    orders = [r_first(unit_kind(g)[1]) for g in ordered]
    per_order = {o: sum(1 for c, o2 in zip(changes, orders) if o2 == o and c) for o in (True, False)}
    if min(per_order.values()) < 2:
        out["none"] = (f"serving orders: {per_order[True]} R-first and {per_order[False]} C-first units with a change "
                       "(each order needs 2)")
        return out
    out["change"] = order_change(changes, orders)
    out["lo"], out["hi"], out["sd"] = unit_bootstrap(changes, seed=0, strata=orders)
    out["groups"] = {g: groups[g] for g in ordered}
    out["r_first"] = trimmed_mean([c for g in ordered if r_first(unit_kind(g)[1]) for _, _, c in groups[g]])
    out["c_first"] = trimmed_mean([c for g in ordered if not r_first(unit_kind(g)[1]) for _, _, c in groups[g]])
    return out


def aa_floor(line):
    """The A/A floor of a scored line: the larger magnitude of its interval's bounds, at least FLOOR_MIN; None for a NONE line."""
    if "change" not in line:
        return None
    return max(abs(line["lo"]), abs(line["hi"]), FLOOR_MIN)


def donor_units(aa_meta, aa_turns, kind):
    """The A/A job's kept units of a kind, in global index order: [{(slot, turn): change}] with the valid (paired) changes only,
    each place's context length {(slot, turn): ctx}, and each donor's serving order [True when R served first]."""
    final = final_servings(aa_meta)
    donors, ctx_of, orders = [], {}, []
    for g in sorted(final):
        if unit_kind(g)[0] != kind or not final[g][1]:
            continue
        rec, _ = final[g]
        cells = {}
        for t in aa_turns:
            if t["unit"] == g and t["serving"] == rec["serving"]:
                cells.setdefault((t["slot"], t["turn"]), {})[t["cell"]] = t
                ctx_of[(t["slot"], t["turn"])] = t["size"]
        changes = {}
        for place in sorted(cells):
            r, c = cells[place].get("R"), cells[place].get("R2")
            if r and c and r.get("decode_tok_s") is not None and c.get("decode_tok_s") is not None:
                changes[place] = pct(c["decode_tok_s"], r["decode_tok_s"])
        donors.append(changes)
        orders.append(r_first(unit_kind(g)[1]))
    return donors, ctx_of, orders


def spread_factor(line, donors, ctx_of, orders, seed=1):
    """(factor, None) or (None, why) for a candidate line (docs/benchmark.md, Method 4, The candidate floor). T, the line's paired
    turns, never changes. orders: each donor's serving order (donor_units). A noise draw gives each unit of T one donor unit of
    its kind served in the same order (rng.choice over those donors in global index order), and each turn of the unit the donor's change at the same place, or, where the donor has none, one rng.choice from the
    pool of the valid changes of every donor served in the unit's order at the same context length and turn number (that
    order's whole context-length pool when that is empty), so no fill carries the other order's position shift.
    Each of the 2,000 draws takes one noise draw x and computes the trimmed mean over T of (candidate change + x) and of x alone;
    the generator makes no other call."""
    ctx = line["ctx"]
    if not donors:
        return None, "spread factor: no donor turns"
    if len(orders) != len(donors):
        raise ValueError("spread_factor: orders and donors differ in length")
    pool_turn, pool_ctx = {True: {}, False: {}}, {True: [], False: []}
    for d, o in zip(donors, orders):
        for (slot, turn), v in sorted(d.items()):
            if ctx_of.get((slot, turn)) == ctx:
                pool_turn[o].setdefault(turn, []).append(v)
                pool_ctx[o].append(v)
    if not pool_ctx[True] and not pool_ctx[False]:
        return None, "spread factor: no donor turns"
    units = sorted(line["groups"])
    unit_orders = [r_first(unit_kind(g)[1]) for g in units]
    same = {o: [d for d, o2 in zip(donors, orders) if o2 == o] for o in (True, False)}
    if any(not same[o] for o in unit_orders):
        return None, "spread factor: no donor served in a unit's order"
    if any(not pool_ctx[o] for o in unit_orders):
        return None, "spread factor: no donor turns in a unit's order"
    rng = random.Random(seed)

    def noise():
        x = {}
        for g, o in zip(units, unit_orders):
            d = rng.choice(same[o])
            for slot, turn, _ in sorted(line["groups"][g]):
                v = d.get((slot, turn))
                x[(g, slot, turn)] = v if v is not None else rng.choice(pool_turn[o].get(turn) or pool_ctx[o])
        return x
    cand_stats, noise_stats = [], []
    for _ in range(BOOT_DRAWS):
        x = noise()
        cand_stats.append(order_change([[c + x[(g, s, t)] for s, t, c in line["groups"][g]] for g in units], unit_orders))
        noise_stats.append(order_change([[x[(g, s, t)] for s, t, _ in line["groups"][g]] for g in units], unit_orders))
    return spread_factor_ratio(cand_stats, noise_stats)


def units_floor_source_problem(folder, provisional=None, cand_meta=None):
    """Why a --noise-from folder is not a floor source for this candidate job, or None (docs/benchmark.md, Method 4, The A/A job).
    Each check is separate, and a missing field or one of the wrong type refuses. provisional: the candidate's meta at its start
    (fields known then); cand_meta: its finished meta."""
    cand = cand_meta or provisional
    try:
        aa = json.loads((Path(folder) / "meta.json").read_text())
    except (OSError, ValueError):
        return f"{folder}: not a floor source: no readable meta.json"
    if not isinstance(aa, dict):
        return f"{folder}: not a floor source: meta.json is not an object"

    def why():
        if aa.get("method") != UNITS_METHOD_VERSION or aa.get("job") != "aa":
            return "not a method 4 A/A job"
        # revision 4 changed only how a candidate with an outside C reads clock flags, not the A/A job, so a revision 4 job may
        # take its floor from a revision 3 A/A; every other pair needs the same revision
        if aa.get("method_revision", 0) != cand.get("method_revision", 0) \
                and (aa.get("method_revision"), cand.get("method_revision")) != (3, 4):
            return f"method_revision differs: the A/A has {aa.get('method_revision', 0)!r}, this job {cand.get('method_revision', 0)!r}"
        for key in ("chip", "gpu_cores", "memory_gb", "method", "units"):
            if key not in aa or aa.get(key) != cand.get(key):
                return f"{key} differs: the A/A has {aa.get(key)!r}, this job {cand.get(key)!r}"
            if aa[key] in (None, "", "unknown"):
                return f"{key} was not read"
        if not (aa.get("set") or {}).get("sha256") or aa["set"]["sha256"] != (cand.get("set") or {}).get("sha256"):
            return "the set file's sha256 differs"
        for key in ("failed", "refused", "decode_note"):
            if aa.get(key):
                return f"the A/A job has {key}: {aa[key]}"
        if aa.get("dropped") != {} or aa.get("determinism_fail") is not False or not aa.get("finished_utc"):
            return "the A/A job did not finish with every cell measured and its determinism passed"
        try:
            fin = datetime.fromisoformat(aa["finished_utc"])
            start = datetime.fromisoformat(cand["started_utc"])
            gap = (start - fin).total_seconds()
        except (KeyError, ValueError, TypeError):
            return "finished_utc or started_utc is missing or not ISO 8601 with an offset"
        if fin.tzinfo is None or start.tzinfo is None or not 0 <= gap <= NOISE_MAX_AGE_S:
            return f"the A/A finished {aa.get('finished_utc')}, not within the 24 hours before this job started"
        if aa.get("smoke") is not False:
            return "it is a smoke run"
        swap = aa.get("swap_flag")
        names = [c.get("name") for c in aa.get("cells") or [] if isinstance(c, dict)]
        if not isinstance(swap, dict) or not names or set(swap) != set(names) or any(v is not False for v in swap.values()):
            return "the A/A has a swap flag, or did not record one for every cell"
        kept = aa.get("kept_units")
        want = {ctx for g in aa["units"] for ctx in KIND_CONTEXTS[unit_kind(g)[0]]}
        if not isinstance(kept, dict) or set(kept) != want or not all(
                isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v) and 0 <= v[0] <= v[1]
                for v in kept.values()):
            return f"kept_units {kept!r} is not of its shape"
        # a length kept under 85% gives no floor (its A/A line reads NONE, so the candidate's lines there print no A/A floor);
        # the other lengths still serve
        det = aa.get("determinism")
        n = sum(3 * (5 if unit_kind(g)[0] == "mixed" else 1) for g in aa["units"])
        if not isinstance(det, dict) or det.get("identical") != n or det.get("of") != n:
            return f"determinism {det!r} is not {n} of {n}"
        if not isinstance(aa.get("power_read"), bool) or (cand_meta and aa["power_read"] != cand_meta.get("power_read")):
            return f"power_read {aa.get('power_read')!r} is not a boolean equal to this job's {cand.get('power_read')!r}"
        ra = next((c for c in aa.get("cells") or [] if isinstance(c, dict) and c.get("name") == "R"), None)
        rc = next((c for c in cand.get("cells") or [] if isinstance(c, dict) and c.get("name") == "R"), None)
        if ra is None or rc is None:
            return "a job has no cell named R"
        keys = ("engine", "env", "checkpoint") + (("checkpoint_fingerprint", "drafter_fingerprint") if cand_meta else ())
        for key in keys:
            if key not in ra or key not in rc or ra[key] != rc[key]:
                return f"R's {key} differs"
        if not cand_meta:  # at the job's start: the command and the sha are read later, and checked when the job is scored
            return None
        e = ra["engine"]
        ca, cc = ((aa.get("engines") or {}).get(e) or {}).get("command"), ((cand.get("engines") or {}).get(e) or {}).get("command")
        if not isinstance(ca, str) or ca != cc:
            return "R's engine command differs"
        la, lc = (aa.get("lesto_versions") or {}).get(e), (cand.get("lesto_versions") or {}).get(e)
        lesto_r = "{lesto}" in ca or "{previous}" in ca or la is not None or lc is not None  # R serves a Lesto binary: both jobs need its read sha
        if lesto_r and (not (la or {}).get("sha") or la["sha"] != (lc or {}).get("sha")):
            return "R's Lesto sha differs or was not read"  # R is a Lesto build in either job: both need one read sha
        return None
    try:
        problem = why()
    except (KeyError, TypeError, ValueError) as e:
        problem = f"a field is missing or of the wrong type ({e})"
    return f"{folder}: not a floor source: {problem}" if problem else None


QUALITY_FIELDS = ("engine", "engine_command", "checkpoint", "checkpoint_fingerprint", "drafter_fingerprint", "lesto_sha", "env")


def same_quality_line(meta, quality_from, cell="C"):
    """SAME QUALITY PASS, FAIL or NONE for a cell from two quality suite runs (candidate, reference): the label quality.py's own pair
    rule gives, carried only when the candidate run matches this job's cell on every field of QUALITY_FIELDS."""
    cand_dir, ref_dir = quality_from
    try:
        qmeta = json.loads((Path(cand_dir) / "meta.json").read_text())
    except (OSError, ValueError):
        return "SAME QUALITY NONE (the candidate quality run has no readable meta.json)"
    c = next(x for x in meta["cells"] if x["name"] == cell)
    want = {"engine": c["engine"], "engine_command": (meta["engines"].get(c["engine"]) or {}).get("command"), "checkpoint": c["checkpoint"],
            "checkpoint_fingerprint": c.get("checkpoint_fingerprint"), "drafter_fingerprint": c.get("drafter_fingerprint"),
            "lesto_sha": (meta.get("lesto_versions", {}).get(c["engine"]) or {}).get("sha"), "env": c.get("env")}
    if "env" not in qmeta:
        return "SAME QUALITY NONE (env not recorded)"
    for key in QUALITY_FIELDS:
        if key not in qmeta or qmeta[key] != want[key]:
            return f"SAME QUALITY NONE ({key})"
    spec = importlib.util.spec_from_file_location("lesto_quality", Path(__file__).resolve().parent / "quality.py")
    quality = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quality)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        quality.pair_command(argparse.Namespace(candidate=str(cand_dir), reference=str(ref_dir), across_checkpoints=False, no_verdict=False))
    labels = [line for line in buf.getvalue().splitlines() if line.startswith("SAME QUALITY ")]
    return labels[-1] if labels else "SAME QUALITY NONE (quality.py printed no label)"


def fmt_pct(x):
    return f"{x:+.2f}%"


def units_report(run_dir, noise_from=None, quality_from=None):
    """The method 4 report lines for a finished job. An A/A job prints its floors; a candidate job (or an A/A job given
    --noise-from, its R2 read as C: the null check) prints a verdict per line against the floor source's floors."""
    meta, turns = load_units_run(run_dir)
    head = [f"# Bench report: {meta['run_id']}" + (" (SMOKE: not a result)" if meta.get("smoke") else ""),
            f"Method {UNITS_METHOD_VERSION} revision {meta.get('method_revision', 0)} ({'accepted' if ACCEPTED_AA_RUNS else NOT_ACCEPTED}), {meta['mode']}, {meta['checkpoint']} checkpoint; "
            f"{meta['chip']}, {meta['gpu_cores']} GPU cores, {meta['memory_gb']} GB, macOS {meta['macos']}; units {len(meta['units'])}.",
            f"Cells: " + ", ".join(f"{c['name']} {c['engine']}" for c in meta["cells"]) + f"; Lesto {meta.get('lesto_version')}."]
    if meta.get("failed"):
        return head + [meta["failed"]]
    if meta.get("refused"):
        return head + [f"NOT MEASURED (refused: {meta['refused']})"]
    if not meta.get("finished_utc"):
        return head + ["NOT FINISHED (the job stopped before it finished: not a result)"]
    if meta.get("dropped") != {}:
        dropped = meta.get("dropped")
        whys = list(dropped.values()) if isinstance(dropped, dict) else ["the job did not record which cells it dropped"]
        return head + [f"NOT MEASURED ({why})" for why in whys]
    if meta.get("decode_note"):
        return head + [f"NOT MEASURED ({meta['decode_note']})"]
    if meta.get("smoke"):
        segs = meta["servings"][str(meta["smoke_unit"])][-1]["cells"]
        out = head + ["SMOKE: no verdicts"] + [f"SERVER START {n} {s.get('server_start_s')} s" for n, s in segs.items()]
        return out + (["NO VERDICT (--noise-from: a smoke run is never scored)"] if noise_from else [])
    lines = list(head)
    lines += unit_guard_lines(meta)
    power_note = meta.get("power_note")
    if power_note:
        lines.append(power_note)
    names = [c["name"] for c in meta["cells"]]
    planned = {ctx for g in meta["units"] for ctx in KIND_CONTEXTS[unit_kind(g)[0]]}
    contexts = [ctx for ctx in CONTEXTS if ctx in planned]
    if set(meta.get("kept_units") or {}) != planned:
        return lines + [f"NOT MEASURED (kept_units {meta.get('kept_units')!r} does not cover the served lengths)"]
    if not isinstance(meta.get("swap_flag"), dict) or set(meta["swap_flag"]) != set(names):
        return lines + ["NOT MEASURED (the swap flag was not recorded for every cell)"]
    swaps = [n for n in names if meta["swap_flag"][n]]
    lines += [f"SWAP FLAG {n}" for n in swaps]
    det = meta.get("determinism") or {}
    n_turns = sum(3 * (5 if unit_kind(g)[0] == "mixed" else 1) for g in meta["units"])
    det_pass = meta.get("determinism_fail") is False and det.get("identical") == det.get("of") == n_turns
    if meta["job"] == "aa" and not noise_from:
        if not det_pass:
            return lines + [f"DETERMINISM FAIL ({det.get('identical')} of {det.get('of')} identical, {n_turns} served): the job is invalid, no floor"]
        lines.append(f"DETERMINISM PASS ({det.get('identical')} of {det.get('of')})")
        for ctx in contexts:
            for part in PARTS:
                ln = score_line(meta, turns, "R2", ctx, part, aa_rule=True)
                lines.append(aa_line(ln))
                lines += order_lines(ln, aa_floor(ln))
            if ctx == "16k":
                first = [unit_global("16k", k) for k in range(FIRST_16K_UNITS)]
                if set(first) <= set(meta["units"]):
                    ln = score_line(meta, turns, "R2", "16k", "all", aa_rule=True, only=first)
                    ln["label"] = "16k (first 20 units)"
                    lines.append(aa_line(ln))
                    lines += order_lines(ln, aa_floor(ln))
        for ctx in contexts:
            ln = score_line(meta, turns, "R2", ctx, "all", aa_rule=True)
            if "change" in ln:
                ok = (aa_floor(ln) < 0.30 and ln["sd"] <= 0.076 and meta["kept_units"][ctx][0] == meta["kept_units"][ctx][1]
                      and meta.get("power_read") is True and not swaps)
                lines.append(f"ACCEPTANCE {ctx} floor {aa_floor(ln):.2f} sd {ln['sd']:.3f} kept {meta['kept_units'][ctx][0]} of {meta['kept_units'][ctx][1]} "
                             f"power_read {str(meta.get('power_read')).lower()}: {'met' if ok else 'missed'}")
        return lines
    # a candidate job, or an A/A job read as a candidate against another A/A job's floor (the null check)
    cand = "C" if meta["job"] == "pair" else "R2"
    if cand == "R2" and not det_pass:
        return lines + ["NO VERDICT (the scored A/A job's determinism check did not pass)"]
    source = noise_from or meta.get("noise_from")
    if isinstance(source, str):
        source = os.path.expanduser(source)  # meta.json writes a path under the home folder with a leading ~ (scrub_home)
    if not source:
        return lines + ["NO VERDICT (no --noise-from: a candidate needs a method A/A job's floor)"]
    view = meta if cand == "C" else {**meta, "cells": [c if c["name"] != "R2" else {**c, "name": "C"} for c in meta["cells"]]}
    problem = units_floor_source_problem(source, cand_meta=view)
    if problem:
        return lines + [f"NO VERDICT ({problem})"]
    aa_meta, aa_turns = load_units_run(source)
    if aa_meta.get("determinism_fail"):
        return lines + ["NO VERDICT (the A/A job's determinism check failed)"]
    if cand == "C":
        hashes = final_hashes(meta, turns)
        keys = sorted(hashes.get("R", {}))
        conv_of = {(t["unit"], t["slot"], t["turn"]): (t["conv"], t["turn"]) for t in turns}
        h = {n: {conv_of[k]: v for k, v in hashes.get(n, {}).items()} for n in ("R", "C")}
        cached = {n: {} for n in ("R", "C")}
        final = {g: rec["serving"] for g, (rec, _) in final_servings(meta).items()}
        for t in turns:
            if final.get(t["unit"]) == t["serving"] and t["cell"] in cached:
                cached[t["cell"]][(t["conv"], t["turn"])] = t.get("cached_tokens")
        exact = exact_line("C", "R", [conv_of[k] for k in keys], h, {}, cached)
        lines.append(exact)
        if exact.startswith("EXACT PASS"):
            lines.append(f"SCOPE C {units_scope(meta)}")
    verdicts, factors = {}, {}
    slower, n_flags, p_arm = arm_flag_split(meta, cand)
    arm_problem = (f"arm-dependent clock flags: {cand} slower on {slower} of {n_flags} (sign test p {p_arm:.3f})"
                   if p_arm <= ARM_FLAG_P else None)
    n_kept_flags = kept_flag_count(meta)
    lines.append(f"ARM FLAGS {cand} slower on {slower} of {n_flags} clock-flagged servings, p {p_arm:.3f}"
                 + (" (no verdict)" if arm_problem else "")
                 + (f"; {n_kept_flags} more kept (revision 4: an outside candidate, budgets at or above the gate), not counted"
                    if n_kept_flags else ""))
    if arm_problem:  # a job whose flags select servings by arm has no verdict at any length: the exit status says so too
        lines.append(f"NO VERDICT ({arm_problem})")
    for ctx in contexts:
        donors, ctx_of, orders = donor_units(aa_meta, aa_turns, "mixed" if ctx in ("1k", "8k") else "16k")
        for part in PARTS:
            ln = score_line(meta, turns, cand, ctx, part, aa_rule=False)
            gap_note = clock_gap_note(meta, ln["kind"]) if cand == "C" else ""  # on every line of a kind that kept one
            aa_ln = score_line(aa_meta, aa_turns, "R2", ctx, part, aa_rule=True)
            floor = aa_floor(aa_ln)
            if floor is None:  # first: rerunning the candidate alone cannot give this line a verdict
                lines.append(f"{ln['label']} NONE (no A/A floor){gap_note}")
                lines.append(f"ORDER {ln['label']} n/a")
                continue
            if "change" not in ln:
                lines.append(f"{ln['label']} NONE ({ln['none']}){gap_note}")
                lines.append(f"ORDER {ln['label']} n/a")
                continue
            factor, why = spread_factor(ln, donors, ctx_of, orders)
            if factor is None:
                lines.append(f"{ln['label']} NONE ({why}){gap_note}")
                lines.append(f"ORDER {ln['label']} n/a")
                continue
            cfloor = floor * factor
            word = "FASTER" if ln["change"] > cfloor else "SLOWER" if ln["change"] < -cfloor else "WITHIN NOISE"
            if arm_problem:  # first: it voids every line, whatever else a line would read
                lines.append(f"{ln['label']} NONE ({arm_problem}){gap_note}")
                lines.append(f"ORDER {ln['label']} n/a")
                continue
            served_k, dropped = kind_dropped(meta, ln["kind"])
            changed = drop_certificate(ln, dropped, cfloor, word)
            if changed:
                lines.append(f"{ln['label']} NONE (units flagged: {len(dropped)} of {len(served_k)}; read {word} on kept units, "
                             f"{', '.join(changed)}){gap_note}")
                lines.append(f"ORDER {ln['label']} n/a")
                continue
            if dropped:
                lines.append(f"DROPS {ln['label']} {len(dropped)} of {len(served_k)} units: the label holds with them filled, "
                             "place by place, by the lowest and the highest kept change at that place")
            verdicts[(ctx, part)] = word
            factors[(ctx, part)] = factor
            scope = "" if power_note is None else "; power not read on this chip"
            lines.append(f"{word} {ln['label']} {fmt_pct(ln['change'])} floor {cfloor:.2f}% (spread factor {factor:.2f}); "
                         f"spread over conversations [{ln['lo']:+.2f}, {ln['hi']:+.2f}] sd {ln['sd']:.3f}{scope}{gap_note}")
            lines += order_lines(ln, cfloor)
    served = [ctx for ctx in CONTEXTS if ctx in contexts]
    if cand == "C":
        reasons = []
        if served != list(CONTEXTS):
            reasons.append(f"this job serves {', '.join(served)} only; the other unit kind needs its own job with the same R and C")
        not_faster = [ctx for ctx in served if verdicts.get((ctx, "all")) != "FASTER"]
        if not_faster:
            reasons.append("not FASTER at " + ", ".join(not_faster))
        if swaps:
            reasons.append("swap flag")
        lines.append("HEADLINE faster at every context length" if not reasons else f"HEADLINE NO ({'; '.join(reasons)})")
        lines.append("A claim states the set change (each serving order's 40% trimmed mean of the per-turn changes, the two "
                     "averaged), never that the set decodes x% faster.")
        if quality_from:
            lines.append(same_quality_line(meta, quality_from))
    else:  # the null check: every length's all-turns line WITHIN NOISE with a spread factor of at most NULL_FACTOR_MAX
        for ctx in served:
            word, f = verdicts.get((ctx, "all")), factors.get((ctx, "all"))
            ok = word == "WITHIN NOISE" and f is not None and f <= NULL_FACTOR_MAX and not swaps
            lines.append(f"NULL CHECK {ctx} {word or 'NONE'}" + (f" spread factor {f:.2f}" if f is not None else "")
                         + f": {'met' if ok else 'missed'}")
        if quality_from:
            lines.append("NO VERDICT (--quality-from: an A/A job read as a candidate has no quality label)")
    return lines


def aa_line(ln):
    if "change" not in ln:
        return f"A/A {ln['label']} NONE ({ln['none']})"
    return (f"A/A {ln['label']} {fmt_pct(ln['change'])} [{ln['lo']:+.3f}, {ln['hi']:+.3f}] sd {ln['sd']:.3f} floor {aa_floor(ln):.2f}% "
            f"units {len(ln['groups'])}")


def order_lines(ln, floor):
    """The set change over R-first and C-first units, and ORDER FLAG when they differ by more than twice the line's floor."""
    if "change" not in ln or floor is None or ln["r_first"] is None or ln["c_first"] is None:
        return [f"ORDER {ln['label']} n/a"]
    gap = ln["r_first"] - ln["c_first"]
    word = "ORDER FLAG" if abs(gap) > 2 * floor else "ORDER"
    return [f"{word} {ln['label']} R first {fmt_pct(ln['r_first'])} C first {fmt_pct(ln['c_first'])}"]


def unit_guard_lines(meta):
    """Per unit: its clock and power flags, thermal pressure, retries and drops."""
    out = []
    for g, servings in sorted(((int(k), v) for k, v in (meta.get("servings") or {}).items())):
        for rec in servings:
            power = rec.get("power")
            touched = [n for n, w in (power or {}).items() if w["state"] == "touched"]
            therm = {n: c.get("therm") for n, c in rec["cells"].items()}
            bits = [f"UNIT {g} serving {rec['serving']} order {'/'.join(rec['order'])}"]
            if rec.get("clock_flag"):
                bits.append(rec["clock_flag"])
                if kept_clock_flag(meta, rec):
                    bits.append("clock flag kept (revision 4: an outside candidate, budgets at or above the gate)")
            if rec.get("power_flag"):
                bits.append("POWER FLAG " + (", ".join(n for n, w in power.items() if w["state"] == "capped") if power
                                             else "(power not read for this serving)"))
            if touched:
                bits.append("power touched " + ", ".join(touched))
            bits.append("thermal pressure " + ", ".join(f"{n} {v}" for n, v in therm.items()))
            gate = rec.get("gate")
            if gate and gate.get("start_c") is not None:
                bits.append(f"start {gate['start_c']} C")
            if gate and "waited_s" in gate:
                mw = lambda b: "none in force" if b is None else f"{b} mW"
                bits.append(f"gate budget {mw(gate['budget_start'])} -> {mw(gate['budget_end'])} after {gate['waited_s']} s")
            out.append("; ".join(bits))
    final = final_servings(meta)
    dropped = [g for g, (_, kept) in sorted(final.items()) if not kept]
    if dropped:
        out.append("DROPPED UNITS " + ", ".join(str(g) for g in dropped))
    return out


def units_scope(meta):
    used = meta.get("set") or {}
    if GENERAL_80_SHA256 and used.get("sha256") == GENERAL_80_SHA256:
        # the claim names only what the job served: a one-kind job its own lengths, a smoke its one unit
        served = ("one unit of general-80 (a smoke)" if meta.get("smoke")
                  else {"mixed": "general-80's mixed units (English and Italian, 1k and 8k)",
                        "16k": "general-80's 16k units (English and Italian, 16k)"}.get(meta.get("kinds"),
                                                                                       "general-80 (English and Italian, 1k to 16k)"))
        scope = f"byte-identical on {served} on this machine, {EXACT_SCOPE_ORDER}"
    else:
        scope = (f"byte-identical on the set '{used.get('name')}' (sha256 {str(used.get('sha256'))[:12]}, {used.get('conversations')} "
                 f"conversations), not the published general-80, on this machine, {EXACT_SCOPE_ORDER}")
    c = next(x for x in meta["cells"] if x["name"] == "C")
    if c.get("checkpoint") == "lesto" and "LESTO_LATIN_HEAD_OFF" not in (c.get("env") or {}):
        scope += "; " + EXACT_SCOPE_LATIN_HEAD
    return scope


def score_command(args):
    """Score a finished method 4 job again: an A/A job's floors, a candidate's verdicts, or with --noise-from an A/A job read as a
    candidate (the null check)."""
    try:
        lines = units_report(args.run, noise_from=args.noise_from, quality_from=args.quality_from)
    except CouldNotMeasure as e:
        print(e, flush=True)
        return 2
    except (KeyError, TypeError, ValueError) as e:
        print(f"{args.run}: a meta.json or turns.jsonl field is missing or of the wrong type ({e!r})", flush=True)
        return 2
    print("\n".join(lines), flush=True)
    return 2 if report_refused(lines) or units_all_none(lines) else 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run a mode's tests into a new folder")
    r.add_argument("--mode", required=True, help="release or field (method 2); general-release, general-pld, general-optin or general-field (method 3); units-aa or units-pair (method 4)")
    r.add_argument("--config", default=str(Path(__file__).with_name("bench-config.json")))
    r.add_argument("--lesto", help="the Lesto binary under test")
    r.add_argument("--previous", help="the previous release's binary, for --mode release")
    r.add_argument("--out", help="a new folder; default bench-results/<time>-<mode> (method 3: bench-results/<run id>)")
    r.add_argument("--port", type=int, default=8321)
    r.add_argument("--rest", type=rest_seconds, default=None, help="seconds between servers, so memory is returned, 0 to 3600 (default 15; method 3: 60)")
    r.add_argument("--smoke", nargs="?", const=True, default=False, metavar="CONVERSATION",
                   help="one short pass to prove every engine answers; never a result. Method 3: one conversation per cell, block 1's first or the one named")
    g = r.add_argument_group("method 3 (--mode general-*)")
    g.add_argument("--checkpoint", choices=CHECKPOINTS, help="the checkpoint's job: standard or lesto")
    g.add_argument("--engine", help="the other engine, with --mode general-field")
    g.add_argument("--optin", help="the opt-in fast mode, with --mode general-optin")
    g.add_argument("--run-id", help="default <kind>-<checkpoint, engine or opt-in>-<UTC date and time>, for example release-standard-20261215T0912Z")
    g.add_argument("--set", default=None, help="the set folder; default scripts/bench-sets/general-70 (method 4: general-80)")
    g.add_argument("--macmon", help="the macmon binary (default: the one on PATH or under ~/homebrew/bin); without it the run waits --rest between servers, records no clocks and is never published")
    g.add_argument("--noise-from", help="method 3: a finished standard release run on this machine, for the noise gap; every job but the "
                                        "standard release job needs one. Method 4: a method 4 A/A job's folder, which --mode units-pair needs")
    u = r.add_argument_group("method 4 (--mode units-aa or units-pair; --checkpoint, --run-id, --set, --macmon and --noise-from apply too)")
    u.add_argument("--ref", help="the reference cell R's engine")
    u.add_argument("--cand", help="the candidate cell C's engine, with --mode units-pair")
    u.add_argument("--kinds", choices=("both", "mixed", "16k"), default="both", help="the unit kinds the job serves (default both)")
    u.add_argument("--quality-from", nargs=2, metavar=("CANDIDATE_RUN", "REFERENCE_RUN"), help="two quality suite runs, for the Same quality label")
    s = sub.add_parser("score", help="score a finished method 4 job again; an A/A job with --noise-from is read as a candidate (the null check)")
    s.add_argument("run")
    s.add_argument("--noise-from", help="a method 4 A/A job's folder")
    s.add_argument("--quality-from", nargs=2, metavar=("CANDIDATE_RUN", "REFERENCE_RUN"))
    w = sub.add_parser("power-reread", help="read a finished method 4 job's power again when the log refused its own read; "
                                              "refused when the read would have chosen other retries")
    w.add_argument("run")
    p = sub.add_parser("report", help="print a finished run's report")
    p.add_argument("run")
    h = sub.add_parser("compare-hashes", help="compare a method 3 run's reply hashes with a reference reply-hashes.json")
    h.add_argument("run")
    h.add_argument("reference")
    c = sub.add_parser("compare", help="what changed between two runs")
    c.add_argument("old")
    c.add_argument("new")
    return ap


def main():
    args = build_parser().parse_args()
    if args.command == "run":
        return run(args)
    if args.command == "score":
        return score_command(args)
    if args.command == "power-reread":
        code, lines = power_reread(args.run)
        print("\n".join(lines))
        return code
    if args.command == "report":
        print(report_run(args.run))
        return 0
    if args.command == "compare-hashes":
        code, text = compare_hashes(args.run, args.reference)
        print(text)
        return code
    comparable, text = compare_runs(args.old, args.new)
    print(text)
    return 0 if comparable else 2


if __name__ == "__main__":
    sys.exit(main())
