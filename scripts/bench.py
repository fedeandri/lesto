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
import hashlib
import json
import os
import platform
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

    def __init__(self, name, command, port, log_path, env=None):
        self.name, self.command, self.port, self.log_path = name, command, port, log_path
        self.env = env  # None: the server inherits this process's environment (method 2)

    def __enter__(self):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise CouldNotMeasure(f"port {self.port} is already in use")
        if not isinstance(self.command, list):
            raise CouldNotMeasure(f"{self.name}: the server command must be an argv list (fill_argv), never a shell string")
        self.log = open(self.log_path, "a")
        try:
            self.proc = subprocess.Popen(self.command, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True, env=self.env)
        except OSError as e:
            self.log.close()
            raise CouldNotMeasure(f"{self.name} could not start: {e}")
        deadline = time.monotonic() + START_TIMEOUT_S
        try:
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
            self.__exit__()
            raise

    def group_alive(self):
        try:
            os.killpg(self.proc.pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False

    def __exit__(self, *_):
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
    """The environment a cell's server starts with. The closed environment replaces this (method 3, docs/benchmark.md, What a job serves)."""
    return dict(os.environ, **cell["env"])


CLOSED_ENV_KEEP = ("PATH", "HOME", "TMPDIR", "USER")
COOLDOWN_POLL_S = 2  # seconds between temperature readings while the GPU cools
BUSY_ACTIVE = 0.5  # a clock sample counts only when the GPU was at least this active
CLOCK_GAP_PCT = 1.0  # the report flags two compared cells whose block median clocks differ by more than this
MIN_DECODE_TOKENS = 20  # a turn has a decode speed only from this many completion tokens
MIN_EVENTS_PER_TOKEN_M3 = 0.25
MAX_MISSING_SPEED_SHARE = 0.10


def closed_env(cell_env):
    """A Lesto server's whole environment in method 3 (docs/benchmark.md, What a job serves): four variables from the parent, the locale and the kernel-table
    switch, then the cell's own switches. A switch left in the shell never reaches a cell."""
    env = {k: os.environ[k] for k in CLOSED_ENV_KEEP if k in os.environ}
    env.update({"LC_ALL": "C", "MLX_SERVE_KERNEL_TABLE": "off"})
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
    """A turn's decode tok/s, or None when it has none: under 20 completion tokens, under 0.25 text events per token, no first
    event count, or no time between the first and last text event. (tokens after the first event) / (first to last event)."""
    tokens, first = rec["completion_tokens"], rec.get("first_event_tokens")
    if tokens < MIN_DECODE_TOKENS or rec["events"] / tokens < MIN_EVENTS_PER_TOKEN_M3 or first is None:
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
    MLX_SERVE_LATIN_HEAD_OFF at all (the server turns the head off whenever the variable is present) has the full head;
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
    if cell.get("checkpoint", meta.get("checkpoint")) == "lesto" and "MLX_SERVE_LATIN_HEAD_OFF" not in (cell.get("env") or {}):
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


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run a mode's tests into a new folder")
    r.add_argument("--mode", required=True, help="release or field (method 2); general-release, general-pld, general-optin or general-field (method 3)")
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
    g.add_argument("--set", default=str(DEFAULT_SET), help="the set folder; default scripts/bench-sets/general-70")
    g.add_argument("--macmon", help="the macmon binary (default: the one on PATH or under ~/homebrew/bin); without it the run waits --rest between servers, records no clocks and is never published")
    g.add_argument("--noise-from", help="a finished standard release run on this machine, for the noise gap; every job but the standard release job needs one")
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
