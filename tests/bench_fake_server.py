#!/usr/bin/env python3
"""A fake OpenAI-style streaming server for tests/test_bench.py. Records each request, reuses a matching prefix like an engine.

    bench_fake_server.py --port N --record FILE [--reasoning] [--short] [--fail-load] [--error-event] [--no-finish] [--finish-error] [--buffered] [--buffered-first] [--batched] [--hidden-reasoning] [--long-prompt] [--delay S]
    method 3 (tests/test_bench_general.py): [--general] [--reply-tokens N] [--tokens-per-event N] [--crash-at N] [--prompt-offset N] [--differ-on TEXT] [--log-line TEXT] [--env-file FILE] [--tokenize-record FILE]
    POST /tokenize answers {"tokens": [...]}: one token per 4 bytes of "content" (at least one)."""
import argparse
import hashlib
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--record", required=True)
ap.add_argument("--reasoning", action="store_true")
ap.add_argument("--short", action="store_true")
ap.add_argument("--fail-load", action="store_true")
ap.add_argument("--error-event", action="store_true")
ap.add_argument("--no-finish", action="store_true")
ap.add_argument("--finish-error", action="store_true")
ap.add_argument("--buffered", action="store_true")
ap.add_argument("--buffered-first", action="store_true")
ap.add_argument("--batched", action="store_true")
ap.add_argument("--hidden-reasoning", action="store_true")
ap.add_argument("--long-prompt", action="store_true")
ap.add_argument("--delay", type=float, default=0.001)
# general behaviour (tests/test_bench_general.py): a reply that depends only on the request, streamed with no sleeps
ap.add_argument("--general", action="store_true")
ap.add_argument("--reply-tokens", type=int, default=40)
ap.add_argument("--tokens-per-event", type=int, default=1)
ap.add_argument("--crash-at", type=int, default=0, help="exit the process on this measured request (1 is the first)")
ap.add_argument("--prompt-offset", type=int, default=0, help="added to every reported prompt token count")
ap.add_argument("--log-line", action="append", default=[], help="a line printed at start, for an engine's log_must")
ap.add_argument("--differ-on", help="a reply differs from the usual one when the request's messages contain this text")
ap.add_argument("--env-file", help="write the server's environment (JSON) here at start")
ap.add_argument("--tokenize-record", help="append one line per /tokenize call")
ap.add_argument("--spec-stats", type=int, help="print Lesto's drafter record with this attempts count for every measured request")
args = ap.parse_args()
if args.env_file:
    with open(args.env_file, "w") as f:
        json.dump(dict(os.environ), f)
if args.fail_load:
    sys.exit(7)
for line in args.log_line:
    print(line, flush=True)
last_prompt = [""]
measured_requests = [0]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        body = json.dumps({"data": [{"id": "fake"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_event(self, event):
        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
        self.wfile.flush()

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":  # one token per 4 bytes of "content", at least one
            size = len(req["content"].encode("utf-8"))
            if args.tokenize_record:
                with open(args.tokenize_record, "a") as f:
                    f.write(json.dumps({"bytes": size}) + "\n")
            body = json.dumps({"tokens": list(range(max(1, size // 4)))}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        prompt = json.dumps(req["messages"])
        with open(args.record, "a") as f:
            f.write(json.dumps({"messages": req["messages"], "max_tokens": req["max_tokens"], "temperature": req["temperature"],
                                "stream": req.get("stream"), "stream_options": req.get("stream_options"),
                                "chat_template_kwargs": req.get("chat_template_kwargs"), "keys": sorted(req)}) + "\n")
        shared = len(os.path.commonprefix([prompt, last_prompt[0]]))
        last_prompt[0] = prompt
        measured = req["max_tokens"] > 8
        if args.general and measured:
            measured_requests[0] += 1
            if measured_requests[0] == args.crash_at:
                os._exit(3)
        self.send_response(200)
        self.end_headers()
        tokens = 100 if args.short and measured else req["max_tokens"]
        if args.general and measured:
            tokens = min(args.reply_tokens, req["max_tokens"])
        if args.reasoning and measured:
            self.send_event({"choices": [{"delta": {"reasoning": "hmm"}}]})
        if args.buffered and measured:
            self.send_event({"choices": [{"delta": {"content": "many words "}}]})
            self.send_event({"choices": [{"delta": {"content": "at once "}}]})
        elif args.batched and measured:
            self.send_event({"choices": [{"delta": {"content": "word0 "}}]})
            for i in range(1, tokens, 8):
                time.sleep(args.delay * 8)
                self.send_event({"choices": [{"delta": {"content": "".join(f"word{j} " for j in range(i, min(i + 8, tokens)))}}]})
        elif args.general and measured:
            # chunks that are not text events: a role-only delta and an empty content delta
            self.send_event({"choices": [{"delta": {"role": "assistant"}}]})
            self.send_event({"choices": [{"delta": {"content": ""}}]})
            salt = "differ" if args.differ_on and args.differ_on in prompt else ""
            seed = hashlib.sha256((prompt + salt).encode()).hexdigest()
            words = [f"{seed[i % 56:i % 56 + 4]}{i}" for i in range(tokens)]
            step = max(1, args.tokens_per_event)
            for i in range(0, tokens, step):
                self.send_event({"choices": [{"delta": {"content": "".join(w + " " for w in words[i:i + step])}}]})
        else:
            if args.buffered_first and measured:
                self.send_event({"choices": [{"delta": {"content": "word " * (tokens // 2)}}]})
            for i in range(tokens):
                self.send_event({"choices": [{"delta": {"content": f"word{i} "}}]})
                time.sleep(args.delay)
        if args.spec_stats is not None and measured:
            print(f"  [spec-stats] mode=drafter attempts={args.spec_stats} accepts=1 avg_per_round=1.00 per_draft_pct=50.0% block_size=3 runtime_disabled=no", flush=True)
        if args.error_event and measured:
            self.send_event({"error": {"message": "out of memory"}})
        if not (args.no_finish and measured):
            self.send_event({"choices": [{"delta": {}, "finish_reason": "error" if args.finish_error and measured else "length"}]})
        self.send_event({"choices": [], "usage": {"prompt_tokens": len(prompt) // 4 + (10000 if args.long_prompt and measured else 0) + args.prompt_offset, "completion_tokens": tokens,
                                                  "prompt_tokens_details": {"cached_tokens": shared // 4},
                                                  "completion_tokens_details": {"reasoning_tokens": 40 if args.hidden_reasoning and measured else 0}}})
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
