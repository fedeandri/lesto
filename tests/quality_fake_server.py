#!/usr/bin/env python3
"""A fake OpenAI-style streaming server for tests/test_quality.py. Replies come from a script file, no model.

    quality_fake_server.py --port N --record FILE --script FILE [--reasoning] [--log-line TEXT]
    The script is a JSON list of [needle, reply]; the first needle found in the last message's text picks the reply, else the
    reply is "OK" for the warm-up and a line with no answer for anything else. Each request is appended to FILE."""
import argparse
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--record", required=True)
ap.add_argument("--script", required=True)
ap.add_argument("--reasoning", action="store_true")
ap.add_argument("--log-line", action="append", default=[])
args = ap.parse_args()
SCRIPT = json.load(open(args.script))
for line in args.log_line:
    print(line, flush=True)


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
        text = req["messages"][-1]["content"]
        with open(args.record, "a") as f:
            f.write(json.dumps({"messages": req["messages"], "max_tokens": req["max_tokens"], "temperature": req["temperature"],
                                "stream": req.get("stream"), "chat_template_kwargs": req.get("chat_template_kwargs"), "keys": sorted(req)}) + "\n")
        reply = "OK" if req["max_tokens"] <= 8 else next((r for needle, r in SCRIPT if needle in text), "I cannot tell.")
        self.send_response(200)
        self.end_headers()
        if args.reasoning and req["max_tokens"] > 8:
            self.send_event({"choices": [{"delta": {"reasoning": "hmm"}}]})
        chunks = re.findall(r"\S+\s*|\s+", reply)
        for chunk in chunks:
            self.send_event({"choices": [{"delta": {"content": chunk}}]})
        self.send_event({"choices": [{"delta": {}, "finish_reason": "stop"}]})
        self.send_event({"choices": [], "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": len(chunks),
                                                  "prompt_tokens_details": {"cached_tokens": 0},
                                                  "completion_tokens_details": {"reasoning_tokens": 0}}})
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
