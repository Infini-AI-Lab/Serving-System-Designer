#!/usr/bin/env python3
"""A scripted OpenAI chat-completions server for testing dsh end to end without a model: `fake_model.py <port> <script>`.

The script is a JSON list of steps, served in order, one per agent request (one that carries tools). A step is either a list of
tool calls `[{"name": ..., "arguments": {...}}, ...]` or a string, the final text. Requests are appended to
`<script>.requests.jsonl` so a test can read what dsh sent back (tool results included). The usage it reports counts
the request at four characters a token, so dsh sees the context pressure a real model would report.
"""
import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, SCRIPT = int(sys.argv[1]), sys.argv[2]
STEPS = json.load(open(SCRIPT))
SERVED = 0
PROMPT_TOKENS = lambda body: len(json.dumps(body.get("messages", []))) // 4   # noqa: E731  what a model would count


def chunk(delta, finish=None):
    return {"id": "fake", "object": "chat.completion.chunk", "model": "fake",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"data": [{"id": "fake"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        with open(SCRIPT + ".requests.jsonl", "a") as f:
            f.write(json.dumps({**body, "_t": time.time()}) + "\n")
        # A step may name "{last_job}": the newest background job id dsh reported in the conversation so far.
        jobs = re.findall(r"\b(bash-[0-9a-f]{8,})\b", json.dumps(body.get("messages", [])))
        self.last_job = jobs[-1] if jobs else "none"
        global SERVED
        last = (body.get("messages") or [{}])[-1].get("content")
        summary = "acting as a compaction engine" in (last if isinstance(last, str) else json.dumps(last))
        if summary:                 # dsh's compaction asks with the tools still attached: a summary is text
            step = "## Primary Request and Intent\n- the scripted test\n"
        elif not body.get("tools"):
            step = "ok"
        else:                       # one step per agent request, in order: a compaction leaves fewer results to count
            step = STEPS[min(SERVED, len(STEPS) - 1)]
            k = min(SERVED, len(STEPS) - 1)
            SERVED += 1
        if isinstance(step, str):
            parts = [chunk({"role": "assistant", "content": step}), chunk({}, "stop")]
        else:
            base = sum(len(x) for x in STEPS[:k] if not isinstance(x, str))
            calls = [{"index": i, "id": f"call_{base + i}", "type": "function",
                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"]).replace("{last_job}", self.last_job)}}
                     for i, c in enumerate(step)]
            parts = [chunk({"role": "assistant", "tool_calls": calls}), chunk({}, "tool_calls")]
        usage = {"id": "fake", "object": "chat.completion.chunk", "model": "fake", "choices": [],
                 "usage": {"prompt_tokens": PROMPT_TOKENS(body), "completion_tokens": 5, "total_tokens": PROMPT_TOKENS(body) + 5}}
        if body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for p in parts + [usage]:
                self.wfile.write(f"data: {json.dumps(p)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            msg = {"role": "assistant", "content": step if isinstance(step, str) else None}
            if not isinstance(step, str):
                msg["tool_calls"] = [dict(c, index=None) for c in parts[0]["choices"][0]["delta"]["tool_calls"]]
            out = {"id": "fake", "object": "chat.completion", "model": "fake", "usage": usage["usage"],
                   "choices": [{"index": 0, "message": msg, "finish_reason": parts[-1]["choices"][0]["finish_reason"]}]}
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(out).encode())


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
