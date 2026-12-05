#!/usr/bin/env python3
"""A scripted Anthropic Messages server for testing Claude Code end to end without a model: `fake_anthropic.py <port> <script>`.

The script is a JSON list of steps for the main agent (the requests that carry the Skill tool); step k answers the
request whose messages carry k tool results. A step is a list of tool calls `[{"name": ..., "input": {...}}, ...]` or a
string, the final text. A script may also be `{"main": [...], "sub": [...]}`: the `sub` steps answer a subagent (a request
that carries tools, without Skill) the same way. Any other request (titles, summaries, quota probes) gets a short text. Every request is appended to
`<script>.requests.jsonl`, so a test can read what Claude Code sent: its skill listing, and the tool results.
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, SCRIPT = int(sys.argv[1]), sys.argv[2]
STEPS = json.load(open(SCRIPT))
SUB = STEPS.get("sub") or ["ok"] if isinstance(STEPS, dict) else ["ok"]
STEPS = STEPS["main"] if isinstance(STEPS, dict) else STEPS


def tool_results(messages):
    return sum(1 for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)
               for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b"{}")

    do_HEAD = do_GET

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if not self.path.split("?")[0].endswith("/messages"):
            if "count_tokens" in self.path:
                return self.reply({"input_tokens": 1000})
            return self.reply({})
        with open(SCRIPT + ".requests.jsonl", "a") as f:
            f.write(json.dumps(body) + "\n")
        main = any(t.get("name") == "Skill" for t in body.get("tools") or [])
        steps = STEPS if main else SUB if body.get("tools") else ["ok"]
        step = steps[min(tool_results(body.get("messages", [])), len(steps) - 1)]
        blocks = ([{"type": "text", "text": step}] if isinstance(step, str) else
                  [{"type": "tool_use", "id": f"toolu_{tool_results(body['messages'])}_{i}", "name": c["name"],
                    "input": c["input"]} for i, c in enumerate(step)])
        stop = "end_turn" if isinstance(step, str) else "tool_use"
        if not body.get("stream"):
            return self.reply({"id": "msg_fake", "type": "message", "role": "assistant", "model": body.get("model"),
                               "content": blocks, "stop_reason": stop, "stop_sequence": None,
                               "usage": {"input_tokens": 1, "output_tokens": 1}})
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        ev = lambda t, d: self.wfile.write(f"event: {t}\ndata: {json.dumps(d)}\n\n".encode())  # noqa: E731
        ev("message_start", {"type": "message_start", "message": {
            "id": "msg_fake", "type": "message", "role": "assistant", "model": body.get("model"), "content": [],
            "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}})
        for i, b in enumerate(blocks):
            if b["type"] == "text":
                ev("content_block_start", {"type": "content_block_start", "index": i,
                                           "content_block": {"type": "text", "text": ""}})
                ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                           "delta": {"type": "text_delta", "text": b["text"]}})
            else:
                ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                    "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
                ev("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(b["input"])}})
            ev("content_block_stop", {"type": "content_block_stop", "index": i})
        ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                             "usage": {"output_tokens": 1}})
        ev("message_stop", {"type": "message_stop"})

    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
