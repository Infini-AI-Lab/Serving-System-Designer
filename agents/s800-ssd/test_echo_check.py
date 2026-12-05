#!/usr/bin/env python3
"""Offline tests of serving-measurement/echo-check against an in-process fake of SGLang's /generate and /tokenize.

The fake keeps a prefix cache in pages. In "keep" mode a finished request leaves its prompt and its output in the cache
(what a server that keeps decode-time state does); in "drop" mode it leaves only the prompt (state kept at prefill end
only). The verdict must flip between the two. No GPU, no network beyond localhost.

    python3 agents/s800-ssd/test_echo_check.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "skills" / "serving-measurement" / "echo-check"
PAGE = 16


class Fake:
    def __init__(self, keep_output=True, chat=True, running=0, prefix_cache=True):
        self.keep_output, self.chat, self.running, self.prefix_cache = keep_output, chat, running, prefix_cache
        self.vocab, self.cached, self.lock = {}, [], threading.Lock()
        self.requests = 0

    def ids(self, text):
        out = []
        for word in text.replace("\n", " \n ").split(" "):
            if word:
                out.append(self.vocab.setdefault(word, 1000 + len(self.vocab)))
        return out

    def render(self, messages, continue_final=False):
        ids = []
        for m in messages:
            ids += [1, {"system": 2, "user": 3, "assistant": 4}[m["role"]]] + self.ids(m["content"]) + [5]
        return ids + [1, 4]

    def hit(self, ids):
        if not self.prefix_cache:
            return 0
        best = 0
        for seq in self.cached:
            n = 0
            for a, b in zip(seq, ids):
                if a != b:
                    break
                n += 1
            best = max(best, n)
        return min(best, len(ids) - 1) // PAGE * PAGE

    def generate(self, ids, max_new):
        with self.lock:
            self.requests += 1
            cached = self.hit(ids)
            out = [7000 + (len(ids) * 31 + i * 7) % 900 for i in range(max_new)]
            self.cached.append(tuple(ids) + (tuple(out) if self.keep_output else ()))
        return out, {"prompt_tokens": len(ids), "cached_tokens": cached, "completion_tokens": len(out)}


def handler(fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, obj, ctype="application/json"):
            body = obj.encode() if isinstance(obj, str) else json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/metrics":
                return self.send(200, f"# HELP x\nsglang:num_running_reqs{{a=\"b\"}} {fake.running}\n", "text/plain")
            if self.path == "/server_info":
                return self.send(200, {"page_size": PAGE, "mamba_track_interval": 256, "internal_states": [{}]})
            self.send(404, {"error": "no"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
            if self.path == "/tokenize":
                if "messages" in body:
                    if not fake.chat:
                        return self.send(400, {"error": "no chat template"})
                    toks = fake.render(body["messages"])
                else:
                    toks = fake.ids(body["prompt"])
                return self.send(200, {"tokens": toks, "count": len(toks), "max_model_len": 1 << 20})
            if self.path == "/generate":
                sp = body["sampling_params"]
                out, meta = fake.generate(body["input_ids"], sp["max_new_tokens"])
                if not body.get("stream"):
                    return self.send(200, {"output_ids": out, "meta_info": meta})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for k in (1, len(out) // 2, len(out)):      # cumulative chunks, as SGLang streams by default
                    chunk = {"output_ids": out[:k], "meta_info": {**meta, "completion_tokens": k}}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                return
            self.send(404, {"error": "no"})
    return H


class EchoCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.work = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def serve(self, fake):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler(fake))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def run_tool(self, port, *extra):
        env = {**os.environ, "TASK_WORKDIR": str(self.work)}
        p = subprocess.run([sys.executable, str(TOOL), "--port", str(port), "--json", "--max-tokens", "128",
                            "--prefix-words", "200", "--budget", "60", *extra],
                           capture_output=True, text=True, env=env, timeout=120)
        res = json.loads(p.stdout) if p.stdout.strip().startswith("{") else None
        return p.returncode, res, p.stderr

    def test_keeps_generated_tokens_is_robust(self):
        code, res, err = self.run_tool(self.serve(Fake(keep_output=True)))
        self.assertEqual(code, 0, err)
        self.assertEqual(res["verdict"], "echo-robust")
        self.assertEqual(res["framing"], "chat-template")
        self.assertEqual(len(res["pairs"]), 4 * 3)
        self.assertLessEqual(res["median_extra_reprefill"], PAGE)
        self.assertTrue(Path(res["saved"]).is_file())

    def test_an_out_copy_keeps_the_record_where_the_review_reads_it(self):
        """Verify that echo-check reports written under `runs/` via `--out` are discovered during review."""
        out = self.work / "runs" / "echo_final.json"
        code, res, err = self.run_tool(self.serve(Fake(keep_output=True)), "--out", str(out))
        self.assertEqual(code, 0, err)
        self.assertTrue(out.is_file())
        records = list((self.work / "echo-check").glob("*.json"))
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads(records[0].read_text())["verdict"], "echo-robust")

    def test_drops_generated_tokens_is_fragile(self):
        code, res, err = self.run_tool(self.serve(Fake(keep_output=False)))
        self.assertEqual(code, 1, err)
        self.assertEqual(res["verdict"], "echo-fragile")
        self.assertGreaterEqual(res["median_extra_reprefill"], 128 - PAGE)
        self.assertIn("re-prefills", res["line"])
        self.assertIn("mamba_track_interval=256", res["line"])
        for p in res["pairs"]:
            self.assertIsNotNone(p["echo"]["ttft_s"])

    def test_plain_separator_when_no_template(self):
        code, res, err = self.run_tool(self.serve(Fake(keep_output=False, chat=False)), "--sessions", "2", "--turns", "2")
        self.assertEqual(code, 1, err)
        self.assertEqual(res["framing"], "plain-separator")
        code, res, err = self.run_tool(self.serve(Fake(keep_output=True, chat=False)), "--sessions", "2", "--turns", "2")
        self.assertEqual((code, res["verdict"]), (0, "echo-robust"), err)

    def test_no_prefix_cache_is_inconclusive(self):
        code, res, err = self.run_tool(self.serve(Fake(prefix_cache=False)), "--sessions", "1", "--turns", "2")
        self.assertEqual((code, res["verdict"]), (3, "inconclusive"), err)

    def test_refuses_while_traffic_holds_the_gpu(self):
        fake = Fake()
        port = self.serve(fake)
        gen = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        (self.work / "explore").mkdir()
        (self.work / "explore" / "memory.json").write_text(json.dumps(
            {"gpu_lease": {"purpose": "traffic", "by": "traffic", "pid": os.getpid(), "generation": gen, "at": "now"}}))
        code, res, err = self.run_tool(port)
        self.assertEqual(code, 2)
        self.assertIn("traffic", err)
        self.assertEqual(fake.requests, 0)
        # A stale reservation (its holder gone) does not block.
        (self.work / "explore" / "memory.json").write_text(json.dumps(
            {"gpu_lease": {"purpose": "traffic", "by": "traffic", "pid": os.getpid(), "generation": "0", "at": "now"}}))
        code, res, err = self.run_tool(port, "--sessions", "1", "--turns", "2")
        self.assertEqual(code, 0, err)

    def test_refuses_a_busy_server_unless_forced(self):
        fake = Fake(running=3)
        port = self.serve(fake)
        code, _, err = self.run_tool(port)
        self.assertEqual(code, 2)
        self.assertIn("another client", err)
        code, res, err = self.run_tool(port, "--force", "--sessions", "1", "--turns", "2")
        self.assertEqual(code, 0, err)

    def test_refuses_without_a_server(self):
        code, _, err = self.run_tool(1)
        self.assertEqual(code, 2)
        self.assertIn("no server", err)


if __name__ == "__main__":
    unittest.main()
