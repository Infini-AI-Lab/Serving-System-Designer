#!/usr/bin/env python3
"""Tests for synchronous outer-loop baseline mode (`harness.toml` `hermit_sync`): main-agent tool calls block while
outer-loop design sessions run.

    python3 agents/s800-ssd/test_sync_wait.py

1. Off (the default), a tool call never waits, whatever the outer loop is doing.
2. On, a call waits while a designer, scout or reader session is alive, and goes on when it ends; the wait is logged.
3. On, a builder session (implementation, not design) and a dead session's row do not hold the agent.
4. On, the finish phase never waits.
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class SyncWait(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.logs = Path(self.tmp.name)
        (self.logs / "hermit").mkdir()
        os.environ["AGENT_LOGS"] = str(self.logs)
        os.environ["TASK_DEADLINE"] = str(time.time() + 4 * 3600)
        os.environ["AGENT_CONFIG"] = json.dumps({"hermit_sync": True})
        import hooks
        self.hooks = importlib.reload(hooks)
        self.hooks.SYNC_POLL_S = 0.2
        self.hooks.SYNC_CAP_S = 10
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.tmp.cleanup()

    def session(self, role, alive=True):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.procs.append(p)
        if not alive:
            p.kill()
            p.wait()
        return {"design": f"{role}-1", "role": role, "pid": p.pid, "t": time.time(), "status": "building"}, p

    def write(self, rows):
        (self.logs / "hermit" / "builders.json").write_text(json.dumps(rows))

    def test_off_never_waits(self):
        os.environ["AGENT_CONFIG"] = json.dumps({"hermit_sync": False})
        row, _ = self.session("designer")
        self.write([row])
        t = time.time()
        self.assertEqual(self.hooks.sync_wait({"tool_name": "Bash"}), (0.0, []))
        self.assertLess(time.time() - t, 0.5)

    def test_waits_for_design_then_goes_on(self):
        row, p = self.session("designer")
        self.write([row])
        threading.Timer(1.0, lambda: (p.kill(), p.wait())).start()
        waited, seen = self.hooks.sync_wait({"tool_name": "Bash"})
        self.assertGreaterEqual(waited, 0.9)
        self.assertLess(waited, 5)
        self.assertEqual(seen, ["designer designer-1"])
        logged = [json.loads(l) for l in open(self.logs / "sync-waits.jsonl")]
        self.assertEqual(logged[0]["sessions"], ["designer designer-1"])

    def test_scout_and_reader_hold_too(self):
        for role in ("scout", "reader"):
            row, p = self.session(role)
            self.write([row])
            threading.Timer(0.5, lambda: (p.kill(), p.wait())).start()
            self.assertEqual(self.hooks.sync_wait({"tool_name": "Edit"})[1], [f"{role} {role}-1"])

    def test_builders_and_dead_rows_do_not_hold(self):
        built, _ = self.session(None)
        dead, _ = self.session("designer", alive=False)
        self.write([built, dead])
        t = time.time()
        self.assertEqual(self.hooks.sync_wait({"tool_name": "Bash"})[1], [])
        self.assertLess(time.time() - t, 1.0)

    def test_finish_phase_never_waits(self):
        os.environ["TASK_DEADLINE"] = str(time.time() + 600)
        row, _ = self.session("designer")
        self.write([row])
        t = time.time()
        self.assertEqual(self.hooks.sync_wait({"tool_name": "Bash"})[1], [])
        self.assertLess(time.time() - t, 0.5)


if __name__ == "__main__":
    unittest.main()
