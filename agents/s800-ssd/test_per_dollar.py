#!/usr/bin/env python3
"""Tests for per-dollar policy valuation and efficiency levers in `engsim`, `revise`, `builder`, `explore`, and `hooks`:

    PYTHONPATH=$HERMIT_PATH $HERMIT_PYTHON agents/s800-ssd/test_per_dollar.py

1. engsim counts the dollars of the sessions the process starts (and only those); `late` off spends fewer of them;
   `quick` decides a request-local design on a single check of minutes, a broken server included; waste is stopped
   (no builder of the process while a patch waits, none left working when its patch could take no window); `idle` does
   nothing without a moved wait.
2. revise prices per dollar: a move that buys less than its sessions' price is not taken, and with dollars free it is.
3. builder.waste stops a session whose design was closed or run by the main agent, or whose output could not be used
   before the freeze, and never one whose patch is delivered; reap stops a live one for it; with `late` off a builder
   takes only a second try.
4. explore: the policy's new knobs; `explore idle` names a delivered patch first, then a second try, then an offer, then
   an open design; with `quick` on, a request-local design's next verification is the single route and quick-check.
5. quick-check, against a fake server: the parent saved, the candidate timed and parity-checked, the result filed with
   `explore verify`, and a design whose outputs differ is not filed.
6. The hook, with `idle` on: a long wait is moved when an idle task exists even with no builder place free, and the
   task is said.
"""
import copy
import http.server
import importlib.util
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hermit"))
sys.path.insert(0, str(HERE / "skills" / "serving-plan"))
import builder  # noqa: E402
import engsim  # noqa: E402
import revise  # noqa: E402

PY = sys.executable
LINE = {"build": 2, "rework": True, "design": True}


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


def play(pri, policy, n=300, hours=10):
    return [engsim.simulate(pri, policy, hours, random.Random(i), None, 0.5) for i in range(n)]


class Simulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pri = engsim.priors()

    def test_dollars_are_the_process_sessions_and_late_off_spends_fewer(self):
        frozen, line, held = play(self.pri, {}), play(self.pri, LINE), play(self.pri, {**LINE, "late": False})
        self.assertEqual(mean(frozen, "usd"), 0.0, "the agent's own builders were charged to the process")
        self.assertGreater(mean(line, "usd"), 10.0)
        rate = float(self.pri["cost"]["usd_per_min"])
        self.assertLessEqual(max(r["usd"] for r in line), rate * 600 * 3 + 1, "more dollars than three sessions working all engagement")
        self.assertLess(mean(held, "builders_started"), mean(line, "builders_started"))
        self.assertLess(mean(held, "usd"), mean(line, "usd"))

    def test_a_quick_check_takes_minutes_not_a_window(self):
        pri = copy.deepcopy(self.pri)
        pri["single"].update(local=1.0, pass_win=1.0, fail_lose=1.0, minutes=6.0)
        plain, quick = play(pri, {"screen": False}), play(pri, {"quick": True, "screen": False})     # the check alone, no screen
        self.assertGreater(mean(quick, "singles"), 1.0)
        self.assertLess(mean(quick, "windows"), mean(plain, "windows"), "a design that failed its check still took a window")
        # a perfect check loses no winner and gives windows back
        self.assertGreaterEqual(mean(quick, "speedup_end"), mean(plain, "speedup_end") - 0.005)
        # a broken server is found by the check: with every candidate broken, no candidate takes a window
        pri["crash"] = 1.0
        broken = play(pri, {"quick": True}, n=50)
        self.assertEqual(sum(r["paid"] for r in broken), 0)
        self.assertGreater(mean(broken, "singles"), 1.0)
        self.assertEqual(sum(r["paid"] for r in play(pri, {"screen": True}, n=50)), 0)      # and by the screen

    def test_a_screen_stops_a_loser_before_its_full_window(self):
        """The policy's `screen`: a design's first window is a short screen beside its parent's, and only one the screen
        does not stop takes the full window."""
        pri = copy.deepcopy(self.pri)
        pri["screen"] = {"stop_loser": 1.0, "stop_flat": 1.0, "stop_winner": 0.0, "minutes": 4.0}     # a perfect screen
        plain, screened = play(pri, {"screen": False}), play(pri, {"screen": True})
        self.assertGreater(mean(screened, "screens"), 1.0)
        self.assertEqual(mean(plain, "screens"), 0.0)
        self.assertLess(mean(screened, "windows"), mean(plain, "windows"), "a design its screen stopped still took a full window")
        self.assertGreaterEqual(mean(screened, "speedup_end"), mean(plain, "speedup_end") - 0.005)   # it loses no winner
        self.assertIn("screen", revise.RANGES)
        self.assertIn(("screen", False), revise.moves(dict(revise.DEFAULT)))
        self.assertIn("promoted", revise.said("screen", True, False))

    def test_waste_is_stopped(self):
        line = {"build": 3, "rework": True, "design": True}
        engsim.STOP_WASTE = engsim.BLOCK_WAITING = False
        loose = play(self.pri, line)
        engsim.STOP_WASTE = True
        tight = play(self.pri, line)
        self.assertEqual(mean(loose, "sessions_stopped"), 0)
        self.assertGreater(sum(r["sessions_stopped"] for r in tight), 0)
        self.assertLess(mean(tight, "usd"), mean(loose, "usd"))
        engsim.BLOCK_WAITING = True
        blocked = play(self.pri, line)
        self.assertLess(mean(blocked, "builders_started"), mean(tight, "builders_started"), "a builder was started while a patch waited")

    def tearDown(self):
        engsim.STOP_WASTE, engsim.BLOCK_WAITING = True, False

    def test_idle_does_nothing_without_a_moved_wait(self):
        a = play(self.pri, {**LINE, "wait": 0}, n=100)
        b = play(self.pri, {**LINE, "wait": 0, "idle": True}, n=100)
        self.assertEqual([r["speedup_end"] for r in a], [r["speedup_end"] for r in b])


class PerDollar(unittest.TestCase):
    def setUp(self):
        self.was = engsim.worth

        def fake(pri, now, then, hours, n=1000, seed=0, state=None, response=0.5):
            # a builder buys one point of income for $40; focus buys 0.6 of a point for nothing
            end = 0.01 * (then.get("build", 0) - now.get("build", 0)) + 0.006 * (bool(then.get("focus")) - bool(now.get("focus")))
            usd = 40.0 * (then.get("build", 0) - now.get("build", 0))
            return {"end": end, "end_se": 0.0005, "avg": 0.0, "end_ratio": end, "end_ratio_se": 0.0005, "candidates": 0, "paid": 0, "builders": 0, "usd": usd}
        engsim.worth = fake

    def tearDown(self):
        engsim.worth = self.was

    def test_a_move_must_buy_its_sessions_price(self):
        pri = {"direction": {"x": 1}}
        state = {"t": 100.0, "stepped": True, "queue": []}
        policy = dict(revise.DEFAULT)
        move, ranked = revise.choose_joint(pri, state, policy, 10, n=10, point_usd=20.0)
        self.assertEqual(move["to"], {"focus": True}, "a builder that buys a point for $40 was taken at $20 a point")
        self.assertAlmostEqual(revise.net({"end": 0.01, "usd": 40.0}, 20.0), -0.01)
        free, _ = revise.choose_joint(pri, state, policy, 10, n=10, point_usd=0.0)
        self.assertGreaterEqual(free["to"].get("build", 0), 1, "with dollars free the builder pays")


class Waste(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "explore").mkdir()
        self.now = time.time()

    def tearDown(self):
        self.tmp.cleanup()

    def test_what_is_stopped_and_what_is_not(self):
        mem = {"points": {"P4": {"status": "rejected"}, "P5": {"status": "open"}, "P6": {"status": "open"}},
               "measurements": [{"id": "M9", "point": "P5", "kind": "engine", "t": self.now - 60}]}
        far = {"freeze_at": self.now + 7200}
        row = lambda d, **k: {"design": d, "t": self.now - 600, "status": "building", **k}      # noqa: E731
        self.assertIn("closed", builder.waste(far, row("P4"), mem, self.now))
        self.assertIn("ran P5 itself", builder.waste(far, row("P5"), mem, self.now))
        self.assertEqual(builder.waste(far, row("P6"), mem, self.now), "")
        self.assertIn("freeze", builder.waste({"freeze_at": self.now + 600}, row("P6"), mem, self.now))
        patch = self.root / "P4.patch"
        patch.write_text("diff\n")
        self.assertEqual(builder.waste(far, row("P4", patch=str(patch)), mem, self.now), "", "a delivered patch's builder was stopped")
        designer = row("designer-1", role="designer")
        self.assertEqual(builder.waste(far, designer, mem, self.now), "")
        # Designers run until their session timeout or the pre-deadline freeze and are not stopped prematurely.
        self.assertEqual(builder.waste({"freeze_at": self.now + 1200}, designer, mem, self.now), "", "a designer was stopped 20 min before the freeze")
        self.assertIn("freeze", builder.waste({"freeze_at": self.now - 60}, designer, mem, self.now))
        self.assertEqual(builder.waste({}, row("P6"), mem, self.now), "", "with no freeze known nothing is stopped for it")

    def test_reap_stops_a_live_session_whose_design_was_closed(self):
        (self.root / "explore" / "memory.json").write_text(json.dumps({"points": {"P4": {"status": "parked"}}, "measurements": []}))
        calls = self.root / "calls"
        fake = self.root / "explore-fake"
        fake.write_text(f"#!/bin/sh\necho \"$@\" >> {calls}\n")
        fake.chmod(0o755)
        proc = subprocess.Popen(["sh", "-c", "sleep 120; : P4"], start_new_session=True)
        out = self.root / "out"
        out.mkdir()
        builder.save(out, [{"design": "P4", "by": "sglang-engineer", "pid": proc.pid, "t": self.now - 300, "until": self.now + 3600,
                            "status": "building", "patch": str(self.root / "none.patch"), "out": str(self.root / "none.json")}])
        was = os.environ.get("S800_EXPLORE")
        os.environ["S800_EXPLORE"] = str(fake)
        try:
            ended = builder.reap({"workspace": str(self.root), "freeze_at": self.now + 7200}, out)
        finally:
            os.environ.pop("S800_EXPLORE") if was is None else os.environ.__setitem__("S800_EXPLORE", was)
        proc.wait(timeout=10)
        self.assertEqual([(r["design"], r["status"]) for r in ended], [("P4", "ended")])
        self.assertIn("closed (parked)", ended[0]["stopped"])
        self.assertIn("build P4 --by sglang-engineer --done", calls.read_text())

    def test_late_off_takes_only_a_second_try(self):
        ws = self.root
        briefs = {k: ws / f"{k}.md" for k in ("P7", "P8")}
        for p in briefs.values():
            p.write_text("brief\n")
        (ws / "explore" / "memory.json").write_text(json.dumps({"builders": {k: {"brief": str(v), "patch": str(ws / f"{k}.patch")} for k, v in briefs.items()}}))
        state = {"slots_free": 2, "unbuilt": [{"id": "P7", "by": "sglang-engineer", "title": "new"}],
                 "rework": [{"id": "P8", "by": "sglang-engineer", "run": "M5", "part": "decode"}]}
        saved = (builder.line, builder.explore)
        builder.line = lambda params: state
        builder.explore = lambda params, *args, **kw: (0, "")
        was = os.environ.get("S800_BUILDER_CLI")
        os.environ["S800_BUILDER_CLI"] = "true"
        out = ws / "out"
        out.mkdir()
        try:
            row, why = builder.start({"workspace": str(ws)}, out, "w", time.time() + 600, most=2, late=False)
            self.assertEqual(row["design"], "P8", why)
            state["rework"] = []
            row, why = builder.start({"workspace": str(ws)}, out, "w", time.time() + 600, most=2, late=False)
            self.assertIsNone(row, "a new late design was taken with `late` off")
            self.assertEqual(why, builder.EMPTY)
            row, _ = builder.start({"workspace": str(ws)}, out, "w", time.time() + 600, most=3, late=True)
            self.assertEqual(row["design"], "P7")
        finally:
            builder.line, builder.explore = saved
            os.environ.pop("S800_BUILDER_CLI") if was is None else os.environ.__setitem__("S800_BUILDER_CLI", was)


def install(root):
    skills = Path(root) / "skills"
    shutil.copytree(HERE / "skills", skills, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE / "adapter" / "skills", skills, dirs_exist_ok=True)
    return skills


class FakeServer(http.server.ThreadingHTTPServer):
    """/generate as SGLang answers it (greedy ids with their top two log-probabilities), `ms` milliseconds a token."""
    daemon_threads = True

    def __init__(self, ms, differ=False):
        self.ms, self.differ = ms, differ
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        super().__init__(("127.0.0.1", port), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json"):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/v1/models":
            return self.reply(json.dumps({"data": [{"id": "m"}]}))
        self.reply("", "text/plain")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/v1/completions":
            n = int(body["max_tokens"])
            time.sleep(self.server.ms * (n + 2) / 1000.0)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(min(n, 4)):
                self.wfile.write(b'data: {"choices": [{"text": "x"}]}\n\n')
            usage = {"completion_tokens": n, "prompt_tokens_details": {"cached_tokens": len(body["prompt"]) // 2}}
            self.wfile.write(("data: " + json.dumps({"choices": [], "usage": usage}) + "\n\ndata: [DONE]\n\n").encode())
            return
        if self.path != "/generate":
            return self.reply("{}")
        n = int(body["sampling_params"]["max_new_tokens"])
        time.sleep(self.server.ms * (n + 2) / 1000.0)
        seed = sum(map(ord, body["text"])) + (7 if self.server.differ else 0)
        ids = [(seed * 31 + i * 17) % 50000 for i in range(n)]
        self.reply(json.dumps({"text": "x", "meta_info": {"output_token_logprobs": [[-0.1, t, None] for t in ids],
                                                          "output_top_logprobs": [[[-0.1, t, None], [-4.0, t + 1, None]] for t in ids]}}))


class Live(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.skills = install(root / "inst")
        cls.explore = cls.skills / "serving-plan" / "explore"
        cls.quick = cls.skills / "serving-measurement" / "quick-check"
        cls.work, cls.scratch = root / "work", root / "scratch"
        cls.work.mkdir(), cls.scratch.mkdir()
        (root / "brief.md").write_text("# Engagement brief: serve a model on x\n")
        cls.env = {**os.environ, "TASK_WORKDIR": str(cls.work), "SE_SCRATCH": str(cls.scratch), "TASK_INSTRUCTION": str(root / "brief.md"),
                   "TASK_DEADLINE": "0", "TECHNIQUES_ROOT": str(cls.skills), "S800_DESIGN_SOURCE": "any", "S800_EXPLORE": str(cls.explore),
                   "TASK_ENGINE": str(root / "no-engine")}
        for k in ("S800_BUILDER", "EXPLORE_BY"):
            cls.env.pop(k, None)
        cls.ex("init")
        mem = cls.memory()
        mem["measurements"].append({"id": "M1", "t": time.time(), "kind": "first", "point": "P1", "income": 20.0, "gate": 1, "seed": 1,
                                    "window_s": 900, "load": "c=4", "serve": "serve.sh", "launch": "a", "engine": "e0"})
        cls.save(mem)
        for title, layer in (("split-KV decode", "kernel"), ("host-tier prefetch", "cache"), ("fused norm", "kernel")):
            cls.ex("add", title, "--layer", layer, "--gain", "3-8", "--basis", "M1: decode 80%", "--next", "the smallest part")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def ex(cls, *argv, check=True):
        r = subprocess.run([PY, str(cls.explore), *argv], env=cls.env, capture_output=True, text=True, timeout=120)
        if check and r.returncode != 0:
            raise AssertionError(f"explore {' '.join(argv)} exited {r.returncode}: {r.stdout[-600:]} {r.stderr[-600:]}")
        return r

    @classmethod
    def memory(cls):
        return json.loads((cls.work / "explore" / "memory.json").read_text())

    @classmethod
    def save(cls, mem):
        (cls.work / "explore" / "memory.json").write_text(json.dumps(mem))

    def pids(self):
        mem = self.memory()
        return {p["title"]: k for k, p in mem["points"].items()}

    def policy(self, **knobs):
        path = self.skills / "serving-plan" / "policy.toml"
        text = (HERE / "adapter" / revise.POLICY_FILE).read_text()
        path.write_text(revise.policy_text(text, {**revise.policy_from(text), **knobs}))

    def test_1_the_policy_holds_the_new_knobs(self):
        self.policy(quick=True, idle=True, late=False)
        got = json.loads(self.ex("policy", "--json").stdout)
        self.assertEqual((got["quick"], got["idle"], got["late"]), (True, True, False))
        said = self.ex("policy").stdout
        self.assertIn("quick-check", said)
        self.assertIn("explore idle", said)
        self.policy()

    def test_2_quick_names_the_single_route_for_a_request_local_design(self):
        ids = self.pids()
        self.policy(quick=True)
        kernel = self.ex("verify", ids["split-KV decode"]).stdout
        self.assertIn("--route single", kernel)
        self.assertIn("quick-check", kernel)
        cache = self.ex("verify", ids["host-tier prefetch"]).stdout
        self.assertNotIn("--route single", cache, "a cache design was sent to the single route")
        # Cache and scheduler designs are screened under load on a short window of the task's traffic.
        self.assertIn("--route load", cache)
        self.assertIn("quick-check save --as M<N> --load", cache)
        self.policy()
        self.assertNotIn("quick-check", self.ex("verify", ids["split-KV decode"]).stdout)

    def test_3_idle_names_a_delivered_patch_first(self):
        ids = self.pids()
        first = json.loads(self.ex("idle", "--json").stdout)["task"]
        self.assertIn("nobody builds it", first)
        mem = self.memory()
        patch = self.work / "patches" / "wip" / "kernel.patch"
        patch.parent.mkdir(parents=True, exist_ok=True)
        patch.write_text("diff --git a/x b/x\n")
        pid = ids["fused norm"]
        mem.setdefault("builders", {})[pid] = {"by": "sglang-engineer", "t": time.time() - 900, "status": "delivered", "delivered": time.time() - 60, "patch": str(patch)}
        self.save(mem)
        task = json.loads(self.ex("idle", "--json").stdout)["task"]
        self.assertTrue(task.startswith(f"{pid}'s patch is delivered"), task)
        self.assertIn("register its check", task)
        mem["builders"].pop(pid)
        self.save(mem)

    def test_4_quick_check_files_a_single_result(self):
        pid = self.pids()["split-KV decode"]
        slow, fast, wrong = FakeServer(2.0), FakeServer(1.0), FakeServer(1.0, differ=True)
        try:
            run = lambda *a, port: subprocess.run([PY, str(self.quick), *a, "--port", str(port), "--repeat", "2", "--decode", "8"],    # noqa: E731
                                                  env=self.env, capture_output=True, text=True, timeout=300)
            r = run(pid, port=fast.server_address[1])
            self.assertEqual(r.returncode, 2, "a check ran with no single check registered")
            self.ex("verify", pid, "--route", "single", "--parent", "M1", "--metric", "decode ms/token", "--lower-is-better", "--target", ">=10",
                    "--why", "decode is 80% of request time")
            r = run(pid, port=fast.server_address[1])
            self.assertEqual(r.returncode, 2, "a check ran with no saved parent")
            self.assertIn("quick-check save --as M1", r.stderr)
            r = run("save", "--as", "M1", port=slow.server_address[1])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            patch = self.work / "P-quick.patch"
            patch.write_text("diff --git a/python/sglang/srt/layers/attention/x.py b/python/sglang/srt/layers/attention/x.py\n"
                             "--- a/python/sglang/srt/layers/attention/x.py\n+++ b/python/sglang/srt/layers/attention/x.py\n@@ -1 +1 @@\n-a\n+b\n")
            r = run(pid, "--implementation", str(patch), port=wrong.server_address[1])
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            self.assertIsNone((self.memory()["points"][pid]["verification"]).get("result"), "a design whose outputs differ was filed")
            r = run(pid, "--implementation", str(patch), port=fast.server_address[1])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            result = self.memory()["points"][pid]["verification"]["result"]
            self.assertTrue(result["passed"], result)
            self.assertGreater(result["gain_pct"], 20)
            self.assertEqual(result["parity_verdict"], "exact")
        finally:
            for s in (slow, fast, wrong):
                s.shutdown()

    def test_5_quick_check_under_load_files_the_traffic_windows_income(self):
        # Verify quick-check load screening on the task's AgentX traffic.
        pid = self.pids()["host-tier prefetch"]
        traffic = self.work / "traffic-load"
        traffic.mkdir(exist_ok=True)
        (traffic / "replay.py").write_text(
            "import json, os\nfrom pathlib import Path\n"
            "out = Path(os.environ['RESULT_DIR'])\n"
            "fast = os.environ['SERVE_URL'].endswith(':' + os.environ.get('FAST_PORT', '-'))\n"
            "json.dump({'seen': {k: os.environ.get(k) for k in ('CONCURRENCY', 'DURATION_S', 'TRAFFIC_SEED')}}, open(out / 'env.json', 'w'))\n"
            "json.dump({'metrics': {'income_per_gpu_hour': 26.0 if fast else 20.0, 'slo_met': True, 'requests_completed': 40}}, "
            "open(out / 'result.json', 'w'))\n")
        slow, fast = FakeServer(2.0), FakeServer(1.0)
        env = {**self.env, "QUICK_TRAFFIC_DIR": str(traffic), "SERVING_ENV_PYTHON": PY, "FAST_PORT": str(fast.server_address[1])}
        try:
            run = lambda *a, port: subprocess.run([PY, str(self.quick), *a, "--port", str(port)], env=env, capture_output=True, text=True,  # noqa: E731
                                                  timeout=300)
            self.ex("verify", pid, "--route", "load", "--parent", "M1", "--metric", "income", "--target", ">=10",
                    "--why", "the host tier serves the returning sessions")
            r = run(pid, port=fast.server_address[1])
            self.assertEqual(r.returncode, 2)
            self.assertIn("quick-check save --as M1 --load", r.stderr)
            r = run("save", "--as", "M1", "--load", port=slow.server_address[1])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            seen = json.loads((self.work / "quick" / "M1-load" / "env.json").read_text())["seen"]
            self.assertEqual(seen, {"CONCURRENCY": "c=4", "DURATION_S": "240", "TRAFFIC_SEED": "1"}, "not the parent's seed and load, shortened")
            patch = self.work / "P-load.patch"
            patch.write_text("diff --git a/python/sglang/srt/managers/scheduler.py b/python/sglang/srt/managers/scheduler.py\n"
                             "--- a/python/sglang/srt/managers/scheduler.py\n+++ b/python/sglang/srt/managers/scheduler.py\n@@ -1 +1 @@\n-a\n+b\n")
            r = run(pid, "--implementation", str(patch), port=fast.server_address[1])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            result = self.memory()["points"][pid]["verification"]["result"]
            self.assertTrue(result["passed"], result)
            self.assertAlmostEqual(result["gain_pct"], 30.0, places=3)
            self.assertIn("load paired check passed: +30.00% against M1", self.ex("verify", pid).stdout)
        finally:
            for s in (slow, fast):
                s.shutdown()


    def test_5c_a_short_window_that_does_not_stand_for_the_traffic_takes_no_check(self):
        # Reject short-window screens that are unrepresentative of the full traffic window.
        pid = self.pids()["host-tier prefetch"]
        traffic = self.work / "traffic-cold"
        traffic.mkdir(exist_ok=True)
        (traffic / "replay.py").write_text(
            "import json, os\nfrom pathlib import Path\n"
            "out = Path(os.environ['RESULT_DIR'])\n"
            "json.dump({'metrics': {'income_per_gpu_hour': 10.0, 'slo_met': False, 'ttft_p90_s': 144.0, 'requests_completed': 50}}, "
            "open(out / 'result.json', 'w'))\n")
        server = FakeServer(1.0)
        env = {**self.env, "QUICK_TRAFFIC_DIR": str(traffic), "SERVING_ENV_PYTHON": PY}
        try:
            run = lambda *a: subprocess.run([PY, str(self.quick), *a, "--port", str(server.server_address[1])], env=env,  # noqa: E731
                                            capture_output=True, text=True, timeout=300)
            self.ex("verify", pid, "--route", "load", "--parent", "M1", "--metric", "income", "--target", ">=10",
                    "--why", "the host tier serves the returning sessions")
            r = run("save", "--as", "M1", "--load", "--force")
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("does not stand for this traffic", r.stderr)
            self.assertIn("--route traffic --parent M1", r.stderr)
            self.assertIn("0.50x", r.stderr)
            saved = json.loads((self.work / "quick" / "M1-load.json").read_text())
            self.assertTrue(saved.get("unrepresentative"), saved)
            r = run(pid, "--implementation", str(self.work / "P-load.patch"))
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            self.assertIn("refused", r.stderr)
            self.assertIn("does not stand for this traffic", r.stderr)
        finally:
            server.shutdown()
            (self.work / "quick" / "M1-load.json").unlink(missing_ok=True)


FAKE_REPLAY = '''import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
RUN = REF["run"]


class Content:
    def __init__(self, tok, seed):
        self.seed = seed


def load_sessions():
    return [{"requests": [{"stream": 0, "out": 40} for _ in range(6)], "streams": [{"kind": "main"}]} for _ in range(3)]


def plan_trajectory(sessions, seed, position):
    return position % len(sessions), 0


def prompt_ids(content, session, idx, traj, memo):
    return [traj * 1000 + idx * 10 + k for k in range(50 + idx * 10)]


def max_tokens_for(session, idx, n_prompt):
    return session["requests"][idx]["out"]
'''


class LiveTraffic(Live):
    """The quick check on the task's own traffic requests: the reward, filed; and the workflow holds."""

    def test_5_the_quick_check_takes_the_reward_on_the_traffic(self):
        d = Path(self.tmp.name) / "traffic" / "agentx-fake"
        d.mkdir(parents=True, exist_ok=True)
        (d / "replay.py").write_text(FAKE_REPLAY)
        (d / "reference.json").write_text(json.dumps({"run": {"seed": 1}, "pricing_usd_per_million_tokens": {"input": 0.1, "cached_input": 0.1, "output": 0.4}}))
        env = {**self.env, "QUICK_TRAFFIC_DIR": str(d), "SERVING_ENV_PYTHON": PY}
        env.pop("MODEL_PATH", None)
        self.ex("add", "fused rope", "--layer", "kernel", "--gain", "3-8", "--basis", "M1: decode 80%", "--next", "the smallest part")
        pid = self.pids()["fused rope"]
        self.ex("verify", pid, "--route", "single", "--parent", "M1", "--metric", "income per GPU-hour (single requests)", "--target", ">=10", "--why", "x")
        slow, fast = FakeServer(2.0), FakeServer(1.0)
        try:
            run = lambda *a, port: subprocess.run([PY, str(self.quick), *a, "--port", str(port)], env=env, capture_output=True, text=True, timeout=300)  # noqa: E731
            r = run("save", "--as", "M1", port=slow.server_address[1])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("of the task's traffic", r.stdout)
            patch = self.work / "P-rope.patch"
            patch.write_text("diff --git a/python/sglang/srt/layers/rotary.py b/python/sglang/srt/layers/rotary.py\n--- a/python/sglang/srt/layers/rotary.py\n"
                             "+++ b/python/sglang/srt/layers/rotary.py\n@@ -1 +1 @@\n-a\n+b\n")
            r = run(pid, "--implementation", str(patch), port=fast.server_address[1])
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("the reward $", r.stdout)
            result = self.memory()["points"][pid]["verification"]["result"]
            self.assertTrue(result["passed"], result)
            self.assertGreater(result["gain_pct"], 30)
            saved = json.loads((self.work / "quick" / f"{pid}.json").read_text())
            self.assertEqual((saved["source"], saved["units"]), ("traffic", "$/GPU-h"))
            self.assertEqual(len({x["key"] for x in saved["candidate_samples"]}), 18, "not six trajectories of three requests each")
        finally:
            slow.shutdown(), fast.shutdown()

    def test_6_the_workflow_holds_after_the_sprint_and_names_the_next_step(self):
        mem = self.memory()
        t0 = time.time() - 3600
        cfg = [{"id": f"M{10 + i}", "t": t0 + i * 60, "kind": "config", "point": "P2", "income": 20.0 + i * 0.01, "gate": 1, "seed": 1,
                "window_s": 900, "load": "c=4", "serve": "serve.sh", "launch": f"v{i}", "engine": "e0"} for i in range(6)]
        mem["measurements"] += cfg
        mem["engine_now"] = {"digest": "e1"}
        self.save(mem)
        # When the initial config sprint has ended without a kept engine design and the best run's engine has not yet
        # been probed at neighboring loads, `loadstep` centers a bounded load check around the best run.
        r = self.ex("work", "P2", "--try", "c=12", "--runs", "1", check=False)
        self.assertEqual(r.returncode, 0, "the load step around the best run was refused after the sprint: " + r.stdout + r.stderr)
        # two full runs at other loads on that engine spend the step: config after them is refused
        mem = self.memory()
        mem["measurements"] += [{**cfg[-1], "id": "M20", "t": time.time() - 300, "load": "c=12", "income": 19.0},
                                {**cfg[-1], "id": "M21", "t": time.time() - 200, "load": "c=8", "income": 19.5}]
        self.save(mem)
        r = self.ex("work", "P2", "--try", "c=16", "--runs", "1", check=False)
        self.assertNotEqual(r.returncode, 0, "a config run was planned after the sprint and its load step")
        self.assertIn("the config sprint is over", r.stdout + r.stderr)
        self.assertIn("Next:", r.stdout + r.stderr)
        nxt = self.ex("next").stdout
        self.assertIn("Next step:", nxt)
        self.assertNotIn("Settings (config)", nxt)
        # the load step after a kept engine change: a config run comes back
        pid = self.pids()["host-tier prefetch"]
        mem = self.memory()
        mem["measurements"].append({"id": "M30", "t": time.time() - 60, "kind": "engine", "point": pid, "income": 30.0, "gate": 1, "seed": 1,
                                    "window_s": 900, "load": "c=4", "serve": "serve.sh", "launch": "v5", "engine": "e1"})
        self.save(mem)
        self.ex("work", "P2", "--try", "c=6 on the new engine", "--runs", "1")
        # a third run of one design on one unchanged engine measures noise
        mem = self.memory()
        mem["measurements"].append({"id": "M31", "t": time.time() - 30, "kind": "repeat", "point": pid, "income": 30.1, "gate": 1, "seed": 1,
                                    "window_s": 900, "load": "c=4", "serve": "serve.sh", "launch": "v5", "engine": "e1"})
        self.save(mem)
        self.ex("work", pid, "--try", "the same again", "--runs", "1")
        probe = ("import importlib.machinery, importlib.util, json, sys\n"
                 "loader = importlib.machinery.SourceFileLoader('explore_t', sys.argv[1])\n"
                 "x = importlib.util.module_from_spec(importlib.util.spec_from_loader('explore_t', loader)); loader.exec_module(x)\n"
                 "mem = x.load(); print(x.workflow_hold(mem, sys.argv[2], mem['points'][sys.argv[2]], engine='e1', seed=sys.argv[3], load='c=4'))")
        hold = lambda seed: subprocess.run([PY, "-c", probe, str(self.explore), pid, seed], env=self.env, capture_output=True, text=True, timeout=120)  # noqa: E731
        r = hold("1")
        self.assertIn("Refused", r.stdout, r.stdout + r.stderr)
        self.assertIn("measures noise", r.stdout)
        r = hold("2")
        self.assertEqual(r.stdout.strip(), "", "a hedge on another seed was refused as a repeat: " + r.stdout + r.stderr)

    def test_7_a_refusal_inside_the_gates_transaction_neither_hangs_nor_loses_its_notice(self):
        # Ensure `refuse_run` does not re-acquire the memory lock while the gate already holds it.
        probe = ("import importlib.machinery, importlib.util, sys\n"
                 "loader = importlib.machinery.SourceFileLoader('explore_t', sys.argv[1])\n"
                 "x = importlib.util.module_from_spec(importlib.util.spec_from_loader('explore_t', loader)); loader.exec_module(x)\n"
                 "with x.memory() as mem:\n"
                 "    mem.setdefault('notices_pending', [])\n"
                 "    x.refuse_run('Refused: a test refusal inside the transaction')\n")
        r = subprocess.run([PY, "-c", probe, str(self.explore)], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        notes = self.memory().get("notices_pending") or []
        self.assertTrue(any("a test refusal inside the transaction" in n for n in notes), notes)
        r = subprocess.run([PY, "-c", probe.replace("Refused: a test", "Refused: a second test"), str(self.explore)], env=self.env,
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 3, "the lock was left held after a refusal: " + r.stdout + r.stderr)


class QuickCheckGpus(unittest.TestCase):
    """Verify that `quick-check` normalizes single-request $/GPU-h by the active multi-GPU device count even when
    `GPU_COUNT` is not explicitly exported in the caller's environment."""

    def test_the_reward_is_divided_over_the_gpus_the_traffic_divides_over(self):
        import importlib.machinery
        import unittest.mock
        loader = importlib.machinery.SourceFileLoader("quick_check_gpus", str(HERE / "skills" / "serving-measurement" / "quick-check"))
        q = importlib.util.module_from_spec(importlib.util.spec_from_loader("quick_check_gpus", loader))
        loader.exec_module(q)
        with tempfile.TemporaryDirectory() as tmp:
            brief = Path(tmp) / "instruction.md"
            brief.write_text("6. Traffic:\n\n```\nSERVE_URL=http://127.0.0.1:8000 MODEL_PATH=/models/x GPU_COUNT=2 RESULT_DIR=/tmp/traffic \\\n"
                             "  bash /traffic/agentx/run.sh\n```\n")
            samples = [{"e2e_ms": 1000.0, "revenue_usd": 0.01}, {"e2e_ms": 3000.0, "revenue_usd": 0.03}]
            one = 0.04 / 4.0 * 3600.0
            env = {k: v for k, v in os.environ.items() if k != "GPU_COUNT"}
            with unittest.mock.patch.dict(os.environ, {**env, "TASK_INSTRUCTION": str(brief), "SE_SCRATCH": tmp}, clear=True):
                self.assertEqual(q.gpu_count(), 2)                          # from the brief, as sweep reads it
                self.assertAlmostEqual(q.reward(samples), one / 2)
                os.environ["GPU_COUNT"] = "4"                               # the environment wins
                self.assertAlmostEqual(q.reward(samples), one / 4)
                os.environ["GPU_COUNT"] = ""
                brief.write_text("no traffic command here\n")
                self.assertEqual(q.gpu_count(), 1)                          # no brief, outside a sandbox: one
                self.assertAlmostEqual(q.reward(samples, 2), one / 2)


class Hook(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location("hooks_idle_test", HERE / "hooks.py")
        self.h = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.h)

    def moved(self, policy, task, line):
        answers = {("line", "--json"): json.dumps(line), ("policy", "--json"): json.dumps(policy), ("idle", "--json"): json.dumps({"task": task}),
                   ("line",): "The build line: ..."}
        self.h.explore = lambda *args, **kw: answers.get(tuple(args), "")
        self.h.cli = lambda: {"name": "claude-code"}
        self.h.left_s = lambda: 6 * 3600
        return self.h.wait_moved({}, "Bash", {"command": "wait-for file /workspace/runs/sweep-1.done --max 1500"})

    def test_idle_moves_a_wait_for_its_task_with_no_builder_place(self):
        full = {"slots_free": 0, "unbuilt": [], "rework": [], "runs": 3}
        task = "P3's patch is delivered (x) and waits for its paired check: apply it"
        self.assertIsNone(self.moved({"wait": 1, "idle": False}, task, full), "a wait was moved with nothing to build and idle off")
        got = self.moved({"wait": 1, "idle": True}, task, full)
        self.assertTrue(got and got[0]["run_in_background"])
        self.assertIn("One quick task for it: " + task, got[1])
        self.assertIsNone(self.moved({"wait": 0, "idle": True}, task, full), "idle moved a wait with `wait` = 0")


if __name__ == "__main__":
    unittest.main(verbosity=1)
