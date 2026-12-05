#!/usr/bin/env python3
"""End-to-end tests for outer-loop quick checks on the agent's GPU (`hermit/bench.py`, `hermit/bench_worker.py`),
using a mock engine, server, quick-check, and parity-check with no GPU or model required:

1. The worker queues each job in the design manager's GPU queue, where the agent is told it waits; it gets a window only
   once the agent's server has stopped, holds it (the lease the hooks hold the agent's next launch on) for one job, and
   releases it with a notice; the next window waits for the agent's turn. In its window it starts the job's engine from a
   worktree of the agent's engine (PYTHONPATH) on its own port, never touching the agent's engine or files, runs the quick
   check, compares parity, and removes the worktree; a server the agent starts anyway stops the job, which queues again.
2. `bench.tick`: an offer's worktree gets its baseline when it is prepared, its candidate when the patch is delivered, and
   a verdict when both ran: won, lost, runs (a design for load), failed (a crash, or parity DIFFERS). A failed candidate
   goes back to its preparer once. The queue is priced.
3. The design manager: with the checks running, the main agent is shown an offer only once it won or runs (with what was
   checked); a lost one never; one not checked yet waits; the outer loop's own list (the build line's) has all; without
   the checks every offer is shown as before.
4. The preparer: started whatever the agent's own line holds, told how its patch is checked and how to try it first, and
   given a failed patch back once with what failed.
5. The agent is told, as advice, when checks wait on its idle server: patches queued, the worker queued behind its port,
   no other window reserved or queued, for BENCH_IDLE_S; never during a window, without a queue, or near the finish; at most every
   BENCH_TOLD_S.

    python3 agents/s800-ssd/test_bench.py
"""
import contextlib
import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hermit"))
PY = sys.executable

TOYSERVE = """import http.server, sys, time
from pathlib import Path
root = Path(__file__).resolve().parents[1]
port = int(sys.argv[sys.argv.index("--port") + 1])
value = (root / "income.txt").read_text().strip()
if value == "crash":
    print("RuntimeError: the toy engine does not start"); sys.exit(3)
if not (root / "python" / "ext.so").is_file():          # a compiled extension: an ignored file, which a worktree does not carry
    print("ModuleNotFoundError: ext.so is not bundled"); sys.exit(4)
if (root / "slow.txt").exists():
    time.sleep(float((root / "slow.txt").read_text()))
parity = (root / "parity.txt").read_text().strip() if (root / "parity.txt").exists() else "exact"
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        slo = (root / "slo.txt").read_text().strip() if (root / "slo.txt").exists() else "1"
        body = {"/income": value, "/parity": parity, "/slo": slo}.get(self.path, '{"data": [{"id": "toy"}]}').encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"""
QUICK = """#!/usr/bin/env python3
import json, os, sys, urllib.request
from pathlib import Path
a = sys.argv[1:]
name, port = a[a.index("--as") + 1], a[a.index("--port") + 1]
income = float(urllib.request.urlopen(f"http://127.0.0.1:{port}/income").read())
out = Path(os.environ["TASK_WORKDIR"]) / "quick"; out.mkdir(parents=True, exist_ok=True)
if "--load" in a:
    # the window under load: its seed and load come from the record under the job's name (the worker writes it)
    mem = json.loads((Path(os.environ["TASK_WORKDIR"]) / "explore" / "memory.json").read_text())
    run = next(m for m in mem["measurements"] if m["id"] == name)
    slo = float(urllib.request.urlopen(f"http://127.0.0.1:{port}/slo").read() or 1) >= 1
    (out / f"{name}-load.json").write_text(json.dumps({"name": name, "seed": run["seed"], "load": run["load"], "window_s": 240,
        "metrics": {"income_per_gpu_hour": income * run["load"] / 4, "slo_met": slo, "ttft_p90_s": 2.0, "stream_tps_p10": 20.0, "completed": 30}}))
    sys.exit(0)
samples = [{"key": k, "revenue_usd": income * (1 + 0.001 * i) / 3600, "e2e_ms": 1000.0} for i, k in enumerate("abcdef")]
(out / f"{name}.json").write_text(json.dumps({"name": name, "samples": samples, "reward": income}))
"""
PARITY = """#!/usr/bin/env python3
import json, sys, urllib.request
a = sys.argv[1:]
port = a[a.index("--port") + 1]
v = urllib.request.urlopen(f"http://127.0.0.1:{port}/parity").read().decode()
print(json.dumps({"verdict": v}))
sys.exit(1 if v == "DIFFERS" else 0)
"""


def git(tree, *args):
    r = subprocess.run(["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@t", *args], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        cls.port = free_port()
        # the agent's sandbox: its engine (a git checkout), its workspace and launch, the design manager's record
        cls.engine, cls.work, cls.out, cls.shared = root / "engine", root / "work", root / "out", root / "bench"
        for d in (cls.engine / "python", cls.work / "explore", cls.work / "patches" / "wip", cls.out, cls.shared / "queue"):
            d.mkdir(parents=True)
        (cls.engine / "income.txt").write_text("10\n")
        (cls.engine / "python" / "toyserve.py").write_text(TOYSERVE)
        (cls.engine / ".gitignore").write_text("*.so\n")
        (cls.engine / "python" / "ext.so").write_text("compiled\n")
        git(cls.engine, "init", "-q")
        git(cls.engine, "add", "-A")
        git(cls.engine, "commit", "-q", "-m", "the image's engine")
        (cls.work / "serve.sh").write_text(f"#!/bin/bash\nexec {PY} -m toyserve --host 127.0.0.1 --port 8000\n")
        (root / "engagement.json").write_text(json.dumps({"scenario": {"model_path": "/models/toy"}}))
        tools = root / "tools"
        tools.mkdir()
        for name, text in (("quick-check", QUICK), ("parity-check", PARITY)):
            (tools / name).write_text(text.replace("#!/usr/bin/env python3", f"#!{PY}"))
            (tools / name).chmod(0o755)
        cls.agent_port, cls.agent = free_port(), None       # the agent's server: a socket listening on its port
        os.environ.update(S800_BENCH_DIR=str(cls.shared), S800_BENCH_PORT=str(cls.port), S800_ENGAGEMENT=str(root / "engagement.json"))
        cls.worker_env = {**os.environ, "TASK_ENGINE": str(cls.engine), "TASK_WORKDIR": str(cls.work), "BENCH_LOCAL": str(root / "engines"),
                          "S800_QUICK_CHECK": str(tools / "quick-check"), "S800_PARITY_CHECK": str(tools / "parity-check"),
                          "SE_AGENT_PORT": str(cls.agent_port),
                          "TASK_DEADLINE": str(int(time.time()) + 4 * 3600), "ANTHROPIC_API_KEY": "not-for-the-server"}
        cls.worker = subprocess.Popen([PY, str(HERE / "hermit" / "bench_worker.py"), "--bench", str(cls.shared)], env=cls.worker_env,
                                      stdout=open(root / "worker.log", "wb"), stderr=subprocess.STDOUT)
        import bench
        cls.bench = bench
        bench.BENCH, bench.PORT, bench.ENGAGEMENT = cls.shared, cls.port, str(root / "engagement.json")
        cls.params = {"workspace": str(cls.work), "engine": str(cls.engine)}
        cls.filed = []
        # the main agent's `explore check`: the design manager on this workspace, the agent's port, the worker as its runner
        cls.check_env = {**cls.worker_env, "SE_PORT": str(cls.agent_port), "S800_BENCH_WORKER": str(HERE / "hermit" / "bench_worker.py"),
                         "S800_BENCH_DIR": str(cls.shared), "SE_SCRATCH": str(root / "scratch")}
        cls.check_env.pop("EXPLORE_BY", None)
        (root / "scratch").mkdir()

    @classmethod
    def tearDownClass(cls):
        cls.agent_stops()
        (cls.shared / "stop").write_text("the test is over\n")
        try:
            cls.worker.wait(timeout=30)
        except subprocess.TimeoutExpired:
            cls.worker.kill()
        cls.tmp.cleanup()

    @classmethod
    def agent_starts(cls):
        cls.agent = socket.socket()
        cls.agent.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        cls.agent.bind(("127.0.0.1", cls.agent_port))
        cls.agent.listen()

    @classmethod
    def agent_stops(cls):
        if cls.agent is not None:
            cls.agent.close()
            cls.agent = None

    def memory(self, **more):
        """The design manager's record, under its lock: its GPU queue writes the same file while a check waits."""
        path = self.work / "explore" / "memory.json"
        with open(self.work / "explore" / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            mem = json.loads(path.read_text()) if path.is_file() else {"began": time.time() - 3600, "prepared": {}, "offers": []}
            if more:
                mem.update(more)
                tmp = path.with_name("memory.json.test")
                tmp.write_text(json.dumps(mem))
                os.replace(tmp, path)
        return mem

    def windows(self):
        """The quick checks' windows in the design manager's journal: (acquired, released) times."""
        out, opened = [], None
        with contextlib.suppress(OSError):
            for line in (self.work / "explore" / "journal.jsonl").read_text().splitlines():
                e = json.loads(line)
                if e.get("event") == "gpu" and e.get("by") == "quick-check":
                    if e.get("action") == "acquire":
                        opened = e
                    elif e.get("action") == "release" and opened:
                        out.append((opened, e))
                        opened = None
        return out

    def prepare(self, oid, field="engine", gain=(4, 12), route="single"):
        """What `explore prepare` leaves: a worktree of the live engine, committed, and the offer's row."""
        wt = self.work / "wt" / oid
        git(self.engine, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
        git(wt, "commit", "-q", "--allow-empty", "-m", "the live engine as it served")
        mem = self.memory()
        mem["prepared"][oid] = {"by": "sglang-engineer", "worktree": str(wt), "patch": str(self.work / "patches" / "wip" / f"{oid}.patch"),
                                "t": time.time(), "status": "building"}
        mem["offers"] = [o for o in mem["offers"] if o["id"] != oid] + [{"id": oid, "title": f"toy design {oid}", "field": field, "gain": list(gain),
                                                                           "route": route, "t": time.time()}]
        self.memory(**mem)
        return wt

    def deliver(self, oid, **files):
        mem = self.memory()
        row = mem["prepared"][oid]
        wt = Path(row["worktree"])
        for name, value in files.items():
            (wt / f"{name}.txt").write_text(f"{value}\n")
        git(wt, "add", "-A")
        Path(row["patch"]).write_text(git(wt, "diff", "--cached", "HEAD"))
        git(wt, "reset", "-q", "--hard", "HEAD")      # the patch is the delivery: what is checked is the patch on the commit, not the worktree
        row["status"] = "delivered"
        self.memory(**mem)

    def tick(self):
        return self.bench.tick({**self.params, "offers_file": ""}, self.out, explore=lambda *a: (self.filed.append(a), (0, "filed"))[1])

    def state(self, oid):
        return json.loads((self.out / "bench" / "state.json").read_text())["offers"][oid]

    def check(self, *offer, background=False):
        """What the main agent runs when the outer loop asks: `explore check`."""
        argv = [PY, str(HERE / "skills" / "serving-plan" / "explore"), "check", *offer]
        if background:
            return subprocess.Popen(argv, env=self.check_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return subprocess.run(argv, env=self.check_env, capture_output=True, text=True, timeout=300)

    def settle(self, oid, limit=120):
        t0 = time.time()
        while time.time() - t0 < limit:
            self.tick()
            st = self.state(oid)
            if st.get("status") == "done":
                return st
            if st.get("status") == "measuring" and (self.shared / "queue" / st["cand"]).is_dir():
                r = self.check()                                    # the main agent runs the check it was asked for
                said = (r.stdout + r.stderr)[-1500:]
            time.sleep(0.5)
        self.fail(f"{oid} was not checked in {limit} s: {st}; the last `explore check`: {said if 'said' in dir() else '-'}")

    def test_1_a_win_is_checked_and_filed(self):
        self.assertTrue(self.bench.on())
        t0 = time.time()
        while not self.bench.alive() and time.time() - t0 < 20:
            time.sleep(0.5)
        self.assertTrue(self.bench.alive(), "the worker's sign of life")
        before = (self.engine / "income.txt").read_text()
        self.prepare("C1")
        said = self.tick()
        st = self.state("C1")
        self.assertEqual(st["status"], "preparing", said)
        self.assertTrue(st["base"].startswith("base-"))
        launch = Path(st["snap"]) / "serve.sh"
        self.assertIn(f"--port {self.port}", launch.read_text(), "the agent's launch, moved to the worker's port")
        self.deliver("C1", income=12)
        r = self.settle("C1")["result"]
        self.assertEqual(r["verdict"], "won", r)
        self.assertEqual((r["baseline"], r["candidate"], r["parity"]), (10.0, 12.0, "exact"))
        self.assertAlmostEqual(r["gain"], 0.2, places=3)
        self.assertGreater(r["interval"][0], 0)
        self.assertEqual(self.filed[-1][:2], ("measured", "C1"))
        # the agent's engine and workspace are as they were, and the job's engine trees are gone
        self.assertEqual((self.engine / "income.txt").read_text(), before)
        self.assertEqual(git(self.engine, "status", "--porcelain").strip(), "")
        self.assertEqual([x for x in git(self.engine, "worktree", "list").splitlines() if "/engines/" in x], [])
        done = json.loads((self.shared / "done" / self.state("C1")["cand"] / "result.json").read_text())
        self.assertEqual(done["status"], "ok")

    def test_2_a_loss_and_a_shared_baseline(self):
        self.prepare("C2")
        self.tick()
        self.assertEqual(self.state("C2")["base"], self.state("C1")["base"], "the same engine and launch: one baseline for both")
        self.deliver("C2", income=9)
        r = self.settle("C2")["result"]
        self.assertEqual(r["verdict"], "lost", r)

    def test_3_a_crash_goes_back_once_and_a_parity_failure_is_not_shown(self):
        self.prepare("C3", field="kernel")
        self.tick()
        self.deliver("C3", income="crash")
        r = self.settle("C3")["result"]
        self.assertEqual((r["verdict"], r["stage"]), ("failed", "server"), r)
        self.assertIn("does not start", r["log"])
        self.assertEqual(list(self.bench.retries(self.out)), ["C3"])
        self.bench.retried(self.out, "C3")
        self.assertEqual(self.bench.retries(self.out), {})
        self.prepare("C4")
        self.tick()
        self.deliver("C4", income=15, parity="DIFFERS")
        r = self.settle("C4")["result"]
        self.assertEqual((r["verdict"], r["stage"]), ("failed", "parity"), r)
        self.assertIsNone(self.worker.poll(), "the worker outlived them")

    def test_4_the_agent_takes_the_gpu_back(self):
        self.prepare("C5")
        self.tick()
        self.deliver("C5", income=11, slow=4)
        self.tick()
        cand = self.state("C5")["cand"]
        proc = self.check("C5", background=True)                # the main agent runs it
        t0 = time.time()
        while not (self.shared / "run" / cand / "server.log").is_file() and time.time() - t0 < 60:
            time.sleep(0.1)
        self.assertTrue((self.shared / "run" / cand / "server.log").is_file(), "the candidate never started")
        self.agent_starts()                                     # the agent starts its server anyway, inside the check

        def job():                                              # given back: in the queue again
            with contextlib.suppress(OSError, ValueError):
                return json.loads((self.shared / "queue" / cand / "job.json").read_text())
            return {}
        t0 = time.time()
        while job().get("preempted") != 1 and time.time() - t0 < 10:
            time.sleep(0.2)
        self.assertLess(time.time() - t0, 5, "the check held the GPU after the agent's server started")
        proc.wait(timeout=30)
        time.sleep(2)
        self.assertNotIn("attempt 2", (self.shared / "queue" / cand / "server.log").read_text(), "a check's server started again beside the agent's")
        self.agent_stops()
        r = self.settle("C5")["result"]
        self.assertEqual(r["verdict"], "won", r)

    def test_4b_the_check_is_asked_of_the_main_agent_and_run_by_it(self):
        """Verify that the outer loop only enqueues quick-check requests without accessing the GPU directly; `explore next`
        surfaces pending checks, `explore work` waits for them, and `explore check` executes them on the agent's GPU."""
        self.agent_starts()
        try:
            self.prepare("C7")
            self.tick()
            self.deliver("C7", income=13)
            said = self.tick()
            self.assertTrue(any("C7's patch is queued" in x for x in said), said)
            cand = self.state("C7")["cand"]
            time.sleep(3)
            self.assertTrue((self.shared / "queue" / cand).is_dir(), "the outer loop ran the check itself")
            self.assertEqual([d.name for d in (self.shared / "run").iterdir()], [])
            ex = self.explore_module()
            ex.BENCH_DIR, ex.BENCH_WORKER = self.shared, HERE / "hermit" / "bench_worker.py"
            asked = ex.asked_checks()
            self.assertEqual([a["offer"] for a in asked], ["C7"])
            self.assertEqual(asked[0]["jobs"][-1], cand)
            mem = {**ex.blank(), "points": {"P2": {"title": "a design of the agent's"}, "P1": {"first": True}}}
            first = ex.check_first(mem, "P2")
            self.assertTrue(first.startswith("Refused: the outer loop's quick check of C7"), first)
            self.assertIn("`explore check`", first)
            self.assertEqual(ex.check_first(mem, "P1"), "", "the baseline is never held")
            self.assertEqual(ex.check_first({**mem, "deadline": time.time() + 60}, "P2"), "", "not in the finish phase")
            refused = self.check()
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("your server holds the GPU", refused.stderr)
        finally:
            self.agent_stops()
        r = self.check()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(f"{cand}: ok", r.stdout)
        r = self.settle("C7")["result"]
        self.assertEqual(r["verdict"], "won", r)
        done = json.loads((self.shared / "done" / self.state("C7")["cand"] / "result.json").read_text())
        self.assertTrue(done.get("window_s"), done)
        self.assertEqual(self.check().stdout.strip(), "No quick check is asked.")
        acquired = [json.loads(x) for x in (self.work / "explore" / "journal.jsonl").read_text().splitlines()
                    if '"gpu"' in x and '"acquire"' in x]
        self.assertTrue(acquired and all(e.get("by") == "main" for e in acquired), "the checks ran under the main agent's lease")

    def explore_module(self):
        import importlib.machinery
        import importlib.util
        path = HERE / "skills" / "serving-plan" / "explore"
        loader = importlib.machinery.SourceFileLoader("explore_for_bench_test", str(path))
        spec = importlib.util.spec_from_loader(loader.name, loader)
        module = importlib.util.module_from_spec(spec)
        loader.exec_module(module)
        return module

    def test_5_a_design_for_load_is_checked_under_load(self):
        # Offers registered with `--route load` are evaluated in one short paired traffic window at the seed and load of
        # the agent's newest full run rather than passing unmeasured as `runs`.
        mem = self.memory()
        mem["measurements"] = [{"id": "M3", "gate": 1, "seed": 5, "load": 8, "income": 20.0, "slo_met": True, "window_s": 900, "t": time.time() - 600}]
        self.memory(**mem)
        try:
            self.prepare("C6", field="scheduler", route="load")
            self.tick()
            self.deliver("C6", income=12)
            st = self.settle("C6")
            r = st["result"]
            self.assertEqual((r["verdict"], r.get("check")), ("won", "load"), r)
            self.assertEqual((r["under"]["seed"], r["under"]["load"], r["under"]["run"]), (5, 8, "M3"))
            self.assertAlmostEqual(r["gain"], 0.2, places=3)
            self.assertIn("under load", self.bench.line_of(r))
            self.assertNotEqual(st["base"], self.state("C1")["base"], "a window under load shared the single-request baseline")
            # the SLO the baseline held breaks: a loss, whatever the income
            self.prepare("C11", field="scheduler", route="load")
            self.tick()
            self.deliver("C11", income=13, slo=0)
            r = self.settle("C11")["result"]
            self.assertEqual(r["verdict"], "lost", r)
            # a design only a full window shows is still `runs`
            self.prepare("C12", route="traffic")
            self.tick()
            self.deliver("C12", income=10)
            self.assertEqual(self.settle("C12")["result"]["verdict"], "runs")
        finally:
            mem = self.memory()
            mem.pop("measurements", None)
            self.memory(**mem)

    def test_6_the_queue_is_priced(self):
        state = {"offers": {"C1": {"result": {"verdict": "won"}}, "C2": {"result": {"verdict": "lost"}}, "C3": {"result": {"verdict": "failed"}},
                            "C7": {"cand": "x"}, "C8": {"cand": "y"}}, "jobs": {}}
        offers = {"C1": {"field": "engine"}, "C2": {"field": "engine"}, "C3": {"field": "kernel"},
                  "C7": {"field": "engine", "gain": [4, 12]}, "C8": {"field": "kernel", "gain": [4, 12]}}
        orders = self.bench.price(state, offers)
        self.assertLess(orders["x"], orders["y"])
        self.assertAlmostEqual(state["offers"]["C7"]["priced"]["p_win"], 2 / 5)

    def test_7_a_preparer_uses_no_gpu(self):
        self.prepare("C9")
        r = subprocess.run([PY, str(HERE / "hermit" / "bench.py"), "--out", str(self.out), "--workspace", str(self.work), "--engine", str(self.engine),
                            "try", "C9"], env=os.environ.copy(), capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the outer loop does not use the GPU", r.stderr)
        page = self.bench.page(self.out)
        self.assertIn("C1: won", page)
        self.assertIn("C2: lost", page)


FAKE_EXPLORE = """#!/usr/bin/env python3
import json, os, subprocess, sys, time
from pathlib import Path
a = sys.argv[1:]
log = Path(os.environ["FAKE_EXPLORE_LOG"])
with open(log, "a") as f:
    f.write(json.dumps(a) + "\\n")
if a[:2] == ["gpu", "--wait"]:
    cmd = a[a.index("--") + 1:]
    sys.exit(subprocess.run(cmd).returncode)          # the window is granted at once (the agent's server is down)
"""


class HookSeesScriptLaunches(unittest.TestCase):
    """Verify that the hook blocks server launches (including wrapper scripts such as `bash scripts/start_server.sh`)
    while a benchmark window holds the GPU."""

    def test_a_script_that_starts_serve_sh_is_a_launch(self):
        import importlib.util
        work = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, work, True)
        (work / "scripts").mkdir()
        (work / "scripts" / "start_server.sh").write_text("#!/bin/bash\n# restarts /workspace/serve.sh\nsetsid bash serve.sh > /tmp/s.log &\n")
        (work / "scripts" / "run_traffic.sh").write_text("#!/bin/bash\n# no server here; serve.sh is started elsewhere\npython3 replay.py\n")
        saved = os.environ.get("TASK_WORKDIR")
        os.environ["TASK_WORKDIR"] = str(work)
        try:
            spec = importlib.util.spec_from_file_location(f"hooks_{time.time_ns()}", HERE / "hooks.py")
            h = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(h)
        finally:
            if saved is None:
                os.environ.pop("TASK_WORKDIR", None)
            else:
                os.environ["TASK_WORKDIR"] = saved
        self.assertTrue(h.launches_server("bash scripts/start_server.sh --enable-hierarchical-cache"))
        self.assertTrue(h.launches_server("cd /workspace && bash scripts/start_server.sh ''"))
        self.assertTrue(h.launches_server("nohup bash /workspace/serve.sh &"))
        self.assertFalse(h.launches_server("bash scripts/run_traffic.sh M7 8"), "a comment naming serve.sh is not a launch")
        self.assertFalse(h.launches_server("cat scripts/start_server.sh"))


class Shown(unittest.TestCase):
    """The design manager's side: which offers the main agent is shown."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        skills = root / "inst" / "skills"
        shutil.copytree(HERE / "skills", skills, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(HERE / "adapter" / "skills", skills, dirs_exist_ok=True)
        cls.explore = skills / "serving-plan" / "explore"
        cls.work, cls.shared = root / "work", root / "bench"
        cls.work.mkdir()
        (cls.shared / "queue").mkdir(parents=True)
        (root / "brief.md").write_text("# Engagement brief: serve Qwen3.8-27B-FP8 on x\n")
        cls.env = {**os.environ, "TASK_WORKDIR": str(cls.work), "SE_SCRATCH": str(root / "scratch"), "TASK_INSTRUCTION": str(root / "brief.md"),
                   "TASK_DEADLINE": "0", "TECHNIQUES_ROOT": str(skills), "S800_DESIGN_SOURCE": "catalog", "S800_BENCH_DIR": str(cls.shared)}
        for k in ("S800_BUILDER", "EXPLORE_BY"):
            cls.env.pop(k, None)
        (root / "scratch").mkdir()
        (skills / "serving-plan" / "stream-trigger.json").write_text(json.dumps({"cmd": ["true"], "log": str(root / "trigger.log")}))
        (skills / "serving-plan" / "stream.json").write_text(json.dumps({"mode": "trigger", "open": True, "until": time.time() + 3600}))
        cls.ex("init")
        offer = {"field": "engine", "skill": "serving-runtime", "signal": "map.decode", "from": "M1", "gain": [4, 12], "route": "load",
                 "metric": "income per GPU-hour", "target": ">=3", "sources": ["sglang:python/x.py:1"], "loss": "map.decode", "t": time.time()}
        cls.offers = [{**offer, "id": "C1", "title": "decode loop without the per-step host sync"},
                      {**offer, "id": "C2", "title": "radix lookup batched across the running requests"},
                      {**offer, "id": "C3", "title": "state pool sized from the measured session mix"}]
        (skills / "serving-plan" / "offers.json").write_text(json.dumps({"offers": cls.offers}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def ex(cls, *argv, check=True, **extra):
        r = subprocess.run([PY, str(cls.explore), *argv], env={**cls.env, **extra}, capture_output=True, text=True, timeout=120)
        if check and r.returncode != 0:
            raise AssertionError(f"explore {' '.join(argv)} exited {r.returncode}: {r.stdout[-600:]} {r.stderr[-600:]}")
        return r

    def beat(self, age=0.0, stage="idle"):
        (self.shared / "worker.json").write_text(json.dumps({"t": time.time() - age, "stage": stage}))

    def file(self, oid, **result):
        path = Path(self.tmp.name) / f"{oid}.json"
        path.write_text(json.dumps(result))
        return self.ex("measured", oid, "--file", str(path), S800_BUILDER="stream", EXPLORE_BY="stream")

    def test_shown_at_once_with_its_check_asked(self):
        # Because the main agent executes queued quick checks itself, offers remain visible immediately rather than hidden pending check completion.
        self.beat()
        catalog = self.ex("catalog").stdout
        for oid in ("C1", "C2", "C3"):
            self.assertIn(oid + " [", catalog, catalog)

    def test_withdrawn_when_its_check_lost(self):
        # no bench: every offer, as before
        (self.shared / "worker.json").unlink(missing_ok=True)
        catalog = self.ex("catalog").stdout
        for oid in ("C1", "C2", "C3"):
            self.assertIn(oid, catalog)
        # the checks on, nothing checked yet: all three are shown, and the build line's own list has all three
        self.beat()
        catalog = self.ex("catalog").stdout
        for oid in ("C1", "C2", "C3"):
            self.assertIn(oid + " [", catalog)
        line = json.loads(self.ex("line", "--json").stdout)
        self.assertEqual(sorted(line["offers"]), ["C1", "C2", "C3"])
        # one won, one lost: the winner is shown with its two numbers, the loser is not
        self.file("C1", verdict="won", baseline=60.0, candidate=67.2, gain=0.12, interval=[0.05, 0.2], parity="exact", requests=18)
        self.file("C2", verdict="lost", baseline=60.0, candidate=55.0, gain=-0.0833, interval=[-0.12, -0.05], parity="exact", requests=18)
        catalog = self.ex("catalog").stdout
        self.assertIn("C1", catalog)
        self.assertIn("$67.20 against $60.00", catalog)
        self.assertIn("+12.0% per request", catalog)
        self.assertIn("parity exact", catalog)
        self.assertNotIn("C2 [", catalog)
        self.assertIn("C3 [", catalog)
        said = self.ex("next").stdout
        self.assertIn("C1", said)
        self.assertNotIn("C2 [", said)
        # an offer its bench could not measure (the baseline did not run) is shown, unmeasured
        self.file("C3", verdict="unmeasured", why="the baseline did not run on the bench")
        self.assertIn("C3 [", self.ex("catalog").stdout)
        # checked under load: one short paired window is noisy, so a flat one is shown with its number; a lost one is not
        under = {"run": "M2", "seed": 5, "load": 8, "window_s": 240}
        self.file("C3", verdict="flat", check="load", baseline=30.0, candidate=30.6, gain=0.02, parity="exact", under=under,
                  slo={"baseline": True, "candidate": True})
        catalog = self.ex("catalog").stdout
        self.assertIn("C3 [", catalog)
        self.assertIn("under load", catalog)
        self.assertIn("seed 5 and load c=8", catalog)
        self.file("C3", verdict="lost", check="load", baseline=30.0, candidate=26.0, gain=-0.133, parity="exact", under=under,
                  slo={"baseline": True, "candidate": False})
        self.assertNotIn("C3 [", self.ex("catalog").stdout)
        # the bench is gone (its worker's last sign is old): what it never measured is shown again; a measured loss is not
        self.beat(age=600)
        catalog = self.ex("catalog").stdout
        self.assertIn("C1", catalog)
        self.assertNotIn("C2 [", catalog)


class Prepared(unittest.TestCase):
    """With a bench, every offer is prepared whatever the agent's own line holds, the preparer is told its patch is checked
    by the main agent the moment it is delivered (it uses no GPU itself), and a patch that did not run goes back once with
    what failed and the log."""

    def test_the_preparer_with_a_bench(self):
        import builder
        out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, out, True)
        ws = out / "ws"
        (ws / "explore").mkdir(parents=True)
        (ws / "explore" / "memory.json").write_text(json.dumps({"prepared": {"C2": {"status": "delivered"}}, "offers_taken": {}}))
        patch = ws / "patches" / "wip" / "C9.patch"
        calls, prompts, usd = [], [], []
        again = {}

        class FakeBench:
            retried_ = []
            retries = staticmethod(lambda out_: dict(again))
            retried = staticmethod(lambda out_, oid: FakeBench.retried_.append(oid))
            page = staticmethod(lambda out_: "")

        def explore(params, *args, by=None, text=None, timeout=180):
            calls.append(args)
            if args[0] == "prepare" and "--done" not in args:
                return 0, json.dumps({"by": "sglang-engineer", "brief": str(out / f"{args[1]}.md"), "patch": str(patch.with_name(args[1] + ".patch"))})
            return 0, ""
        saved = (builder.explore, builder.line, builder.role_session, builder.bench)
        try:
            builder.explore, builder.bench = explore, lambda: FakeBench
            # the agent's own builders hold every place and its line has unbuilt designs: without a bench no preparer would start
            builder.line = lambda params: {"slots_free": 0, "offers": ["C2", "C9"], "top_offer": "C9", "unbuilt": [{"id": "P4"}], "rework": [], "waiting": ["P3"]}
            builder.role_session = lambda params, out_, agent, usd_, name, prompt, effort=None: (prompts.append(prompt) or usd.append(usd_)
                                                                                    or ["sh", "-c", "sleep 30", name], dict(os.environ))
            params = {"workspace": str(ws)}
            made, _ = builder.keep(params, out, 0, "why", time.time() + 7200, prepare=True)
            self.assertEqual([(r["design"], r["role"]) for r in made], [("C9", "preparer")])
            self.assertIn("The main agent checks your patch the moment you deliver it", prompts[0])
            self.assertIn("You do not use the GPU", prompts[0])
            self.assertIn("do not wait for a check", prompts[0])
            self.assertNotIn("bench.py try", prompts[0])
            self.assertIn("C9.serve.sh", prompts[0])
            self.assertLessEqual(usd[0], builder.BENCH_PREPARE_USD)
            self.assertGreater(made[0]["until"], time.time() + 60 * builder.PREPARE_MIN + 60)
            self.assertLessEqual(made[0]["until"], time.time() + 60 * builder.BENCH_PREPARE_MIN + 5)
            self.assertEqual(builder.keep(params, out, 0, "why", time.time() + 7200, prepare=True)[0], [], "one preparer at a time")
            os.killpg(int(made[0]["pid"]), 9)
            time.sleep(0.5)
            builder.reap(params, out)
            # C2, now the pool's top, did not run its check: it goes back to a preparer once, with what failed and the log
            builder.line = lambda params: {"slots_free": 0, "offers": ["C2", "C9"], "top_offer": "C2", "unbuilt": [{"id": "P4"}], "rework": [], "waiting": ["P3"]}
            (ws / "explore" / "memory.json").write_text(json.dumps({"prepared": {"C2": {"status": "delivered"}, "C9": {"status": "ended"}},
                                                                       "offers_taken": {}}))
            again["C2"] = {"verdict": "failed", "stage": "server", "why": "serve.sh exited with code 1 before it was ready",
                           "log": "ImportError: cannot import name 'fused_step' from sgl_kernel"}
            made, _ = builder.keep(params, out, 0, "why", time.time() + 7200, prepare=True)
            self.assertEqual([r["design"] for r in made], ["C2"])
            self.assertIn("second preparation", prompts[-1])
            self.assertIn("serve.sh exited with code 1", prompts[-1])
            self.assertIn("cannot import name 'fused_step'", prompts[-1], "the log's tail reaches the second preparer")
            self.assertEqual(FakeBench.retried_, ["C2"])
            os.killpg(int(made[0]["pid"]), 9)
        finally:
            builder.explore, builder.line, builder.role_session, builder.bench = saved


class AgentToldOfWaitingChecks(unittest.TestCase):
    """hooks.bench_note: the outer loop has asked for a quick check, and the agent's server stays up and idle."""

    def setUp(self):
        import importlib
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bench, self.work, logs = root / "bench", root / "work", root / "logs"
        for d in (self.bench / "queue" / "C4-cand-1", self.bench / "queue" / "base-1", self.work / "explore", logs):
            d.mkdir(parents=True)
        (self.bench / "queue" / "C4-cand-1" / "job.json").write_text(json.dumps({"kind": "candidate", "against": "base-1"}))
        (self.bench / "queue" / "base-1" / "job.json").write_text(json.dumps({"kind": "baseline"}))
        self.port = free_port()
        self.saved = {k: os.environ.get(k) for k in ("S800_BENCH_DIR", "TASK_WORKDIR", "AGENT_LOGS", "TASK_DEADLINE", "SE_PORT")}
        os.environ.update(S800_BENCH_DIR=str(self.bench), TASK_WORKDIR=str(self.work), AGENT_LOGS=str(logs),
                          TASK_DEADLINE=str(time.time() + 4 * 3600), SE_PORT=str(self.port))
        sys.path.insert(0, str(HERE))
        import hooks
        self.hooks = importlib.reload(hooks)
        self.server = socket.socket()                                   # the agent's server, up
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", self.port))
        self.server.listen()
        os.environ["S800_TEST_GPU_UTIL"] = "0"

    def tearDown(self):
        self.server.close()
        os.environ.pop("S800_TEST_GPU_UTIL", None)
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def test_told_after_the_idle_time_then_not_again_at_once(self):
        st = {}
        self.assertIsNone(self.hooks.bench_note(st))                       # the idle time starts now
        st["bench_idle_since"] = time.time() - self.hooks.BENCH_IDLE_S - 5
        said = self.hooks.bench_note(st)
        self.assertIn("asked for the quick check of C4", said)
        self.assertIn("`explore check`", said)
        self.assertIsNone(self.hooks.bench_note(st))                       # BENCH_TOLD_S

    def test_not_while_measuring_with_the_server_down_without_an_ask_or_near_the_finish(self):
        os.environ["S800_TEST_GPU_UTIL"] = "87"                             # measuring
        st = {"bench_idle_since": time.time() - 3600}
        self.assertIsNone(self.hooks.bench_note(st))
        self.assertNotIn("bench_idle_since", st)
        os.environ["S800_TEST_GPU_UTIL"] = "0"
        self.server.close()                                                 # the server is down: `explore next` names the check
        self.assertIsNone(self.hooks.bench_note({"bench_idle_since": time.time() - 3600}))
        self.server = socket.socket()
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("127.0.0.1", self.port))
        self.server.listen()
        self.assertIsNotNone(self.hooks.bench_note({"bench_idle_since": time.time() - 3600}))
        shutil.rmtree(self.bench / "queue" / "C4-cand-1")                   # a baseline alone is not an ask
        self.assertIsNone(self.hooks.bench_note({"bench_idle_since": time.time() - 3600}))
        (self.bench / "queue" / "C4-cand-1").mkdir()
        (self.bench / "queue" / "C4-cand-1" / "job.json").write_text(json.dumps({"kind": "candidate", "preempted": 2}))
        self.assertIsNone(self.hooks.bench_note({"bench_idle_since": time.time() - 3600}), "stopped twice by the agent's server")
        (self.bench / "queue" / "C4-cand-1" / "job.json").write_text(json.dumps({"kind": "candidate"}))
        os.environ["TASK_DEADLINE"] = str(time.time() + self.hooks.BENCH_GUARD_S + 600)
        self.assertIsNone(self.hooks.bench_note({"bench_idle_since": time.time() - 3600}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
