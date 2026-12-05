#!/usr/bin/env python3
"""The GPU holder (agents/_lib/gpu_holder.py) holds while nothing of the engagement is on the GPU, lets go for a CUDA
context, a launch, a --release and the finish window, holds again after a quiet spell, and stops on --stop. A stand-in
process holds instead of CUDA, and a plain file stands in for /dev/nvidia-uvm; only this test's own processes count."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HOLDER = Path(__file__).resolve().parents[1] / "_lib" / "gpu_holder.py"


def alive(pid):
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class Holder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR"))
        self.logs = Path(self.tmp.name)
        self.uvm = self.logs / "fake-uvm"
        self.uvm.write_text("")
        self.env = {**os.environ, "AGENT_LOGS": str(self.logs), "GPU_HOLDER_DEVICE": str(self.uvm), "GPU_HOLDER_CHILD": "exec sleep 600",
                    "GPU_HOLDER_QUIET_S": "1", "GPU_HOLDER_SCOPE": str(os.getpid()), "TASK_DEADLINE": ""}
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
                p.wait()
        self.tmp.cleanup()

    def spawn(self, *argv):
        p = subprocess.Popen(list(argv), env=self.env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        return p

    def state(self):
        try:
            return json.loads((self.logs / "gpu-holder.json").read_text())
        except (OSError, ValueError):
            return {}

    def until(self, test, within=20.0):
        end = time.time() + within
        while time.time() < end:
            if test():
                return True
            time.sleep(0.2)
        return test()

    def holding(self):
        st = self.state()
        return bool(st.get("holding") and alive(st.get("child")))

    def test_it_holds_lets_go_for_the_engagement_and_stops(self):
        sup = subprocess.Popen([sys.executable, str(HOLDER)], env=self.env, stdout=open(self.logs / "sup.log", "w"),
                               stderr=subprocess.STDOUT)
        self.procs.append(sup)
        self.assertTrue(self.until(self.holding), "it did not hold a quiet GPU")
        second = subprocess.run([sys.executable, str(HOLDER)], env=self.env, capture_output=True, text=True, timeout=30)
        self.assertIn("another holder runs", second.stdout, "a second holder started beside the first")
        held = self.state()["child"]

        cuda = self.spawn(sys.executable, "-c", f"f = open({str(self.uvm)!r}); import time; time.sleep(60)")
        self.assertTrue(self.until(lambda: not self.holding()), "it kept holding beside a CUDA context of the engagement")
        self.assertFalse(alive(held), "the holding process outlived the let-go")
        cuda.kill(); cuda.wait()
        self.assertTrue(self.until(self.holding), "it did not hold again after the quiet spell")

        serve = Path(self.logs) / "serve.sh"                  # a launch runs a script (or the engine's module), not a shell's text
        serve.write_text("sleep 60\n")
        launch = self.spawn("sh", str(serve))
        self.assertTrue(self.until(lambda: not self.holding()), "it kept holding while a server launched")
        launch.kill(); launch.wait()
        self.assertTrue(self.until(self.holding))

        r = subprocess.run([sys.executable, str(HOLDER), "--release", "--wait", "10"], env=self.env, timeout=30)
        self.assertEqual(r.returncode, 0)
        self.assertFalse(self.holding(), "--release returned while it still held")
        time.sleep(3)
        self.assertFalse(self.holding(), "it held again inside the hold-off after a --release")
        (self.logs / "gpu-holder.release").unlink()
        self.assertTrue(self.until(self.holding))

        # Querying `nvidia-smi` via the sandbox wrapper temporarily releases any active GPU reservation and re-acquires
        # immediately afterward without triggering a `--release` hold-off window.
        r = subprocess.run([sys.executable, str(HOLDER), "--yield", "--wait", "10"], env=self.env, timeout=30)
        self.assertEqual(r.returncode, 0)
        self.assertFalse(self.holding(), "--yield returned while it still held")
        self.assertFalse((self.logs / "gpu-holder.release").exists(), "a reading put the hold off like a launch")
        began = time.time()
        self.assertTrue(self.until(self.holding), "it did not hold again after a reading")
        self.assertLess(time.time() - began, 30, "a reading cost a quiet spell")
        stamp = time.time()
        (self.logs / "task-deadline").write_text(str(time.time() + 600))
        self.assertTrue(self.until(lambda: not self.holding()), "it held inside the finish window")
        time.sleep(3)
        self.assertFalse(self.holding())
        (self.logs / "task-deadline").write_text(str(time.time() + 6 * 3600))
        self.assertTrue(self.until(self.holding), "a deadline moved later did not open it again")

        r = subprocess.run([sys.executable, str(HOLDER), "--stop", "--wait", "10"], env=self.env, timeout=30)
        self.assertEqual(r.returncode, 0)
        self.assertTrue(self.until(lambda: sup.poll() is not None), "--stop did not end the holder")
        self.assertFalse(self.holding())

    def test_each_gpu_is_held_and_an_idle_one_stays_held_beside_a_server(self):
        # Reserve each GPU independently so idle GPUs remain protected even while the engagement uses a subset of devices.
        table = self.logs / "gpus.txt"
        table.write_text("0:0,1:0")
        self.env.update(GPU_HOLDER_TEST_GPUS=str(table), GPU_HOLDER_FRESH_S="2")
        sup = subprocess.Popen([sys.executable, str(HOLDER)], env=self.env, stdout=open(self.logs / "sup.log", "w"),
                               stderr=subprocess.STDOUT)
        self.procs.append(sup)
        held = lambda: sorted((self.state().get("children") or {}).keys()) if self.state().get("holding") else []
        self.assertTrue(self.until(lambda: held() == ["0", "1"]), f"it did not hold both GPUs: {self.state()}")
        server = self.spawn(sys.executable, "-c", f"f = open({str(self.uvm)!r}); import time; time.sleep(60)")
        self.assertTrue(self.until(lambda: held() == []), "it kept holding beside a new CUDA context")
        table.write_text("0:30000,1:0")                  # the server's memory is on GPU 0
        self.assertTrue(self.until(lambda: held() == ["1"]), f"the idle GPU was not held beside the server: {self.state()}")
        time.sleep(3)
        self.assertEqual(held(), ["1"], "it took the server's GPU")
        server.kill(); server.wait()
        table.write_text("0:0,1:0")
        self.assertTrue(self.until(lambda: held() == ["0", "1"]), "it did not hold both again after the server ended")

    def test_a_prompt_that_names_serve_sh_beyond_the_third_argument_is_not_a_launch(self):
        sys.path.insert(0, str(HOLDER.parent))
        os.environ["GPU_HOLDER_SCOPE"] = str(os.getpid())
        import gpu_holder
        p = self.spawn("sleep", "60", "start bash /workspace/serve.sh then quick-check")
        want = "sleep 60 start bash /workspace/serve.sh then quick-check"      # once the fork has exec'd (a loaded host is slow)
        self.assertTrue(self.until(lambda: gpu_holder.argv_head(Path(f"/proc/{p.pid}")) == want), gpu_holder.argv_head(Path(f"/proc/{p.pid}")))
        self.assertFalse(gpu_holder.LAUNCH.search("node /usr/local/bin/codex exec"))
        self.assertLess(gpu_holder.age_s(Path(f"/proc/{p.pid}")), 60)
        fake_daemon = self.logs / "fake-proc-daemon"
        fake_daemon.mkdir(exist_ok=True)
        now_ticks = max(0, int((float(Path("/proc/uptime").read_text().split()[0]) - 120.0) * os.sysconf("SC_CLK_TCK")))
        (fake_daemon / "stat").write_text(f"1 (daemon) S 0 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 {now_ticks} 0 0\n")
        self.assertGreater(gpu_holder.age_s(fake_daemon), 60)              # a daemon's name no longer counts, only its CUDA context
        self.assertFalse(gpu_holder.LAUNCH.search("python3 /opt/agent/skills/serving-plan/explore fact"))   # bookkeeping
        for head in ("python3 /opt/agent/skills/serving-plan/explore verify", "python3 -m pytest", "bash /workspace/bench_c4.sh",
                     "bash /workspace/serve.sh", "python3 -m sglang.launch_server", "python3 /opt/agent/skills/serving-plan/explore gpu",
                     "python3 /opt/agent/skills/serving-measurement/sweep --design", "/bin/bash -c exec env MEASURE=P4 bash /workspace/serve.sh"):
            self.assertTrue(gpu_holder.LAUNCH.search(head), head)
        for head in ("bash -lc python3 /traffic/agentx-cc-256k-v2/replay.py --seed 1", "python3 /tests/math500/math500.py",
                     "/bin/bash -lc kbench run --by kda --design P4 gemm", "python3 -m sglang.bench_one_batch",
                     "/bin/bash -lc kl-check --against M12 --json"):
            self.assertTrue(gpu_holder.LAUNCH.search(head), head)
        # Long-lived quick-check daemon/queue processes do not count as GPU launches; only actual check servers do.
        for head in ("python3 /opt/agent/hermit/bench_worker.py", "python3 /opt/agent/hermit/bench.py try C4"):
            self.assertFalse(gpu_holder.LAUNCH.search(head), head)
        self.assertTrue(gpu_holder.LAUNCH.search("python3 /workspace/bench_kda.py"))
        # Classify GPU activity by actual child processes rather than shell command text that merely mentions GPU tools.
        for head in ("/bin/bash -c source /agent-logs/claude/shell-snapshots/s.sh && eval 'explore work P4 --try x'",
                     "bash -lc python3 -m pytest -x test/registered", "sh -c bash /workspace/bench_c4.sh"):
            self.assertTrue(gpu_holder.shell_command(head), head)
        for head in ("bash /workspace/serve.sh", "python3 -m sglang.launch_server --port 8000", "python3 -m pytest -x"):
            self.assertFalse(gpu_holder.shell_command(head), head)
        # a restored deadline file of before a pause does not override a later TASK_DEADLINE; a moved (later) file does
        saved_logs, gpu_holder.AGENT_LOGS = gpu_holder.AGENT_LOGS, self.logs
        (Path(gpu_holder.AGENT_LOGS) / "task-deadline").write_text("1000\n")
        os.environ["TASK_DEADLINE"] = "2000"
        try:
            self.assertEqual(gpu_holder.deadline(), 2000.0)
            (Path(gpu_holder.AGENT_LOGS) / "task-deadline").write_text("3000\n")
            self.assertEqual(gpu_holder.deadline(), 3000.0)
        finally:
            os.environ.pop("TASK_DEADLINE", None)
            (Path(gpu_holder.AGENT_LOGS) / "task-deadline").unlink()
            gpu_holder.AGENT_LOGS = saved_logs
        # Code-reading commands wrapped in `bash -lc "..."` (as run by Codex) do not count as GPU launches.
        for head in ("git -C /ref/sglang", "/bin/bash -lc rg -n 'def verify' /ref/sglang/python/sglang/srt/speculative",
                     "/bin/bash -lc sed -n 1,80p /agent-logs/codex/skills/serving-measurement/SKILL.md",
                     "/bin/bash -lc cat /workspace/bench/P3-suffix-interp-max.json", "/bin/bash -lc sed -n 1,40p /traffic/agentx-cc-256k-v2/reference.json",
                     "/bin/bash -lc ls /tests/math500", "/bin/bash -lc ls /workspace/.pytest_cache",
                     # NVML counter sampling and file-wait helpers do not count as GPU launches.
                     "python3 /root/.claude/skills/serving-measurement/roofline sample --parent 102",
                     "/bin/bash -c wait-for file /tmp/gpu_clean.marker --max 900"):
            self.assertFalse(gpu_holder.LAUNCH.search(head), head)
        for head in ("python3 /root/.claude/skills/serving-measurement/roofline run M3", "/bin/bash -c wait-for server --max 600"):
            self.assertTrue(gpu_holder.LAUNCH.search(head), head)


if __name__ == "__main__":
    unittest.main()
