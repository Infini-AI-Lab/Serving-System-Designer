#!/usr/bin/env python3
"""Regressions for concurrent main-agent and builder hook events. No GPU or model."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).with_name("hooks.py")


class HookState(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.logs = Path(self.tmp.name)
        spec = importlib.util.spec_from_file_location("hooks_state_test", SOURCE)
        self.hooks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hooks)
        self.hooks.LOGS = self.logs
        self.hooks.STATE = self.logs / "hooks-state.json"

    def test_the_load_note_counts_the_runs_the_design_manager_filed(self):
        # Include runs filed in `explore/memory.json` when checking `commit_facts()` so passing runs remain visible even
        # if temporary `/tmp/traffic/result.json` files were cleared between runs.
        h = self.hooks
        work = self.logs / "workspace"
        (work / "explore").mkdir(parents=True)
        (work / "system.json").write_text(json.dumps({"traffic": {"agentx": {"concurrency": 16}}}))
        h.WORKDIR = work
        with patch.dict("os.environ", {"SE_SCRATCH": str(self.logs / "scratch")}):
            (self.logs / "scratch").mkdir()
            _, lines = h.commit_facts()
            self.assertIn("No run on disk measured 16", " ".join(lines))          # nothing filed yet: the note stands
            (work / "explore" / "memory.json").write_text(json.dumps({"measurements": [
                {"id": "M3", "load": 16, "window_s": 900.0, "gate": 1, "seed": 1, "t": 1.0},
                {"id": "M4", "load": 24, "window_s": 900.0, "gate": 1, "seed": 1, "t": 2.0}]}))
            with patch.object(h, "left_s", return_value=7200.0):
                _, lines = h.commit_facts()
            said = " ".join(lines)
            self.assertNotIn("No run on disk measured", said)
            self.assertNotIn("Nothing on disk has passed a gate yet", said)
            self.assertIn("on seed 1", said)                                      # what is true: one seed only

    def test_builder_does_not_erase_main_state_written_during_its_pre_hook(self):
        h = self.hooks
        h.save({"checkpoints": []})
        updated = {"checkpoints": [], "skills_loaded": {"serving-engagement": 1}, "engagement_asked": True}

        def main_finished_its_hook(command):
            h.save(updated)
            return False

        with patch.object(h, "unreserved_benchmark", side_effect=main_finished_its_hook):
            h.handle_event("pre-tool-use", {"agent_id": "builder", "tool_name": "Bash",
                                             "tool_input": {"command": "printf ok"}})
        self.assertEqual(h.state(), updated)

    def test_one_shell_read_tracks_both_required_skill_pages(self):
        self.assertEqual(self.hooks.loaded_skills("Bash", {"command":
            "cat /agent-logs/codex/skills/serving-engagement/SKILL.md "
            "/agent-logs/codex/skills/serving-specialize/SKILL.md"}),
            ["serving-engagement", "serving-specialize"])
        self.assertEqual(self.hooks.loaded_skills("Skill", {"skill": "serving-engagement"}), ["serving-engagement"])

    def test_codex_child_with_parent_session_id_skips_main_stop_but_keeps_its_own_guards(self):
        wrapper = SOURCE.parent.parent / "_lib/cli/main_only.py"
        receiver = self.logs / "receiver.py"
        receiver.write_text("import sys; print(sys.stdin.read())")
        (self.logs / "main-session-id").write_text("parent")
        import os
        env = {**os.environ, "AGENT_LOGS": str(self.logs)}
        payload = json.dumps({"session_id": "parent", "agent_id": "child", "tool_name": "Bash"})
        for event in ("stop", "session-start", "pre-compact", "post-compact", "pre-tool-use", "post-tool-use", "subagent-stop"):
            result = subprocess.run([sys.executable, str(wrapper), "--subagent-tool-use", str(receiver), event],
                                    input=payload, text=True, capture_output=True, env=env, check=True)
            if event in ("pre-tool-use", "post-tool-use", "subagent-stop"):
                self.assertEqual(json.loads(result.stdout)["agent_id"], "child")
            else:
                self.assertEqual(result.stdout, "", event)

    def test_a_benchmark_pinned_to_an_unused_gpu_goes_through(self):
        """Verify per-GPU reservation checks: when a server occupies GPU 0, a benchmark explicitly pinned to an idle
        GPU 1 (`CUDA_VISIBLE_DEVICES=1`) is allowed."""
        h = self.hooks
        h._GPUS[:] = [2]
        held = {}
        with patch.object(h, "gpu_holders", side_effect=lambda: (dict(held), {"GPU-a": "0", "GPU-b": "1"})):
            held["0"] = "has 120000 MiB in use"
            first = "cd /workspace/bench/moe && CUDA_VISIBLE_DEVICES=1 timeout 600 python3 bench_moe.py --stages tl | tail -40"
            second = ("cd /workspace/bench/moe && (nohup env CUDA_VISIBLE_DEVICES=1 PYTHONUNBUFFERED=1 python3 "
                      "/workspace/bench/moe/bench_moe.py --tag ep2 > logs/ep2.log 2>&1 &); sleep 20; tail -5 logs/ep2.log")
            self.assertFalse(h.unreserved_benchmark(first))
            self.assertFalse(h.unreserved_benchmark(second))
            self.assertFalse(h.unreserved_benchmark("export CUDA_VISIBLE_DEVICES=1; python3 tune_moe.py"))
            self.assertFalse(h.unreserved_benchmark("CUDA_VISIBLE_DEVICES=GPU-b python3 bench_x.py"))
            self.assertFalse(h.unreserved_benchmark("CUDA_VISIBLE_DEVICES=1 ncu -o p python3 x.py"))
            # the GPU the server is on, a pin that names both, and no pin at all stay refused
            self.assertIn("GPU 0 has 120000 MiB", h.unreserved_benchmark("CUDA_VISIBLE_DEVICES=0 python3 bench_moe.py"))
            self.assertIn("GPU 0", h.unreserved_benchmark("CUDA_VISIBLE_DEVICES=1,0 python3 bench_moe.py"))
            self.assertIs(h.unreserved_benchmark("python3 bench_moe.py"), True)
            self.assertIs(h.unreserved_benchmark("CUDA_VISIBLE_DEVICES=1 python3 a_bench.py; python3 b_bench.py"), True)
            # another builder's benchmark on GPU 1 holds it too
            held["1"] = "is used by pid 77, a benchmark `python3 bench_attn.py`"
            self.assertIn("pid 77", h.unreserved_benchmark(first))
        # where the GPUs cannot be read (outside a sandbox), a pinned benchmark is refused as before
        with patch.object(h, "gpu_holders", return_value=None):
            self.assertTrue(h.unreserved_benchmark("CUDA_VISIBLE_DEVICES=1 python3 bench_moe.py"))
        # the refusal says which GPU is held, and how a pinned benchmark goes through
        out = []
        with patch.object(h, "gpu_holders", return_value=({"0": "has 9000 MiB in use"}, {"GPU-a": "0", "GPU-b": "1"})), \
                patch("builtins.print", side_effect=lambda text, **_: out.append(text)):
            h.handle_event("pre-tool-use", {"agent_id": "kda", "tool_name": "Bash",
                                             "tool_input": {"command": "CUDA_VISIBLE_DEVICES=0 python3 bench_moe.py"}})
        reason = json.loads(out[0])["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("pinned to a GPU in use: GPU 0 has 9000 MiB", reason)
        self.assertIn("the GPUs a job uses", reason)

    def test_gpu_holders_reads_each_device(self):
        h = self.hooks
        smi = {"--query-gpu=index,uuid,memory.used": [["0", "GPU-a", "130000"], ["1", "GPU-b", "400"], ["2", "GPU-c", "10"]],
               "--query-compute-apps=gpu_uuid,used_memory": [["GPU-a", "129000"]]}
        jobs = [(41, "2", "benchmark `python3 bench_x.py`"), (42, "", "benchmark `python3 cpu_bench.py`")]
        with patch.object(h, "in_sandbox", return_value=True), \
                patch.object(h, "nvidia_smi_rows", side_effect=lambda q: smi[q]), \
                patch.object(h, "lease_in_force", return_value=None), \
                patch.object(h, "engagement_gpu_jobs", return_value=jobs):
            held, index = h.gpu_holders()
            self.assertEqual(set(held), {"0", "2"})
            self.assertEqual(h.pinned_devices_held("1"), "")
            self.assertIn("pid 41", h.pinned_devices_held("2"))
        # a reserved benchmark window holds every GPU; a traffic run's lease holds only its server's
        for purpose, free in (("benchmark", False), ("traffic", True)):
            with patch.object(h, "in_sandbox", return_value=True), \
                    patch.object(h, "nvidia_smi_rows", side_effect=lambda q: smi[q]), \
                    patch.object(h, "lease_in_force", return_value={"purpose": purpose, "by": "kda"}), \
                    patch.object(h, "engagement_gpu_jobs", return_value=[]):
                self.assertEqual(h.pinned_devices_held("1") == "", free, purpose)
        # a per-GPU window holds only the GPUs it names, and the benchmark it runs is pinned to them
        for named in (["2"], "2", [2]):
            with patch.object(h, "in_sandbox", return_value=True), \
                    patch.object(h, "nvidia_smi_rows", side_effect=lambda q: smi[q]), \
                    patch.object(h, "lease_in_force", return_value={"purpose": "benchmark", "by": "kda", "devices": named}), \
                    patch.object(h, "engagement_gpu_jobs", return_value=[(44, "2", "benchmark `python3 bench_w.py`")]):
                self.assertEqual(h.pinned_devices_held("1"), "", named)
                self.assertIn("reserved by kda", h.pinned_devices_held("2"))
        # an unpinned server or benchmark may use any GPU
        with patch.object(h, "in_sandbox", return_value=True), \
                patch.object(h, "nvidia_smi_rows", side_effect=lambda q: smi[q]), \
                patch.object(h, "lease_in_force", return_value=None), \
                patch.object(h, "engagement_gpu_jobs", return_value=[(43, None, "server `python3 -m sglang.launch_server`")]):
            self.assertIn("pid 43", h.pinned_devices_held("1"))
        with patch.object(h, "in_sandbox", return_value=False):
            self.assertIsNone(h.gpu_holders())
        # the process table: a running benchmark and the GPUs it is pinned to, from its start (before nvidia-smi shows it)
        script = self.logs / "bench_fake.py"
        script.write_text("import time; time.sleep(30)\n")
        procs = [subprocess.Popen([sys.executable, "-u", str(script)], env={**os.environ, "CUDA_VISIBLE_DEVICES": pin})
                 for pin in ("1", "")]
        try:
            deadline = time.time() + 10
            mine = []
            while time.time() < deadline and len(mine) < 1:
                mine = [j for j in h.engagement_gpu_jobs() if j[0] in {p.pid for p in procs}]
            self.assertEqual([(pid, devices) for pid, devices, _ in mine], [(procs[0].pid, "1")])
        finally:
            for p in procs:
                p.kill()
                p.wait()

    def test_a_live_per_gpu_window_holds_its_gpus(self):
        """explore keeps per-GPU windows in memory.json's gpu_windows, apart from the machine-wide lease: a benchmark pinned
        to a window's GPU is refused, one pinned to another goes through, and a window whose process is gone holds nothing."""
        h = self.hooks
        stat = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()[19]
        work = Path(tempfile.mkdtemp())
        self.addCleanup(setattr, h, "WORKDIR", h.WORKDIR)
        h.WORKDIR = work
        store = work / "explore"
        store.mkdir(parents=True, exist_ok=True)
        windows = [{"purpose": "benchmark", "by": "kda", "pid": os.getpid(), "generation": stat, "devices": ["1"]},
                   {"purpose": "benchmark", "by": "gone", "pid": os.getpid(), "generation": "0", "devices": ["2"]}]
        (store / "memory.json").write_text(json.dumps({"gpu_windows": windows}))
        self.assertEqual([w["by"] for w in h.windows_in_force()], ["kda"])
        smi = {"--query-gpu=index,uuid,memory.used": [["0", "GPU-a", "10"], ["1", "GPU-b", "10"], ["2", "GPU-c", "10"]],
               "--query-compute-apps=gpu_uuid,used_memory": []}
        with patch.object(h, "in_sandbox", return_value=True), \
                patch.object(h, "nvidia_smi_rows", side_effect=lambda q: smi[q]), \
                patch.object(h, "lease_in_force", return_value=None), \
                patch.object(h, "engagement_gpu_jobs", return_value=[]):
            self.assertIn("reserved by kda", h.pinned_devices_held("1"))
            self.assertEqual(h.pinned_devices_held("0"), "")
            self.assertEqual(h.pinned_devices_held("2"), "")

    def test_reading_files_and_static_gpu_facts_is_not_a_poll(self):
        """Verify that reading cgroup `memory.stat`, static `nvidia-smi topo -p2p`, or test source files counts as
        investigation rather than idle status polling, while pure job-log polling still counts."""
        h = self.hooks
        work = [
            'cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max; grep -E "^(anon|file) " /sys/fs/cgroup/memory.stat; '
            'ps -eo pid,rss,cmd --sort=-rss | head -6 | cut -c1-150',
            'nvidia-smi topo -p2p r 2>&1 | head -8; nvidia-smi topo -p2p n 2>&1 | head -6; '
            'grep -n "custom all\\|NCCL" /tmp/server.log | cut -c1-240 | head -12',
            'sed -n 1,60p /tests/math500/math500.py | cut -c1-180; grep -n "environ" /tests/math500/math500.py | head -20; '
            'cat /workspace/runs/echo_cap1.log 2>/dev/null | tail -5',
            'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; nvidia-smi',
        ]
        polls = [
            'sleep 30; tail -5 /tmp/server.log; nvidia-smi --query-gpu=memory.used --format=csv,noheader',
            'cd /workspace && sleep 4; date -u; ps -eo etimes,args | grep replay.py | cut -c1-25',
            'tail -3 /tmp/compile.log | cut -c1-100; date -u; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader',
            'grep -c "Prefill batch" /tmp/server.log; nvidia-smi',
            'cat /workspace/runs/M5/run.stages; date',
        ]
        for command in work:
            self.assertFalse(h.status_only("Bash", {"command": command}) or h.watch_poll("Bash", {"command": command}), command)
        for command in polls:
            self.assertTrue(h.status_only("Bash", {"command": command}) or h.watch_poll("Bash", {"command": command}), command)

    def test_concurrent_main_hooks_keep_all_updates(self):
        self.hooks.save({"events": 0})
        code = """
import importlib.util, json, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location('h', sys.argv[1])
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
h.LOGS = Path(sys.argv[2])
h.STATE = h.LOGS / 'hooks-state.json'
def event(mode, payload):
    state = h.state()
    time.sleep(0.05)
    state['events'] += 1
    h.save(state)
h.handle_event = event
sys.argv = ['hooks.py', 'post-tool-use']
h.main()
"""
        workers = [subprocess.Popen([sys.executable, "-c", code, str(SOURCE), str(self.logs)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                   for _ in range(6)]
        for worker in workers:
            worker.stdin.write(b"{}")
            worker.stdin.close()
            worker.stdin = None
        for worker in workers:
            _, err = worker.communicate(timeout=20)
            self.assertEqual(worker.returncode, 0, err.decode())
        self.assertEqual(self.hooks.state()["events"], len(workers))


class EvolveDefects1128(unittest.TestCase):
    """Tests for hook classification of diagnostic reads vs. status polls, stall detection, finish-phase notifications,
    and subagent liveness tracking."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.logs = Path(self.tmp.name)
        spec = importlib.util.spec_from_file_location("hooks_defects_test", SOURCE)
        self.hooks = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hooks)
        self.hooks.LOGS = self.logs
        self.hooks.STATE = self.logs / "hooks-state.json"

    def test_e4_reading_a_fresh_failure_or_starting_something_is_work(self):
        h, st = self.hooks, {}
        log = self.logs / "d1_server.log"
        log.write_text("loading weights\n")
        grep = f'cd /workspace; grep -E "Traceback|Error|ARMED" {log} | head -10; tail -c 300 {log}; date -u'
        self.assertFalse(h.reads_fresh_failure(st, grep), "a boot log with no failure is a look")
        log.write_text("loading\nTraceback (most recent call last):\n  File \"x.py\", line 3\nRuntimeError: CUDA error\n")
        self.assertTrue(h.reads_fresh_failure(st, grep), "a server's first crash, read, counted as waiting")
        self.assertFalse(h.reads_fresh_failure(st, grep), "the same crash read again is a look")
        self.assertTrue(h.reads_fresh_failure(st, f'grep -n "Traceback" -A22 {log} | sed -n 1,40p'), "a traceback's context")
        for c in ('cd /workspace; rm -f /tmp/server.pid; /workspace/bench/launch.sh d1 "X=1" ""; sleep 20; cat runs/d1.log',
                  'explore file M9 P7 --why "x" --refs M9; sleep 8; nvidia-smi --query-gpu=index,memory.used --format=csv',
                  'nohup setsid bash /workspace/bench/after_boot.sh pp2a P7 16 7 > /dev/null 2>&1 < /dev/null & sleep 20; cat x.log'):
            self.assertFalse(h.only_waits("Bash", {"command": c}), c)
        self.assertTrue(h.only_waits("Bash", {"command": "sleep 20; nvidia-smi --query-gpu=index,memory.used --format=csv; date -u"}))

    def test_e4_a_look_that_is_not_plain_polling_is_told_not_held(self):
        h = self.hooks
        h.save({"start": time.time() - 3600, "checkpoints": []})
        looks = ['tail -2 /workspace/runs/a.log', 'tail -3 /workspace/runs/b.log', 'date -u; nvidia-smi --query-gpu=memory.used --format=csv']
        out = []
        with patch.object(h, "explore", return_value="P6's patch is delivered: integrate it"), \
                patch.object(h, "memory_refusal", return_value=None), patch.object(h, "left_s", return_value=4 * 3600), \
                patch.object(h, "wait_moved", return_value=None), patch.object(h, "unreserved_benchmark", return_value=False):
            for c in looks:
                with patch("sys.stdout", new=__import__("io").StringIO()) as o:
                    h.handle_event("pre-tool-use", {"tool_name": "Bash", "tool_input": {"command": c}})
                out.append(o.getvalue())
            self.assertFalse(any('"deny"' in x for x in out), out)
            self.assertIn("only looked", h.state().get("note_pending", ""))
            with patch("sys.stdout", new=__import__("io").StringIO()) as o:     # the same look again, at once: polling
                h.handle_event("pre-tool-use", {"tool_name": "Bash", "tool_input": {"command": looks[-1]}})
            self.assertIn('"deny"', o.getvalue())

    def test_l6_the_stall_note_fires_only_when_nothing_moves(self):
        h = self.hooks
        now = time.time()
        st = {"start": now - 7200, "last_work_t": now - 3000}
        with patch.object(h, "gpus_idle", return_value=True), patch.object(h, "finish_at", return_value=now + 7200), \
                patch.object(h, "explore", return_value="Next: run P6's delivered patch (`explore work P6`)"), \
                patch.object(h, "subagents_writing", return_value=False):
            note = h.stall_note(st, 4 * 3600)
            self.assertIn("nothing has moved for 50m", note)
            self.assertIn("run P6's delivered patch", note)
            self.assertEqual(h.stall_note(st, 4 * 3600), "", "said again at once")
            self.assertEqual(h.stall_note({"start": now - 7200, "last_work_t": now - 60}, 4 * 3600), "", "work a minute ago")
            with patch.object(h, "subagents_writing", return_value=True):
                self.assertEqual(h.stall_note({"start": now - 7200, "last_work_t": now - 3000}, 4 * 3600), "", "a builder working")
            with patch.object(h, "gpus_idle", return_value=False):
                self.assertEqual(h.stall_note({"start": now - 7200, "last_work_t": now - 3000}, 4 * 3600), "", "a run on the GPU")
            with patch.object(h, "finish_at", return_value=now - 60):
                self.assertEqual(h.stall_note({"start": now - 7200, "last_work_t": now - 3000}, 4 * 3600), "", "in the finish phase")

    def test_e6_the_finish_phase_opening_is_said_once(self):
        h = self.hooks
        now = time.time()
        st = {}
        with patch.object(h, "finish_at", return_value=now + 600):
            self.assertEqual(h.finish_open_note(st), "")
        st["finish_checked"] = 0
        with patch.object(h, "finish_at", return_value=now - 5), patch.object(h, "deadline", return_value=now + 2700):
            self.assertIn("The finish phase is open", h.finish_open_note(st))
            st["finish_checked"] = 0
            self.assertEqual(h.finish_open_note(st), "")

    def test_l5_a_background_subagent_and_a_message_are_recorded(self):
        h = self.hooks
        args = {"subagent_type": "kda", "description": "kda: faster W4A16 prefill MoE kernel", "prompt": "MODE: integrate",
                "run_in_background": True}
        response = {"content": [{"type": "text", "text": "Async agent launched successfully. agentId: a7887ce54535d0c6a (internal ID)"}]}
        self.assertEqual(h.subagent_started("Agent", args, response)[:3], ("a7887ce54535d0c6a", "kda", "kda: faster W4A16 prefill MoE kernel"))
        self.assertIsNone(h.subagent_started("Agent", args, {"content": "the answer"}), "a foreground call was kept")
        self.assertEqual(h.message_sent("SendMessage", {"to": "a7887ce54535d0c6a", "message": "second task"}),
                         ("a7887ce54535d0c6a", "second task"))
        calls = []
        with patch.object(h, "explore", side_effect=lambda *a, **k: calls.append(a) or ""):
            h.save({"last_tool_t": time.time() - 9000, "checkpoints": []})
            with patch("sys.stdout", new=__import__("io").StringIO()):
                h.handle_event("session-start", {"source": "resume"})
                h.handle_event("session-start", {"source": "compact"})
        self.assertEqual([a for a in calls if a[:2] == ("subagent", "restart")], [("subagent", "restart", "--why", "a session resume")])


if __name__ == "__main__":
    unittest.main()
