#!/usr/bin/env python3
"""Exercise the runner's sandbox lifecycle on the host: no backend, no GPU, seconds.

A leaked sandbox is the expensive failure mode here. It holds its GPU until Modal's own timeout -- budget
plus acceptance plus 30 minutes, about thirteen hours for a 12-hour task -- while the stop looks like it
worked, so nothing surfaces the leak until the bill does. These assertions are the cheap version.

    python3 runner/selftest.py
"""
import contextlib
import io
import os
import shutil
import tarfile
import tempfile
import types
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run as R  # noqa: E402
from run import Activity  # noqa: E402

FAILED = []


class StubExecSandbox:
    """A sandbox whose exec() hands back a fixed blob, so Activity.poll can be driven without a backend."""

    id = "sb-stub"

    def __init__(self, payload):
        self.payload = payload

    def exec(self, *a, **k):
        payload = self.payload
        self.payload = b""                       # a second poll sees no new bytes, as a real tail would
        return R.B.ExecResult(0, payload, b"")


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def check_sync_replaces_hardlinks():
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w:gz") as archive:
        source = tarfile.TarInfo("workspace/original")
        source.size = 3
        archive.addfile(source, io.BytesIO(b"new"))
        link = tarfile.TarInfo("workspace/copied")
        link.type = tarfile.LNKTYPE
        link.linkname = source.name
        archive.addfile(link)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        R.sync(StubExecSandbox(payload.getvalue()), root, ["/workspace"])
        # The link already exists when the runner syncs this workspace again.
        R.sync(StubExecSandbox(payload.getvalue()), root, ["/workspace"])
        check("a second sync extracts a hard link over an existing path",
              (root / "files/workspace/copied").read_bytes() == b"new")
        check("a hard-link entry lands as a copy, not a shared inode",
              os.stat(root / "files/workspace/copied").st_ino != os.stat(root / "files/workspace/original").st_ino)


def check_sync_never_writes_through_a_shared_inode():
    # Ensure hard-linked host paths do not share an inode across syncs (tarfile opens regular files "wb" in place,
    # which would otherwise overwrite one path's bytes when updating another).
    def tar_of(files):
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as archive:
            for name, data in files.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
        return payload.getvalue()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        R.sync(StubExecSandbox(tar_of({"workspace/memory.json": b"{}", "workspace/shim.h": b"#include"})), root, ["/workspace"])
        mem, shim, gone = root / "files/workspace/memory.json", root / "files/workspace/shim.h", root / "files/workspace/gone.log"
        os.link(mem, gone)                           # a link an earlier sync left, to a path the sandbox no longer has
        shim.unlink()
        os.link(mem, shim)
        R.sync(StubExecSandbox(tar_of({"workspace/memory.json": b'{"runs": 2}', "workspace/shim.h": b"#include <x>"})), root,
               ["/workspace"])
        check("a sync writes each path's own bytes through a shared inode",
              (mem.read_bytes(), shim.read_bytes()) == (b'{"runs": 2}', b"#include <x>"), f"{mem.read_bytes()!r} {shim.read_bytes()!r}")
        check("a path the sandbox no longer has keeps its bytes", gone.read_bytes() == b"{}", repr(gone.read_bytes()))
        check("no synced path shares an inode afterwards", all(os.stat(x).st_nlink == 1 for x in (mem, shim)))


class StubSandbox:
    id = "sb-stub"
    meta = {}

    def __init__(self, terminated):
        self._terminated = terminated

    def terminate(self):
        self._terminated.append(self.id)


class StubBackend:
    """Any backend: create() hands back a sandbox and records nothing else. The lifecycle under test is the
    runner's, and it must hold whichever backend is underneath."""
    name = "stub"

    def __init__(self, terminated):
        self.terminated = terminated

    def create(self, *a, **k):
        return StubSandbox(self.terminated)


class StubEnv:
    sandbox = {"gpu_type": "L4", "gpus": 1, "cpu": 1, "memory_mb": 1024}


@contextlib.contextmanager
def stub_backend(terminated):
    """Yield a stub backend; the caller sets R.sh to whatever it is testing, and it is restored after."""
    real_sh = R.sh
    try:
        yield StubBackend(terminated)
    finally:
        R.sh = real_sh


def create_sandbox_interrupted(exc):
    """create_sandbox with the GPU wait raising. Returns the list of sandboxes that got terminated."""
    terminated = []
    with stub_backend(terminated) as backend:
        def boom(*a, **k):
            raise exc("cancelled during the GPU wait")
        R.sh = boom
        try:
            R.create_sandbox(StubEnv(), None, 60, backend=backend)
        except BaseException:  # noqa: BLE001  the raise is the expected outcome; we are asserting the cleanup
            pass
    return terminated


class KeptSandbox:
    """A sandbox whose stop keeps its filesystem (or cannot), for keep_lost_sandbox and finish_run."""

    def __init__(self, keeps):
        self.keeps, self.terminated, self.id = keeps, False, "stub"

    def stop_keeping_filesystem(self):
        if isinstance(self.keeps, Exception):
            raise self.keeps
        return self.keeps

    def exec(self, *a, **k):
        return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    def terminate(self):
        self.terminated = True


def lost_sandbox_kept(keeps):
    """(record flag, terminated) after the first run's loss path: keep_lost_sandbox, then finish_run."""
    sb, record = KeptSandbox(keeps), {"run_id": "stub", "phase": "interrupted"}
    env = types.SimpleNamespace(artifacts=[], task_interface=lambda: {})
    with tempfile.TemporaryDirectory() as d:
        R.keep_lost_sandbox(sb, record)
        R.finish_run(sb, env, record, Path(d))
    return bool(record.get("sandbox_kept_stopped")), sb.terminated


def check_loops_alive():
    """run.json's `loops_alive`, from the host's copy of the outer loop's records; and the pauses the sandbox is given."""
    import json
    import time
    with tempfile.TemporaryDirectory() as tmp:
        logs = Path(tmp) / "files" / R.AGENT_LOGS.lstrip("/")
        hermit = logs / "hermit"
        logs.mkdir(parents=True)
        check("a run without the outer loop's records has no stream liveness", "stream_heartbeat_age_s" not in (R.loops_alive(tmp) or {}))
        hermit.mkdir()
        now = time.time()
        (hermit / "heartbeat.json").write_text(json.dumps({"t": now - 30, "what": "trigger"}))
        (hermit / "watch.json").write_text(json.dumps({"t": now - 10, "restarts": [{"t": now - 600, "causes": ["its trigger is gone"]}], "ticks": 2}))
        (hermit / "stream.json").write_text(json.dumps({"attempts": 64, "degraded": {"why": "64 attempts tried in this window"}}))
        (hermit / "builders.json").write_text(json.dumps([{"status": "ended", "limited": True, "retried_by": "designer-9"}, {"status": "building"}]))
        (hermit / "revivals.jsonl").write_text(json.dumps({"name": "stream-2"}) + "\n")
        got = R.loops_alive(tmp, now=now)
        check("loops_alive shows the stream's heartbeat, restarts, hold and retried sessions",
              got["stream_heartbeat_age_s"] == 30 and got["stream_restarts"] == 1 and got["stream_revivals"] == 1 and got["stream_watch_ticks"] == 2
              and got["stream_degraded"].startswith("64 attempts") and (got["sessions_refused"], got["sessions_retried"], got["sessions_working"]) == (1, 1, 1),
              str(got))
    text = R.pauses_text({"pauses": [{"from": 200.0, "to": 300.0, "for": "usage"}, {"from": 50.0, "to": 60.0}, {"from": 400.0}]})
    check("the sandbox is given every pause that ended, oldest first",
          [(r["from"], r["to"]) for r in json.loads(text)] == [(50.0, 60.0), (200.0, 300.0)], text)


def main():
    check_loops_alive()
    check_sync_replaces_hardlinks()
    check_sync_never_writes_through_a_shared_inode()
    # The window that matters: create_sandbox blocks on the GPU wait BEFORE it returns, and that wait has
    # taken 13 minutes. Until it returns, the caller has no `sb` to put in a `finally` -- so if the interrupt
    # escapes create_sandbox, nothing anywhere owns that sandbox and it keeps its GPU. A human cancelling a
    # slow queue is the common case, which is precisely when this window is open.
    for exc in (KeyboardInterrupt, RuntimeError):
        check(f"{exc.__name__} during the GPU wait terminates the sandbox",
              "sb-stub" in create_sandbox_interrupted(exc))

    # ...and the success path must hand the sandbox back alive, or every run dies at startup.
    terminated = []
    with stub_backend(terminated) as backend:
        R.sh = lambda *a, **k: (0, "GPU 0: NVIDIA L4")
        sb = R.create_sandbox(StubEnv(), None, 60, backend=backend)
    check("a lost sandbox that is only stopped is kept for the resume, not removed", lost_sandbox_kept(True) == (True, False))
    check("...one that is gone, or cannot answer, is terminated as before",
          lost_sandbox_kept(False) == (False, True) and lost_sandbox_kept(RuntimeError("no daemon")) == (False, True))
    check("the success path returns the sandbox and does not terminate it", sb is not None and not terminated,
          f"sb={sb} terminated={terminated}")

    # The failed-to-start check asks "did the agent do anything", and activity.log is not a clean answer: the
    # harness writes its own lifecycle notices there too. The line below is the real one from the kimi-k3 run
    # that died on a Fireworks 429 -- it moved the byte offset, so "the agent did nothing" read as false, the
    # run was graded, and an infrastructure failure entered the results as a legitimate reward of 0.0.
    real_preflight_failure = (
        b'harness: agent could not start: 429 from https://api.fireworks.ai/inference/v1/messages: '
        b'{"error":{"type":"invalid_request_error","message":"rate limit exceeded, please try again later"}}\n')
    for label, payload, want_agent_lines in (
            ("a harness notice is not agent activity", real_preflight_failure, 0),
            ("an agent line is agent activity", b"tool Bash: nvidia-smi\nagent: looking at the KV pool\n", 2),
            ("a harness notice mixed with agent lines counts only the agent lines",
             real_preflight_failure + b"tool Bash: ls\n", 1)):
        a = Activity(StubExecSandbox(payload), "/agent-logs/activity.log")
        a.poll()
        check(f"{label} (agent_lines={a.agent_lines})", a.agent_lines == want_agent_lines,
              f"expected {want_agent_lines}, got {a.agent_lines}")
        if want_agent_lines == 0:
            check("...but the byte offset still advances (it is where to resume reading)", a.offset == len(payload),
                  f"offset={a.offset} len={len(payload)}")

    # SIGTERM must unwind rather than end the process outright, or the `finally` that terminates the sandbox
    # never runs. SIGINT was always fine, which is why this hid for so long: every manual test used Ctrl-C.
    import signal
    try:
        raised = None
        R.unwind_on_signal(signal.SIGTERM, None)
    except BaseException as e:  # noqa: BLE001
        raised = e
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    check("unwind_on_signal raises KeyboardInterrupt (a BaseException `except Exception` cannot swallow)",
          isinstance(raised, KeyboardInterrupt), repr(raised))

    # A rebuild from the host's sync: the synced transcript holds the commands whose effects the synced files already
    # carry. A resume after a host reboot replayed all 1,191 of them from byte 0 -- every `explore` write twice, and
    # 15-minute wait loops one after another -- while the run's clock ran. Only what came after the sync replays.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        logs = run_dir / "files" / R.AGENT_LOGS.lstrip("/")
        logs.mkdir(parents=True)
        lines = [b'{"type":"assistant","message":{"content":[{"type":"tool_use","name":"Bash",'
                 b'"input":{"command":"explore idea \\"x\\""}}]}}\n'] * 3
        (logs / "transcript.jsonl").write_bytes(b"".join(lines))
        R.sh = lambda *a, **k: (1, "")                 # no in-sandbox checkpoint: the host's sync is the source
        R.put_files = lambda sb, files: None

        class Env:
            artifacts = ["/workspace"]
        source, _ = R.restore_checkpoint(None, Env(), run_dir, "run-x")
        since = R.replay_mod.commands_since(logs / "transcript.jsonl", R.restore_checkpoint.replay_from)
        check("a rebuild from the host's sync replays nothing the synced transcript holds",
              since == [] and R.restore_checkpoint.from_host_sync, f"source={source} replays={since}")
    note = R.replay_mod.resume_note([], [], 7, from_sync=True)
    check("...and tells the agent what did not come back", "is gone" in note and "setup.sh" in note, note)
    note = R.replay_mod.resume_note([], [], 7, from_sync=True, base_age_min=340)
    check("...and names an old snapshot as the base, not the task image",
          "snapshot of your machine taken about 340 minutes ago" in note and "task image" not in note, note)
    check("a container started in place is described as unchanged",
          "every file is where you left it" in R.replay_mod.resume_note([], [], 0, in_place=True))

    # A snapshot older than the last engine save (snapshots off): the engine must come back as the save has it. The
    # tree already holds the snapshot's older diff, so the save goes on from the commit; one that will not apply
    # must leave the snapshot's diff, never a bare commit.
    import subprocess
    with tempfile.TemporaryDirectory() as tmp:
        repo, keep = Path(tmp) / "engine", Path(tmp) / "logs" / "engine-final"
        repo.mkdir()
        keep.mkdir(parents=True)

        def git(*a):
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout
        git("init", "-q")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
        (repo / "a.py").write_text("one\n")
        git("add", "a.py")
        git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "a")
        head = git("rev-parse", "HEAD").strip()
        (repo / "a.py").write_text("three\n")              # the engine as the last save saw it
        (repo / "b.py").write_text("new\n")
        git("add", "b.py")
        (keep / "tracked.patch").write_text(git("diff", "HEAD"))
        (keep / "status.txt").write_text(head + "\n")
        (repo / "built.so").write_text("kernel\n")         # untracked: must survive the reset

        def snapshot_state():
            git("reset", "-q", "--hard", "HEAD")
            (repo / "a.py").write_text("two\n")             # the snapshot's older diff
        saved_logs, saved_sh = R.AGENT_LOGS, R.sh
        R.AGENT_LOGS = str(keep.parent)
        R.sh = lambda sb, cmd, timeout=None: (lambda p: (p.returncode, p.stdout + p.stderr))(
            subprocess.run(["bash", "-c", cmd], capture_output=True, text=True))

        class EngineEnv:
            def task_interface(self):
                return {"TASK_ENGINE": str(repo)}
        try:
            snapshot_state()
            got = R.restore_engine(None, EngineEnv(), over_snapshot=True)
            check("an engine save newer than the snapshot replaces the snapshot's diff",
                  got == "restored" and (repo / "a.py").read_text() == "three\n" and (repo / "b.py").exists()
                  and (repo / "built.so").exists(), f"{got}; a.py={(repo / 'a.py').read_text()!r}")
            snapshot_state()
            (keep / "tracked.patch").write_text("not a patch\n")
            got = R.restore_engine(None, EngineEnv(), over_snapshot=True)
            check("...and a save that will not apply leaves the snapshot's diff in place",
                  got.startswith("not restored") and (repo / "a.py").read_text() == "two\n", got)
            snapshot_state()
            (keep / "status.txt").write_text("0" * 40 + "\n")
            got = R.restore_engine(None, EngineEnv(), over_snapshot=True)
            check("...as does a save taken against another commit",
                  got.startswith("not restored") and (repo / "a.py").read_text() == "two\n", got)
        finally:
            R.AGENT_LOGS, R.sh = saved_logs, saved_sh

    # A grading that shares its GPU with another job is withheld, not scored; one that waits for the job to leave is not.
    import json as _json
    import time as _time

    class GradedSB:
        def __init__(self, seen):
            self.seen = list(seen)

        def foreign_gpu_use(self):
            return self.seen.pop(0) if len(self.seen) > 1 else self.seen[0]

    def grade(seen):
        saved = R.sh, R.put_files, _time.sleep, R.GRADE_CLEAN_WAIT_S
        R.put_files, _time.sleep, R.GRADE_CLEAN_WAIT_S = (lambda sb, f: None), (lambda s: None), 3600
        R.sh = lambda sb, cmd, timeout=None: (1, "") if cmd.startswith("kill -0") else \
            (0, _json.dumps({"reward": 0.7})) if cmd.startswith("cat /r") else (0, "")
        try:
            return R.run_acceptance(GradedSB(seen), {"upload": {}, "command": ["grade"], "timeout_s": 120, "result": "/r"})
        finally:
            R.sh, R.put_files, _time.sleep, R.GRADE_CLEAN_WAIT_S = saved
    clean = grade([[]])
    check("a grading on a clean GPU keeps its reward", clean.get("reward") == 0.7 and "gpu_contention" not in clean, str(clean))
    waited = grade([["pid 9 (44000 MiB): job"], ["pid 9 (44000 MiB): job"], [], []])
    check("...one that waits for another job to leave first is clean too", waited.get("reward") == 0.7, str(waited))
    shared = grade([[], ["pid 9 (44000 MiB): job"]])
    check("...one shared with another job mid-way is withheld, with the process and when it was seen",
          shared.get("reward") is None and shared.get("reward_if_valid") == 0.7
          and shared["gpu_contention"]["during"][0]["process"].startswith("pid 9"), str(shared))

    # Reopening a run the agent finished early: the finish marker and the grading's outputs leave the files a rebuild
    # restores, the first grading is kept but is no longer the result, and the harness is told it was reopened.
    import tempfile as _tf
    import shutil as _sh
    rd = Path(_tf.mkdtemp()) / "r1"
    for sub in ("files/engagement/acceptance", "files/engagement/final", "files/workspace"):
        (rd / sub).mkdir(parents=True)
    (rd / "files/engagement/finish.json").write_text("{}")
    (rd / "files/engagement/acceptance/result.json").write_text("{}")
    (rd / "files/engagement/instruction.md").write_text("brief")
    now = _time.time()
    (rd / "run.json").write_text(_json.dumps({"run_id": "r1", "phase": "done", "deadline": now + 6 * 3600,
                                              "acceptance": {"reward": 26.5}, "stop_reason": "harness exited"}))
    rec = R.reopen(rd, "because", now=now)
    eng = rd / "files/engagement"
    check("reopen sets the finish marker and the grading outputs aside, out of what a rebuild restores",
          not (eng / "finish.json").exists() and not (eng / "acceptance").exists() and not (eng / "final").exists()
          and (eng / "instruction.md").exists(), str(sorted(p.name for p in eng.iterdir())))
    check("...keeps the first grading, no longer as the run's result",
          "acceptance" not in rec and rec["reopened"][0]["first_finish"]["acceptance"]["reward"] == 26.5
          and rec["phase"] == "interrupted" and rec["reopen_pending"] == "because", str(rec))
    calls = []
    saved_sh, saved_put = R.sh, R.put_files
    R.sh, R.put_files = (lambda sb, cmd, timeout=None: calls.append(cmd) or (0, "")), (lambda sb, f: None)
    try:
        class _Env:
            def task_files(self, *a):
                return {}

            def task_interface(self):
                return {}
        R.start_harness(None, _Env(), {**rec, "agent_config": {}, "started_at": now}, rd, now + 60, resumed=True)
    finally:
        R.sh, R.put_files = saved_sh, saved_put
    launch = next((c for c in reversed(calls) if "gpu_holder" not in c), "")      # the GPU holder starts after the harness
    check("...and the harness is told it was reopened, and why", "TASK_REOPENED=1" in launch
          and "TASK_REOPEN_REASON=because" in launch, launch[:300])
    _sh.rmtree(rd.parent)

    # A CLI's pins are its driver's defaults (agents/_lib/cli/<harness>/driver.json), under the harness's own [config] and
    # --set, with the flat names a recorded run.json keeps; an agent with no method.json gets none of them.
    _, _, cfg = R.harness_config("s800-old", ["harness=deepseek"])
    drv = __import__("json").loads((R.REPO / "agents/_lib/cli/deepseek/driver.json").read_text())["config"]
    check("a method's AGENT_CONFIG carries its CLI's pins, as harness.toml did", all(cfg.get(k) == v for k, v in drv.items())
          and cfg["harness"] == "deepseek", str({k: cfg.get(k) for k in drv}))
    _, _, cfg = R.harness_config("s800-old", ["harness=deepseek", "dsh_version=9.9.9", "web_search_max=0"])
    check("...and --set overrides a pin under its old name", cfg["dsh_version"] == "9.9.9" and cfg["web_search_max"] == 0)
    with tempfile.TemporaryDirectory(dir=R.REPO / "agents", prefix="_selftest-") as own:   # no arm overrides a driver pin
        # (agents/check_parity.py); a made-up one does. Inside agents/, where the drivers are found beside it.
        Path(own, "harness.toml").write_text('name = "own"\n[config]\nharness = "deepseek"\nweb_search_max = 0\n')
        shutil.copy(R.REPO / "agents/vanilla/method.json", Path(own, "method.json"))
        _, _, cfg = R.harness_config(own, [])
    check("...and a harness's own [config] wins over its driver (web_search_max = 0)", cfg["web_search_max"] == 0
          and cfg["dsh_version"] == drv["dsh_version"])
    _, _, cfg = R.harness_config("s800-ssd", [])
    check("...and a harness standing on a method gets the default CLI's pins", cfg.get("version") and cfg["harness"] == "claude-code")
    _, _, cfg = R.harness_config("claude-code", [])
    check("...and an agent without a method.json gets none", "dsh_version" not in cfg and "codex_version" not in cfg)

    # A sandbox failing to respond (e.g., when a full host /tmp breaks `docker exec`) is not a harness exit.
    # Nothing is judged while the sandbox is unreachable; a prolonged outage pauses the run with its clock stopped
    # where the outage began.
    class OutageSB:
        def foreign_gpu_use(self):
            return []

    def drive_with(probes, outage_pause_s=3600, clock=None, restart_disk_full=False):
        """drive() with sh answering from `probes` (code, text); returns (stop_reason or 'paused', record)."""
        answers = list(probes)
        saved = (R.sh, R.put_files, R.guard, _t.sleep, _t.time, R.OUTAGE_PAUSE_S, R.harness_died, R.stop_harness,
                 R.HARNESS_STARTUP_S)
        now = [clock or 1000.0]

        class Env:
            artifacts = []

        def fake_sh(sb, cmd, timeout=None):
            if cmd.startswith("kill -0 $(cat"):
                return answers.pop(0) if answers else (0, "")
            return (0, "")
        def send_files(sb, files):
            if restart_disk_full:
                raise RuntimeError("upload failed: No space left on device")

        R.sh, R.put_files, R.guard = fake_sh, send_files, (lambda sb, fn, *a, **k: None)
        R.harness_died, R.stop_harness = (lambda *a: restart_disk_full), (lambda sb: None)
        _t.sleep = lambda s: now.__setitem__(0, now[0] + s)
        _t.time = lambda: now[0]
        R.OUTAGE_PAUSE_S, R.HARNESS_STARTUP_S = outage_pause_s, 0
        record = {"run_id": "r", "deadline": now[0] + 10 * 3600}
        with tempfile.TemporaryDirectory() as tmp:
            try:
                R.drive(OutageSB(), Env(), record, Path(tmp), record["deadline"], None)
                return record.get("stop_reason"), record
            except R.PauseRequested:
                return "paused", record
            finally:
                (R.sh, R.put_files, R.guard, _t.sleep, _t.time, R.OUTAGE_PAUSE_S, R.harness_died, R.stop_harness,
                 R.HARNESS_STARTUP_S) = saved
    import time as _t
    reason, rec = drive_with([(126, ""), (126, ""), (0, "alive\n"), (0, "")])
    check("a probe the sandbox does not answer is not the harness exiting; a real exit after it still ends the run",
          reason == "harness exited" and rec["agent_stopped_at"] >= 1000 + 4 * 20, str(rec))
    reason, rec = drive_with([(126, "")] * 100, outage_pause_s=300)
    check("...and an outage that lasts pauses the run, its clock stopped where the outage began",
          reason == "paused" and rec["paused_for"] == "fault" and rec["fault_from"] == 1020.0, str(rec))
    reason, rec = drive_with([(0, "alive\n")] * 3 + [(0, "")])
    check("...while an answered probe without the harness still ends it as before", reason == "harness exited", str(rec))
    reason, rec = drive_with([(0, "")], restart_disk_full=True)
    check("a disk-full error writing the restart note pauses the run", reason == "paused" and rec["paused_for"] == "disk", str(rec))

    # Another job's process on the run's GPU: the agent is told what it is, once when it comes and once when it leaves.
    notes, saved_put = [], R.put_files
    R.put_files = lambda sb, files: notes.append(next(iter(files.values())))
    try:
        rec, shared = {}, []
        shared = R.note_foreign_gpu(None, rec, ["pid 9 (129250 MiB): VLLM::Worker"], shared, now=72420)
        shared = R.note_foreign_gpu(None, rec, ["pid 9 (129250 MiB): VLLM::Worker"], shared, now=72480)
        shared = R.note_foreign_gpu(None, rec, [], shared, now=73320)
    finally:
        R.put_files = saved_put
    check("another job on the run's GPU is named to the agent as not its own, and its leaving too",
          len(notes) == 2 and "not a process of yours" in notes[0] and "VLLM::Worker" in notes[0]
          and "yours alone again" in notes[1] and "from 20:07 UTC" in notes[1], str(notes))
    check("...and the episode is recorded with when it came and left",
          rec["gpu_shared"] == [{"from": 72420, "processes": ["pid 9 (129250 MiB): VLLM::Worker"], "to": 73320}], str(rec))

    # A run a fault ended (not the agent): reopen --fault keeps the time it had when stopped, as a pause does.
    rd = Path(_tf.mkdtemp()) / "r2"
    (rd / "files/engagement").mkdir(parents=True)
    t0 = _time.time()
    (rd / "run.json").write_text(_json.dumps({"run_id": "r2", "phase": "done", "deadline": t0 + 2 * 3600,
                                              "agent_stopped_at": t0 - 7 * 3600, "acceptance": {"reward": 61.4},
                                              "stop_reason": "harness exited"}))
    rec = R.reopen(rd, "a host fault stopped you", now=t0, fault=True)
    check("reopen --fault keeps the time left at the stop, as a paused run, and keeps the first grading aside",
          rec["phase"] == "paused" and abs(rec["remaining_s"] - 9 * 3600) < 1 and rec["paused_for"] == "fault"
          and rec["reopened"][0]["fault"] and rec["reopened"][0]["first_finish"]["acceptance"]["reward"] == 61.4, str(rec))
    calls = []
    saved_sh, saved_put = R.sh, R.put_files
    R.sh, R.put_files = (lambda sb, cmd, timeout=None: calls.append(cmd) or (0, "")), (lambda sb, f: None)
    try:
        R.start_harness(None, _Env(), {**rec, "agent_config": {}, "started_at": t0}, rd, t0 + 60, resumed=True)
    finally:
        R.sh, R.put_files = saved_sh, saved_put
    launch = next((c for c in reversed(calls) if "gpu_holder" not in c), "")
    check("...and the harness is told its clock was stopped", "TASK_REOPEN_CLOCK=stopped" in launch, launch[:300])
    _sh.rmtree(rd.parent)

    # Out of credit: the harness's note suspends the run (snapshot, clock stopped), unless too little budget is left.
    import time as _t
    hour = _t.time() + 3600
    check("a credit-exhausted note from the harness suspends the run",
          R.credit_pause_due("alive\ncredit: 402 Insufficient credits", hour) == "402 Insufficient credits")
    check("...no note, no suspend", R.credit_pause_due("alive\n", hour) is None)
    check("...and with under 15 minutes left the harness parks to the deadline instead",
          R.credit_pause_due("alive\ncredit: 402", _t.time() + 300) is None)

    # No resume during acceptance: the agent has stopped, and a resume would start it again beside the grader's files.
    for phase in ("agent_done", "acceptance", "interrupted"):
        why = R.agent_phase_over({"run_id": "r1", "phase": phase, "agent_stopped_at": 1.0, "stop_reason": "deadline"})
        check(f"a run whose agent has stopped is not resumed (phase {phase}), and is sent to `accept`",
              bool(why) and "run.py accept r1" in why, str(why))
    check("...while a run still in its agent phase, or explicitly reopened, resumes",
          R.agent_phase_over({"run_id": "r1", "phase": "interrupted"}) is None
          and R.agent_phase_over({"run_id": "r1", "phase": "paused", "reopen_pending": "more time"}) is None)
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "r1").mkdir()
        (Path(d) / "r1" / "run.json").write_text(__import__("json").dumps({"run_id": "r1", "phase": "acceptance", "agent_stopped_at": 1.0}))
        runs, R.RUNS = R.RUNS, Path(d)
        try:
            R.resume_main(["r1"])
            refused = ""
        except SystemExit as e:
            refused = str(e)
        finally:
            R.RUNS = runs
    check("...and `resume` itself refuses it before anything is started", "is not resumed" in refused, refused)

    # Snapshots are found by a label and removed by it: two runs of one task and model must never share one.
    from backends import local_docker
    a = local_docker._snapshot_names("qwen3.8-27b-fp8-h200nvl0522-agentx-v2_claude-opus-5-5_20261110-062359")
    b = local_docker._snapshot_names("qwen3.8-27b-fp8-h200nvl0522-agentx-v2_claude-opus-5-5_20261110-030941")
    check("two runs of one task and model have their own snapshot label and tag, whatever the id's length",
          a[0] != b[0] and a[1] != b[1] and len(a[1]) <= 60 and a[0].endswith("20261110-062359"), f"{a} {b}")
    check("...and a short run id keeps its label and tag as they were",
          local_docker._snapshot_names("selftest-local") == ("selftest-local", "selftest-local"))

    # After a finished run, both harvests draft its lessons (tools/harvest_*.py); never for a run that is no engagement.
    done = {"phase": "done", "tag": "", "agent_dir": "agents/s800-ssd", "agent_config": {}, "budget_override_min": None}
    check("a finished run of a harness with records is harvested for its negatives and its discoveries",
          R.harvest_plan(done)[0] == ["negatives", "discoveries"], str(R.harvest_plan(done)))
    check("...but not its discoveries when its frozen config had them off",
          R.harvest_plan({**done, "agent_config": {"discoveries": False}})[0] == ["negatives"])
    for change, what in (({"tag": "smoke"}, "a smoke run"), ({"tag": "aborted"}, "an aborted run"),
                         ({"budget_override_min": 30}, "a run whose budget was overridden below the standard"),
                         ({"no_harvest": True}, "a run started with --no-harvest"), ({"phase": "interrupted"}, "an unfinished run"),
                         ({"agent_dir": "agents/claude-code"}, "a harness that keeps no records")):
        check(f"...and nothing for {what}", R.harvest_plan({**done, **change})[0] == [], str(R.harvest_plan({**done, **change})))
    logged = []
    with contextlib.redirect_stdout(io.StringIO()):
        real_run, real_log = R.subprocess.run, R.log
        R.subprocess.run, R.log = (lambda *a, **k: (_ for _ in ()).throw(OSError("boom"))), logged.append
        try:
            R.harvest_run(Path("/nonexistent"), done)
        finally:
            R.subprocess.run, R.log = real_run, real_log
    check("a harvest that fails is logged and never fails the run", any("failed" in x for x in logged), str(logged))

    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)}")
        for f in FAILED:
            print(f"  {f}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
