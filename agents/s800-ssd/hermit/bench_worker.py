#!/usr/bin/env python3
"""Runner for outer-loop quick-check jobs executed by the main agent on its own GPU.

    bench_worker.py run [JOB_ID ...]    execute queued jobs (baselines first) in the foreground while the caller holds
                                        the GPU (`explore check`, or `sweep` between variants)
    bench_worker.py                     heartbeat daemon in the sandbox indicating quick checks are enabled

The outer loop enqueues baseline and candidate check jobs (`hermit/bench.py`) without touching the GPU, and the main
agent runs them via `explore check` before starting its next traffic run (`explore next` surfaces pending checks,
`explore work` holds new traffic runs until they complete, and `sweep` runs them between variants) while the outer loop
continues designing and preparing in parallel:

    what    creates a detached engine worktree at the offer's base commit, applies the candidate patch (none for
            baselines), launches `serve.sh` on a separate port (`PORT`) with the worktree's `python/` prepended to
            `PYTHONPATH`, and runs `quick-check save` plus `parity-check --against` without modifying `/workspace`.
    yield   if a server starts listening on the main agent's port while a check is running, the job aborts immediately
            and returns to `queue/`.

Each job is a directory in `queue/` containing `job.json`; completed results and logs are written to `done/<id>/result.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("S800_BENCH_DIR", "/bench"))
ENGINE = Path(os.environ.get("TASK_ENGINE", "/ref/sglang"))
WORKSPACE = Path(os.environ.get("TASK_WORKDIR", "/workspace"))
MEMORY = WORKSPACE / "explore" / "memory.json"
AGENT_PORT = int(os.environ.get("SE_AGENT_PORT", "8000"))
PORT = int(os.environ.get("S800_BENCH_PORT", "18000"))
URL = f"http://127.0.0.1:{PORT}"
HOLDER = Path(os.environ.get("S800_GPU_HOLDER", "/opt/_lib/gpu_holder.py"))
MEASURE = Path(__file__).resolve().parent.parent / "skills" / "serving-measurement"      # the harness's own copy of the tools


def tool(name, env):
    """A measurement tool: the one named in the environment, else the agent's (on PATH, as the harness installed it), else
    the harness's own copy (a sandbox whose harness never installed its skills)."""
    if os.environ.get(env):
        return os.environ[env]
    found = shutil.which(name)
    return found if found and os.path.exists(os.path.realpath(found)) else str(MEASURE / name)


QUICK = tool("quick-check", "S800_QUICK_CHECK")
PARITY = tool("parity-check", "S800_PARITY_CHECK")
EXPLORE = Path(os.environ.get("S800_EXPLORE") or Path(__file__).resolve().parent.parent / "skills" / "serving-plan" / "explore")
QUICK_PASSES = int(os.environ.get("S800_QUICK_PASSES", "1"))    # the quick check's passes over its requests: one is enough
# Override `quick-check` `PASSES` via environment so each request in the quick-check suite runs once per check.
QUICK_WRAP = ("import importlib.machinery, importlib.util, os, sys\n"
              "path = sys.argv[1]; sys.argv = sys.argv[1:]\n"
              "loader = importlib.machinery.SourceFileLoader('quick_check', path)\n"
              "m = importlib.util.module_from_spec(importlib.util.spec_from_loader('quick_check', loader)); loader.exec_module(m)\n"
              "if hasattr(m, 'PASSES'): m.PASSES = int(os.environ.get('S800_QUICK_PASSES') or m.PASSES)\n"
              "sys.exit(m.main() if hasattr(m, 'main') else 0)\n")
FINISH_GUARD_S = 75 * 60    # the sign of life stops this close to the deadline (scaled to <= 20% on shorter runs)


def finish_guard_s(deadline):
    """Seconds before `deadline` when the sign of life stops: FINISH_GUARD_S on long runs, scaled to 20% of the budget on
    shorter episodes so `bench=true` does not stop at t=0 on runs <= 75 minutes."""
    if not deadline:
        return FINISH_GUARD_S
    logs = Path(os.environ.get("AGENT_LOGS", "/agent-logs"))
    try:
        start = float((logs / "engagement-start").read_text().split()[0])
        if deadline > start:
            return min(FINISH_GUARD_S, max(60.0, 0.20 * (deadline - start)))
    except (OSError, ValueError, IndexError):
        pass
    return FINISH_GUARD_S
READY_S = 1200
CHECK_S = 1500              # the quick check and the parity probes on a started server
STOP_S = 15
POLL_S = 1.0
BEAT_S = 10
SECRET_PREFIXES = ("AGENT_API", "ANTHROPIC_", "OPENAI_", "OPENROUTER_", "FIREWORKS_", "CLAUDE_", "MODAL_", "DAYTONA_")


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def tail(path, n=30, width=300):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 40000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    return "\n".join(x[:width] for x in lines[-n:])


def get(path, timeout=10):
    try:
        with urllib.request.urlopen(URL + path, timeout=timeout) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def holder():
    """The GPU holder's module (to ask it to let go before a job's server starts), or None."""
    if not hasattr(holder, "module"):
        holder.module = None
        with contextlib.suppress(Exception):
            spec = importlib.util.spec_from_file_location("gpu_holder_for_bench", HOLDER)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            holder.module = module
    return holder.module


def listening(port):
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        with contextlib.suppress(OSError):
            for row in Path(table).read_text().splitlines()[1:]:
                f = row.split()
                if f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                    return True
    return False


def alive_pid(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def release_holder():
    """Ask the sandbox's GPU holder to let go before a job's server sizes its pool, as `explore gpu` does."""
    h = holder()
    if h is None:
        return
    with contextlib.suppress(Exception):
        h.release(15)


def forced():
    """Why a job must stop, or "": a server answers on the agent's port (the agent started one while its check ran)."""
    test = os.environ.get("S800_BENCH_TEST_WANTED")
    if test:                                                    # the self-test's stand-in for the agent's server
        return "the test's agent" if Path(test).exists() else ""
    return f"a server on the agent's port {AGENT_PORT}" if listening(AGENT_PORT) else ""


def agent_server_up():
    return listening(AGENT_PORT) or bool(os.environ.get("S800_BENCH_TEST_WANTED") and Path(os.environ["S800_BENCH_TEST_WANTED"]).exists())


class Preempted(Exception):
    pass


class Failed(Exception):
    def __init__(self, stage, why):
        super().__init__(why)
        self.stage, self.why = stage, why


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(SECRET_PREFIXES)}
    env.update(extra or {})
    return env


def git(*args, cwd=None, stdin=None, timeout=600):
    return subprocess.run(["git", "-C", str(cwd or ENGINE), *args], input=stdin, capture_output=True, timeout=timeout)


def kill(proc):
    if proc is None or proc.poll() is not None:
        return
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)       # at once: the agent's server sizes its pool from what is free
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=STOP_S)


class Worker:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        for d in ("queue", "run", "done", "tmp", "qc"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.local = Path(os.environ.get("BENCH_LOCAL", "/var/tmp/bench-engines"))    # the jobs' engine trees: not synced
        self.local.mkdir(parents=True, exist_ok=True)
        self.beat_at, self.job, self.stage, self.why = 0.0, None, "idle", ""
        self.procs = []

    def beat(self, force=False):
        if force or time.time() - self.beat_at >= BEAT_S:
            self.beat_at = time.time()
            with contextlib.suppress(OSError):
                write(self.root / "worker.json", {"t": time.time(), "pid": os.getpid(), "mode": "asked", "job": self.job, "stage": self.stage,
                                                  "waiting_for": self.why})

    # ------------------------------------------------------------------ while a job runs
    def interrupted(self):
        """A job stops for a server the agent started on its port meanwhile (Preempted): it goes back to the queue."""
        why = forced()
        if why:
            raise Preempted(why)

    def watch(self, proc, limit, what):
        """Wait for `proc` inside the job's window."""
        t0 = time.time()
        while proc.poll() is None:
            self.beat()
            self.interrupted()
            if time.time() - t0 > limit:
                kill(proc)
                raise Failed(what, f"{what} took more than {limit:.0f} s")
            time.sleep(POLL_S)
        return proc.returncode

    def engine(self, job, home):
        """The job's engine tree: a worktree of the engine at the commit the offer's worktree was cut from, its patch on
        it, and the compiled extensions of the offer's worktree (ignored files: git does not carry them)."""
        tree = self.local / home.name
        if tree.exists():
            git("worktree", "remove", "--force", str(tree))
            shutil.rmtree(tree, ignore_errors=True)
        git("worktree", "prune")
        r = git("worktree", "add", "--detach", str(tree), str(job["commit"]))
        if r.returncode:
            raise Failed("engine", f"git worktree add {str(job['commit'])[:10]}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        if job.get("patch"):
            r = git("apply", "--whitespace=nowarn", "--binary", str(job["patch"]), cwd=tree)
            if r.returncode:
                raise Failed("patch", f"the patch does not apply to the engine it was cut from: {r.stderr.decode('utf-8', 'replace')[-500:]}")
        # Copy compiled native extensions (`.so`/`.pyd`) from the offer's worktree first, falling back to the live engine tree
        # for any untracked extensions not present in a clean git worktree.
        for src in (Path(job.get("worktree") or "/nonexistent"), ENGINE):
            if not src.is_dir():
                continue
            listed = git("ls-files", "--others", "--ignored", "--exclude-standard", cwd=src)
            for name in listed.stdout.decode("utf-8", "replace").splitlines() if listed.returncode == 0 else []:
                if name.endswith((".so", ".pyd")) and not any(f"/{d}/" in f"/{name}" for d in ("build", "target")):
                    dst = tree / name
                    if not dst.exists() and (src / name).is_file():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src / name, dst)
        return tree

    def drop(self, tree):
        if tree is not None:
            git("worktree", "remove", "--force", str(tree))
            shutil.rmtree(tree, ignore_errors=True)
            git("worktree", "prune")

    def serve(self, job, home, tree):
        if listening(PORT):
            raise Failed("server", f"port {PORT} already answers before the job's server started")
        env = clean_env({"PYTHONPATH": f"{tree / 'python'}" + (f":{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else ""),
                         "SE_PORT": str(PORT)})
        release_holder()
        log = open(home / "server.log", "ab")
        log.write(f"\n===== attempt {int(job.get('preempted') or 0) + 1}, {time.strftime('%H:%M:%S')} =====\n".encode())
        log.flush()
        proc = subprocess.Popen(["bash", str(job["launch"])], cwd=str(WORKSPACE if WORKSPACE.is_dir() else home), stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
        self.procs.append(proc)
        t0 = time.time()
        while True:
            self.beat()
            self.interrupted()
            if proc.poll() is not None:
                why = forced()
                if proc.returncode < 0 and why:
                    raise Preempted(f"its server was stopped ({why})")
                # an engine whose child process died kills its own group (SIGKILL): a crash, not the agent
                raise Failed("server", f"the launch ended ({'signal ' + str(-proc.returncode) if proc.returncode < 0 else 'code ' + str(proc.returncode)}) "
                                       f"before it was ready")
            if get("/health", 30) and get("/v1/models"):
                return proc, round(time.time() - t0, 1)
            if time.time() - t0 > READY_S:
                raise Failed("server", f"the server was not ready within {READY_S} s")
            time.sleep(2)

    def check(self, job, home, tree):
        """quick-check save on the job's server (the task's own requests one at a time, priced; the parity probes), and for
        a candidate the parity probes against its baseline's."""
        name = job["id"]
        env = clean_env({"TASK_WORKDIR": str(self.root / "qc"), "TASK_ENGINE": str(tree), "SE_PORT": str(PORT),
                         **({"MODEL_PATH": job["model_path"]} if job.get("model_path") else {})})
        out = {}
        under = job.get("under")
        if under:
            # a design for load (bench.py `under`): one short window of the task's traffic at the seed and load of the agent's
            # newest full run. quick-check reads them, and that run's full window, from the record under the job's name: this
            # worker keeps no record of the agent's runs, so it writes that one into its own
            mem_path = self.root / "qc" / "explore" / "memory.json"
            mem_path.parent.mkdir(parents=True, exist_ok=True)
            mem = read(mem_path, {}) or {}
            runs = [m for m in mem.get("measurements") or [] if isinstance(m, dict) and m.get("id") != name][-50:]
            runs.append({"id": name, "seed": under.get("seed"), "load": under.get("load"), "gate": 1, "income": under.get("income"),
                         "slo_met": under.get("slo_met"), "window_s": under.get("window_s")})
            write(mem_path, {"measurements": runs})
        with open(home / "check.log", "ab") as log:
            proc = subprocess.Popen([sys.executable, "-c", QUICK_WRAP, QUICK, "save", "--as", name, "--port", str(PORT), "--force"]
                                    + (["--load"] if under else []), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True, env={**env, "S800_QUICK_PASSES": str(QUICK_PASSES)})
            self.procs.append(proc)
            code = self.watch(proc, CHECK_S, "the check under load" if under else "the quick check")
            if under:
                saved = read(self.root / "qc" / "quick" / f"{name}-load.json")
                metrics = (saved or {}).get("metrics") if isinstance(saved, dict) else None
                if isinstance(saved, dict) and saved.get("unrepresentative"):
                    raise Failed("window", f"the short window does not stand for this traffic ({saved['unrepresentative']}): only a full "
                                           "window can check this design")
                if code != 0 or not isinstance(metrics, dict) or metrics.get("income_per_gpu_hour") is None:
                    raise Failed("check", f"the check under load failed (exit {code}): {tail(home / 'check.log', 6)}")
                out["reward"] = metrics.get("income_per_gpu_hour")
                out["under"] = {**{k: under.get(k) for k in ("run", "seed", "load")}, "window_s": saved.get("window_s"),
                                "slo_met": metrics.get("slo_met"), "ttft_p90_s": metrics.get("ttft_p90_s"),
                                "decode_p10_tps": metrics.get("stream_tps_p10", metrics.get("decode_p10_tps"))}
                out["requests"] = metrics.get("completed") or metrics.get("requests")
            else:
                saved = read(self.root / "qc" / "quick" / f"{name}.json")
                if code != 0 or not isinstance(saved, dict) or not saved.get("samples"):
                    raise Failed("check", f"the quick check failed (exit {code}): {tail(home / 'check.log', 6)}")
                out["reward"] = saved.get("reward")
                out["requests"] = len(saved["samples"])
            if job.get("against"):
                proc = subprocess.Popen([PARITY, "--against", job["against"], "--save", f"{name}-vs-{job['against']}", "--port", str(PORT),
                                         "--force", "--json"], stdout=subprocess.PIPE,
                                        stderr=log, stdin=subprocess.DEVNULL, start_new_session=True, env=env)
                self.procs.append(proc)
                code = self.watch(proc, 600, "the parity probes")
                with contextlib.suppress(ValueError, OSError):
                    verdict = json.loads(proc.stdout.read() or b"{}")
                    out["parity"] = verdict.get("verdict") if isinstance(verdict, dict) else None
                if code == 2 or not out.get("parity"):
                    raise Failed("parity", f"the parity probes could not be compared (exit {code}): {tail(home / 'check.log', 6)}")
        return out

    def run_job(self, d):
        """Run one job now: the caller holds the GPU (the main agent's `explore check`, or `sweep` between variants)."""
        job = read(d / "job.json")
        home = self.root / "run" / d.name
        if home.exists():
            shutil.rmtree(home)
        write(d / "job.json", {**job, "runner_pid": os.getpid()})          # before the move: reclaim() leaves a job a live runner holds
        os.replace(d, home)
        self.job, self.stage = job.get("id") or d.name, "engine"
        self.beat(force=True)
        out = {"id": job.get("id") or d.name, "label": job.get("label"), "kind": job.get("kind"), "t_start": time.time()}
        tree = None
        self.procs = []
        preempted = None
        try:
            tree = self.engine(job, home)                       # making the tree needs no GPU
            out["waited_s"] = round(time.time() - float(job.get("t") or time.time()), 1)    # from the ask to its run
            gpu_at = time.time()
            self.stage = "server"
            self.beat(force=True)
            _, out["ready_s"] = self.serve(job, home, tree)
            self.stage = "check"
            self.beat(force=True)
            out.update(self.check(job, home, tree), status="ok")
            out["window_s"] = round(time.time() - gpu_at, 1)       # the GPU time the check took
        except Preempted as e:
            preempted = str(e)
        except Failed as e:
            out.update(status="failed", stage=e.stage, error=e.why, log=tail(home / ("server.log" if e.stage == "server" else "check.log")))
        except Exception as e:  # noqa: BLE001  a job never takes the worker down
            out.update(status="failed", stage=self.stage, error=f"{type(e).__name__}: {e}")
        finally:
            for p in self.procs:
                kill(p)
            self.procs = []
            with contextlib.suppress(Exception):
                self.drop(tree)
        self.job, self.stage = None, "idle"
        if preempted:
            job["preempted"] = int(job.get("preempted") or 0) + 1
            job["last_preempted"] = preempted
            write(home / "job.json", job)
            os.replace(home, self.root / "queue" / home.name)
            print(f"[{time.strftime('%H:%M:%S')}] {job.get('id')}: gave the GPU back ({preempted}); still asked", flush=True)
            self.beat(force=True)
            return None
        out["t_end"] = time.time()
        write(home / "result.json", out)
        done = self.root / "done" / home.name
        if done.exists():
            shutil.rmtree(done)
        os.replace(home, done)
        self.beat(force=True)
        print(f"[{time.strftime('%H:%M:%S')}] {out['id']} ({out.get('label')}): {out['status']}"
              + (f", ${float(out.get('reward') or 0):.2f}/GPU-h " + (f"in a window under load (seed {out['under'].get('seed')}, "
                 f"c={out['under'].get('load')})" if out.get("under") else "one request at a time") + f" over {out.get('requests')} requests, ready in "
                 f"{out.get('ready_s')} s" + (f", parity {out['parity']}" if out.get("parity") else "") if out["status"] == "ok"
                 else f" at {out.get('stage')}: {out.get('error')}"), flush=True)
        return out

    def run_asked(self, ids=()):
        """Run the asked jobs now, in the queue's order (a candidate's baseline first), or only `ids`: the caller holds the
        GPU. Returns their results; a job stopped by a server on the agent's port goes back to the queue."""
        self.reclaim()
        outs, wanted = [], set(ids)
        while True:
            rows = [d for d in self.queued() if not wanted or d.name in wanted]
            if not rows:
                break
            d = rows[0]
            out = self.run_job(d)
            if out is None:                  # given back: the agent's server came up; the rest wait for the next ask
                outs.append({"id": d.name, "status": "given back"})
                break
            outs.append(out)
            wanted.discard(d.name)
        self.stage = "idle"
        self.beat(force=True)
        return outs

    def queued(self):
        """The queued jobs in order: baselines before candidates (a candidate is paired against its baseline), then the
        price the outer loop set (`order`), then the time asked."""
        rows = []
        for d in (self.root / "queue").iterdir():
            job = read(d / "job.json")
            if not d.is_dir() or not isinstance(job, dict):
                continue
            try:
                order = float((d / "order").read_text())
            except (OSError, ValueError):
                order = float(job.get("order") or 0)
            rows.append((job.get("kind") != "baseline", order, float(job.get("t") or 0), d))
        return [r[-1] for r in sorted(rows, key=lambda x: x[:3])]

    def reclaim(self):
        """A job left in run/ by a runner that was stopped (an `explore check` killed) goes back to the queue, still asked;
        the engine trees go when no runner is alive."""
        live = False
        for d in (self.root / "run").iterdir():
            if d.is_dir() and (d / "job.json").is_file():
                if alive_pid((read(d / "job.json") or {}).get("runner_pid")):
                    live = True
                else:
                    os.replace(d, self.root / "queue" / d.name)
        if not live:
            for tree in self.local.iterdir():
                self.drop(tree)

    def active_runner(self):
        with contextlib.suppress(OSError):
            for d in (self.root / "run").iterdir():
                if d.is_dir() and (d / "job.json").is_file() and alive_pid((read(d / "job.json") or {}).get("runner_pid")):
                    return True
        return False

    def sign_of_life(self, deadline):
        """The daemon: says the checks are on and asked of the main agent, until the stop file or the finish phase."""
        print(f"[{time.strftime('%H:%M:%S')}] bench worker: the outer loop's quick checks are asked of the main agent, which runs "
              f"them on its GPU (`explore check`; jobs in {self.root}/queue); this process runs none", flush=True)
        self.stage, self.why = "idle", "the main agent runs the asked checks (`explore check`)"
        guard = finish_guard_s(deadline)
        while not (self.root / "stop").exists() and not (deadline and time.time() > deadline - guard):
            if not self.active_runner():
                self.beat()
            if time.time() - getattr(self, "reclaimed", 0) > 30:
                self.reclaimed = time.time()
                with contextlib.suppress(OSError):
                    self.reclaim()
            time.sleep(2)
        self.stage = "stopped"
        self.beat(force=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default=str(ROOT))
    ap.add_argument("mode", nargs="?", choices=("run",), help="run: the asked jobs, now (the caller holds the GPU)")
    ap.add_argument("ids", nargs="*", help="with run: only these jobs")
    a = ap.parse_args()

    def stopped(signum, _frame):            # a stop unwinds: the job's server is killed and its tree removed (run_job's finally)
        raise SystemExit(128 + signum)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stopped)
    if a.mode == "run":
        outs = Worker(a.bench).run_asked(a.ids)
        return 0 if all(o.get("status") == "ok" for o in outs) else 1
    Worker(a.bench).sign_of_life(float(os.environ.get("TASK_DEADLINE") or 0))


if __name__ == "__main__":
    sys.exit(main())
