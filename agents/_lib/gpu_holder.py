#!/usr/bin/env python3
"""Reserve this sandbox's GPU memory while no engagement workload is running on it, preventing external jobs on a shared host from claiming the device.

    gpu_holder.py                     supervise (one per sandbox; started by the runner alongside the harness)
    gpu_holder.py --release [--wait S]   release now and stay off for HOLD_OFF_S before an upcoming GPU launch
    gpu_holder.py --stop [--wait S]      release and exit permanently (used by the runner before grading)
    gpu_holder.py --yield [--wait S]     release briefly if holding (used by the sandbox's nvidia-smi wrapper)
    gpu_holder.py --status

On shared multi-tenant hosts, external jobs select GPUs that appear idle in `nvidia-smi` whenever the agent's server is
stopped (between sweep points, during compilation, or while reading code). To keep the device reserved during idle gaps,
the holder allocates all free memory except LEAVE_MIB so unscheduled external processes fail fast with OOM rather than
co-locating on the GPU.

It releases immediately whenever any engagement workload needs the GPU:
- any other process in the sandbox with `/dev/nvidia-uvm` open (an active CUDA context; `nvidia-smi` and NVML samplers
  do not open it) -- a server, benchmark, or test;
- any process whose first three `argv` entries match LAUNCH (so prompts or file reads mentioning `serve.sh` do not
  false-trigger): `serve.sh`, `launch_server`, `sweep`, traffic/test runners, `quick-check`, `explore gpu`, `wait-for
  server`, `roofline`, `ncu`, `nsys`. Detecting process launch before CUDA initialization ensures memory is freed well
  before the server sizes its KV cache pool;
- an explicit `--release` (from pre-launch hooks or `explore` before benchmarks): stays off for HOLD_OFF_S;
- the final FINISH_GUARD_S before the deadline (`$AGENT_LOGS/task-deadline`, else `TASK_DEADLINE`), since `finish` and
  acceptance start fresh servers that size memory pools from available VRAM;
- `--stop`.
It re-acquires the hold only after QUIET_S with none of these active. State is written to `$AGENT_LOGS/gpu-holder.json`
and logs to `gpu-holder.log`.

To avoid interfering with the engagement's own diagnostics and processes:
- `nvidia-smi` inside the sandbox is wrapped (NVIDIA_SMI_WRAPPER) to call `--yield` before querying NVML, so the agent
  and its benchmark readiness checks observe only the engagement's own memory footprint;
- the holding child aborts allocation if an engagement CUDA context appears while it is starting up.
"""
import argparse
import contextlib
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

AGENT_LOGS = Path(os.environ.get("AGENT_LOGS", "/agent-logs"))
STATE = AGENT_LOGS / "gpu-holder.json"
RELEASE = AGENT_LOGS / "gpu-holder.release"
YIELD = AGENT_LOGS / "gpu-holder.yield"     # a reading of the GPU: let go for it, then hold again (give_way)
STOP = AGENT_LOGS / "gpu-holder.stop"
LOCK = AGENT_LOGS / "gpu-holder.lock"
HOLD_MIB = int(os.environ.get("GPU_HOLDER_MIB", "0"))        # a fixed amount; 0: all the free memory but LEAVE_MIB
LEAVE_MIB = int(os.environ.get("GPU_HOLDER_LEAVE_MIB", "4096"))
POLL_S = 1.0
QUIET_S = float(os.environ.get("GPU_HOLDER_QUIET_S", "180"))     # longer than a stop-then-launch, so that never meets it
HOLD_OFF_S = 120
FINISH_GUARD_S = 75 * 60
YIELD_OFF_S = float(os.environ.get("GPU_HOLDER_YIELD_OFF_S", "10"))   # off for a reading this long; the quiet clock runs on
RETRY_S = 60                       # a holding process that died by itself is started again no sooner than this
UVM = os.environ.get("GPU_HOLDER_DEVICE", "/dev/nvidia-uvm")      # a test points it at a plain file
UVM_PATHS = {UVM, os.path.realpath(UVM)}                         # an fd's link gives the real path (/tmp may be another)
# Match commands that launch GPU workloads based on the first three argv entries, avoiding false matches when an agent
# merely searches or reads engine/test files (`rg ... /ref/sglang/...`, `cat /workspace/bench/...`).
LAUNCH = re.compile(r"serve\.sh|launch_server|-m\s+sglang\b|vllm|(?:python3?|bash|sh|pytest)\s+\S*/(?:traffic|tests)/|quick-check|"
                    r"parity-check|kl-check|echo-check|profile-traffic|\bsweep\b|explore gpu|explore verify|explore work|explore check|"
                    r"/serving-measurement/(?!\S*\.(?:md|json)\b|roofline\s+sample\b)|wait-for\s+server\b|roofline(?!\s+sample\b)|\bncu\b|\bnsys\b|setup-check|\bpytest\b|torchrun|"
                    r"(?<!hermit/)\bbench\w*\.(?:sh|py)\b|\bkbench\b")
# Exclude the persistent outer-loop quick-check queue/worker daemons (`hermit/bench_worker.py`, `hermit/bench.py`),
# which stay alive for the entire sandbox lifetime without holding a CUDA context; actual checks run under `explore check`
# and spawn their own server processes.
LAUNCH_FRESH_S = float(os.environ.get("GPU_HOLDER_FRESH_S", "120"))   # a launch counts by its name this long; later, by its CUDA
                                                                      # context (daemons such as `explore watch`)
IDLE_MIB = int(os.environ.get("GPU_HOLDER_IDLE_MIB", "256"))   # a GPU using less has nothing on it: held beside a long-lived
                                                               # process of the engagement on another GPU
REAL_SMI = "/usr/bin/nvidia-smi"
NVIDIA_SMI_WRAPPER = "/usr/local/bin/nvidia-smi"
WRAPPER = f"""#!/bin/sh
# The sandbox's GPU holder lets go first, so this reading shows only the engagement's own use (agents/_lib/gpu_holder.py).
python3 {Path(__file__).resolve()} --yield --wait 8 >/dev/null 2>&1
exec {REAL_SMI} "$@"
"""


def log(text):
    print(f"[gpu-holder {time.strftime('%H:%M:%S')}] {text}", flush=True)


def write_state(**fields):
    with contextlib.suppress(OSError):
        tmp = STATE.with_suffix(".json.new")
        tmp.write_text(json.dumps({**fields, "t": time.time()}) + "\n")
        os.replace(tmp, STATE)


def read_state():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def deadline():
    """Return the later of `$AGENT_LOGS/task-deadline` and `TASK_DEADLINE`. Deadlines only move forward when extended,
    whereas a restored workspace may contain a stale pre-pause `task-deadline` file that would otherwise make the holder
    treat `FINISH_GUARD_S` as already reached during restoration."""
    found = []
    with contextlib.suppress(OSError, ValueError, IndexError):
        found.append(float((AGENT_LOGS / "task-deadline").read_text().split()[0]))
    with contextlib.suppress(ValueError, TypeError):
        found.append(float(os.environ.get("TASK_DEADLINE") or 0))
    found = [x for x in found if x > 0]
    return max(found) if found else None


SCOPE = int(os.environ.get("GPU_HOLDER_SCOPE") or 0)      # a test: only this pid's descendants (a sandbox sees only its own)


def descendants(root):
    """root and every process under it, from one read of the process table."""
    kids = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            with contextlib.suppress(OSError, ValueError, IndexError):
                kids.setdefault(int((d / "stat").read_text().rsplit(")", 1)[1].split()[1]), []).append(int(d.name))
    out, todo = set(), [root]
    while todo:
        pid = todo.pop()
        if pid not in out:
            out.add(pid)
            todo += kids.get(pid, [])
    return out


def processes():
    scope = descendants(SCOPE) if SCOPE else None
    for d in Path("/proc").iterdir():
        if d.name.isdigit() and (scope is None or int(d.name) in scope):
            yield int(d.name), d


def argv_head(d):
    with contextlib.suppress(OSError):
        parts = (d / "cmdline").read_bytes().split(b"\0")[:3]
        return " ".join(p.decode(errors="replace") for p in parts)
    return ""


SHELLS = ("bash", "sh", "dash", "zsh")


def shell_command(head):
    """True for `bash -c "..."` wrapper shells spawned by agent tool calls. Their command string may mention GPU tools
    even when no GPU process runs; any actual GPU child process is inspected directly on its own `/proc` entry so short
    shell commands do not continually reset `QUIET_S`."""
    parts = head.split()
    return len(parts) >= 2 and Path(parts[0]).name in SHELLS and parts[1] in ("-c", "-lc", "-ic")


def age_s(d):
    """How long ago the process started, or None."""
    try:
        start = float((d / "stat").read_text().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
        return float(Path("/proc/uptime").read_text().split()[0]) - start
    except (OSError, ValueError, IndexError):
        return None


def has_cuda_context(d):
    with contextlib.suppress(OSError):
        for fd in (d / "fd").iterdir():
            with contextlib.suppress(OSError):
                if os.readlink(fd) in UVM_PATHS:
                    return True
    return False


def engagement(mine):
    """(why the engagement may want any GPU now, or ""; a long-lived process of it with a CUDA context, or "").
    A launch by name or a CUDA context younger than LAUNCH_FRESH_S may be about to size a pool on any GPU: every hold goes.
    A long-lived one (the agent's server) keeps only its own GPUs: the others stay held (supervise)."""
    busy = ""
    for pid, d in processes():
        if pid in mine:
            continue
        head = argv_head(d)
        if any(Path(a).name == "gpu_holder.py" for a in head.split()[:2]):
            continue
        young = (age_s(d) or 0) < LAUNCH_FRESH_S
        if LAUNCH.search(head) and young and not shell_command(head):
            return f"pid {pid}: {head[:120]}", busy
        if has_cuda_context(d):
            if young:
                return f"pid {pid} has a new CUDA context: {head[:120]}", busy
            busy = busy or f"pid {pid}: {head[:100]}"
    return "", busy


def gpus():
    """[(index, MiB used)] of this sandbox's GPUs, by the real nvidia-smi (the wrapper would have this holder let go). A test
    names them in the file GPU_HOLDER_TEST_GPUS ("0:0,1:30000"); a test without it has one idle GPU."""
    test = os.environ.get("GPU_HOLDER_TEST_GPUS")
    if test or os.environ.get("GPU_HOLDER_CHILD"):
        spec = "0:0"
        with contextlib.suppress(OSError):
            spec = Path(test).read_text().strip() if test else spec
        found = []
        for part in spec.split(","):
            with contextlib.suppress(ValueError):
                i, _, used = part.partition(":")
                found.append((int(i), int(used or 0)))
        return found
    try:
        out = subprocess.run([REAL_SMI, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return [(int(a), int(b)) for a, b in (line.split(",")[:2] for line in out.splitlines() if "," in line)]
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def child_command(device=0):
    if os.environ.get("GPU_HOLDER_CHILD"):              # a test's stand-in for the CUDA process
        return ["sh", "-c", os.environ["GPU_HOLDER_CHILD"]]
    return [sys.executable, str(Path(__file__).resolve()), "--child", str(HOLD_MIB or -1), "--device", str(device)]


def install_wrapper():
    """Put the nvidia-smi wrapper in place (root in a sandbox, with the real nvidia-smi at REAL_SMI); returns why not."""
    if os.environ.get("GPU_HOLDER_CHILD") or not Path(REAL_SMI).exists():
        return "no nvidia-smi to wrap (or a test)"
    try:
        if Path(NVIDIA_SMI_WRAPPER).exists() and Path(NVIDIA_SMI_WRAPPER).read_text() == WRAPPER:
            return ""
        tmp = Path(NVIDIA_SMI_WRAPPER + ".new")
        tmp.write_text(WRAPPER)
        tmp.chmod(0o755)
        os.replace(tmp, NVIDIA_SMI_WRAPPER)
        return ""
    except OSError as e:
        return f"could not write {NVIDIA_SMI_WRAPPER}: {e}"


def hold_child(mib, device=0):
    """The process that holds one GPU: a CUDA context and `mib` of memory on it (0: all that is free but LEAVE_MIB), until
    it is killed. The GPU is nvidia-smi's `device` (PCI order, as CUDA_DEVICE_ORDER=PCI_BUS_ID numbers it), the only one it
    sees. It allocates nothing when a launch or a new CUDA context of the engagement appeared while it started."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device)
    import torch
    free, _ = torch.cuda.mem_get_info()
    if engagement({os.getpid(), os.getppid()})[0]:
        print("not holding: a process of the engagement took the GPU while this started", flush=True)
        return 0
    size = int(mib) * 2 ** 20 if int(mib) > 0 else max(0, free - LEAVE_MIB * 2 ** 20)
    keep = torch.empty(size, dtype=torch.uint8, device="cuda")
    torch.cuda.synchronize()
    print(f"holding {size / 2 ** 30:.1f} GiB ({free / 2 ** 30:.1f} GiB was free)", flush=True)
    while True:
        signal.pause()


def supervise():
    AGENT_LOGS.mkdir(parents=True, exist_ok=True)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log("another holder runs in this sandbox; this one ends")
        return 0
    STOP.unlink(missing_ok=True)
    # Acquire the initial hold immediately so GPUs are reserved while a newly created or restored sandbox initializes.
    # Spawn one holding child per assigned GPU so idle devices stay reserved even while another device runs a server.
    children, died_at, quiet_since, known = {}, {}, time.time() - QUIET_S, 0
    why_not = install_wrapper()
    if why_not:
        log(f"nvidia-smi is not wrapped: {why_not}")

    def state(**extra):
        held = {str(dev): c.pid for dev, c in sorted(children.items())}
        write_state(holding=bool(held), child=next(iter(held.values()), None), children=held, **extra)

    def let_go(why):
        if children:
            for c in children.values():
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(c.pid, signal.SIGKILL)
            for c in children.values():
                with contextlib.suppress(subprocess.TimeoutExpired):
                    c.wait(timeout=10)
            log(f"let go of GPU {', '.join(str(d) for d in sorted(children))}: {why}")
            children.clear()
        state(why=why)

    def end(signum, frame):
        let_go("the holder was stopped")
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, end)
    log(f"supervising: holds {f'{HOLD_MIB} MiB' if HOLD_MIB else f'all the free memory but {LEAVE_MIB} MiB'} of each GPU after "
        f"{QUIET_S:.0f} s with nothing of the engagement on it")
    state(why="started")
    while True:
        now = time.time()
        if STOP.exists():
            let_go("asked to stop")
            STOP.unlink(missing_ok=True)
            return 0
        end_at = deadline()
        why = ""
        if end_at and now > end_at - FINISH_GUARD_S:
            why = "the finish phase and the grade size their servers from free memory"
        elif RELEASE.exists() and now - RELEASE.stat().st_mtime < HOLD_OFF_S:
            why = "asked to let go before a launch"
        busy = ""
        if not why:
            why, busy = engagement({os.getpid()} | {c.pid for c in children.values()})
        for dev, c in list(children.items()):
            if c.poll() is not None:
                log(f"the holding process of GPU {dev} ended by itself (exit {c.returncode})")
                del children[dev]
                died_at[dev] = now
                state(why="a holding process ended")
        reading = YIELD.exists() and now - YIELD.stat().st_mtime < YIELD_OFF_S
        if why:
            if children:
                let_go(why)
            quiet_since = now
        elif reading:
            # Yield briefly for `nvidia-smi` queries without resetting `quiet_since`, so periodic status checks do not
            # postpone re-acquiring the hold by a full `HOLD_OFF_S + QUIET_S` window.
            if children:
                let_go("a reading of the GPU (nvidia-smi)")
        elif now - quiet_since >= QUIET_S and (not known or len(children) < known):
            table = gpus()
            known = len(table) or known
            started = []
            for dev, used in table:
                if dev in children or now - died_at.get(dev, 0.0) < RETRY_S:
                    continue
                if busy and used >= IDLE_MIB:
                    continue                # the engagement's long-lived process (or another job) is on this one
                env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
                children[dev] = subprocess.Popen(child_command(dev), start_new_session=True, stdin=subprocess.DEVNULL, env=env,
                                                 stdout=open(AGENT_LOGS / "gpu-holder-child.log", "a"), stderr=subprocess.STDOUT)
                started.append(dev)
            if started:
                log(f"holding GPU {', '.join(map(str, started))}: "
                    + (f"idle beside {busy}" if busy else f"nothing of the engagement on it for {now - quiet_since:.0f} s"))
                state(since=now, mib=HOLD_MIB or f"all but {LEAVE_MIB}")
        time.sleep(POLL_S)


def give_way(wait_s):
    """Let go now if holding, for YIELD_OFF_S; nothing otherwise. A reading of the GPU does not put the next hold off:
    the supervisor holds again after it, without a new quiet spell (a --release waits HOLD_OFF_S, then QUIET_S)."""
    if holding_now():
        with contextlib.suppress(OSError):
            YIELD.touch()
        end = time.time() + wait_s
        while time.time() < end:
            if not holding_now():
                return 0
            time.sleep(0.2)
        return 1
    return 0


def holding_now():
    """Whether a holding process of this sandbox is alive, by the supervisor's state."""
    st = read_state()
    pids = list((st.get("children") or {}).values()) or ([st["child"]] if st.get("child") else [])
    return bool(st.get("holding")) and any(Path(f"/proc/{p}").exists() for p in pids)


def release(wait_s):
    """Ask the supervisor to let go, and wait until it has (or nothing holds)."""
    with contextlib.suppress(OSError):
        RELEASE.touch()
    end = time.time() + wait_s
    while time.time() < end:
        if not holding_now():
            return 0
        time.sleep(0.2)
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--stop", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--yield", dest="give_way", action="store_true")
    ap.add_argument("--wait", type=float, default=15.0)
    ap.add_argument("--child", type=int, metavar="MIB", help=argparse.SUPPRESS)
    ap.add_argument("--device", type=int, default=0, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child is not None:                 # -1: all the free memory but LEAVE_MIB
        return hold_child(max(0, a.child), a.device)
    if a.status:
        print(json.dumps(read_state()))
        return 0
    if a.stop:
        with contextlib.suppress(OSError):
            STOP.touch()
        return release(a.wait)
    if a.release:
        return release(a.wait)
    if a.give_way:
        return give_way(a.wait)
    return supervise()


if __name__ == "__main__":
    sys.exit(main())
