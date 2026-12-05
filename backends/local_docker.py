"""Local containers: the task machine is a Docker container on this host, with local GPUs passed through.

What each Modal facility becomes here:

    Modal                                   local
    ------------------------------------    ------------------------------------------------------------
    Image.from_registry().run_commands()    a generated Dockerfile + build context, `docker build`,
                                            tagged by the spec's content digest so a rebuild is a cache hit
    Sandbox.create(gpu="L40S")              `docker run` with free GPUs chosen by UUID (CDI injects them);
                                            refuses a GPU that is not the task's -- see below
    NetworkFileSystem at /checkpoint        the run's own host directory, bind-mounted at /checkpoint/<run_id>
    Secret.from_dict                        a mode-600 --env-file, deleted as soon as the container starts
    sandbox timeout                         `timeout` around the main process; tini (--init) as PID 1 so the
                                            agent's orphans are reaped and SIGTERM reaches the flush trap
    snapshot_filesystem()                   `docker commit` (without pausing the agent)
    model weights baked into a layer        one host copy per pinned revision (SERVING_ENV_LOCAL_STATE/models),
                                            mounted read-only; the image carries the mount list as a label, so
                                            a snapshot of it mounts the same weights
    Sandbox.from_id                         `docker inspect`

Why the GPU check refuses by default: every number a task grades against -- the reference ladder, the test
bands, the grader-seed baseline -- was measured on the task's GPU. A reward earned on a different card is not
comparable with any of them. SERVING_ENV_ALLOW_GPU_MISMATCH=1 overrides it for developing the harness or the
backend itself, and the mismatch is recorded in run.json so the result cannot be mistaken for a graded one.

Knobs (environment):
    SERVING_ENV_CONTAINER_CLI       docker (default); anything with docker's CLI
    SERVING_ENV_LOCAL_GPUS          restrict to these GPUs: comma-separated indices or UUIDs
    SERVING_ENV_ALLOW_GPU_MISMATCH  1 to run a task on a GPU other than its own
    SERVING_ENV_LOCAL_STATE         where checkpoints and build contexts live (default ~/.cache/serving-env)
"""
import fcntl
import hashlib
import json
import os
import re
import secrets as _secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

from .base import (no_core, CHECKPOINT_DIR, Backend, ExecResult, ImageSpec, NoFreeGPU, Resources, Sandbox, SandboxGone,
                   SnapshotWontFit,
                   env_flag)

LABEL = "serving-env"
SNAPSHOT_HEADROOM_B = 8e9            # what a snapshot must leave free on the Docker disk


def _docker_root():
    r = _run(["info", "-f", "{{.DockerRootDir}}"], text=True, timeout=60)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "/var/lib/docker"
GONE_MARKERS = ("no such container", "is not running", "is paused", "container not found", "is restarting")
FREE_MEMORY_MIB = 2048        # a GPU using more than this, or running any compute process, is someone else's


def _cli():
    return os.environ.get("SERVING_ENV_CONTAINER_CLI", "docker")


def _state_dir() -> Path:
    d = Path(os.environ.get("SERVING_ENV_LOCAL_STATE", "~/.cache/serving-env")).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _run(args, **kw):
    return subprocess.run([_cli(), *args], capture_output=True, **kw)


def gpu_words(name: str):
    return [w for w in re.split(r"[\s\-_/]+", name.upper().replace("!", "")) if w and w != "NVIDIA"]


def gpu_matches(task_gpu: str, local_name: str) -> bool:
    """The task's GPU words appear, in order, among the local card's words. Word-exact, so "L4" does not match an
    L40S and "H100" matches "NVIDIA H100 80GB HBM3"."""
    want, have = gpu_words(task_gpu), gpu_words(local_name)
    i = 0
    for w in have:
        if i < len(want) and w == want[i]:
            i += 1
    return bool(want) and i == len(want)


def local_gpus():
    """[{index, uuid, name, memory_used_mib, memory_total_mib, busy}] for every GPU on this host."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=60).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=60).stdout
    except FileNotFoundError:
        return []
    busy = {line.strip() for line in apps.splitlines() if line.strip()}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            gpus.append({"index": parts[0], "uuid": parts[1], "name": parts[2], "memory_used_mib": int(parts[3]),
                         "memory_total_mib": int(parts[4]), "busy": parts[1] in busy})
    return gpus


def claimed_gpus():
    """GPU UUIDs held by running serving-env containers (ours or another runner's on this host)."""
    r = _run(["ps", "--filter", f"label={LABEL}.gpus", "--format", "{{.Label \"" + LABEL + ".gpus\"}}"], text=True)
    return {u for line in r.stdout.splitlines() for u in line.split(",") if u}


def gpu_board():
    """Every GPU on this host, as the console's GPU panel shows it: free, ours (a serving-env sandbox: which run and
    for what), or someone else's (memory in use or a compute process), with memory and utilization."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30).stdout
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=30).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    busy = {line.strip() for line in apps.splitlines() if line.strip()}
    holders = {}
    r = _run(["ps", "--filter", f"label={LABEL}.gpus", "--format",
              "{{.Label \"" + LABEL + ".gpus\"}}|{{.Label \"" + LABEL + ".run\"}}|{{.Label \"" + LABEL + ".purpose\"}}"],
             text=True)
    for line in r.stdout.splitlines():
        uuids, run, purpose = (line.split("|") + ["", ""])[:3]
        for u in uuids.split(","):
            if u:
                holders[u] = {"run": run, "purpose": purpose}
    board = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 6:
            continue
        idx, uuid, name, used, total, util = parts
        used, total = int(used), int(total)
        state = "ours" if uuid in holders else ("busy" if uuid in busy or used >= FREE_MEMORY_MIB else "free")
        board.append({"index": int(idx), "name": name.replace("NVIDIA ", ""), "memory_used_mib": used,
                      "memory_total_mib": total, "util": int(util) if util.isdigit() else None, "state": state,
                      **({"held_by": holders[uuid]} if uuid in holders else {})})
    return board


@contextmanager
def _gpu_lock():
    """Choosing GPUs and starting the container that claims them is one step: two runners launched together
    must not both see the same GPU as free."""
    with open(_state_dir() / "gpu.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def model_dir(step) -> Path:
    return _state_dir() / "models" / step["model"].replace("/", "--") / step["revision"]


def ensure_models(spec: ImageSpec):
    """Download every pinned model step to the host cache once. Pinned by revision, so a cached copy IS the
    artifact the task names; `.complete` marks a finished download, so an interrupted one is resumed, not used."""
    from huggingface_hub import snapshot_download
    for s in spec.steps:
        if "model" not in s:
            continue
        d = model_dir(s)
        if (d / ".complete").is_file():
            continue
        print(f"[local] downloading {s['model']}@{s['revision'][:12]} to {d}", file=sys.stderr, flush=True)
        d.mkdir(parents=True, exist_ok=True)
        snapshot_download(s["model"], revision=s["revision"], local_dir=str(d))
        (d / ".complete").write_text(s["revision"] + "\n")


def mounts_of(spec: ImageSpec):
    return [{"src": str(model_dir(s)), "dst": s["to"]} for s in spec.steps if "model" in s]


def image_mounts(ref) -> list:
    """The read-only weight mounts an image asks for (its label), for any image: a fresh build or a snapshot."""
    r = _run(["image", "inspect", "-f", "{{index .Config.Labels \"" + LABEL + ".mounts\"}}", ref], text=True)
    try:
        return json.loads(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() not in ("", "<no value>") else []
    except ValueError:
        return []


def write_context(spec: ImageSpec, ctx: Path) -> str:
    """Materialise an ImageSpec as a Docker build context: every copied path under ctx/s<i>, and a Dockerfile
    whose lines are the steps in order. Returns the Dockerfile text. Pure file work, so it is testable without a
    daemon."""
    spec.validate()
    lines = ["# syntax=docker/dockerfile:1", f"FROM {spec.base}"]
    # The model steps are only mount points here (the weights are mounted at run time), so they and the mount
    # label go LAST: everything before them -- uv, one venv per plugin -- is then the same layers for every model,
    # and a new engagement reuses them instead of rebuilding ~GBs of venvs per model on a shared disk.
    tail = [f"RUN mkdir -p {s['to']}" for s in spec.steps if "model" in s]
    mounts = mounts_of(spec)
    if mounts:
        tail.append(f"LABEL {LABEL}.mounts='{json.dumps(mounts)}'")
    for i, s in enumerate(spec.steps):
        if "model" in s:
            continue
        elif "run" in s:
            if "\n" in s["run"]:
                lines.append(f"RUN <<'SERVING_ENV_STEP'\n{s['run']}\nSERVING_ENV_STEP")
            else:
                lines.append(f"RUN {s['run']}")
        elif "env" in s:
            for k, v in s["env"].items():
                esc = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
                lines.append(f'ENV {k}="{esc}"')
        else:
            src, name = Path(s["copy"]), f"s{i}"
            if src.is_dir():
                shutil.copytree(src, ctx / name, ignore=shutil.ignore_patterns(*(s.get("ignore") or [])),
                                symlinks=True)
                lines.append(f"COPY {name}/ {s['to'].rstrip('/') or '/'}/")
            else:
                shutil.copy2(src, ctx / name)
                lines.append(f"COPY {name} {s['to']}")
    lines += tail
    text = "\n".join(lines) + "\n"
    (ctx / "Dockerfile").write_text(text)
    return text



def _snapshot_names(run_id):
    """Return `(label, tag_stem)` for a run's snapshots. The image label stores the full `run_id` so snapshot pruning
    and cleanup never collide across runs that share a `<task>_<model>_` prefix. Docker tags are capped at 128
    characters, so long run IDs are truncated and disambiguated with a short SHA-1 suffix."""
    run = re.sub(r"[^a-z0-9_.-]", "-", str(run_id).lower())
    stem = run if len(run) <= 60 else f"{run[:51]}-{hashlib.sha1(run.encode()).hexdigest()[:8]}"
    return run, stem


class LocalSandbox(Sandbox):
    def __init__(self, cid, meta=None):
        self.id = cid
        self.meta = meta or {}

    def _raise_if_gone(self, err: bytes):
        text = err.decode(errors="replace").lower()
        if any(m in text for m in GONE_MARKERS) or not self.alive():
            raise SandboxGone(err.decode(errors="replace").strip()[-300:] or "container is gone")

    def exec(self, cmd, *, timeout=600, stdin=None, stream=None):
        # The timeout is enforced INSIDE the container too: killing the `docker exec` client leaves the command
        # running in the container, which is not what a timed-out exec means anywhere else.
        inner = f"timeout -s KILL {int(timeout)} bash -c {shlex.quote(no_core(cmd))}" if timeout else no_core(cmd)
        args = ["exec", *(["-i"] if stdin is not None else []), self.id, "bash", "-c", inner]
        if stream is not None:
            return self._exec_streaming(args, stdin, stream, timeout)
        try:
            r = _run(args, input=stdin, timeout=(timeout + 60) if timeout else None)
        except subprocess.TimeoutExpired as e:
            return ExecResult(124, e.stdout or b"", e.stderr or b"")
        if r.returncode != 0 and (r.returncode in (125, 126, 127) or b"Error response from daemon" in r.stderr):
            self._raise_if_gone(r.stderr)
        return ExecResult(r.returncode, r.stdout, r.stderr)

    def _exec_streaming(self, args, stdin, stream, timeout):
        import threading
        p = subprocess.Popen([_cli(), *args], stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        err = []
        t = threading.Thread(target=lambda: err.append(p.stderr.read()), daemon=True)
        t.start()
        if stdin is not None:
            p.stdin.write(stdin)
            p.stdin.close()
        out = []
        for line in p.stdout:
            out.append(line)
            stream(line.decode(errors="replace"))
        try:
            p.wait(timeout=(timeout + 60) if timeout else None)
        except subprocess.TimeoutExpired:
            p.kill()
        t.join(timeout=10)
        r = ExecResult(p.returncode if p.returncode is not None else 124, b"".join(out), b"".join(err))
        if r.returncode != 0 and (r.returncode in (125, 126, 127) or b"Error response from daemon" in r.stderr):
            self._raise_if_gone(r.stderr)
        return r

    def alive(self):
        r = _run(["inspect", "-f", "{{.State.Running}}", self.id], text=True)
        return r.returncode == 0 and r.stdout.strip() == "true"

    def foreign_gpu_use(self):
        """Compute processes on this container's GPUs that are not inside it. On a shared host another job can take a
        GPU of ours while it looks idle, between the agent's servers; a server started then gets a smaller memory pool,
        and one running then shares the compute. The GPUs are the container's label; a process is ours by its cgroup."""
        r = _run(["inspect", "-f", "{{.Id}}|{{index .Config.Labels \"" + LABEL + ".gpus\"}}", self.id], text=True)
        if r.returncode != 0:
            return []
        cid, uuids = (r.stdout.strip().split("|") + [""])[:2]
        mine = {u for u in uuids.split(",") if u and u != "<no value>"}
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        found = []
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 3 or parts[0] not in mine:
                continue
            try:
                if cid in Path(f"/proc/{parts[1]}/cgroup").read_text():
                    continue
                cmd = Path(f"/proc/{parts[1]}/cmdline").read_text().replace("\0", " ").strip()[:80]
            except FileNotFoundError:
                continue   # gone since nvidia-smi listed it: most often the sandbox's own server shutting down
            except OSError:
                cmd = "?"
            found.append(f"pid {parts[1]} ({parts[2]} MiB): {cmd}")
        return found

    def stop_keeping_filesystem(self):
        """`docker stop`: the GPU is released and the container's filesystem stays for `salvage` to commit later."""
        r = _run(["stop", "-t", "30", self.id], text=True, timeout=120)
        return r.returncode == 0

    def terminate(self):
        # `rm -f` can kill a multi-GPU container without immediately removing its metadata entry, leaving its GPU
        # label and writable layer behind; retry until `docker inspect` confirms removal.
        for attempt in range(5):
            _run(["rm", "-f", self.id])
            if _run(["inspect", self.id]).returncode != 0:
                return
            time.sleep(2 * (attempt + 1))
        print(f"[local] WARNING: container {self.id[:12]} could not be removed", file=sys.stderr, flush=True)

    def snapshot(self):
        if not self.alive():
            raise SandboxGone(f"container {self.id[:12]} is not running")
        r = _run(["inspect", "--size", "-f", "{{.SizeRw}}", self.id], text=True, timeout=600)
        layer = int(r.stdout.strip() or 0) if r.returncode == 0 and r.stdout.strip().isdigit() else 0
        free = shutil.disk_usage(_docker_root()).free
        if free - layer < SNAPSHOT_HEADROOM_B:
            raise SnapshotWontFit(f"the writable layer is {layer / 1e9:.1f} GB and the Docker disk has "
                                  f"{free / 1e9:.1f} GB free; committing would leave under "
                                  f"{SNAPSHOT_HEADROOM_B / 1e9:.0f} GB")
        run, stem = _snapshot_names(self.meta.get("run_id", "adhoc"))
        tag = f"{LABEL}/snapshot:{stem}-{int(time.time())}"
        r = _run(["commit", "--pause=false", "-c", f"LABEL {LABEL}.snapshot-of={run}", self.id, tag], text=True,
                 timeout=900)
        if r.returncode != 0:
            self._raise_if_gone(r.stderr.encode())
            raise RuntimeError(f"docker commit failed: {r.stderr.strip()[-300:]}")
        self._prune_snapshots(run, keep=tag)
        return tag

    @staticmethod
    def _prune_snapshots(run, keep, keep_n=2):
        """A 12-hour run snapshots every two minutes; keep the newest two, which is all resume ever reads."""
        r = _run(["images", "--filter", f"label={LABEL}.snapshot-of={run}", "--format", "{{.Repository}}:{{.Tag}}"],
                 text=True)
        tags = sorted((t for t in r.stdout.split() if t != keep), key=lambda t: t.rsplit("-", 1)[-1], reverse=True)
        for old in tags[keep_n - 1:]:
            _run(["rmi", old])


class LocalDockerBackend(Backend):
    name = "local"

    def __init__(self):
        self.last_meta = {}

    # ------------------------------------------------------------------ images
    def build(self, image):
        return self._ensure_image(image)

    def _ensure_image(self, image) -> str:
        if isinstance(image, str):
            return image                     # a snapshot tag or an image id: already built
        spec = ImageSpec.from_data(image)
        ensure_models(spec)
        tag = f"{LABEL}/task:{spec.digest()}"
        if _run(["image", "inspect", tag]).returncode == 0:
            return tag                       # same description, same bytes: the earlier build is this build
        ctx = Path(tempfile.mkdtemp(prefix="build-", dir=_state_dir()))
        write_context(spec, ctx)
        print(f"[local] building {tag} from {spec.base} ({len(spec.steps)} steps)", file=sys.stderr, flush=True)
        r = subprocess.run([_cli(), "build", "--label", f"{LABEL}.image=1", "-t", tag, str(ctx)])
        if r.returncode != 0:
            raise RuntimeError(f"image build failed ({tag}); the Dockerfile and context are kept in {ctx}")
        shutil.rmtree(ctx, ignore_errors=True)
        return tag

    # ------------------------------------------------------------------ GPUs
    def choose_gpus(self, resources: Resources):
        if not resources.gpu_type:
            return [], None
        allowed = {x.strip() for x in os.environ.get("SERVING_ENV_LOCAL_GPUS", "").split(",") if x.strip()}
        gpus = local_gpus()
        if not gpus:
            raise RuntimeError("the task needs a GPU and nvidia-smi found none on this host")
        taken = claimed_gpus()
        candidates = [g for g in gpus if (not allowed or g["index"] in allowed or g["uuid"] in allowed)]
        free = [g for g in candidates if g["uuid"] not in taken and not g["busy"]
                and g["memory_used_mib"] < FREE_MEMORY_MIB]
        mismatch = [g for g in free if not gpu_matches(resources.gpu_type, g["name"])]
        matching = [g for g in free if gpu_matches(resources.gpu_type, g["name"])]
        pick, note = matching[:resources.gpus], None
        if len(pick) < resources.gpus:
            have = sum(1 for g in candidates if gpu_matches(resources.gpu_type, g["name"]))
            if have >= resources.gpus and not env_flag("SERVING_ENV_ALLOW_GPU_MISMATCH"):
                # The host has enough of them; they are just in use right now. That is a wait, not an error.
                raise NoFreeGPU(f"{resources.gpus} x {resources.gpu_type} needed; {len(matching)} of {have} free now "
                                f"(the rest in use by other jobs or claimed by another sandbox)")
            if not env_flag("SERVING_ENV_ALLOW_GPU_MISMATCH"):
                names = sorted({g["name"] for g in gpus})
                raise RuntimeError(
                    f"this task is calibrated on {resources.gpus} x {resources.gpu_type}; this host has "
                    f"{len(matching)} free matching (GPUs here: {', '.join(names)}; free: {len(free)} of "
                    f"{len(candidates)}). A reward earned on another card is not comparable with the task's "
                    f"references. Set SERVING_ENV_ALLOW_GPU_MISMATCH=1 to run anyway (recorded in run.json).")
            pick = (matching + mismatch)[:resources.gpus]
            if len(pick) < resources.gpus:
                raise NoFreeGPU(f"need {resources.gpus} free GPU(s), found {len(free)} "
                                   f"(busy or claimed: {len(candidates) - len(free)})")
            note = (f"task GPU is {resources.gpu_type}; ran on {', '.join(g['name'] for g in pick)} -- "
                    f"NOT comparable with the task's references")
        return pick, note

    # ------------------------------------------------------------------ sandboxes
    def create(self, image, *, resources, timeout_s, entrypoint, env=None, secrets=None, run_id="adhoc",
               purpose="runs"):
        tag = self._ensure_image(image)
        # Only this run's own directory of the checkpoint store: the whole store holds every other run's saved
        # workspace (other agents' solutions), so mounting it would let one run read another's.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id) or ".." in run_id:
            raise ValueError(f"run_id {run_id!r} is not a plain directory name")
        ckpt = _state_dir() / "checkpoints" / run_id
        ckpt.mkdir(parents=True, exist_ok=True)
        name = f"{LABEL}-{purpose}-{re.sub(r'[^a-zA-Z0-9_.-]', '-', run_id)[:60]}-{_secrets.token_hex(3)}"
        mem_mb = int(resources.memory_mb)
        main = f"exec timeout -s TERM {int(timeout_s)} bash -c {shlex.quote(no_core(entrypoint))}"
        with _gpu_lock():
            gpus, mismatch = self.choose_gpus(resources)
            fd, env_file = tempfile.mkstemp(prefix="env-", dir=_state_dir())
            try:
                os.chmod(env_file, 0o600)
                with os.fdopen(fd, "w") as fh:
                    for k, v in {**(env or {}), "CKPT": CHECKPOINT_DIR, "RUN_ID": run_id,
                                 "NVIDIA_DRIVER_CAPABILITIES": "compute,utility", **(secrets or {})}.items():
                        if "\n" in str(v):
                            raise ValueError(f"environment value for {k} contains a newline")
                        fh.write(f"{k}={v}\n")
                args = ["run", "-d", "--init", "--name", name,
                        "--label", f"{LABEL}.run={run_id}", "--label", f"{LABEL}.purpose={purpose}",
                        "--label", f"{LABEL}.gpus={','.join(g['uuid'] for g in gpus)}",
                        "--cpus", str(resources.cpu), "--memory", f"{mem_mb}m",
                        "--shm-size", f"{min(mem_mb // 2, 64 * 1024)}m",
                        "--ulimit", "core=0",       # no core dumps, for docker-exec'd processes too (base.NO_CORE)
                        "-v", f"{ckpt}:{CHECKPOINT_DIR}/{run_id}", "--env-file", env_file, "--entrypoint", "bash"]
                for m in image_mounts(tag):
                    if not (Path(m["src"]) / ".complete").is_file():
                        raise RuntimeError(f"{tag} mounts {m['src']} at {m['dst']}, but that download is not on this "
                                           "host (or did not finish); build the task image here first")
                    args += ["-v", f"{m['src']}:{m['dst']}:ro"]
                if gpus:
                    args += ["--gpus", '"device=' + ",".join(g["uuid"] for g in gpus) + '"']
                # ncu reads the GPU's performance counters, which this host's driver keeps for admins
                # (RmProfilingAdminOnly). CAP_PERFMON does not reach them; only CAP_SYS_ADMIN does, and that is a wide
                # grant on a shared host, so a run asks for it by name and nothing gets it by default.
                if os.environ.get("SERVING_ENV_GPU_COUNTERS"):
                    args += ["--cap-add", "SYS_ADMIN"]
                r = _run([*args, tag, "-c", main], text=True)
            finally:
                os.unlink(env_file)          # the secrets are in the container's environment now, not on disk
        if r.returncode != 0:
            raise RuntimeError(f"docker run failed: {r.stderr.strip()[-500:]}")
        cid = r.stdout.strip()
        meta = {"backend": "local", "runtime": _cli(), "host": socket.gethostname(), "container": name,
                "image": tag, "run_id": run_id,
                "gpus": [{"index": g["index"], "uuid": g["uuid"], "name": g["name"]} for g in gpus]}
        if mismatch:
            meta["gpu_mismatch"] = mismatch
            print(f"[local] WARNING: {mismatch}", file=sys.stderr, flush=True)
        self.last_meta = meta
        return LocalSandbox(cid, meta)

    def image_exists(self, image):
        """Check whether a snapshot image still exists in the local Docker store (in case external `docker image prune`
        commands removed unused images)."""
        return isinstance(image, str) and _run(["image", "inspect", image], text=True).returncode == 0

    def release_snapshots(self, run_id):
        """`docker commit` layers hold everything the agent installed -- gigabytes on a real engagement -- and only
        `resume` ever reads them. Once the run is done, they go."""
        run, _ = _snapshot_names(run_id)
        r = _run(["images", "--filter", f"label={LABEL}.snapshot-of={run}", "--format", "{{.Repository}}:{{.Tag}}"],
                 text=True)
        for tag in r.stdout.split():
            _run(["rmi", tag])

    def salvage(self, sandbox_id, run_id, paths, dest) -> Optional[str]:
        """A container stopped by a host reboot or a daemon restart keeps its filesystem: the machine exactly as the
        agent left it, engine edits and installed packages included, and newer than the host's last sync. Commit it
        as the run's snapshot, copy the run's paths out of it, then remove it."""
        r = _run(["inspect", "-f", "{{.State.Status}}", sandbox_id], text=True)
        if r.returncode != 0 or r.stdout.strip() in ("running", "paused", "restarting", ""):
            return None
        r = _run(["inspect", "--size", "-f", "{{.SizeRw}}", sandbox_id], text=True, timeout=600)
        layer = int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else 0
        free = shutil.disk_usage(_docker_root()).free
        if free - layer < SNAPSHOT_HEADROOM_B:
            # Refuse rather than rebuild from the task image: the stopped container is the run's only full state.
            raise SnapshotWontFit(f"resuming commits the stopped container ({layer / 1e9:.1f} GB) and the Docker disk "
                                  f"has {free / 1e9:.1f} GB free; free some space and resume again")
        run, stem = _snapshot_names(run_id)
        tag = f"{LABEL}/snapshot:{stem}-{int(time.time())}"
        r = _run(["commit", "-c", f"LABEL {LABEL}.snapshot-of={run}", sandbox_id, tag], text=True, timeout=1800)
        if r.returncode != 0:
            print(f"[local] could not commit stopped container {sandbox_id[:12]}: {r.stderr.strip()[-300:]}",
                  file=sys.stderr, flush=True)
            return None
        for remote in paths:
            local = Path(dest) / remote.lstrip("/")
            local.mkdir(parents=True, exist_ok=True)
            _run(["cp", "-q", f"{sandbox_id}:{remote}/.", str(local)], timeout=1800)
        LocalSandbox._prune_snapshots(run, keep=tag)
        _run(["rm", "-f", sandbox_id])
        return tag

    def restart_stopped(self, sandbox_id) -> Optional[Sandbox]:
        """Start a stopped container again where it stands, when the GPUs it was created with are free. Its filesystem
        is the machine exactly as the agent left it, and starting it costs no disk, where `salvage` must first commit
        its layer. None if it is not stopped, or a GPU of its is now someone else's: then `salvage` moves it."""
        r = _run(["inspect", "-f", "{{.State.Status}}|{{index .Config.Labels \"" + LABEL + ".gpus\"}}", sandbox_id],
                 text=True)
        status, uuids = (r.stdout.strip().split("|") + [""])[:2] if r.returncode == 0 else ("", "")
        if status not in ("exited", "created"):
            return None
        uuids = [u for u in uuids.split(",") if u and u != "<no value>"]
        allowed = {u.strip() for u in os.environ.get("SERVING_ENV_LOCAL_GPUS", "").split(",") if u.strip()}
        with _gpu_lock():
            gpus = {g["uuid"]: g for g in local_gpus()}
            taken = [u for u in uuids if u in claimed_gpus() or u not in gpus or gpus[u]["busy"]
                     or gpus[u]["memory_used_mib"] >= FREE_MEMORY_MIB
                     or (allowed and u not in allowed and gpus[u]["index"] not in allowed)]
            if taken:
                print(f"[local] not restarting {sandbox_id[:12]} in place: its GPU {', '.join(taken)} is not free",
                      file=sys.stderr, flush=True)
                return None
            r = _run(["start", sandbox_id], text=True, timeout=300)
        if r.returncode != 0:
            print(f"[local] could not start {sandbox_id[:12]}: {r.stderr.strip()[-300:]}", file=sys.stderr, flush=True)
            return None
        return self.attach(sandbox_id)

    def attach(self, sandbox_id) -> Optional[Sandbox]:
        sb = LocalSandbox(sandbox_id)
        if not sb.alive():
            return None
        r = _run(["inspect", "-f", "{{index .Config.Labels \"" + LABEL + ".run\"}}", sandbox_id], text=True)
        sb.meta.update({"backend": "local", "runtime": _cli(), "host": socket.gethostname(),
                        "run_id": r.stdout.strip() or "adhoc"})
        return sb

    def describe(self):
        return dict(self.last_meta) or {"backend": "local", "runtime": _cli(), "host": socket.gethostname()}
