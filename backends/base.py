"""The execution-backend interface: where a task machine runs, and the handful of things the runner does to it.

The runner (runner/run.py) and the maintainer tools (envs/*/tools/reference_run.py) never talk to a cloud or a
container runtime directly. They ask a Backend for a Sandbox and then only ever:

    exec          run a bash command, optionally feeding it stdin bytes, get (returncode, stdout, stderr)
    alive         is it still there
    terminate     release it (and its GPU)
    snapshot      freeze its filesystem into an image reference a later `create` can start from
    attach        (backend) find a sandbox again by id, for `run.py resume`

Everything a backend knows about "the machine went away" -- Modal's preemption messages, a container that
exited -- is folded into ONE exception, SandboxGone, raised from exec/snapshot. The runner's whole recovery
path (checkpoint, rebuild, replay) keys on it and on nothing backend-specific.

An image is described as plain data by the environment (see ImageSpec) so that envs/ imports neither Modal
nor this package: the environment says what the machine must contain, each backend decides how to build it.
"""
import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

CHECKPOINT_DIR = "/checkpoint"   # every backend mounts storage here that outlives the sandbox

# Disable core dumps inside sandboxes. A crashed serving scheduler can write tens of GB per core file into its
# working directory, exhausting shared container storage and causing subsequent starts or JIT compilations to fail
# with ENOSPC. `ulimit -c 0` sets both soft and hard limits and is inherited by every child process.
NO_CORE = "ulimit -c 0 2>/dev/null; "


def no_core(cmd: str) -> str:
    return NO_CORE + cmd


class NoFreeGPU(RuntimeError):
    """Every matching GPU is currently in use (by an external workload or another sandbox). Callers that can wait
    (reference sweeps, the runner) retry until a device becomes available."""


class SandboxGone(Exception):
    """The sandbox stopped answering: preempted, timed out, terminated, or its container exited."""


class SnapshotWontFit(RuntimeError):
    """A snapshot would copy the sandbox's whole writable layer onto a disk without room for it. Committing anyway can
    fill the disk every other container on the host writes to."""


@dataclass
class ExecResult:
    returncode: int
    stdout: bytes
    stderr: bytes

    @property
    def text(self) -> str:
        return self.stdout.decode(errors="replace")


@dataclass
class Resources:
    gpu_type: str            # the task's GPU, e.g. "L40S"; "" for a CPU-only machine
    gpus: int = 1
    cpu: float = 4
    memory_mb: int = 16384


# ------------------------------------------------------------------ the image, as data

@dataclass
class ImageSpec:
    """What the task machine must contain, in order. Steps are dicts, one key each kind:

        {"run": "shell command"}                       executed at build time, in order
        {"copy": "/host/path", "to": "/in/image", "ignore": ["__pycache__", "*.pyc"]}   a file or a directory
        {"env": {"KEY": "value"}}                      baked into the image's environment
        {"model": "org/repo", "revision": "<sha>", "to": "/models/X"}   Hugging Face weights, pinned

    Weights are their own kind of step because they are the one thing that is large, immutable and identical
    wherever it is pinned: Modal bakes them into a layer (the same download command it always ran), the local
    backend keeps one copy per revision on the host and mounts it read-only rather than writing tens of GB into
    every image, snapshot and rebuild. A backend that cannot build a step must refuse, not skip."""
    base: str
    steps: list = field(default_factory=list)

    def run(self, *cmds):
        self.steps.extend({"run": c} for c in cmds)
        return self

    def copy(self, src, dst, ignore=None):
        self.steps.append({"copy": str(src), "to": dst, "ignore": list(ignore or [])})
        return self

    def env(self, values: dict):
        self.steps.append({"env": dict(values)})
        return self

    def model(self, repo, revision, to):
        self.steps.append({"model": repo, "revision": revision, "to": to})
        return self

    @classmethod
    def from_data(cls, data) -> "ImageSpec":
        if isinstance(data, ImageSpec):
            return data
        spec = cls(base=data["base"], steps=list(data.get("steps", [])))
        spec.validate()
        return spec

    def to_data(self) -> dict:
        return {"base": self.base, "steps": self.steps}

    def validate(self):
        for i, s in enumerate(self.steps):
            kinds = {"run", "copy", "env", "model"} & set(s)
            if len(kinds) != 1:
                raise ValueError(f"image step {i} must have exactly one of run/copy/env/model: {s}")
            if "model" in s and not (s.get("revision") and s.get("to")):
                raise ValueError(f"image step {i}: a model step needs a pinned revision and a path: {s}")
            if "copy" in s and not Path(s["copy"]).exists():
                raise ValueError(f"image step {i} copies {s['copy']}, which does not exist on this host")

    def digest(self) -> str:
        """Content hash of the whole description, including the bytes of every copied file. Two specs with the
        same digest build the same image, which is what lets a backend reuse a build instead of repeating it."""
        h = hashlib.sha256(json.dumps({"base": self.base}, sort_keys=True).encode())
        for s in self.steps:
            h.update(json.dumps(s, sort_keys=True).encode())
            if "copy" in s:
                _hash_path(h, Path(s["copy"]), s.get("ignore") or [])
        return h.hexdigest()[:16]


def _hash_path(h, path: Path, ignore):
    import fnmatch

    def skipped(p: Path):
        return any(fnmatch.fnmatch(part, pat) for part in p.parts for pat in ignore)

    if path.is_file():
        h.update(path.read_bytes())
        return
    for p in sorted(path.rglob("*")):
        if p.is_file() and not skipped(p.relative_to(path)):
            h.update(str(p.relative_to(path)).encode())
            h.update(p.read_bytes())


def model_download_command(step) -> str:
    """Build-time download command for a model step, kept deterministic so baked-weight layers hit Modal's image cache."""
    return ("python3 -c \"from huggingface_hub import snapshot_download; "
            f"snapshot_download('{step['model']}', revision='{step['revision']}', local_dir='{step['to']}')\"")


ImageRef = Union[ImageSpec, dict, str]   # a spec to build, or a snapshot reference returned by Sandbox.snapshot()


# ------------------------------------------------------------------ the interface

class Sandbox:
    id: str = ""
    meta: dict = None        # what to record about where it ran (backend, host, GPUs); set per instance

    def exec(self, cmd: str, *, timeout: Optional[float] = 600, stdin: Optional[bytes] = None,
             stream=None) -> ExecResult:
        """Run `bash -c cmd`. `stream`, if given, is called with each stdout line (text) as it arrives -- the
        full output is still returned. A timeout returns (it does not raise); a vanished sandbox raises
        SandboxGone."""
        raise NotImplementedError

    def alive(self) -> bool:
        raise NotImplementedError

    def terminate(self) -> None:
        raise NotImplementedError

    def snapshot(self) -> str:
        """Freeze the filesystem; return a reference `Backend.create(image=...)` accepts."""
        raise NotImplementedError

    def stop_keeping_filesystem(self) -> bool:
        """Stop the sandbox, freeing its GPU, but keep its filesystem for `Backend.salvage`. False where a stopped
        sandbox does not survive (a cloud sandbox), so the caller terminates it as usual."""
        return False

    def foreign_gpu_use(self) -> list:
        """Processes of another job on this sandbox's GPUs, as short descriptions. Empty where the backend gives each
        sandbox its own machine (a cloud sandbox), or nothing else is there."""
        return []


class Backend:
    name: str = ""

    def create(self, image: ImageRef, *, resources: Resources, timeout_s: float, entrypoint: str,
               env: Optional[dict] = None, secrets: Optional[dict] = None, run_id: str = "adhoc",
               purpose: str = "runs") -> Sandbox:
        """Start a sandbox running `entrypoint` (a bash script, the sandbox's main process) with `/checkpoint`
        mounted. `env` is plain configuration; `secrets` must reach the process environment without passing
        through a command line or a log. Returns as soon as the sandbox exists -- the caller waits for the GPU."""
        raise NotImplementedError

    def attach(self, sandbox_id: str) -> Optional[Sandbox]:
        """The sandbox with this id if it still exists, else None."""
        raise NotImplementedError

    def restart_stopped(self, sandbox_id: str) -> Optional[Sandbox]:
        """A stopped sandbox started again in place, its filesystem as the agent left it, when the hardware it was
        created with is free. None where the backend cannot (the default), or it is not stopped."""
        return None

    def salvage(self, sandbox_id: str, run_id: str, paths, dest) -> Optional[str]:
        """A sandbox that stopped but whose filesystem survives (a local container after a host reboot): copy `paths`
        out of it into `dest` and return an image of its filesystem to resume from. None where nothing survives."""
        return None

    def build(self, image: ImageRef) -> None:
        """Build (or fetch from cache) without starting anything. Optional; create() builds on demand."""

    def image_exists(self, image) -> bool:
        """Whether a snapshot image a run recorded is still there to start from. Optional: True where the platform keeps
        its own snapshots (Modal) or cannot say."""
        return True

    def release_snapshots(self, run_id: str) -> None:
        """A run is done: its resume snapshots are no longer needed. Optional; a platform that manages its own
        snapshot storage (Modal) does nothing here."""

    def describe(self) -> dict:
        """What to record in run.json about where this ran."""
        return {"name": self.name}


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")
