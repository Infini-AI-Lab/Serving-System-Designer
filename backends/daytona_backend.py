"""Daytona: GPU sandboxes in Daytona's cloud (H100, H200, B300, RTX Pro 6000, RTX 4090/5090, MI355X).

    SERVING_ENV_BACKEND=daytona   or   get_backend("daytona")

The API key comes from DAYTONA_API_KEY, else from `.daytona` at the repo root (git-ignored, mode 600). It is read
by this process only and never put on a command line or in a sandbox.

How the interface maps onto Daytona:
  image    DAYTONA_IMAGE picks how the spec becomes the sandbox's filesystem:
             flat    (default) a multi-stage Dockerfile: the spec built on its base, then `FROM scratch` +
                     `COPY --from=build / /` -- ONE layer -- with the base image's ENV, WORKDIR and ENTRYPOINT (read
                     from its registry config) re-declared, then the spec's own env. Daytona's GPU sandboxes fail to
                     start from an image with more than 70 layers ("unknown or invalid runtime name: kata-clh"), and
                     `lmsysorg/sglang:v0.5.20-cu130` alone has 70 layers, so any extra step or runtime snapshot
                     exceeds the limit. Built once and cached by Daytona for 24 h.
             setup   the bare base image, and the steps applied inside the sandbox at every create (~2 min).
             layers  the plain declarative image, one layer per step (only under 70 layers in total).
  create   one ephemeral GPU sandbox, labelled with the run and its purpose, with a TTL (timeout + 30 min) so a
           crashed caller cannot leak a GPU, and the entrypoint started as the sandbox's main background command.
  exec     every command in its own session and its own `bash -c` subshell -- in a Daytona session `exit` ends the
           session's shell and the command never reports an exit code -- with the timeout enforced inside the
           sandbox (`timeout -k`), stdout and stderr kept apart, and stdout streamed while it runs.
  stdin    Daytona has no stdin for a command: the bytes are uploaded to a file and redirected in.
  no-GPU   "no capacity" from Daytona is NoFreeGPU, so the reference and the runner wait for one.
  /checkpoint  a Daytona Volume (S3-backed, mountpoint-s3) mounted at /checkpoint, scoped to the run (subpath = run
           id): what the runner flushes there outlives the sandbox, as Modal's NetworkFileSystem does.
Periodic filesystem snapshots stay off (the runner skips them here): snapshotting a multi-ten-GB sandbox takes roughly
half an hour, which is too slow for every-2-minute resume checkpoints. Resume on Daytona starts from the cached flat
image plus `/checkpoint` and the runner's host-side state sync.
"""
import atexit
import io
import math
import json
import os
import re
import tarfile
import shlex
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Optional

from .base import (no_core, CHECKPOINT_DIR, Backend, ExecResult, ImageSpec, NoFreeGPU, Resources, Sandbox, SandboxGone,
                   model_download_command)

REPO = Path(__file__).resolve().parents[1]
KEY_FILE = REPO / ".daytona"
LABEL = "serving-env"
VOLUME = "serving-env-checkpoints"
POLL_S = 1.0
STREAM_EVERY_S = 2.0
GONE_MARKERS = ("not found", "is not started", "destroyed", "deleted", "stopped", "sandbox is not running",
                "spot preemption", "evicted")
# Spot (preemptible) GPUs, for the agent's phase only: DAYTONA_SPOT=1. Daytona evicts a spot sandbox without notice
# when an on-demand one needs the GPU, and refuses a spot create outright when none is free; after
# DAYTONA_SPOT_FALLBACK_MIN minutes of refusals the run takes an on-demand GPU instead. Measurements (the reference,
# acceptance) are never spot: an eviction mid-measurement voids the numbers. SE_PERIODIC_CKPT_S tells the sandbox's
# main process to save its state every so often, since no eviction warning ever comes (see runner PREEMPT_TRAP).
SPOT_PURPOSES = ("agent",)
SPOT_CKPT_S = 120
_SPOT_REFUSED_SINCE = {}
NO_CAPACITY_MARKERS = ("no available", "capacity", "insufficient", "not enough", "no runner", "unavailable gpu",
                       "no gpu")

# Our GPU names -> Daytona's. Daytona's H200 is an H200 (141 GB); an "H200 NVL" engagement maps to it, but it is
# not the same card (power, interconnect), so a reference measured on one is not the other's.
_GPU_NAMES = {"H100": "H100", "H200": "H200", "H200NVL": "H200", "B300": "B300", "RTXPRO6000": "RTX_PRO_6000",
              "RTX4090": "RTX_4090", "RTX5090": "RTX_5090", "MI355X": "MI355X"}
GPU_TYPES = ("H100", "H200", "B300", "RTX-PRO-6000", "RTX-4090", "RTX-5090", "MI355X")


def api_key() -> str:
    """DAYTONA_API_KEY, else the repo's `.daytona` file -- unless DAYTONA_NO_KEY_FILE is set: the console sets it,
    so an engagement runs on the customer's key only and never falls back to this checkout's."""
    key = os.environ.get("DAYTONA_API_KEY", "").strip()
    if not key and KEY_FILE.is_file() and not os.environ.get("DAYTONA_NO_KEY_FILE"):
        key = KEY_FILE.read_text().strip()
    if not key:
        raise RuntimeError(f"no Daytona API key: set DAYTONA_API_KEY or put it in {KEY_FILE}")
    return key


def _client():
    from daytona import Daytona, DaytonaConfig
    return Daytona(DaytonaConfig(api_key=api_key()))


def check_key(key: str) -> dict:
    """Whether Daytona accepts this API key: one cheap authenticated call (list the volumes). Never returns the key."""
    try:
        from daytona import Daytona, DaytonaConfig
        vols = Daytona(DaytonaConfig(api_key=key)).volume.list()
        return {"ok": True, "detail": f"key accepted ({len(vols)} volume{'s' if len(vols) != 1 else ''} in the organization)"}
    except Exception as e:  # noqa: BLE001
        msg = " ".join(str(e).split())[:200]
        return {"ok": False, "detail": msg or type(e).__name__}


def gpu_type(name: str):
    from daytona import GpuType
    key = name.upper().replace("NVIDIA", "").replace(" ", "").replace("-", "").replace("_", "")
    if key not in _GPU_NAMES:
        raise RuntimeError(f"Daytona has no GPU {name!r}; one of {', '.join(GPU_TYPES)}")
    return getattr(GpuType, _GPU_NAMES[key])


class DaytonaSandbox(Sandbox):
    can_snapshot = False             # the runner skips its periodic snapshots on this backend

    def __init__(self, sb, run_id=""):
        self.sb = sb
        self.id = sb.id
        self.preemptible = bool(getattr(sb, "spot", False))
        self.meta = {"backend": "daytona", "run_id": run_id, "cpu": sb.cpu, "memory_gb": sb.memory,
                     "disk_gb": sb.disk, "gpus": sb.gpu, "spot": self.preemptible}

    def eviction(self):
        """When Daytona evicted this spot sandbox (readable for 24 h after), or None."""
        try:
            self.sb.refresh_data()
        except Exception as e:  # noqa: BLE001
            m = re.search(r"evicted by spot preemption at (\S+)", str(e))
            return m.group(1) if m else None
        return getattr(self.sb, "spot_evicted_at", None)

    def _gone(self, exc) -> bool:
        if any(m in str(exc).lower() for m in GONE_MARKERS):
            return True
        return not self.alive()

    def exec(self, cmd, *, timeout=600, stdin=None, stream=None):
        """Run `bash -c cmd`. Redirect stdout and stderr to files inside the sandbox rather than to the session pipe:
        any background daemon spawned by the command would otherwise inherit the pipe and cause Daytona to treat the
        foreground command as still running until timeout. Streaming tails the output file."""
        from daytona import SessionExecuteRequest
        proc = self.sb.process
        sid = f"x{uuid.uuid4().hex[:12]}"
        out_f, err_f = f"/tmp/.se-{sid}.out", f"/tmp/.se-{sid}.err"
        cmd = no_core(cmd)
        inner = cmd
        try:
            if stdin is not None:
                path = f"/tmp/.serving-env-stdin-{sid}"
                self.sb.fs.upload_file(stdin, path)
                inner = f"bash -c {shlex.quote(cmd)} < {path}; rc=$?; rm -f {path}; exit $rc"
            # A subshell, so `exit` in the command ends it and not the session's shell; the timeout runs in the
            # sandbox (as on the local backend), so a slow command cannot outlive what the caller asked for.
            run = f"timeout -k 10 {int(timeout)} bash -c {shlex.quote(inner)}" if timeout else \
                f"bash -c {shlex.quote(inner)}"
            full = f"{run} > {out_f} 2> {err_f} < /dev/null"
            proc.create_session(sid)
            cid = proc.execute_session_command(sid, SessionExecuteRequest(command=full, run_async=True)).cmd_id
            deadline = time.time() + (timeout + 120 if timeout else 10 ** 9)
            sent, last_stream, code = 0, 0.0, None
            while True:
                code = proc.get_session_command(sid, cid).exit_code
                if stream is not None and (code is not None or time.time() - last_stream > STREAM_EVERY_S):
                    new_bytes = self._tail(out_f, sent)
                    text = new_bytes.decode(errors="replace")
                    upto = len(text) if code is not None else text.rfind("\n") + 1
                    for line in text[:upto].splitlines(keepends=True):
                        stream(line)
                    sent += len(text[:upto].encode())
                    last_stream = time.time()
                if code is not None:
                    break
                if time.time() > deadline:          # the in-sandbox timeout should have fired long before
                    code = 124
                    break
                time.sleep(POLL_S)
            out, err = self._read(out_f), self._read(err_f)
            return ExecResult(int(code), out, err)
        except SandboxGone:
            raise
        except Exception as e:  # noqa: BLE001
            if self._gone(e):
                raise SandboxGone(f"{type(e).__name__}: {e}") from e
            raise
        finally:
            try:
                proc.delete_session(sid)
                self.sb.process.exec(f"rm -f {out_f} {err_f}", timeout=30)
            except Exception:  # noqa: BLE001
                pass

    def _read(self, path) -> bytes:
        try:
            data = self.sb.fs.download_file(path)
            return data if isinstance(data, bytes) else (data or b"")
        except Exception:  # noqa: BLE001
            return b""

    def _tail(self, path, offset) -> bytes:
        """Bytes of `path` from `offset` on (at most 1 MB a poll)."""
        r = self.sb.process.exec(f"tail -c +{offset + 1} {path} 2>/dev/null | head -c 1048576", timeout=30)
        return (r.result or "").encode()

    def alive(self):
        try:
            self.sb.refresh_data()
            if getattr(self.sb, "spot_evicted_at", None):
                return False
            return str(getattr(self.sb.state, "value", self.sb.state)).lower() == "started"
        except Exception:  # noqa: BLE001
            return False

    def terminate(self):
        try:
            self.sb.delete()
        except Exception as e:  # noqa: BLE001
            if "not found" not in str(e).lower():
                raise

    def snapshot(self):
        raise NotImplementedError("Daytona GPU sandboxes are not snapshotted (each one would pause the sandbox)")


_STAGING_DIRS = []
atexit.register(lambda: [shutil.rmtree(d, ignore_errors=True) for d in _STAGING_DIRS])


def _clean_staging():
    while _STAGING_DIRS:
        shutil.rmtree(_STAGING_DIRS.pop(), ignore_errors=True)


class DaytonaBackend(Backend):
    name = "daytona"

    def image(self, ref):
        """An ImageSpec -> a declarative daytona.Image. Directories are copied through a staging dir so each copy
        step's ignore patterns apply (Image.add_local_dir has none)."""
        from daytona import Image
        if isinstance(ref, str):
            raise RuntimeError("the Daytona backend has no snapshot images; resume is not supported here")
        spec = ImageSpec.from_data(ref)
        img = Image.base(spec.base)
        stage = Path(tempfile.mkdtemp(prefix="serving-env-daytona-"))
        _STAGING_DIRS.append(stage)
        for i, s in enumerate(spec.steps):
            if "run" in s:
                img = img.run_commands(s["run"])
            elif "model" in s:
                img = img.run_commands(model_download_command(s))        # baked in, as on Modal (public repos)
            elif "env" in s:
                img = img.env({k: str(v) for k, v in s["env"].items()})
            else:
                src = Path(s["copy"])
                if src.is_dir():
                    dst = stage / f"s{i}"
                    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(*(s.get("ignore") or [])), symlinks=True)
                    img = img.add_local_dir(dst, s["to"])
                else:
                    img = img.add_local_file(src, s["to"])
        return img

    def flat_image(self, spec):
        """The spec as a single-layer image (see the module docstring, `flat`)."""
        from daytona import Image
        ctx = Path(tempfile.mkdtemp(prefix="serving-env-daytona-flat-"))
        _STAGING_DIRS.append(ctx)
        lines = [f"FROM {spec.base} AS build"]
        envs = {}
        for i, s in enumerate(spec.steps):
            if "run" in s:
                if "\n" in s["run"]:
                    lines.append(f"RUN <<'SERVING_ENV_STEP'\n{s['run']}\nSERVING_ENV_STEP")
                else:
                    lines.append(f"RUN {s['run']}")
            elif "model" in s:
                lines.append(f"RUN mkdir -p {s['to']} && {model_download_command(s)}")
            elif "env" in s:
                # In the build stage too, at its place: a later RUN may read it (the agent's install.sh reads
                # AGENT_CONFIG). The final stage declares them all again, since `FROM scratch` drops them.
                for k, v in s["env"].items():
                    lines.append(f'ENV {k}="{_esc(v)}"')
                envs.update({k: str(v) for k, v in s["env"].items()})
            else:
                src, name = Path(s["copy"]), f"s{i}"
                if src.is_dir():
                    shutil.copytree(src, ctx / name, ignore=shutil.ignore_patterns(*(s.get("ignore") or [])),
                                    symlinks=True)
                    lines.append(f"COPY {name}/ {s['to'].rstrip('/') or '/'}/")
                else:
                    shutil.copy2(src, ctx / name)
                    lines.append(f"COPY {name} {s['to']}")
        cfg = base_config(spec.base)
        lines += ["", "FROM scratch", "COPY --from=build / /"]
        merged = dict(e.partition("=")[::2] for e in cfg.get("Env") or [])    # the base's env, then the spec's
        merged.update(envs)
        for k, v in merged.items():
            lines.append(f'ENV {k}="{_esc(v)}"')
        if cfg.get("WorkingDir"):
            lines.append(f"WORKDIR {cfg['WorkingDir']}")
        if cfg.get("Entrypoint"):
            import json
            lines.append(f"ENTRYPOINT {json.dumps(cfg['Entrypoint'])}")
        (ctx / "Dockerfile").write_text("\n".join(lines) + "\n")
        return Image.from_dockerfile(ctx / "Dockerfile", strict_context=True)

    def create(self, image, *, resources: Resources, timeout_s, entrypoint, env=None, secrets=None,
               run_id="adhoc", purpose="runs"):
        from daytona import CreateSandboxFromImageParams
        from daytona import Resources as DResources
        # A GPU sandbox is sized by Daytona per GPU (16 vCPUs, 192 GB RAM, 512 GB disk each); asking for other
        # sizes can be refused, so only a CPU-only sandbox names its CPU and memory.
        if resources.gpu_type:
            res = DResources(gpu=resources.gpus, gpu_type=[gpu_type(resources.gpu_type)])
        else:
            res = DResources(cpu=max(1, int(resources.cpu)), memory=max(1, math.ceil(resources.memory_mb / 1024)))
        token = uuid.uuid4().hex                # finds this sandbox again if the create call loses its connection
        spot = bool(resources.gpu_type) and purpose in SPOT_PURPOSES and _spot_requested()
        if spot and run_id in _SPOT_REFUSED_SINCE:
            waited = time.time() - _SPOT_REFUSED_SINCE[run_id]
            if waited > float(os.environ.get("DAYTONA_SPOT_FALLBACK_MIN", 20)) * 60:
                print(f"[daytona] no spot {resources.gpu_type} for {waited / 60:.0f} min: taking an on-demand one",
                      flush=True)
                spot = False
        if spot:
            env = {**(env or {}), "SE_PERIODIC_CKPT_S": str(SPOT_CKPT_S)}
        mode = os.environ.get("DAYTONA_IMAGE", "flat").strip().lower()
        built = mode != "setup"
        spec = ImageSpec.from_data(image)
        from daytona import Image
        img = (self.flat_image(spec) if mode == "flat" else self.image(image)) if built else Image.base(spec.base)
        key = _image_key(image)
        if built and _build_nonce(key):
            img = img.env({"SERVING_ENV_BUILD_NONCE": _build_nonce(key)})
        spec_env = {} if built else {k: str(v) for st in spec.steps if "env" in st for k, v in st["env"].items()}
        params = CreateSandboxFromImageParams(
            image=img, resources=res,
            env_vars={**spec_env, **(env or {}), **(secrets or {}), "CKPT": CHECKPOINT_DIR, "RUN_ID": run_id},
            labels={f"{LABEL}.run": run_id, f"{LABEL}.purpose": purpose, f"{LABEL}.create": token},
            ephemeral=True, auto_stop_interval=0, spot=spot or None,
            ttl_minutes=int(timeout_s // 60) + 30)        # a crashed caller cannot leak a GPU past this
        client = _client()
        params.volumes = [_checkpoint_mount(client, run_id)]
        # Until `create` returns a handle, the sandbox is addressable only by its create token. Any early exit --
        # an exception, transient 5xx error, or SIGTERM -- must delete sandboxes matching that token so in-flight
        # creations do not leak GPUs when the caller retries or moves to the next load.
        for attempt in (1, 2):
            PENDING.add(token)
            try:
                try:
                    sb = client.create(params, timeout=3600, on_snapshot_create_logs=_build_log)
                except Exception as e:  # noqa: BLE001
                    if any(m in str(e).lower() for m in NO_CAPACITY_MARKERS) or (spot and "spot" in str(e).lower()):
                        if spot:
                            _SPOT_REFUSED_SINCE.setdefault(run_id, time.time())
                        raise NoFreeGPU(f"Daytona has no {resources.gpus} x {'spot ' if spot else ''}"
                                        f"{resources.gpu_type} free now: {e}"[:300]) from e
                    # The build of a new image (a 40 GB base pulled onto a fresh runner) can outlast the SDK's log
                    # stream: the call fails while Daytona goes on building. Find the sandbox by its label and wait.
                    sb = _await_created(client, token, e)
                break
            except BaseException as e:
                _delete_by_token(client, token)
                # Cancelling an image build mid-flight (by deleting its sandbox while building) leaves that exact cache
                # key stuck in a "context canceled" state on Daytona; attach a fresh build nonce so retries and future
                # creates build under a clean cache key.
                if attempt == 1 and built and isinstance(e, Exception) and "context canceled" in str(e).lower():
                    nonce = _renew_build_nonce(key)
                    print(f"[daytona] this image's build on Daytona was cancelled earlier and is stuck; rebuilding it "
                          f"under a new cache key ({nonce})", flush=True)
                    params.image = img.env({"SERVING_ENV_BUILD_NONCE": nonce})
                    token = uuid.uuid4().hex
                    params.labels = {**params.labels, f"{LABEL}.create": token}
                    continue
                raise
            finally:
                PENDING.discard(token)
        _clean_staging()
        _SPOT_REFUSED_SINCE.pop(run_id, None)
        box = DaytonaSandbox(sb, run_id)
        try:
            if not built:
                _apply_steps(box, spec)
            # The entrypoint is the sandbox's main process: started once, in the background, in its own session.
            from daytona import SessionExecuteRequest
            sb.process.create_session("main")
            sb.process.execute_session_command(
                "main", SessionExecuteRequest(command=f"bash -c {shlex.quote(no_core(entrypoint))}", run_async=True))
            gpus = box.exec("nvidia-smi --query-gpu=index,name --format=csv,noheader 2>/dev/null", timeout=60).text
            box.meta["gpus"] = [{"index": l.split(",")[0].strip(), "name": l.split(",", 1)[1].strip()}
                                for l in gpus.splitlines() if "," in l]
        except BaseException:
            box.terminate()
            raise
        return box

    def attach(self, sandbox_id) -> Optional[Sandbox]:
        try:
            box = DaytonaSandbox(_client().get(sandbox_id))
        except Exception:  # noqa: BLE001
            return None
        return box if box.alive() else None

    def build(self, image):
        """Nothing ahead of time: Daytona builds on the first create and caches per runner for 24 h, so a build on
        some other (CPU) machine would not spare the GPU sandbox anything. This only checks the spec converts."""
        self.image(image)

    def describe(self):
        return {"name": self.name}


_BASE_CONFIGS = {}


def base_config(ref):
    """The base image's config (Env, WorkingDir, Entrypoint) from its registry manifest -- what `FROM scratch` drops
    and the flat image has to declare again. Read with the local docker CLI (`buildx imagetools`), no pull."""
    if ref not in _BASE_CONFIGS:
        import json
        import subprocess
        out = subprocess.run(["docker", "buildx", "imagetools", "inspect", ref, "--format", "{{json .Image}}"],
                             capture_output=True, text=True, timeout=120)
        if out.returncode != 0:
            raise RuntimeError(f"cannot read the config of {ref}: {out.stderr[-300:]}")
        d = json.loads(out.stdout)
        img = d if "config" in d else d.get("linux/amd64", next(iter(d.values()), {}))
        _BASE_CONFIGS[ref] = img.get("config") or {}
    return _BASE_CONFIGS[ref]


def _esc(v):
    return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")


def _checkpoint_mount(client, run_id):
    """The run's own directory of the shared checkpoint volume, at /checkpoint."""
    from daytona import VolumeMount
    vol = client.volume.get(VOLUME, create=True)
    for _ in range(60):
        if str(getattr(vol.state, "value", vol.state)).lower() == "ready":
            break
        time.sleep(5)
        vol = client.volume.get(VOLUME)
    sub = "".join(c if c.isalnum() or c in "-_." else "_" for c in run_id) or "adhoc"
    return VolumeMount(volume_id=vol.id, mount_path=CHECKPOINT_DIR, subpath=sub)


def _apply_steps(box, spec):
    """The image's steps, in order, inside a sandbox started from the bare base image."""
    t0 = time.time()
    for i, s in enumerate(spec.steps):
        if "run" in s:
            r = box.exec(s["run"], timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(f"setup step {i} failed ({r.returncode}): {s['run'][:120]}\n"
                                   f"{(r.stderr or r.stdout)[-800:].decode(errors='replace')}")
        elif "model" in s:
            cmd = model_download_command(s)
            tok = os.environ.get("HF_TOKEN", "").strip()
            if tok:      # through a file, removed at once: never in the agent's environment or on a command line
                path = f"/tmp/.hf-{uuid.uuid4().hex[:8]}"
                box.sb.fs.upload_file(tok.encode(), path)
                cmd = f"HF_TOKEN=$(cat {path}); rm -f {path}; export HF_TOKEN; {cmd}"
            r = box.exec(f"mkdir -p {shlex.quote(s['to'])} && {cmd}", timeout=3600)
            if r.returncode != 0:
                raise RuntimeError(f"weights download failed ({r.returncode}): "
                                   f"{(r.stderr or r.stdout)[-800:].decode(errors='replace')}")
        elif "copy" in s:
            src, buf = Path(s["copy"]), io.BytesIO()
            ignore = shutil.ignore_patterns(*(s.get("ignore") or []))
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                if src.is_dir():
                    def flt(ti, root=src):
                        rel = Path(ti.name)
                        parts = rel.parts
                        return None if parts and ignore(str(root), [parts[-1]]) else ti
                    tar.add(src, arcname=s["to"].lstrip("/").rstrip("/") or ".", filter=flt)
                else:
                    tar.add(src, arcname=s["to"].lstrip("/"))
            r = box.exec("tar xzf - -C / --no-same-owner", stdin=buf.getvalue(), timeout=1800)
            if r.returncode != 0:
                raise RuntimeError(f"upload of {src} failed: {r.stderr[-400:].decode(errors='replace')}")
    print(f"[daytona] {len(spec.steps)} setup steps applied in the sandbox in {time.time() - t0:.0f}s", flush=True)


NONCE_FILE = Path(os.environ.get("SERVING_ENV_DAYTONA_NONCES", "~/.cache/serving-env/daytona-build-nonces.json")).expanduser()


def _image_key(image):
    import hashlib
    return hashlib.sha256(json.dumps(image, sort_keys=True, default=str).encode()).hexdigest()[:24]


def _build_nonce(key):
    try:
        return json.loads(NONCE_FILE.read_text()).get(key, "")
    except (OSError, ValueError):
        return ""


def _renew_build_nonce(key):
    try:
        data = json.loads(NONCE_FILE.read_text())
    except (OSError, ValueError):
        data = {}
    data[key] = time.strftime("%Y%m%d-%H%M%S")
    NONCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    NONCE_FILE.write_text(json.dumps(data, indent=1))
    return data[key]


PENDING = set()        # create tokens whose sandbox has no handle yet (see create); release_pending() deletes them


def _spot_requested():
    return os.environ.get("DAYTONA_SPOT", "").strip().lower() in ("1", "true", "yes", "agent")


def _transient(e):
    """An API hiccup (gateway errors, timeouts, dropped connections) rather than an answer about the sandbox."""
    text = f"{type(e).__name__} {e}".lower()
    return any(w in text for w in ("timeout", "timed out", "connection", "gateway", "502", "503", "504",
                                   "temporarily", "unavailable", "reset by peer"))


def _by_token(client, token):
    from daytona import ListSandboxesQuery
    return list(client.list(ListSandboxesQuery(labels={f"{LABEL}.create": token})))


def _delete_by_token(client, token, attempts=5):
    """Delete every sandbox created under this token. Retries API hiccups: this is the last line against a leak."""
    for i in range(attempts):
        try:
            for sb in _by_token(client, token):
                try:
                    sb.delete()
                    print(f"[daytona] sandbox {sb.id} deleted (its create did not complete)", flush=True)
                except Exception:  # noqa: BLE001
                    pass
            return
        except Exception:  # noqa: BLE001
            time.sleep(min(30, 5 * (i + 1)))


def release_pending():
    """For a SIGTERM handler: delete the sandboxes of creates still in flight (in any thread)."""
    if not PENDING:
        return
    client = _client()
    for token in list(PENDING):
        _delete_by_token(client, token, attempts=2)


def _await_created(client, token, err, limit_s=3600):
    found = None
    for i in range(6):                     # the sandbox can take a moment to be listable after a dropped create
        try:
            found = _by_token(client, token)
        except Exception as e:  # noqa: BLE001
            if not _transient(e):
                raise
        if found:
            break
        time.sleep(10)
    if not found:
        if _transient(err):                # nothing was created: the API was down for a moment -- try again later
            raise NoFreeGPU(f"Daytona API error while creating ({type(err).__name__}); nothing was created, "
                            f"retrying: {err}"[:300]) from err
        raise err
    sb = found[0]
    print(f"[daytona] create call failed ({type(err).__name__}); sandbox {sb.id} exists ({sb.state}): waiting for it",
          flush=True)
    deadline = time.time() + limit_s
    hiccups = 0
    while time.time() < deadline:
        try:
            sb.refresh_data()
        except Exception as e:  # noqa: BLE001
            if _transient(e) and hiccups < 40:          # a 502 is not an answer about the sandbox: ask again
                hiccups += 1
                print(f"[daytona] waiting for {sb.id}: API {type(e).__name__}, retrying ({hiccups})", flush=True)
                time.sleep(15)
                continue
            raise
        state = str(getattr(sb.state, "value", sb.state)).lower()
        if state == "started":
            return sb
        if any(w in state for w in ("error", "fail", "destroy", "delet")):
            reason = getattr(sb, "error_reason", "") or ""
            try:
                sb.delete()
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"Daytona sandbox {sb.id} ended in state {state}: {reason}") from err
        time.sleep(15)
    sb.delete()
    raise RuntimeError(f"Daytona sandbox {sb.id} did not start within {limit_s / 60:g} min") from err


def live_sandboxes(purpose=None):
    """Our sandboxes on Daytona (labelled serving-env.*), for cleanup and the console."""
    out = []
    for sb in _client().list():
        lab = sb.labels or {}
        if any(k.startswith(f"{LABEL}.") for k in lab) and (purpose is None or lab.get(f"{LABEL}.purpose") == purpose):
            out.append(sb)
    return out


def _build_log(line):
    print(f"[daytona build] {line}"[:400], flush=True)
