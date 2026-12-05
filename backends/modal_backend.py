"""Modal: GPU sandboxes in Modal's cloud. The original backend; the runner's behaviour on it is unchanged.

Preemptible GPUs, filesystem snapshots as images, a NetworkFileSystem at /checkpoint that outlives the sandbox.
"""
from typing import Optional

from .base import (no_core, CHECKPOINT_DIR, Backend, ExecResult, ImageSpec, Resources, Sandbox, SandboxGone,
                   model_download_command)

# Every way Modal has told us the machine is going away or gone. poll() can still say None while it shuts down,
# so the message matters as much as the state.
GONE_MARKERS = ("not found", "shut down", "shutting down", "terminated", "terminating", "preempted",
                "sandbox has exited", "task not found")
APP_NAMES = {"runs": "serving-env-runs", "reference": "serving-env-reference", "ui": "serving-env"}


def _modal():
    import modal
    return modal


class ModalSandbox(Sandbox):
    def __init__(self, sb):
        self.sb = sb
        self.id = sb.object_id
        self.meta = {"backend": "modal"}

    def _gone(self, exc) -> bool:
        modal = _modal()
        kinds = tuple(getattr(modal.exception, n) for n in ("NotFoundError", "ConflictError", "SandboxTimeoutError")
                      if hasattr(modal.exception, n))
        if isinstance(exc, kinds) or any(m in str(exc).lower() for m in GONE_MARKERS):
            return True
        return not self.alive()

    def exec(self, cmd, *, timeout=600, stdin=None, stream=None):
        try:
            kw = {"text": False}
            if timeout:
                kw["timeout"] = int(timeout)
            p = self.sb.exec("bash", "-c", no_core(cmd), **kw)
            if stdin is not None:
                p.stdin.write(stdin)
                p.stdin.write_eof()
                p.stdin.drain()
            if stream is not None:
                chunks = []
                for line in p.stdout:
                    chunks.append(line)
                    stream(line.decode(errors="replace") if isinstance(line, bytes) else line)
                out = b"".join(c if isinstance(c, bytes) else c.encode() for c in chunks)
            else:
                out = p.stdout.read()
            err = p.stderr.read()
            p.wait()
            return ExecResult(p.returncode, out, err)
        except SandboxGone:
            raise
        except Exception as e:  # noqa: BLE001
            if self._gone(e):
                raise SandboxGone(f"{type(e).__name__}: {e}") from e
            raise

    def alive(self):
        try:
            return self.sb.poll() is None
        except Exception:  # noqa: BLE001  cannot even ask: treat as gone
            return False

    def terminate(self):
        self.sb.terminate()

    def snapshot(self):
        try:
            return self.sb.snapshot_filesystem(timeout=55).object_id
        except Exception as e:  # noqa: BLE001
            if self._gone(e):
                raise SandboxGone(f"{type(e).__name__}: {e}") from e
            raise


class ModalBackend(Backend):
    name = "modal"

    def image(self, ref):
        """A spec -> modal.Image (built lazily by Modal); a snapshot id -> the image it names."""
        modal = _modal()
        if isinstance(ref, str):
            return modal.Image.from_id(ref)
        spec = ImageSpec.from_data(ref)
        img = modal.Image.from_registry(spec.base)
        for s in spec.steps:
            if "run" in s:
                img = img.run_commands(s["run"])
            elif "model" in s:
                # Bake model weights into an image layer. Private or gated repos pass HF_TOKEN as a build secret
                # only when set, preserving Modal's layer cache for public models.
                import os
                tok = os.environ.get("HF_TOKEN")
                kw = {"secrets": [modal.Secret.from_dict({"HF_TOKEN": tok})]} if tok else {}
                img = img.run_commands(model_download_command(s), **kw)
            elif "env" in s:
                img = img.env(s["env"])
            else:
                from pathlib import Path
                if Path(s["copy"]).is_dir():
                    img = img.add_local_dir(s["copy"], s["to"], copy=True, ignore=s.get("ignore") or [])
                else:
                    img = img.add_local_file(s["copy"], s["to"], copy=True)
        return img

    def create(self, image, *, resources: Resources, timeout_s, entrypoint, env=None, secrets=None,
               run_id="adhoc", purpose="runs"):
        modal = _modal()
        app = modal.App.lookup(APP_NAMES.get(purpose, f"serving-env-{purpose}"), create_if_missing=True)
        gpu = None
        if resources.gpu_type:
            gpu = resources.gpu_type if resources.gpus == 1 else f"{resources.gpu_type}:{resources.gpus}"
        ckpt = modal.NetworkFileSystem.from_name("serving-env-checkpoints", create_if_missing=True)
        with modal.enable_output():
            sb = modal.Sandbox.create("bash", "-c", no_core(entrypoint), app=app, image=self.image(image), gpu=gpu,
                                      cpu=resources.cpu, memory=resources.memory_mb, timeout=int(timeout_s),
                                      network_file_systems={CHECKPOINT_DIR: ckpt},
                                      env={**(env or {}), "CKPT": CHECKPOINT_DIR, "RUN_ID": run_id},
                                      secrets=[modal.Secret.from_dict(secrets)] if secrets else [])
        return ModalSandbox(sb)

    def attach(self, sandbox_id) -> Optional[Sandbox]:
        try:
            sb = ModalSandbox(_modal().Sandbox.from_id(sandbox_id))
        except Exception:  # noqa: BLE001
            return None
        return sb if sb.alive() else None

    def build(self, image):
        modal = _modal()
        with modal.enable_output():
            self.image(image).build(modal.App.lookup(APP_NAMES["reference"], create_if_missing=True))

