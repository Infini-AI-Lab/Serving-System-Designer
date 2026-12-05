"""Execution backends: where a task machine runs. See base.py for the interface.

    modal   GPU sandboxes in Modal's cloud (the default)
    local   Docker containers on this host, local GPUs passed through

    from backends import get_backend
    backend = get_backend("local")
"""
from .base import (CHECKPOINT_DIR, Backend, ExecResult, ImageSpec, NoFreeGPU, Resources, Sandbox,  # noqa: F401
                   SandboxGone, SnapshotWontFit)

BACKENDS = {
    "modal": ("backends.modal_backend", "ModalBackend"),
    "local": ("backends.local_docker", "LocalDockerBackend"),
    "daytona": ("backends.daytona_backend", "DaytonaBackend"),
}
DEFAULT = "modal"


def names():
    return sorted(BACKENDS)


def get_backend(name: str = None, task_default: str = None) -> Backend:
    """`name` (a --backend flag) wins, then $SERVING_ENV_BACKEND, then the backend the task's hardware names (a
    task measured on a local GPU says "local": its references were taken there), then Modal."""
    import importlib
    import os

    name = name or os.environ.get("SERVING_ENV_BACKEND") or task_default or DEFAULT
    if name not in BACKENDS:
        raise SystemExit(f"no execution backend {name!r}; available: {', '.join(names())}")
    module, cls = BACKENDS[name]
    return getattr(importlib.import_module(module), cls)()
