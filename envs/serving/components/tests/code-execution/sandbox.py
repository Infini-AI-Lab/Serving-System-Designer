"""Isolated Python executor: empty chroot, dropped identity and seccomp allowlist.

The worker establishes the boundary before compiling any candidate. No benchmark
files, answers, model weights, workspace, credentials or GPU are exposed.
"""
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def command(jail):
    if sys.platform != "linux" or os.geteuid() != 0 or not Path("/usr/bin/python3").exists():
        raise RuntimeError("code-execution requires Linux, root with SYS_CHROOT and /usr/bin/python3; "
                           "the worker drops root before execution; no unsafe fallback")
    return ["/usr/bin/python3", "-I", "-B", str(HERE / "worker.py"), str(jail)]


def execute(code, entry_point, inputs, workload):
    job = {"code": code, "entry_point": entry_point, "inputs": inputs,
           "memory_mb": workload["execution_memory_mb"],
           "cpu_s": max(1, math.ceil(workload["execution_timeout_s"])),
           "output_bytes": workload["execution_output_bytes"]}
    # Regular files bound output through RLIMIT_FSIZE; communicate() must not accumulate
    # arbitrary candidate output in the trusted process's memory.
    with tempfile.TemporaryDirectory(prefix="code-execution-") as jail, \
            tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        os.chmod(jail, 0o555)
        proc = subprocess.Popen(command(jail), stdin=subprocess.PIPE, stdout=out, stderr=err,
                                start_new_session=True, env={"PATH": "/usr/bin:/bin"})
        try:
            proc.communicate(json.dumps(job).encode(), timeout=workload["execution_timeout_s"])
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.communicate()
            return None, "execution timeout"
        if proc.returncode:
            err.seek(0)
            return None, f"executor exit {proc.returncode}: {err.read(500).decode(errors='replace')}"
        out.seek(0)
        raw = out.read(workload["execution_output_bytes"] + 1)
        if len(raw) > workload["execution_output_bytes"]:
            return None, "output limit exceeded"
        try:
            values = json.loads(raw)
            if not isinstance(values, list) or len(values) != len(inputs):
                raise ValueError("wrong result count")
            return values, None
        except (ValueError, RecursionError):
            return None, "invalid executor output"


def preflight(workload):
    # Check the actual kernel-enforced boundary, not just whether dependencies exist.
    code = '''
def probe():
    import os, socket
    assert os.listdir('/') == []
    assert os.getuid() == 65534 and os.getgid() == 65534
    assert os.getgroups() == []
    assert 'FIREWORKS_API_KEY' not in os.environ
    for operation in (lambda: socket.socket(), os.fork, lambda: os.setuid(0)):
        try:
            operation()
        except PermissionError:
            pass
        else:
            raise AssertionError('isolation failed')
    return 1729
'''
    values, error = execute(code, "probe", [[]], workload)
    if error or values != [1729]:
        raise RuntimeError(f"code-execution isolation preflight failed: {error or values}")
