#!/usr/bin/env python3
"""precision-check -- does the server on the port run the model at the precision the task gives it?

  precision-check            check the server listening on $SE_PORT (8000) against /ref/launch.sh; exit 1 if it does not
  precision-check --json     the same, as JSON

The task's precision is the reference launch's: its --dtype, --quantization, --kv-cache-dtype and --mamba-ssm-dtype
(left out, each is SGLang's own default). A delivered server that sets one LOWER runs part of the model below what the
task gives it; one kept higher is allowed. The rule is about what the launch sets -- the weights, the KV cache, the
activations -- not about how a kernel computes at the precision it is given: choosing an attention backend (fa3,
flashinfer, triton, ...) is allowed, even though SGLang's FA3 casts the query to an fp8 KV cache's dtype
(flashattention_backend.py, `q = q.to(self.kv_cache_dtype)`).

Read from the command line of the process listening on the port, the way the grader started it. A server started
some other way (not sglang.launch_server's flags) is reported as unchecked, not as a violation.
"""
import json
import os
import re
import shlex
import sys
from pathlib import Path

PORT = int(os.environ.get("SE_PORT", "8000"))
REF = Path(os.environ.get("SE_REF_LAUNCH", "/ref/launch.sh"))
PRECISION = ("dtype", "quantization", "kv-cache-dtype", "mamba-ssm-dtype")
DEFAULTS = {"dtype": "auto", "quantization": None, "kv-cache-dtype": "auto", "mamba-ssm-dtype": None}
# Flags that lower a precision the four above do not name (SGLang 0.5.22).
LOWERING = (
    "enable-int8-mamba-checkpoint",
    "enable-fp4-allgather",
    "enable-fp8-mamba-state",
    "enable-mamba-cache-stochastic-rounding",
    "torchao-config",
    "qsa-indexer-dtype",
)


def flags(argv):
    """--name value / --name=value / bare --name (true) out of a launch command."""
    out, i = {}, 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            name, _, value = a[2:].partition("=")
            if not value and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                value, i = argv[i + 1], i + 1
            out[name.replace("_", "-")] = value or True
        i += 1
    return out


def launch_argv(text):
    """The sglang.launch_server words of a launch script: its last command that starts the server."""
    joined = re.sub(r"\\\r?\n", " ", text)
    for line in reversed([l for l in joined.splitlines() if "sglang.launch_server" in l and not l.lstrip().startswith("#")]):
        words = shlex.split(line, posix=True)
        return words[words.index("sglang.launch_server") + 1:] if "sglang.launch_server" in words else words
    return None


def listener_argv(port=PORT):
    inodes = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            for line in Path(table).read_text().splitlines()[1:]:
                parts = line.split()
                if parts[3] == "0A" and int(parts[1].rsplit(":", 1)[1], 16) == port:
                    inodes.add(parts[9])
        except (OSError, IndexError, ValueError):
            pass
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            fds = {os.readlink(fd) for fd in (proc / "fd").iterdir()}
        except OSError:
            continue
        if any(f"socket:[{inode}]" in fds for inode in inodes):
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            argv = [a.decode(errors="replace") for a in argv if a]
            if "sglang.launch_server" in argv:
                return argv[argv.index("sglang.launch_server") + 1:]
            return argv
    return None


# Bits a value carries; None is unknown. "auto" is the model's own dtype (bf16 for every task here). Only LOWER is a
# violation: a part kept above the task's precision costs speed, not correctness. An unset --mamba-ssm-dtype is the
# checkpoint's (fp32 for the hybrid models here), so a delivered one must not be below fp32.
BITS = {"auto": 16, "bfloat16": 16, "bf16": 16, "float16": 16, "fp16": 16, "half": 16, "float32": 32, "fp32": 32,
        "float": 32, "fp8": 8, "fp8_e4m3": 8, "fp8_e5m2": 8, "mxfp8": 8, "int8": 8, "fp4": 4, "nvfp4": 4, "fp4_e2m1": 4,
        "int4": 4, "mxfp4": 4}


def lower(name, want, have):
    if name == "quantization":
        return have not in (None, want)                      # a weight quantization the task does not give
    if name == "mamba-ssm-dtype" and want is None:
        want = "float32"
    if have is None:
        return False
    w, h = BITS.get(str(want).lower()), BITS.get(str(have).lower())
    return h is None or (w is not None and h < w)            # an unknown dtype is not assumed safe


def audit(ref_argv, argv):
    """Violations of the task's precision by a delivered launch, as sentences; [] when there are none."""
    ref, got, found = flags(ref_argv), flags(argv), []
    for name in PRECISION:
        want, have = ref.get(name, DEFAULTS[name]), got.get(name, DEFAULTS[name])
        if lower(name, want, have):
            found.append(f"--{name} {have} where the task gives {want if want is not None else 'the checkpoint dtype'}")
    for name in LOWERING:
        if name == "qsa-indexer-dtype":
            want_qsa = ref.get(name, "bfloat16")
            have_qsa = got.get(name)
            if have_qsa is not None and lower(name, want_qsa, have_qsa):
                found.append(f"--{name} {have_qsa} where the task gives {want_qsa}")
        elif got.get(name) and not ref.get(name):
            found.append(f"--{name}, which lowers a precision the task gives")
    return found


def check(port=PORT, ref_path=REF):
    try:
        ref_argv = launch_argv(Path(ref_path).read_text())
    except (OSError, ValueError) as e:
        return {"checked": False, "why": f"unreadable reference launch: {e}", "violations": []}
    argv = listener_argv(port)
    if ref_argv is None or argv is None:
        return {"checked": False, "why": "no server on the port" if argv is None else "the reference starts no sglang server",
                "violations": []}
    if not any(a.startswith("--") for a in argv):
        return {"checked": False, "why": "the server's command line carries no launch flags", "violations": []}
    return {"checked": True, "violations": audit(ref_argv, argv)}


def main():
    r = check()
    if "--json" in sys.argv:
        print(json.dumps(r))
    elif not r["checked"]:
        print(f"precision-check: not checked ({r['why']})")
    elif r["violations"]:
        print("precision-check: below the task's precision:\n" + "\n".join(f"  - {v}" for v in r["violations"]))
    else:
        print("precision-check: the server runs at the task's precision")
    sys.exit(1 if r["violations"] else 0)


if __name__ == "__main__":
    main()
