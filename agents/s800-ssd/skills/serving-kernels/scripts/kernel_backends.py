#!/usr/bin/env python3
"""kernel_backends: which kernel backend each layer family runs on the live server, and the boot-log lines that say a
kernel fell back to a default or untuned path.

    kernel_backends.py [--log SERVER_LOG] [--port 30000] [--engine /ref/sglang]

Reads the resolved settings from the server's GET /server_info (or the `server_args={...}` line of the log when the
server is down), prints the backend of every kernel family next to the choices this engine offers, then greps the log
for fallbacks: no tuned fused-MoE or block-FP8 config for this device, DeepGEMM JIT compiles, a backend overridden.
A backend you did not choose is the engine's resolution, not a decision: benchmark the alternatives at the served
shapes (`kbench`) before keeping it. Every backend named here computes at the precision the launch sets; a flag that
lowers it (a KV, state or weight dtype below the task's) is not a kernel choice.
"""
import argparse
import ast
import json
import re
import sys
import urllib.request
from pathlib import Path

KEYS = ("dtype", "quantization", "kv_cache_dtype", "page_size", "attention_backend", "decode_attention_backend",
        "prefill_attention_backend", "enable_lean_attention", "triton_attention_num_kv_splits", "sampling_backend",
        "fp8_gemm_runner_backend", "bf16_gemm_backend", "moe_runner_backend", "linear_attn_backend",
        "linear_attn_decode_backend", "linear_attn_prefill_backend", "linear_attn_verify_backend", "mamba_backend",
        "mamba_ssm_dtype", "speculative_algorithm", "speculative_draft_attention_backend", "enable_mixed_chunk",
        "enable_deterministic_inference", "enable_torch_compile")
CHOICES = {"attention_backend": "ATTENTION_BACKEND_CHOICES", "moe_runner_backend": "MOE_RUNNER_BACKEND_CHOICES",
           "fp8_gemm_runner_backend": "FP8_GEMM_RUNNER_BACKEND_CHOICES",
           "linear_attn_backend": "LINEAR_ATTN_KERNEL_BACKEND_CHOICES"}
FALLBACKS = re.compile(r"Using default MoE kernel config|Using default W8A8 Block FP8 kernel config|Config file not found"
                       r"|Fallback to triton version|DeepGEMM JIT|Overriding draft attention backend|Setting attention "
                       r"backend to|FA4 backend only supports page size|as attention backend for|linear attention backend",
                       re.I)


def from_server(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/server_info", timeout=5) as r:
            return json.loads(r.read())
    except Exception:
        return None


def from_log(log):
    for line in reversed(log.splitlines()):
        found = re.search(r"server_args=(\{.*\})\s*$", line)
        if found:
            try:
                return ast.literal_eval(found.group(1))
            except (ValueError, SyntaxError):
                pass
    return None


def choices(engine, name):
    path = Path(engine) / "python/sglang/srt/arg_groups/choices.py"
    try:
        text = path.read_text()
    except OSError:
        return ""
    found = re.search(rf"^{name}\s*=\s*\[(.*?)\]", text, re.S | re.M)
    body = re.sub(r"#.*", "", found.group(1)) if found else ""
    return ", ".join(re.findall(r'"([\w-]+)"', body))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", help="the server log (serve.sh's output)")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--engine", default="/ref/sglang")
    a = ap.parse_args()
    log = Path(a.log).read_text(errors="replace") if a.log else ""
    info = from_server(a.port) or (from_log(log) if log else None)
    if not info:
        sys.exit("no settings: the server is not answering /server_info and no log with a server_args= line was given")
    print("Resolved kernel settings (None = resolved at model load; the boot log names the result):")
    for k in KEYS:
        if k in info:
            opts = choices(a.engine, CHOICES[k]) if k in CHOICES else ""
            print(f"  {k:<36}{info[k]!s:<18}" + (f"choices: {opts}" if opts else ""))
    if log:
        hits = [line.strip()[:220] for line in log.splitlines() if FALLBACKS.search(line)]
        seen = list(dict.fromkeys(hits))
        print(f"\nBoot-log lines about kernel selection ({len(seen)} distinct):")
        for line in seen[:25]:
            print("  " + line)
        if not seen:
            print("  none: no default-config fallback was logged")


if __name__ == "__main__":
    main()
