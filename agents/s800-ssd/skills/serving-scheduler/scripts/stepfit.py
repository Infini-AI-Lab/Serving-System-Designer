#!/usr/bin/env python3
"""stepfit: a step-time model fitted from the server log, and the prefill chunk that fits a per-step time budget. No GPU.

    SGLANG_LOG_MS=1 python3 -m sglang.launch_server ... --decode-log-interval 1     # one diagnostic window
    python3 stepfit.py server.log                       # fits, and the chunk for budgets of 1.0x .. 3.0x a decode step
    python3 stepfit.py server.log --budget-ms 60        # the largest chunk whose step fits 60 ms

The time between consecutive batch lines is taken as the step that the later line reports (overlap scheduling logs a
step after its result is processed, so this is the GPU step plus the host work that was not hidden). Fits, by least
squares on the steps of each kind:
    prefill step  t = a + b * new_tokens + c * new_tokens * context / 1e6     context = cached + new/2 (attention term)
    decode step   t = a + b * batch + c * kv_tokens / 1e6                     kv_tokens = the line's "#token"/"#full token"
A chunked continuation logs no prefix in #cached-token, so its attention term is underestimated: treat the fit at long
contexts as optimistic, and confirm a chosen chunk with a ladder at load. The stream-speed gate is a per-request rate,
so the decode share of a step and the prefill steps between decodes both count against it: the budget to aim at is the
gate's per-token time times the share of steps that are allowed to carry prefill.
"""
import argparse
import re
import sys
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(\.\d{3})[^\]]*\]\s*(.*)$")


def num(msg, key):
    m = re.search(re.escape(key) + r":\s*([0-9.]+)", msg)
    return float(m.group(1)) if m else None


def lstsq(rows):
    """Solve the 3x3 normal equations for y = a + b*x1 + c*x2 (no numpy)."""
    s = [[0.0] * 4 for _ in range(3)]
    for x1, x2, y in rows:
        v = (1.0, x1, x2)
        for i in range(3):
            for j in range(3):
                s[i][j] += v[i] * v[j]
            s[i][3] += v[i] * y
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(s[r][i]))
        s[i], s[p] = s[p], s[i]
        if abs(s[i][i]) < 1e-12:
            return None
        for r in range(3):
            if r != i:
                f = s[r][i] / s[i][i]
                s[r] = [a - f * b for a, b in zip(s[r], s[i])]
    return [s[i][3] / s[i][i] for i in range(3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--budget-ms", type=float, help="per-step time budget for a prefill step (ms)")
    ap.add_argument("--context", type=float, default=0, help="prefix context of the chunk (tokens) for the answer")
    args = ap.parse_args()
    prev, pre, dec = None, [], []
    for line in open(args.log, errors="replace"):
        m = TS.match(line.rstrip("\n"))
        if not m:
            continue
        msg = m.group(3)
        if not (msg.startswith("Prefill batch") or msg.startswith("Decode batch")):
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + float(m.group(2))
        if prev is not None and 0 < t - prev < 30:
            ms = 1000 * (t - prev)
            if msg.startswith("Prefill"):
                new, hit = num(msg, "#new-token") or 0, num(msg, "#cached-token") or 0
                pre.append((new, new * (hit + new / 2) / 1e6, ms))
            else:
                kv = num(msg, "#token") or num(msg, "#full token") or 0
                dec.append((num(msg, "#running-req") or 0, kv / 1e6, ms))
        prev = t
    if len(pre) < 5 or len(dec) < 5:
        print("too few steps with millisecond timestamps: launch with SGLANG_LOG_MS=1 and --decode-log-interval 1")
        return 1
    fp, fd = lstsq(pre), lstsq(dec)
    if not fp or not fd:
        print("degenerate fit: the steps do not vary enough in size")
        return 1
    print(f"prefill: t = {fp[0]:.2f} + {fp[1]*1000:.3f} ms/1k tok * new + {fp[2]:.3f} * new*ctx/1e6   ({len(pre)} steps)")
    print(f"decode:  t = {fd[0]:.2f} + {fd[1]:.3f} ms * B + {fd[2]:.3f} ms per 1M KV tokens   ({len(dec)} steps)")
    dstep = sorted(d[2] for d in dec)[len(dec) // 2]
    budgets = [args.budget_ms] if args.budget_ms else [dstep * k for k in (1.0, 1.5, 2.0, 3.0)]
    for b in budgets:
        # solve a + b1*n + c*n*(ctx + n/2)/1e6 = budget for n (quadratic in n)
        qa, qb, qc = fp[2] / 2e6, fp[1] + fp[2] * args.context / 1e6, fp[0] - b
        if abs(qa) < 1e-15:
            n = -qc / qb if qb > 0 else 0
        else:
            disc = qb * qb - 4 * qa * qc
            n = (-qb + disc ** 0.5) / (2 * qa) if disc >= 0 else 0
        print(f"budget {b:7.1f} ms (decode step p50 {dstep:.1f} ms): chunk <= {max(0, n):,.0f} tokens at context {args.context:,.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
