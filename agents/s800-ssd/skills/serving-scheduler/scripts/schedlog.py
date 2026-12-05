#!/usr/bin/env python3
"""schedlog: what the scheduler did, read from the SGLang server log. No GPU, no server needed.

    python3 schedlog.py server.log                  the whole log
    python3 schedlog.py server.log --after 600      skip the first 600 s of traffic (warm-up)
    python3 schedlog.py server.log --timeline 60    one row per 60 s: batch, queue, pool use, prefill tokens, retractions
    python3 schedlog.py server.log --json

It reads the lines SGLang 0.5.22 writes (managers/scheduler_components/metrics_reporter.py, managers/scheduler.py):
  "Prefill batch, #new-seq: N, #new-token: N, #cached-token: N, <usage>, #running-req: N, #queue-req: N, #pending-token: N"
  "Decode batch, #running-req: N, #token: N, token usage: F, ..., gen throughput (token/s): F, #queue-req: N"
  "KV cache pool is full. Retract requests. #retracted_reqs: N, #new_tokens_gained: N"
  "max_total_num_tokens=N, chunked_prefill_size=N, max_prefill_tokens=N, max_running_requests=N, ..."
A decode line is written every --decode-log-interval steps (default 40). For an exact step trace, run one diagnostic
window with `--decode-log-interval 1` and SGLANG_LOG_MS=1: then every step has a line and a millisecond timestamp, and
the step times by kind below are measured, not sampled. Logging every step costs host time; do not ship it.

What it prints, and the question each answers:
  running batch      the decode batch the scheduler held (B); B / gen throughput is the per-token time at that B
  queue, why         with requests queued, was the cap full, the pool full (usage >= --full), or neither (a state slot,
                     the chunk budget, a latch): which admission limit binds
  prefill            batches, tokens per batch, cached share, the decode requests each prefill-only step held up
  retractions        how often decode ran out of KV, how many requests restarted (each re-prefills its uncached part)
  steps (ms logs)    step time p50 by kind and by decode-batch bucket, and runs of consecutive prefill steps (decode stalls)
"""
import argparse
import json
import re
import sys
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(\.\d{3})?[^\]]*\]\s*(.*)$")
KV = re.compile(r"(#?[A-Za-z][\w \-()/]*?):\s*(-?[0-9.]+)")
BOOT = re.compile(r"(max_total_num_tokens|chunked_prefill_size|max_prefill_tokens|max_running_requests|context_len)=(-?\d+|None)")


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def fields(msg):
    out = {}
    for k, v in KV.findall(msg):
        k = k.strip()
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def usage(f):
    """The fullest pool on the line: token usage, or full / swa / mamba usage on hybrid pools."""
    vals = [v for k, v in f.items() if k.endswith("usage") and "pre-allocated" not in k]
    return max(vals) if vals else None


def parse(path):
    boot, rows = {}, []
    for line in open(path, errors="replace"):
        m = TS.match(line.rstrip("\n"))
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp() + (float(m.group(2)) if m.group(2) else 0.0)
        msg = m.group(3)
        if "max_running_requests=" in msg:
            boot.update({k: (None if v == "None" else int(v)) for k, v in BOOT.findall(msg)})
            continue
        if msg.startswith("Prefill batch"):
            kind = "p"
        elif msg.startswith("Decode batch"):
            kind = "d"
        elif "#retracted_reqs:" in msg:
            kind = "r"
        else:
            continue
        f = fields(msg)
        f["kind"], f["t"], f["usage"] = kind, t, usage(f)
        f["graph"] = 1 if re.search(r"graph: True", msg) else 0 if re.search(r"graph: False", msg) else None
        rows.append(f)
    return boot, rows


def spread(v, nd=0):
    if not v:
        return "none"
    return " ".join(f"{name} {pct(v, p):.{nd}f}" for name, p in (("p10", 10), ("p50", 50), ("p90", 90))) + f" max {max(v):.{nd}f}"


def bucket(b):
    edges = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024)
    lo = 0
    for e in edges:
        if b <= e:
            return f"{lo + 1}-{e}"
        lo = e
    return f">{lo}"


def report(boot, rows, args):
    out = {"boot": boot}
    dec = [r for r in rows if r["kind"] == "d"]
    pre = [r for r in rows if r["kind"] == "p"]
    ret = [r for r in rows if r["kind"] == "r"]
    cap = boot.get("max_running_requests")
    print(f"boot: {', '.join(f'{k}={v}' for k, v in boot.items()) or 'no scheduler boot line found'}")
    span = (rows[-1]["t"] - rows[0]["t"]) if rows else 0
    print(f"{len(dec)} decode lines, {len(pre)} prefill lines, {len(ret)} retraction lines over {span:.0f} s")

    run = [r.get("#running-req", 0) for r in dec]
    q = [r.get("#queue-req", 0) for r in dec]
    use = [r["usage"] for r in dec if r["usage"] is not None]
    print(f"\nrunning batch (decode)  {spread(run)}" + (f"   cap {cap}" if cap else ""))
    print(f"queued (decode lines)   {spread(q)}")
    print(f"pool use (fullest)      {spread(use, 2)}")
    queued = [r for r in dec if r.get("#queue-req", 0) > 0]
    if queued:
        at_cap = sum(1 for r in queued if cap and r.get("#running-req", 0) >= cap)
        full = sum(1 for r in queued if not (cap and r.get("#running-req", 0) >= cap) and (r["usage"] or 0) >= args.full)
        other = len(queued) - at_cap - full
        n = len(queued)
        print(f"lines with a queue      {n}/{len(dec)}: cap full {100*at_cap/n:.0f}%, pool >= {args.full:.2f} {100*full/n:.0f}%, "
              f"neither {100*other/n:.0f}% (state slots, chunk budget, a request too big for the free pool)")
        out["queue_why"] = {"lines": n, "cap": at_cap, "pool": full, "other": other}
    # Little's law at the decode subsystem: output tok/s = B / TPOT, so TPOT(B) = B / throughput.
    tp = {}
    for r in dec:
        g, b = r.get("gen throughput (token/s)"), r.get("#running-req", 0)
        if g and b:
            tp.setdefault(bucket(b), []).append(1000.0 * b / g)
    if tp:
        print("\nper-token time by decode batch (B / gen throughput; includes any prefill steps between lines)")
        for k in sorted(tp, key=lambda s: int(re.findall(r"\d+", s)[0])):
            print(f"  B {k:>9}  {pct(tp[k], 50):7.1f} ms/token p50   {len(tp[k]):5d} lines")
        out["ms_per_token_by_batch"] = {k: pct(v, 50) for k, v in tp.items()}
    g = [r["graph"] for r in dec if r["graph"] is not None]
    if g:
        print(f"decode lines on a graph {100*sum(g)/len(g):.0f}%")

    if pre:
        new = [r.get("#new-token", 0) for r in pre]
        hit = sum(r.get("#cached-token", 0) for r in pre)
        held = [r.get("#running-req", 0) for r in pre]
        pend = [r.get("#pending-token", 0) for r in pre]
        print(f"\nprefill batches         {len(pre)}; new tokens per batch {spread(new)}")
        print(f"cached share at prefill {100*hit/max(1, hit+sum(new)):.1f}% of the tokens these batches covered")
        print(f"pending prefill tokens  {spread(pend)}")
        print(f"decode reqs per prefill {spread(held)}  (each prefill-only step holds these many decodes for one step)")
        if dec and args.interval:
            dsteps = len(dec) * args.interval
            dreq = sum(run) * args.interval
            print(f"held decode-steps       {sum(held):.0f} of {sum(held) + dreq:.0f} request-steps = "
                  f"{100*sum(held)/max(1, sum(held)+dreq):.1f}% (decode lines x interval {args.interval}; "
                  f"0 when --enable-mixed-chunk carries the decodes)")
            out["held_share"] = sum(held) / max(1, sum(held) + dreq)
            out["decode_steps_est"] = dsteps
    n_ret = sum(r.get("#retracted_reqs", 0) for r in ret)
    print(f"\nretractions             {len(ret)} events, {n_ret:.0f} requests"
          + (f", first at +{ret[0]['t'] - rows[0]['t']:.0f} s" if ret else ""))
    out["retractions"] = {"events": len(ret), "requests": n_ret}

    ms = any(r["t"] % 1 for r in rows)
    if ms and rows:
        steps = {}
        for a, b in zip(rows, rows[1:]):
            if a["kind"] in "pd" and b["kind"] in "pd":
                key = "prefill" if b["kind"] == "p" else f"decode B {bucket(b.get('#running-req', 0))}"
                steps.setdefault(key, []).append(1000 * (b["t"] - a["t"]))
        print("\nstep time by kind (ms timestamps; exact only with --decode-log-interval 1)")
        for k in sorted(steps):
            print(f"  {k:18} p50 {pct(steps[k], 50):7.1f}  p90 {pct(steps[k], 90):7.1f}  n {len(steps[k])}")
        stalls, cur = [], 0.0
        for a, b in zip(rows, rows[1:]):
            if b["kind"] == "p" and b.get("#running-req", 0) > 0:
                cur += b["t"] - a["t"]
            elif b["kind"] == "d" and cur:
                stalls.append(1000 * cur)
                cur = 0.0
        if stalls:
            print(f"  decode stalls (consecutive prefill steps with decodes waiting) {spread(stalls)} ms, n {len(stalls)}"
                  "  (not stalls when --enable-mixed-chunk is on: the decodes ride in those steps)")
            out["stall_ms"] = {"p50": pct(stalls, 50), "p90": pct(stalls, 90), "max": max(stalls)}

    if args.timeline and rows:
        t0 = rows[0]["t"]
        print(f"\n{'t(s)':>6} {'B p50':>6} {'B max':>6} {'queue':>6} {'use':>5} {'prefill tok':>11} {'retract':>7}")
        w = {}
        for r in rows:
            w.setdefault(int((r["t"] - t0) // args.timeline), []).append(r)
        for k in sorted(w):
            d = [r for r in w[k] if r["kind"] == "d"]
            bs = [r.get("#running-req", 0) for r in d]
            print(f"{k*args.timeline:6d} {pct(bs, 50) or 0:6.0f} {max(bs, default=0):6.0f} "
                  f"{pct([r.get('#queue-req', 0) for r in d], 90) or 0:6.0f} "
                  f"{pct([r['usage'] for r in d if r['usage'] is not None], 90) or 0:5.2f} "
                  f"{sum(r.get('#new-token', 0) for r in w[k] if r['kind'] == 'p'):11.0f} "
                  f"{sum(r.get('#retracted_reqs', 0) for r in w[k] if r['kind'] == 'r'):7.0f}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--after", type=float, default=0, help="skip this many seconds after the first batch line")
    ap.add_argument("--interval", type=int, default=40, help="the server's --decode-log-interval (default 40)")
    ap.add_argument("--full", type=float, default=0.90, help="pool use at which admission counts as memory bound")
    ap.add_argument("--timeline", type=int, default=0, help="seconds per timeline row (0: no timeline)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    boot, rows = parse(args.log)
    if rows and args.after:
        rows = [r for r in rows if r["t"] >= rows[0]["t"] + args.after]
    if not rows:
        print("no Prefill/Decode batch lines: is this the server's own log (stdout/stderr of launch_server)?")
        return 1
    out = report(boot, rows, args)
    if args.json:
        print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
