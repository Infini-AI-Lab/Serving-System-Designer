#!/usr/bin/env python3
"""steady: did a traffic run reach a steady state, or was the load past what the server sustains? No GPU, no server.

    steady.py RESULT_DIR                  per-block series of one run (default 60 s blocks) and the verdict line
    steady.py RESULT_DIR --block 120      coarser blocks
    steady.py RUN_c4 RUN_c6 RUN_c8        several runs, one verdict line each (a load ladder)
    steady.py RESULT_DIR --json

Read from details.json (the replay's records). For each block of the window, by the time a request was SENT: requests
sent, income earned by requests that completed (priced as in paired_compare.py; tokens if no prices), TTFT p50/p90,
stream rate p10, mean context (input tokens), and in flight at the block's end (sent, not yet done).

Why it matters. On a closed loop a server past its capacity does not show a growing queue in the client (the lanes
wait), it shows response times that rise with the window while each lane's context deepens; on any loop the first
minutes are a transient (empty cache, short contexts, primers). A window's percentile then describes its own length.
The verdict compares the last third of the window with the middle third (the first is the warm-up):
  steady     TTFT p90 and income rate of the last third within --tol of the middle third
  rising     TTFT p90 of the last third above the middle third's by more than --tol, with the mean context growing
             less than that (latency outgrows the work): a load past the knee, or a pool that fills late
  deepening  TTFT rises, but no faster than the mean context does: the traffic got heavier, not the server slower;
             a longer window measures a heavier mix, so judge loads on full windows only
  falling    income rate of the last third below the middle third's by more than --tol
It also counts requests aborted at the drain deadline and failures, which a summary of completed requests hides.
The tolerance is a reading aid, not a significance test: for that, compare two runs with paired_compare.py.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_compare import pct, read_json  # noqa: E402


def price_of(arg):
    if arg:
        a, c, o = (float(x) for x in arg.split(","))
        return {"input": a, "cached_input": c, "output": o}
    for ref in sorted(glob.glob("/traffic/*/reference.json")):
        got = (read_json(ref) or {}).get("pricing_usd_per_million_tokens")
        if got:
            return got
    return None


def series(d, block, price):
    det = read_json(Path(d) / "details.json")
    recs = [r for r in det.get("records") or [] if r.get("t_send") is not None]
    t0 = min(r["t_send"] for r in recs)
    window = (det.get("run") or {}).get("duration_s") or max(r["t_send"] for r in recs) - t0
    nb = max(1, int(window // block))
    rows = [{"sent": 0, "income": 0.0, "ttft": [], "tps": [], "ctx": [], "inflight": 0} for _ in range(nb)]
    aborted = failed = 0
    for r in recs:
        if r.get("primer"):
            continue
        b = min(nb - 1, int((r["t_send"] - t0) // block))
        row = rows[b]
        row["sent"] += 1
        row["ctx"].append(r["input_tokens"])
        for k in range(nb):
            end = t0 + (k + 1) * block
            if r["t_send"] <= end and (r.get("t_done") or end + 1) > end:
                rows[k]["inflight"] += 1
        if r.get("aborted"):
            aborted += 1
        if not r.get("ok"):
            failed += 1
            continue
        out = r.get("output_tokens") or min(r.get("reported_output_tokens") or 0, r.get("max_tokens") or 0)
        cached = min(max(0, r.get("cached_tokens") or 0), r["input_tokens"])
        if price:
            row["income"] += ((r["input_tokens"] - cached) * price["input"] + cached * price["cached_input"]
                              + out * price["output"]) / 1e6
        else:
            row["income"] += out
        if r.get("t_first") is not None:
            row["ttft"].append(r["t_first"] - r["t_send"])
            if out >= 2 and r["t_last"] > r["t_first"]:
                row["tps"].append((out - 1) / (r["t_last"] - r["t_first"]))
    return rows, aborted, failed, window


def third(rows, i):
    n = len(rows)
    part = rows[i * n // 3:(i + 1) * n // 3] or rows
    ttft = [x for r in part for x in r["ttft"]]
    ctx = [x for r in part for x in r["ctx"]]
    return {"ttft_p90": pct(ttft, 90), "income": sum(r["income"] for r in part) / len(part),
            "ctx": sum(ctx) / len(ctx) if ctx else None}


def verdict(rows, tol):
    if len(rows) < 3:
        return "too short to tell", {}
    mid, last = third(rows, 1), third(rows, 2)
    g_ttft = (last["ttft_p90"] / mid["ttft_p90"]) if mid["ttft_p90"] else None
    g_ctx = (last["ctx"] / mid["ctx"]) if mid["ctx"] else None
    g_inc = (last["income"] / mid["income"]) if mid["income"] else None
    facts = {"ttft_p90_last_over_mid": g_ttft, "context_last_over_mid": g_ctx, "income_rate_last_over_mid": g_inc}
    if g_inc is not None and g_inc < 1 - tol:
        return "falling", facts
    if g_ttft is not None and g_ttft > 1 + tol:
        return ("deepening" if g_ctx and g_ttft <= g_ctx * (1 + tol / 2) else "rising"), facts
    return "steady", facts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="RESULT_DIRs (details.json inside)")
    ap.add_argument("--block", type=int, default=60, help="seconds per block (default 60)")
    ap.add_argument("--tol", type=float, default=0.25, help="relative change read as a change (default 0.25)")
    ap.add_argument("--prices", help="IN,CACHED,OUT in $ per million tokens (default: /traffic/*/reference.json)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    price = price_of(args.prices)
    out = []
    for d in args.runs:
        rows, aborted, failed, window = series(d, args.block, price)
        v, facts = verdict(rows, args.tol)
        out.append({"run": d, "window_s": window, "verdict": v, **facts, "aborted": aborted, "failed": failed,
                    "blocks": [{"t": i * args.block, "sent": r["sent"], "income": round(r["income"], 6),
                                "ttft_p50": pct(r["ttft"], 50), "ttft_p90": pct(r["ttft"], 90),
                                "tps_p10": pct(r["tps"], 10), "ctx_mean": sum(r["ctx"]) / len(r["ctx"]) if r["ctx"] else None,
                                "inflight_end": r["inflight"]} for i, r in enumerate(rows)]})
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    f = lambda x, n=2: "-" if x is None else f"{x:.{n}f}"
    unit = "$" if price else "out tok"
    for o in out:
        if len(args.runs) == 1:
            print(f"{'t_s':>6} {'sent':>5} {'income(' + unit + ')':>14} {'ttft50':>7} {'ttft90':>7} {'tps10':>6} {'ctx':>8} {'inflight':>8}")
            for b in o["blocks"]:
                print(f"{b['t']:>6} {b['sent']:>5} {f(b['income'], 4):>14} {f(b['ttft_p50']):>7} {f(b['ttft_p90']):>7} "
                      f"{f(b['tps_p10'], 1):>6} {f(b['ctx_mean'], 0):>8} {b['inflight_end']:>8}")
        print(f"{o['run']}: {o['verdict']} (last/middle third: TTFT p90 x{f(o['ttft_p90_last_over_mid'])}, "
              f"context x{f(o['context_last_over_mid'])}, income rate x{f(o['income_rate_last_over_mid'])}); "
              f"{o['failed']} failed, {o['aborted']} aborted at the deadline")
    return 0


if __name__ == "__main__":
    sys.exit(main())
