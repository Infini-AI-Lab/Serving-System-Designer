#!/usr/bin/env python3
"""lanes: what server latency costs a closed-loop agentic load, and where the load knee is. No GPU needed.

    python3 lanes.py RESULT_DIR                         one run: lane busy share, the response-time law, the price of latency
    python3 lanes.py RUN_c4 RUN_c8 RUN_c16              several loads: the knee (per-lane throughput stops being flat)
    python3 lanes.py RESULT_DIR --sessions /traffic/*/data/sessions.jsonl.gz
                                                        and latency by stream class: main agent, subagent, background

Each lane replays one session at a time and sends a request only after the one it follows has finished (plus a recorded
gap), so the load is closed: N lanes, response time R, think time Z, and the interactive response-time law
    X = N / (R + Z)          (requests per second; operational analysis, exact for one request per user)
holds. Below the knee R is flat and X grows with N; past it R grows with N and X stops. Two consequences this prints:
  * busy share s: the fraction of a lane's time with at least one of its requests at the server. Cutting every
    server latency by a fraction d shortens the lane's cycle by about s*d, so it completes 1/(1 - s*d) times the work:
    the bound on what a pure latency change (no capacity change) can add to income at this load.
  * per-lane throughput X/N against the lightest run: flat below the knee, falling past it. The knee is where adding
    lanes stops adding income, unless the scheduler (admission, order, batch) moves it.
With --sessions, each record is labelled by its stream's kind in the recorded session (main / subagent / background).
The server does not see these labels; they show where latency is on a lane's critical path (a parent waits for its
foreground subagents; nothing waits for a background one), so a design can look for a server-side proxy.
"""
import argparse
import glob
import gzip
import json
import sys
from pathlib import Path


def pct(v, p):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def union(iv):
    tot, end = 0.0, None
    for a, b in sorted(iv):
        if end is None or a > end:
            tot += b - a
            end = b
        elif b > end:
            tot += b - end
            end = b
    return tot


def ntok(r):
    return r.get("output_tokens") or r.get("reported_output_tokens") or 0


def load(d):
    det = json.loads((Path(d) / "details.json").read_text())
    res = {}
    if (Path(d) / "result.json").exists():
        res = json.loads((Path(d) / "result.json").read_text())
    recs = [r for r in det.get("records", []) if r.get("t_send") is not None and r.get("t_done") is not None]
    m = res.get("metrics") or {}
    n = m.get("concurrency") or (det.get("run") or {}).get("concurrency") or len({r.get("lane") for r in recs})
    return recs, int(n), m


def stats(d):
    recs, n, m = load(d)
    scored = [r for r in recs if not r.get("primer") and r.get("ok")]
    t0 = min(r["t_send"] for r in recs)
    window = m.get("window_seconds") or (max(r["t_done"] for r in recs) - t0)
    lanes = {}
    for r in recs:
        lanes.setdefault(r.get("lane"), []).append((r["t_send"], min(r["t_done"], t0 + window)))
    busy = sum(union([iv for iv in v if iv[1] > iv[0]]) for v in lanes.values()) / max(1e-9, len(lanes) * window)
    x = len(scored) / window
    lat = [r["t_done"] - r["t_send"] for r in scored]
    rmean = sum(lat) / max(1, len(lat))
    out_tok = sum(ntok(r) for r in scored)
    tps = [(ntok(r) - 1) / (r["t_last"] - r["t_first"]) for r in scored
           if ntok(r) >= 2 and r.get("t_first") and r.get("t_last") and r["t_last"] > r["t_first"]]
    ttft = [r["t_first"] - r["t_send"] for r in scored if r.get("t_first")]
    return {"dir": str(d), "N": n, "X": x, "R": rmean, "Z": n / x - rmean if x else None, "busy": busy,
            "out_tps": out_tok / window, "ttft_p90": pct(ttft, 90), "tps_p10": pct(tps, 10),
            "income": m.get("income_per_gpu_hour"), "recs": scored}


def classes(recs, path):
    sessions = []
    with gzip.open(path, "rt") as f:
        for line in f:
            sessions.append(json.loads(line))
    by = {}
    for r in recs:
        try:
            s = sessions[r["session"]]
            st = s["streams"][s["requests"][r["request"]]["stream"]]
        except (KeyError, IndexError, TypeError):
            continue
        k = "background" if st.get("background") else st.get("kind", "?")
        by.setdefault(k, []).append(r)
    print(f"\n{'class':>11} {'requests':>8} {'out tok %':>9} {'ttft p50':>8} {'ttft p90':>8} {'tok/s p10':>9} {'e2e p50':>8}")
    tot = sum(ntok(r) for r in recs) or 1
    for k, v in sorted(by.items()):
        tt = [r["t_first"] - r["t_send"] for r in v if r.get("t_first")]
        sp = [(ntok(r) - 1) / (r["t_last"] - r["t_first"]) for r in v
              if ntok(r) >= 2 and r.get("t_last") and r.get("t_first") and r["t_last"] > r["t_first"]]
        e2e = [r["t_done"] - r["t_send"] for r in v]
        f = lambda x: f"{x:8.2f}" if x is not None else "     n/a"
        print(f"{k:>11} {len(v):8d} {100*sum(ntok(r) for r in v)/tot:9.1f} {f(pct(tt, 50))} "
              f"{f(pct(tt, 90))} {f(pct(sp, 10)) + ' ':>9} {f(pct(e2e, 50))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dirs", nargs="+")
    ap.add_argument("--sessions", help="the traffic's recorded sessions (jsonl.gz); a glob is expanded")
    ap.add_argument("--cut", type=float, default=0.2, help="latency cut d used in the price line (default 0.2)")
    args = ap.parse_args()
    runs = sorted((stats(d) for d in args.result_dirs), key=lambda s: s["N"])
    base = runs[0]
    print(f"{'N':>4} {'X req/s':>8} {'X/N rel':>7} {'R s':>7} {'Z s':>7} {'busy s':>6} {'out tok/s':>9} "
          f"{'ttft p90':>8} {'tok/s p10':>9} {'income':>8}  dir")
    for s in runs:
        rel = (s["X"] / s["N"]) / (base["X"] / base["N"]) if base["X"] else 0
        inc = f"{s['income']:8.2f}" if s["income"] is not None else "     n/a"
        print(f"{s['N']:4d} {s['X']:8.3f} {rel:7.2f} {s['R']:7.2f} {s['Z'] or 0:7.2f} {s['busy']:6.2f} {s['out_tps']:9.0f} "
              f"{s['ttft_p90'] or 0:8.2f} {s['tps_p10'] or 0:9.1f} {inc}  {s['dir']}")
    for s in runs:
        d = args.cut
        print(f"N={s['N']}: a {100*d:.0f}% cut of every latency adds at most {100*(1/(1 - s['busy']*d) - 1):.1f}% throughput "
              f"at this load (busy share {s['busy']:.2f}); more lanes add income only while X/N stays near 1")
    if len(runs) > 1:
        knee = next((s for s in runs[1:] if (s["X"] / s["N"]) / (base["X"] / base["N"]) < 0.9), None)
        print(f"knee: per-lane throughput first falls 10% below the lightest run at N={knee['N']}" if knee
              else "knee: not reached; per-lane throughput is within 10% of the lightest run at every load")
    if args.sessions:
        paths = glob.glob(args.sessions)
        if paths:
            classes(runs[-1]["recs"], paths[0])
        else:
            print(f"no sessions file matches {args.sessions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
