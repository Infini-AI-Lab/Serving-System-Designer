#!/usr/bin/env python3
"""paired_compare: is run B better than run A, and by how much, with a bootstrap interval. No GPU, no server.

    paired_compare.py A B                         two filed runs: RESULT_DIRs, result.json paths, M ids or traces
    paired_compare.py M12 M15 --repeat M13        M13 = A again: the run-to-run spread printed beside the interval
    paired_compare.py A B --unit time --block 60  resample 60 s blocks of the window instead of trajectories
    paired_compare.py A B --prices 0.065,0.065,0.26 --json      prices per million tokens: input, cached input, output

A run is read from its details.json (the replay's per-request records) and result.json. An `M<k>` id is looked up in
the design manager ($TASK_WORKDIR/explore/memory.json: the measurement's `path`, or its kept trace). Prices come from
--prices, else from /traffic/*/reference.json (`pricing_usd_per_million_tokens`), else the tool refuses.

What is paired. The replay draws trajectory p (a session and a start point inside it) from the seed and p alone, so two
runs on one seed send the same trajectories in the same order whatever the server; only how many of them fit in the
window, and when each request goes out, depends on the server. The unit is therefore the trajectory: each run's
income is split by trajectory (a failed request earns 0; a trajectory a run never reached earns 0 in that run), and
the bootstrap resamples trajectories with replacement, the same draw for both runs, recomputing
    ratio = income_B / income_A      (the window and GPU count are the same constant on both sides)
Requests inside one trajectory share a context and a lane, so they are not independent; resampling whole
trajectories (a cluster bootstrap) keeps that. --unit time resamples fixed blocks of the window (paired by block
index) instead: use it when a run has few trajectories (fewer than about 30) or when one trajectory dominates.
The trajectory interval is the wider one: the trajectories only the faster run reached count 0 in the other, and how
many of them a resample holds moves the ratio. The time interval is narrower but treats blocks as exchangeable, which
a window whose contexts deepen as it goes is not. Read both when they disagree about whether 1 is inside.

What the interval means, and what it does not. It is the uncertainty from WHICH trajectories the window happened to
hold: a proxy for "would it hold on another draw of the traffic", not for run-to-run timing noise on the same draw.
The run-to-run part is measured, not modelled: pass --repeat with a second run of A's configuration on A's seed, and
the A-vs-A' ratio is printed beside the interval. A change whose interval excludes 1 and whose ratio is further from 1
than the repeat's is a change on this seed; whether it holds on others is a run on another seed (the heaviest first).

Latency is compared on the requests BOTH runs completed (matched by trajectory and request index). The faster server
reaches later, deeper-context requests that the slower one never sent, so its unmatched TTFT p90 is taken over harder
requests; the matched set compares like with like. Its interval resamples trajectories too.

Single-request samples (the `explore verify --route single` evidence: a micro-benchmark, prefill_curve.py probes,
timed /generate calls of the parent and the candidate engine):
    paired_compare.py --samples A.jsonl B.jsonl --field ms --key n,L      paired by key, lower is better
    paired_compare.py --samples A.txt B.txt                                 one number a line, unpaired
Each line is a JSON object (the value under --field, the pairing key from the fields in --key) or a bare number.
Paired: per key, the median of that key's repeats on each side, then the median over keys of B/A, with a bootstrap
over keys. Unpaired: median(B) / median(A), each side resampled on its own. Drop warm-up samples before you pass them
(the first call at a new shape compiles or autotunes), and take A and B alternately (A B A B ...) when one server can
host both, so a drift of clocks or of the host lands on both sides.

Exit 0 when it printed a comparison, 2 when the runs cannot be paired (different seed or window) or cannot be read.
"""
import argparse
import glob
import gzip
import json
import os
import random
import sys
from pathlib import Path

WORKDIR = Path(os.environ.get("TASK_WORKDIR", "/workspace"))


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return json.load(f)


def resolve(ref):
    """(details, result) for a RESULT_DIR, a result.json, a details.json(.gz) or an M id."""
    p = Path(ref)
    if not p.exists() and ref[:1] == "M" and ref[1:].isdigit():
        mem = read_json(WORKDIR / "explore" / "memory.json")
        m = next((x for x in mem.get("measurements", []) if x.get("id") == ref), None)
        if not m:
            sys.exit(f"paired_compare: no measurement {ref} in {WORKDIR / 'explore' / 'memory.json'}")
        res = Path(m["path"])
        det = res.with_name("details.json")
        if not det.is_file() and m.get("trace"):
            det = Path(m["trace"])
        return read_json(det), (read_json(res) if res.is_file() else {})
    if p.is_dir():
        return read_json(p / "details.json"), (read_json(p / "result.json") if (p / "result.json").is_file() else {})
    if p.name == "result.json":
        return read_json(p.with_name("details.json")), read_json(p)
    det = read_json(p)
    res = p.with_name("result.json")
    return det, (read_json(res) if res.is_file() else {})


def prices(arg):
    if arg:
        a, c, o = (float(x) for x in arg.split(","))
        return {"input": a, "cached_input": c, "output": o}
    for ref in sorted(glob.glob("/traffic/*/reference.json")):
        got = (read_json(ref) or {}).get("pricing_usd_per_million_tokens")
        if got:
            return got
    sys.exit("paired_compare: no prices: pass --prices IN,CACHED,OUT (per million tokens; reference.json has them)")


def load(ref, price, block):
    det, res = resolve(ref)
    recs = [r for r in det.get("records") or [] if r.get("t_send") is not None]
    if not recs:
        sys.exit(f"paired_compare: {ref}: no records in details.json")
    t0 = min(r["t_send"] for r in recs)
    by_traj, by_block, reqs = {}, {}, {}
    for r in recs:
        if r.get("primer"):
            continue
        usd = 0.0
        if r.get("ok"):
            out = r.get("output_tokens")
            if out is None:
                out = min(r.get("reported_output_tokens") or 0, r.get("max_tokens") or 0)
            cached = min(max(0, r.get("cached_tokens") or 0), r["input_tokens"])
            usd = ((r["input_tokens"] - cached) * price["input"] + cached * price["cached_input"]
                   + out * price["output"]) / 1e6
            if r.get("t_first") is not None:
                tps = (out - 1) / (r["t_last"] - r["t_first"]) if out >= 2 and r["t_last"] > r["t_first"] else None
                reqs[(r["position"], r["request"])] = (r["t_first"] - r["t_send"], tps)
        by_traj[r["position"]] = by_traj.get(r["position"], 0.0) + usd
        b = int((r.get("t_done") or r["t_send"]) - t0) // block
        by_block[b] = by_block.get(b, 0.0) + usd
    m = (res or {}).get("metrics") or {}
    run = det.get("run") or {}
    return {"ref": ref, "traj": by_traj, "block": by_block, "reqs": reqs, "metrics": m, "gate": (res or {}).get("gate"),
            "seed": m.get("seed", run.get("seed")), "window": m.get("duration_s", run.get("duration_s")),
            "load": m.get("concurrency")}


def boot_ratio(a, b, keys, n, rng):
    """Percentile interval of sum(b)/sum(a) over a paired resample of keys, and the share of draws above 1."""
    keys = list(keys)
    draws = []
    for _ in range(n):
        s = [keys[rng.randrange(len(keys))] for _ in keys]
        sa, sb = sum(a.get(k, 0.0) for k in s), sum(b.get(k, 0.0) for k in s)
        if sa > 0:
            draws.append(sb / sa)
    draws.sort()
    return pct(draws, 2.5), pct(draws, 97.5), sum(1 for d in draws if d > 1) / max(1, len(draws))


def matched_latency(A, B, n, rng):
    common = sorted(set(A["reqs"]) & set(B["reqs"]))
    if len(common) < 10:
        return None
    by_traj = {}
    for k in common:
        by_traj.setdefault(k[0], []).append(k)
    trajs = list(by_traj)

    def stats(keys):
        ta, tb = [A["reqs"][k][0] for k in keys], [B["reqs"][k][0] for k in keys]
        sa = [A["reqs"][k][1] for k in keys if A["reqs"][k][1]]
        sb = [B["reqs"][k][1] for k in keys if B["reqs"][k][1]]
        return pct(ta, 90), pct(tb, 90), pct(sa, 10), pct(sb, 10)

    a90, b90, a10, b10 = stats(common)
    d_ttft, d_tps = [], []
    for _ in range(n):
        keys = [k for _ in trajs for k in by_traj[trajs[rng.randrange(len(trajs))]]]
        x = stats(keys)
        if x[0] and x[1]:
            d_ttft.append(x[1] / x[0])
        if x[2] and x[3]:
            d_tps.append(x[3] / x[2])
    d_ttft.sort()
    d_tps.sort()
    return {"requests": len(common), "ttft_p90_a": a90, "ttft_p90_b": b90,
            "ttft_p90_ratio_ci": [pct(d_ttft, 2.5), pct(d_ttft, 97.5)],
            "stream_tps_p10_a": a10, "stream_tps_p10_b": b10,
            "stream_tps_p10_ratio_ci": [pct(d_tps, 2.5), pct(d_tps, 97.5)] if d_tps else None}


def read_samples(path, field, keys):
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            obj = float(line.split(",")[-1])
        if isinstance(obj, dict):
            out.append((tuple(obj.get(k) for k in keys) if keys else None, float(obj[field])))
        else:
            out.append((None, float(obj)))
    return out


def samples_mode(args):
    keys = [k for k in (args.key or "").split(",") if k]
    a, b = read_samples(args.a, args.field, keys), read_samples(args.b, args.field, keys)
    rng = random.Random(0)
    med = lambda v: pct(v, 50)
    if keys:
        ga, gb = {}, {}
        for k, v in a:
            ga.setdefault(k, []).append(v)
        for k, v in b:
            gb.setdefault(k, []).append(v)
        common = sorted(set(ga) & set(gb), key=str)
        if not common:
            print("paired_compare: no key is in both sample files", file=sys.stderr)
            return 2
        pairs = [(k, med(gb[k]) / med(ga[k])) for k in common if med(ga[k])]
        ratios = [r for _, r in pairs]
        point = med(ratios)
        draws = sorted(med([ratios[rng.randrange(len(ratios))] for _ in ratios]) for _ in range(args.n))
        rows = {"paired_keys": len(pairs), "per_key": {str(k): round(r, 4) for k, r in pairs}}
    else:
        va, vb = [v for _, v in a], [v for _, v in b]
        point = med(vb) / med(va)
        draws = sorted(med([vb[rng.randrange(len(vb))] for _ in vb]) / med([va[rng.randrange(len(va))] for _ in va])
                       for _ in range(args.n))
        rows = {"samples_a": len(va), "samples_b": len(vb)}
    lo, hi = pct(draws, 2.5), pct(draws, 97.5)
    out = {"field": args.field, "ratio_b_over_a": point, "ci95": [lo, hi], **rows}
    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"{args.field}: B/A = {point:.4f}, 95% interval {lo:.4f} .. {hi:.4f} "
              f"({rows.get('paired_keys', '')}{' keys, paired' if keys else 'unpaired'}); "
              "for a time, below 1 is faster; gain % for `explore verify` = 100 x (1 - B/A)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="store_true", help="A and B are files of single-request samples, not runs")
    ap.add_argument("--field", default="ms", help="with --samples: the value of a JSON line (default ms)")
    ap.add_argument("--key", help="with --samples: comma-separated fields that pair a sample of A with one of B")
    ap.add_argument("a", help="the base run")
    ap.add_argument("b", help="the changed run")
    ap.add_argument("--repeat", help="a second run of A's configuration on A's seed: the run-to-run spread")
    ap.add_argument("--unit", choices=("trajectory", "time"), default="trajectory")
    ap.add_argument("--block", type=int, default=60, help="seconds per block with --unit time (default 60)")
    ap.add_argument("--n", type=int, default=2000, help="bootstrap draws (default 2000)")
    ap.add_argument("--prices", help="IN,CACHED,OUT in $ per million tokens (default: /traffic/*/reference.json)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    if args.samples:
        return samples_mode(args)
    price = prices(args.prices)
    rng = random.Random(0)                      # fixed: the same two runs always print the same interval
    A, B = load(args.a, price, args.block), load(args.b, price, args.block)
    if A["seed"] != B["seed"] or A["window"] != B["window"]:
        print(f"paired_compare: not a pair: seed {A['seed']} vs {B['seed']}, window {A['window']} vs {B['window']} s; "
              "compare runs on one seed and one window", file=sys.stderr)
        return 2
    unit = "traj" if args.unit == "trajectory" else "block"
    keys = set(A[unit]) | set(B[unit])
    ia, ib = sum(A[unit].values()), sum(B[unit].values())
    lo, hi, p_up = boot_ratio(A[unit], B[unit], keys, args.n, rng)
    out = {"a": args.a, "b": args.b, "seed": A["seed"], "window_s": A["window"], "load_a": A["load"], "load_b": B["load"],
           "gate_a": A["gate"], "gate_b": B["gate"], "unit": args.unit, "units": len(keys),
           "income_ratio": ib / ia if ia else None, "ci95": [lo, hi], "share_of_draws_above_1": p_up,
           "filed_income_ratio": (B["metrics"].get("income_per_gpu_hour") or 0) / A["metrics"]["income_per_gpu_hour"]
           if A["metrics"].get("income_per_gpu_hour") else None,
           "matched_latency": matched_latency(A, B, min(args.n, 500), rng)}
    if args.repeat:
        R = load(args.repeat, price, args.block)
        ir = sum(R[unit].values())
        out["repeat"] = {"run": args.repeat, "ratio_to_a": ir / ia if ia else None, "seed": R["seed"]}
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    f = lambda x: "n/a" if x is None else f"{x:.3f}"
    print(f"seed {out['seed']}, window {out['window_s']} s; load A {out['load_a']} B {out['load_b']}; "
          f"gate A {out['gate_a']} B {out['gate_b']}")
    print(f"income B/A = {f(out['income_ratio'])}  (filed incomes: {f(out['filed_income_ratio'])}; a gap between the two "
          "means prices or records differ from the replay's)")
    print(f"95% interval {f(lo)} .. {f(hi)} over {len(keys)} {args.unit} units; {p_up:.0%} of draws above 1")
    if args.repeat:
        print(f"run-to-run: A again / A = {f(out['repeat']['ratio_to_a'])}  (a change smaller than this distance from 1 "
              "is not shown by one pair)")
    ml = out["matched_latency"]
    if ml:
        print(f"matched requests {ml['requests']}: TTFT p90 {f(ml['ttft_p90_a'])} -> {f(ml['ttft_p90_b'])} s "
              f"(B/A interval {f(ml['ttft_p90_ratio_ci'][0])} .. {f(ml['ttft_p90_ratio_ci'][1])}); "
              f"stream p10 {f(ml['stream_tps_p10_a'])} -> {f(ml['stream_tps_p10_b'])} tok/s")
    if A["gate"] == 0 or B["gate"] == 0:
        print("a run failed its gate: its income is not a result, whatever the interval says")
    return 0


if __name__ == "__main__":
    sys.exit(main())
