#!/usr/bin/env python3
"""spec_breakeven: the draft depth worth running at each batch, from measured acceptance and a measured step-time curve.

    spec_breakeven.py --hist requests.jsonl --table steps.csv
    spec_breakeven.py --accept-len 2.6 --depth 3 --model a=11.2,b=0.21,r=0.05,c=0.9,e=0.01 --batches 1,8,16,32,64
    spec_breakeven.py --hist-list 410,260,170,330 --table steps.csv --gate 20 --json

Acceptance (one of):
  --hist FILE...      JSON or JSONL (request logs, /generate or /v1/completions responses, copy_bound.py --json): every
                      `spec_correct_drafts_histogram` found anywhere is summed. h[k] = verifies that accepted k drafts.
  --hist-list N,N,..  the same histogram typed in.
  --accept-len L --depth G   the server log's `accept len` (it counts the bonus token) at a chain of depth G; solved for
                      a constant per-position acceptance a with (1 - a^(G+1)) / (1 - a) = L.
  --alpha a           a constant per-position acceptance.
Survival S(k) = P(at least k drafts accepted); expected tokens per verify E(g) = S(0) + ... + S(g), with S(0) = 1 (the
bonus token). A histogram measured at depth G says nothing past G: beyond it S is extended by the last measured ratio
S(G)/S(G-1) and the row is marked `x` (extrapolated). A histogram from a tree (topk > 1) gives the tree's E, not a chain's.

Step time (one of):
  --table FILE        CSV with header batch,steps,step_ms (steps 0 = plain decode, the same server without drafting);
                      interpolated linearly in batch within each depth, never extrapolated outside the measured batches.
  --model a=..,b=..,r=..,c=..,e=..   T(B, g) = a + b*B + r*B*g + g*(c + e*B) ms. a, b: the plain decode curve C(B) = a + b*B
                      (decode_split.py curve); r: the cost of one more verified row per request (<= b: weights and the KV
                      are read once per request, a row adds compute); c + e*B: one draft step at batch B (roofline step,
                      step.draft). Omitted terms are 0; an omitted r is taken as b, the pessimistic case.

Prints, per batch: the depth with the most tokens per ms over the batch (B * E(g) / T(B, g)), its gain over plain decode,
the per-request stream rate E(g) / T at that depth (against --gate tokens/s), and the marginal test of the next depth
E(g+1)/E(g) against T(g+1)/T(g). Then a `--speculative-adaptive-config` JSON that pins the measured best depth per batch
bucket (one candidate per bucket: the stock EMA cannot move it, the bucket routing does). Nothing here needs a GPU.
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def find_hists(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "spec_correct_drafts_histogram" and isinstance(v, list) and v and all(isinstance(x, (int, float)) for x in v):
                out.append(v)
            else:
                find_hists(v, out)
    elif isinstance(obj, list):
        for v in obj:
            find_hists(v, out)


def load_hist(paths):
    found = []
    for p in paths:
        text = Path(p).read_text(errors="replace")
        try:
            find_hists(json.loads(text), found)
            continue
        except ValueError:
            pass
        for line in text.splitlines():
            i = line.find("{")
            if i < 0:
                continue
            try:
                find_hists(json.loads(line[i:]), found)
            except ValueError:
                pass
    if not found:
        sys.exit("no spec_correct_drafts_histogram in the given files (was the server speculating, and were they returned?)")
    n = max(len(h) for h in found)
    total = [0.0] * n
    for h in found:
        for k, c in enumerate(h):
            total[k] += c
    return total, len(found)


def survival_from_hist(h):
    n = sum(h)
    if n <= 0:
        sys.exit("empty histogram")
    s, tail = [], n
    for c in h:
        s.append(tail / n)
        tail -= c
    return s                                  # s[k] = P(>= k accepted), k = 0 .. G


def alpha_from_accept_len(L, G):
    if L <= 1.0:
        return 0.0
    if L >= G + 1:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        a = (lo + hi) / 2
        e = sum(a ** k for k in range(G + 1))
        lo, hi = (a, hi) if e < L else (lo, a)
    return (lo + hi) / 2


def survival_at(s, k):
    """S(k), extending past the measured depth by the last ratio. Returns (value, extrapolated)."""
    if k < len(s):
        return s[k], False
    if len(s) < 2 or s[-2] <= 0:
        return 0.0, True
    r = s[-1] / s[-2]
    return s[-1] * r ** (k - len(s) + 1), True


def expected(s, g):
    vals = [survival_at(s, k) for k in range(g + 1)]
    return sum(v for v, _ in vals), any(x for _, x in vals)


def load_table(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.setdefault(int(r["steps"]), []).append((float(r["batch"]), float(r["step_ms"])))
    return {g: sorted(v) for g, v in rows.items()}


def table_time(tab, B, g):
    pts = tab.get(g)
    if not pts or B < pts[0][0] or B > pts[-1][0]:
        return None
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if b0 <= B <= b1:
            return t0 if b1 == b0 else t0 + (t1 - t0) * (B - b0) / (b1 - b0)
    return pts[0][1] if pts[0][0] == B else None


def model_time(m, B, g):
    b = m.get("b", 0.0)
    r = m.get("r", b)
    return m.get("a", 0.0) + b * B + r * B * g + g * (m.get("c", 0.0) + m.get("e", 0.0) * B)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hist", nargs="+")
    ap.add_argument("--hist-list")
    ap.add_argument("--accept-len", type=float)
    ap.add_argument("--depth", type=int, help="the chain depth the --accept-len was measured at")
    ap.add_argument("--alpha", type=float)
    ap.add_argument("--table")
    ap.add_argument("--model")
    ap.add_argument("--batches", help="batches to evaluate (default: those in the table, else 1,2,4,8,16,32,64,128)")
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--gate", type=float, help="per-request stream speed the SLO requires, tokens/s")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    note = ""
    if a.hist:
        h, nreq = load_hist(a.hist)
        s, note = survival_from_hist(h), f"histogram of {int(sum(h))} verifies from {nreq} records, measured to depth {len(h) - 1}"
    elif a.hist_list:
        h = [float(x) for x in a.hist_list.split(",")]
        s, note = survival_from_hist(h), f"histogram of {int(sum(h))} verifies, measured to depth {len(h) - 1}"
    elif a.accept_len is not None:
        if a.depth is None:
            sys.exit("--accept-len needs --depth (the chain depth it was measured at)")
        al = alpha_from_accept_len(a.accept_len, a.depth)
        s, note = [al ** k for k in range(a.max_depth + 1)], f"constant acceptance a={al:.3f} solved from accept len {a.accept_len} at depth {a.depth}"
    elif a.alpha is not None:
        s, note = [a.alpha ** k for k in range(a.max_depth + 1)], f"constant acceptance a={a.alpha}"
    else:
        sys.exit("give acceptance: --hist, --hist-list, --accept-len with --depth, or --alpha")

    if a.table:
        tab = load_table(a.table)
        if 0 not in tab:
            sys.exit("the table needs steps=0 rows: plain decode at the same batches")
        T = lambda B, g: table_time(tab, B, g)
        depths = sorted(g for g in tab if g <= a.max_depth)
        batches = sorted({b for v in tab.values() for b, _ in v})
    elif a.model:
        m = {k: float(v) for k, v in (kv.split("=") for kv in a.model.split(","))}
        T = lambda B, g: model_time(m, B, g)
        depths = list(range(a.max_depth + 1))
        batches = [1, 2, 4, 8, 16, 32, 64, 128]
    else:
        sys.exit("give step times: --table or --model")
    if a.batches:
        batches = [float(x) for x in a.batches.split(",")]

    rows = []
    for B in batches:
        t0 = T(B, 0)
        if not t0:
            continue
        cand = []
        for g in depths:
            t = T(B, g)
            if t is None:
                continue
            e, x = expected(s, g)
            cand.append({"steps": g, "E": e, "T_ms": t, "tok_per_ms": B * e / t, "stream_tok_s": 1000 * e / t, "extrapolated": x})
        best = max(cand, key=lambda c: c["tok_per_ms"])
        nxt = next((c for c in cand if c["steps"] > best["steps"]), None)
        rows.append({"batch": B, "best": best, "plain_tok_per_ms": B / t0, "gain": best["tok_per_ms"] / (B / t0),
                     "next": None if not nxt else {"steps": nxt["steps"], "E_ratio": nxt["E"] / best["E"], "T_ratio": nxt["T_ms"] / best["T_ms"]},
                     "all": cand})

    cfg, prev = {}, None
    for r in rows:
        g = r["best"]["steps"]
        if g != prev:
            cfg[str(int(r["batch"]))] = {"candidate_steps": [g]}
            prev = g
    if rows and str(int(rows[0]["batch"])) != "1" and "1" not in cfg:
        cfg = {"1": {"candidate_steps": [rows[0]["best"]["steps"]]}, **cfg}

    if a.json:
        print(json.dumps({"acceptance": note, "survival": s, "rows": rows, "adaptive_config": cfg}, indent=1))
        return
    print(f"acceptance: {note}")
    print("survival S(k): " + " ".join(f"{v:.3f}" for v in s))
    print(f"{'batch':>6} {'best g':>6} {'E(g)':>6} {'T ms':>8} {'tok/ms':>8} {'plain':>8} {'gain':>6} {'stream t/s':>10}  next depth: E ratio vs T ratio")
    for r in rows:
        b = r["best"]
        gate = "" if not a.gate else ("  under gate" if b["stream_tok_s"] < a.gate else "")
        nx = "" if not r["next"] else f"g={r['next']['steps']}: {r['next']['E_ratio']:.3f} vs {r['next']['T_ratio']:.3f}"
        print(f"{r['batch']:>6g} {b['steps']:>6} {b['E']:>6.2f}{'x' if b['extrapolated'] else ' '}{b['T_ms']:>8.2f} "
              f"{b['tok_per_ms']:>8.3f} {r['plain_tok_per_ms']:>8.3f} {r['gain']:>6.3f} {b['stream_tok_s']:>10.1f}{gate}  {nx}")
    cross = next((r["batch"] for r in rows if r["best"]["steps"] == 0), None)
    print(f"plain decode wins from batch {cross:g}" if cross is not None else "speculation wins at every batch evaluated")
    print("adaptive config pinning these depths (write to a file, pass --speculative-adaptive --speculative-adaptive-config FILE):")
    print(json.dumps(cfg))


if __name__ == "__main__":
    main()
