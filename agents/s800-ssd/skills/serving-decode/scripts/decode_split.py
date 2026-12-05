#!/usr/bin/env python3
"""decode_split: split a run's decode share into parts that each have a signal, and fit the step-time curve C(B).

    decode_split.py curve ROOFLINE_JSON [ROOFLINE_JSON ...] [--gate TOKS] [--batch B]
        fit C(B) ~ a + b*B on the decode table of `roofline run M<k> --json` (one file per run; two or more are compared
        at the batches they share). Prints a, b, the fit's error, tokens/s by batch, E/b, the largest batch under a
        stream-speed gate, and what one more row is worth at the served batch.
    decode_split.py split RESULT_DIR ROOFLINE_JSON [--trace TRACE.json.gz] [--gate TOKS]
        RESULT_DIR holds the run's details.json (records with t_send, t_first, t_last, output_tokens). The roofline JSON
        is the same run's `roofline run M<k> --json`; or pass `--measurement M<k>` in place of the file to run it here.
        TRACE is a profiler trace of a REPEAT of the same configuration (`profile-traffic`): its shares are used, its
        absolute times are not. Prints the decode share, the stall part of stream time (time behind prefill), and the
        cycle at the served batch split into host gap, draft, small kernels, the byte floor and kernel time above it,
        each with its signal and the lookup that lists what acts on it, and the bound on income for halving each part.

Nothing here needs a GPU: it reads files. Read the parts as an ordering of where the time is, not as exact milliseconds:
the floor is bytes over sustained bandwidth for the whole step, and the trace's shares are of a profiled step.
"""
import argparse
import bisect
import gzip
import importlib.machinery
import importlib.util
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SMALL_US = 20.0                                   # roofline step's own line between launch-bound and work-bound kernels


def load_roofline():
    """roofline as a module (its kernel registry and step spans), from the skill tree or from PATH."""
    path = HERE.parents[1] / "serving-measurement" / "roofline"
    if not path.is_file():
        found = shutil.which("roofline")
        if not found:
            return None
        path = Path(found).resolve()
    spec = importlib.util.spec_from_loader("roofline_tool", importlib.machinery.SourceFileLoader("roofline_tool", str(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_analysis(arg):
    """The `analysis` of `roofline run --json`: from a file, or by running roofline for a measurement id (M<k>)."""
    if Path(arg).is_file():
        d = json.loads(Path(arg).read_text())
    else:
        out = subprocess.run(["roofline", "run", arg, "--json"], capture_output=True, text=True, check=True).stdout
        d = json.loads(out)
    return d.get("analysis", d)


def fit(rows):
    """Least squares of step_ms on batch, weighted by the seconds each batch was seen. Returns a, b, rms error in ms."""
    pts = [(r["batch"], r["step_ms"], max(r.get("samples", 1), 1)) for r in rows if r.get("step_ms")]
    if len({p[0] for p in pts}) < 2:
        return None
    w = sum(p[2] for p in pts)
    mx = sum(p[0] * p[2] for p in pts) / w
    my = sum(p[1] * p[2] for p in pts) / w
    sxx = sum(p[2] * (p[0] - mx) ** 2 for p in pts)
    b = sum(p[2] * (p[0] - mx) * (p[1] - my) for p in pts) / sxx
    a = my - b * mx
    rms = (sum(p[2] * (p[1] - a - b * p[0]) ** 2 for p in pts) / w) ** 0.5
    return a, b, rms


def accept_of(analysis):
    e = (analysis.get("serving") or {}).get("accept_mean") or 0
    return e if e >= 1 else 1.0


def curve_lines(name, analysis, gate=None, batch=None):
    rows = analysis.get("decode_by_batch") or []
    f = fit(rows)
    e = accept_of(analysis)
    served = batch or (analysis.get("serving") or {}).get("batch_mean") or 0
    out = [f"{name}: {len(rows)} batches in decode-only windows, tokens per step E = {e:.2f}"]
    if not f:
        return out + ["  fewer than two batches: no fit (a run at another load adds a point)"], None
    a, b, rms = f
    lo, hi = min(r["batch"] for r in rows), max(r["batch"] for r in rows)
    out.append(f"  C(B) = {a:.2f} + {b:.3f} x B ms   (rms error {rms:.2f} ms; fitted on B {lo}..{hi}; outside it, measure)")
    if a <= 0 or b <= 0:
        out.append("  a or b is not positive: the table mixes contexts or the batches are too close; read the rows, not the fit")
    out.append(f"  {'B':>5}{'step ms':>9}{'fit ms':>8}{'tok/s':>9}{'stream tok/s':>14}{'floor ms':>10}{'a share':>9}")
    for r in rows:
        c = a + b * r["batch"]
        out.append(f"  {r['batch']:>5}{r['step_ms']:>9.2f}{c:>8.2f}{e * r['batch'] / r['step_ms'] * 1e3:>9.0f}"
                   f"{e / r['step_ms'] * 1e3:>14.1f}{r.get('floor_ms', 0):>10.2f}{a / c:>9.0%}")
    if b > 0:
        out.append(f"  tokens/s levels off at E/b = {e / b * 1e3:.0f}; half of that is reached at B = a/b = {a / b:.0f}")
    if served:
        c = a + b * served
        out.append(f"  at the served batch {served:g}: C = {c:.2f} ms, fixed part a/C = {a / c:.0%}, per-row part {b * served / c:.0%}; "
                   f"one more row adds {e * a / c ** 2 * 1e3:.1f} tok/s")
    if gate and b > 0:
        bg = (e / gate * 1e3 - a) / b
        out.append(f"  largest batch at stream speed {gate:g} tok/s: B_g = (E/g - a)/b = {bg:.0f}"
                   + (" (beyond the fitted range)" if bg > hi else ""))
    return out, (a, b, e)


def cmd_curve(args):
    fits = []
    for path in args.roofline:
        lines, f = curve_lines(path, read_analysis(path), args.gate, args.batch)
        print("\n".join(lines) + "\n")
        fits.append((path, f))
    good = [(p, f) for p, f in fits if f]
    if len(good) >= 2:
        (p0, (a0, b0, e0)), rest = good[0], good[1:]
        for p, (a, b, e) in rest:
            print(f"{p} against {p0}: a {a - a0:+.2f} ms, b {b - b0:+.4f} ms a row, E {e - e0:+.2f}. A change in a pays most at "
                  "small batch; a change in b grows with batch and context.")


def stream_records(result_dir):
    d = json.loads((Path(result_dir) / "details.json").read_text())
    recs = [r for r in d.get("records") or [] if r.get("ok", True) and r.get("t_first") and r.get("t_last")]
    gate = ((d.get("slo") or {}).get("stream_tokens_per_s") or {}).get("min")
    return recs, gate


def n_out(r):
    return r.get("output_tokens") or r.get("reported_output_tokens") or 0


def concurrency(recs):
    """For each streaming request, the mean number of requests streaming during its own stream (itself included)."""
    events = sorted([(r["t_first"], 1) for r in recs] + [(r["t_last"], -1) for r in recs])
    times, integral, levels, level, acc = [], [], [], 0, 0.0
    for i, (t, d) in enumerate(events):
        if i:
            acc += level * (t - events[i - 1][0])
        level += d
        times.append(t)
        integral.append(acc)                       # streaming-seconds up to this event
        levels.append(level)                       # requests streaming just after it

    def at(t):
        i = bisect.bisect_right(times, t) - 1
        return 0.0 if i < 0 else integral[i] + levels[i] * (t - times[i])
    return [(at(r["t_last"]) - at(r["t_first"])) / max(r["t_last"] - r["t_first"], 1e-9) for r in recs]


def trace_shares(rf, path):
    """Shares of a decode cycle in a profiled trace: busy, draft kernels, small kernels; and family ms by decode step."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    kernels = sorted((e["ts"], e["ts"] + e["dur"], e.get("name", "?")) for e in events
                     if e.get("ph") == "X" and e.get("cat") == "kernel")
    spans = rf.step_spans(events)
    targets = [s for s in spans if s["target"]]
    if not kernels or len(targets) < 2:
        return None
    starts, kstarts = [s["start"] for s in spans], [k[0] for k in kernels]
    win = busy = draft = small = 0.0
    fam, bss, steps = {}, [], 0
    pairs = [(a, b) for a, b in zip(targets, targets[1:]) if a["stage"] == "decode"]
    if not pairs:
        return None
    # a window far longer than the median spans a step the trace did not record (a profile of one stage only)
    cap = 3 * statistics.median(b["start"] - a["start"] for a, b in pairs)
    for a, b in pairs:
        lo, hi = a["start"], b["start"]
        if hi - lo > cap:
            continue
        inside = kernels[bisect.bisect_left(kstarts, lo):bisect.bisect_left(kstarts, hi)]
        win += hi - lo
        busy += rf.union([(s, min(e, hi)) for s, e, _ in inside])
        for s, e, name in inside:
            j = rf.owner_of(spans, starts, s)
            if j is not None and not spans[j]["target"]:
                draft += e - s
            elif e - s < SMALL_US:
                small += e - s
            fam[rf.family(name)] = fam.get(rf.family(name), 0.0) + (e - s) / 1e3
        bss.append(a["bs"])
        steps += 1
    if not steps:
        return None
    return {"steps": steps, "busy": busy / win, "draft": draft / win, "small": small / win, "step_ms": win / steps / 1e3,
            "bs_median": statistics.median(bss), "family_ms": {k: v / steps for k, v in fam.items()}}


def cmd_split(args):
    recs, slo_gate = stream_records(args.result)
    analysis = read_analysis(args.measurement or args.roofline)
    gate = args.gate or slo_gate
    rows = analysis.get("decode_by_batch") or []
    f = fit(rows)
    e = accept_of(analysis)
    total = sum(r["t_last"] - r["t_send"] for r in recs)
    stream = sum(r["t_last"] - r["t_first"] for r in recs)
    share = stream / total if total else 0
    print(f"map.decode (stream time over request time): {share:.1%} of {len(recs)} requests")
    if not f:
        print("the decode table has fewer than two batches: the stall part needs C(B); split stops here")
        return
    a, b, _ = f
    lo, hi = min(r["batch"] for r in rows), max(r["batch"] for r in rows)
    conc = concurrency(recs)
    stall = clean = 0.0
    itl, itl_pred = [], []
    for r, bq in zip(recs, conc):
        n = n_out(r)
        if n < 2:
            continue
        c = a + b * min(max(bq, lo), hi)
        t = r["t_last"] - r["t_first"]
        pred = (n - 1) * c / e / 1e3
        stall += max(0.0, t - pred)
        clean += min(t, pred)
        itl.append(t / (n - 1) * 1e3)
        itl_pred.append(c / e)
    weights = [(r["t_last"] - r["t_first"]) for r in recs]
    served = sum(x * w for x, w in zip(conc, weights)) / max(sum(weights), 1e-9)
    c_star = a + b * min(max(served, lo), hi)
    sigma = stall / max(stall + clean, 1e-9)
    q = lambda v, p: sorted(v)[int(p * (len(v) - 1))] if v else 0
    print(f"served batch (stream-weighted, client clock) {served:.1f}; C(B) = {a:.2f} + {b:.3f} x B -> {c_star:.2f} ms a step, "
          f"E = {e:.2f}")
    print(f"inter-token ms p10/p50/p90: measured {q(itl, .1):.1f}/{q(itl, .5):.1f}/{q(itl, .9):.1f}, "
          f"from C(B)/E {q(itl_pred, .1):.1f}/{q(itl_pred, .5):.1f}/{q(itl_pred, .9):.1f}")
    parts = [("stall behind prefill", sigma, "run.decode_p10, step.prefill_ms", "techniques --signal step.prefill_ms")]
    cyc = 1 - sigma
    rf = load_roofline() if args.trace else None
    t = trace_shares(rf, args.trace) if rf else None
    if args.trace and not t:
        print("the trace has no decode step spans (SGLang 0.5.22's step[...] annotations): cycle not split")
    floor = None
    if rows and rows[0].get("floor_ms") is not None:
        near = min(rows, key=lambda r: abs(r["batch"] - served))
        floor = near.get("floor_ms")
    if t:
        gap, draft, small = (1 - t["busy"]), t["draft"], t["small"]
        f_share = min(floor / c_star, max(0.0, 1 - gap - draft - small)) if floor else 0.0
        k_share = max(0.0, 1 - gap - draft - small - f_share)
        print(f"trace: {t['steps']} decode steps at median batch {t['bs_median']:g} (profiled {t['step_ms']:.2f} ms each); "
              f"busy {t['busy']:.0%}, draft {draft:.0%}, kernels under {SMALL_US:g} us {small:.0%}")
        if abs(t["bs_median"] - served) > 0.25 * max(served, 1):
            print("  the profiled batch is far from the served one: profile at the served load before trusting the shares")
        parts += [("host gap", cyc * gap, "step.busy, step.schedule_cpu", "techniques --signal step.busy"),
                  ("draft and catch-up", cyc * draft, "step.draft, kernel.spec", "techniques --signal step.draft"),
                  ("small kernels", cyc * small, "step.small_kernels", "techniques --signal step.small_kernels"),
                  ("byte floor", cyc * f_share, "hw.decode_hbm, hw.decode_step", "techniques --signal hw.decode_hbm"),
                  ("kernel time above the floor", cyc * k_share, "kernel.<family> below", "techniques --signal kernel.<family>")]
    else:
        parts.append(("decode cycle (unsplit: pass --trace)", cyc, "step.decode_ms", "techniques --signal step.decode_ms"))
    print(f"\n{'part of stream time':<38}{'share':>7}{'ms/token':>10}{'of request time':>17}{'halved':>8}  signal; lookup")
    for name, s, sig, look in parts:
        req = share * s
        per_tok = s * (c_star / e) / max(cyc, 1e-9) if name != "stall behind prefill" else (q(itl, .5) - q(itl_pred, .5))
        print(f"{name:<38}{s:>7.1%}{per_tok:>10.2f}{req:>17.1%}{1 / (1 - req / 2) - 1:>+8.1%}  {sig}; {look}")
    print("halved: at most 1/(1 - s/2) - 1 of income at the same load, s the part of request time; less by the lanes' idle share"
          " (`explore map`), and nothing unless a lane waits on it or a gate binds")
    if t:
        ids = rf.family_signals() if hasattr(rf, "family_signals") else {}
        top = sorted(t["family_ms"].items(), key=lambda kv: -kv[1])[:6]
        print("\nkernel families in the profiled decode steps (profiled ms a step: compare them with each other, not with C):")
        for fam_name, ms in top:
            print(f"  {ms:>7.3f}  {fam_name:<30}{ids.get(fam_name, '-')}")
    if gate and a > 0 and b > 0:
        tps = [1e3 / x for x in itl]
        free = [1e3 / x for x in itl_pred]
        print(f"\nstream-speed gate {gate:g} tok/s: p10 measured {q(tps, .1):.1f}, without the stall {q(free, .1):.1f}; "
              f"C(B)/E alone meets the gate up to B_g = {(e / gate * 1e3 - a) / b:.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("curve", help="fit C(B) on roofline decode tables")
    s.add_argument("roofline", nargs="+", help="`roofline run M<k> --json` output files, or measurement ids")
    s.add_argument("--gate", type=float, help="stream-speed gate in tokens/s per stream")
    s.add_argument("--batch", type=float, help="the served batch (default: the run's decode batch mean)")
    s.set_defaults(func=cmd_curve)
    s = sub.add_parser("split", help="split the decode share of one run")
    s.add_argument("result", help="RESULT_DIR with details.json")
    s.add_argument("roofline", nargs="?", help="`roofline run M<k> --json` output of the same run")
    s.add_argument("--measurement", help="run `roofline run M<k> --json` here instead of reading a file")
    s.add_argument("--trace", help="profiler trace of a repeat of the configuration")
    s.add_argument("--gate", type=float, help="stream-speed gate (default: the run's own slo)")
    s.set_defaults(func=cmd_split)
    args = ap.parse_args()
    if args.cmd == "split" and not (args.roofline or args.measurement):
        ap.error("split needs the run's roofline JSON or --measurement M<k>")
    args.func(args)


if __name__ == "__main__":
    main()
