#!/usr/bin/env python3
"""graph_padding: what the captured CUDA graph ladders cost a run, from its server log alone.

    graph_padding.py SERVER_LOG [--capture 1,2,4,8] [--step-ms A,B] [--add K]

Reads, from an SGLang 0.5.22 server log:
  - the boot lines `Capture <role> <decode|verify|prefill> CUDA graph begin/end ...`: each runner's ladder
    (`bs=[...]` for decode and verify, `num_tokens=[...]` for prefill), its rows per request, capture seconds and GB;
  - every `Decode batch, #running-req: N, ... cuda graph: True|False` line (one per --decode-log-interval steps, so a
    sample of the steps; launch with `--decode-log-interval 1` for every step);
  - every `Prefill batch, ... #new-token: T, ... cuda graph: True|False` line.
Prints, for decode: the running-batch histogram against the ladder, the share of logged steps that ran outside a graph,
the padded rows (bucket - real) as a share of the rows computed, and, with --step-ms A,B (a step-time fit
step_ms = A + B * rows, from `decode_split.py curve`), what the padding costs in ms a step. With --add K it names the K
capture sizes that would remove the most padded rows. For prefill: the share of prefill batches that ran in a graph,
the token padding inside the graph, and the batches above the largest bucket (eager). Nothing here needs a GPU.

Read it as an upper bound on what a better ladder can give: a padded row costs B ms only while the step is
row-proportional (bytes of KV and activations), and more captured sizes cost boot seconds and graph-pool memory, which
come from the KV and state pools. --capture overrides the decode ladder when the log has no capture line.
"""
import argparse
import bisect
import collections
import re
import sys

BEGIN = re.compile(r"Capture (?P<name>[\w ]+?) (?:CUDA|cuda|CPU|NPU) graph begin\. backend=(?P<backend>\w+)"
                   r"(?:, num_tokens_per_req=(?P<tpr>\d+))?(?:, bs=\[(?P<bs>[\d, ]*)\])?(?:, num_tokens=\[(?P<toks>[\d, ]*)\])?")
END = re.compile(r"Capture (?P<name>[\w ]+?) (?:CUDA|cuda|CPU|NPU) graph end\.(?: bs=\[(?P<bs>[\d, ]*)\],)?"
                 r".*?elapsed=(?P<sec>[\d.]+) s, mem usage=(?P<gb>[-\d.]+) GB")
DECODE = re.compile(r"Decode batch(?: \[\d+\])?, #running-req: (?P<n>\d+),.*?(?:cuda|cpu|npu|musa) graph: (?P<g>True|False)")
PREFILL = re.compile(r"Prefill batch(?: \[\d+\])?, #new-seq: \d+, #new-token: (?P<t>\d+),.*?(?:cuda|cpu|npu|musa) graph: (?P<g>True|False)")


def ints(text):
    return [int(x) for x in re.findall(r"\d+", text or "")]


def bucket(ladder, n):
    i = bisect.bisect_left(ladder, n)
    return ladder[i] if i < len(ladder) else None


def padded_rows(ladder, hist):
    """(padded rows, real rows, rows above the ladder) over a histogram {batch: count}."""
    pad = real = over = 0
    for n, c in hist.items():
        b = bucket(ladder, n)
        if b is None:
            over += c
            continue
        pad += (b - n) * c
        real += n * c
    return pad, real, over


def best_additions(ladder, hist, k):
    """Greedy: the k batch sizes that, captured too, remove the most padded rows."""
    ladder, picks = sorted(ladder), []
    for _ in range(k):
        base = padded_rows(ladder, hist)[0]
        gains = [(base - padded_rows(sorted(ladder + [n]), hist)[0], n) for n in hist if n not in ladder and bucket(ladder, n)]
        if not gains or max(gains)[0] <= 0:
            break
        gain, n = max(gains)
        picks.append((n, gain))
        ladder = sorted(ladder + [n])
    return picks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--capture", help="decode ladder, comma separated, when the log has none")
    ap.add_argument("--step-ms", help="A,B of step_ms = A + B * rows at the served batch")
    ap.add_argument("--add", type=int, default=0, help="name the K capture sizes that remove the most padded rows")
    a = ap.parse_args()

    runners, pending = {}, {}
    dec, dec_graph, pre = collections.Counter(), collections.Counter(), []
    with open(a.log, errors="replace") as f:
        for line in f:
            if m := BEGIN.search(line):
                pending[m["name"]] = {"backend": m["backend"], "tpr": int(m["tpr"] or 1), "toks": ints(m["toks"]), "bs": ints(m["bs"])}
            elif m := END.search(line):
                r = pending.pop(m["name"], {"backend": "?", "tpr": 1, "toks": [], "bs": []})
                r.update(bs=ints(m["bs"]) or r["bs"], sec=float(m["sec"]), gb=float(m["gb"]))
                runners[m["name"]] = r
            elif m := DECODE.search(line):
                dec[int(m["n"])] += 1
                dec_graph[m["g"] == "True"] += 1
            elif m := PREFILL.search(line):
                pre.append((int(m["t"]), m["g"] == "True"))

    if runners:
        print("Captured graphs (boot cost: seconds and graph-pool GB taken before the KV and state pools are sized):")
        for name, r in runners.items():
            ladder = r["bs"] or r["toks"]
            print(f"  {name:<18} backend={r['backend']:<10} rows/req={r['tpr']:<3} {r['sec']:>7.1f} s {r['gb']:>6.2f} GB  "
                  f"{len(ladder)} sizes{(' up to ' + str(max(ladder))) if ladder else ''}")
        print(f"  total {sum(r['sec'] for r in runners.values()):.1f} s, {sum(r['gb'] for r in runners.values()):.2f} GB")
    target = next((r for n, r in runners.items() if n.startswith("target") and r["bs"]), None)
    ladder = sorted(ints(a.capture)) if a.capture else sorted(target["bs"]) if target else []
    tpr = target["tpr"] if target else 1

    total = sum(dec.values())
    if total:
        eager = dec_graph[False]
        print(f"\nDecode: {total} logged steps, {eager / total:.1%} outside a graph (cuda graph: False).")
        if ladder:
            pad, real, over = padded_rows(ladder, dec)
            share = pad / (pad + real) if pad + real else 0.0
            print(f"  ladder {ladder[:12]}{' ...' if len(ladder) > 12 else ''} (max {ladder[-1]}), rows/request {tpr}")
            print(f"  padded rows: {share:.1%} of the rows computed in graphs; {over} logged steps above the ladder's top")
            if a.step_ms:
                A, B = (float(x) for x in a.step_ms.split(","))
                waste = sum((bucket(ladder, n) - n) * tpr * B * c for n, c in dec.items() if bucket(ladder, n))
                steps = sum(c for n, c in dec.items() if bucket(ladder, n))
                mean_ms = sum((A + B * n * tpr) * c for n, c in dec.items()) / total
                print(f"  padding costs {waste / max(steps, 1):.3f} ms a step, {waste / max(steps, 1) / mean_ms:.1%} of the "
                      f"mean step ({mean_ms:.2f} ms) at the logged batches")
            for n, gain in best_additions(ladder, dec, a.add):
                print(f"  capture {n}: removes {gain * tpr} padded rows over the logged steps")
        print("  batch  steps  bucket")
        for n in sorted(dec):
            print(f"  {n:>5}  {dec[n]:>5}  {bucket(ladder, n) if ladder else '-'}")
    else:
        print("\nNo `Decode batch` lines: the log is from another engine version, or decode logging is off.")

    if pre:
        toks = next((r["toks"] for n, r in runners.items() if n.endswith("prefill") and r["toks"]), [])
        graphed = [t for t, g in pre if g]
        print(f"\nPrefill: {len(pre)} batches, {len(graphed) / len(pre):.1%} in a graph, "
              f"{sum(t for t, _ in pre)} new tokens.")
        if toks:
            ladder_t = sorted(toks)
            pad = sum(bucket(ladder_t, t) - t for t in graphed if bucket(ladder_t, t))
            print(f"  token buckets up to {ladder_t[-1]}; padded tokens in graphed batches: "
                  f"{pad / max(pad + sum(graphed), 1):.1%}; batches above the top bucket: {sum(1 for t, _ in pre if t > ladder_t[-1])}")
        print("  (#new-token counts uncached prompt tokens only; a mixed step also carries its decode rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
