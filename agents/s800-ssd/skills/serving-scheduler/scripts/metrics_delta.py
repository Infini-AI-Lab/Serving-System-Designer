#!/usr/bin/env python3
"""metrics_delta: the server's own queue time, first-token time and retractions over one traffic window. No GPU needed.

    curl -s localhost:8000/metrics > before.txt     # the server launched with --enable-metrics
    ... run traffic ...
    curl -s localhost:8000/metrics > after.txt
    python3 metrics_delta.py before.txt after.txt

The client sees first-token time as one number. The server splits it: `sglang:queue_time_seconds` is the time a request
spent in the waiting queue before its first prefill (req_time_stats.py get_queueing_time), so first-token time minus
queue time is prefill (and chunk waits). Histogram quantiles here are interpolated inside the bucket that holds them,
over the bucket counts that changed between the two snapshots, so only this window's requests count.
Counters printed as deltas: retracted requests and their input/output tokens (each retracted request re-prefills),
prompt and generation tokens, cached tokens where the build exports them.
"""
import re
import sys

LINE = re.compile(r'^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf)')
HISTS = ("sglang:queue_time_seconds", "sglang:time_to_first_token_seconds", "sglang:inter_token_latency_seconds",
         "sglang:e2e_request_latency_seconds")
COUNTERS = ("sglang:num_retracted_requests_total", "sglang:num_retracted_input_tokens_total",
            "sglang:num_retracted_output_tokens_total", "sglang:prompt_tokens_total", "sglang:generation_tokens_total",
            "sglang:cached_tokens_total")


def read(path):
    out = {}
    for line in open(path, errors="replace"):
        m = LINE.match(line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        le = re.search(r'le="([^"]+)"', labels)
        key = (name, le.group(1) if le else None)
        try:
            out[key] = out.get(key, 0.0) + float(val)     # summed over the other labels (ranks, model names)
        except ValueError:
            pass
    return out


def quantile(buckets, q):
    """buckets: [(upper_bound, cumulative_count)] sorted; linear inside the bucket, as Prometheus does."""
    total = buckets[-1][1] if buckets else 0
    if total <= 0:
        return None
    rank, prev_b, prev_c = q * total, 0.0, 0.0
    for b, c in buckets:
        if c >= rank:
            if b == float("inf"):
                return prev_b
            return prev_b + (b - prev_b) * ((rank - prev_c) / max(1e-12, c - prev_c))
        prev_b, prev_c = b, c
    return prev_b


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a, b = read(sys.argv[1]), read(sys.argv[2])
    for h in HISTS:
        bk = sorted(((float("inf") if le == "+Inf" else float(le)), b[(n, le)] - a.get((n, le), 0.0))
                    for (n, le) in b if n == h + "_bucket" and le is not None)
        cnt = b.get((h + "_count", None), 0) - a.get((h + "_count", None), 0)
        tot = b.get((h + "_sum", None), 0) - a.get((h + "_sum", None), 0)
        if not bk or cnt <= 0:
            print(f"{h:42} no samples in this window (is --enable-metrics on?)")
            continue
        qs = "  ".join(f"p{int(q*100)} {quantile(bk, q):.3f}" for q in (0.5, 0.9, 0.99))
        print(f"{h:42} n {cnt:7.0f}  mean {tot/cnt:.3f}  {qs}")
    for c in COUNTERS:
        if (c, None) in b:
            print(f"{c:42} +{b[(c, None)] - a.get((c, None), 0.0):,.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
