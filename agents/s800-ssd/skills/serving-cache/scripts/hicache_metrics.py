#!/usr/bin/env python3
"""hicache_metrics: what the host tier did over one traffic window, from two /metrics snapshots (no GPU).

    curl -s localhost:$PORT/metrics > before.txt     # server launched with --enable-metrics and the tier on
    ... traffic ...
    curl -s localhost:$PORT/metrics > after.txt
    python3 hicache_metrics.py before.txt after.txt [--seconds 900] [--link-gbs 24 | --machine machine.json] [--json]

Counters are deltas over the window (one snapshot alone: since start). Series are summed over label sets other than
the one shown; on more than one TP rank the token counters repeat per rank (read one), the byte counters do not.
  cached tokens by source   sglang:cached_tokens_total{cache_source=device|host|storage} against prompt tokens:
                            the host share is what the tier turned from a prefill into a copy
  load-back (H2D)           tokens by pool, bytes, and bytes / sum of sglang:load_back_duration_seconds = the
                            achieved rate while copying; far under the link's rate, the layout or IO backend limits it
  backup (D2H)              sglang:hicache_backup_{tokens,bytes}_total and its duration histogram, the same way
  dropped                   sglang:hicache_dropped_tokens_total{reason}: host_pressure (write-back found no host room),
                            write_through_unbacked_eviction (evicted before its copy finished): prefixes the tier lost
  eviction                  sglang:evicted_tokens_total and the eviction pass time; under write_back that time
                            includes the blocking D2H copy, and it sits on the scheduler thread
  host pool                 sglang:hicache_host_used_tokens of sglang:hicache_host_total_tokens at the end
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

LINE = re.compile(r'^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf)')


def read(path):
    out = {}
    for line in open(path, errors="replace"):
        m = LINE.match(line)
        if not m:
            continue
        labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group(2) or ""))
        try:
            out.setdefault(m.group(1), []).append((labels, float(m.group(3))))
        except ValueError:
            pass
    return out


def total(snap, name, by=None):
    """Sum of a series; with `by`, a dict label value -> sum."""
    rows = snap.get(name, [])
    if by is None:
        return sum(v for _, v in rows)
    acc = {}
    for labels, v in rows:
        acc[labels.get(by, "")] = acc.get(labels.get(by, ""), 0.0) + v
    return acc


def delta(a, b, name, by=None):
    x, y = total(a, name, by), total(b, name, by)
    if by is None:
        return y - x
    return {k: y.get(k, 0.0) - x.get(k, 0.0) for k in set(x) | set(y)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after", nargs="?")
    ap.add_argument("--seconds", type=float, help="window length; default: the snapshots' mtime difference")
    ap.add_argument("--link-gbs", type=float)
    ap.add_argument("--machine", default=str(Path(os.environ.get("TASK_WORKDIR", "/workspace")) / "explore" / "roofline" / "machine.json"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    b = read(a.after or a.before)
    s = read(a.before) if a.after else {}
    secs = a.seconds or (os.path.getmtime(a.after) - os.path.getmtime(a.before) if a.after else None)
    link = a.link_gbs
    if link is None and Path(a.machine).is_file():
        link = (json.loads(Path(a.machine).read_text()).get("pcie") or {}).get("h2d_gbs")

    prompt = delta(s, b, "sglang:prompt_tokens_total")
    src = delta(s, b, "sglang:cached_tokens_total", "cache_source")
    out = {"window_s": round(secs, 1) if secs else None, "prompt_tokens": prompt,
           "cached_by_source": {k: v for k, v in src.items() if v},
           "cached_share_by_source": {k: round(v / prompt, 4) for k, v in src.items() if v and prompt}}
    for tag, tok, byt, dur in (("load_back_h2d", "sglang:load_back_tokens_total", "sglang:load_back_bytes_total",
                                "sglang:load_back_duration_seconds"),
                               ("backup_d2h", "sglang:hicache_backup_tokens_total", "sglang:hicache_backup_bytes_total",
                                "sglang:hicache_backup_duration_seconds")):
        nbytes, busy = delta(s, b, byt), delta(s, b, dur + "_sum")
        row = {"tokens_by_pool": {k: v for k, v in delta(s, b, tok, "pool").items() if v}, "bytes": nbytes,
               "ops": delta(s, b, dur + "_count"), "busy_s": round(busy, 2),
               "active_gbs": round(nbytes / busy / 1e9, 2) if busy > 0 else None}
        if secs:
            row["busy_share_of_window"] = round(busy / secs, 4)
        if link and row["active_gbs"]:
            row["active_over_link"] = round(row["active_gbs"] / link, 3)
        out[tag] = row
    out["dropped_tokens"] = {k: v for k, v in delta(s, b, "sglang:hicache_dropped_tokens_total", "reason").items() if v}
    out["evicted_tokens"] = delta(s, b, "sglang:evicted_tokens_total")
    out["eviction_s"] = round(delta(s, b, "sglang:eviction_duration_seconds_sum"), 2)
    used, cap = total(b, "sglang:hicache_host_used_tokens"), total(b, "sglang:hicache_host_total_tokens")
    out["host_pool"] = {"used_tokens": used, "total_tokens": cap, "use": round(used / cap, 3) if cap else None}
    if not cap:
        out["note"] = "no hicache_host_* gauges: the tier is off, or the server runs without --enable-metrics"
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"window {out['window_s']} s; prompt tokens {prompt:,.0f}; cached by source {out['cached_share_by_source']}")
    for tag in ("load_back_h2d", "backup_d2h"):
        r = out[tag]
        print(f"{tag:<14} {r['bytes'] / 1e9:,.1f} GB in {r['ops']:,.0f} ops, busy {r['busy_s']} s"
              + (f" ({r['busy_share_of_window']:.1%} of the window)" if "busy_share_of_window" in r else "")
              + (f", {r['active_gbs']} GB/s while copying" if r["active_gbs"] else "")
              + (f" = {r['active_over_link']:.0%} of the link" if "active_over_link" in r else "")
              + f"; tokens by pool {r['tokens_by_pool']}")
    print(f"dropped without a host copy: {out['dropped_tokens'] or 0}; evicted {out['evicted_tokens']:,.0f} tokens, "
          f"eviction passes {out['eviction_s']} s")
    print(f"host pool at the end: {out['host_pool']}" + (f"  ({out['note']})" if "note" in out else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
