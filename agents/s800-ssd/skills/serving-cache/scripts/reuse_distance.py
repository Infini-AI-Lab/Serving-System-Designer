#!/usr/bin/env python3
"""Which cache hits a traffic run lost, and how big a pool LRU would have needed to keep them (no GPU).

    python3 reuse_distance.py RESULT_DIR                         # details.json of a run; finds the session file
    python3 reuse_distance.py RESULT_DIR --pool-tokens 1128214   # the boot log's #tokens (pool_headroom.py)
    python3 reuse_distance.py RESULT_DIR --sessions /traffic/<name>/data/sessions.jsonl.gz --json

Per request it takes the prefix an earlier request had already prefilled (exact when the replay's session file is
given: a prompt is its base's first `keep` blocks plus `add` new ones, `block_tokens` each; otherwise estimated
from the same lane's earlier prompts), and compares it with the `cached_tokens` the server reported:
  lost <= --grain    tokens lost to match granularity: page size, the recurrent-state checkpoint grid, the tail
  lost >  --grain    a prefix that was cached and is gone: eviction (thrash), or a state with no checkpoint there
Then it replays every access in time order through an LRU stack (token-weighted; ancestors count as more recent
than descendants, as a radix tree evicts leaves first) and prints the reuse distance: the pool size at which LRU
would have hit each reusable token. A hit lost at a distance below the pool is not capacity: it is order, slots,
retraction or granularity (cache.policy_loss, cache.other_loss). The idle gap between a prefix's last use and its
reuse is what a time-to-live hold must cover, and holding it costs tokens x seconds of pool.
"""
import argparse
import bisect
import collections
import glob
import gzip
import json
import sys
from pathlib import Path


class Fenwick:
    def __init__(self, n):
        self.n, self.t = n, [0] * (n + 1)

    def add(self, i, v):
        i += 1
        while i <= self.n:
            self.t[i] += v
            i += i & -i

    def sum(self, i):                               # sum of [0, i)
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & -i
        return s


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round((len(v) - 1) * p)))] if v else None


def chains(sessions, rec, memo, block):
    """Block keys of a request's prompt (replay.py's request_block_keys): a key implies its whole prefix."""
    s = sessions[rec["session"]]
    reqs, i, todo = s["requests"], rec["request"], []
    m = memo.setdefault(rec["session"], {})
    while i is not None and i not in m:
        todo.append(i)
        i = reqs[i]["base"]
    for j in reversed(todo):
        r = reqs[j]
        m[j] = (m[r["base"]][:r["keep"]] if r["base"] is not None else ()) + tuple((j, k) for k in range(r["add"]))
    return m[rec["request"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--sessions", help="the replay's sessions.jsonl.gz (default: /traffic/*/data/sessions.jsonl.gz)")
    ap.add_argument("--pool-tokens", type=int, help="KV pool tokens, to price capacities around it")
    ap.add_argument("--grain", type=int, default=512, help="lost tokens at or below this are granularity, not eviction")
    ap.add_argument("--chunk-blocks", type=int, default=8, help="blocks per LRU entry (coarser = faster)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    recs = [r for r in json.loads((Path(a.result_dir) / "details.json").read_text())["records"]
            if r.get("t_send") is not None and r.get("t_first") is not None]
    path = a.sessions or next(iter(sorted(glob.glob("/traffic/*/data/sessions.jsonl.gz"))), None)
    sessions = [json.loads(x) for x in gzip.open(path, "rt")] if path and Path(path).is_file() else None
    block = (sessions[0].get("block_tokens") or 64) if sessions else 64
    recs.sort(key=lambda r: r["t_send"])

    # 1. reusable prefix per request, and what the server reported
    memo, avail, rows = {}, [], []                  # avail: (t_first, position, keys) of prompts already prefilled
    seen = set()
    by_first = sorted(recs, key=lambda r: r["t_first"])
    k = 0
    for r in recs:
        while k < len(by_first) and by_first[k]["t_first"] <= r["t_send"]:
            q = by_first[k]
            if sessions:
                seen.update((q["position"], key) for key in chains(sessions, q, memo, block))
            avail.append(q)
            k += 1
        if sessions:
            keys = chains(sessions, r, memo, block)
            nb = 0
            while nb < len(keys) and (r["position"], keys[nb]) in seen:
                nb += 1
            reuse = min(r["input_tokens"], nb * block + (r["input_tokens"] - len(keys) * block) // 2) if nb else 0
        else:
            keys, nb = (), 0
            prev = [q["input_tokens"] for q in avail if q["position"] == r["position"] and q is not r]
            reuse = min(max(prev), r["input_tokens"]) if prev else 0
        got = min(r.get("cached_tokens") or 0, r["input_tokens"])
        rows.append({"r": r, "keys": keys, "nb": nb, "reuse": reuse, "cached": got, "lost": max(reuse - got, 0)})

    inp = sum(x["r"]["input_tokens"] for x in rows if not x["r"].get("primer"))
    scored = [x for x in rows if not x["r"].get("primer")]
    reuse = sum(x["reuse"] for x in scored)
    cached = sum(x["cached"] for x in scored)
    small = [x for x in scored if 0 < x["lost"] <= a.grain]
    big = [x for x in scored if x["lost"] > a.grain]
    out = {"requests": len(scored), "input_tokens": inp, "reusable_tokens": reuse, "cached_tokens": cached,
           "lost_granularity_tokens": sum(x["lost"] for x in small), "lost_granularity_requests": len(small),
           "lost_evicted_tokens": sum(x["lost"] for x in big), "lost_evicted_requests": len(big),
           "exact": bool(sessions)}

    # 2. LRU reuse distance, token-weighted, over chunk entries; outputs and unseen tails are one-shot entries
    if sessions:
        events = []
        for x in rows:
            r, keys, cb = x["r"], x["keys"], a.chunk_blocks
            ents = [((r["position"], keys[min(i + cb, len(keys)) - 1]), min(cb, len(keys) - i) * block)
                    for i in range(0, len(keys), cb)]
            events.append((r["t_send"], 0, x, ents))
            events.append((r.get("t_done") or r["t_last"], 1, x, [(("out", id(x)), r.get("output_tokens") or 0)]))
        events.sort(key=lambda e: (e[0], e[1]))
        n = sum(len(e[3]) for e in events) + 1
        fw, last, weight, seq = Fenwick(n), {}, {}, 0
        dist_tokens = []                            # (distance, tokens) of every reusable entry access
        last_use = {}
        gaps = []
        for t, kind, x, ents in events:
            reusable_entries = (x["nb"] + a.chunk_blocks - 1) // a.chunk_blocks if kind == 0 else 0
            for j, (eid, w) in enumerate(reversed(ents)):   # deepest first: ancestors end up the most recent
                depth = len(ents) - 1 - j
                if eid in last and depth < reusable_entries:
                    d = fw.sum(n) - fw.sum(last[eid] + 1)
                    dist_tokens.append((d, w))
                if eid in last:
                    fw.add(last[eid], -weight[eid])
                fw.add(seq, w)
                last[eid], weight[eid] = seq, w
                seq += 1
            if kind == 0 and ents and x["nb"]:
                tail = ents[min(reusable_entries, len(ents)) - 1][0]
                if tail in last_use and not x["r"].get("primer"):
                    gaps.append((max(t - last_use[tail], 0.0), x["reuse"]))
            if kind == 0:
                x["ents"] = ents
            else:                                   # a prompt's prefix becomes idle when its request finishes
                for eid, _ in x.get("ents", ()):
                    last_use[eid] = t
        dist_tokens.sort()
        total = sum(w for _, w in dist_tokens) or 1
        ds = [d for d, _ in dist_tokens]
        ws, acc = [], 0
        for _, w in dist_tokens:
            acc += w
            ws.append(acc)
        def hit_at(cap):
            i = bisect.bisect_left(ds, cap)
            return (ws[i - 1] if i else 0) / total
        caps = ([int(a.pool_tokens * f) for f in (0.5, 1, 1.5, 2, 4)] if a.pool_tokens
                else [pct(ds, q) for q in (0.5, 0.8, 0.9, 0.95, 0.99)])
        out["lru_hit_share_at_capacity"] = {str(c): round(hit_at(c), 4) for c in caps if c}
        out["capacity_for_share"] = {f"{q:.2f}": next((ds[i] for i in range(len(ds)) if ws[i] >= q * total), None)
                                    for q in (0.5, 0.8, 0.9, 0.95, 0.99)}
        if gaps:
            g = [s for s, _ in gaps]
            out["idle_gap_s"] = {"p50": round(pct(g, .5), 1), "p90": round(pct(g, .9), 1), "max": round(max(g), 1)}
            for ttl in (pct(g, .5), pct(g, .9)):
                kept = sum(tok for s, tok in gaps if s <= ttl)
                out.setdefault("ttl_hold", []).append({"ttl_s": round(ttl, 1), "reuse_tokens_covered": kept,
                                                       "share": round(kept / max(sum(tok for _, tok in gaps), 1), 3)})

    # 3. memory locked by requests in flight (not evictable, whatever the policy)
    ev = sorted([(x["r"]["t_send"], x["r"]["input_tokens"]) for x in rows] +
                [((x["r"].get("t_done") or x["r"]["t_last"]), -x["r"]["input_tokens"]) for x in rows])
    now, live = 0, []
    for _, d in ev:
        now += d
        live.append(now)
    out["inflight_prompt_tokens"] = {"p50": pct(live, .5), "p90": pct(live, .9), "max": max(live) if live else None}
    worst = sorted(big, key=lambda x: -x["lost"])[:8]
    out["worst"] = [{"position": x["r"]["position"], "session": x["r"]["session"], "request": x["r"]["request"],
                     "input": x["r"]["input_tokens"], "reusable": x["reuse"], "cached": x["cached"]} for x in worst]
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"{'exact' if sessions else 'ESTIMATED (no session file)'}: {out['requests']} scored requests, "
          f"{inp:,} input tokens; reusable {reuse:,} ({reuse / max(inp, 1):.3f}); cached {cached:,} ({cached / max(inp, 1):.3f})")
    print(f"lost to granularity (<= {a.grain}): {out['lost_granularity_tokens']:,} tokens over {len(small)} requests")
    print(f"lost to eviction or a missing state (> {a.grain}): {out['lost_evicted_tokens']:,} tokens over {len(big)} requests"
          f"  -> {out['lost_evicted_tokens'] / max(inp, 1):.3f} of input re-prefilled")
    for key in ("lru_hit_share_at_capacity", "capacity_for_share", "idle_gap_s", "ttl_hold", "inflight_prompt_tokens"):
        if key in out:
            print(f"{key}: {out[key]}")
    for w in out["worst"]:
        print(f"  lost {w['reusable'] - w['cached']:>8,}  position {w['position']} session {w['session']} "
              f"request {w['request']}: input {w['input']:,}, reusable {w['reusable']:,}, cached {w['cached']:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
