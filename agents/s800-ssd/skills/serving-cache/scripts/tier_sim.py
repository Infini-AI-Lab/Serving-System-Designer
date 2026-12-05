#!/usr/bin/env python3
"""tier_sim: would a host tier of a given size have kept this run's lost prefixes, under which write policy? (no GPU)

    tier_sim.py RESULT_DIR --device-tokens N                      # host 2x the device pool (HiCache's default ratio)
    tier_sim.py RESULT_DIR --device-tokens N --host-tokens H --cell-bytes B --link-gbs G --prefill-tps R
    tier_sim.py RESULT_DIR --device-tokens N --host-gb 120 --log server.log --link-gbs 24 --prefill-tps 9000 --json

N is the boot log's `max_total_num_tokens` (or pool_headroom.py). RESULT_DIR holds details.json; the replay's
session file (default /traffic/*/data/sessions.jsonl.gz) gives each prompt's exact block chain, read with
serving-cache's reuse_distance.py (same skills folder). Without it only the working set is printed.

1. Working set over time: for every session alive (first request sent, last not finished), its latest context
   (input + output tokens). `idle` counts sessions with no request in flight: what a tier must hold between turns,
   since a request in flight holds its own prefix on the device anyway. Compare p90 with N and with N + H.
2. Two-tier LRU replay of every reusable prompt chunk (token-weighted stack, ancestors kept more recent than
   descendants, outputs one-shot): reuse distance d is the tokens touched since the chunk's last use.
     device hit          d < N
     write_through       host hit when N <= d < max(N, H): every node is copied at insert and a host copy of a
                         node still on the device cannot be evicted (only evicted, backed-up leaves are host
                         leaves), so the host holds the device's copies too: the tiers are inclusive
     write_through_selective  as write_through, and only for a chunk used at least twice before (hit count >= 2)
     write_back          host hit when N <= d < N + H: copies are made only at eviction, so the tiers are exclusive
   This is LRU at both tiers and assumes every copy completes (no link back-pressure, no dropped backups).
3. With --cell-bytes (or --log), --link-gbs and --prefill-tps: prefill seconds the host hits replace, the link
   seconds their loads take, and the D2H bytes write-through backups add, all over the run's window.
"""
import argparse
import glob
import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True                  # the sibling skills' scripts are imported, never compiled into their folders


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round((len(v) - 1) * p)))] if v else None


def working_set(recs):
    first, last, ctx, events = {}, {}, {}, []
    for r in recs:
        key = (r["position"], r["session"])
        first[key] = min(first.get(key, r["t_send"]), r["t_send"])
        last[key] = max(last.get(key, 0.0), r.get("t_done") or r["t_last"])
        events.append((r["t_send"], 0, key, r))
        events.append((r.get("t_done") or r["t_last"], 1, key, r))
    events.sort(key=lambda e: (e[0], e[1]))
    alive, inflight, total, idle = set(), {}, [], []
    for t, kind, key, r in events:
        if kind == 0:
            alive.add(key)
            inflight[key] = inflight.get(key, 0) + 1
        else:
            inflight[key] -= 1
            ctx[key] = r["input_tokens"] + (r.get("reported_output_tokens") or r.get("output_tokens") or 0)
            if t >= last[key]:
                alive.discard(key)
        total.append(sum(ctx.get(k, 0) for k in alive))
        idle.append(sum(ctx.get(k, 0) for k in alive if not inflight.get(k)))
    return {f"{name}_tokens": {"p50": pct(v, .5), "p90": pct(v, .9), "max": max(v) if v else None}
            for name, v in (("alive", total), ("idle", idle))}


def cell_from_log(path):
    raw_lines = open(path, errors="replace").read().splitlines()
    rank0_lines = [ln for ln in raw_lines if not re.search(r"\b(?:DP|TP)([1-9]\d*)\b", ln.split("]", 1)[0] if "]" in ln else "")]
    text = "\n".join(rank0_lines or raw_lines)
    kv = list(dict.fromkeys((int(n), (float(k) + float(v)) * 2**30) for n, k, v in re.findall(
        r"KV Cache is allocated\. dtype: \S+, #tokens: (\d+), K size: ([0-9.]+) GB, V size: ([0-9.]+)", text)))
    kv += list(dict.fromkeys((int(n), float(s) * 2**30) for n, s in re.findall(
        r"KV Cache is allocated\. dtype: \S+, #tokens: (\d+), KV size: ([0-9.]+)", text)))
    return sum(b / n for n, b in kv if n == kv[0][0]) if kv else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result_dir")
    ap.add_argument("--device-tokens", type=int, required=True)
    ap.add_argument("--host-tokens", type=int)
    ap.add_argument("--host-gb", type=float, help="host pool in GB (1e9 bytes, as --hicache-size); needs the cell bytes")
    ap.add_argument("--sessions")
    ap.add_argument("--log", help="server.log, for the cell bytes")
    ap.add_argument("--cell-bytes", type=float)
    ap.add_argument("--link-gbs", type=float)
    ap.add_argument("--prefill-tps", type=float)
    ap.add_argument("--chunk-blocks", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    recs = [r for r in json.loads((Path(a.result_dir) / "details.json").read_text())["records"]
            if r.get("t_send") is not None and r.get("t_first") is not None]
    recs.sort(key=lambda r: r["t_send"])
    cell = a.cell_bytes or (cell_from_log(a.log) if a.log else None)
    N = a.device_tokens
    H = a.host_tokens or (int(a.host_gb * 1e9 / cell) if a.host_gb and cell else 2 * N)
    window = max((r.get("t_done") or r["t_last"]) for r in recs) - recs[0]["t_send"]
    out = {"device_tokens": N, "host_tokens": H, "window_s": round(window, 1), "working_set": working_set(recs)}

    path = a.sessions or next(iter(sorted(glob.glob("/traffic/*/data/sessions.jsonl.gz"))), None)
    if path and Path(path).is_file():
        spec = importlib.util.spec_from_file_location("reuse_distance", HERE / "reuse_distance.py")
        rd = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rd)
        sessions = [json.loads(x) for x in gzip.open(path, "rt")]
        block, memo, seen, cb = sessions[0].get("block_tokens") or 64, {}, set(), a.chunk_blocks
        events = []
        for r in recs:
            keys = rd.chains(sessions, r, memo, block)
            ents = [((r["position"], keys[min(i + cb, len(keys)) - 1]), min(cb, len(keys) - i) * block) for i in range(0, len(keys), cb)]
            events.append((r["t_send"], 0, r, ents))
            events.append((r.get("t_done") or r["t_last"], 1, r, [(("out", id(r)), r.get("reported_output_tokens") or 0)]))
        events.sort(key=lambda e: (e[0], e[1]))
        fw = rd.Fenwick(sum(len(e[3]) for e in events) + 1)
        last, weight, uses, seq = {}, {}, {}, 0
        hit = {"device": 0, "write_through": 0, "write_through_selective": 0, "write_back": 0}
        reusable = inserted = host_hit_reqs = 0
        state = {"write_through": 0, "write_through_selective": 0, "write_back": 0}
        for t, kind, r, ents in events:
            got = set()
            for eid, w in reversed(ents):                      # deepest first: ancestors end up the most recent
                if eid in last and kind == 0 and not r.get("primer"):
                    d = fw.sum(fw.n) - fw.sum(last[eid] + 1)
                    reusable += w
                    if d < N:
                        hit["device"] += w
                    else:
                        if d < max(N, H):
                            hit["write_through"] += w
                            got.add("write_through")
                            if uses[eid] >= 2:
                                hit["write_through_selective"] += w
                                got.add("write_through_selective")
                        if d < N + H:
                            hit["write_back"] += w
                            got.add("write_back")
                if eid in last:
                    fw.add(last[eid], -weight[eid])
                else:
                    inserted += w
                fw.add(seq, w)
                last[eid], weight[eid], uses[eid] = seq, w, uses.get(eid, 0) + 1
                seq += 1
            for p in got:
                state[p] += 1                                  # requests with a host hit: one recurrent state each
        inp = sum(r["input_tokens"] for r in recs if not r.get("primer"))
        cached = sum(min(r.get("cached_tokens") or 0, r["input_tokens"]) for r in recs if not r.get("primer"))
        out.update({"input_tokens": inp, "measured_cached_share": round(cached / max(inp, 1), 4),
                    "reusable_tokens": reusable, "model_device_hit_share": round(hit["device"] / max(inp, 1), 4),
                    "inserted_tokens": inserted, "policies": {}})
        for p in ("write_through", "write_through_selective", "write_back"):
            row = {"host_hit_tokens": hit[p], "host_hit_requests": state[p],
                   "hit_share": round((hit["device"] + hit[p]) / max(inp, 1), 4)}
            if cell and a.link_gbs and a.prefill_tps:
                load_s = hit[p] * cell / (a.link_gbs * 1e9)
                row.update({"prefill_s_replaced": round(hit[p] / a.prefill_tps, 1), "load_s": round(load_s, 1),
                            "load_link_share": round(load_s / max(window, 1e-9), 4)})
                if p != "write_back":                         # write-back copies only what it evicts
                    row["backup_link_share_d2h"] = round(inserted * cell / (a.link_gbs * 1e9) / max(window, 1e-9), 4)
            out["policies"][p] = row
    else:
        out["note"] = "no session file: only the working set (pass --sessions /traffic/<name>/data/sessions.jsonl.gz)"

    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    ws = out["working_set"]
    print(f"device pool {N:,} tokens, host pool {H:,} tokens, window {out['window_s']} s")
    print(f"working set: alive sessions {ws['alive_tokens']}, idle between turns {ws['idle_tokens']}")
    print(f"  against device {N:,}, device + host {N + H:,} (write_back), max(device, host) {max(N, H):,} (write_through)")
    if "policies" in out:
        print(f"input {out['input_tokens']:,} tokens; measured cached share {out['measured_cached_share']}; "
              f"LRU at the device pool alone {out['model_device_hit_share']}")
        for p, row in out["policies"].items():
            print(f"  {p:<24} hit share {row['hit_share']:<7} host-hit {row['host_hit_tokens']:>12,} tokens "
                  f"in {row['host_hit_requests']:,} requests" +
                  (f"; replaces {row['prefill_s_replaced']} s prefill for {row['load_s']} s of H2D "
                   f"({row['load_link_share']:.1%} of the link)" if "load_s" in row else "") +
                  (f"; backups {row['backup_link_share_d2h']:.1%} of D2H" if "backup_link_share_d2h" in row else ""))
        print("LRU on both tiers, every copy assumed complete: an upper bound for the stock tier at these sizes. A measured "
              "cached share far below the device-only line is not capacity (serving-cache: policy, slots, order).")
    else:
        print(out["note"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
