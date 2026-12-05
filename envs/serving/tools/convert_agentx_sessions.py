#!/usr/bin/env python3
"""Convert SemiAnalysis Claude Code traces (the AgentX corpus) into this environment's session format.

Source: HuggingFace dataset `semianalysisai/cc-traces-weka-062126-256k` (Apache-2.0), `traces.jsonl`, one agentic
coding session per line. Each recorded request carries a start time, token counts, the server's API time, and
its prompt as a list of 64-token block ids (`hash_ids`), which is what makes prefix sharing reproducible.

Output: one JSON object per session (see envs/serving/DESIGN.md, "Session format"):

  {"id": "...", "source": {...}, "block_tokens": 64,
   "streams": [{"parent": null | stream, "kind": "main" | "subagent", "background": bool}, ...],
   "requests": [{"stream": s, "base": i | null, "keep": k, "add": a, "out": o,
                 "after": j | null, "gap_s": g, "start_s": t, "waits_for": [streams...]}, ...]}

  requests are in recorded start order. A request's prompt is the first `keep` blocks of request `base`'s prompt
  followed by `add` fresh blocks, where `base` is the earlier request sharing the longest block prefix; so the
  cacheable prefix structure of the original session is preserved exactly while ids and content are not kept.
  Timing is end-to-start: the request is sent `gap_s` after request `after` finishes and after every stream in
  `waits_for` has finished (a parent turn waiting for its subagents). A request with `after = null` is sent at
  `start_s` seconds after the session starts.

Streams: the main agent's requests and each subagent's requests are split into sequential streams by time overlap
(requests that overlap in time run in parallel, e.g. worker groups), continuing the stream whose last prompt shares
the longest prefix. A subagent whose completion no later main request waits for is marked background.

Usage: convert_agentx_sessions.py <traces.jsonl> <out.jsonl.gz> [--context-limit 262144] [--max-sessions N]
"""
import argparse
import gzip
import json
import sys

DATASET = "semianalysisai/cc-traces-weka-062126-256k"


class PrefixTrie:
    """Block-id trie remembering, at each node, one earlier request whose prompt passes through it."""

    def __init__(self):
        self.root = {}

    def longest(self, blocks):
        node, depth, owner = self.root, 0, None
        for b in blocks:
            nxt = node.get(b)
            if nxt is None:
                break
            node, owner = nxt[0], nxt[1]
            depth += 1
        return owner, depth

    def insert(self, blocks, rid):
        node = self.root
        for b in blocks:
            nxt = node.get(b)
            if nxt is None:
                nxt = node[b] = ({}, rid)
            node = nxt[0]


def flatten(trace):
    """All requests of a trace as dicts with group ('main' or subagent index), plus subagent metadata."""
    flat, subs = [], []
    for entry in trace["requests"]:
        if entry.get("type") == "subagent":
            k = len(subs)
            inner = [r for r in entry.get("requests", []) if r.get("type") in ("n", "s")]
            if not inner:
                continue
            end = max(r["t"] + (r.get("api_time") or 0.0) for r in inner)
            if entry.get("duration_ms"):
                end = max(end, entry["t"] + entry["duration_ms"] / 1000.0)
            subs.append({"t": entry["t"], "end": end, "type": entry.get("subagent_type")})
            for r in inner:
                flat.append({**r, "group": k})
        elif entry.get("type") in ("n", "s"):
            flat.append({**entry, "group": "main"})
    flat.sort(key=lambda r: r["t"])
    return flat, subs


def convert_trace(trace, context_limit):
    flat, subs = flatten(trace)
    if not flat:
        return None
    bs = trace["block_size"]
    if max(len(r["hash_ids"]) * bs + max(1, r["out"]) for r in flat) > context_limit:
        return None
    t0 = flat[0]["t"]

    trie = PrefixTrie()
    streams, stream_last = [], []           # stream_last[s] = index of the stream's latest request
    group_streams = {}                      # group -> [stream ids]
    out_requests = []
    ends = []
    for i, r in enumerate(flat):
        blocks = r["hash_ids"]
        base, keep = trie.longest(blocks)
        trie.insert(blocks, i)
        start, end = r["t"], r["t"] + (r.get("api_time") or 0.0)
        ends.append(end)

        # Continue the free stream (last request finished by `start`) of this group sharing the longest prefix.
        best, best_lcp = None, -1
        for s in group_streams.get(r["group"], []):
            j = stream_last[s]
            if ends[j] <= start:
                lcp = 0
                for x, y in zip(flat[j]["hash_ids"], blocks):
                    if x != y:
                        break
                    lcp += 1
                if lcp > best_lcp:
                    best, best_lcp = s, lcp
        if best is None:
            best = len(streams)
            parent = None
            if r["group"] != "main" and group_streams.get("main"):
                parent = group_streams["main"][0]
            elif r["group"] == "main" and group_streams.get("main"):
                parent = group_streams["main"][0]
            streams.append({"parent": parent, "kind": "main" if r["group"] == "main" else "subagent",
                            "group": r["group"], "background": False})
            stream_last.append(None)
            group_streams.setdefault(r["group"], []).append(best)

        prev = stream_last[best]
        if prev is None:
            # First request of a stream: hang it off the latest request (any stream) that finished before it starts.
            done = [j for j in range(i) if ends[j] <= start]
            after = max(done, key=lambda j: ends[j]) if done else None
        else:
            after = prev
        gap = max(0.0, start - ends[after]) if after is not None else 0.0
        stream_last[best] = i
        out_requests.append({"stream": best, "base": base, "keep": keep, "add": len(blocks) - keep,
                             "out": max(1, int(r["out"])), "after": after, "gap_s": round(gap, 3),
                             "start_s": round(start - t0, 3), "waits_for": []})

    # Joins: the first main request starting at or after a subagent's end waits for that subagent's streams.
    for k, sub in enumerate(subs):
        sub_streams = group_streams.get(k, [])
        if not sub_streams:
            continue
        joiner = next((i for i, r in enumerate(flat) if r["group"] == "main" and r["t"] >= sub["end"]), None)
        if joiner is None:
            for s in sub_streams:
                streams[s]["background"] = True
        else:
            out_requests[joiner]["waits_for"] = sorted(set(out_requests[joiner]["waits_for"]) | set(sub_streams))

    for s in streams:
        s.pop("group")
    return {"id": trace["id"], "source": {"dataset": DATASET, "trace": trace["id"]}, "block_tokens": bs,
            "streams": streams, "requests": out_requests}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces")
    ap.add_argument("out")
    ap.add_argument("--context-limit", type=int, default=262144)
    ap.add_argument("--max-sessions", type=int, default=0)
    args = ap.parse_args()

    kept = skipped = n_req = 0
    with open(args.traces) as src, gzip.open(args.out, "wt") as dst:
        for line in src:
            session = convert_trace(json.loads(line), args.context_limit)
            if session is None:
                skipped += 1
                continue
            dst.write(json.dumps(session, separators=(",", ":")) + "\n")
            kept += 1
            n_req += len(session["requests"])
            if args.max_sessions and kept >= args.max_sessions:
                break
    print(f"sessions kept {kept}, skipped {skipped}, requests {n_req} -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
