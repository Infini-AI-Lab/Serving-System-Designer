#!/usr/bin/env python3
"""Maintainer tool: generate faithfulness probes for a session-replay traffic (e.g. traffic/agentx-cc-256k-v2).

A probe is a (queue position, request index) the replay will send early in a run, plus the text of the first
`compare_tokens` greedy output tokens the reference engine produces for that exact prompt. Probe positions are drawn
from the first `positions` trajectories and, within each, from its first `within` requests, using the seed, so which
requests are probes is unknowable without the seed. A candidate must allow at least `compare_tokens` output tokens and
give the same output with a cold and a warm prefix cache (near-ties that flip on numerics make noisy probes).

Run against the pristine reference server with nothing else running:
  SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=/models/Qwen3.5-2B \
  make_traffic_probes.py <traffic_dir> <out_reference.json> --seed 1 [--positions 8 --per-position 2 --within 12]
The output is the traffic's reference.json with run.seed and faithfulness.probes replaced.
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path


def load_replay(traffic_dir):
    spec = importlib.util.spec_from_file_location("replay", Path(traffic_dir) / "replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traffic_dir")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--positions", type=int, default=8)
    ap.add_argument("--per-position", type=int, default=2)
    ap.add_argument("--within", type=int, default=12)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    replay = load_replay(args.traffic_dir)
    replay.RUN["seed"] = args.seed
    url = os.environ["SERVE_URL"].rstrip("/")
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
    tok.model_max_length = 10**9
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        model = json.loads(r.read())["data"][0]["id"]
    content = replay.Content(tok, args.seed)
    sessions = replay.load_sessions()
    compare = replay.REF.get("faithfulness", {}).get("compare_tokens", 32)
    rng = random.Random(replay.h64(args.seed, "probes"))

    def complete(ids):
        body = json.dumps({"model": model, "prompt": ids, "max_tokens": compare, "temperature": 0.0,
                           "ignore_eos": True, "skip_special_tokens": False}).encode()
        req = urllib.request.Request(url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read())["choices"][0]["text"]

    probes = []
    for position in range(args.positions):
        si, start = replay.plan_trajectory(sessions, args.seed, position)
        session = sessions[si]
        candidates = list(range(start + 1, min(len(session["requests"]), start + 1 + args.within)))
        rng.shuffle(candidates)
        kept = 0
        for idx in candidates:
            if kept == args.per_position:
                break
            ids = replay.prompt_ids(content, session, idx, position, {})
            if replay.max_tokens_for(session, idx, len(ids)) < compare:
                continue
            # Skip candidate prompts rejected by the reference server (for example when speculative decoding
            # reserves part of the KV pool and lowers usable context below the nominal limit).
            try:
                cold, warm = complete(ids), complete(ids)   # the second reads the prompt from the prefix cache
            except urllib.error.HTTPError as e:
                body = e.read()[:200].decode("utf-8", "replace")
                print(f"skip position {position} request {idx}: {len(ids)} tokens, server said "
                      f"HTTP {e.code} {body}", file=sys.stderr)
                continue
            if cold != warm:
                print(f"skip position {position} request {idx}: output differs cold vs warm cache", file=sys.stderr)
                continue
            kept += 1
            probes.append({"position": position, "request": idx, "prompt_tokens": len(ids),
                           "reference_text": replay.probe_text(tok, cold)})
            print(f"probe position {position} request {idx}: {len(ids)} prompt tokens -> {cold[:60]!r}", file=sys.stderr, flush=True)
    probes.sort(key=lambda p: (p["position"], p["request"]))

    ref = json.loads((Path(args.traffic_dir) / "reference.json").read_text())
    ref["run"]["seed"] = args.seed
    ref.setdefault("faithfulness", {})["probes"] = probes
    ref["faithfulness"]["compare_tokens"] = compare
    Path(args.out).write_text(json.dumps(ref, indent=2) + "\n")
    print(f"wrote {len(probes)} probes -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
