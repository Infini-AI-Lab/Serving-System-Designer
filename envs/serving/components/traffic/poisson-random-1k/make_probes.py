#!/usr/bin/env python3
"""Maintainer tool for poisson-random-1k: generate faithfulness probes against the pristine reference server.

A probe is a request index among the first `--within` arrivals, chosen with the seed, plus the text of the first
`compare_tokens` greedy output tokens the reference engine produces for that request's prompt, sent alone. Eligible:
requests with at least `compare_tokens` input and output tokens whose ShareGPT prompt was truncated, not repeated to
reach the input length (a repeated prompt's continuation is predictable without the model). A candidate is kept
only if its output is the same with a cold and a warm prefix cache; near-ties that flip on numerics make noisy
probes. Request i's prompt depends only on (seed, i), so the same probes hold at every request rate.

  SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=<the model in §3 of the brief> \
  python make_probes.py <out_reference.json> --seed 1 [--count 12 --within 120]
The output is this traffic's reference.json with run.seed and faithfulness.probes replaced.
"""
import argparse
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poisson  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--within", type=int, default=120)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    url = os.environ["SERVE_URL"].rstrip("/")
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
        model = json.loads(r.read())["data"][0]["id"]
    workload = poisson.Workload(tok, args.seed)
    compare = poisson.REF.get("faithfulness", {}).get("compare_tokens", 32)
    rng = random.Random(poisson.h64(args.seed, "probes"))

    def complete(ids):
        body = json.dumps({"model": model, "prompt": ids, "max_tokens": compare, "temperature": 0.0,
                           "ignore_eos": True, "skip_special_tokens": False}).encode()
        req = urllib.request.Request(url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.loads(r.read())["choices"][0]["text"]

    eligible = []
    for i in range(args.within):
        ids, n_out, repeated = workload.request(i)
        if not repeated and len(ids) >= compare and n_out >= compare:
            eligible.append(i)
    rng.shuffle(eligible)
    probes = []
    for i in eligible:
        if len(probes) == args.count:
            break
        ids = workload.request(i)[0]
        cold, warm = complete(ids), complete(ids)   # the second run reads the prompt from the prefix cache
        if cold != warm:
            print(f"skip {i}: greedy output differs between a cold and a warm prefix cache (near-tie)", file=sys.stderr)
            continue
        probes.append({"index": i, "prompt_tokens": len(ids), "reference_text": poisson.probe_text(tok, cold)})
        print(f"probe {i}: {len(ids)} prompt tokens -> {cold[:50]!r}", file=sys.stderr, flush=True)
    if len(probes) < args.count:
        sys.exit(f"only {len(probes)} stable probes among the first {args.within} requests; raise --within")
    probes.sort(key=lambda p: p["index"])

    ref = json.loads((Path(__file__).resolve().parent / "reference.json").read_text())
    ref["run"]["seed"] = args.seed
    ref["faithfulness"] = {"compare_tokens": compare, "probes": probes}
    Path(args.out).write_text(json.dumps(ref, indent=2) + "\n")
    print(f"wrote {len(probes)} probes -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
