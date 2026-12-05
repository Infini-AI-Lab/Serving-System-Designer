#!/usr/bin/env python3
"""Maintainer tool for poisson-random-1k: build data/prompts.jsonl.gz from ShareGPT, the prompt source of SGLang's
`--dataset-name random` benchmark.

Like SGLang: conversations with at least 2 turns, the first turn's text. Then: drop empty and duplicate prompts, take a
seeded sample of --count, cut each to --max-chars (well past 1024 tokens; the traffic truncates by tokens).

  python make_prompts.py ShareGPT_V3_unfiltered_cleaned_split.json [--count 20000 --max-chars 12000]
Source: huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered (Apache-2.0), file
ShareGPT_V3_unfiltered_cleaned_split.json at revision 192ab2185289094fc556ec8ce5ce1e8e587154ca.
"""
import argparse
import gzip
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sharegpt_json")
    ap.add_argument("--count", type=int, default=20000)
    ap.add_argument("--max-chars", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = json.loads(Path(args.sharegpt_json).read_text())
    firsts = []
    for record in data:
        turns = record.get("conversations", record.get("conversation", []))
        if len(turns) >= 2 and turns[0]["value"].strip():
            firsts.append(turns[0]["value"])
    unique = list(dict.fromkeys(firsts))
    chosen = random.Random(args.seed).sample(unique, args.count)
    out = Path(__file__).resolve().parent / "data" / "prompts.jsonl.gz"
    out.parent.mkdir(exist_ok=True)
    with open(out, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
        for prompt in chosen:
            f.write((json.dumps(prompt[:args.max_chars], ensure_ascii=False) + "\n").encode())
    print(f"{len(data)} records, {len(firsts)} with >= 2 turns, {len(unique)} unique; wrote {len(chosen)} -> {out} "
          f"({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
