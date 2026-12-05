#!/usr/bin/env python3
"""copy_bound: how many tokens a lookup draft could accept per verify on this traffic, by where the draft comes from.

    copy_bound.py requests.jsonl                      depth 8, the four sources below
    copy_bound.py requests.jsonl --depth 4 --nmin 2 --nmax 6 --limit 200 --json

Input: JSONL in time order, one finished request a line, with the prompt's and the output's token ids. Accepted:
  the engine's request log (`--log-requests --log-requests-level 3 --log-requests-format json --log-requests-target DIR`,
  lines with "event": "request.finished": obj.input_ids, out.output_ids), or {"prompt_ids": [...], "output_ids": [...]}.
Take it from one diagnostic window of the plain server (level 3 writes every prompt: large files, host time; never ship it).

It replays each output as greedy verify steps of a chain lookup drafter. At each step it takes the longest suffix of the
text so far (nmax down to nmin tokens) that occurs earlier in the source, drafts the `depth` tokens that followed its most
recent occurrence, accepts the prefix that equals the real output, and advances by accepted + 1 (the bonus token).
Sources, each a separate replay:
  prompt     the request's own prompt only (prompt lookup)
  context    the prompt and the output so far
  +outputs   context plus the outputs of every earlier request (a cross-request suffix corpus, SuffixDecoding's global tree)
  ngram-like own output, earlier outputs and the last 18 prompt tokens: roughly what SGLang 0.5.22's NGRAM trie holds, since
             it inserts only the last --speculative-ngram-max-trie-depth tokens of each decoding request, never the prompt body
Prints, per source: accept len (tokens per verify, with the bonus), share of steps that found a match, accepted drafts
per matched step, and the histogram of accepted drafts per verify (feed it to spec_breakeven.py --hist-list; the
unmatched steps are in h[0], as SGLang verifies the full width whether or not a match was found).
This is an upper bound for the lookup structure, not a measurement of a server: the engine's trie keeps counts and
breadth limits, and a tree verify can accept more than one chain.
"""
import argparse
import json
import sys


def records(path, limit):
    out = []
    for line in open(path, errors="replace"):
        i = line.find("{")
        if i < 0:
            continue
        try:
            d = json.loads(line[i:])
        except ValueError:
            continue
        if "prompt_ids" in d and "output_ids" in d:
            p, o = d["prompt_ids"], d["output_ids"]
        elif d.get("event") == "request.finished":
            p, o = (d.get("obj") or {}).get("input_ids"), (d.get("out") or {}).get("output_ids")
        else:
            continue
        if isinstance(p, list) and isinstance(o, list) and o and all(isinstance(t, int) for t in p[:4]):
            out.append((p, o))
        if limit and len(out) >= limit:
            break
    return out


class Index:
    """n-gram -> (sequence, end) of its most recent occurrence, for n in [nmin, nmax]."""

    def __init__(self, nmin, nmax):
        self.nmin, self.nmax, self.map = nmin, nmax, {}

    def add_seq(self, seq, start=0):
        for e in range(max(start, self.nmin), len(seq)):
            self.add_end(seq, e)

    def add_end(self, seq, e):
        for n in range(self.nmin, self.nmax + 1):
            if e - n >= 0:
                self.map[(n, tuple(seq[e - n:e]))] = (seq, e)


def lookup(indexes, tail, nmin, nmax):
    """The longest suffix of `tail` found in any index (earlier indexes win a tie)."""
    for n in range(min(nmax, len(tail)), nmin - 1, -1):
        key = (n, tuple(tail[-n:]))
        for idx in indexes:
            hit = idx.map.get(key)
            if hit:
                return hit
    return None


def replay(prompt, out, depth, fixed, own_output, nmin, nmax):
    """Verify steps of one output. fixed: indexes that do not grow; own_output: index the text generated so far."""
    seq = list(prompt)
    own = Index(nmin, nmax)
    indexes = ([own] if own_output else []) + fixed
    hist, i = [0] * (depth + 1), 0
    while i < len(out):
        hit = lookup(indexes, seq[-nmax:], nmin, nmax)
        acc = 0
        if hit:
            src, e = hit
            draft = src[e:e + depth]
            while acc < len(draft) and i + acc < len(out) and draft[acc] == out[i + acc]:
                acc += 1
        hist[acc] += 1
        step = min(acc + 1, len(out) - i)
        for t in out[i:i + step]:
            seq.append(t)
            if own_output and len(seq) - 1 >= len(prompt):
                own.add_end(seq, len(seq) - 1)
        i += step
    return hist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jsonl")
    ap.add_argument("--depth", type=int, default=8, help="draft tokens per verify")
    ap.add_argument("--nmin", type=int, default=2)
    ap.add_argument("--nmax", type=int, default=6)
    ap.add_argument("--trie-depth", type=int, default=18, help="prompt tail the ngram-like source sees")
    ap.add_argument("--limit", type=int, default=0, help="first N requests only (prompts can be long)")
    ap.add_argument("--prompt-window", type=int, default=0, help="index only the last N prompt tokens (0: all)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    reqs = records(a.jsonl, a.limit)
    if not reqs:
        sys.exit("no records with prompt and output token ids (request log at level 3, json format?)")

    hist = {s: [0] * (a.depth + 1) for s in ("prompt", "context", "+outputs", "ngram-like")}
    corpus = Index(a.nmin, a.nmax)
    for prompt, out in reqs:
        body = prompt[-a.prompt_window:] if a.prompt_window else prompt
        pidx = Index(a.nmin, a.nmax)
        pidx.add_seq(body)
        tail = prompt[-a.trie_depth:]
        tidx = Index(a.nmin, a.nmax)
        tidx.add_seq(tail)
        runs = {"prompt": (body, [pidx], False), "context": (body, [pidx], True),
                "+outputs": (body, [pidx, corpus], True), "ngram-like": (tail, [tidx, corpus], True)}
        for name, (p, fixed, own) in runs.items():
            for k, c in enumerate(replay(p, out, a.depth, fixed, own, a.nmin, a.nmax)):
                hist[name][k] += c
        corpus.add_seq(list(out))

    res = {}
    for name, h in hist.items():
        steps = sum(h)
        toks = sum((k + 1) * c for k, c in enumerate(h))
        matched = steps - h[0]
        res[name] = {"verifies": steps, "accept_len": toks / steps if steps else 0.0,
                     "matched_share": matched / steps if steps else 0.0,
                     "drafts_per_matched": sum(k * c for k, c in enumerate(h)) / matched if matched else 0.0,
                     "spec_correct_drafts_histogram": h}
    if a.json:
        print(json.dumps({"requests": len(reqs), "depth": a.depth, "sources": res}, indent=1))
        return
    print(f"{len(reqs)} requests, {sum(len(o) for _, o in reqs)} output tokens, depth {a.depth}, n-grams {a.nmin}..{a.nmax}")
    print(f"{'source':>11} {'accept len':>10} {'matched':>8} {'drafts/match':>12}  histogram (accepted drafts per verify)")
    for name, r in res.items():
        print(f"{name:>11} {r['accept_len']:>10.2f} {r['matched_share']:>8.2f} {r['drafts_per_matched']:>12.2f}  "
              + ",".join(str(c) for c in r["spec_correct_drafts_histogram"]))


if __name__ == "__main__":
    main()
