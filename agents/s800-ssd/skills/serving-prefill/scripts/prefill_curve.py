#!/usr/bin/env python3
"""prefill_curve: the prefill step-time curve by new tokens and cached depth, and what it says about first-token time.

    prefill_curve.py probe --url http://127.0.0.1:PORT [--depths 0,16k,64k,128k] [--new 64,256,1k,4k,8k] [--repeat 3]
                     [--out samples.jsonl]
        On a QUIET server (no traffic, a GPU window): for each depth L, prefill a fresh random prefix of L tokens, then
        send it again with n fresh tokens after it (max_tokens 1, greedy) and time the first token on the client. One
        sample per (n, L, repeat): {"n", "L", "ms", "cached"}. The probes fill the prefix cache with junk: POST /flush_cache
        afterwards. The server must take token-id prompts on /v1/completions, as the traffic sends them.
    prefill_curve.py fit samples.jsonl [--chunks 1k,2k,4k,8k,16k] [--at 0,32k,128k] [--prompt 100k] [--decode-ms C]
                     [--interval K]
        Fit T(n, L) = t0 + a*n + b*n*(L + n/2) by least squares. t0: fixed cost of a forward (launches, the weight read
        when it is not hidden by compute); a: per-token GEMM, MoE, norm and linear-attention work; b: causal attention
        per query-key pair. Prints the fit, its error by n, the token count n* = t0/a below which the fixed part is
        larger than the per-token part, the depth a/b at which attention per token equals the rest, a chunk table
        (step ms = the stall a prefill-only step puts on every streaming request, tokens/s), and the compute part of a
        cold prompt's first-token time under each chunk (plus K decode steps of C ms between chunks when given).
    prefill_curve.py ttft RESULT_DIR samples.jsonl [--chunk 8k]
        Per request of a traffic run (details.json; primers left out, as the scorer leaves them out): its own prefill
        work from the fitted curve (its uncached tokens in chunks, starting at its cached depth) against its first-token
        time. Prints, for requests mostly uncached ("cold", the map's cold-prefill test) and mostly cached ("warm"), the
        seconds of work and of everything else (queue, other requests' chunks, decode steps between chunks, frontend).

Nothing but `probe` needs a server or a GPU. Read the fit as an ordering of terms, not exact milliseconds: the client's
clock adds the HTTP path to t0, and a routed-expert model touches more experts as n grows, so its small-n points sit
above the line (the residuals by n show it).
"""
import argparse
import json
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path


def size(text):
    text = text.strip().lower()
    return int(float(text[:-1]) * 1024) if text.endswith("k") else int(text)


def sizes(text):
    return [size(x) for x in text.split(",") if x.strip()]


def first_token_ms(url, ids):
    body = json.dumps({"prompt": ids, "max_tokens": 1, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    t0, first, cached = time.perf_counter(), None, None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            chunk = json.loads(line[5:])
            if first is None and chunk.get("choices"):
                first = time.perf_counter()
            usage = chunk.get("usage") or {}
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", cached)
    return 1e3 * ((first or time.perf_counter()) - t0), cached


def cmd_probe(args):
    rng, out = random.Random(0), open(args.out, "a")
    for L in sizes(args.depths):
        for n in sizes(args.new):
            for _ in range(args.repeat):
                prefix = [rng.randrange(args.lo, args.hi) for _ in range(L)]
                if L:
                    first_token_ms(args.url, prefix)          # make the prefix cached
                ms, cached = first_token_ms(args.url, prefix + [rng.randrange(args.lo, args.hi) for _ in range(n)])
                row = {"n": n, "L": L, "ms": round(ms, 2), "cached": cached}
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(row)
    print(f"samples appended to {args.out}; POST {args.url}/flush_cache to drop the probe prefixes")


def load(path):
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    # the depth the server really matched, when it reports it
    return [(r["n"], r["cached"] if isinstance(r.get("cached"), int) and r["cached"] >= 0 else r["L"], r["ms"]) for r in rows]


def solve3(m, v):
    """Gaussian elimination for a 3x3 system."""
    m = [row[:] + [x] for row, x in zip(m, v)]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(3):
            if r != i and m[i][i]:
                f = m[r][i] / m[i][i]
                m[r] = [a - f * b for a, b in zip(m[r], m[i])]
    return [m[i][3] / m[i][i] if m[i][i] else 0.0 for i in range(3)]


def fit(samples):
    """Least squares on relative error (each row divided by its own ms), so small steps count as much as large ones."""
    feats = [(1.0 / ms, n / ms, n * (L + n / 2) / ms) for n, L, ms in samples]
    ata = [[sum(f[i] * f[j] for f in feats) for j in range(3)] for i in range(3)]
    aty = [sum(f[i] for f in feats) for i in range(3)]
    return solve3(ata, aty)


def step_ms(coef, n, L):
    t0, a, b = coef
    return t0 + a * n + b * n * (L + n / 2)


def cold_ms(coef, prompt, chunk, depth=0):
    """Compute time of prefilling `prompt` uncached tokens after `depth` cached ones, in chunks; and the chunk count."""
    total, done, steps = 0.0, 0, 0
    while done < prompt:
        c = min(chunk, prompt - done)
        total += step_ms(coef, c, depth + done)
        done, steps = done + c, steps + 1
    return total, steps


def cmd_fit(args):
    samples = load(args.samples)
    if len(samples) < 4:
        sys.exit("need at least 4 samples")
    coef = fit(samples)
    t0, a, b = coef
    print(f"T(n, L) = {t0:.2f} ms + {a * 1e3:.3f} us x n + {b * 1e6:.4f} ns x n x (L + n/2)   ({len(samples)} samples)")
    by_n = {}
    for n, L, ms in samples:
        by_n.setdefault(n, []).append(ms / step_ms(coef, n, L) - 1)
    print("fit error by n (measured / fitted - 1, median):",
          ", ".join(f"{n}: {statistics.median(v):+.0%}" for n, v in sorted(by_n.items())))
    if a > 0:
        print(f"n* = t0 / a = {t0 / a:,.0f} tokens: below it a step is mostly fixed cost (many small extends pay it each)")
    if b > 0:
        print(f"attention per token equals the rest of the step at depth a / b = {a / b:,.0f} tokens")
    depths = sizes(args.at)
    print(f"\n{'chunk':>7}" + "".join(f"{'ms @' + str(L):>14}{'tok/s':>9}" for L in depths))
    for c in sizes(args.chunks):
        print(f"{c:>7}" + "".join(f"{step_ms(coef, c, L):>14.1f}{1e3 * c / step_ms(coef, c, L):>9,.0f}" for L in depths))
    N = size(args.prompt)
    print(f"\ncold prompt of {N:,} tokens: compute part of its first-token time by chunk"
          + (f" (+ {args.interval} decode steps of {args.decode_ms} ms between chunks)" if args.decode_ms else ""))
    for c in sizes(args.chunks):
        ms, steps = cold_ms(coef, N, c)
        between = (steps - 1) * args.interval * args.decode_ms if args.decode_ms else 0.0
        print(f"  chunk {c:>6}: {steps:>3} steps, {ms / 1e3:7.2f} s compute, {between / 1e3:6.2f} s between, "
              f"longest step {step_ms(coef, min(c, N), max(0, N - c)):.0f} ms")


def cmd_ttft(args):
    coef = fit(load(args.samples))
    recs = [r for r in json.load(open(Path(args.result_dir) / "details.json"))["records"]
            if r.get("ok", True) and not r.get("primer") and r.get("t_first")]
    groups = {"cold": [], "warm": []}
    for r in recs:
        cached = min(r.get("cached_tokens") or 0, r["input_tokens"])
        missed = r["input_tokens"] - cached
        work = cold_ms(coef, missed, size(args.chunk), cached)[0] / 1e3 if missed else 0.0
        ttft = r["t_first"] - r["t_send"]
        groups["cold" if missed >= 0.5 * r["input_tokens"] else "warm"].append((ttft, min(work, ttft)))
    for name, rows in groups.items():
        if not rows:
            continue
        tt, wk = sum(t for t, _ in rows), sum(w for _, w in rows)
        q = sorted(t for t, _ in rows)
        print(f"{name:>5}: {len(rows):>5} requests, first-token s p50 {q[len(q) // 2]:.2f} p90 {q[int(0.9 * (len(q) - 1))]:.2f}; "
              f"of {tt:,.0f} s in all, own prefill work {wk:,.0f} s ({wk / tt:.0%}), everything else {tt - wk:,.0f} s")
    print("'everything else' is queue before admission, other requests' chunks and decode steps between this request's\n"
          "chunks, and the frontend; split it with the engine's stage clocks (serving-prefill, the identity).")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--url", required=True)
    pr.add_argument("--depths", default="0,16k,64k,128k")
    pr.add_argument("--new", default="64,256,1k,4k,8k")
    pr.add_argument("--repeat", type=int, default=3)
    pr.add_argument("--lo", type=int, default=1000, help="token ids are drawn from [lo, hi): ordinary text tokens")
    pr.add_argument("--hi", type=int, default=30000)
    pr.add_argument("--out", default="prefill_samples.jsonl")
    fi = sub.add_parser("fit")
    fi.add_argument("samples")
    fi.add_argument("--chunks", default="1k,2k,4k,8k,16k")
    fi.add_argument("--at", default="0,32k,128k")
    fi.add_argument("--prompt", default="100k")
    fi.add_argument("--decode-ms", type=float, default=0.0)
    fi.add_argument("--interval", type=int, default=0)
    tt = sub.add_parser("ttft")
    tt.add_argument("result_dir")
    tt.add_argument("samples")
    tt.add_argument("--chunk", default="8k")
    args = p.parse_args()
    {"probe": cmd_probe, "fit": cmd_fit, "ttft": cmd_ttft}[args.cmd](args)


if __name__ == "__main__":
    main()
