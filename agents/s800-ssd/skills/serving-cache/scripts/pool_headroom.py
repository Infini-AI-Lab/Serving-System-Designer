#!/usr/bin/env python3
"""The memory budget of a running SGLang server, read from its log: where the bytes went, what the pools hold, what
the run used, and what the memory left free after graph capture would buy.

    python3 pool_headroom.py /workspace/logs/server.log
    python3 pool_headroom.py server.log --keep-gb 6        # headroom kept for lazily compiled kernels and spikes

Lines it reads (SGLang 0.5.22 wording; grep them if a field comes back empty):
  Load weight end. ... avail mem=X GB, mem usage=Y GB                       (model_runner.py)
  KV Cache is allocated. dtype: D, #tokens: N, K size: a GB, V size: b GB  (memory_pool.py; one line per pool:
                                                                           target, then a draft's if it has one)
  Mamba Cache is allocated. max_mamba_cache_size: S, conv_state size: c GB, ssm_state size: s GB [intermediate_...]
  Memory pool end. avail mem=X GB                                          (kv_cache_configurator.py)
  Capture ... CUDA graph end. ... mem usage=X GB, avail mem=Y GB.         (cuda_graph_setup.py)
  max_total_num_tokens=..., chunked_prefill_size=..., max_running_requests=..., available_gpu_mem=X GB (scheduler.py)
  Decode batch, #running-req: R, ... token usage: u, ... mamba num: m, mamba usage: v, ... #queue-req: q
  Prefill batch, #new-seq: n, #new-token: t, #cached-token: c, ...
The free memory after the last capture is the budget nobody uses: more KV tokens or state slots at the same
precision (raise --mem-fraction-static or --max-mamba-cache-size), minus what the run still needs at its peak.
"""
import argparse
import re
import sys

NUM = r"([0-9.]+)"


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(round((len(v) - 1) * p)))] if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--keep-gb", type=float, default=6.0, help="headroom to keep after capture (default 6 GB; size it "
                    "from the largest prefill you serve and the kernels compiled lazily on first use)")
    a = ap.parse_args()
    raw_lines = open(a.log, errors="replace").read().splitlines()
    rank0_lines = [ln for ln in raw_lines if not re.search(r"\b(?:DP|TP)([1-9]\d*)\b", ln.split("]", 1)[0] if "]" in ln else "")]
    text = "\n".join(rank0_lines or raw_lines)
    kv_raw = [(int(n), float(k) + float(v), d) for d, n, k, v in
              re.findall(r"KV Cache is allocated\. dtype: (\S+), #tokens: (\d+), K size: " + NUM + " GB, V size: " + NUM, text)]
    kv_raw += [(int(n), float(s), d) for d, n, s in re.findall(r"KV Cache is allocated\. dtype: (\S+), #tokens: (\d+), KV size: " + NUM, text)]
    kv = list(dict.fromkeys(kv_raw))
    mamba = list(dict.fromkeys(re.findall(
        r"Mamba Cache is allocated\. max_mamba_cache_size: (\d+), conv_state size: " + NUM +
        r"GB, ssm_state size: " + NUM + r"GB(?: intermediate_ssm_state_cache size: " + NUM + "GB)?", text)))
    weights = [float(x) for x in re.findall(r"Load weight end\..*?mem usage=" + NUM, text)]
    capture = [(float(u), float(f)) for u, f in re.findall(r"CUDA graph end\..*?mem usage=" + NUM + " GB, avail mem=" + NUM, text)]
    pool_end = [float(x) for x in re.findall(r"Memory pool end\. avail mem=" + NUM, text)]
    summary = re.search(r"max_total_num_tokens=(\d+), chunked_prefill_size=(-?\d+).*?max_running_requests=(\d+)"
                        r".*?available_gpu_mem=" + NUM, text)

    print(f"weights: {sum(weights):.2f} GB in {len(weights)} model(s)")
    cell = None
    for i, (n, gb, d) in enumerate(kv):
        b = gb * 2**30 / max(n, 1)
        if i == 0 or n == kv[0][0]:                      # a draft pool sized to the same tokens grows with the target
            cell = (cell or 0) + b
        print(f"KV pool {i}: {n:,} tokens, {gb:.2f} GB, {d} -> {b:,.0f} B/token" + ("  (draft)" if i else ""))
    if len(kv) > 1:
        print(f"  a token of context costs {cell:,.0f} B across the pools that grow together")
    slot = None
    for s, conv, ssm, inter in mamba:
        s = int(s)
        slot = (float(conv) + float(ssm)) * 2**30 / max(s, 1)
        print(f"state pool: {s} slots, conv {conv} GB + ssm {ssm} GB -> {slot / 2**20:,.1f} MiB/slot"
              + (f"; spec scratch {inter} GB" if inter else ""))
        if cell:
            print(f"  one slot = {slot / cell:,.0f} KV tokens")
    for u, f in capture:
        print(f"graph capture: {u:.2f} GB used, {f:.2f} GB free after")
    free = capture[-1][1] if capture else (pool_end[-1] if pool_end else None)
    if summary:
        tokens, chunk, cap, avail = summary.groups()
        print(f"scheduler: max_total_num_tokens={tokens}, chunked_prefill_size={chunk}, max_running_requests={cap}, "
              f"free {avail} GB")
        free = float(avail)

    dec = re.findall(r"Decode batch.*?#running-req: (\d+), (.*?)#queue-req: (\d+)", text)
    run, use, slots, mu, queue = [], [], [], [], []
    for r, mid, q in dec:
        run.append(int(r)), queue.append(int(q))
        m = re.search(r"(?<!mamba )(?<!swa )token usage: " + NUM, mid)
        use.append(float(m.group(1))) if m else None
        m = re.search(r"mamba num: (\d+), mamba usage: " + NUM, mid)
        if m:
            slots.append(int(m.group(1)) / max(int(r), 1)), mu.append(float(m.group(2)))
    if dec:
        print(f"decode lines {len(dec)}: running p50 {pct(run, .5)} max {max(run)}; queue p90 {pct(queue, .9)}; "
              f"token usage p50 {pct(use, .5)} p95 {pct(use, .95)}")
        if mu:
            print(f"  state usage p50 {pct(mu, .5)} p95 {pct(mu, .95)}; slots per running request p50 {pct(slots, .5):.1f}")
            if pct(mu, .95) and pct(use, .95) is not None and pct(mu, .95) > 0.9 and pct(use, .95) < 0.7:
                print("  -> state slots bind while KV has room: the split is wrong for this load (log.state_pool)")
    pre = [(int(t), int(c)) for t, c in re.findall(r"Prefill batch.*?#new-token: (\d+), #cached-token: (\d+)", text)]
    if pre:
        new, hit = sum(t for t, _ in pre), sum(c for _, c in pre)
        print(f"prefill lines {len(pre)}: {new:,} new + {hit:,} cached tokens -> hit {hit / max(new + hit, 1):.3f}")
    if free is not None:
        spare = free - a.keep_gb
        print(f"free after capture {free:.2f} GB, keep {a.keep_gb:g} GB -> {spare:.2f} GB spare")
        if spare > 0 and cell:
            msg = f"  = {spare * 2**30 / cell:,.0f} more KV tokens"
            if slot:
                msg += f", or {spare * 2**30 / slot:,.0f} more state slots"
            print(msg + " at the same dtype (one smoke at the longest prompt before a full run)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
