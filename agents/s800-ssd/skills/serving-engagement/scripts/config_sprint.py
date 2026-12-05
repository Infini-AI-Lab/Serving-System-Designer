#!/usr/bin/env python3
"""config_sprint: candidate launch values for the config sprint, read from one boot log and (optionally) one filed run.

    python3 config_sprint.py --log SERVER_LOG                          boot phases, layout, memory, cap, graph list, chunk
    python3 config_sprint.py --log SERVER_LOG --result RESULT_DIR      + offered in-flight load and uncached prompt sizes
    python3 config_sprint.py --log SERVER_LOG --mem-csv mem.csv        + the measured memory peak during the run
    python3 config_sprint.py ... --prefill-tok-s 20000                 + the decode stall one chunk costs (rate from
                                                                         `roofline run` or `profile-traffic --stage prefill`)
    python3 config_sprint.py ... --json                                the same as data

mem.csv is `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits -lms 1000` sampled during
the run (one number per line, used MiB, also works). Nothing here is a verdict: each section prints the measurement, the
engine's own rule for the default (SGLang v0.5.22: memory_hook.py, kv_cache_configurator.py, cuda_graph_hook.py), and the
values worth one variant each in a `sweep`. A value is a candidate to measure, never a setting to ship untested.
"""
import argparse
import ast
import bisect
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

TS = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
NUM = r"([0-9.]+)"


def ts(line):
    m = TS.match(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S") if m else None


def pct(v, p):
    v = sorted(v)
    if not v:
        return None
    k = (len(v) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def last_boot(lines):
    """A log can hold several boots (a restart appends); keep the last one."""
    starts = [i for i, l in enumerate(lines) if "server_args=" in l]
    if not starts:
        return lines
    i = starts[-1]
    while i > 0 and not re.search(r"server_args=|fired up|Decode batch|Prefill batch", lines[i - 1]):
        i -= 1                      # the lines a boot prints before its server_args line (backend choices)
    return lines[i:]


def server_args(line):
    found = {}
    for k, v in re.findall(r"'(\w+)': ('[^']*'|[-0-9.e]+|True|False|None|\[[^\]]*\])", line):
        try:
            found[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            found[k] = v
    return found


def parse(lines):
    b = {"kv_gb": [], "state_gb": 0.0, "graphs": [], "decode": [], "prefill": [], "retract": 0, "notes": [],
         "weights_gb": 0.0, "t0": None}
    for line in lines:
        t = ts(line)
        b["t0"] = b["t0"] or t
        if "server_args=" in line:
            b["args"] = server_args(line)
        elif "Load weight begin" in line and "preload_gb" not in b:
            b["preload_gb"] = float(re.search(r"avail mem=" + NUM, line).group(1))
            b["t_load"] = t
        elif "Load weight end" in line:
            b["weights_gb"] += float(re.search(r"mem usage=" + NUM, line).group(1))
            b["t_loaded"] = t
        elif "KV Cache is allocated" in line:
            gb = sum(float(x) for x in re.findall(r"(?:K|V|KV) size: " + NUM, line))
            b["kv_gb"].append((int(re.search(r"#tokens: (\d+)", line).group(1)), gb))
        elif "Mamba Cache is allocated" in line:
            b["state_gb"] += sum(float(x) for x in re.findall(r"size: " + NUM + "GB", line))
        elif "capped to" in line and "state slots per request" in line:
            m = re.search(r"capped to (\d+).*max_mamba_cache_size=(\d+), (\d+) state slots", line)
            b["state_cap"] = tuple(int(x) for x in m.groups())
        elif "Running FlashInfer autotune" in line and "t_tune" not in b:
            b["t_tune"] = t
        elif "FlashInfer autotune completed" in line:
            b["t_tuned"] = t
        elif re.search(r"Capture .* graph begin", line):
            m = re.search(
                r"Capture (.*?) (?:CUDA|CPU|NPU|XPU) graph begin(?:.*?(?:num_tokens_per_req=(\d+)|num_tokens=\[([0-9, ]*)\]))?",
                line,
            )
            if m:
                entry = {"name": m.group(1)}
                if m.group(2):
                    entry["tokens_per_req"] = int(m.group(2))
                if m.group(3):
                    entry["num_tokens"] = [int(x) for x in m.group(3).split(",") if x.strip()]
                b["graphs"].append(entry)
        elif re.search(r"Capture .* graph end", line) and b["graphs"]:
            g = b["graphs"][-1]
            bs = re.search(r"bs=\[([0-9, ]*)\]", line)
            g["bs"] = [int(x) for x in bs.group(1).split(",") if x.strip()] if bs else None
            g["s"] = float(re.search(r"elapsed=" + NUM, line).group(1))
            g["gb"] = float(re.search(r"mem usage=" + NUM, line).group(1))
        elif "max_total_num_tokens=" in line and "chunked_prefill_size=" in line:
            for k in ("max_total_num_tokens", "chunked_prefill_size", "max_prefill_tokens", "max_running_requests",
                      "context_len"):
                b[k] = int(re.search(k + r"=(-?\d+)", line).group(1))
            b["free_after_graphs_gb"] = float(re.search(r"available_gpu_mem=" + NUM, line).group(1))
        elif "Engine startup timings" in line:
            b["t_engine"] = t
        elif "fired up and ready to roll" in line:
            b["t_ready"] = t
        elif "Decode batch" in line:
            d = {"n": int(re.search(r"#running-req: (\d+)", line).group(1)),
                 "tok": int((re.search(r"#(?:full )?token: (\d+)", line) or re.search(r"(\d)", "0")).group(1)),
                 "use": float((re.search(r"(?:full )?token usage: " + NUM, line) or re.search(NUM, "0")).group(1)),
                 "graph": "graph: True" in line,
                 "q": int((re.search(r"#queue-req: (\d+)", line) or re.search(r"(\d)", "0")).group(1))}
            m = re.search(r"mamba usage: " + NUM, line)
            d["state"] = float(m.group(1)) if m else None
            b["decode"].append(d)
        elif "Prefill batch" in line:
            b["prefill"].append({"new": int(re.search(r"#new-token: (\d+)", line).group(1)),
                                 "cached": int(re.search(r"#cached-token: (\d+)", line).group(1)),
                                 "rate": float((re.search(r"input throughput \(token/s\): " + NUM, line)
                                                or re.search(NUM, "0")).group(1))})
        elif "Retract requests" in line:
            b["retract"] += int((re.search(r"#retracted_reqs: (\d+)", line) or re.search(r"(\d)", "1")).group(1))
        elif re.search(r"[Oo]verlap|prefill CUDA graph|is incompatible with", line):
            b["notes"].append(line.strip()[:200])
    return b


def records(result_dir):
    d = Path(result_dir)
    det = json.loads((d / "details.json").read_text()) if (d / "details.json").exists() else {}
    res = json.loads((d / "result.json").read_text()) if (d / "result.json").exists() else {}
    recs = [r for r in det.get("records", []) if not r.get("primer") and r.get("ok")]
    ev = sorted([(r["t_send"], 1) for r in recs if r.get("t_send")] +
                [(r.get("t_done") or r.get("t_last"), -1) for r in recs if r.get("t_done") or r.get("t_last")])
    cur, peak, samples = 0, 0, []
    for _, s in ev:
        cur += s
        peak = max(peak, cur)
        samples.append(cur)
    unc = [max(0, r["input_tokens"] - min(r.get("cached_tokens", 0), r["input_tokens"])) for r in recs]
    return {"metrics": res.get("metrics", {}), "in_flight_max": peak, "in_flight_p90": pct(samples, 90),
            "uncached": unc, "n": len(recs)}


def mem_peak(path):
    used, total = [], None
    for line in Path(path).read_text().splitlines():
        nums = [float(x) for x in re.findall(r"[0-9.]+", line)]
        if nums:
            used.append(nums[0])
            total = nums[1] if len(nums) > 1 else total
    return (max(used) / 1024, total / 1024 if total else None) if used else (None, None)


def hints(o):
    """What each number says, by the rule in the catalog entry it belongs to (techniques --skill serving-engagement)."""
    h, m, c, g, ch = [], o["memory"], o["cap"], o["graphs"], o["chunk"]
    lay = o.get("layout") or {}
    if (lay.get("dp_size") or 1) > 1:
        h.append("layout: the in-server DP controller dispatches by a rule that follows no prefix; read each replica's "
                 "cache hit rate and running count against one pool before keeping replicas (techniques: Parallel layout)")
    if m.get("candidate_fraction"):
        h.append(f"memory: {m['room_gb']} GB unused at serving; try --mem-fraction-static {m['candidate_fraction']} "
                 "(a full window: an OOM comes mid-run, not at boot)")
    if m.get("retracted_requests"):
        h.append("memory: retractions seen; grow the pool or lower the cap before raising load")
    if c.get("share_at_cap_with_queue", 0) > 0.05:
        if c.get("state_cap") and (m.get("state_usage_p95") or 0) > (m.get("kv_usage_p95") or 0):
            h.append("cap: requests queue at a cap set by recurrent-state slots while KV is free; move memory to the "
                     "state pool (raise --mamba-full-memory-ratio above 0.9 or raise --max-mamba-cache-size), same precision")
        elif (m.get("kv_usage_p95") or 1) < 0.9:
            h.append(f"cap: requests queue at the cap with KV free; try --max-running-requests up to "
                     f"{c.get('pool_limited_cap')} (pool-limited at the p90 footprint)")
    if c.get("cap_can_bind") is False:
        h.append("cap: the offered in-flight load never reaches the cap; raising it changes nothing at this load")
    if g.get("share_eager", 0) > 0.02 or g.get("share_above_max_captured", 0) > 0.02:
        h.append("graphs: decode steps run outside a graph; extend the captured list to the cap")
    elif g.get("mean_padded_rows", 0) > 1:
        h.append(f"graphs: {g['mean_padded_rows']} padded rows per step on average; a denser list over the sizes "
                 "the run reaches removes them")
    if ch.get("share_batches_full_chunk", 0) > 0.5 and ch.get("stall_ms_per_chunk"):
        h.append(f"chunk: most prefill batches fill the chunk and each stalls decoding rows ~{ch['stall_ms_per_chunk']}"
                 " ms; compare with the per-token budget of the stream SLO and try half and double")
    elif ch.get("share_batches_full_chunk", 1) < 0.1:
        h.append("chunk: prefill batches rarely fill the chunk; its size is not what binds at this load")
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True)
    ap.add_argument("--result")
    ap.add_argument("--mem-csv")
    ap.add_argument("--margin-gb", type=float, default=2.0, help="memory left free above the measured peak (default 2)")
    ap.add_argument("--prefill-tok-s", type=float, help="measured prefill rate, tokens/s, to price one chunk's stall")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    b = parse(last_boot(Path(a.log).read_text(errors="replace").splitlines()))
    args, out = b.get("args", {}), {}

    # boot phases: what a restart costs (every sweep variant pays it)
    sec = lambda x, y: (b[y] - b[x]).total_seconds() if b.get(x) and b.get(y) else None
    out["boot_s"] = {"total": sec("t0", "t_ready"), "weights": sec("t_load", "t_loaded"),
                     "flashinfer_autotune": sec("t_tune", "t_tuned"),
                     "graph_capture": round(sum(g.get("s", 0) for g in b["graphs"]), 1),
                     "engine_ready_to_serving": sec("t_engine", "t_ready")}

    # layout: how this server splits the model and the traffic over its GPUs (techniques.md, "Parallel layout across
    # GPUs"); on more than one GPU it is screened before the memory levers, since it moves every pool below
    lay = {k: args[k] for k in ("tp_size", "dp_size", "pp_size", "ep_size", "base_gpu_id", "load_balance_method") if k in args}
    if lay:
        out["layout"] = lay

    # memory: pool budget = free after weights - preload free x (1 - fraction)   (kv_cache_configurator)
    frac, pre = args.get("mem_fraction_static"), b.get("preload_gb")
    kv_tok, kv_gb = (b["kv_gb"][0] if b["kv_gb"] else (None, None))
    m = {"mem_fraction_static": frac, "preload_free_gb": pre, "weights_gb": b["weights_gb"],
         "kv_pool_gb_all": round(sum(g for _, g in b["kv_gb"]), 2), "state_pool_gb": round(b["state_gb"], 2),
         "graphs_gb": round(sum(g.get("gb", 0) for g in b["graphs"]), 2), "free_after_graphs_gb": b.get("free_after_graphs_gb"),
         "kv_tokens_per_gb": round(kv_tok / kv_gb) if kv_gb else None}
    chunk = b.get("chunked_prefill_size") or args.get("chunked_prefill_size") or 0
    if a.mem_csv:
        peak, total = mem_peak(a.mem_csv)
        m["run_peak_used_gb"], m["total_gb"] = peak, total
        room = (total - peak) if (peak and total) else None
        m["room_basis"] = "measured peak"
    else:
        # engine's own activation reserve: 1.5 MB per token of max(chunk, 2048) (memory_hook.py), out of the free memory
        room = (b["free_after_graphs_gb"] - 1.5 * max(chunk, 2048) / 1024) if b.get("free_after_graphs_gb") else None
        m["room_basis"] = "free after graphs minus the engine's activation reserve (no peak measured: pass --mem-csv)"
    if room is not None and frac and pre:
        d = (room - a.margin_gb) / pre
        m["room_gb"] = round(room, 2)
        m["candidate_fraction"] = round(min(0.99, frac + d), 3) if d > 0.005 else None
        m["extra_kv_tokens_if_all_to_kv"] = int(d * pre * m["kv_tokens_per_gb"]) if d > 0 and m["kv_tokens_per_gb"] else 0
        if b["state_gb"] > 0 and not args.get("max_mamba_cache_size"):
            ratio = float(args.get("mamba_full_memory_ratio") or 0.9)
            kv_share = 1.0 / (1.0 + max(ratio, 0.0))
            m["extra_kv_tokens_at_pool_ratio"] = int(d * pre * kv_share * m["kv_tokens_per_gb"]) if d > 0 and m["kv_tokens_per_gb"] else 0
    dec = b["decode"]
    use = [x["use"] for x in dec]
    m["kv_usage_p95"] = pct(use, 95)
    st = [x["state"] for x in dec if x["state"] is not None]
    m["state_usage_p95"] = pct(st, 95) if st else None
    m["retracted_requests"] = b["retract"]
    out["memory"] = m

    # running cap: binds when the batch sits at the cap with a queue and the pools are not full
    cap = b.get("max_running_requests") or args.get("max_running_requests")
    c = {"max_running_requests": cap, "state_cap": b.get("state_cap")}
    if dec and cap:
        at = [x for x in dec if x["n"] >= cap]
        c["share_steps_at_cap"] = round(len(at) / len(dec), 3)
        c["share_at_cap_with_queue"] = round(sum(1 for x in at if x["q"] > 0) / len(dec), 3)
        foot = [x["tok"] / x["n"] for x in dec if x["n"]]
        c["kv_tokens_per_running_req_p90"] = round(pct(foot, 90)) if foot else None
        if foot and b.get("max_total_num_tokens"):
            c["pool_limited_cap"] = int(0.9 * b["max_total_num_tokens"] / max(1, pct(foot, 90)))
    out["cap"] = c

    # decode graph list: padding to the next captured size, and steps outside any graph
    g = next((x for x in b["graphs"] if x.get("bs") and "target" in x["name"]), None)
    gr = {"graph": g and g["name"], "tokens_per_req": g and g["tokens_per_req"], "captured": g and g["bs"]}
    if dec:
        gr["share_eager"] = round(sum(1 for x in dec if not x["graph"]) / len(dec), 3)
        ns = sorted(x["n"] for x in dec if x["n"])
        gr["running_p50_p90_max"] = [pct(ns, 50), pct(ns, 90), ns[-1] if ns else None]
        if g and g["bs"] and ns:
            cb = sorted(g["bs"])
            pads = [cb[bisect.bisect_left(cb, n)] - n for n in ns if n <= cb[-1]]
            gr["mean_padded_rows"] = round(sum(pads) / len(pads), 2) if pads else 0
            gr["share_above_max_captured"] = round(sum(1 for n in ns if n > cb[-1]) / len(ns), 3)
            top = int(max(pct(ns, 99.5), cap or 0)) if cap else int(pct(ns, 99.5))
            gr["candidate_bs"] = sorted(set(range(1, min(top, 64) + 1)) | set(range(64, top + 1, 8)) | {top})
    out["graphs"] = gr

    # chunk: how often a prefill batch fills the chunk, and what one chunk costs the decoding rows
    pf = b["prefill"]
    ch = {"chunked_prefill_size": chunk, "max_prefill_tokens": b.get("max_prefill_tokens")}
    if pf and chunk > 0:
        ch["share_batches_full_chunk"] = round(sum(1 for x in pf if x["new"] >= 0.95 * chunk) / len(pf), 3)
        ch["new_tokens_p50_p90"] = [pct([x["new"] for x in pf], 50), pct([x["new"] for x in pf], 90)]
    if a.prefill_tok_s and chunk > 0:
        ch["stall_ms_per_chunk"] = round(1000 * chunk / a.prefill_tok_s, 1)
    out["chunk"] = ch

    if a.result:
        r = records(a.result)
        mt = r["metrics"]
        unc = r["uncached"]
        out["run"] = {"concurrency": mt.get("concurrency"), "income": mt.get("income_per_gpu_hour"),
                      "ttft_p90_s": mt.get("ttft_p90_s"), "stream_tps_p10": mt.get("stream_tps_p10"),
                      "in_flight_max": r["in_flight_max"], "in_flight_p90": r["in_flight_p90"],
                      "uncached_p50_p90_p99": [pct(unc, q) for q in (50, 90, 99)] if unc else None}
        if unc and chunk > 0:
            out["chunk"]["requests_needing_more_than_one_chunk"] = round(sum(1 for u in unc if u > chunk) / len(unc), 3)
        if cap and r["in_flight_max"]:
            out["cap"]["offered_in_flight_max"] = r["in_flight_max"]
            out["cap"]["cap_can_bind"] = r["in_flight_max"] > cap
    out["notes"] = b["notes"][:12]
    out["read"] = hints(out)

    if a.json:
        print(json.dumps(out, indent=1, default=str))
        return
    for k, v in out.items():
        print(f"== {k}")
        if isinstance(v, dict):
            for kk, vv in v.items():
                print(f"  {kk:38} {vv}")
        else:
            for vv in v:
                print("  " + vv)
    print("\nEach candidate is one sweep variant on the shipped base; read the knee again after the sprint.")


if __name__ == "__main__":
    sys.exit(main())
