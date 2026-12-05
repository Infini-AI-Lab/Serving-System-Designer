#!/usr/bin/env python3
"""expert_skew: how skewed this traffic's MoE routing is, and how many distinct experts a forward really reads.

    # the server launched with --expert-distribution-recorder-mode stat (SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR=/workspace/experts)
    curl -s -X POST localhost:8000/start_expert_distribution_record ; ... a traffic window ... ;
    curl -s -X POST localhost:8000/stop_expert_distribution_record ; curl -s -X POST localhost:8000/dump_expert_distribution_record
    python3 expert_skew.py /workspace/experts/expert_distribution_recorder_*.pt --topk 8
    python3 expert_skew.py DUMP.pt --config $MODEL_PATH/config.json --cover 0.9,0.99

The stat recorder (srt/eplb/expert_distribution.py, `_StatAccumulator`) dumps `logical_count`: per recorded forward
pass, per MoE layer, the tokens routed to each expert. From it this prints:
  1. distinct experts per forward against uniform routing, E x (1 - (1 - k/E)^T), by rows per forward T. Decode MoE is
     weight-read-bound, so the bytes of a step are distinct experts x expert bytes: a measured union well below uniform
     means rows share experts (one request's draft tokens, one turn's tokens), so extra rows and deeper drafts cost
     fewer new expert reads than the uniform formula says (moe.md section 4).
  2. per layer, the share of routed tokens that land on the hottest N experts, and the smallest N covering each --cover
     share: how many experts must stay in device memory for a hot set to serve most tokens when the experts do not fit.
  3. the hot set's stability: overlap of the top N between the first and second half of the window. A placement built
     on a hot set that moves pays for its misses. Fit it on one window and judge it on another (a different seed).
Which experts reside where never changes the output; a router that is changed, skipped or predicted in place of the
real one does (forbidden). Recorded passes include prefill chunks; the T bins separate them. Needs torch (CPU is fine).
"""
import argparse
import json
import math
import statistics
import sys


def load(path):
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    x = d["logical_count"] if isinstance(d, dict) else d
    x = x.to(torch.float64)
    if x.dim() == 2:                       # a dump already summed over passes: [layers, experts]
        x = x.unsqueeze(0)
    keep = x.sum(dim=(1, 2)) > 0           # the circular buffer holds zero rows it never filled
    return x[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("--topk", type=int, help="experts per token (default: num_experts_per_tok from --config)")
    ap.add_argument("--config", help="the model's config.json")
    ap.add_argument("--cover", default="0.5,0.9,0.99", help="token shares for the hot-set size")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    k = a.topk
    if not k and a.config:
        c = json.load(open(a.config))
        c = {**c, **(c.get("text_config") or {})}
        k = int(c.get("num_experts_per_tok") or 0)
    if not k:
        sys.exit("expert_skew: pass --topk or --config")
    x = load(a.dump)                       # [passes, layers, experts]
    passes, layers, e = x.shape
    out = {"passes": passes, "layers": layers, "experts": e, "topk": k}
    # 1. union per forward against uniform routing
    per_layer_union = (x > 0).sum(dim=2).double()          # [passes, layers]
    rows = x.sum(dim=2).mean(dim=1) / k                     # tokens per forward
    bins = {}
    for p in range(passes):
        t = rows[p].item()
        if t < 1:
            continue
        b = 2 ** int(math.log2(t))
        bins.setdefault(b, []).append((t, per_layer_union[p].mean().item()))
    out["union"] = []
    if not a.json:
        print(f"{passes} forward passes, {layers} MoE layers, E={e}, top-{k}")
        print(f"\n{'rows T':>10} {'passes':>7} {'distinct/layer':>15} {'uniform':>8} {'measured/uniform':>17}")
    for b in sorted(bins):
        t = statistics.mean(v[0] for v in bins[b])
        m = statistics.mean(v[1] for v in bins[b])
        uni = e * (1 - (1 - k / e) ** t)
        out["union"].append({"rows": t, "passes": len(bins[b]), "distinct": m, "uniform": uni})
        if not a.json:
            print(f"{b:>6}-{2 * b - 1:<4} {len(bins[b]):>6} {m:>15.1f} {uni:>8.1f} {m / uni:>17.2f}")
    # 2. hot-set coverage per layer, over the whole window
    covers = [float(s) for s in a.cover.split(",")]
    tot = x.sum(dim=0)                                      # [layers, experts]
    srt = tot.sort(dim=1, descending=True).values
    cum = srt.cumsum(dim=1) / srt.sum(dim=1, keepdim=True).clamp(min=1)
    need = {s: [int((cum[l] < s).sum().item()) + 1 for l in range(layers)] for s in covers}
    out["hot_set"] = {str(s): {"median": statistics.median(v), "max": max(v)} for s, v in need.items()}
    imbalance = (srt[:, 0] / srt.mean(dim=1).clamp(min=1e-9)).tolist()
    out["max_over_mean"] = {"median": statistics.median(imbalance), "max": max(imbalance)}
    # 3. stability of the hot set between the two halves of the window
    half = passes // 2
    stab = []
    if half >= 1:
        n = max(1, need[covers[-2] if len(covers) > 1 else covers[0]][0])
        a1 = x[:half].sum(dim=0).topk(min(n, e), dim=1).indices
        a2 = x[half:].sum(dim=0).topk(min(n, e), dim=1).indices
        for l in range(layers):
            s1, s2 = set(a1[l].tolist()), set(a2[l].tolist())
            stab.append(len(s1 & s2) / max(len(s1), 1))
        out["hot_set_overlap"] = {"median": statistics.median(stab), "min": min(stab)}
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    print(f"\nhottest expert over the mean, per layer: median {out['max_over_mean']['median']:.1f}x, "
          f"worst {out['max_over_mean']['max']:.1f}x")
    for s in covers:
        v = need[s]
        print(f"experts holding {s:.0%} of routed tokens: median {statistics.median(v):.0f} of {e} per layer, "
              f"worst layer {max(v)}")
    if stab:
        print(f"top-set overlap, first half vs second half of the window: median {statistics.median(stab):.0%}, "
              f"worst layer {min(stab):.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
