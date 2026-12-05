#!/usr/bin/env python3
"""layer_share: which layer types a profiled step spends its GPU time on, and how far each sits above its byte floor.

    python3 layer_share.py TRACE.json.gz                       decode and prefill, ms per step by layer type
    python3 layer_share.py TRACE.json.gz --stage decode --cost cost.json
    python3 layer_share.py TRACE.json.gz --families            the kernel families inside each layer type too

TRACE is a torch-profiler trace of the serving engine (`profile-traffic`, or /start_profile and /stop_profile), with
the engine's own step spans (`step[DECODE bs=N ...]`, SGLang 0.5.22). Kernels are named by roofline's kernel registry
(serving-measurement's `roofline`, the same families `roofline step` prints) and grouped by the layer type that runs
them: recurrent layers (chunked scan, recurrence, conv, gating glue), recurrent state upkeep (verify state, commit
scatter), attention, attention glue, MoE experts, MoE routing and combine, dense GEMMs (projections of every layer type,
dense MLP, shared expert, lm_head; cuBLAS names do not say which layer called them), small elementwise kernels,
sampling, speculation bookkeeping, eager or compiled glue. Kernels a draft forward launched are counted apart.

With --cost (the JSON of `layer_cost.py --json --hbm-gbs X`, at the batch and context of the profiled steps) it prints,
for the groups whose bytes the config fixes, the floor (bytes / bandwidth) next to the measured ms and their gap. The
largest gap is where a kernel or layout specialised to this model can pay; a group at its floor pays only by moving
fewer bytes (fusion, sharing a read across rows, a smaller state). GPU time only: host gaps are serving-decode's
`decode_split.py` and serving-runtime's scripts.
"""
import argparse
import collections
import gzip
import importlib.machinery
import importlib.util
import json
import shutil
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUP = {
    "SSM (Mamba2)": "recurrent layers", "GDN prefill (chunk)": "recurrent layers", "GDN recurrent": "recurrent layers",
    "GDN conv": "recurrent layers", "GDN glue (proj/gating/norm)": "recurrent layers",
    "GDN verify state (ReplaySSM)": "recurrent state upkeep", "state commit (scatter)": "recurrent state upkeep",
    "speculative (draft/verify)": "speculation bookkeeping", "KV write / metadata": "attention (KV write, metadata)",
    "attention": "attention", "attention glue (rope/norm)": "attention glue",
    "MoE routing": "MoE routing + combine", "MoE combine / shared gate": "MoE routing + combine", "MoE experts": "MoE experts",
    "FP8 activation quant": "dense GEMMs", "GEMM (FP8)": "dense GEMMs", "GEMM (BF16, cuBLAS)": "dense GEMMs",
    "GEMM (other)": "dense GEMMs", "norm": "norm / activation", "activation": "norm / activation", "sampling": "sampling",
    "communication": "communication", "compiled glue (inductor)": "glue", "torch glue (eager)": "glue",
}
FLOOR = {"attention": ("attention",), "recurrent": ("recurrent layers", "recurrent state upkeep"),
         "moe_experts": ("MoE experts",), "gemm": ("dense GEMMs",)}


def load_roofline():
    path = HERE.parents[1] / "serving-measurement" / "roofline"
    if not path.is_file():
        found = shutil.which("roofline")
        if not found:
            sys.exit("layer_share: needs serving-measurement's roofline (its kernel registry and step spans)")
        path = Path(found).resolve()
    spec = importlib.util.spec_from_loader("roofline_tool", importlib.machinery.SourceFileLoader("roofline_tool", str(path)))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace")
    ap.add_argument("--stage", choices=("decode", "prefill", "both"), default="both")
    ap.add_argument("--cost", help="layer_cost.py --json output for the profiled batch and context")
    ap.add_argument("--families", action="store_true", help="list the kernel families inside each group")
    ap.add_argument("--top", type=int, default=5, help="unknown kernels to name")
    a = ap.parse_args()
    rf = load_roofline()
    opener = gzip.open if a.trace.endswith(".gz") else open
    with opener(a.trace, "rt") as f:
        events = json.load(f)["traceEvents"]
    kernels = sorted((e["ts"], e["dur"], e.get("name", "?")) for e in events if e.get("ph") == "X" and e.get("cat") == "kernel")
    spans = rf.step_spans(events)
    if not spans:
        sys.exit("layer_share: no step[...] spans in the trace (SGLang 0.5.22 writes them; was the profile of the engine?)")
    starts = [s["start"] for s in spans]
    ms = collections.defaultdict(lambda: collections.defaultdict(float))       # stage -> group -> us
    fam = collections.defaultdict(lambda: collections.defaultdict(float))
    unknown = collections.Counter()
    for ts, dur, name in kernels:
        j = rf.owner_of(spans, starts, ts)
        if j is None:
            continue
        s = spans[j]
        stage = s["stage"] if s["target"] else f"{s['stage']} (draft forward)"
        family = rf.family(name)
        group = GROUP.get(family, family)
        if family == rf.UNKNOWN:
            unknown[name[:90]] += dur
        ms[stage][group] += dur
        fam[(stage, group)][family] += dur
    steps = collections.Counter(s["stage"] for s in spans if s["target"])
    bs = {st: statistics.median([s["bs"] for s in spans if s["target"] and s["stage"] == st] or [0]) for st in steps}
    cost = json.load(open(a.cost)) if a.cost else None
    for stage in sorted(ms):
        base = stage.split(" ")[0]
        if a.stage != "both" and base != a.stage:
            continue
        n = max(steps.get(base, 0), 1)
        total = sum(ms[stage].values())
        print(f"\n{stage}: {steps.get(base, 0)} steps, median batch {bs.get(base, 0):g}, GPU kernel time {total / n / 1e3:.2f} ms/step")
        for group, us in sorted(ms[stage].items(), key=lambda kv: -kv[1]):
            print(f"  {group:34} {us / n / 1e3:8.3f} ms  {us / total:6.1%}")
            if a.families:
                for f2, u2 in sorted(fam[(stage, group)].items(), key=lambda kv: -kv[1]):
                    print(f"      {f2:30} {u2 / n / 1e3:8.3f} ms")
        if cost and stage == "decode" and cost.get("hbm_gbs"):
            if cost.get("batch") != bs.get("decode"):
                print(f"  (cost.json is for batch {cost.get('batch')}; the profiled median is {bs.get('decode'):g}: rerun layer_cost.py)")
            print(f"  {'floor by bytes':34} {'floor ms':>8} {'measured':>9} {'gap ms':>8}  x floor")
            for key, groups in FLOOR.items():
                floor = cost["floor_bytes"].get(key, 0) / cost["hbm_gbs"] / 1e6
                meas = sum(ms[stage].get(g, 0.0) for g in groups) / n / 1e3
                if floor or meas:
                    ratio = f"{meas / floor:6.1f}" if floor else "     -"
                    print(f"  {key:34} {floor:8.3f} {meas:9.3f} {meas - floor:8.3f}  {ratio}")
    if unknown:
        print("\nunknown kernels (add a row to roofline's KERNELS rather than guessing):")
        for name, us in unknown.most_common(a.top):
            print(f"  {us / 1e3:9.2f} ms total  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
