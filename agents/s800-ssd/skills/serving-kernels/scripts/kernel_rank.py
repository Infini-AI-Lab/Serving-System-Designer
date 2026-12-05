#!/usr/bin/env python3
"""kernel_rank: rank kernel families by GPU time from a profile export, and name the catalog entries that act on each.

    kernel_rank.py TRACE.json.gz [--stage decode|prefill|all] [--steps N] [--top 12]
    kernel_rank.py kern_sum.csv --steps N          an nsys `cuda_gpu_kern_sum` CSV, or any CSV with name,total_us[,calls]
    kernel_rank.py BASE.json.gz --against NEW.json.gz --stage decode     per-family ms/step, before and after a change
    ... --json                                     the same as data

Inputs: a torch profiler trace (what `profile-traffic` writes and `roofline step` reads), or a kernel summary exported
from Nsight Systems: `nsys stats --report cuda_gpu_kern_sum --format csv --output kern report.nsys-rep`.
Kernels are named by the same registry `roofline step` uses (serving-measurement/roofline, KERNELS), so the families
and their codebook ids (kernel.attention, kernel.moe_experts, ...) agree with every other tool. With a torch trace,
`--stage` keeps only kernels that start inside SGLang's step[...] spans of that stage, so decode and prefill are
priced apart; the step count comes from those spans. With a CSV there are no spans: give --steps.

Each family row prints its Amdahl ceiling: the step share it holds is the most any change to that family can return
(a family at 12% of the step made 2x faster returns 6%). The last block lists, per top family, the technique entries
(any skill) whose signals name it: read their `measure` line before building anything.
"""
import argparse
import collections
import csv
import gzip
import importlib.machinery
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

SKILLS = Path(__file__).resolve().parents[2]          # skills/<skill>/scripts/this -> skills/


def load_tool(rel):
    """A sibling skill's tool (a python file without .py) as a module, or None when it is not installed here."""
    for base in (SKILLS, SKILLS.parent / "adapter" / "skills"):
        path = base / rel
        if path.is_file():
            loader = importlib.machinery.SourceFileLoader(path.name.replace("-", "_"), str(path))
            spec = importlib.util.spec_from_loader(loader.name, loader)
            mod = importlib.util.module_from_spec(spec)
            loader.exec_module(mod)
            return mod
    return None


ROOFLINE = load_tool("serving-measurement/roofline")
TECHNIQUES = load_tool("serving-research/techniques")


def family_of(name):
    if ROOFLINE:
        return ROOFLINE.kernel_entry(name)[0]
    return "unknown"


def signal_ids():
    if ROOFLINE:
        found = ROOFLINE.family_signals()
        if found:
            return found
    return {}


def read_trace(path, stage):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    kernels = [(e["ts"], e["ts"] + e.get("dur", 0), e.get("name", "?")) for e in events
               if e.get("ph") == "X" and e.get("cat") == "kernel"]
    spans = ROOFLINE.step_spans(events) if ROOFLINE else []
    if stage != "all" and spans:
        keep = [s for s in spans if s["stage"] == stage]
        starts = [s["start"] for s in keep]
        kernels = [k for k in kernels if ROOFLINE.owner_of(keep, starts, k[0]) is not None]
        steps = len([s for s in keep if s["target"]])
    else:
        steps = len([s for s in spans if s["target"]]) or None
    rows = collections.defaultdict(lambda: [0.0, 0])
    for start, end, name in kernels:
        rows[name][0] += end - start                     # us
        rows[name][1] += 1
    return rows, steps


def read_csv(path):
    """nsys cuda_gpu_kern_sum (Total Time (ns), Instances, Name) or a plain name,total_us[,calls] file."""
    rows = collections.defaultdict(lambda: [0.0, 0])
    with open(path, newline="") as f:
        lines = [line for line in f if line.strip() and not line.startswith(("#", "Processing", "Generating"))]
    reader = csv.DictReader(lines)
    for r in reader:
        keys = {k.strip().lower(): v for k, v in r.items() if k}
        name = keys.get("name") or keys.get("kernel") or "?"
        if "total time (ns)" in keys:
            total = float(keys["total time (ns)"].replace(",", "")) / 1e3
        elif "total_us" in keys:
            total = float(keys["total_us"])
        else:
            sys.exit(f"{path}: no 'Total Time (ns)' or 'total_us' column in {list(keys)}")
        calls = keys.get("instances") or keys.get("calls") or "0"
        rows[name][0] += total
        rows[name][1] += int(float(calls.replace(",", "")))
    return rows, None


def load(path, stage):
    if str(path).endswith((".json", ".json.gz", ".gz")):
        if not ROOFLINE:
            sys.exit("roofline (serving-measurement) is not installed beside this skill: the registry lives there")
        return read_trace(path, stage)
    return read_csv(path)


def families(rows, steps):
    ids = signal_ids()
    fam = collections.defaultdict(lambda: {"us": 0.0, "calls": 0, "kernels": collections.Counter()})
    for name, (us, calls) in rows.items():
        f = fam[family_of(name)]
        f["us"] += us
        f["calls"] += calls
        f["kernels"][name] += us
    total = sum(f["us"] for f in fam.values()) or 1.0
    out = []
    for name, f in sorted(fam.items(), key=lambda kv: -kv[1]["us"]):
        per = steps or 1
        out.append({"family": name, "signal": ids.get(name, ""), "ms_per_step": f["us"] / per / 1e3,
                    "share": f["us"] / total, "calls_per_step": f["calls"] / per,
                    "us_per_call": f["us"] / max(f["calls"], 1),
                    "top_kernels": [k for k, _ in f["kernels"].most_common(3)]})
    return out, total


def entries_for(signal):
    if not (TECHNIQUES and signal):
        return []
    return [f"{e['name']} [{e['skill']}]" for e in TECHNIQUES.load() if signal in e["signals"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--against", help="a second profile of the changed engine: per-family delta")
    ap.add_argument("--stage", default="decode", choices=("decode", "prefill", "all"))
    ap.add_argument("--steps", type=int, help="steps the profile covers (required for a CSV)")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows, steps = load(a.profile, a.stage)
    steps = a.steps or steps
    fams, total = families(rows, steps)
    other = None
    if a.against:
        rows2, steps2 = load(a.against, a.stage)
        other = {f["family"]: f for f in families(rows2, a.steps or steps2)[0]}
    if a.json:
        print(json.dumps({"steps": steps, "stage": a.stage, "families": fams,
                          "against": list(other.values()) if other else None}))
        return
    unit = "ms/step" if steps else "ms total"
    print(f"{a.profile}: stage {a.stage}, {steps or '?'} steps, kernel time {total / (steps or 1) / 1e3:.2f} {unit}"
          + ("" if steps else "  (no step count: pass --steps for per-step numbers)"))
    head = f"{unit:>9}{'share':>7}{'calls':>7}{'us/call':>9}  {'family':<28}{'signal':<24}"
    print(head + ("  after   delta" if other else ""))
    for f in fams[:a.top]:
        line = (f"{f['ms_per_step']:>9.3f}{f['share']:>7.1%}{f['calls_per_step']:>7.0f}{f['us_per_call']:>9.1f}  "
                f"{f['family'][:27]:<28}{f['signal'][:23]:<24}")
        if other:
            g = other.get(f["family"])
            after = g["ms_per_step"] if g else 0.0
            line += f"{after:>7.3f}{after - f['ms_per_step']:>+8.3f}"
        print(line)
    small = sum(f["calls_per_step"] for f in fams if f["us_per_call"] < 20)
    print(f"\nFamilies averaging under 20 us a call: {small:.0f} launches/{'step' if steps else 'profile'} "
          "(step.small_kernels: launch-bound work, serving-fusion's lever more than a faster kernel).")
    print("Amdahl ceiling: a family's share is the most a change to it can return; x faster returns share x (1 - 1/x). "
          "Shares are of kernel time; the step's wall time also holds gaps (`roofline step` prints GPU busy).")
    unknown = next((f for f in fams if f["family"] == "unknown"), None)
    if unknown:
        print(f"Unknown kernels hold {unknown['share']:.1%}: {', '.join(k[:60] for k in unknown['top_kernels'])} "
              "(add a row to roofline's KERNELS rather than leaving them unnamed).")
    print("\nCatalog entries by family (read each `measure` line: `techniques show NAME`):")
    for f in fams[:min(a.top, 6)]:
        names = entries_for(f["signal"])
        print(f"  {f['family']} ({f['signal'] or 'no signal'}, {f['share']:.0%}): "
              + ("; ".join(names[:6]) if names else "no catalog entry"))
        print(f"    top kernels: {', '.join(k[:70] for k in f['top_kernels'])}")


if __name__ == "__main__":
    main()
