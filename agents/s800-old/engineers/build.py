#!/usr/bin/env python3
"""Generate s800's project engineers: ../subagents/<name>-engineer.md = frontmatter + a "Load first" line + the project
page (projects/<name>.md) + an include of s800's contract, ../subagents/_engineer-common.md. The include is expanded when
the pages are installed (agents/_lib/cli/render.py, from install_method.py), so each installed page is complete and the contract has one
copy in the tree. Edit a page or the contract, then run:

    python3 agents/s800-old/engineers/build.py

The project pages are shared with the T800 serving pack (Infini-AI-Lab/T800, packs/serving/projects/); each records
the repository commit it was checked against. The contract is s800's own: this sandbox's paths, its deliverable, its GPU
rules and the build lane. Adding a project: write projects/<name>.md from projects/_TEMPLATE.md, add a line to PROJECTS, add the
repo to bin/prsearch's aliases, rebuild.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENTS = HERE.parent / "subagents"
PAGES = HERE / "projects"
CONTRACT = "_engineer-common.md"
LOAD_FIRST = ("**Load first:** your design's layer skills (the brief names them, e.g. `serving-cache`, `serving-scheduler`, "
              "`serving-specialize`, `serving-kernels`), then `serving-research` before writing code. Load them with your "
              "skill tool, or read `{{cli:skills_dir}}<name>/SKILL.md`.")   # the CLI's skill root (agents/_lib/cli/render.py)

# name: (display name, when the main agent should reach for it)
PROJECTS = {
    "sglang": ("SGLang", "the deployment runs SGLang, or a technique SGLang has (radix cache, HiCache, overlap "
               "scheduling, spec decoding, DP attention, PD disaggregation) may fix the bottleneck"),
    "vllm": ("vLLM", "the deployment runs vLLM, or a vLLM feature (V1 scheduler, torch.compile/CUDA graph modes, "
             "KV connectors, spec decoding, prefix caching) may fix the bottleneck"),
    "trtllm": ("TensorRT-LLM", "the deployment runs TensorRT-LLM, or the fastest NVIDIA kernels (trtllm-gen "
               "attention/MoE/GEMM, allreduce fusions) may fix the bottleneck -- other engines borrow them"),
    "flashinfer": ("FlashInfer", "attention, MLA, sampling, MoE or low-precision GEMM kernels bind, or the engine's "
                   "FlashInfer backend or version may be the lever"),
    "flashattention": ("FlashAttention", "attention kernels bind (prefill or decode), or a FlashAttention version "
                       "(FA3 on Hopper, FA4/CuTe-DSL on Blackwell) may beat the engine's current backend"),
    "deepgemm": ("DeepGEMM", "FP8/FP4 dense or grouped-MoE GEMMs bind, or DeepGEMM JIT/warmup cost or version "
                 "matters (also DeepEP and FlashMLA)"),
    "tokenspeed": ("TokenSpeed", "a faster engine for agentic workloads may beat the current one, or TokenSpeed's "
                   "kernels (MLA on Blackwell, MoE, FP4) or scheduler techniques could be ported"),
    "lmcache": ("LMCache", "the KV working set outgrows GPU memory, prefix reuse is lost to eviction, or KV must "
                "move between instances (CPU/disk/remote tiers, cross-instance sharing, PD transfer)"),
    "dynamo": ("NVIDIA Dynamo", "serving spans more than one engine instance or node: disaggregated prefill/decode "
               "and its P:D ratio, KV-aware routing across replicas, KV offload tiers (KVBM), NIXL transfer, or "
               "SLA-driven autoscaling (planner) may fix the bottleneck"),
    "mirage": ("Mirage", "low-concurrency decode latency is bound by kernel launches and synchronization (megakernel "
               "via MPK), or a hot subgraph could be fused by the superoptimizer"),
}


def main():
    if not (AGENTS / CONTRACT).is_file():
        raise SystemExit(f"no {AGENTS / CONTRACT}")
    for name, (display, when) in PROJECTS.items():
        page = PAGES / f"{name}.md"
        if not page.is_file():
            print(f"skip {name}: no {page.name}")
            continue
        body = page.read_text()
        desc = (f"{display} engineer. Proposes optimizations from {display} -- its merged and open PRs, features, "
                f"flags and kernels -- for a MEASURED bottleneck, and integrates one (backport a PR as a patch, "
                f"enable a feature, swap a kernel) with a correctness check and a revert. Use when {when}. "
                f"Brief it with MODE (propose|integrate), the bottleneck and its evidence, installed versions, and "
                f"any GPU grant.")
        out = AGENTS / f"{name}-engineer.md"
        out.write_text(f"---\nname: {name}-engineer\ndescription: {json.dumps(desc)}\nmodel: inherit\n---\n\n"
                       f"You are the {display} engineer on a serving engagement.\n\n{LOAD_FIRST}\n\n"
                       f"{body.strip()}\n\n{{{{include: {CONTRACT}}}}}\n")
        print(f"wrote {out.relative_to(HERE.parent)} ({len(out.read_text().splitlines())} lines)")


if __name__ == "__main__":
    main()
