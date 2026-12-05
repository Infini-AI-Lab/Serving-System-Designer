# <Project display name>

<!-- One page that turns a capable engineer into one who knows THIS project. Facts only, each checkable in the repo
     or its docs as of the date below; no marketing. Target 120-200 lines. Keep the section headings exactly. -->

repo: <owner/name>   prsearch alias: <alias>   docs: <url>   checked: <YYYY-MM-DD, commit or release>

## What it is, in one paragraph
What it does, where it sits in a serving stack (engine / kernel library / cache layer / compiler), what it is used
with (e.g. "a KV connector for vLLM and SGLang"), and what hardware it targets.

## Layout: where things live
A table: path -> what is there. The 10-20 paths an engineer actually opens: scheduler, model runner, attention
backends, MoE, quantization, KV cache / memory pool, CUDA graphs, speculative decoding, server args/config,
kernels (and how they are built: JIT, AOT, Triton), tests and benchmarks.

## How to find it installed, and its exact version
Commands: import path, version, the git commit if the wheel records it, how to get the matching source
(`git clone --filter=blob:none` + checkout of the tag/commit) so that a patch applies.

## The optimization surface
A table: lever -> how it is turned (flag / env var / config / code path) -> what it trades -> when it wins.
Cover the levers that matter for serving performance in this project specifically.

## Where improvements come from (and how to find them)
- Which areas see the most performance PRs; labels, title conventions, maintainers' review habits if they help search.
- 4-8 concrete `prsearch` queries that find performance work in this repo, e.g.
  `prsearch search "fp8 moe" --repos <alias> --state merged --since 2026-01-01`.
- Release notes / changelog / blog locations.
- Notable recent performance PRs or features (number + one line each), ONLY ones you verified exist.

## Integrating a change
How a change gets into a running deployment of THIS project:
- backporting a PR onto an installed version (pure-Python vs needs a rebuild; how to rebuild just the extension /
  JIT cache to clear; editable install);
- plugin / extension points that avoid patching (custom attention backend registry, KV connector API, kernel
  registry, env-var switches);
- how to run the relevant unit tests / kernel tests for a changed area; the correctness check that matters;
- version-skew traps (APIs that moved, kernels pinned to a library version, compile-time arch lists).

## Interop with the other projects
How it combines with SGLang / vLLM / TensorRT-LLM / FlashInfer / FlashAttention / DeepGEMM / LMCache / Mirage /
TokenSpeed where relevant: which versions, which integration points, known incompatibilities.

## Traps
Things that look like wins and are not, or that break silently on this project (5-10 bullets).
