---
name: serving-specialize
description: "Load at the start and before any design above config: where specializing to this model, GPU and traffic pays, as patterns with the measurement that shows each applies (verify state, resumable state, memory split, host tier, prefill, decode-step overheads, draft break-even, session scheduling, admission by free memory; what was flat), the engine's code paths, speculation on hybrids."
---

# Specialize: what this model, this GPU and this traffic allow

cost: about 3.2k tokens to read; each pattern names the measurement that shows it applies, most from the last run's map.
skip when: you have read it in this engagement and the design you are choosing is config tuning.

Config tuning pays first, the load and the memory split most of all, and then levels off; what earned more after that
came from changes only this model, GPU and traffic allow. Examples are from earlier engagements on other tasks: a reason to look, never a number to expect. A
row becomes a design in `explore` once a measurement shows it applies.

## Find the specifics first

- **Model:** config and model file: layer types, heads, per-sequence state and its dtype, the draft head, each part's
  precision (architectures.md has the arithmetic); `explore property ... --of model`.
- **GPU:** `machine`, `roofline`. Decode is usually weight-bandwidth bound: aim at what is not at a ceiling. Prefill is
  compute bound: compare its tensor activity in `roofline run` with the dense rate.
- **Traffic:** `/traffic/<name>/` and `workload.py <RESULT_DIR>`: chains, forks, idle gaps, sizes, what is billed.
- **What binds:** the boot log's pools (state slots, KV tokens, verify scratch), the money map, `roofline run` by phase,
  a profile of both stages.

## Patterns that paid

| # | pattern | applies when | the move | keep it exact | example (an earlier engagement) |
|---|---|---|---|---|---|
| 1 | **Free per-draft-token state** | a hybrid keeps a state copy per draft token; verify scratch rivals the KV pool | replay verify from the accepted prefix (`--enable-linear-replayssm-spec`); lossless verify is a backport of #42388, not in 0.5.22; a fold patch where stock refuses the model | greedy bitwise equal to the snapshot path, 16 prompts (`parity-check`); a lazy variant keeps the verify inputs and rebuilds the state only on a rejection (jitengine, Apple silicon) | e.g. KV pool about 1.8x, state slots about 1.75x, decode +14-25% at small batch |
| 2 | **State where the traffic resumes** | a linear-attention/SSM prefix hits only if a state was kept at its end; hit rate falls with load while KV survives (`cache.*`) | a state at each prefill's end (also requests that end there, e.g. warm-ups) and at forks; the finish state kept in a probationary segment, promoted on a hit, so a client that echoes the answer still hits (`echo-check`) | live sessions resend the model's own answer | e.g. fork re-prefill 12-16x smaller, hit rate up about 20 points. `--mamba-track-interval`, `--mamba-max-states-per-path`, `--mamba-radix-cache-strategy` |
| 3 | **Memory split by arithmetic** | the stock ratio starves one pool (boot log) | slots and running cap from slots per request x target load, the rest to KV; room for lazy kernels; a longest-prompt prefill first | "avail mem" after graph capture | e.g. KV pool about 1.8x; high static fractions with large chunks ran out of memory mid-run in four engagements |
| 4 | **Host tier that demotes** | working set exceeds device memory (`map.thrash`) | size it from `/sys/fs/cgroup/memory.max`; demote on eviction (`write_back`) rather than mirror every write; a fixed state share, the rest to KV; coalesce per-token host copies when `py-spy` shows the scheduler submitting them | full-length windows | e.g. `write_back` +7% where `write_through` lost 5%; coalesced copies took the scheduler thread's share in the copy path from 25% to near zero. serving-hicache |
| 5 | **Prefill attention** | attention far below the dense rate | the fastest stock backend for this KV dtype and head dim (stock is accepted as shipped), or dequantize KV pages to the activation dtype for a dense varlen kernel | greedy parity | e.g. +38-64% in five engagements. `--prefill-attention-backend` |
| 6 | **Prefill only what is read back** | the prefill profile shows a draft head or per-row work only the last row uses | K/V for every row; attention, MoE, norm, logits for each request's last row | K/V bitwise equal per chunk; last-row argmax, accept length equal | e.g. draft prefill 2-3x faster on a long prompt |
| 7 | **Decode-step overheads** | scheduler thread at 100% (`thread.*`); verify attention far from HBM bandwidth | `py-spy dump`; remove host syncs in the speculative path; a verify kernel for the draft width and KV dtype | greedy parity, batch 1 and full | e.g. a host sync was 27% of the scheduler thread; a verify kernel +11% decode |
| 8 | **Drafts that fit the step** | step time T(g) and tokens per step at the served batch; row 1 first | depth g pays while E(g+1)/E(g) > T(g+1)/T(g), E(g) = (1-a^(g+1))/(1-a) at acceptance a (draft cost c per target step: g* ~ ln c / ln a - 1); a hot-token map from the model's own outputs, rows a multiple of 64 | judge E/T at the served batch, never accept length alone (it counts the bonus token and rises with depth whatever the cost); a map fitted to the replay is overfit | e.g. past the optimum the step grew about 1.5x; a map +7.9% decode, one row short of a multiple of 64 ran 4x slower. `--speculative-token-map`; serving-speculative-decoding |
| 9 | **Scheduling sessions** | warm requests wait behind cold prefills (`map.warm_wait`) | shortest-prefill-first with aging, an express lane for small extends, warm before cold, eviction headroom; park a long prefill between chunks so the lane's large requests do not carry the whole delay; never refuse cold work | tests on a server that just served traffic; the slow share of large requests, not only p90 | e.g. TTFT p90 about 30% lower; parking cut p90 by seconds at flat income; refusing cold work lost most income. `calc_priority`; #41690; serving-scheduler |
| 10 | **Admission by free memory** | a fixed running cap binds while slots are free, or `log.retractions` / an allocation failure near full token use | a running limit from free KV tokens and state slots at each step, and a prefill guard that defers a chunk the pool cannot hold instead of failing the batch | no request refused or dropped; the tests after a full-length run | e.g. one engagement's stock server failed hundreds of requests on an allocation error at full use; the guarded one held |

| flat or worse before: re-check first | why |
|---|---|
| tuned MoE configs | flat where decode MoE was at 92-97% of HBM; a gain where prefill binds |
| page size 16 or 64 | flashinfer `plan()` took 63% of the scheduler thread |
| Triton draft backend; FA4 on SM90; torch.compile | -34 to -40%; 10x slower; -5.5% and a 29 min boot |
| `--enable-mixed-chunk` | outputs become batch-dependent; `merge_batch` drops the mamba track fields |
| split-K over cuBLAS, L2 weight prefetch | flat |

A batching or tiling change is safe only once greedy outputs match between batch 1 and a full batch and the tests pass
on a server that has just served traffic. **Never tried properly:** a draft KV bounded to the draft's window; cascade verify
over the shared prefix; GDN decode backends head to head;
state saved inside decode (deepinfer.md).

**Specific, not overfit.** Specific is built on what real traffic of this kind has, for real users of this model: this
model's state layout, head dimension and precision; this GPU's bandwidth, SM count and host link; how agentic sessions
extend, fork and return. Overfit is built on an artifact of the replay, a seed or a test: a state policy that works only
because the replay never feeds the model's own output back, a token map fitted to the replay's prompts, a constant tuned
to one seed. The reviewer treats the second as special-casing the benchmark; `echo-check` (serving-measurement) shows a cache or state policy that only holds while answers are never sent back. Ask of each design: would it still be right
for live users of this model running these kinds of sessions?

## Where the code is

Search the field's code first and after each failure (serving-research). Pinned engine, `/ref/sglang/python/sglang/srt/`:

| part | files |
|---|---|
| linear attention | `layers/attention/hybrid_linear_attn_backend.py`, `linear/`, `mamba/`; boot log `GDN kernel dispatcher:` |
| recurrent state, its cache | `mem_cache/memory_pool.py`, `mamba_checkpoint_pool.py`, `hybrid_cache/`, `unified_*`; `configs/mamba_utils.py` |
| host tier | `mem_cache/memory_pool_host.py`, `hicache_*` |
| speculative | `speculative/eagle_worker_v2.py`, `dflash_worker_v2.py`, `ragged_verify.py`, `adaptive_spec_params.py` |
| MLA / sparse attention | `models/deepseek_v4*.py`, `layers/attention/dsa*`, `flashmla_backend.py` |
| prefill attention | `layers/attention/flashattention_backend.py`, `flashinfer_backend.py` |

## Changing the engine

The engine is written for any model, traffic and hardware; you have one of each and one SLO. Wherever it decides
something, ask what it does not know that you do: caps sized for the unknown, per-step decisions you could settle once,
machinery for unused features, shape-agnostic kernels, margins against worst cases your traffic never produces. Designs,
small to large: config (a stock engine tests no cache, scheduler or speculative design), patch a path, replace a
component, your own server; above config, only a traffic run of a changed engine tests it. Find the line that decides,
read what it protects against, change it, measure; capture it per CLAUDE.md ("Editing the engine"). What won were
decisions a general system would not make: a penalty tensor broadcast instead of materialized, an MoE config for the
exact GPU, the hybrid state sized per request.

**Bespoke is not fragile.** The behaviour gates use other shapes (longer contexts, other bursts): specialize the fast
path, keep the general path correct. Anything deleted because "this traffic never does that" is a bet: record it in
`explore`, check it against the tests, say it in `REPORT.md`.

## Speculative decoding on hybrid models

The draft is in the launch: an MTP/NEXTN head (`--speculative-algorithm EAGLE` or `NEXTN`) or a block draft (DFLASH, DSPARK).

- **State per draft token:** a request needs `S + D` state slots; with a block draft that, not FLOPs, likely caps concurrency (#46185).
- **ReplaySSM** (row 1): D = 0, fp32 state, topk 1. In 0.5.22 its block-draft (ragged) verify is KDA-only; GDN's is open PR
  #46185, a backport. Its author saw greedy output match the snapshot path on only 4 of 16 requests: compare first.
- **Block verification** (`--speculative-use-block-verification`): longest accepted prefix; EAGLE/NEXTN topk 1 (turns
  rejection sampling on) or sampled DFLASH/DSPARK; greedy unchanged.
- **Confidence-gated verify:** DSPARK has it stock (`--speculative-dspark-sps-table-path`); elsewhere gate the verify
  width in `ragged_verify.py`, measured at your batch.
- **Dynamic depth for block drafts** (vLLM #57053, #60945): the stock adaptive ladder covers EAGLE/EAGLE3/NEXTN only.

## Other structures

[architectures.md](architectures.md) (linear attention, Mamba2, MLA, DSA/NSA, windows, draft heads, mHC, Engram; state
and KV arithmetic), [moe.md](moe.md) (MoE on one GPU), [deepinfer.md](deepinfer.md) (DeepInfer's ideas that port as
patches). A checkpoint's FP8 linears with MXFP4 experts are the task's precision: lower nothing below them. **Never
port** FP4 compressed KV, FP4 indexer K/Q, YoCo prefill truncation, a forced sampler top-k, an FP8 draft KV.

## Your traffic

Read the generator and `workload.py` before designing. Earlier engagements' agentic replays: sessions are chains (a
request keeps about 99% of its stream's previous prompt), forks start subagents, lanes are closed-loop with think gaps,
income is mostly prompt tokens, and a lane's working set is skewed (p90 about twice the mean). **Commit a load only after
the heaviest dev session has held it for a full window**, and size device plus host for load x p90 working set. Short
windows overstate income.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: `--enable-linear-replayssm-spec` (topk 1; ragged verify KDA-only, attention_hook.py), no lossless-verify flag, the `--mamba-*` flags, `--prefill-attention-backend`, `--enable-mixed-chunk`, `--speculative-token-map`, `--speculative-use-block-verification`, `--speculative-dspark-sps-table-path`, `adaptive_spec_params.py`, `calc_priority`, the dispatcher log line, the code-table paths.
