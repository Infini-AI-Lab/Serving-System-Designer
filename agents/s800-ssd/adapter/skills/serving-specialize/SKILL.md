---
name: serving-specialize
description: "Load at the start and before any design above config, and when the profile's largest loss sits in a part a general engine treats generically: recurrent state (log.state_pool, log.state_per_request, kernel.gdn_verify_state), MoE expert reads (kernel.moe_experts), a draft head's prefill (step.draft, map.cold_prefill), weights that crowd the KV pool such as a vision tower or lookup tables (log.kv_pool, cache.capacity_loss), MLA extends (map.uncached_tokens), looped (weight-shared) depth and attention residuals (step.small_kernels, log.kv_pool), padded shapes (log.graph_share), generic host paths (thread.scheduler). Per-layer-type cost from config.json, which layer type sits furthest above its floor in a profile, the patterns and the reading that shows each applies, what to re-check before building, the engine's code paths."
---

# Specialize: what this model, this GPU and this traffic allow

Reference cards for specializations the field has worked out are in `techniques.md` beside this page: `techniques
--skill serving-specialize` lists them, `techniques --signal <id>` finds the cards of every skill that move a measured
loss. A specialization comes first from this model's own structure and code, this GPU and this traffic; one no card
holds is as valid, and the cards are looked up when a measurement matches one.

cost: about 4.4k tokens to read; the three scripts read a config, a trace or a recorder dump in seconds, no GPU.
skip when: you have read it in this engagement and the design you are choosing is config tuning or a layer another
skill owns end to end (a cache policy, a scheduler order, one kernel).

Config tuning pays first and then levels off; what earns more after it are changes only this model, GPU and traffic
allow. Examples from earlier engagements on other tasks are in the records (`explore examples --layer architecture`,
`explore examples --signal ID`): a reason to look, never a number to expect. A row becomes a design in `explore` once a
measurement shows it applies: where the outer loop designs (the always-on page says), through its offer (`explore take
C<k>`, or `explore ask` naming the row and the loss); elsewhere `explore take "NAME"` or `explore add`.

## What specializing changes, and how it reaches the reward

The engine is written for any model, traffic and GPU. Wherever it decides something, it sizes for the unknown: caps
for the worst case, a state copy per draft token, a kernel table for every batch, the whole checkpoint resident,
per-step dispatch it could settle once. Each such hedge costs one of three things, and each reaches income one way:

- **bytes per decode step** (weights read once per step, the experts the rows touch, KV at the context, recurrent
  state read and written): decode is bandwidth-bound, so step time is about bytes / sustained bandwidth, and
  per-token latency and throughput at load both follow it;
- **memory** (state slots, scratch, weights that serve nothing): it decides how many requests run and how much prefix
  stays cached; a hit skips prefill, which is TTFT and GPU time;
- **work nobody reads** (a draft layer's attention over rows whose output is discarded, an MLA prefix expanded for a
  short extend, host paths for features the traffic never sends): prefill time (TTFT) or host time the GPU waits on.

Specializing removes a hedge whose case cannot occur here, and keeps the general path correct for the cases the
behaviour tests do send.

## Find the specifics first: three scripts

```bash
S=skills/serving-specialize/scripts
python3 $S/layer_cost.py $MODEL_PATH/config.json --batch B --draft D --context C --hbm-gbs X   # per part: bytes, FLOPs, floor
python3 $S/layer_cost.py $MODEL_PATH/config.json --weights $MODEL_PATH                       # real bytes by component
python3 $S/layer_cost.py ... --json > cost.json
python3 $S/layer_share.py TRACE.json.gz --cost cost.json [--families]                         # measured ms per layer type vs floor
python3 $S/expert_skew.py DUMP.pt --config $MODEL_PATH/config.json                            # MoE union and hot set
```

- **Model.** `layer_cost.py` reads the structure (attention kinds, recurrent layers, dense or MoE feed-forward, shared
  experts, an MTP head, a vision tower, looped weight-shared depth, attention residuals) and prints each part's weights, KV or state bytes per step, share, floor in
  ms and FLOPs. With `--weights` it sums the safetensors headers, so quantised parts, the vision tower and MTP layers
  appear at their real size. The `explore property ... --of model` record cites it.
- **GPU.** `machine` and `roofline` give sustained bandwidth, the dense rate and the host link; the ridge (dense rate
  / bandwidth) says whether a step at T rows is bandwidth-bound (`layer_cost.py` prints FLOP per byte).
- **Traffic.** `/traffic/<name>/` and `workload.py`: lanes, chains, forks, extend and prefix lengths, sampling params
  and modalities actually sent.
- **What binds.** The boot log's pools, the money map (`explore map`), `roofline run` by phase, and a profile of both
  stages read by `layer_share.py`: the layer type with the largest gap above its floor is where a specialization can
  pay; a type at its floor pays only by moving fewer bytes.

## Decision table: measured signal to technique

| what the run shows | it means | card |
|---|---|---|
| boot log: running cap set by the state cache; log.state_per_request = 1 + D or more; log.state_pool near 1 with KV free | snapshot verify scratch eats state slots | "Verify without a state copy per draft token" |
| kernel.gdn_verify_state or state writes a visible share of decode (layer_share.py: recurrent far above floor) | the step writes D states per request | same card; the kernels: serving-kernels "Linear-attention recurrence kernels" |
| hybrid: hits lost with KV resident, cache.other_loss | no state where the next turn resumes | serving-cache "State checkpoints where the next request diverges" |
| prefill trace: `prefill (draft forward)` a visible share on long uncached prompts | the draft layer runs on rows nobody reads | "Prefill only the rows a draft head reads back" |
| `vision_config` in config, traffic text-only, log.kv_pool or cache.capacity_loss binding | weights that serve nothing | "Language-model-only load" |
| an untied embedding or n-gram tables of many GB, pool binding | gather-only weights resident | "Lookup-only tables in mapped host memory" |
| kernel.moe_experts at its byte floor, decode-bound | only fewer expert bytes per token help | "Rows per step and draft depth priced by the measured expert union"; "Shared expert as one more routed expert" |
| kernel.moe_experts far above its floor; "Using default MoE kernel config" | the tile table, not the bytes | serving-kernels "Tuned fused-MoE kernel configuration"; "One shape ladder" |
| checkpoint larger than device memory less the KV the load needs | placement | "Hot experts in device memory" |
| MLA: map.uncached_tokens high with long prefixes and short extends | the prefix expanded for a short extend | "MLA prefix path chosen by the extend's shape" |
| window or compressed layers, one pool sized as full | KV wasted per layer type | "Pools per layer type" |
| `loop_num` / `num_loops` in config; later loops windowed (`loop_window_size`); the boot log's KV above `layer_cost.py`'s per-loop KV; pool binding | full-length slots for loops that read only a window | "Window-sized KV for a loop's local layers"; architectures.md section 7 |
| a looped model, decode at its byte floor | weights read once per loop: fewer bytes per row only through more rows per step | the load, priced from the step floor and the pool (architectures.md section 7) |
| `attn_res_block_size` in config; score, combine, norm and copy kernels around every layer; many small kernels | the depth mix runs as separate passes | "One pass for the depth mix of attention residuals"; architectures.md section 8 |
| log.graph_share below 1, batches between captured sizes, padded rows | shapes not the traffic's | "One shape ladder for graphs, kernel tables and plans" |
| thread.scheduler near a core, step.busy below 1, sampling or glue kernels visible | generic host paths | "Removing generality the traffic does not use"; serving-runtime |

## Worked arithmetic: pricing a specialization from a profile

Symbols from the scripts, not from this page. A decode step at B requests, D draft steps (`V = D + 1` verify tokens,
i.e. `--speculative-num-draft-tokens`), SSM state `s_ssm` per request, sustained bandwidth W, measured step S, decode
share of request time m (`explore map`):

```
snapshot verify scratch      = (max_mamba_cache_size + 1) x V x s_ssm -> slots or KV tokens (intermediate_conv_window_cache stays)
snapshot writes per step     = B x V x s_ssm / W                       -> share of S it removes
a layer type's gap           = measured ms (layer_share) - floor ms (layer_cost)
most a change to it can give = m x gap / S                             (and only the part of the gap the change removes)
memory freed                 -> tokens = bytes / KV per token          -> hits: serving-cache's reuse_distance.py at the new pool
```

e.g. (an illustration from a synthetic config, not a measurement): a hybrid MoE with `s_ssm` = 60 MiB, B = 16, D = 3
(V = 4 verify tokens), `max_mamba_cache_size` = 128, W = 4 TB/s. Scratch: 129 x 4 x 60 MiB = 30.2 GiB, about 1.5M KV
tokens at 20 KiB per token. Writes: 16 x 4 x 60 MiB = 4.0 GB per step, 1.0 ms of a 20 ms step, 5.0%. If `layer_share.py` puts the recurrent layers at
3.3 ms against a 0.5 ms floor, that 2.8 ms gap is 14% of the step: with m = 0.6 the recurrence can give at most 8%
of request time, before the verify card's memory. Price every specialization this way and build the largest first.

## Patterns, and what to re-check first

Each pattern with the reading that shows it applies; the owning skill in the last column. What earlier engagements
measured for each is in the records (`explore examples --signal ID` with the reading's signal, or `--layer L`).

| pattern | applies when | the move | owner |
|---|---|---|---|
| free per-draft state | snapshot scratch rivals the KV pool | ReplaySSM spec or a fold patch | here |
| state where traffic resumes | KV hits, state misses (`cache.*`) | a state at each prefill end and fork; a probation segment for answers | serving-cache |
| memory split by arithmetic | one pool starved (boot log) | slots from slots per request x load, rest to KV | serving-cache |
| host tier that demotes | working set over device memory | `write_back`, a fixed state share, coalesced copies | serving-cache |
| prefill attention | attention far below the dense rate | the fastest stock backend for this KV dtype and head dim | serving-kernels |
| prefill only what is read back | a draft layer or per-row work only the last row uses | KV-only pass, last row full | here |
| decode-step overheads | scheduler thread at a core | remove host syncs; a verify kernel for the draft width | serving-fusion |
| drafts that fit the step | E/T at the served batch | depth by E(g+1)/E(g) > T(g+1)/T(g); a hot-token map, rows a multiple of 64 | serving-speculative-decoding |
| session scheduling, admission by free memory | warm requests wait; allocation failures near full | warm before cold, no refusal; a prefill guard | serving-scheduler |

| re-check first | the reading that decides it |
|---|---|
| tuned MoE tables | `layer_share.py` or `roofline`: decode MoE near its byte floor (kernel.moe_experts) leaves a table nothing to gain there; they gain where prefill binds |
| page size 16 or 64 | the scheduler thread's share in flashinfer `plan()` (`py-spy dump`, thread.scheduler) at that page size |
| a Triton draft backend; FA4 on SM90; torch.compile | a paired run against the stock choice, with the boot time for torch.compile |
| `--enable-mixed-chunk` | parity at batch 1 and at a full batch: `merge_batch` drops the hybrid state's tracking fields (the records' failures.md W1) |
| split-K over cuBLAS, L2 weight prefetch | the GEMM's time against its byte floor at the served shapes before building |

## State of the art

- **Production engines.** SGLang: a unified radix cache whose components validate per layer type (full, window,
  recurrent), ReplaySSM spec verify, per-model hooks that refuse unsupported combinations (`arg_groups/*_hook.py`),
  `--language-model-only`, shared-expert fusion in the MoE block. vLLM: one KV manager per layer type behind a hybrid
  coordinator (its hybrid KV cache manager design page), `use_replayssm` for Mamba2 decode (vllm/config/cache.py),
  `--language-model-only`. TensorRT-LLM pads a batch to the nearest captured graph size (its architecture overview):
  the general form of the shape ladder.
- **Engines for one model.** DeepInfer (deepinfer.md): state persisted on a fixed grain, rollback by ring index, a
  verify width from a measured step curve and draft confidence, the draft's keys written inside the target's graph;
  SM100 and Ascend only. Megakernels compiled for one model (Hazy Research's batch-1 megakernel; serving-fusion) are
  the far end of shape specialization.
- **Papers.** ReplaySSM (rollback and verify from inputs, not states); Marconi (prefix caching for hybrids that
  weighs states against KV); Jenga (memory for layers of different sizes); MoESD (speculation pays on MoE at moderate
  batch, once experts are shared); MoE-Infinity, Fiddler and MoE-Lightning (expert placement and CPU experts when
  weights do not fit); FlashInfer (JIT kernels specialised to head dims and masks).

## Verify a specialization

- **Parity before speed.** `parity-check` (serving-measurement): greedy outputs token-identical against the parent at
  batch 1 and at a full batch, on long generations (recurrent state drifts late), and accept length equal for a
  speculative change. A KV-only or split pass: K/V bitwise equal per chunk.
- **The tests on a loaded server.** Behaviour tests after a traffic run, not on an idle server (the records' failures.md W1):
  they send other shapes (logprobs, sampling parameters, images, long contexts). A fast path taken on a check keeps the
  general path; a refusal must be clean.
- **It ran.** The boot log names what was chosen (`GDN kernel dispatcher:`, the pool lines, captured sizes); a patch
  prints `ARMED:` on the live server before a run counts.
- **Precision.** No state below the checkpoint's dtype, no quantised projections, experts or tables (what
  `precision-check` reads and does not: your always-on page).

## Failure modes

- A specialization priced on uniform routing or a synthetic shape, not the traffic's: measure the union, the ladder,
  the extend lengths first.
- Freed memory that the stock split gives back to the wrong pool: re-derive the split after the change (serving-cache).
- A deletion that the tests exercise ("this traffic never does that"): it is a bet; record it in `explore`, check it
  against the tests, say it in `REPORT.md`.
- A gain at small batch that turns into a loss at the served batch (single-request numbers mixed, -6% to +2%, in
  #46185's own report): measure at the load (c=N) you ship.
- A backport from upstream main that leans on code the pinned engine lacks: build it on `/ref/sglang`, diff the guards.

**Specific, not overfit.** Specific is built on what real traffic of this kind has for real users of this model: its
state layout, head dimension and precision; this GPU's bandwidth, SM count and host link; how agentic sessions extend,
fork and return. Overfit is built on an artifact of the replay, a seed or a test: a token map or hot-expert set fitted
to the scored prompts, a state policy that holds only because answers are never sent back (`echo-check`), a ladder or
constant tuned to one seed. Ask of each design: would it still be right for live users of this model?

## Where the code is

Pinned engine, `/ref/sglang/python/sglang/srt/`:

| part | files |
|---|---|
| linear attention, Mamba2 | `layers/attention/hybrid_linear_attn_backend.py`, `layers/attention/linear/`, `layers/attention/mamba/` |
| recurrent state and its cache | `mem_cache/memory_pool.py`, `mem_cache/unified_cache/components/mamba.py`, `mem_cache/kv_cache_configurator.py` |
| speculation | `speculative/eagle_worker_v2.py`, `dflash_worker_v2.py`, `ragged_verify.py`, `adaptive_spec_params.py` |
| MoE | `layers/moe/topk.py`, `layers/moe/moe_runner/triton_utils/`, `models/qwen2_moe.py` (shared-expert block), `eplb/expert_distribution.py` |
| MLA, compressed sparse MLA | `models/deepseek_common/`, `models/deepseek_v4*.py`, `layers/attention/dsa/`, `mem_cache/deepseek_v4_memory_pool.py` |
| model hooks and guards | `arg_groups/*_hook.py`, `arg_groups/fields/*.py`, `server_args.py` |
| vision-language load | `configs/model_config.py` (`is_lm_only`), `arg_groups/model_hook.py` (`handle_language_model_only`) |

The other pages: [architectures.md](architectures.md) (recurrent, MLA, windows, draft heads, other structures, their
arithmetic and what is forbidden), [moe.md](moe.md) (MoE on one GPU), [deepinfer.md](deepinfer.md) (one-model engine
ideas that port as patches). Editing the engine and capturing the patch: CLAUDE.md ("Editing the engine").

## Retrieve more

```bash
techniques --skill serving-specialize ; techniques --signal log.state_per_request ; techniques --signal kernel.moe_experts
techniques show "Verify without a state copy" ; techniques show "One shape ladder"
refs grep "replayssm|intermediate_ssm_state" --repos sglang,vllm
refs grep "language_model_only" --repos sglang,vllm
refs grep "KVSTORE_GRAIN|MAX_BACKTRACKING_TOKENS|MTPVarlen" --repos deepinfer
refs grep "shared_expert_fusion|_append_shared_to_topk_output" --repos sglang,vllm
refs grep "chunked_prefix_cache_threshold" --repos sglang
prsearch search "replayssm gdn spec" ; prsearch search "draft extend kv only" ; prsearch search "language model only"
prsearch search "shared experts fusion" ; prsearch show sglang 46185 --files
grep -n "enable_linear_replayssm_spec" -A40 /ref/sglang/python/sglang/srt/arg_groups/attention_hook.py | head -80
grep -rn "enable_cuda_shared_expert_fusion\|language_model_only" /ref/sglang/python/sglang/srt/models | cut -c1-120
cd /ref/sglang/python/sglang/srt && grep -n "def _handle_attention_backend" -A35 models/deepseek_common/attention_backend_handler.py
grep -n "LANGUAGE_MODEL_ONLY_ARCHITECTURES" -A6 /ref/sglang/python/sglang/srt/server_args.py
grep -n "def _draft_extend_for_prefill" -A60 /ref/sglang/python/sglang/srt/speculative/eagle_worker_v2.py | head -80
```

Record what you find with `explore code "..." --from repo:path:line --design P<k>` and what failed with
`explore fail ... --cause`.

Verified against the SGLang v0.5.22 clone (baa9bef) on 2026-11-20: every flag, env var, function, file and log line
named on this page and in techniques.md, architectures.md and moe.md; DeepInfer paths against its main branch.
