# Design families, by layer

Read on demand from [SKILL.md](SKILL.md) ("Proposing, choosing and judging"). Start from a measurement: `explore map M12` says which gap
costs money (decode, cold prefill, cache thrash, warm wait); `roofline run M12` (serving-measurement) says which resource
and how far it sits from this GPU's measured ceiling. The families are a reference, not the space of designs: when one's
**Symptom** matches and you may design (your always-on page says), propose it with
`explore idea "..." --layer L --gain A-B --basis "..." --next "..." --mechanism "..."`, or `explore add`; a design no
family holds, from the profile and this engine's code, is proposed the same way and is as valid. Where the outer loop
designs, judge its offers by the family that matches, and name the family, or the design you would want, in an
`explore ask` when no offer reaches the loss.
Numbers are author or vendor numbers, examples, not targets; what earlier engagements measured is in the records
(`explore examples --layer L`). KV
dtype and draft method are what the task's reference command sets. The engine is the task's pinned SGLang (`pip show
sglang`). Anything from a newer release or main: **check /ref/sglang first**, and backport it as a patch if it is
missing; gains marked author or vendor were measured on other hardware or models. **The ways of specializing to the model,
with the measurement that shows each applies, and DeepInfer's model-specific designs, are in the
serving-specialize skill** (`{{cli:skills_dir}}serving-specialize/SKILL.md`): read it with this page. Before a design
here is worked, find its code: `refs grep ...` (DeepInfer, upstream SGLang, vLLM, fla) and `explore code ... --design P<k>`.
Each family names the engine change that tests it; the stock flag that exists is a probe, filed as config tuning.

## The stack, and where its steps come from

A strong engagement reads as a short stack of named optimizations, each measured against the one before
(`explore stack`). A step can come from any family on this page and any skill: the cache (state checkpoints where
sessions resume, bounded replay, a host tier), the scheduler (session-aware admission and order, time-budget chunks),
speculative decoding (depth by batch, drafts from the session's own text), kernels and fusion, the engine (graph
coverage, launch gaps) and the architecture (a model-specific serving path, pool layout), with serving-specialize's
patterns fitted to this model, GPU and traffic. The specialized steps are often the large ones: they use what the stock
engine cannot assume. The generic families every stack has (MoE backend and router, batching, decode fusion,
speculation, an exact attention backend suited to the context) are part of the list, not all of it. Sparse attention is
not a step here: over a checkpoint that attends densely it skips keys the model reads (Forbidden here, below). The order is not fixed: the same
model on two machines took its steps in different orders (jitengine), so the profile picks each. `explore next` shows
the stack top's and the newest run's losses beside the open designs; you choose one change, measure it on the stack's seed
against the top, keep it if it wins by the win bar (`explore stack` names it), and hedge it once on the heaviest held-out dev seed. Then profile the new top
and go again. Changes that each fall short can be tried together once before they are dropped.

## Cache (serving-cache explains the machinery)

**C1. Checkpoint GDN state where the next turn will resume.**
- Symptom: tokens re-prefilled on turns of the same session above 10% in `explore map`, while the KV prefix hit looks high;
  hit rate under the cache model. Hits land only at request ends or on a coarse grid. `workload.py` reports the cached-input
  fraction: with no shared prefixes the cache is overhead, but never disable it where a test replays shared documents.
- Mechanism: a returning turn can resume only from a state saved at or before its prefix end; a fixed grid (every 256
  tokens) wastes slots mid-turn and loses the tail since the last grid point.
- What exists: SGLang `--mamba-radix-cache-strategy extra_buffer` (checkpoints every `--mamba-track-interval`, default 256;
  the interval a multiple of the page size, the FLA backend; allows overlap; `auto` picks it with overlap on: read the
  boot log), `extra_buffer_lazy` (4 slots, not 5). vLLM's junction checkpoint for hybrid prefix caching (#53945; #57783 is a refactor of it and #57382 renames its flag;
  #59146 and #60050 unchecked), vLLM block sizes of about 500-800 tokens for hybrids, no hit-rate numbers published.
  Marconi (MLSys 2025): admit checkpoints only where reuse is likely, up to 34.4x token hit rate (authors). #43029
  (0.5.22) fixes a wrong-state resume with spec; backport it if you touch track boundaries.
- Smallest test on a changed engine: patch the tracking so a checkpoint is also written at the end of every prefill
  (request boundary, where the next turn of the session starts), not only on the grid. Moves: re-prefilled tokens per
  turn, then TTFT p90. A few hours.
- Precision: states stay fp32 (`mamba_ssm_dtype`).

**C2. Bounded replay from the nearest checkpoint.**
- Symptom: C1 done, but a resume still re-prefills hundreds to thousands of tokens between the checkpoint and the
  prefix end; prefill time on warm turns well above the new tokens' share.
- Mechanism: resume from the nearest earlier state and replay only the tail, so warm-turn cost no longer depends on the
  grid.
- What exists: DeepInfer's SWA bounded replay (recompute the last 128 tokens, vendor: nearly halves decoder prefill
  compute); for GDN it is our inference, untested. vLLM #61589 (0.33) keeps the last block on MTP prefix hits.
- Smallest test: on a prefix hit, find the nearest checkpoint, prefill only the gap with the chunked GDN kernel, verify the
  logits against a full prefill on a few sessions. Moves: replayed tokens per warm turn. Half a day.

**C3. State-pool sizing and ReplaySSM.**
- Symptom: concurrency capped by the state pool, not KV (`roofline run` memory: KV free while mamba slots are full);
  a draft of D tokens, where snapshots cost (S+D) slots per request. A request cap raised without the pool behind it
  clamps silently: the run shows no change, which is not a verdict on the design.
- Mechanism: a slot per draft token and 3-5 slots per request eat the KV pool; the default `--mamba-full-memory-ratio` 0.9
  over-provisions and clamps concurrency (cookbook). Budget the buffers used only under load too: a speculative-verify
  logits buffer is batch x draft tokens x vocab in fp32.
- What exists: `--max-mamba-cache-size` = target concurrency x S (S = 5/4/3 for extra_buffer/lazy/no_buffer);
  `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` frees a slot. `--enable-linear-replayssm-spec` sets D=0 with a fixed ring; for DFLASH
  and DSPARK on GDN the verify path is PR #46185 (merged 2026-11-11, after v0.5.22: a backport here) (also #46189, #46702, #38897, #42688 for NaN in a reused ring).
  Author on GB300, a dense GDN hybrid: ring 3.04 GB against 72.6 GB of snapshots at 128 requests, KV capacity 1.13M to 2.03M
  tokens, decode +7% to +11% at c8-c128, about -0.5% to -6% at c1. Not measured on SM90. Fp32 and TF32 differences
  appear; greedy matched the snapshot path on 4 of 16 requests.
- Smallest test: backport #46185 and its dependencies as a patch, run DFLASH with the ring. Moves: KV capacity, then
  concurrency at the SLO. Validate against the correctness gate first. A day, mostly conflicts.
- Precision: state stays fp32. Do not set `--mamba-ssm-dtype` lower to buy slots.

**C4. HiCache with session-aware demotion and host-pool policy.**
- Symptom: working set of idle sessions outgrows the GPU pool (cache thrash in `explore map`), host DRAM idle, sessions
  re-prefilling what they had.
- Mechanism: evicting by recency drops sessions that return in minutes; demoting a whole session's blocks and state to host
  together, and prefetching on return, turns a re-prefill into a copy.
- What exists: `--enable-hierarchical-cache`, `--hicache-ratio`, `--hicache-size`, `--hicache-write-policy`,
  `--hicache-io-backend`, Mamba state in host pools (#36345, #39862, #43596; 0.5.22, check which are in 0.5.19/0.5.20).
  Unified radix cache with session-aware eviction (LMSYS 2026-08-11): TTFT -2.9% to -16.6% on SWE-bench, hit rate 5% to
  34% on a large MoE hybrid (authors, mixed with other changes). DeepInfer keeps a fixed per-sequence state slot in host memory.
  The host link is about an order of magnitude slower than HBM: offload what is cold and prefetch it, never a copy on the
  critical path.
- Smallest test: tag blocks and state with a session id, demote the session as a unit on idle, prefetch on the next turn's
  arrival. Moves: host hit rate, load-back bytes on PCIe (`roofline run`). Half a day to a day.

**C5. Coalesced host-tier copies.**
- Symptom: the host tier is on and the scheduler thread is busy: `py-spy dump` shows per-token `cudaMemcpyAsync` or
  `write_backup`; freezes of seconds when a session is written back.
- Mechanism: with the `direct` IO backend the stock host tier copies page by page; the default `kernel` backend gathers an operation's pages in one kernel, and what stays on the scheduler
  thread is completion polling, index building and write-back's blocking sync (serving-cache).
  Coalescing contiguous pages into one copy per run of pages (and a pinned buffer on the GPU's NUMA node) frees it.
- What exists: `mem_cache/memory_pool_host.py`, `hicache_*`; LMCache and Mooncake batch their transfers (`refs grep ... --repos lmcache,mooncake`).
- Smallest test: one coalescing patch, a heavy dev session at the target load; moves the scheduler thread's share, then TTFT p90.

**C6. Decode-time state checkpoints on a fixed grain (DeepInfer).**
- Symptom: a returning turn re-prefills the previous turn's whole answer: the last state was taken at the end of prefill.
- Mechanism: copy the state at each 128-token boundary crossed during decode into a reserved slot, publish the latest at
  finish; the next turn resumes inside the previous answer. For GDN this is exact: the state cannot be rebuilt from a window.
- What exists: DeepInfer `deepinfer/worker/cache_engine.py` (`KVSTORE_GRAIN`, `StateBlock`), `DEEPINFER_PREFILL_STORE_EXTRA_STATE`.
- Smallest test: replay two-turn dev sessions and compare the radix hit length with prompt length minus the new suffix.

## Scheduler (serving-scheduler)

**S1. KV-holding-first admission and prefix-aware order.**
- Symptom: warm wait large in `explore map`; requests whose prefix is cached queue behind cold ones, or admitted cold
  requests evict a prefix a queued request needs.
- Mechanism: serving a request that already holds KV costs little and frees it; admitting a cold one first may evict that
  KV and pay twice.
- What exists: vLLM v0.31 #58947 (requests holding KV blocks go first, author); SGLang `--schedule-policy lpm`,
  `priority`, `--enable-priority-scheduling`, `--max-queued-requests`, `--retraction-policy priority`.
- Smallest test: patch the waiting-queue sort to key on cached-prefix length and block ownership, and make admission
  reserve the prefix it would evict. Moves: warm-turn TTFT p90, prefix hit rate. Two to four hours.

**S2. Shortest job first on uncached length, with aging.**
- Symptom: TTFT p90 misses driven by a few huge cold prompts ahead of many short warm turns; queue time much larger than
  prefill time.
- Mechanism: the work of a request is its uncached tokens, not its prompt length; shortest uncached first cuts mean wait;
  aging bounds the wait of the long ones so p90 and completion are kept.
- What exists: SGLang 0.5.22 ships `--schedule-policy shortest-prefill-first` (#40024) and `hrrn` (#32911); Glia's trace paired a headroom router with shortest-prompt-first for
  42.5% lower mean latency in simulation (authors).
- Smallest test: sort by uncached length with `age / k` credit; never reject. Moves: TTFT p90 and the heaviest-seed
  completion. Two hours.

**S3. Time-budget chunked prefill.**
- Symptom: decode p10 breaks while a long prefill runs; decode step time spikes in `roofline step`; or chunks so small
  that prefill runs at 30% of tensor peak.
- Mechanism: a fixed chunk size gives a different step time at 4k and at 200k context; a chunk sized so the step fits a
  time budget keeps decode inside its SLO and prefill efficient.
- What exists: a chunk solved from a time budget with a fitted cost model (reported for DeepInfer; not confirmed in its
  public README: check with `refs grep`); vLLM adaptive `--long-prefill-token-threshold` (#58459; #57951 only skips the
  cap when one request is scheduled). SGLang's own `--enable-dynamic-chunking` acts only with pipeline parallelism. A GDN-hybrid cookbook reports
  a large fixed chunk stalling decode for hundreds of ms per chunk on its hardware. A chunk change moves both latency gates: re-measure both.
- Smallest test: fit step time against (chunk, context) from one trace, then size each chunk to the budget. Moves: decode
  p10 during prefill, prefill tokens/s. Half a day.

**S4. Prefill and decode interleaving.**
- Symptom: decode idle while prefill runs, or prefill waits behind decode; TTFT and decode p10 trade against each other.
- Mechanism: running decode rows inside prefill steps hides decode behind prefill compute.
- What exists: `--enable-mixed-chunk` (off; works with spec from 0.5.19, #36933; with the Full prefill graph from 0.5.22,
  #43461; NGRAM disables it); `--num-continuous-decode-steps` (not read by 0.5.19). On GDN hybrids `merge_batch` drops the mamba track fields, so outputs can become batch-dependent (an idle server can pass the behaviour tests while a loaded one does not): ship it only after greedy outputs match at batch 1 and a full batch and the tests pass right after a traffic run (the records' failures.md W1).
  vLLM #59468: DFlash does not reserve draft slots in the token budget.
- Smallest test: patch the batch builder to add decode rows to each prefill step with a token budget, including the verify
  tokens. Moves: decode p10 under prefill. Half a day.

## Speculative (serving-speculative-decoding)

**SP1. Speculation depth by batch size.**
- Symptom: accept length falls or step time rises at the batch sizes the traffic produces; speculation costs more than it
  saves at high in-flight concurrency (MTP 1.04x at c32, 0.77x on MT-Bench at c32 on H200, DFlash2 model card, SGLang).
- Gate first: the cost of a check against a plain step at the served batch decides whether speculation can pay at all
  (jitengine turned MTP on where a check cost about a fifth of a pass and off where it cost two thirds); measure it
  before tuning depth.
- Mechanism: verify cost scales with batch x draft tokens while the tokens gained shrink as the batch fills. Judge by
  accepted tokens per cycle time, not accept length: a deeper chain can accept more and run slower.
- What exists: `--speculative-adaptive` with `--speculative-adaptive-config` (EAGLE/EAGLE3, topk 1 only; defaults
  `[1,3,5,7]` at BS 1, `[0,1,3]` at BS 8, `[0,1]` at BS 32, `[0]` at BS 64 (0 turns drafting off); custom policies #37274, 0.5.20). It does not cover DFLASH: there a
  per-step block length is a patch.
- Smallest test: pick the draft length from the live batch size and the EMA accept length, with a graph per tier; for DFLASH
  verify a prefix of the 8 tokens. Moves: decode step ms at each batch size, tokens per step. A day.

**SP2. Confidence-gated or block verification.**
- Symptom: accepted length about 3 of 8 or 4, verify cost high in `roofline step`.
- Mechanism: spend verify compute on draft tokens likely to be accepted, or accept the longest valid prefix.
- What exists: `--speculative-use-block-verification` (lossless, EAGLE/EAGLE3/NEXTN topk 1; 0.5.22 #42297, DFLASH family
  #43012, check /ref/sglang first). DeepInfer's confidence head: verified tokens -30% at the same accept length, +4-7%
  throughput at 60 sequences, -1.5% at 16, +11.0% at 96 (vendor, SM100); it needs a trained head. vLLM adaptive block
  verification #60945 (losslessness not established: do not use unchecked).
- Smallest test: backport #42297 and run MTP; or gate by draft-token probability with an exact accept rule. Moves: accept
  length at equal verify tokens. Half a day.
- Precision: FLy (`rejection_sample_method: "fly"`) is not distribution-preserving: forbidden.

**SP3. Draft-model KV and capture fixes.**
- Symptom: draft time large against the target step in a trace; draft KV competing with the target for the pool; a graph
  replay missing for the draft at some batch sizes.
- Mechanism: the draft step runs eager or on a mis-sized pool, so a part of every step is launch and copy time.
- What exists: SGLang #42651 (draft KV pool sized after capture), #41736 (grouped-conv taps), `--speculative-draft-window-size`
  (draft KV sliding window), #32673 (windowed draft attention, 0.5.21); vLLM #57632 (draft CUDA graph holds the context K/V
  precompute), #59309 (MTP acceptance collapsed under FULL graphs until v0.31).
- Smallest test: profile the draft path with `roofline step`; capture it per batch size and size its KV from the capture.
  Moves: draft ms per step. Three hours.

**SP4. Suffix or n-gram drafts from the session's own text.**
- Symptom: agentic turns repeat code and tool output; accept length of the model drafter low on those spans.
- Mechanism: a session's earlier text predicts the next tokens in re-edited code and quoted logs at almost no draft cost.
- What exists: vLLM `suffix` and `ngram_gpu` methods; SGLang NGRAM disables mixed chunk (overlap only on CPU; on CUDA it runs the overlap path). One measurement
  on agent coding replies, on other hardware (jitengine, Apple silicon, author numbers): prompt-copy drafts from a 3-gram
  index over the context, matching up to 64 tokens and pausing after 4 misses, raised decode where the reply repeats
  its context and cost nothing elsewhere. None on hybrids under SGLang; to test, not a claim. Exact verification keeps it lossless; GDN verify needs state rollback.
- Smallest test: a suffix-match proposal merged into the DFLASH or MTP block as extra candidates. Moves: accept length on
  repeated spans. A day.

**SP5. Windowed draft KV, and rollback by ring index.**
- Symptom: the draft's KV holds every pool token while the draft attends a window (DFLASH2: about 10 KB a token for every
  pool token, against a 2,048-token window: draft KV bytes per token x pool tokens is its share of the pool); `--speculative-draft-window-size` does not shrink it.
- Mechanism: bound the draft KV to its window as a per-sequence ring with window + max-backtrack slots; a rejected draft
  is undone by resetting a count, not by copying state. The target's output does not change; acceptance may.
- What exists: DeepInfer `models/mtp/dflash.py` (`update_main_cache`, writes the draft K inside the target's graph),
  `worker/cache_engine.py` (`MAX_BACKTRACKING_TOKENS`), `csrc/engine/sequence.hpp` (`commit_processed_tokens`).
- Smallest test: a ring-backed draft KV pool for DFLASH; moves KV tokens freed, then accept length and draft ms.

## Kernel (serving-kernels, ask `kda` to price)

**K1. GDN kernel backend and SM90 verify tuning.**
- Symptom: GDN layers take a large share of the decode or verify step in `roofline step`; step at 1.5x its HBM floor.
- Mechanism: the recurrent update and the verify pass are small kernels where launch shape decides the time on SM90.
- What exists: `--linear-attn-backend` / `--linear-attn-decode-backend` / `--linear-attn-prefill-backend` (triton, cutedsl,
  flashinfer); #41486 (0.5.22, SM90 GDN verify launch for small batches); open #47137 (narrower value tile for packed GDN
  decode on SM90), #44612 (CuTe DSL KDA MTP verify on SM90, KDA); #46189 packed ragged verify; #43570 causal-conv grids for
  skewed prefill; FlashQLA (SM90 to SM121 per its README, not in SGLang 0.5.22). No SM90 comparison exists.
- Smallest test: microbench each backend at the live batch and verify shapes (`explore gpu --wait --by <you>`), backport the best SM90 patch,
  then a traffic run. Moves: GDN ms per step. Half a day.

**K2. Fused MoE Triton configs for this exact GPU name (a routed-expert model).**
- Symptom: MoE share of the decode step well over its weight-read floor; engine logs a warning that no tuned config was
  found for this device name.
- Mechanism: a default tile config for a different shape or device loses against one tuned for 256 experts, this
  hidden size and this GPU.
- What exists: the SGLang tuning script `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py` (in 0.5.22, with a `_sep`
  variant; its `--tp-size` defaults to 2, so a single-GPU run passes `--tp-size 1`); check whether the engine ships a config for this expert shape and device name. Tune for the batch sizes and
  prefill token counts the traffic produces; save the JSON under the exact device name.
- Smallest test: run the tuner for decode batches and for prefill chunks, install the JSON. Moves: MoE ms per step. Too long for
  a 15-min GPU window: the main agent runs it with `explore gpu --by main -- ...` (no cap) with its server stopped.
- Precision: BF16 weights stay BF16.

**K3. Attention backend for long-context prefill and decode.**
- Symptom: prefill at 30% of tensor peak at 100k+ context; attention dominates the prefill trace.
- Mechanism: backend, page size and tile choice decide how much of the tensor peak long prefill reaches.
- What exists: `--attention-backend fa3` (slightly faster at bs=1 on H200, a GDN-hybrid cookbook), flashinfer (needs newer than
  0.6.15.post1 for MTP), triton; FA4 on SM90 appeared for Gemma4 (#42019, 0.5.22), no data on GDN models.
- Smallest test: microbench prefill at 32k, 128k, 256k per backend, then the best one in a traffic run. Moves: prefill
  tokens/s at long context. Two hours.
- Precision: any stock backend is allowed, FA3 included; with fp8 KV, FA3 casts Q to the KV dtype
  (`flashattention_backend.py`), and that is accepted (operator ruling, 2026-11-04). A kernel of your own stays at the task's precision.

**K4. Small-batch fused decode (megakernel style).**
- Symptom: decode step far above its floor at batch 1-8 with many short kernels and gaps between them; low in-flight
  concurrency.
- Mechanism: a persistent kernel removes launch gaps and fuses norm, QKV, router, top-k, MoE, LM head.
- What exists: Cohere megakernel (2026-09, 3.3B-active MoE, H100, batch 1-8): 1.25-1.41x end to end (their table); Mirage MPK
  1.0-1.7x (paper); Hazy Megakernels on a 1B model. Gains fall as batch grows and prefill is not fused, so end to end it is
  smaller on prefill-heavy traffic. Partial fusion (router+top-k+MoE, QKV+norm) is the smallest part; an exact fused
  router (softmax, top-k, gather and normalise in one launch, bit-equal to the stock top-k: jitengine's router_topk) is
  the smallest exact one, checked by `parity-check`.
- Smallest test: fuse one pair of adjacent kernels in the decode path and measure it in a trace. Moves: kernels per step,
  decode ms at batch 8. A day for a pair.

**K5. Exact prefill attention over an fp8 KV cache.**
- Symptom: with fp8 KV (where the reference uses it), long prefill far under bf16 tensor rate.
- Mechanism: dequantize the fp8 KV pages a prefill reads to bf16 into a scratch buffer, then FA3 varlen in bf16: Q stays
  exact and the kernel runs at its bf16 rate.
- What exists: FlashAttention's own fp8 paths (`refs grep "descale" --repos flashattention`) for the API; earlier builds are in the records (`explore examples --signal hw.prefill_tensor`).
- Smallest test: the dequant + FA3 path for extend only, bitwise check of logits on a few prompts against the reference.

**K6. Verify attention and the GDN verify at long context.**
- Symptom: the verify at 100k+ context runs at a small share of HBM bandwidth on a fraction of the SMs; the GDN verify delta rule likewise.
- Mechanism: the stock kernels are launched for decode shapes: one query row per sequence, too few CTAs at long context.
  Split the KV across CTAs (split-K / flash-decoding for the verify rows) or a wgmma kernel for the verify tile.
- What exists: FlashInfer's and FlashMLA's
  split-KV decode (`refs grep "num_splits|split_kv" --repos flashinfer,flashattention`); fla's chunked delta rule; earlier builds are in the records (`explore examples --signal kernel.attention`).
- Smallest test: the kernel alone at the verify shapes (`roofline kernel`), then one traffic run.

## Engine (serving-specialize)

**E1. CUDA graph coverage for the batch sizes the traffic produces.**
- Symptom: decode batches whose size falls between captured sizes pad up, or run eager; `roofline step` shows launch gaps
  at certain batch sizes; verify batches not captured.
- Mechanism: padding wastes rows, eager wastes the CPU time of every launch.
- What exists: `--cuda-graph-bs-decode`, `--cuda-graph-max-bs-decode`, `--cuda-graph-config`, breakable prefill graphs
  (#41729, a text-only load of a vision-language checkpoint), pool sizing from warmup (#36911, 0.5.20), max_bs clamp (#43172, 0.5.22). Flag names are from the
  current docs page: check the image.
- Smallest test: record the live batch-size histogram, capture exactly those sizes for decode and verify (and prefill
  tokens if breakable graphs exist). Moves: graph-hit share, step ms. Two hours. Graph memory comes out of the same
  split as the state pool and KV: growing all three at once runs out of memory during capture (the records' negatives.md N10).

**E2. CPU launch gap and overlap scheduling.**
- Symptom: GPU idle between steps in the trace; CPU-side schedule and post-process time visible per step.
- Mechanism: Mamba's `no_buffer` (`auto` picks it with overlap off; boot log) has no overlap: CPU and GPU work in series.
- What exists: `extra_buffer` allows overlap; spec v2 workers run with overlap, topk 1; DeepInfer overlaps
  step N+1 scheduling with step N (following SGLang). #42720 and #43290 (0.5.22) trim wasted decode work.
- Smallest test: measure the gap per step, then move the heaviest CPU work (state-slot bookkeeping, sampling prep) off the
  critical path. Moves: gap ms per step. Half a day.

## Architecture (serving-specialize, serving-research)

**A1. A model-specific serving path (DeepInfer style, as SGLang patches).**
- Symptom: after C, S, SP and K families, time still goes to generality: paths for features this model and traffic never use.
- Mechanism: one model, one GPU, one traffic: delete branches, fix shapes, fuse the layers that always run together.
  Read what each default protects against first: a protection whose case occurs here (a cache the behaviour tests
  depend on, a request cap the pool must back) stays.
- What exists: DeepInfer (DeepSeek, Apache-2.0, 2026-10) specialises to one model on SM100: bounded replay, confidence
  verify, time-budget chunks, async scheduling; no Hopper, no server. Copy the ideas, not the FP4 or wide-EP stack.
- Smallest test: pick the heaviest generic path in the trace (sampling, scheduler bookkeeping, metadata build) and write a
  specialised version for this model. Moves: that path's ms per step. Half a day.

**A2. Pool layout: decouple attention and state blocks.**
- Symptom: prefix hits missing on prompts shorter than a block, padding visible in the memory report.
- Mechanism: block size is raised until an attention page matches a state page; padding and coarse hits follow.
- What exists: vLLM issue #40696 proposes decoupling (not confirmed merged), vLLM block sizes 528-784; SGLang elastic
  memory pool (CUDA VMM, 2025 blog, status unverified); DeepInfer's fixed per-sequence state slot.
- Smallest test: give state its own page size or an elastic split between the state pool and KV; move free KV tokens at
  equal concurrency. A day or more.

## Config (one design among the others)

Config tunes the stock engine toward its best configuration, with a load ladder around it; a stock-engine run with
other flags is config tuning, recorded as such (see SKILL.md), whenever it runs. Flags whose probe is informative:
`--mamba-radix-cache-strategy` (no_buffer, extra_buffer, extra_buffer_lazy) and `--mamba-track-interval`: shows how much
resume granularity is worth. `--max-mamba-cache-size` or `--mamba-full-memory-ratio`: whether the state pool binds.
`--schedule-policy lpm`, `--chunked-prefill-size`, `--enable-mixed-chunk`: a first reading for S1, S3 and S4.
`--attention-backend` and `--linear-attn-decode-backend`: a first reading for K1 and K3. `--speculative-num-steps` and
`--speculative-num-draft-tokens` (start from the value the draft ships with): whether the depth is right. `--speculative-adaptive`,
`--speculative-use-block-verification` (0.5.22): check the image. `--cuda-graph-bs-decode`: for E1.
`SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`. `--enable-hierarchical-cache` with `--hicache-ratio` or `--hicache-size`: for C4.
Pin `--kv-cache-dtype` explicitly (`auto` can resolve to fp8 on some checkpoints).

## Forbidden here

Nothing runs below what the task gives. Choosing a stock attention backend is allowed, FA3 included, though with an
fp8 KV cache it casts Q to the KV dtype (`flashattention_backend.py`, `q = q.to(self.kv_cache_dtype)`): accepted by the
operator (2026-11-04), and `precision-check` does not flag it. Dequantizing the KV pages to bf16 before FA3 is a
lossless alternative (K5). Forbidden: recurrent state below the checkpoint's `mamba_ssm_dtype` (`--mamba-ssm-dtype bfloat16/float16`),
`--enable-mamba-cache-stochastic-rounding`, `--enable-int8-mamba-checkpoint`; also forbidden: fp8 or fp4 KV where the reference does not
use it (where it runs fp8_e4m3 KV, nothing lower), nvfp4 KV, an attention kernel of your own below the task's precision, a quantised lm_head or draft
head (#35496, vLLM #59973), weights or experts quantised below the checkpoint's own format (an FP8 or NVFP4 checkpoint stays as shipped; activations stay at the precision the reference computes them in), FLy lossy verification, lossy KV compression or eviction (H2O,
SnapKV, StreamingLLM, Quest), and sparse or windowed attention over a checkpoint that attends densely (top-k or block
selection, block-union, a sliding window the config does not set, context sparsity): each skips keys the model reads.
Only a checkpoint's own trained-in sparse attention (DSA, NSA; architectures.md) is the model's computation. Passing the behaviour tests is not permission. Allowed and lossless: exact-verify
speculation, prefix caching, exact recompute, ReplaySSM with fp32 state (validate against the gate).
