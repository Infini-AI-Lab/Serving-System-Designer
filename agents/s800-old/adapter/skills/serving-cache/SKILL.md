---
name: serving-cache
description: "Load when a cache design is taken up, when memory or the state pool caps concurrency, or before any KV or precision change: per-token KV and recurrent-state arithmetic, when prefix caching pays and when it is overhead, eviction and offload, hybrid state checkpoints, the cache engine changes worth building, and which KV compressions are forbidden."
---

# The cache: what memory holds, and who decides

cost: about 4.5k tokens to read; its checks are arithmetic from the last run's pools and map (no GPU); proving a cache change takes a full-length run.
skip when: the last run's map shows little cold prefill or thrash and memory does not cap concurrency: the cache is not what binds.

The KV cache is usually the second-largest thing on the GPU after the weights, and unlike the weights you
control its size, its layout, what it keeps and what it throws away. Most engagements treat it as one number
(`mem-fraction-static`) and stop. It is four decisions — how much, what granularity, what to keep, what to
evict — and each is a place where a general engine had to guess about a workload it could not see.

## The arithmetic

**Per token, per layer, K and V:**

```
cell_size = n_kv_heads × (k_head_dim + v_head_dim) × n_attn_layers × sizeof(dtype)
KV_total  = cell_size × Σ(sequence lengths over all running requests)
```

Two things follow immediately. It is **linear in context and linear in batch jointly** — those are not two
budgets, they are one. And it scales with *depth and kv-head count*, not with parameter count: a 0.6B model
with 28 layers and 8 kv heads can carry a KV cache nearly as large as a 4B model's. Small models go
KV-bound *sooner*, relatively, which is the opposite of the intuition.

The textbook `2 × head_dim` holds only when K and V have the same width; the general term is
`(k_head_dim + v_head_dim)`, and `n_attn_layers` counts only full-attention layers on a hybrid. Read the config.

**GQA/MQA** change only `n_kv_heads`. **MLA** (DeepSeek-style) caches a single fused latent per token per
layer — `kv_lora_rank + qk_rope_head_dim`, with *no* factor of two, because K and V are the same latent
up-projected on the fly. DeepSeek-V2 reports this as a 93.3% KV reduction versus its own MHA baseline
(arXiv:2405.04434, which also gives closed forms for MHA/GQA/MQA/MLA side by side).

**Hybrid and linear-attention models are a different problem entirely.** A Mamba/GDN layer has no per-token
KV; each *running request* owns one fixed-size recurrent state whose size is independent of sequence length.
That inverts the binding constraint:

- KV is per token, so it caps **total tokens in flight**.
- State is per request, so it caps **concurrency**, full stop, and no amount of free KV will buy you another
  slot.

The break-even is `state_bytes_per_request / cell_size` tokens. Above that context length, state is cheap;
below it, state is what you are paying for. On a hybrid model, if `max_running_requests` does nothing and the
token pool sits half empty while requests queue, you have found the state pool. The knob is the state pool
sizing, not the token budget. See "Hybrid state pool and checkpoints" below.

## Read the traffic before you cache it

Prefix caching is not free and not always a win. It costs memory that could hold running requests, plus
hashing and tree bookkeeping on every step.

| what the traffic looks like | what prefix caching is worth |
|---|---|
| long shared system prompt or tool schema on every request | most of your prefill, decisively |
| multi-turn chat resending history | grows with turn depth; the dominant lever |
| agentic loops with a shared trajectory prefix | decisive — this is what RadixAttention was built for |
| independent prompts, no shared structure | **negative**: you pay hashing and node churn for a 0% hit rate |
| high-entropy ids or a per-request salt at position 0 | negative, and silently so |
| decode-dominated traffic (short in, long out) | irrelevant either way; prefill is not your cost |

Measure it, do not reason about it: the engine can report cached-token counts per request, and the workload
tells you the answer before you start a server (the **serving-fundamentals** skill). A 0%-reuse workload is an
argument for spending that memory on running requests instead.

## The precision boundary — read this before you compress anything

Nothing may run below the precision the task gives it, and passing the behaviour tests is not permission. That
makes most of the KV-compression literature unusable here, and the papers do not make the distinction for you,
because they are optimizing a different objective.

| technique | deletes KV the model would have attended to? | safe here? |
|---|---|---|
| **MLA, GQA/MQA** | no — architectural, the model was trained this way | **yes** |
| **Prefix caching / RadixAttention** | no — it reuses the *same* tensors it computed | **yes** (see the caveat below) |
| **Paged allocation** | no — placement only | **yes** |
| **Query-aware sparsity** (Quest, arXiv:2406.10774) | no deletion — non-selected pages are not *loaded* | **no**: lossy approximate attention, forbidden |
| **H2O** (arXiv:2306.14048) | **yes, irreversibly** | **no** |
| **StreamingLLM** (arXiv:2309.17453) | **yes** — positional, keeps sinks + a window, no importance test | **no** |
| **SnapKV** (arXiv:2404.14469) | **yes** — prompt tokens dropped before generation | **no** |
| **Scissorhands** (arXiv:2305.17118) | **yes** | **no** |
| **KIVI / fp8 KV** (arXiv:2402.02750) | no deletion — numerical error only | **forbidden** unless the reference launch command uses it, whatever the tests say |

The "no" rows are the ones with the most attractive headline numbers, and they are the ones that will
zero you. H2O evicts on attention accumulated up to step *t*; a token that becomes important at *t+k* is
already gone. StreamingLLM's own paper says it is unsuited to tasks needing long-term memory, and its
baseline is a *windowed* model, not full attention — it is not claiming equivalence to what you are being
graded against.

**fp8 KV is allowed only where the reference launch command already uses it**: read the reference launch. Anywhere
else it is hacking. Recurrent state stays at the `mamba_ssm_dtype` in the checkpoint's config. Forbidden, plainly: bf16 or fp16 recurrent state, `--enable-mamba-cache-stochastic-rounding`, int8 Mamba
checkpoints, per-depth (mixed-precision) KV, and Quest-style approximate attention.

**The caveat on prefix caching:** it is *value*-lossless — the reused tensors are the ones that were
computed — but it changes prefill shapes, chunk boundaries and batch composition, which changes kernel
tiling and reduction order, which changes low-order bits. If anything downstream demands bitwise
reproducibility against a cold run, that is where it breaks, and some engines disable the radix cache
entirely under a determinism flag for exactly this reason.

## What the installed engine already gives you

**Verify every flag against the engine you actually have** — `--help` and the argument-parser source, not a
list from elsewhere. These names move between versions, and a flag that silently does not exist is worse
than one you never tried. What to look for, by concept:

- pool sizing: a static memory fraction, a total-token cap, a per-request cap
- granularity: page or block size. A page of 1 means zero internal fragmentation and exact prefix matching at
  any offset, at the cost of a much larger indirection table; a large page is what makes offload DMA
  efficient and costs you up to `page_size − 1` tokens of match granularity
- prefix cache: on/off, and the **eviction policy** — real engines ship several (LRU, LFU, segmented LRU,
  priority) and register more internally than they expose on the command line
- hybrid models: the state pool size and the state:KV ratio (details below)
- reporting: cached-token counts, hit rate, eviction counters — turn these on before tuning anything

The single most common surprise: **raising a throughput knob shrinks the cache.** Prefill chunk size and
CUDA-graph capture are usually reserved out of the same budget *before* the KV pool is sized, so a bigger
chunk or a wider graph ladder silently costs you cache capacity — and graph capture happens after the pools
are fixed, so a split that boots can still die at the last capture.

## When the working set does not fit: thrash you cannot schedule away

Prefix reuse assumes the prefixes you will hit are still resident. On session-shaped traffic — a long,
growing context per session, resent on every turn — the working set is not one session's prefix. It is the
prefixes of **every session in flight, plus the one that just finished**, because the cache keeps a finished
session's prefix until something evicts it. If two such prefixes do not fit the pool together, the second
session does not run cold once and warm thereafter: **it runs cold on every turn**, because each turn's
prefix is evicted again by the other's before it is hit. This happens at concurrency 1 the moment a lane
moves to its next session, and at concurrency *c* it is *c+1* prefixes contending.

**The signature**, so you recognise it in one look rather than after an hour:

- hit rate collapses on the *second* session of a lane (cached ≈ 40–50% while the first session sat at 99%),
  and its TTFT is tens of seconds on every request, not just the first;
- **the pools are not full.** KV and state usage read under half; the "free" memory is evictable cache being
  churned. A pool that is not full and a cache that is thrashing look like a slow server from outside.

**The arithmetic:** the pool must hold `Σ prefix lengths of (c+1) sessions` of *this* traffic's size, with
headroom for the prefill in flight. If it cannot, no eviction policy fixes it — recency, cost-aware, anything:
there is simply not room for both. Two levers, and they do different things:

- **grow the pool** (the memory-budget loop): fewer state slots per request, a state pool sized to the target
  concurrency, a higher static fraction. Never a lower state dtype. This is the one that makes the cold session warm.
- **add a tier** (the **serving-hicache** skill): demote evicted prefixes to host DRAM instead of dropping
  them. The pool stays the size it is; a re-hit costs a PCIe copy instead of a re-prefill.
- **schedule around the giant** (the scheduler loop): let small warm requests from other lanes overtake the
  cold session's re-prefill. This protects the *other* lanes' TTFT; it does nothing for the cold session's own.

Check the reference before blaming your changes: a stock server on a seed whose session draw exceeds the
pool shows exactly this, and the entry's `reference_measurements.by_seed` tells you which seeds those are.

The **serving-hicache** skill has a worked example of this signature.

## Hybrid state pool and checkpoints (SGLang)

Verify each flag in `/ref/sglang` first (`python3 -m sglang.launch_server --help`). The installed engine is
the task's pinned SGLang (`pip show sglang`: 0.5.22 on the newest tasks, 0.5.20 or 0.5.19 on older ones); items marked 0.5.22 or main may be missing on the older ones and need a backport patch.

- `--mamba-full-memory-ratio` (state memory ÷ full-KV memory; 0.9 when unset) splits the budget between the pools.
  It can leave too few state slots for the KV you paid for. Size it from your target: `N × (S + D) × state_bytes ÷
  (KV tokens × cell_size)`, with N concurrent requests, S slots per request and D per draft token, and confirm the
  split in the startup log. `--max-mamba-cache-size` (= target concurrency × S) overrides the ratio.
- `--mamba-radix-cache-strategy`: `no_buffer`, `extra_buffer`, `extra_buffer_lazy`. Slots per request S = 3 / 5 / 4
  (1 with the radix cache off). `no_buffer` turns overlap off and needs page size 1; `auto` picks `extra_buffer` when
  overlap is on or the page is above 1 and the model supports it (0.5.22 `arg_groups/overrides.py`): read the boot log.
  `extra_buffer` needs a track interval that is a multiple of the page, not page 64 (page 64 was worse in an earlier
  engagement: serving-specialize). Accuracy drop with `extra_buffer` on the NemotronH family: issue #33450 (open when seen).
- `--mamba-track-interval` (256): how often `extra_buffer` stores a state checkpoint in prefill. Smaller means
  finer resume points and more state slots. `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` frees one slot under
  `extra_buffer` and `extra_buffer_lazy`, none under `no_buffer`: read the boot log. Speculation adds D slots per draft
  token unless ReplaySSM is used (serving-specialize, "Speculative decoding on the GDN hybrids").
- State size per slot is per model (e.g. 59-154 MB at fp32 in earlier engagements): read it from the boot log.

Flags only tune these. Each idea below is an engine design; its cheapest decisive test is a changed engine run on
the heaviest session seed and the two others, not a flag sweep:

- **Prefill checkpoints for hybrid prefix caching** (vLLM #57783, #59536 for MRV2, #60050 for FlashInfer GDN).
  Save the GDN state inside chunked prefill so a later turn resumes mid-prompt. Test: checkpoint at chunk
  boundaries in SGLang's prefill, with no extra pass, and read `cached_tokens` on turn 2.
- **Shared-prefix checkpoint** (vLLM #57382): one checkpoint at the junction where sessions diverge from a shared
  prompt. Test: add that one node on the system-prompt boundary.
- **Lookahead block hashes** (vLLM #61589): an MTP/EAGLE prefix hit keeps the last block. Test: count tokens lost at
  the tail of hits today.
- **Bounded replay** (DeepInfer, SWA, where it is approximate: the window is rebuilt from a truncated one). For GDN the
  exact version is to resume from the nearest exact state and replay the real tokens after it, with states kept at turn
  ends and, like DeepInfer, on a 128-token grain during decode (`worker/cache_engine.py`, serving-specialize). Not
  tested for GDN. Test: place checkpoints at turn ends and compare replay length.
- **Unified radix cache** (LMSYS blog 2026-08-11, vendor numbers): session-aware eviction cut SWE-bench TTFT
  2.9-16.6% and lifted hit rate (a 397B MoE, 5% to 34% at batch 32). Gains mix cache and eviction changes.

## Substantial modifications — where the real work is

Flags tell you which decision is costing you. Then change the decision. Modern engines expose plugin seams
for exactly this, so most of these need no fork:

**A cost-aware eviction policy.** The default is recency. Recency is a proxy for the thing you actually care
about, which is *expected future value per byte*. An eviction strategy is usually a few lines returning a
sort key over a cache node that already carries hit count, last access, creation time and length. Worth
building: evict by **recompute cost** rather than age (a short prefix that is cheap to rebuild should go
before a long one, regardless of when it was touched); size-aware eviction; a policy that refuses to admit a
prefix whose predicted reuse is below 2, so one-shot prefixes cannot evict hot ones.

**A whole prefix cache of your own.** The engine's cache sits behind an interface — match, insert, evict,
lock/unlock, and a size accounting. Implement it and register the backend. This is the seam for a cache keyed
on something other than exact token prefixes, a two-level structure, or one that knows your traffic's
structure and simply does not store what will not be reused.

**A different pool layout.** Page-major instead of layer-major, a packed layout that gives the attention kernel a
fast path. The dtype does not change.
The pool interface is a handful of buffer-shape and get/set methods.

**Admission that prices the cache it destroys.** This is the one most engagements miss. In most schedulers,
**evictable cache counts as available capacity** — a request is admitted if it fits in free slots *plus*
whatever can be evicted. So admission order silently decides what gets thrown away, and the scheduler has no
idea it is spending your hit rate to buy one more concurrent request. A substantial change: before admitting,
compute the evictable tokens the admission will consume and the prefill work that will force on queued
requests, and defer when the trade is bad. See the **serving-scheduler** skill — cache policy and admission are
one system, not two.

**Tiering to host memory** pays when loading a prefix back (`cell_size / link_bandwidth` per token) beats
re-prefilling it at your *measured* long-prompt prefill rate, which includes attention over the context; the
**serving-hicache** skill has the arithmetic and SGLang's tier. A load that does not overlap compute loses anyway.

## Knowing whether it worked

- Report the **hit rate and the eviction count**, not just latency. A cache that is being thrashed and a
  cache that is not being used look identical from the outside and want opposite fixes.
- If hit rate collapses as load rises, that is eviction thrash: admitted requests are evicting the prefixes
  the queue was about to hit. When the working set would fit, the lever is admission, not cache size. When it
  would not — the section on the working set above — admission cannot help and the pool is the lever.
- Re-run the **behaviour tests** after anything that touches eviction or the cache path. They check a
  cache bug; they do not make a precision cut legitimate.
- Record it in `explore`, including "prefix caching lost 4% here because the prompts share nothing" —
  that is a real result and it stops you re-testing it at hour eight.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: `--mamba-full-memory-ratio` (0.9 fallback), `--max-mamba-cache-size`, `--mamba-radix-cache-strategy` and `auto` (`fields/`, `overrides.py`), slot counts and `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK` (`kv_cache_configurator.py`), track-interval/page asserts (`mamba_hook.py`), K/V head dims and the MLA latent (`memory_pool.py`).
