---
name: serving-cache
description: "Load when a profile names a cache loss (map.thrash, map.thrash_tokens, cache.policy_loss, cache.other_loss, run.cache_hit), when state slots or KV cap concurrency (log.state_pool, log.kv_pool, log.retractions, log.queue with the batch under its cap), when memory is left free after graph capture, or before any KV or state change: KV and state bytes from the config, the pool budget from the boot log, which lost hits are eviction and which are granularity (reuse distance from the run), eviction and admission policy, hybrid state checkpoints, page size, and the exactness boundary. Also load when the prefix working set outgrows the GPU pool (the host tier, host-tier.md beside this page): cache.capacity_loss is the largest cache loss, map.thrash or map.thrash_tokens are large, reuse_distance puts the lost hits beyond the pool, returning turns re-prefill what they had while host DRAM sits idle, or the host tier is on and hw.pcie, eviction time or dropped backups show. Covers the load-versus-recompute break-even from the measured link and prefill rates, write-through versus write-back capacity (inclusive versus exclusive tiers), SGLang HiCache 0.5.22 (flags, Rust tree core, layouts, IO kernels, load-back admission, hybrid state pools, storage tiers and prefetch), vLLM, LMCache, TensorRT-LLM and Mooncake equivalents, the papers, how to prove the tier worked, and its traps."
---

# The prefix cache: what the GPU pools hold, what they keep, who is admitted, and the host tier behind them

Reference cards: `techniques --skill serving-cache` lists techniques the field has worked out in this layer, GPU pools and host tier, one card each; `techniques --signal <id>` (for example `map.thrash`, `cache.other_loss`, `log.state_pool`) lists the cards of every skill that move a measured loss. Look one up when the profile names its loss: a card that matches is a head start (where the code is, how to measure it, its bound, when it fails), and a cache design no card holds is as valid.

cost: about 4k tokens to read; the three scripts in `scripts/` (this skill's folder) read a config, a server log and a result directory in seconds, no GPU; proving a cache change takes a paired traffic run.
skip when: `scripts/reuse_distance.py` on the last run shows almost no lost hits (cached close to reusable) and the pools are not full: the cache is not what binds.

## What the layer decides, and how it reaches the reward

A hit skips prefill: the request's TTFT falls by its lost tokens over the prefill rate, and the GPU time freed
serves more load. On agentic traffic, where most prompt tokens repeat an earlier prompt, the cache decides how much
prefill exists at all. Five decisions are made here, each by a general default:

1. **How much memory** the pools get (weights, then a reserve for activations and graphs, then KV and state).
2. **How it is split** between per-token KV and per-request recurrent state on a hybrid.
3. **What is inserted** into the prefix tree (prompt, output, state checkpoints, at which positions).
4. **What is evicted** when an allocation needs room (recency by default).
5. **Who is admitted** against evictable cache (evictable tokens count as free).

A hit is billed at the task's cached-input price (read `/engagement/instruction.md`). Its value is the GPU time it
frees, spent on more load, not the request's own bill.

## The arithmetic: `scripts/kv_bytes.py`

```
cell (bytes/token) = n_kv_heads x (k_head_dim + v_head_dim) x n_full_attention_layers x dtype_bytes
MLA:               = (kv_lora_rank + qk_rope_head_dim) x n_layers x dtype_bytes        (one latent, no factor two)
state (bytes/slot) = n_recurrent_layers x (conv_dim x (kernel - 1) x model_dtype + ssm_elems x ssm_dtype)
   gated delta: conv_dim = Hv*Dv + 2*Hk*Dk, ssm = Hv*Dv*Dk;  Mamba2: conv_dim = H*P + 2*G*N, ssm = H*P*N
break-even         = state / cell tokens: a request shorter than that pays more for state than for KV
```

KV is per token, so it caps tokens in flight plus tokens cached; state is per request (and per checkpoint), so it
caps concurrency and cached resume points. On a hybrid, a free KV pool beside full state slots is the state pool
binding, and raising `--max-running-requests` changes nothing (it clamps silently). Depth and kv-head count set the
cell, not parameter count. `python3 scripts/kv_bytes.py $MODEL_PATH/config.json` prints both and checks them
against the boot log lines.

## Read the run before choosing: three scripts

    python3 skills/serving-cache/scripts/pool_headroom.py /workspace/logs/server.log
    python3 skills/serving-cache/scripts/reuse_distance.py RESULT_DIR --pool-tokens <#tokens from the boot log>
    python3 skills/serving-cache/scripts/kv_bytes.py $MODEL_PATH/config.json

- `pool_headroom.py`: bytes per token and per slot as allocated, free memory after the last graph capture (the
  budget no pool uses), token and state usage p95, slots per running request, and the hit rate the log reports.
- `reuse_distance.py`: per request, the prefix an earlier request had already prefilled (exact from the replay's
  `sessions.jsonl.gz`: a prompt is its base's first `keep` blocks plus `add` new ones) against the `cached_tokens`
  served. It splits lost hits into granularity (at most `--grain` tokens: page, state grid) and eviction or missing
  state (more), replays the accesses through a token-weighted LRU stack (leaves before ancestors), and prints the LRU
  hit share at pool sizes around yours, the idle gap between a prefix's last use and its reuse, and the prompt
  tokens locked by requests in flight.
- `roofline run M<k>` gives the cache model's three losses: capacity (infinite over Belady), policy (Belady over
  LRU), other (LRU over measured: slots, retraction, order, granularity).

## Decision table: measured signal to technique

| what the run shows | it means | card (`techniques show "..."`) |
|---|---|---|
| lost hits large, LRU at the pool size would also miss them, cache.capacity_loss dominant | the working set does not fit | "Pool size from the reserve, not the fraction"; the host tier (host-tier.md) "Demote instead of drop" |
| free memory after capture well above the margin a long prefill needs | budget no pool uses | "Pool size from the reserve, not the fraction" |
| LRU at the pool size hits what the run lost; cache.policy_loss above a point | order, not capacity | "Eviction order by value, not recency"; "Tail-optimized eviction ..." |
| lost hits come back after a short idle gap (tool call) | a pause evicted the session | "Time-to-live hold for a session between turns" |
| hybrid: lost hits with KV resident, log.state_pool near 1, cache.other_loss | states evicted or never saved there | "Recurrent-state eviction by replay distance"; "State checkpoints where the next request diverges" |
| hybrid: state usage near 1, token usage low, queue with batch under cap | split wrong | "State pool and KV pool: split by arithmetic or one elastic arena" |
| many requests lose a few hundred tokens each | page or state grid | "Page size, and partial-page reuse by copy"; checkpoint card |
| hit length short by one page only with speculation on | draft drops the tail block | "Keep the tail block of a hit under speculative decoding" |
| hit dips after admission bursts, evicted tokens spike | admission spends the cache | "Admission that prices what it evicts"; serving-scheduler "Cache-aware admission order" |
| scheduler thread busy in tree calls, GPU waiting | tree cost on the critical path | "Prefix-tree cost on the scheduler thread" |
| outputs never re-sent, tree full of answers | pollution | "Cache only what a later prompt can match" |

Two levers do different things when the working set does not fit: **grow the pool** (reserve, split, a host tier)
makes a cold session warm; **schedule around it** (serving-scheduler) only protects the other lanes' TTFT.

## Worked arithmetic: pricing a change before building it

Take the symbols from the scripts, not from this page:

```
spare GB S (pool_headroom)        -> dN = S x 2^30 / cell tokens (a draft pool sized to the same tokens adds its cell)
LRU hit share h(N), h(N+dN)        -> reuse_distance --pool-tokens N, then N+dN
reusable tokens R over window W    -> reuse_distance header
prefill rate r (uncached, long)    -> roofline run, or the log's input throughput on long chunks
prefill saved      dP = (h(N+dN) - h(N)) x R          GPU seconds freed = dP / r   (share of W = dP / (r W))
TTFT of a request that now hits    falls by its lost tokens / r
```

e.g. with W = 900 s, R = 40M tokens, h rising from 0.95 to 0.99 and r = 8k tokens/s: dP = 1.6M tokens, 200 s
of prefill, 22% of the window, which is the most the change can give, and only if prefill is on the critical
path (map.cold_prefill and map.thrash shares). A loss the LRU curve does not explain (other_loss) is not bought by
memory. For a policy change, the bound is map.thrash x policy_loss / (policy_loss + capacity_loss).

## SGLang 0.5.22 as installed

Verify a flag before planning on it (`python3 -m sglang.launch_server --help`, `grep -rn` the field in
`/ref/sglang`; the records' failures.md W15). On older pins re-check every line.

- **Tree.** Every model routes to `UnifiedRadixCache` (mem_cache/unified_radix_cache.py): one token-keyed tree, with
  FULL, SWA and MAMBA components validating each match. The tree core is Rust by default
  (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND`), Python when a feature needs it (the boot log says why).
- **Eviction.** `--radix-eviction-policy` lru (default), lfu, slru, priority, tlru; `--radix-eviction-policy-config`
  for slru's `protected_threshold` and tlru's `threshold` and `next_prompt_estimate`. States have their own LRU and can
  leave a node (tombstone) while its KV stays; `--mamba-max-states-per-path` caps states per path.
- **Sessions.** `--enable-session-radix-cache`: requests carrying a body `session_id` get soft references, evicted
  last; `/close_session` drops them. Python core only.
- **Pools.** `--mem-fraction-static` (default from `512 + 1.5 MB x chunk tokens + graph reserve`, at least 10 GB on a
  large GPU: arg_groups/memory_hook.py), `--max-total-tokens`, `--page-size`, `--max-mamba-cache-size`,
  `--mamba-full-memory-ratio` (0.9 when unset), `--enable-unified-memory` (one arena, experimental, refuses some
  backends and draft shapes), `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING`.
- **Hybrid checkpoints.** `--mamba-radix-cache-strategy` auto, no_buffer, extra_buffer, extra_buffer_lazy. Slots per
  running request: extra_buffer 5, lazy 4, no_buffer 3 (one less for the first two with
  `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`; `kv_cache_configurator.py`), plus one per draft token unless ReplaySSM spec
  verify is on (serving-specialize). extra_buffer saves a state at each extend's end aligned to lcm(model chunk,
  page) and every `--mamba-track-interval` (256) tokens of decode; a branch point is saved when a hit's KV runs past
  the last state (`mamba_branching_seqlen`). no_buffer needs page 1. `auto` resolves in arg_groups/overrides.py: read
  the boot log for what ran.
- **Observability.** `--enable-cache-report` (cached tokens in usage), `--enable-metrics`: `sglang:cache_hit_rate`,
  `sglang:evicted_tokens_total`, `sglang:kv_evictable_tokens`, `sglang:mamba_usage`, `sglang:num_retracted_reqs`. Log
  lines: `Prefill batch ... #cached-token`, `Decode batch ... token usage ... mamba usage`.
- **Raising a throughput knob shrinks the cache.** Chunk size, the decode graph ladder and a draft model come out of
  the same budget before KV is sized; capture happens after, so a split that boots can still fail at the last
  capture or on the first long prefill (the records' failures.md W5).

## State of the art, exact reuse only

| work | mechanism | what to take |
|---|---|---|
| RadixAttention (SGLang, arXiv:2312.07104) | token radix tree, LRU over leaves, cache-aware order | what runs here by default |
| Unified radix cache (LMSYS blog 2026-08-11) | one tree, per-component validity, tombstones, session references | already installed; session refs need an id the traffic does not send |
| Unified memory (LMSYS blog 2026-11-11) | KV and state grow from two ends of one arena | the split follows load; experimental |
| vLLM APC (docs: design/prefix_caching) | block hash of parent hash + tokens + extra keys; free queue evicts a request's last block first | O(blocks) match; tail-first eviction |
| vLLM hybrid manager, #45845, #53945, #61589 | state cached at block boundaries; one state per retention interval; a state at the shared-prefix junction; lookahead hashes keep the tail block under EAGLE/MTP | fewer, better-placed states |
| TensorRT-LLM KV reuse (docs, NVIDIA blog) | per-token-range priority 0-100 with a duration, decode priority, partial-block reuse by copy, cache events | TTL priorities; partial pages |
| llama.cpp server (tools/server/README.md) | per-slot prompt cache, host-RAM cache of idle slots | `--cache-reuse` shifts KV to a new position: not exact (below) |
| Marconi (arXiv:2411.19379, MLSys 2025) | admit states only at likely resume points; evict by compute saved per byte | checkpoint admission |
| SegLen (Abdelfattah lab blog) | evict states by replay distance to the nearest state + recency, in SGLang | model-agnostic state eviction |
| T-LRU (arXiv:2510.15152) | evict history past what the next turn needs under the TTFT budget | installed as `tlru` |
| Continuum (arXiv:2511.02230), InferCept (arXiv:2402.01869) | hold a paused agent's KV for a TTL from reload cost; keep vs discard vs swap by memory x time waste | tool-call holds |
| KVFlow (arXiv:2507.07400), PBKV (arXiv:2605.06472), CacheScout (arXiv:2608.14624) | eviction by predicted next activation of each agent: from a step graph, predicted, or learned online | subagent-aware eviction |
| Jenga (arXiv:2503.18292) | LCM page allocator for mixed per-layer sizes, per-layer eviction | hybrid page layout |

Numbers in these sources are their authors', on their models and GPUs: price a design with the arithmetic above.

## The exactness boundary

Allowed: anything that reuses the tensors the model computed for the same tokens at the same positions, and any
choice of what to keep, evict, admit or recompute (prefix caching, paging, eviction policy, holds, checkpoint
placement, recompute). Forbidden whatever the tests say: dropping KV the model would attend to (H2O, SnapKV,
StreamingLLM, Scissorhands), loading only part of it (Quest-style sparsity), non-prefix reuse that shifts KV to a new
position or blends it (llama.cpp `--cache-reuse`, CacheBlend arXiv:2405.16444: the reused KV was computed with a
different prefix), KV below the precision the reference launch uses (fp8 KV only where it already runs fp8).
Also forbidden: recurrent state below `mamba_ssm_dtype` (`--mamba-ssm-dtype bfloat16` is forbidden),
`--enable-int8-mamba-checkpoint` (forbidden), `--enable-mamba-cache-stochastic-rounding` (forbidden), per-layer
mixed KV precision. A state taken at another position or dtype is not a replacement for the exact one.

Prefix caching is value-exact but changes chunk boundaries and batch composition, so low-order bits can differ
from a cold run (the records' failures.md W1); greedy outputs should match the reference on the probes.

## Verify a cache change

- See it run: a log line or counter that fires only on the new path (`ARMED:`), and `#cached-token` moving where the
  scripts said it would.
- Parity: `echo-check` after any cache or state change; greedy outputs on a warm server equal those of a cold one on a
  few long sessions (send the same request twice, compare tokens); behaviour tests on the version you keep.
- Measure, as the design's paired check: a short paired window of the task's traffic under load against the parent
  (`explore verify ... --route load`, then `quick-check`), or a paired full-window traffic run (`--route traffic`); read run.cache_hit,
  `reuse_distance.py` lost tokens, log.state_pool and log.retractions beside income, at the heaviest dev session
  (the records' failures.md W2).

## Failure modes

The measured cases behind these are in the records (`explore negatives cache`; `explore examples --layer cache`).

- A pool that is not full and a cache that thrashes look alike from outside: the "free" memory is evictable cache
  being churned (`reuse_distance.py` shows the loss, `pool_headroom.py` the usage).
- The working set is the prefixes of every session in flight plus the one that just finished: at load c=N it is
  N+1 prefixes contending, and a second session that does not fit runs cold on every turn.
- `#cached-token: 0` with speculation on a hybrid can be no free slots for checkpoints, not a speculation bug: count
  slots per running request (records: W3).
- Host-memory and pool sizes taken from the machine, not the cgroup (records: W4); no headroom after capture (W5).
- A request cap raised without slots behind it clamps silently: no change in the run is not a verdict on the design.
- A Python eviction strategy does not run while the Rust tree core takes the policy by name: the boot log's `Tree Core:`
  line says which core serves.

## Retrieve more

```bash
techniques --skill serving-cache ; techniques --signal cache.other_loss ; techniques show "Time-to-live hold"
refs grep "def get_priority" --repos sglang,vllm            # eviction strategies
refs grep "mamba_branching_seqlen|prepare_for_caching_req" --repos sglang
refs grep "retention_interval|reachable_block_mask|lookahead" --repos vllm
refs grep "session_ref|SessionRef" --repos sglang,deepinfer
prsearch search "mamba prefix cache checkpoint"; prsearch search "radix eviction policy"; prsearch search "unified memory pool"
grep -rn "radix_eviction_policy\|enable_session_radix_cache\|mamba_max_states_per_path" /ref/sglang/python/sglang/srt/arg_groups/
grep -n "def \(_evict_device_next_node\|evict_component\|_select_finished_checkpoint\)" /ref/sglang/python/sglang/srt/mem_cache/unified_cache/components/mamba.py
grep -n "def \(match_prefix\|insert\|evict_for_alloc\|checkpoint_into_tree\)" /ref/sglang/python/sglang/srt/mem_cache/unified_radix_cache.py
grep -n "def _profile_available_bytes\|def _handle_max_mamba_cache\|MAMBA_CACHE_SIZE" /ref/sglang/python/sglang/srt/mem_cache/kv_cache_configurator.py
grep -n "def owned_kv_len\|mamba_branching_seqlen" /ref/sglang/python/sglang/srt/managers/schedule_batch.py
```

Record what you find and what failed in `explore` (`explore fact ... --from`, `explore fail ... --cause`), including
"the cache lost nothing here": it stops the same test at hour eight.

Verified against the SGLang v0.5.22 clone on 2026-11-20: every flag, env var, function and log line named above.

## The host tier behind the GPU pool (host-tier.md)

When `scripts/reuse_distance.py` puts the lost hits beyond the GPU pool, or `cache.capacity_loss` is the largest cache loss
while host DRAM sits idle, the next design is a second prefix tier in host memory. `host-tier.md` beside this page is that
part of the layer whole: the load-versus-recompute break-even from the measured link and prefill rates
(`scripts/breakeven.py`), write-through versus write-back capacity, the two-tier replay of this run's block chains
(`scripts/tier_sim.py`), the tier's own counters (`scripts/hicache_metrics.py`), SGLang HiCache as 0.5.22 ships it, the
other engines' tiers and the papers, and how to prove the tier worked. Its cards are in this skill's `techniques.md`
(`techniques --skill serving-cache --stage cache`, or `techniques host tier`).
