# Techniques: the GPU cache

Each entry is one mechanism that changes what the GPU pools keep, how they are laid out, or who is admitted against them. Look one up with `techniques --signal map.thrash` or `techniques show "<name>"`. None lowers precision or drops KV the model would attend to. Scripts named `scripts/...` are in this skill's folder; none needs a GPU. Session holds beside a host tier, and host-tier eviction, are in the host tier's catalog (`techniques-host-tier.md` beside this file); queue order by cached prefix is in serving-scheduler.

## Eviction order by value, not recency
- signals: cache.policy_loss, map.thrash, map.thrash_tokens, run.cache_hit
- stage: cache
- mechanism: replace the eviction sort key (last access) with value per byte: hits, rebuild cost (tokens to re-prefill, which grows with the prefix's depth because attention over it is quadratic), or session state. A strategy is a `get_priority(node)` returning a tuple; the tree drains the smallest first, leaves before ancestors.
- where: mem_cache/evict_policy.py (`EvictionStrategy`, `LRUStrategy` ... `TLRUStrategy`, `SLRUStrategy`), `_EVICTION_POLICY_FACTORIES` in mem_cache/utils.py, `--radix-eviction-policy` {lru, lfu, slru, priority, tlru} and `--radix-eviction-policy-config`. The default tree core is Rust (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND`, rust_tree_core/adapter.py) and takes the policy by name: a new Python strategy runs only with the Python core (`=python`; the boot log says `Using the Python TreeCore`) or a Rust port. Upstream docs list `state_cost` and `joint_lru`, absent from 0.5.22: a backport.
- measure: `roofline run M<k>` cache.policy_loss (Belady over LRU). Before building, `scripts/reuse_distance.py RESULT_DIR --pool-tokens N`: if LRU at the pool size already hits nearly every reusable token, the losses are not order.
- bound: map.thrash x policy_loss / (policy_loss + cache.capacity_loss); capacity_loss is out of reach of any order.
- fails: when the working set does not fit (capacity_loss dominates); a key that needs data the node lacks (session, turn) adds a field to every node and its insert and split paths, in both tree cores.
- sources: https://docs.sglang.io/docs/advanced_features/radix_eviction_policy ; https://arxiv.org/abs/2411.19379 ; https://developer.nvidia.com/blog/introducing-new-kv-cache-reuse-optimizations-in-nvidia-tensorrt-llm/

```bash
grep -n "class .*Strategy\|def get_priority" /ref/sglang/python/sglang/srt/mem_cache/evict_policy.py
grep -n "_EVICTION_POLICY_FACTORIES" -A8 /ref/sglang/python/sglang/srt/mem_cache/utils.py
grep -n "Using the Python TreeCore\|radix_eviction_policy" /workspace/logs/*.log | head
```

## Tail-optimized eviction with parameters from the run
- signals: run.ttft_p90, map.thrash, cache.policy_loss
- stage: cache
- mechanism: T-LRU keeps only the part of a conversation's history its next turn needs to prefill inside the TTFT budget: tokens beyond `L + next_prompt_estimate - threshold` are evicted first, then plain LRU. It spends the pool on the turns that set the p90, not on hit rate. Exact: it changes which prefix is recomputed, never what is computed.
- where: `TLRUStrategy` in mem_cache/evict_policy.py, `--radix-eviction-policy tlru --radix-eviction-policy-config '{"threshold": T, "next_prompt_estimate": Q}'` (tokens; `threshold > next_prompt_estimate`, checked in arg_groups/kv_cache_hook.py).
- measure: T = TTFT budget x measured uncached prefill tokens per second; Q = mean uncached suffix per warm turn (below). Paired AgentX run: run.ttft_p90 must fall while run.cache_hit may fall too.
- bound: the share of TTFT-p90 requests whose re-prefill exceeded T tokens; nothing for turns already under budget.
- fails: T taken from another engine version or load is a constant tuned elsewhere; on traffic whose cost is decode, a lower hit rate costs prefill throughput for no TTFT gain.
- sources: https://arxiv.org/abs/2510.15152 ; https://docs.sglang.io/docs/advanced_features/radix_eviction_policy

```bash
python3 - RESULT_DIR <<'EOF'   # Q from the run; T needs your measured prefill rate and TTFT budget
import json, sys
r = [x for x in json.load(open(sys.argv[1] + "/details.json"))["records"] if x.get("ok") and not x.get("primer")]
warm = [x["input_tokens"] - x["cached_tokens"] for x in r if x["cached_tokens"] > 0]
print("next_prompt_estimate ~", sum(warm) // max(len(warm), 1), "tokens over", len(warm), "warm turns")
EOF
```

## Time-to-live hold for a session between turns
- signals: map.thrash, map.thrash_tokens, run.cache_hit, cache.other_loss
- stage: cache
- mechanism: an agent's turn ends, a tool runs, and the next turn re-sends the prefix plus a suffix. Keep the finished turn's prefix ahead of unreferenced entries for a time-to-live, then release it, so a burst of other sessions cannot evict it during the pause. Continuum sets the TTL per call from reload cost and the queueing eviction would cause; InferCept prices keeping against discarding as memory x time (keep: `T_pause x C x M`; discard: `T_fwd(C) x (C + C_other) x M`). The traffic carries no session id: derive one on the server (the first branch node a request matched, or the prompt's leading tokens).
- where: `--enable-session-radix-cache` (unified_cache/session_ref_tracker.py; soft references, eviction takes unreferenced first) reads `session_id` from the request body; it forces the Python tree core. The TTL and the derived id are the build: set `req.session_id` in the tokenizer or scheduler, expire references on a timer.
- measure: `scripts/reuse_distance.py RESULT_DIR` prints the idle gap between a prefix's last use and its reuse, and the reuse tokens a TTL at its p50 and p90 covers; compare with lost_evicted_tokens.
- bound: thrash tokens whose idle gap is under the TTL; the hold costs held tokens x TTL of pool, taken from admission.
- fails: holds larger than the pool push eviction onto other sessions or retract (log.retractions); serving-specialize's tool-gap card is the same knob, priced there from the gap distribution.
- sources: https://arxiv.org/abs/2511.02230 ; https://arxiv.org/abs/2402.01869 ; https://docs.sglang.io/docs/advanced_features/session_radix_cache

```bash
python3 skills/serving-cache/scripts/reuse_distance.py /workspace/runs/M12 --json | python3 -c \
  "import json,sys; d=json.load(sys.stdin); print(d.get('idle_gap_s'), d.get('ttl_hold'), d['lost_evicted_tokens'])"
```

## Recurrent-state eviction by replay distance
- signals: log.state_pool, cache.other_loss, map.thrash, run.cache_hit
- stage: cache
- mechanism: on a hybrid tree a node holds KV (small per token) and maybe a state (one slot, the size of thousands of KV tokens). States are evicted apart from KV, leaving a tombstone node whose KV still matches but from which nothing resumes: reuse stops at the deepest node with a state. Rank states by the tokens a request would replay to the nearest ancestor state (SegLen) or by compute saved per byte (Marconi), plus recency, instead of a separate LRU.
- where: `evict_component`, `_evict_device_next_node` and `_evict_excess_path_states` in mem_cache/unified_cache/components/mamba.py (its own LRU list); `--mamba-max-states-per-path` (cap on states per root-to-leaf path, the shallowest interior ones go, KV stays).
- measure: log.state_pool near full with log.kv_pool well below; per lost hit, cached tokens against the reusable prefix (`scripts/reuse_distance.py`): a large loss with KV resident is a missing state.
- bound: cache.other_loss x the share of misses that happen with KV resident; SegLen's authors report -51% mean TTFT against LRU on agent traces with one hybrid on one GPU (their blog), not a target.
- fails: when states are sparse every hit replays long spans; a policy that ignores the session's next turn keeps deep states nobody resumes from.
- sources: https://abdelfattah-lab.github.io/blogs/seglen/ ; https://arxiv.org/abs/2411.19379 ; https://www.lmsys.org/blog/2026-08-11-unified-radix-cache

## State checkpoints where the next request diverges
- signals: cache.other_loss, map.thrash_tokens, log.state_per_request, run.cache_hit
- stage: cache
- mechanism: a state resumes only at the position it was saved. Stock `extra_buffer` saves one at the end of each extend (aligned down to lcm(model chunk, page)) and every `--mamba-track-interval` tokens in decode, and records a branch point when a request's KV hit runs past the last state (`mamba_branching_seqlen`), so its prefill saves the state there for the next one. What remains: the position where the next turn will diverge is usually just before the prompt's tail (the generation prompt), and decode-time states are useless when the next prompt does not contain this answer. Save one there; skip grid states no request resumes from (Marconi admits only likely resume points).
- where: `prepare_for_caching_req`, `_select_finished_checkpoint`, `finalize_match_result_in_tree_core` in unified_cache/components/mamba.py; the track mask in managers/schedule_batch.py (`mamba_branching_seqlen`); `mamba_checkpoint_grid` in runtime_context.py.
- measure: `scripts/reuse_distance.py`: `lost to granularity` per request against the grid, and lost hits larger than the grid with KV resident; `explore map` map.thrash_tokens on hybrid runs.
- bound: lost granularity tokens plus the missing-state share of map.thrash_tokens; each extra state costs a slot (log.state_per_request).
- fails: a state taken at a position the key cannot name (off the grid, past the prompt) is never matched; speculative and overlap paths must keep the ping-pong slot logic (#43029 fixed a wrong-state resume).
- sources: https://arxiv.org/abs/2411.19379 ; https://github.com/vllm-project/vllm/pull/53945 ; https://github.com/vllm-project/vllm/pull/45845 ; https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/

## State pool and KV pool: split by arithmetic or one elastic arena
- signals: log.state_pool, log.kv_pool, log.queue, map.warm_wait, log.retractions
- stage: memory
- mechanism: concurrency is capped by state slots, cached tokens by KV. Size slots as target running requests x slots per request (+ draft slots) + the checkpoints you want cached, and give the rest to KV; or let one byte arena grow KV from one end and state from the other (`--enable-unified-memory`, experimental) so the split follows the load.
- where: `--max-mamba-cache-size`, `--mamba-full-memory-ratio` (0.9 when unset), `_handle_max_mamba_cache` and `MAMBA_CACHE_SIZE_MAX_RUNNING_REQUESTS_RATIO` in mem_cache/kv_cache_configurator.py; `--enable-unified-memory`, `--enable-page-major-kv-layout`, mem_cache/unified_memory_pool.py (startup refuses unsupported backends and draft shapes: read the refusal).
- measure: `scripts/pool_headroom.py server.log`: slots per running request, state and token usage p95; `scripts/kv_bytes.py config.json` for slot = N tokens. Wrong split: state usage near 1 with token usage low, or the reverse with retractions.
- bound: the warm_wait share while state is full; the KV given up is slots x slot bytes / cell bytes. The LMSYS post reports up to +26% on one hybrid at long input (vendor, one GPU), not a target.
- fails: more slots shrink cached tokens and can turn a queue loss into thrash; never buy slots with a lower state dtype.
- sources: https://www.lmsys.org/blog/2026-11-11-unified-memory ; https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/ ; https://arxiv.org/abs/2503.18292

```bash
python3 skills/serving-cache/scripts/kv_bytes.py $MODEL_PATH/config.json --pool-gb 40 --slots 200
python3 skills/serving-cache/scripts/pool_headroom.py /workspace/logs/server.log
```

## Pool size from the reserve, not the fraction
- signals: log.kv_pool, cache.capacity_loss, map.thrash, log.state_pool
- stage: memory
- mechanism: pools get what is left after weights and a reserve for activations and graphs that is a heuristic (`512 + 1.5 MB x chunk tokens + graph reserve`, at least 10 GB on a large GPU). What is still free after the last capture is budget no pool uses. Raise `--mem-fraction-static` (or size state explicitly) by the measured spare minus a margin for the longest prefill; or size KV after capture (`SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1`, not for MLA or every hybrid path).
- where: `_profile_available_bytes` in mem_cache/kv_cache_configurator.py, the reserve in arg_groups/memory_hook.py (`reserve_for_graph_mb`), `post_capture_kv_sizing_planned` in arg_groups/overrides.py; boot lines `Memory pool end` and `CUDA graph end ... avail mem`.
- measure: `scripts/pool_headroom.py`: free after capture and the tokens or slots it buys; `scripts/reuse_distance.py --pool-tokens N`: the LRU hit share at the larger pool.
- bound: LRU hit share at (pool + spare tokens) minus at pool, times reusable tokens, as prefill no longer paid.
- fails: no margin OOMs mid-run on a long prefill or a lazily compiled kernel (the records' failures.md W5): one prefill of the longest prompt first.
- sources: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/kv_cache_configurator.py ; https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/memory_hook.py

```bash
grep -E "Load weight end|Cache is allocated|Memory pool end|CUDA graph end|max_total_num_tokens=" /workspace/logs/server.log
```

## Admission that prices what it evicts
- signals: map.thrash, map.warm_wait, run.ttft_p90, cache.policy_loss
- stage: queue
- mechanism: evictable cache counts as free capacity at admission, so admitting a request silently deletes prefixes queued or paused requests will hit. Price it: tokens it evicts x their re-prefill cost against the queueing its deferral costs, InferCept's memory-time waste; defer, never refuse.
- where: `PrefillAdder` and `add_one_req` in managers/schedule_policy.py (`rem_total_tokens` counts evictable), `evict_for_alloc` in mem_cache/unified_radix_cache.py; `sglang:kv_evictable_tokens` and `sglang:evicted_tokens_total` on `/metrics` (`--enable-metrics`).
- measure: evicted tokens per admission burst (`/metrics` sampled each second) against hits lost in the next minute (`scripts/reuse_distance.py` worst list, by time).
- bound: thrash tokens evicted by admissions whose own hit was low; zero when the pool holds the working set.
- fails: deferral raises warm_wait and starves cold primers (the records' failures.md W7); the price must come from live occupancy, not a constant.
- sources: https://arxiv.org/abs/2402.01869 ; https://arxiv.org/abs/2312.07104

```bash
curl -s localhost:${PORT:-8000}/metrics | grep -E "^sglang:(evicted_tokens_total|kv_evictable_tokens|cache_hit_rate|num_retracted_reqs)"
```

## Page size, and partial-page reuse by copy
- signals: map.uncached_tokens, run.cache_hit, kernel.kv_metadata, step.schedule_cpu
- stage: cache
- mechanism: a match stops at a page boundary: a page of p loses up to p-1 tokens per hit. A page of 1 is exact but makes index tables and metadata per token; a larger page is what some backends and transfers want. Partial reuse keeps the large page and matches inside the last one by copying its matched tokens into a new page (TensorRT-LLM's copy on partial reuse).
- where: `--page-size`, `page_aligned_len` and the key paging in mem_cache/unified_radix_cache.py, the allocator in mem_cache/allocator/; on a hybrid the state grid is lcm(chunk, page) (`mamba_checkpoint_grid`).
- measure: `scripts/reuse_distance.py`: `lost to granularity` tokens; kernel.kv_metadata and step.schedule_cpu for the cost of a smaller page.
- bound: about (p-1)/2 tokens per hit as a share of map.uncached_tokens; usually small beside thrash.
- fails: the attention backend may want a minimum page; `no_buffer` needs page 1 and `extra_buffer` a track interval that is a multiple of the page.
- sources: https://nvidia.github.io/TensorRT-LLM/latest/features/kvcache.html ; https://arxiv.org/abs/2309.06180 ; https://github.com/vllm-project/vllm/issues/40696

## Keep the tail block of a hit under speculative decoding
- signals: map.uncached_tokens, run.cache_hit, log.accept_len
- stage: cache
- mechanism: a draft head writes its KV at the last position of a block using the token that follows, so engines drop the last matched block of a hit. Hash the following token into the block key, and the tail is reused when it matches and reads the same draft KV a cold run would.
- where: `match_prefix` and key construction in mem_cache/unified_radix_cache.py, the draft pool (mem_cache/unified_draft_pool.py); vLLM's version is in its block hash.
- measure: with speculation on, matched length against the reusable prefix, minus the page (`scripts/reuse_distance.py` granularity loss, with and without the draft).
- bound: one page per hit as a share of map.uncached_tokens.
- fails: only with a draft that writes KV; if draft KV is not cached with the prefix the tail is recomputed anyway.
- sources: https://github.com/vllm-project/vllm/pull/61589 ; https://github.com/vllm-project/vllm/pull/53945

## Prefix-tree cost on the scheduler thread
- signals: step.schedule_cpu, thread.scheduler, hw.cpu_thread, map.warm_wait
- stage: host
- mechanism: match, insert, split, lock and evict run on the scheduler thread for every waiting and finishing request, and long prompts make them long walks. The stock fix is the Rust tree core; a block-hash table (hash of parent hash and tokens to block) makes a match O(blocks) lookups with no node splitting. Neither changes what is retained.
- where: rust_tree_core/adapter.py, `create_tree_core` and the fallback reasons in unified_cache/tree_core_registry.py; `match_prefix`, `insert`, `_evict` in mem_cache/unified_radix_cache.py; serving-runtime's card on matches kept for waiting requests.
- measure: py-spy on the scheduler (thread.scheduler) shows tree frames; the boot log names the core. If tree frames are not in the profile this does nothing.
- bound: the scheduler-thread share in tree calls, while the GPU waits on the thread (step.busy below 1).
- fails: features that force the Python core (session references, custom components) bring the cost back; hit rates are equal for exact keys.
- sources: https://www.lmsys.org/blog/2026-08-11-unified-radix-cache ; https://docs.vllm.ai/en/latest/design/prefix_caching/

```bash
grep -n "_rust_fallback_reason" -A14 /ref/sglang/python/sglang/srt/mem_cache/unified_cache/tree_core_registry.py | grep return
py-spy dump --pid "$(pgrep -f '[s]glang::scheduler' | head -1)" | grep -E "tree_core|radix|match_prefix|_evict" | head
```

## Cache only what a later prompt can match
- signals: map.thrash, cache.capacity_loss, log.kv_pool, run.cache_hit
- stage: cache
- mechanism: a finished request's prompt and output are inserted into the tree. When later prompts never contain the generated answer (check it: no cached length ever exceeds the previous prompt), the output nodes and a hybrid's decode-time state only take pool and slots. Insert the prompt only; SGLang already does this for reasoning output under `--strip-thinking-cache`. Probation for one-shot prefixes (`slru`) keeps a prefix seen once from displacing ones seen twice.
- where: `owned_kv_len` in managers/schedule_batch.py (prompt-only under strip_thinking_cache) and `release_kv_cache` in mem_cache/common.py; `SLRUStrategy` with `protected_threshold`.
- measure: from details.json, Σ output tokens of finished requests resident at once against the pool, and requests whose cached_tokens exceeds the base prompt (outputs that were reused). `scripts/reuse_distance.py` counts outputs as one-shot entries in its LRU distance.
- bound: resident output tokens / pool tokens, converted to hits by the LRU curve; small when outputs are short against prompts.
- fails: a client that does re-send answers (chat replay) loses those hits; a state saved at the prompt end must stay, or hybrids lose more than they gain.
- sources: https://docs.vllm.ai/en/latest/design/prefix_caching/ ; https://docs.sglang.io/docs/advanced_features/radix_eviction_policy

```bash
grep -n "strip_thinking_cache" /ref/sglang/python/sglang/srt/managers/schedule_batch.py /ref/sglang/python/sglang/srt/mem_cache/common.py
```

## Prefix-affine routing between engine instances on one device
- signals: run.cache_hit, map.thrash, map.warm_wait
- stage: queue
- mechanism: two engines on one GPU (serving-runtime) each hold half the pool; routing a session to whichever is idle makes both cache it and both miss. Route by the longest prefix each instance holds (an approximate tree per instance), balance only past a load threshold, as SGLang's router and Preble do.
- where: sgl-model-gateway in /ref/sglang (`--policy cache_aware`, `--cache-threshold`, `--balance-abs-threshold`, `--balance-rel-threshold` in bindings/python/src/sglang_router/router_args.py; newer docs rename them to affinity flags: read the pinned args).
- measure: per instance hit rate and pool use; the routing pays only when one instance's pool holds a lane's working set.
- bound: hits lost to duplicate residency: the prefix tokens cached on both instances.
- fails: one engine with the whole pool is what this must beat; two engines halve the pool and only pay through a host-side or batch-shape gain measured elsewhere.
- sources: https://arxiv.org/abs/2407.00023 ; https://docs.sglang.io/docs/advanced_features/sgl_model_gateway

The host tier's cards are in `techniques-host-tier.md` beside this file (`techniques --skill serving-cache` lists both).
