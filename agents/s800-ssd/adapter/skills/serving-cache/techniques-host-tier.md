# serving-cache: the host tier's techniques (host-tier.md)

The second half of serving-cache's catalog: a prefix tier in host memory behind the GPU pool. `techniques --skill serving-cache` lists these with the GPU cards.

## Demote instead of drop
- signals: cache.capacity_loss, map.thrash, map.thrash_tokens, run.cache_hit, run.ttft_p90
- stage: cache
- mechanism: when the GPU pool evicts a node that has a host copy, free its device pages and keep the node in the tree with only its `host_value`, so a later match is a host hit that costs a copy instead of a prefill. The returning turn's TTFT falls by its lost tokens over the prefill rate, and the freed prefill seconds serve load.
- where: `--enable-hierarchical-cache`; `init_hicache` and `_evict_device_leaf` in unified_radix_cache.py; `demote` in unified_tree_core.py and in rust/sglang-radix-tree/src/unified_tree_core.rs (the default core).
- measure: `serving-cache/scripts/reuse_distance.py RESULT_DIR --pool-tokens N`: lost hits at distances beyond N; then `scripts/tier_sim.py RESULT_DIR --device-tokens N --host-tokens H` gives the host-hit tokens a tier of size H would add, per write policy.
- bound: host-hit tokens / prefill rate in GPU seconds, minus their load time (host-hit tokens x cell / link), over the window; acts only while prefill is on the critical path (map.thrash share of request time).
- fails: no reuse after eviction; a host pool that holds no more than the device (inclusive write-through at ratio <= 1); first-time prefixes stay cold; pinned host RAM over the cgroup kills the server.
- sources: https://lmsys.org/blog/2025-09-10-sglang-hicache/ ; https://docs.sglang.io/docs/advanced_features/hicache_design ; https://arxiv.org/abs/2403.19708

```bash
# the host-to-device rate a load depends on (pinned, one large copy: an upper bound; run with the server stopped)
python3 - <<'P'
import torch,time
h=torch.empty(1<<30,dtype=torch.uint8).pin_memory();d=torch.empty_like(h,device='cuda')
for _ in range(2): d.copy_(h,non_blocking=True)
torch.cuda.synchronize();t=time.time()
for _ in range(10): d.copy_(h,non_blocking=True)
torch.cuda.synchronize();print(10*h.numel()/(time.time()-t)/1e9,"GB/s")
P
```

## Write policy: inclusive or exclusive tiers
- signals: cache.capacity_loss, map.thrash_tokens, hw.pcie, step.prefill_ms
- stage: cache
- mechanism: only an evicted, backed-up node can leave the host (`_is_host_leaf`). Write-through copies every node at insert, so the host also holds the device's copies (inclusive: max(N, H) distinct tokens); write-back copies only at eviction (exclusive: N + H) but blocks each eviction on its copy; selective copies at the second use. Pick by the capacity the run needs and the cost of the copy on the eviction path.
- where: `--hicache-write-policy`; `write_through_threshold` (1 for write_through, else 2) in `init_hicache`; `inc_hit_count_and_check_` (Rust) and `_inc_hit_count_and_check` (Python); `is_write_back` in `evict_device_leaf`.
- measure: `scripts/tier_sim.py` hit share per policy at the sizes you can afford; on a run with the tier, `scripts/hicache_metrics.py` dropped tokens by reason, eviction seconds and host pool use.
- bound: (hit share at N + H - hit share at max(N, H)) x input tokens / prefill rate, minus the eviction stall write-back adds (eviction_duration sum).
- fails: write-back loses device-only hybrid branch states (persisted under write-through only); selective drops prefixes evicted before their second use; inclusive write-through with H near N gains little.
- sources: https://docs.sglang.io/docs/advanced_features/hicache_design ; https://lmsys.org/blog/2025-09-10-sglang-hicache/

```bash
python3 skills/serving-cache/scripts/tier_sim.py RESULT_DIR --device-tokens N --host-gb G --log server.log --link-gbs X --prefill-tps R
```

## Batch write-back evictions
- signals: step.prefill_ms, step.schedule_cpu, map.thrash, hw.pcie
- stage: cache
- mechanism: under write-back each allocation-driven eviction walk copies each victim and waits for it (`writing_check(write_back=True)` synchronizes every ack) before freeing; many small evictions pay that wait each. Free at least a floor of tokens per eviction, so one wait covers a batch of victims.
- where: `_evict_components` and `_execute_and_commit_kv_backup` in unified_radix_cache.py; SGLANG_HICACHE_WRITE_BACK_MIN_EVICT_TOKENS in open PR #48047 (not in 0.5.22: port it).
- measure: `scripts/hicache_metrics.py`: eviction seconds and evicted tokens per window with write-back on; `sglang:eviction_duration_seconds` count is the number of passes.
- bound: eviction seconds over the window, times the share a floor removes (the PR's author: passes 1,288 to 582, eviction time about 190 s to 106 s; a maintainer's run: write-back wait -47%).
- fails: a floor larger than needed evicts more than needed and lowers the hit rate (the PR: a very large floor slowed the round by about 4%); no gain when evictions are few.
- sources: https://github.com/sgl-project/sglang/pull/48047

## Load-back overlapped with compute, layer by layer
- signals: run.ttft_p90, map.thrash, hw.pcie, run.decode_p10
- stage: prefill
- mechanism: issue the host-to-device copy per layer and let the forward wait per layer, so layer i+1 copies while layer i computes; only the first layer's copy and any excess of copy over compute are exposed. The wait holds the whole batch, so an exposed load also delays co-batched decodes.
- where: `ready_to_load_host_cache` -> `HiCacheController.start_loading` in managers/cache_controller.py; `LayerDoneCounter.wait_until` called from the pool's KV accessors in memory_pool.py.
- measure: `scripts/breakeven.py --layers L --suffix S`: exposed ms per prefix length; on a run, the TTFT of host-hit turns against device-hit turns of the same size, and `sglang:load_back_duration_seconds`.
- bound: exposed seconds per host hit x host hits, plus the same seconds on every request co-batched with them.
- fails: a short suffix (a small tool result) has little compute to hide a long prefix's copy; a load queued behind backups or a fence shows as TTFT, not as step time.
- sources: https://arxiv.org/abs/2403.19708 ; https://lmsys.org/blog/2025-09-10-sglang-hicache/

```bash
python3 skills/serving-cache/scripts/breakeven.py --log server.log --samples prefill.jsonl --suffix 1k --layers 48 --lengths 8k,32k,128k
```

## Compute and load in parallel (split the prefix)
- signals: run.ttft_p90, map.thrash, hw.pcie, hw.prefill_tensor
- stage: prefill
- mechanism: for a host hit whose copy is longer than its suffix compute, recompute the head of the prefix on the GPU while the tail loads, meeting where the two times are equal; the split point follows prefill rate over link rate per token. Recomputed KV is what a miss computes, so it is exact.
- where: the all-or-nothing load-back in `_load_back_transfers` and the check in schedule_policy.py ("must commit all promised FULL tokens or none"); vLLM caps a load with `max_load_tokens` and recomputes the rest.
- measure: `scripts/breakeven.py` ratio column: where recompute/load is above about 20, loading wins outright and a split buys little; a split pays only when the two are within a small factor (slow link, short cell, recurrent layers that must replay anyway).
- bound: t_load - t_split, with t_split = t_load x t_re / (t_load + t_re), per host hit whose load is exposed.
- fails: on a hybrid the head must be recomputed in order from a state at its start; chunk boundaries move, which changes batch composition.
- sources: https://arxiv.org/abs/2410.03065 ; https://docs.vllm.ai/en/latest/features/kv_offloading_usage/

## Load-aware admission of host hits
- signals: map.warm_wait, log.queue, run.ttft_p90, map.thrash
- stage: queue
- mechanism: a host hit is admitted only when the device has room for its whole host part plus extend and output reserve; under a full pool, a long host hit waits while short requests pass. Admit by the cost of waiting (its re-prefill if it times out, its queue time) against the pages it needs, evict cold device prefixes for it ahead of time, and place it in a batch whose compute hides its copy.
- where: `prepare_load_back` in mem_cache/prefill_budget.py; its call and `AddReqResult.NO_TOKEN` in managers/schedule_policy.py; `evict_for_alloc` inside `_load_back_transfers`.
- measure: queue time of requests whose match had a host part (single-request probe with `cached_tokens_details`, or queue time vs `log.queue` during host-hit bursts); `metrics_delta.py` (serving-scheduler) for queue against prefill time.
- bound: queue seconds of host-hit requests times their share of scored requests; plus exposed load moved under other compute.
- fails: reserving device room for a host hit evicts what other sessions would hit (serving-cache "Admission that prices what it evicts"); an order change on closed-loop lanes moves arrivals (the records' failures.md W10).
- sources: https://arxiv.org/abs/2508.18572 ; https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang

## Page-first host layout and a gather kernel
- signals: hw.pcie, step.prefill_ms, kernel.kv_metadata, run.ttft_p90
- stage: memory
- mechanism: the device pool stays layer-first; the host pool keeps a page's layers contiguous, and one gather/scatter kernel moves all scattered pages of an op instead of a memcpy per page, so each transfer is large enough to reach the link rate.
- where: `--hicache-mem-layout`, `--hicache-io-backend kernel|direct`, `resolve_layout_io_compatibility` (hicache_hook.py), `transfer_kv_per_layer_pf_lf` / `transfer_kv_all_layer_lf_pf` (pool_host/mha.py, kernels/aot/csrc/kvcacheio/transfer.cu), SGLANG_HICACHE_TMA_TRANSFER.
- measure: `scripts/hicache_metrics.py`: load-back and backup GB/s while copying against the link from `roofline`; under about half, the layout or IO backend limits the tier.
- bound: (bytes / achieved rate - bytes / link rate) x host hits that are exposed.
- fails: kernel IO uses SMs that the forward needs (vLLM measured its DMA path ahead of a custom kernel end to end); direct IO with page_first is rewritten to page_first_direct; changing the device layout changes the attention kernels' gather cost.
- sources: https://vllm.ai/blog/2026-01-08-kv-offloading-connector ; https://arxiv.org/abs/2508.18572 ; https://github.com/sgl-project/sglang/tree/main/python/sglang/srt/mem_cache/pool_host

```bash
curl -s localhost:$PORT/metrics > /workspace/m0.txt   # before the traffic run; again after it (m1.txt)
python3 skills/serving-cache/scripts/hicache_metrics.py /workspace/m0.txt /workspace/m1.txt --seconds 900
```

## Transfer bookkeeping off the scheduler thread
- signals: thread.scheduler, step.schedule_cpu, hw.cpu_thread, step.busy
- stage: host
- mechanism: every step the scheduler polls copy completions, merges queued ops, builds host and device index tensors and flushes pending backups on its own thread; write-back adds a blocking synchronize per eviction. Merge ops per step, keep index building on the GPU or a helper thread, and poll by event query instead of synchronize, so the GPU is not left waiting on the loop.
- where: `check_hicache_events`, `writing_check`, `loading_check`, `flush_pending_backups` (unified_radix_cache.py); `CacheOperation.merge_ops`, `_move_op_indices`, `start_writing` (managers/cache_controller.py).
- measure: `py-spy dump` / `serving-runtime` stage_clock.py with the tier on and off at the same load: scheduler-thread seconds in these frames; step.busy below 1 with them on the stack.
- bound: their share of the scheduler thread times the step time the GPU waits for it (step.busy gap).
- fails: on one GPU there is no TP all-reduce to remove; moving ack handling changes when locks are released, so a load can race a free (the open rollback fix #48049 shows how easily the lifecycle breaks).
- sources: https://lmsys.org/blog/2025-09-10-sglang-hicache/ ; https://github.com/sgl-project/sglang/pull/48049

## Host pool sizing from the cgroup and the working set
- signals: cache.capacity_loss, map.thrash_tokens, log.kv_pool, log.state_pool
- stage: memory
- mechanism: size the pinned pool from the memory that stays free for the whole run (the cgroup limit minus the client, tokenizer and later growth) and from the idle working set of the sessions alive, not from a ratio of the device pool; on a hybrid, size the state share from the sessions whose state must survive, since `--hicache-size` splits by device bytes.
- where: `--hicache-ratio`, `--hicache-size`, `--hicache-host-memory-fraction`; `auto_size_hicache` (hicache_auto_size.py), `_cgroup_memory_headroom` (host_memory.py), `host_memory_budget_bytes` (pool_host/base.py), `_split_hicache_size` (hybrid_pool_assembler.py).
- measure: `scripts/tier_sim.py`: idle working set p90 against N + H (write-back) or H (write-through); the cgroup and the boot log's headroom and auto-sizing lines below.
- bound: hit share added between the current H and the H that covers the idle working set p90 (tier_sim at both); extra GB beyond it buys nothing.
- fails: pinned memory cannot swap, so an overrun is an OOM kill; the pool is allocated at startup and counts against the ready timeout; host state slots scale with the device's (ratio x slots) unless sized apart.
- sources: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/hicache_auto_size.py ; https://docs.sglang.io/docs/advanced_features/hicache_design

```bash
cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory.current
grep -E "HiCache (memory headroom|auto-sizing)|hierarchical (KV host pool|Mamba cache)|smaller than the device pool" /workspace/logs/server.log
```

## Host-tier eviction by rebuild cost and session
- signals: cache.capacity_loss, map.thrash_tokens, cache.policy_loss
- stage: cache
- mechanism: when the host pool is full, evict the host leaf cheapest to rebuild or least likely to be asked for before its session's next turn, instead of the least recent, and evict a session's copies together so a returning turn finds its whole prefix. Pensieve ranks chunks by recompute cost over time since the conversation was last active, and drops a conversation's leading chunks first (cheapest to recompute, since attention cost grows with depth).
- where: `_evict_host_leaf` and the host LRU in unified_tree_core.py, `evict_host_leaf_` in the Rust core, `drive_host_eviction` (rust_tree_core/adapter.py), `evict_host` (unified_radix_cache.py).
- measure: host pool use near 1 with dropped tokens (`scripts/hicache_metrics.py`); replay the run's accesses with candidate keys (tier_sim's stack with a different order) and compare host hits.
- bound: the hit share between LRU and a perfect keep-set at the same H, times input tokens over the prefill rate.
- fails: needs the host pool to bind; with room any order is equal. Rebuild cost grows with depth (attention), so a key by tokens alone undervalues deep prefixes.
- sources: https://arxiv.org/abs/2312.05516 ; https://arxiv.org/abs/2507.07400 ; https://arxiv.org/abs/2411.19379

## Backup admission by predicted reuse
- signals: hw.pcie, cache.capacity_loss, map.thrash_tokens
- stage: cache
- mechanism: copy to host only what is likely to come back: the context of a main stream that will take another turn, not a finished subagent's last prompt or a one-shot answer. A per-node priority or a session flag replaces the hit-count threshold, so host room and D2H bandwidth go to prefixes with a future.
- where: `inc_hit_count_and_check_` (Rust) / `_inc_hit_count_and_check` (Python) decide the backup; TensorRT-LLM skips host offload under `secondary_offload_min_priority`; vLLM's `store_threshold` and `offload_prompt_only`.
- measure: from the session file, the share of host-copied tokens never hit again (tier_sim host-hit tokens against inserted tokens); dropped tokens by reason with the tier on.
- bound: host room freed by not copying never-reused prefixes, converted to hit share with tier_sim at the larger effective H.
- fails: agentic outputs are re-sent in the next turn, so skipping decode blocks (vLLM's default) loses them; a wrong prediction is a full re-prefill.
- sources: https://nvidia.github.io/TensorRT-LLM/1.2.0/features/kvcache.html ; https://docs.vllm.ai/en/latest/features/kv_offloading_usage/ ; https://arxiv.org/abs/2411.19379

## Prefetch the next turn's prefix before it arrives
- signals: map.warm_wait, run.ttft_p90, map.thrash, hw.pcie
- stage: queue
- mechanism: a session returns after a tool call with the same prefix; start its host-to-device load during the gap (from the gap model or the workflow's next step), so the load is done at admission. Stock SGLang prefetches only storage to host for queued requests; host to device starts at admission.
- where: `load_back` / `init_load_back` (unified_radix_cache.py) for the device side; `prefetch_from_storage`, `--hicache-storage-prefetch-policy`, `PrefetchOperation` (cache_controller.py) for storage to host.
- measure: TTFT minus queue time of host-hit turns (exposed load) and the gap distribution between a session's turns (`reuse_distance.py` idle_gap_s).
- bound: exposed load seconds x host hits, minus the device pages the prefetch holds early (they evict other sessions' prefixes).
- fails: a wrong guess spends device pages and link bandwidth and can evict a prefix about to be hit; `wait_complete` adds its wait to TTFT.
- sources: https://arxiv.org/abs/2507.07400 ; https://arxiv.org/abs/2403.19708

## Recurrent-state checkpoints in the host tier
- signals: cache.other_loss, map.thrash, log.state_pool, hw.pcie
- stage: cache
- mechanism: on a hybrid model a host KV hit is useless without the state at the match point. Back up the state checkpoints (turn ends, branch points) with their KV in a host state pool sized for the sessions that return, so a host hit resumes mid-context instead of re-prefilling from the last device state.
- where: `MambaPoolHost` (pool_host/mamba.py; page_first or page_first_direct only), `build_mamba_host_pool` (hybrid_pool_assembler.py), `has_host_value_only` and the forced load-back in unified_cache/components/mamba.py; load-back rollback fix in open PR #48049.
- measure: state bytes per slot from the boot log's `Mamba Cache is allocated` line (`breakeven.py` reads it): one state per host hit, so its copy is S / link; then the host state slots against the sessions alive (tier_sim working set).
- bound: map.thrash on the hybrid traffic x the share whose KV is on host but whose state is not.
- fails: states are leaf data; a node with host KV and no host state forces a re-prefill; write-back may drop device-only branch states. States stay at their checkpoint precision: an int8 state store is forbidden and refused with the tier.
- sources: https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/pool_host/mamba.py ; https://github.com/FutureMLS-Lab/FlashStates ; https://arxiv.org/abs/2411.19379

```bash
grep -E "Mamba Cache is allocated|hierarchical Mamba cache" /workspace/logs/server.log    # device slots, host GB
python3 skills/serving-cache/scripts/breakeven.py --log /workspace/logs/server.log --link-gbs X --prefill-tps R --lengths 4k,64k
```

## Retracted requests resume from the host tier
- signals: log.retractions, map.thrash_tokens, run.decode_p10
- stage: memory
- mechanism: when decode runs out of memory, a retracted request frees its KV and later re-prefills prompt and generated tokens. Copy its KV (prompt and output) to the host pool before freeing, or insert it into the tree so it demotes, and load it back on resume.
- where: `retract_decode` and `release_req` in managers/schedule_batch.py (comment "TODO (csy): for preempted requests, we may want to insert into the tree"); `supports_retraction_backup` and `--disaggregation-decode-retraction-backup host_pool` exist for PD decode only.
- measure: `serving-scheduler` metrics_delta.py: retracted requests and their input and output tokens per window.
- bound: retracted (input + output) tokens / prefill rate, minus their copy time both ways.
- fails: few retractions, nothing to gain; the copy must finish before the pages are reused (vLLM's fix #29870 flushes pending stores first).
- sources: https://github.com/vllm-project/vllm/pull/29870 ; https://vllm.ai/blog/2026-01-08-kv-offloading-connector

## Chunk-addressed external store and disk or remote tiers
- signals: cache.capacity_loss, map.thrash_tokens, hw.pcie
- stage: cache
- mechanism: key KV in fixed token chunks by a hash of the prefix, store them in a local-disk, shared-memory or remote backend behind the host pool, and prefetch them to host when a queued request matches. Reuse is exact; capacity extends past host RAM.
- where: `--hicache-storage-backend file|mooncake|hf3fs|nixl|...`, `mem_cache/storage/`, `hicache_storage.py`, SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR; `--enable-lmcache` (LMCacheUnifiedRadixCache) and `--enable-unified-cache-external-linker` (Mooncake, no host tier).
- measure: tier_sim's idle working set against N + H: only the excess needs a third tier; the device's read rate (`fio`) against cell x the host-hit token rate needed.
- bound: only the part of map.thrash_tokens beyond host capacity, times the part of its prefill time that storage reads do not take.
- fails: storage reads slower than prefill per token make loads slower than recompute; prefetch timeouts (1 s + 0.25 s per 1024 tokens by default) cut long fetches; files need cleaning up.
- sources: https://arxiv.org/abs/2510.09665 ; https://arxiv.org/abs/2407.00079 ; https://github.com/LMCache/LMCache ; https://docs.nvidia.com/dynamo/v1.4.2/knowledge-base/modular-components/kvbm/kvbm-design.md
