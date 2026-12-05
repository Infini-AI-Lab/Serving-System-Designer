<!-- serving-cache's companion page: the host tier (merged from serving-cache, 2026-11-20) -->
# Host memory as a second prefix-cache tier

Reference cards: `techniques --skill serving-cache` lists techniques the field has worked out in this layer, one card each; `techniques --signal <id>` (for example `cache.capacity_loss`, `map.thrash`, `hw.pcie`) lists the cards of every skill that move a measured loss. Look one up when the profile names its loss: a card that matches is a head start, and a design no card holds is as valid.

cost: about 4k tokens to read; the three scripts in `scripts/` (serving-cache's folder, beside this page) read a server log, a result
directory and two `/metrics` snapshots in seconds, no GPU; proving the tier takes a paired traffic run.
skip when: `scripts/reuse_distance.py` on the last run shows the lost hits at reuse distances inside
the device pool (that is policy, slots or order: serving-cache), or there is no reuse after eviction at all.

## What the tier changes, and how it reaches the reward

When the GPU pool is full, the radix tree evicts a prefix and the next turn that sends it prefills it again. A host
tier keeps an exact copy in pinned host DRAM; a later match is a *host hit* that costs a copy over the host link
instead of a prefill. On multi-turn agentic traffic, where each turn re-sends a growing context after a tool call,
that moves three numbers:

- **TTFT of returning turns**: falls from (lost tokens / prefill rate) to the exposed part of the copy.
- **Throughput at load**: every re-prefilled token was GPU time; freed prefill seconds serve more sessions. A tier
  adds capacity, so the load it was measured at is no longer the knee: read pool pressure and queueing at that load and
  re-find the load (serving-engagement, "A step that changes capacity moves the load").
- **Per-token latency**: fewer and shorter prefill chunks co-batched with decode (run.decode_p10).

It costs host RAM (pinned, counted against the cgroup), link bandwidth, scheduler-thread work for every copy, and,
when a copy is not hidden, a stall that every request in the batch waits through (the forward waits per layer).
It holds only what was computed once: a first turn, a new suffix or a whale's first prompt stays cold
(map.cold_prefill, map.uncached_tokens: serving-prefill). The GPU pool itself (size, split, eviction order, state
checkpoints) is **serving-cache**; this page starts where its card "Pool size from the reserve, not the fraction"
ends, at cache.capacity_loss.

## Decision table: measured signal to card

| what the run shows | it means | card (`techniques show "..."`) |
|---|---|---|
| cache.capacity_loss dominant; `reuse_distance.py` lost hits beyond the pool; `tier_sim.py` host hits large | the working set does not fit; a tier recovers it | "Demote instead of drop"; "Host pool sizing from the cgroup and the working set" |
| tier on, `hicache_dropped_tokens_total{reason=host_pressure}` or host pool use near 1 | host too small or filled by copies of device-resident nodes | "Write policy: inclusive or exclusive tiers"; sizing card |
| write_back on, `sglang:eviction_duration_seconds` large, step.prefill_ms up | each eviction blocks on its D2H copy | "Batch write-back evictions" |
| host-hit TTFT well above a device hit's, load-back active GB/s near the link | the copy is exposed | "Load-back overlapped with compute, layer by layer"; "Compute and load in parallel" |
| load-back active GB/s far under the link | layout or IO backend limits the copy | "Page-first host layout and a gather kernel" |
| tier on, thread.scheduler or step.schedule_cpu up, GPU idle between steps | copy submission and completion checks on the scheduler thread | "Transfer bookkeeping off the scheduler thread" |
| host-hit requests queued (log.queue, map.warm_wait) while the device has evictable cache | load-back admission waits for full device room | "Load-aware admission of host hits" |
| session gaps between turns longer than a device lifetime; turns return predictably | the load could start before the request | "Prefetch the next turn's prefix before it arrives" |
| host full, host hits falling, one-shot subagent prefixes in the host | host eviction or backup admission by recency | "Host-tier eviction by rebuild cost and session"; "Backup admission by predicted reuse" |
| hybrid: host KV hits but full re-prefill (cache.other_loss), state host pool small | the state at the match point is not on host | "Recurrent-state checkpoints in the host tier" |
| log.retractions with long outputs re-prefilled | preempted requests drop their decoded KV | "Retracted requests resume from the host tier" |
| working set exceeds host RAM too | a third tier | "Chunk-addressed external store and disk or remote tiers" |

## Pricing it before building: load versus recompute, then the tier

Per prefix of n tokens (`scripts/breakeven.py` prints this table from the boot log and measured rates):

```
cell    = bytes per token of every pool that moves (target KV + a draft KV sized with it)   # boot log, kv_bytes.py
S       = bytes of one recurrent state (hybrid; 0 otherwise)                                 # Mamba Cache line / slots
t_load  = fixed + (n x cell + S) / link                     link: `roofline` PCIe host to GPU (an upper bound)
t_re    = prefill of n cold tokens in chunks: sum of t0 + a x c + b x c x (L + c/2)     prefill_curve.py fit
exposed = l if l <= c_l else t_load - t_suffix + c_l        l, c_l: per-layer load and suffix compute
```

e.g. cell 40 KB, link 25 GB/s, r = 8k tokens/s at depth: a 100k-token prefix loads in 0.16 s and recomputes in
12.5 s; under a 2k-token suffix whose prefill takes longer than the copy, only one layer's copy is exposed.
`breakeven.py` also prints the length where the two meet (fixed costs and the fit's t0 decide it; `--marginal`
prices recompute inside a batch that runs anyway) and the cold-prefill seconds one host GB holds.

Then the tier, over a run (`scripts/tier_sim.py RESULT_DIR --device-tokens N --host-tokens H`):

```
host-hit tokens T_h          two-tier LRU replay of the run's block chains, per write policy
prefill replaced             T_h / r  GPU seconds;  load seconds = T_h x cell / link
bound on the gain            map.thrash share x (1 - t_load / t_re)  of request time, and only while prefill
                             is on the critical path (hw.prefill_share, map.cold_prefill + map.thrash)
```

**Capacity depends on the write policy** (read in the engine, not assumed). Only an evicted, backed-up node is a
host leaf (`_is_host_leaf`), so a host copy of a node still on the device cannot be freed:

- `write_through`: every node is copied at insert, the host also holds the device's copies, the tiers are
  inclusive: distinct tokens kept = max(N, H). The default ratio 2.0 keeps 2N.
- `write_back`: a node is copied only when evicted, the tiers are exclusive: N + H, 3N at the same ratio, but each
  eviction waits for its copy (`writing_check(write_back=True)` inside the eviction walk).
- `write_through_selective`: copied once the node's hit count reaches 2: inclusive, minus prefixes evicted before
  their second use.

## SGLang 0.5.22 as installed

Re-check each name in `/ref/sglang` if `pip show sglang` says otherwise (`python3 -m sglang.launch_server --help`).

**Flags** (`arg_groups/fields/memory.py`): `--enable-hierarchical-cache`; `--hicache-ratio` (host/device tokens;
2.0 if unset), `--hicache-size` (GB of 1e9 bytes per rank, overrides the ratio; on a hybrid it is split between the
KV and state host pools in proportion to their device bytes, `_split_hicache_size`), `--hicache-host-memory-fraction`
(0.8; with neither set, `auto_size_hicache` lowers the ratio until all ranks' pools fit the cgroup-bounded headroom
minus a 10 GiB reserve; drafts and the state pool are counted); `--hicache-write-policy`; `--hicache-io-backend`
`kernel|direct`; `--hicache-mem-layout`; `--hicache-host-memory-mode cache|buffer_only`; `--hicache-storage-backend`
and `--hicache-storage-prefetch-policy best_effort|wait_complete|timeout` (default timeout). `--enable-lmcache`
(+ `--lmcache-config-file`) is the alternative tier, exclusive with HiCache. `--enable-unified-cache-external-linker`
links the tree to Mooncake with no host tier.

**Refused together** (`arg_groups/*_hook.py`): `--disable-radix-cache`, `--enable-lmcache`,
`--enable-kv-cache-sharding`, `--enable-int8-mamba-checkpoint` (a precision cut: forbidden anyway), DCP with a storage
backend, and a model branch may reset its own split (the SWA ratio of one hybrid family under the tier).

**The tree.** `UnifiedRadixCache` (`mem_cache/unified_radix_cache.py`) with components FULL, SWA, MAMBA; each node's
component data has a device `value` and a `host_value`; `init_hicache` attaches the controller. The tree core is
Rust by default (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND`, `rust/sglang-radix-tree/src/unified_tree_core.rs`:
`inc_hit_count_and_check_`, `evict_device_leaf`, `demote`); the Python `UnifiedTreeCore` runs only when selected or
as a fallback (`enable_session_radix_cache`, custom components). A host policy patched in Python alone is dead code
on the default server (the records' negatives.md N1): patch both, or select the Python core and pay its scheduler-thread cost.

**Backup and demotion.** Write-through backups fire on insert and on match (a chunked prefill's checkpoint insert
too) and are queued and flushed with the step (`flush_pending_backups`); copies are D2H on the controller's stream.
The controller built is `HybridCacheController` (`mem_cache/hybrid_cache/hybrid_cache_controller.py`), a subclass
of `HiCacheController` (`managers/cache_controller.py`): patch the method the subclass does not override. On device eviction, a backed-up node is demoted (device pages freed, `host_value`
kept); an unbacked one is dropped and counted as `write_through_unbacked_eviction`; under write-back the eviction walk
copies the leaf, demotes on success, and drops the subtree on host pressure (`_drop_subtree_no_host`).

**Load-back.** At admission, a match with `host_hit_length > 0` goes through `prepare_load_back` (the device must
have room for the whole host part + the extend + the output reserve, or the request waits: `NO_TOKEN`) and
`init_load_back` -> `load_back`, which is all-or-nothing and skips loads under `load_back_threshold` (10 tokens).
`ready_to_load_host_cache` -> `HiCacheController.start_loading()` issues H2D per layer; the forward waits on
`LayerDoneCounter.wait_until(layer)` in the pool's KV accessors (`memory_pool.py`), so layer i+1 copies while layer i
computes, and the wait holds the whole batch.

**Layouts and IO.** The device pool stays layer-first; the host layout is `page_first` (default; one page's layers
contiguous, moved by the gather kernels `transfer_kv_per_layer_pf_lf` and `transfer_kv_all_layer_lf_pf`),
`page_first_direct` (forced with `direct` IO, per-range `cudaMemcpyAsync`), `layer_first`, `page_head` (MHA),
`page_first_kv_split` (MLA). Kernel IO with page_first_direct is switched to direct (`resolve_layout_io_compatibility`).
`SGLANG_HICACHE_TMA_TRANSFER` (on) uses a TMA staging kernel on sm_90+. Kernels:
`kernels/aot/csrc/kvcacheio/transfer.cu`, `kernels/ops/kvcache/hicache.py`.

**Hybrids and drafts.** The state pool gets `MambaPoolHost` (`pool_host/mamba.py`; page_first or page_first_direct
only; log line `Allocating ... GB host memory for hierarchical Mamba cache`). A node whose state is host-only forces
a load-back (`components/mamba.py`); a new branch state is persisted only under write-through (comment there), so
write-back can lose device-only branch states. Host state slots = ratio x device slots, so when log.state_pool binds
on the device it binds on the host too. A draft model's KV gets a sidecar host pool (`init_hicache_draft_plan`).

**Third tier.** Storage backends (`mem_cache/storage/`: file, mooncake, hf3fs, nixl, ...; the file backend's
directory is `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR`); a storage hit over 256 tokens is prefetched to host, stopped
by the policy, with timeout 1 s + 0.25 s per 1024 tokens (code defaults in `parse_storage_backend_extra_config`; the
docs page states other numbers).

## The field

| system | what it adds | source |
|---|---|---|
| SGLang HiCache | HiRadixTree over GPU/host/storage; page-first host layout; GPU-assisted IO kernels (docs: up to 3x over cudaMemcpyAsync); three write policies; prefetch policies | lmsys.org blog 2025-09-10; docs hicache_design |
| vLLM OffloadingConnector | async GPU->CPU stores of finished blocks, DMA copies; all layers of a block contiguous raised offload throughput about 10x; `store_threshold`, `offload_prompt_only` (default true), `max_load_tokens`; preempted requests reload from CPU (#29870) | vllm.ai blog 2026-01-08; docs kv_offloading_usage |
| LMCache | chunked KV layer under vLLM and SGLang: CPU, disk, remote tiers, batched transfers | arXiv 2510.09665 |
| TensorRT-LLM | `host_cache_size` secondary pool; blocks under `secondary_offload_min_priority` are not offloaded | features/kvcache docs |
| Dynamo KVBM | G1 GPU, G2 pinned host, G3 SSD, G4 remote; offload and onboard | docs kvbm-design |
| llama.cpp | `--cache-ram`: host-memory prompt cache as extra slots (#16391) | github PR |
| Mooncake | disaggregated KV store in cluster DRAM/SSD, KV-centric scheduling | arXiv 2407.00079 |

Papers: CachedAttention (layer-wise preload, async save, scheduler-aware placement; arXiv 2403.19708), Pensieve
(GPU/CPU tiers; 32-token chunks ranked by recompute cost over idle time, leading chunks first; arXiv 2312.05516), Cake (compute the head and
load the tail in parallel; arXiv 2410.03065), Strata (GPU-assisted IO, decoupled layouts, scheduling around load
latency; arXiv 2508.18572), KVFlow (workflow-aware eviction and CPU-to-GPU prefetch for agents; arXiv 2507.07400),
Marconi (hybrid-model admission and eviction by reuse and saved compute; arXiv 2411.19379), FlashStates (hybrid
state checkpoints at any position, state and KV admitted and evicted together, host Mooncake tier; github).
Published transfer rates, for scale only (measure yours): the vLLM blog reports about 50 GB/s one way on an H100
host link and 83.4 GB/s with both directions busy at 2 MB blocks; the GH200 datasheet lists NVLink-C2C at 900 GB/s
total, 450 GB/s per direction. D2H backups and H2D loads use opposite directions, so they slow each other less than
two loads would; with kernel IO both also take SMs from the forward.

## Flag or design

Turning `--enable-hierarchical-cache` on, sizing it and picking the write policy is config tuning: a run of a launch
switch, filed like any config run, that probes the first step of a design and tests no cache design. A design changes what the tier keeps, when it
copies, or when the scheduler admits the load: session-aware demotion and host eviction, backup admission by
predicted reuse, a sized state share with turn-boundary state checkpoints, load-aware admission, prefetch on the
session's return, a split compute/load of one prefix. Give the probe the right size first (a mis-sized probe is
not a verdict; the records' failures.md W13), then build the design on the best probe, paired against it.

## Prove it worked

1. **It is on.** Boot log: `Allocating ... hierarchical KV host pool: N tokens, X GB host memory`, the Mamba host
   line on a hybrid, `HiCache auto-sizing: ratio a -> b`, `HiCache memory headroom: host X GiB, cgroup Y GiB`,
   `Tree cache initialized: ... hicache_attached=True`, and `Tree Core:` naming the core your patch is in.
2. **It moved bytes.** `scripts/hicache_metrics.py before.txt after.txt` on `/metrics` (with `--enable-metrics`):
   cached tokens by source (`sglang:cached_tokens_total{cache_source="host"}`), load-back and backup GB/s while
   copying against the link, dropped tokens by reason, eviction seconds, host pool use.
3. **The right requests changed.** In `details.json`, the turns that were cold before (reuse_distance.py `worst`):
   their `cached_tokens` up and TTFT down. A request's own split is in `meta_info.cached_tokens_details`
   (`{"device", "host"}`), or with `return_cached_tokens_details` on the OpenAI routes, for a single-request probe.
   If the aggregate moved and these did not, something else moved it.
4. **Exactness.** A host round trip copies the same bytes back; after any change to the copy, layout or state path,
   run parity on a host-hit request against a device hit, `echo-check`, and the behaviour tests.
5. **Record** host pool size, policy, layout, and the measured break-even with `explore fact --from M<k>`.

## Failure modes

- **Sized from the machine, not the cgroup** (records: W4). Headroom is read once at startup; the client, tokenizer and later
  growth arrive after. Pinned memory does not swap: an overrun is an OOM kill of the server or the client.
- **Host smaller than device under write-through**: the engine warns; the tier holds little the device does not.
- **write_through_selective on session traffic**: a prefix evicted before its second use has no copy.
- **write_back stalls**: eviction blocks on the copy on the scheduler thread; read `eviction_duration_seconds`.
- **A whale's host hit waits**: load-back needs device room for the whole host part; with the pool held by running
  requests it queues (map.warm_wait) and can starve behind smaller admissions.
- **Exposed loads hit decode**: a load not hidden by its own suffix delays every co-batched decode step.
- **A patch on the code path the server does not run** (records: N1), or a policy gated on pool usage that excludes
  evictable cache (N2).
- **Startup**: a tens-of-GB pinned allocation takes seconds and must fit the ready timeout.

## Retrieve more

```bash
techniques --skill serving-cache ; techniques --signal cache.capacity_loss ; techniques --signal hw.pcie
techniques show "Demote instead of drop"
python3 skills/serving-cache/scripts/breakeven.py --log /workspace/logs/server.log --samples prefill.jsonl --suffix 2k --layers 48
python3 skills/serving-cache/scripts/tier_sim.py RESULT_DIR --device-tokens N --host-gb G --log server.log --link-gbs X --prefill-tps R
python3 skills/serving-cache/scripts/hicache_metrics.py before.txt after.txt
refs grep "load_back|LayerDoneCounter|write_through_threshold" --repos sglang
refs grep "OffloadingConnector|CPUOffloadingSpec|handle_preemptions" --repos vllm
refs grep "secondary_offload_min_priority" --repos trtllm ; refs grep "integration.sglang|unified_lmcache_mp_connector" --repos lmcache
grep -n "^class \|def \(init_load_back\|prefetch_from_storage\)" /ref/sglang/python/sglang/srt/mem_cache/storage/lmcache/lmcache_unified_radix_cache.py
prsearch search "hicache write back" ; prsearch search "hicache mamba host" ; prsearch search "kv offloading cpu" --repos vllm
grep -n "hicache\|hierarchical" /ref/sglang/python/sglang/srt/arg_groups/fields/memory.py
grep -n "def \(init_hicache\|load_back\|init_load_back\|_evict_device_leaf\|evict_host\|writing_check\|loading_check\)" /ref/sglang/python/sglang/srt/mem_cache/unified_radix_cache.py
grep -n "fn \(inc_hit_count_and_check_\|evict_device_leaf\|demote\|evict_host_leaf_\)" /ref/sglang/rust/sglang-radix-tree/src/unified_tree_core.rs
grep -n "class LayerDoneCounter\|def start_loading\|def evict_host" /ref/sglang/python/sglang/srt/managers/cache_controller.py
grep -n "def auto_size_hicache\|_ALLOCATION_SLACK" /ref/sglang/python/sglang/srt/mem_cache/hicache_auto_size.py
grep -n "def prepare_load_back" /ref/sglang/python/sglang/srt/mem_cache/prefill_budget.py
grep -n "sglang:load_back\|sglang:hicache_\|sglang:eviction" /ref/sglang/python/sglang/srt/observability/metrics_collector.py
```

Record what you find and what failed in `explore` (`explore fact ... --from`, `explore fail ... --cause`).

Verified against the SGLang v0.5.22 clone (baa9bef) on 2026-11-20: every flag, env var, function, file, log line
and metric named above; sources fetched the same day.
