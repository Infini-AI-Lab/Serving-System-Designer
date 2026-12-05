---
name: serving-hicache
description: "Load when a cache design is taken up and the prefix working set outgrows the GPU pool (sessions re-prefilling what they had, hit rate falling while host DRAM sits idle): SGLang HiCache's flags and write policies, host-pool sizing from the cgroup, hybrid Mamba support, load-vs-recompute arithmetic, open PRs, the traps, and how to prove the tier worked."
---

# Host DRAM as a cache tier

cost: about 3.0k tokens to read; sizing is arithmetic from the cgroup and the last run; proving the tier takes a full-length run.
skip when: the prefix working set fits the GPU pool (little re-prefill of cached tokens), or the host has no spare DRAM.

Most engagements treated the GPU pool as the whole prefix cache (one that did not: serving-specialize, row 4): when it
fills, the radix tree evicts and the prefix is gone. The machine has more DRAM than HBM, and the link between them is idle most of the
time. A prefix evicted to host memory instead of freed costs a copy to bring back; a prefix freed costs a
full re-prefill. Which is cheaper is arithmetic, and on long-context traffic it is rarely close.

This skill is about that one decision: **demote instead of drop**. The mechanics of the GPU pool itself —
cell size, state pools, eviction order — are in the **serving-cache** skill; read its section on the working
set that does not fit first, because that is the symptom this skill treats.

## When it pays: load versus recompute

Bringing `n` cached tokens back from host costs about

```
t_load   ≈ n × cell_size / link_bandwidth          (bytes over PCIe or NVLink-C2C)
t_prefill ≈ n / prefill_tokens_per_s                (what you pay if the prefix was dropped)
```

`cell_size` is bytes per token across all full-attention layers (the **serving-cache** arithmetic; read it
from the engine's `KV Cache is allocated` log line: K size + V size ÷ #tokens). Link bandwidth: PCIe Gen4 x16
delivers ~20–25 GB/s in practice, Gen5 roughly twice that; a Grace-Hopper/Blackwell C2C link is several times
more. Prefill throughput is whatever you measured — on a long prompt it is thousands of tokens per second,
not millions.

Worked shape, not a result: e.g. a model at 32 KB/token over ~22 GB/s PCIe moves ~700k tokens/s back from host.
The same card prefills a long prompt at roughly 5–15k tokens/s. **Loading is ~50–100× cheaper than
recomputing.** It stops paying only when prefixes are short (under a few thousand tokens the fixed costs and
scheduling latency dominate) or when there is no reuse at all.

Two more conditions, both necessary:

- **Reuse after eviction.** A tier only helps a prefix that is evicted and then asked for again. Session
  traffic that resends a growing context is the textbook case; one-shot prompts gain nothing.
- **The working set fits in host.** Host pool size must exceed what the GPU can't hold. A host pool smaller
  than the device pool is almost useless (SGLang warns about exactly this).

## How SGLang implements it

Read on 0.5.22. If `pip show sglang` says otherwise, re-check each flag and file in `/ref/sglang`
(`python3 -m sglang.launch_server --help`); names move between versions.

**The tree.** All prefix caching routes to `UnifiedRadixCache` (`srt/mem_cache/unified_radix_cache.py`),
one radix tree with pluggable components: `FULL` (attention KV), `SWA`, `MAMBA`. Each node's component data
carries a device `value` and a `host_value`. HiCache attaches in `init_hicache()` when
`--enable-hierarchical-cache` is set (`srt/mem_cache/registry.py`, `create_unified_radix_cache`).

**Demote, not drop.** On device eviction a node that is already backed up is *demoted*: its device pages
are freed and `host_value` stays, so a later match still hits — the tree records the tokens as
`host_hit_length` (`tree_core.demote`, `_evict_device_leaf`). A node without a host copy is dropped as before.

**When a node gets a host copy** — `--hicache-write-policy`:

| policy | a node is copied to host... | trade |
|---|---|---|
| `write_through` (default) | the first time it is inserted/hit (threshold 1) | most PCIe writes; every prefix is ready to demote |
| `write_through_selective` | once it has been hit twice (threshold 2) | skips one-shot prefixes; a prefix evicted before its second hit is dropped |
| `write_back` | only when it is evicted | fewest writes; the copy sits on the eviction path |

Backup happens on insert (`_inc_hit_count_and_check` in `unified_cache/unified_tree_core.py`); a chunked prefill's
checkpoint insert counts too, and its backups are queued and flushed with the step (`flush_pending_backups`). Copies
run asynchronously on the cache controller's stream (`srt/managers/cache_controller.py`).

**Coming back.** When the scheduler admits a request whose match has `host_hit_length > 0`, it calls
`init_load_back` → `load_back()`, which allocates device pages (evicting if needed), then issues the H→D
copy. The copy is **layer-wise**: `HiCacheController.start_loading()` bumps a `LayerDoneCounter`, and the
forward pass waits per layer, so layer *i+1* loads while layer *i* computes. Load-backs smaller than
`load_back_threshold` (10 tokens) are skipped and recomputed.

**Host pool size** — `--hicache-ratio` (host tokens ÷ device tokens; 2.0 if unset) or `--hicache-size` (GB per
rank, overrides the ratio). With neither set, `--hicache-host-memory-fraction` (default 0.8) auto-sizes: the
default ratio is lowered until all local ranks' pools fit in that fraction of the headroom
(`mem_cache/hicache_auto_size.py`). Headroom is `min(psutil available, cgroup memory.max/memory.high − usage)`
minus a 10 GiB reserve (`mem_cache/host_memory.py`, `pool_host/base.py`); a pool that does not fit refuses to
start. The pool is allocated **pinned**. The log says `HiCache memory headroom: host X GiB, cgroup Y GiB` and
`HiCache auto-sizing: ratio a -> b`.

**Mode, layout, IO** — `--hicache-host-memory-mode cache` (default; host is a tier) or `buffer_only` (host only
stages to a `--hicache-storage-backend`, which it requires). `--hicache-mem-layout`: `page_first` (default),
`layer_first`, `page_first_direct`, `page_first_kv_split` (MLA pools), `page_head` (MHA pools, head-major inside a
page); the Mamba host pool takes only `page_first`/`page_first_direct`. `--hicache-io-backend` (default `kernel`, a
copy kernel that gathers scattered pages; `direct` uses plain memcpy). Keep the defaults unless a profile says otherwise.

**Hybrid (Mamba/GDN) models are supported, with limits.** The Mamba component gets its own host pool
(`MambaPoolHost`, `pool_host/mamba.py`); auto-sizing counts it. A node's Mamba state is leaf-only data: a host hit
for Mamba requires the node's state checkpoint to have been backed up too, and a match with host-only Mamba state
forces a load-back (`unified_cache/components/mamba.py`). Open PRs: #48047 (minimum batch for write-back eviction),
#48049 (load-back rollback). Recurrent state stays at the checkpoint's precision:
`--enable-int8-mamba-checkpoint` is a forbidden precision cut.

**A third tier exists** — `--hicache-storage-backend file|mooncake|hf3fs|nixl|…` spills host to disk or a
distributed store, prefetched asynchronously. On a single node the local-disk backend is rarely
worth its complexity; mention it in your report if the working set exceeds host RAM, don't start there.

## Flag or design: what tests the tier

Turning `--enable-hierarchical-cache` on is config tuning. It is a fine quick probe and the first step of a design,
and it takes its turn in `explore` like any other config, but it tests no cache design. HiCache as a design is tested
by a changed engine, for example:

- **session-aware demotion**: back up and keep host copies by session value (turn depth, gap since last turn)
  rather than by hit count, so a session's prefix survives the other sessions' churn;
- **a sized host-pool policy**: beyond the stock cgroup auto-size, size from the sessions in flight, and evict the
  host tier by recompute cost instead of age;
- **hybrid state in the tier**: back up the GDN checkpoints at turn boundaries together with the KV, so a
  host hit does not force a full re-prefill for the state.

Try the changed engine on a paired seed; a new best is hedged once on the heaviest seed, and the finish phase confirms finalists. Record the flag run separately.

## Traps

- **Headroom is measured once, at startup.** The cgroup bound counts what is resident then; the traffic client,
  the tokenizer, weight staging and later growth arrive after; the reserve and the fraction are the margin. If the
  log's cgroup figure is far from `cat /sys/fs/cgroup/memory.max` minus what the run will add, set
  `--hicache-host-memory-fraction` lower or `--hicache-size` explicitly. Pinned memory is not swappable, so an
  overrun is an OOM kill of the server or the traffic client, not a slowdown. If cgroup discovery fails,
  auto-sizing refuses to start and an explicit size is checked against host RAM only.
- **The hit you cannot see.** Host hits are reported as cached tokens in `usage` like device hits. If you
  compare cached fractions before and after, you will see the gain; if you compare only device-pool usage you
  will not.
- **It cannot fix a cold first prefill.** The tier holds what was computed once. The first request of a
  session, a whale's first turn, a prompt nothing has seen — all still pay full prefill.
- **Write traffic competes with loads.** `write_through` copies every new prefix to host. On a PCIe link that
  also carries load-backs, measure it (`roofline run M12`, serving-measurement) before assuming the writes are free; `write_through_selective` exists for
  traffic with many one-shot prefixes.
- **Startup got slower and hungrier.** A multi-ten-GB pinned allocation takes seconds and must fit the ready
  timeout; it also counts against the same host RAM the acceptance harness and traffic client live in.

## Confirm it is on, then prove it worked

1. **The log.** At startup: `Allocating kv hierarchical KV host pool: N tokens, X GB host memory` (and a
   second line for the Mamba pool on hybrid models), and `Tree cache initialized: ... hicache_attached=True`.
   If either is missing, it is not on.
2. **The metrics** (with `--enable-metrics`): `sglang:hicache_host_used_tokens` vs
   `sglang:hicache_host_total_tokens`, `sglang:hicache_backup_bytes_total`,
   `sglang:hicache_backup_dropped_tokens_total` (non-zero means host pressure).
3. **The traffic.** Find the requests that were cold before — the second session on a lane, the turns that
   re-prefilled — and check their `cached_tokens` and TTFT in the run's `details.json`. A working tier turns
   "45% cached, ~30 s TTFT" into "~99% cached, sub-second". If the aggregate moved but those requests did
   not, something else moved it.
4. **The behaviour tests.** A host round-trip copies the same tensors back — it is value-lossless — but run
   the tests anyway after any change to the cache path.
5. **Record it** with `explore fact`, including the host pool size and write policy, so the next hour does not
   re-derive them.

## Example: the shape of the problem it targets

In an earlier engagement (a 9B hybrid, a 306k-token GPU pool) a lane at concurrency 1 finished a 239k-token session and started a 109k-token one; the two prefixes could not coexist, so every turn of the second session re-prefilled (45% cached, ~30 s TTFT, pool usage under 0.5). The pool was grown or the cold session scheduled around; the host tier was not tried. At ~32 KB/token over PCIe, bringing the 239k-token prefix back costs a fraction of a second against tens of seconds to recompute, with tens of GB of host free. Make that comparison before spending hours on the other levers.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: `fields/memory.py` (flags, defaults, layouts), `hicache_hook.py`, `host_memory.py`, `hicache_auto_size.py`, `pool_host/`, `unified_radix_cache.py`, `unified_tree_core.py`, `registry.py`, metrics.
