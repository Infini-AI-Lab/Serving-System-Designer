# Scheduler techniques

Reference cards for the scheduler layer, one mechanism an entry: looked up when a measurement matches one, not the
space of designs (a scheduling design no card holds is as valid). Look one up by the loss the profile names:
`techniques --signal run.decode_p10`, `techniques --skill serving-scheduler`, `techniques show NAME`. Every entry keeps
the model's outputs unchanged: order, batch shape and timing change, never what is computed. Scripts
`$S/NAME` are in the `$S/` folder beside this page (`S=<this page's directory>/scripts`); each reads a server log, a
`/metrics` snapshot or a RESULT_DIR and needs no GPU. Neighbours
catalogued elsewhere: decode rounds between prefills and several decode steps per host pass (serving-decode), the graph
ladder (serving-fusion), overlap scheduling (serving-runtime's page; the flag in serving-engagement), the cap and chunk as config (serving-engagement), admission that prices
evictions and in-batch prefix dedup (serving-cache).

## Stall-free chunked prefill with a token budget
- signals: run.decode_p10, step.prefill_ms, map.decode, log.pending_tokens
- stage: decode
- mechanism: the stock loop is prefill-first: whenever a prefill can be admitted the step is a prefill, and a chunked request continues every step until done, so a cold prompt of U uncached tokens runs ceil(U / chunk) consecutive steps while every running decode waits. A per-step token budget shared by the decodes and one bounded chunk (Sarathi-Serve's stall-free batching) bounds every decode gap at one step
- where: `get_next_batch_to_run` (the `new_batch is not None` branch runs prefill first) and `_get_new_batch_prefill_raw` in managers/scheduler.py; `PrefillAdder.add_chunked_req`, `rem_chunk_tokens` in managers/schedule_policy.py; `--chunked-prefill-size`, `--max-prefill-tokens`
- measure: `$S/schedlog.py` on a traffic run with `--decode-log-interval 1` and SGLANG_LOG_MS=1: "decode stalls" (consecutive prefill steps with decodes waiting) and "held decode-steps"; `$S/stalls.py RESULT_DIR`: stream-speed p10 by the prefill tokens other requests ran during each decode
- bound: held decode-steps share h from schedlog: removing every stall raises a streaming request's rate by at most 1/(1-h); the p10 request gains more, its stall share is the slow quartile's in stalls.py. Subtract the KV re-reads of smaller chunks (prefill time rises with chunks per prompt)
- fails: the traffic is mostly warm (small uncached suffixes), so steps are already decode-dominated; a chunk below a few hundred tokens or off the tile size (Sarathi-Serve: chunk 257 cost 32% more prefill than 256) lengthens prefill; it raises first-token time of the long prompt it splits; on a hybrid each extra chunk end can donate a state checkpoint, which fills the state-slot pool and evicts prompt-end states (SKILL.md, failure modes seen before)
- price: `simulate price --from M<k> --moves share=<decode's GPU share while prefills wait, after>` at the load step (SKILL.md), not at the run's load
- sources: https://arxiv.org/abs/2403.02310; https://arxiv.org/abs/2308.16369; https://docs.vllm.ai/en/latest/configuration/optimization.html
```bash
python3 $S/schedlog.py /workspace/server.log --after 300 | sed -n '/prefill batches/,/retractions/p'
grep -n "Run prefill first if possible" -B2 -A4 /ref/sglang/python/sglang/srt/managers/scheduler.py
```

## Mixed prefill and decode in one forward
- signals: map.decode, run.decode_p10, step.busy, hw.decode_hbm
- stage: decode
- mechanism: decode rows ride in the prefill step (`mix_with_running`), so a long prefill no longer stops streaming and the weights are read once for both; decode tokens are charged to the chunk budget (`rem_chunk_tokens -= num_mixed_decode_tokens`), which is Sarathi's piggybacking and DeepSpeed-FastGen's Dynamic SplitFuse
- where: `--enable-mixed-chunk` (off by default; needs chunked prefill); the "Mixed-style chunked prefill" block of `_get_new_batch_prefill_raw` in managers/scheduler.py; `ScheduleBatch.mix_with_running`, `merge_batch` in managers/schedule_batch.py; `supports_mixed_chunk` in speculative/spec_info.py (EAGLE, EAGLE3, DFLASH, DSPARK)
- measure: schedlog's held decode-steps share with the flag off (the most it can recover), then on: stream p10, first-token p90 and the prefill step time together; greedy outputs at batch 1 against a full batch
- bound: held share h as above, minus the longer mixed step (each mixed step costs the prefill step plus the decode rows' attention); decode rows that do not fit the KV left after the prefill sit the step out (`check_decode_mem`), so h is not fully recovered near a full pool
- fails: on a model with recurrent state `merge_batch` resets the mamba track fields and outputs can become batch dependent (the records' failures.md W1 has the measured cases): ship only after batch-1 versus full-batch parity and the behaviour tests on a server that just served traffic; logprob requests and beam groups are never mixed; it raises per-token time when chunks are large
- sources: https://arxiv.org/abs/2308.16369; https://arxiv.org/abs/2401.08671; https://github.com/sgl-project/sglang/pull/36933
```bash
grep -n "def mix_with_running\|def merge_batch" /ref/sglang/python/sglang/srt/managers/schedule_batch.py
grep -n "def supports_mixed_chunk" -A12 /ref/sglang/python/sglang/srt/speculative/spec_info.py
```

## Chunk sized per step from a fitted step-time model
- signals: run.decode_p10, step.prefill_ms, step.decode_ms, run.ttft_p90
- stage: prefill
- mechanism: one fixed chunk gives very different step times at short and long context, because attention work grows with the chunk times its context. Fit step time on (new tokens, context) and on (batch, KV tokens), then choose each step's chunk as the largest whose predicted step stays inside a time budget derived from the stream-speed gate; prefill stays efficient when the context is short and bounded when it is long (Sarathi-Serve's token budget from the TBT SLO; Niyama's dynamic chunking; SLOs-Serve's budget allocation)
- where: `chunked_prefill_size` per batch in `_get_new_batch_prefill_raw` (the `dynamic_chunk_sizer.predict` hook exists, built only for pipeline parallelism: `--enable-dynamic-chunking` needs pp > 1); `PrefillAdder.rem_chunk_tokens`; vLLM's load-adaptive long-prefill cap (#58459)
- measure: `$S/stepfit.py LOG` on a traffic run with `--decode-log-interval 1` and SGLANG_LOG_MS=1: the fitted terms and the chunk per budget; compare with the prefill step spread in schedlog
- bound: the gap between the fixed chunk and the budget chunk at the traffic's context mix: at long context a smaller chunk cuts the stall per step (decode p10), at short context a larger one cuts prefill steps (first-token time); the gain is zero where the fixed chunk already sits at the budget
- fails: a chunked continuation logs no prefix in `#cached-token`, so the fit underestimates long-context steps; host jitter and graph replays are outside the fit; the context grows during a run, so refit on log lines from late in the run
- sources: https://arxiv.org/abs/2403.02310; https://arxiv.org/abs/2503.22562; https://arxiv.org/abs/2504.08784; https://github.com/vllm-project/vllm/pull/58459
```bash
python3 $S/stepfit.py /workspace/server.log --budget-ms 60 --context 100000
```

## Long prompts share the prefill lane instead of holding it
- signals: run.ttft_p90, map.warm_wait, log.pending_tokens, step.prefill_ms
- stage: queue
- mechanism: only one chunked request exists at a time and it takes the chunk budget first every step, so a short warm turn arriving behind a long cold prompt waits for all its chunks. Reserving part of each step's budget for shorter waiting requests (head-of-line relief) lets them finish in one step while the long one advances more slowly
- where: `shortest_prefill_chunk_limit` in managers/schedule_policy.py (active only with `--schedule-policy shortest-prefill-first`); `adder.chunked_req_limit` in `_get_new_batch_prefill_raw`; vLLM's `max_long_partial_prefills` (v0.10 scheduler config) and `--long-prefill-token-threshold`, adaptive since vLLM #58459
- measure: `$S/stalls.py RESULT_DIR`: first-token p90 of requests with few uncached tokens against their own prefill time; schedlog's pending prefill tokens while a long prefill runs
- bound: the short requests' first-token excess (their p90 minus their own prefill time) while a long chunked prefill was in progress; the long request's first-token time rises by the budget share given away
- fails: arrivals rarely overlap a long prefill; the reserved share starves the long prompt under a steady stream of short ones unless it is bounded
- sources: https://docs.vllm.ai/en/v0.10.2/api/vllm/config/scheduler.html; https://github.com/sgl-project/sglang/pull/40024
```bash
grep -n "def shortest_prefill_chunk_limit" -A22 /ref/sglang/python/sglang/srt/managers/schedule_policy.py
```

## Shortest uncached prompt first with aging
- signals: run.ttft_p90, map.warm_wait, log.queue, run.income
- stage: queue
- mechanism: order the waiting queue by prefill work still to do (prompt plus output minus prefix match), with credit for the work the server did since arrival so no request starves; short jobs leave first, which minimises mean wait when lengths are skewed (SJF/SRPT). Use only what a server knows at admission: the uncached length and cache state, never the requested output length (with the traffic's fixed-length requests that is the true length, so keying on it special-cases the graded traffic)
- where: `--schedule-policy shortest-prefill-first` (`_sort_by_shortest_prefill`, no aging in 0.5.22, requires the radix cache), `hrrn` (`_sort_by_hrrn`: ratio of prefill tokens processed since arrival to uncached length, fed by `processed_tokens_counter`); `calc_priority` in managers/schedule_policy.py
- measure: `$S/order_sim.py RESULT_DIR` replays the run's arrivals and uncached lengths through fcfs, suf, suf+age and hrrn; then each stock policy against fcfs on the same seed: first-token p90, unfinished requests
- bound: the modelled mean and p90 wait difference between fcfs and the best order, times the queue share of first-token time (`map.warm_wait`); an open-loop model, so it is an upper bound on a closed-loop run
- fails: uncached lengths are narrow (warm turns all alike), so order changes nothing; the queue is shallow; `hrrn` (and `lpm`) fall back to fcfs above 128 waiting (`WAITING_QUEUE_PREFIX_MATCH_MAX`); hrrn ages on prefill tokens only, so decode-only stretches age nobody
- sources: https://arxiv.org/abs/2408.15792; https://github.com/sgl-project/sglang/pull/40024; https://github.com/sgl-project/sglang/pull/32911
```bash
python3 $S/order_sim.py /tmp/traffic --chunk 8192 --aging 0.5
```

## Deadline-aware order for a percentile gate
- signals: run.ttft_p90, map.warm_wait, run.income
- stage: queue
- mechanism: the first-token gate is a percentile, so what counts is how many requests miss it. Ordering by slack (gate minus time waited minus predicted prefill) and moving requests that can no longer make the gate behind those that still can minimises the count of misses; every request is still served, in time to finish (QLM's waiting-time estimator, JITServe's SLO-aware ordering)
- where: a sort key beside `_sort_by_hrrn` in managers/schedule_policy.py, using `time_stats.wait_queue_entry_time` and a prefill-time estimate (stepfit's prefill fit); the queue sort in `calc_priority`
- measure: from RESULT_DIR, the requests over the gate split by their own prefill time: a miss whose own prefill fits the gate was lost to waiting (the script below)
- bound: misses whose own prefill fits the gate are the most reorder can save; turn the count into a first-token p90 by re-ranking the measured distribution without them
- fails: the misses are long cold prompts whose own prefill exceeds the gate (only prefill speed helps); late requests pushed back too far fail completion at the drain deadline; the estimate of prefill time is wrong at long context
- sources: https://arxiv.org/abs/2407.00047; https://arxiv.org/abs/2504.20068; https://arxiv.org/abs/2404.16283
```bash
python3 - /tmp/traffic 10 30000 <<'E'   # RESULT_DIR, first-token gate (s), prefill tok/s (schedlog's input throughput)
import json, sys; d, gate, rate = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
R = [r for r in json.load(open(d + "/details.json"))["records"] if r.get("ok") and not r.get("primer") and r.get("t_first")]
miss = [r for r in R if r["t_first"] - r["t_send"] > gate]
own = lambda r: (r["input_tokens"] - min(r.get("cached_tokens") or 0, r["input_tokens"])) / rate
print(f"{len(miss)}/{len(R)} over the gate; {sum(own(r) < gate for r in miss)} of them could fit by their own prefill")
E
```

## Locality order with a fairness deficit
- signals: run.cache_hit, map.thrash, map.warm_wait, run.ttft_p90
- stage: queue
- mechanism: longest-prefix-match order keeps hot prefixes resident but starves requests with no match; a deficit counter per prefix group (DLPM) admits by locality until a group's deficit runs out, which keeps most of the hit rate with a bound on any group's wait. VTC is the same counter without locality
- where: `_sort_by_longest_prefix` and `_compute_prefix_matches` (in-batch prefix deprioritisation) in managers/schedule_policy.py; `--schedule-policy lpm` and `dfs-weight` as the stock baselines
- measure: lpm against fcfs on run.cache_hit, map.thrash and the first-token tail; the starvation shows as a first-token max far above p90 under lpm
- bound: thrash tokens (`map.thrash_tokens`) an order could have served from cache, times prefill time per token; the queue depth bounds the reorder window
- fails: the queue is short, so nothing can be reordered; above 128 waiting lpm turns into fcfs; the radix cache off turns every cache-aware order into fcfs
- sources: https://arxiv.org/abs/2501.14312; https://arxiv.org/abs/2401.00588; https://arxiv.org/abs/2312.07104

## Preemptive order by service received (skip-join feedback queue)
- signals: run.ttft_p90, map.warm_wait, log.retractions, log.queue
- stage: queue
- mechanism: output length is unknown at admission, so rank requests by service already received: a request enters a level chosen from its prompt length, drops a level after each quantum of decode, and a long-running request yields its slot to newer short ones; the preempted one keeps or recomputes its KV (FastServe's skip-join MLFQ)
- where: `preempt_to_schedule` (priority preemption, threshold `--priority-scheduling-preemption-threshold`) and the queue sort in managers/schedule_policy.py; `retract_decode` in managers/schedule_batch.py; levels are new code
- measure: the output-length spread of the trace (`workload.py`): the gain needs a heavy tail and a full running batch with a queue (schedlog's queue-why "cap full"); the cost is preempted KV recomputed (retraction lines, `sglang:num_retracted_input_tokens_total`)
- bound: the short requests' queue wait while long ones hold the slots, minus the re-prefill of every preemption (its uncached and generated tokens at the prefill rate)
- fails: the cap does not bind (no one waits for a slot); preempted KV is freed without cache credit, so recompute eats the gain; under a closed loop, shortening some waits lengthens others
- sources: https://arxiv.org/abs/2305.05920; https://www.usenix.org/conference/osdi22/presentation/yu

## Session-level attained service and the critical path
- signals: run.income, run.ttft_p90, map.warm_wait, log.queue
- stage: queue
- mechanism: an agentic session is a program of many calls; a parent waits for its foreground subagents and nothing waits for a background one. Ordering calls by their program's attained service (Autellix PLAS) or by the longest observed critical path of a multi-threaded program (ATLAS) cuts program completion time, which in a closed loop is lane throughput. No session id arrives, so the key must come from what the server sees: the radix-tree lineage a request's prefix match ends in
- where: a session tag recorded on the tree node a finished request checkpoints (`tree_cache.checkpoint`, called from `release_kv_cache` in mem_cache/common.py) and read at `match_kv_cache`; the waiting-queue sort in `calc_priority`; the `routing-key` policy (`_sort_by_routing_key`) is the stock hook keyed by the `x-smg-routing-key` header (`extract_routing_key`), which this traffic does not send
- measure: `$S/lanes.py RESULT_DIR --sessions /traffic/*/data/sessions.jsonl.gz`: first-token time, stream speed and end-to-end time per stream class, and the lane busy share
- bound: lanes.py's price line: a cut of d in the latency of calls on the critical path adds at most 1/(1 - s*d) - 1 of throughput, s the busy share; background calls contribute nothing to s
- fails: the prefix lineage is ambiguous where sessions share a long system prompt; with one request in flight per lane most of the time there is nothing to reorder; it starves long sessions without a bound
- sources: https://arxiv.org/abs/2502.13965; https://arxiv.org/abs/2405.19888; https://arxiv.org/abs/2511.02230
```bash
python3 $S/lanes.py /tmp/run_c8 /tmp/run_c16 --sessions '/traffic/*/data/sessions.jsonl.gz'
```

## Requests that hold KV go first
- signals: map.thrash, log.retractions, map.cold_prefill, cache.other_loss
- stage: queue
- mechanism: a retracted request goes back through `_add_request_to_queue`, which appends it and stamps a new queue entry time, so under fcfs it waits behind every later arrival while its cached prefix ages out. Re-admitting requests with sunk work (retracted, or holding KV blocks) before fresh ones keeps that work (vLLM #58947 replaced its skipped-waiting queue with a KV-holding one for this reason)
- where: `_add_request_to_queue(req, is_retracted=True)` and `update_running_batch` in managers/scheduler.py; the queue sort in managers/schedule_policy.py
- measure: retraction lines in the server log (`$S/schedlog.py`), `sglang:num_retracted_*` counters (`$S/metrics_delta.py`), and the first-token time of the restarted requests
- bound: tokens re-prefilled after retraction (`map.thrash_tokens` for those requests) times prefill time per token, plus their extra queue wait
- fails: no retractions (the pool never fills at decode), so nothing is bounded; re-admitting a retracted request at once can retract it again (raise its priority, not its admission)
- sources: https://github.com/vllm-project/vllm/pull/58947; https://arxiv.org/abs/2309.06180
```bash
grep -n "def _add_request_to_queue" -A16 /ref/sglang/python/sglang/srt/managers/scheduler.py
```

## Retraction that keeps the victim's KV
- signals: log.retractions, map.thrash_tokens, cache.other_loss, log.kv_pool
- stage: memory
- mechanism: `release_req` frees a retracted request's KV beyond its protected prefix without inserting it into the tree (a TODO in the source), so its prompt suffix and every generated token are recomputed. Inserting the KV into the radix tree as evictable, then evicting only the pages the next decode needs, turns the restart into a cache hit when pressure passes. Victim choice: `--retraction-policy length` retracts the request with the fewest generated tokens and the longest input first; InferCept's min-waste rule picks by memory-time waste
- where: `release_req` in managers/schedule_batch.py (`release_kv_cache(req, tree_cache, checkpoint=False)`); `release_kv_cache` in mem_cache/common.py (its checkpoint path asserts a finished request on a tree with recurrent state); `_get_decode_retraction_order`; `SGLANG_RETRACT_DECODE_STEPS`
- measure: retraction events and requests (schedlog), retracted input and output tokens (metrics_delta), and whether pool use at decode sits near 1 (`log.kv_pool`)
- bound: retracted tokens times prefill time per token, times the share still cached when the request is re-admitted
- fails: retractions are rare at the served load; on a hybrid model the recurrent state of an unfinished request cannot be checkpointed by the stock path; the inserted KV is evicted before the restart
- sources: https://arxiv.org/abs/2402.01869; https://github.com/sgl-project/sglang/pull/30573
```bash
grep -n "we may want to insert into the tree" -B3 -A6 /ref/sglang/python/sglang/srt/managers/schedule_batch.py
```

## Memory-aware admission and the running cap
- signals: log.queue, log.kv_pool, log.state_pool, log.retractions, map.warm_wait
- stage: memory
- mechanism: decode throughput is B / TPOT(B); admission decides B. A request is admitted when its prompt plus a reserve for every running request's remaining output fits in free plus evictable pool; the reserve is the remaining length clipped at `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION` times `new_token_ratio` (1.0 for a request that must run to its length), so it is exact for fixed-length traffic and only the clip and the cap leave room to gain
- where: `PrefillAdder._get_running_request_total_token_offset`, `add_one_req`, `budget_state` in managers/schedule_policy.py; `NewTokenRatioTracker` in managers/scheduler_components/new_token_ratio_tracker.py; `--max-running-requests`, `--schedule-conservativeness`; the `batch_is_full` latch in `_get_new_batch_prefill_raw`
- measure: `$S/schedlog.py`: "lines with a queue" split into cap full, pool full and neither (state slots, the clip, a request too large for the free pool), with per-token time by batch size beside it
- bound: income from raising B to the limit the split names: decode share times (1 - (TPOT(B2)/TPOT(B1)) * (B1/B2)) from schedlog's per-token time by batch; zero when no line has a queue
- fails: the offered load never reaches the cap; a state pool caps B below the KV limit (serving-cache); a larger B passes the graph ladder's top (serving-fusion); raising B past the knee lengthens every request
- sources: https://arxiv.org/abs/2309.06180; https://docs.sglang.io/advanced_features/hyperparameter_tuning.html; https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/useful-runtime-flags.html
```bash
python3 $S/schedlog.py /workspace/server.log --after 300 --timeline 60 | head -30
```

## Hold prefill so admissions arrive in groups
- signals: map.cold_prefill, step.prefill_ms, step.small_kernels, step.draft
- stage: queue
- mechanism: when each admission carries a fixed cost (a draft prefill pass, host work, a small forward), wait until several slots are free and admit them as one batch, trading a bounded delay for fewer fixed costs
- where: `--min-free-slots-delay`, `MinFreeSlotsDelayer` (managers/min_free_slots_delayer.py; auto-enabled for DFlash when unset); `--enable-prefill-delayer`, whose stated use is data-parallel attention
- measure: schedlog's new-seq per prefill batch and prefill step time: most admissions at one sequence with a fixed cost over a fifth of the step is where it applies
- bound: prefill steps removed times their fixed cost, minus the added wait of held requests (at most the time for N slots to free)
- fails: the delay lands on the first-token gate; admissions already batch; closed-loop lanes deferred lose throughput (the records' failures.md W10)
- sources: https://github.com/sgl-project/sglang/pull/29089; https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/min_free_slots_delayer.py

## Prefill and decode kernels overlapped in one attention launch
- signals: map.decode, hw.decode_hbm, hw.prefill_tensor, kernel.attention
- stage: decode
- mechanism: a mixed step runs a compute-bound prefill attention and a bandwidth-bound decode attention one after the other; one kernel that assigns them to different SMs (POD-Attention), or overlapped nano-batches (NanoFlow), fills both resources and shortens the mixed step
- where: the attention backend's extend path for mixed batches (`refs grep "forward_extend" --repos sglang`); nothing ships in the engine, so this is a kernel change on top of mixed batching
- measure: `roofline step` on a trace of mixed steps: prefill and decode attention as serial kernels, each under its roof
- bound: min(prefill attention, decode attention) time of a mixed step, times the share of steps that are mixed
- fails: mixed batching is off or rare; attention is a small share of the step; two streams give the same overlap with no new kernel
- sources: https://arxiv.org/abs/2410.18038; https://arxiv.org/abs/2408.12757
