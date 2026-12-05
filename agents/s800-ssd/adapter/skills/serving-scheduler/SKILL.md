---
name: serving-scheduler
description: "Load when waiting, not per-token speed, decides the result: first-token time far above the request's own prefill (map.warm_wait, run.ttft_p90, log.queue), a slow streaming tail while long prompts prefill (run.decode_p10, step.prefill_ms), retractions (log.retractions), a running batch below its cap with a queue, or income that stops rising with load (the knee). Covers SGLang's step loop (admission, batch composition, chunked and mixed prefill, queue order, preemption and retraction, the running cap), the state of the art in engines and papers, how to price a change from a log, and scripts that read the server log, /metrics and a traffic result."
---

# The scheduler: who runs this step, for a closed-loop agentic load

The reference cards for this layer are `techniques.md` beside this page (`techniques --skill serving-scheduler`,
`techniques --signal run.decode_p10`, `techniques show NAME`), looked up when a measured loss matches one; a
scheduling design no card holds is as valid. Scripts are in `scripts/` beside this page
(`S=<this page's directory>/scripts`); each reads a log or a RESULT_DIR, takes seconds and no GPU:
`schedlog.py` (server log: batch, queue and why, pool use, prefill held decodes, retractions, step times, timeline),
`stepfit.py` (step-time model and the chunk for a time budget), `stalls.py` (stream speed against co-running prefill;
first-token time against own uncached work), `order_sim.py` (queue orders replayed offline), `lanes.py` (busy share,
the response-time law, the load knee, latency by stream class), `metrics_delta.py` (server queue time from /metrics).

cost: about 4.4k tokens to read; the scripts take seconds; a policy change is builder work and a paired check under load
(`--route load`, or a paired traffic run).
skip when: first-token time is close to the request's own prefill, no decode waits behind a prefill (mixed or warm traffic), no retractions, and the running batch is not held below its cap by a queue.

## The step loop in 0.5.22, as it bears on latency

One Python loop forms every batch (`get_next_batch_to_run`, managers/scheduler.py). Read it once end to end; these are
the decisions it makes, in order, each step:

1. **Merge.** The last prefill batch joins the running batch; the one request being chunked (`self.chunked_req`, at
   most one) is held out.
2. **Prefill first.** If a prefill batch can be formed it runs, not a decode ("Run prefill first if possible"). Without
   `--enable-mixed-chunk`, every running decode waits that step. A cold prompt of U uncached tokens runs
   `ceil(U / chunk)` consecutive prefill steps (the chunked request is continued first, every step), so streaming
   stalls for all of them. `--prefill-decode-interval` (serving-decode) inserts decode rounds; mixed chunking carries the
   decodes inside the prefill step. vLLM's chunked-prefill scheduler does the opposite: decodes are scheduled first and
   prefill fills the remaining token budget.
3. **Order.** `calc_priority` sorts the waiting queue by `--schedule-policy` (managers/schedule_policy.py): `fcfs`
   (no sort), `lpm`, `dfs-weight`, `hrrn`, `shortest-prefill-first`, `lof`, `random`, `routing-key`; `priority` with
   `--enable-priority-scheduling`.
4. **Admit.** `PrefillAdder` walks the sorted queue and stops at the first request that does not fit three budgets: the
   step's input tokens (`--max-prefill-tokens`, minus mixed decode tokens), the chunk (`--chunked-prefill-size`), and
   memory: free plus **evictable** cache, minus a reserve for every running request's remaining output (clipped at
   `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`, times `new_token_ratio`; ratio 1.0 for a request that must run to its
   length). The walk is head-of-line: one large request at the head blocks the smaller ones behind it. When admission
   fails on memory, `batch_is_full` latches and no prefill is tried until a request leaves the batch
   (priority preemption and hybrid sliding-window pools reset it every step).
5. **Decode and retract.** `update_running_batch` checks the next step fits (`check_decode_mem`); if not,
   `retract_decode` removes requests (`--retraction-policy length`: fewest generated tokens, then longest input, first)
   until it fits. `release_req` frees their KV beyond the cached prefix **without inserting it into the tree** (a TODO
   in the source), and `_add_request_to_queue` puts them at the back with a new entry time.

On a model with recurrent state, a fourth budget binds: state slots (`rem_mamba_slots`, `mamba usage` in the log).

## What this traffic does to that loop

- **Closed loop.** Each lane sends a request only after the one it follows has finished, plus a recorded gap. So the
  load obeys the response-time law `X = N / (R + Z)` (N lanes, R response time, Z think time): below the knee R is flat
  and throughput grows with N; past it R grows and throughput stops. A lane is busy (at the server) a share s of its
  time; a cut d in every latency gives at most `1/(1 - s*d)` times the throughput at the same N. `lanes.py` prints s,
  Z, per-lane throughput by load and the knee.
- **Growing contexts.** Most turns re-send the conversation: a long cached prefix plus a short uncached suffix, so
  first-token time of a warm turn is mostly waiting, not work. Cold prompts (a session's start, a new subagent) are long
  and uncached: they are the prefills that stall decodes and block the queue head.
- **Sessions with subagents.** A parent waits for its foreground subagents; nothing waits for a background one. The
  server sees no session id (`routing-key` reads the `x-smg-routing-key` header, which is not sent); any session-aware
  policy derives its key from the prefix lineage. `lanes.py --sessions` shows latency per stream class.
- **Gates.** The first-token gate is a p90 over requests and the stream-speed gate a p10 of per-request rates
  `(n-1)/(t_last - t_first)`: one decode stall of S seconds inside a request lowers its rate by
  `S / (t_last - t_first)` of itself (that span includes the stall). Completion is gated too: reorder and delay, never refuse.

## From a measured signal to a technique

| measured (tool) | reading | technique (techniques.md) |
|---|---|---|
| held decode-steps share high, decode stalls of many prefill steps (`schedlog.py`, ms log); stream p10 falls with co-running prefill (`stalls.py`) | decodes wait behind chunked prefill | stall-free token budget; mixed prefill and decode; chunk from a step-time model |
| short-uncached requests with long first-token time (`stalls.py`), `map.warm_wait` large | head-of-line blocking in the queue or behind one chunked prompt | long prompts share the lane; shortest uncached first with aging; deadline-aware order |
| a queue with the batch at its cap (`schedlog.py` queue-why "cap full") | the cap binds | memory-aware admission and the running cap; order by service received |
| a queue with pool use near 1, or neither cap nor pool | memory or state slots bind; the reserve or the latch | memory-aware admission (serving-cache for the pool split) |
| retraction lines, `sglang:num_retracted_*` rising (`metrics_delta.py`) | decode ran out of KV, work is recomputed | requests that hold KV go first; retraction that keeps the victim's KV |
| hit rate below what the cache model says, starvation under `lpm` | order spends the cache, or locality starves | locality order with a fairness deficit (and serving-cache) |
| per-lane throughput falls at higher N (`lanes.py`) | past the knee: R grows with load | whatever binds at the higher load (re-read its map; the records' failures.md W17), then the load step |
| single-sequence prefill batches with a fixed cost each | admissions do not batch | hold prefill so admissions arrive in groups |

## Pricing a change from the profile (worked, with example numbers)

- **Decode is Little's law.** `output tok/s = B / TPOT(B)`. `schedlog.py` prints TPOT by batch bucket from the log
  (B / gen throughput). Example: B 24 at 30 ms gives 800 tok/s; B 40 at 38 ms gives 1,053 tok/s: +32% decode throughput,
  but each request streams at 26 instead of 33 tok/s, so read the p10 gate before buying it.
- **Stalls.** With held share h (decode request-steps spent waiting in prefill-only steps), removing them raises a
  streaming request's rate by at most `1/(1-h)`: h = 0.13 bounds the gain at +15%, more for the p10 request whose own
  stall share is larger (`stalls.py` slow quartile). Subtract the mixed step's extra time.
- **Order.** `order_sim.py` gives the modelled mean and p90 wait per order; the gain is that difference times the queue
  share of first-token time. It is open-loop, so it is an upper bound.
- **Latency into income.** In the closed loop, a 20% cut in the latency of busy-share 0.6 lanes bounds throughput at
  `1/(1 - 0.12)`, +13.6% at the same N; at a higher N the same cut moves the knee (`lanes.py` on two loads).
- **Price it at the load step.** An order, chunk or interleave change conserves the GPU's work, so at the run's load
  it mostly moves the tails, and a price at that load reads near zero. The tails are what cap the load: the design's
  income is the highest load that holds the SLO with it, against the highest without it. `simulate price --from M<k>
  --moves share=0.5` (decode's GPU share while prefills wait; also `chunk=`, `order=fcfs|spf|lpm`, `aging=`, `cap=`)
  replays the run's own sessions on its fitted costs over a band of loads and prices exactly that, in seconds and with
  no GPU; `explore bench P<k> --moves ...` files it. Its paired check is `--route load` (`quick-check` under load: one
  short paired window of the task's traffic); the outer loop runs such quick checks too, each in a GPU window queued
  like a builder's benchmark. A design here that reads as "it buys latency margin, not income" is priced at the wrong
  load.
- **Check the arithmetic.** `B / TPOT` should match measured output tok/s, and `N / X - R` should give a think time
  close to the recorded gaps; if not, one measurement is wrong.

## Why a screen (a short window) lies

Let ρ = λ/μ. At or above saturation queue depth grows linearly in time, so a diverging run's mean wait measures the run
length: averaging `(ρ-1)t` over `[0, T]` gives `(ρ-1)T/2`. Below it, an M/M/1 queue relaxes in time of order
`1/(1-ρ)²`: a short run at high load measures the transient from an empty queue, and slightly above saturation it looks
better still. Harnesses that average only completed requests hide the divergence; count unfinished requests. A closed
loop cannot diverge (if latency rises, offered load falls), so capacity is the highest load that still passes on a
full-window run: ladder it (a screen filters loads and never establishes one; the records' failures.md W11), and watch
running batch, queue depth and retractions beside latency.
μ falls as load rises (context per request grows, blocks per request grow every decode step, retraction wastes work),
so a load reached through a burst can collapse where the same load approached gently holds.

## Prefill and decode, chunking and mixing

A decode step reads every weight to make one token per request (arithmetic intensity about B); a prefill chunk of C
tokens does C times the work on the same read (intensity about C). Decode is bandwidth-bound at every reachable batch,
prefill compute-bound at any realistic chunk, so prefill tokens can ride in a decode step almost free, and an unchunked
prefill in a decode batch makes every decode wait: Sarathi-Serve measured naive hybrid batching raising the time
between tokens up to 28.3x over a decode-only batch. Chunked prefill is exact (each chunk attends to all earlier keys);
it costs KV re-reads (chunk k reads the k-1 before it), lower intensity at small chunks, and tile quantization
(Sarathi-Serve: chunk 257 took 32% longer than 256; keep chunk plus piggybacked decodes on the tile size). Chunking
alone helps per-token latency and hurts first-token time; mixing alone does the reverse; the budget is chosen against
both gates.

## Ordering: what the stock policies do

Queueing delay comes from length skew: with uniform sizes it is small even at high load. Shortest-job-first minimises
mean wait but needs a size; output length is unknown at admission (learned rankers reach Kendall's tau 0.54-0.62
against an oracle's 0.74-0.84, arXiv 2408.15792). Use what a server knows: uncached prompt length, session lineage,
cache state. Do not key on the requested output length: with the traffic's fixed-length requests it is the true length, and
keying on it special-cases the graded traffic.

- `shortest-prefill-first`: sorts by uncached tokens (prompt plus output so far minus prefix match), ties by entry time;
  caps the running chunk to leave budget for shorter waiting requests (`shortest_prefill_chunk_limit`). No aging in
  0.5.22; refuses to start without the radix cache.
- `hrrn`: response ratio with token-based aging (prefill tokens processed since arrival over uncached length, from
  `processed_tokens_counter`); decode-only stretches age nobody; fresh arrivals tie and go by request id.
- `lpm` and `hrrn` fall back to fcfs above 128 waiting (`WAITING_QUEUE_PREFIX_MATCH_MAX`), when order matters most;
  every cache-aware policy falls back to fcfs with the radix cache off.

Compare each with fcfs on first-token p90, the stream p10 and unfinished requests at the same load. A design goes
further: aging that counts decode work, a session key, a deadline, or the cost of a preemption.

## The state of the art, by mechanism

| mechanism | in engines | in papers (their numbers, their setups) |
|---|---|---|
| iteration-level batching | every engine; the llama.cpp server's continuous batching over `-np` slots | Orca (OSDI 22) |
| token budget, chunked prefill, piggybacked decodes | vLLM V1 (one `{request: tokens}` budget, no prefill/decode phase, `--max-num-batched-tokens`); TRT-LLM chunked context; LMDeploy `max_prefill_token_num`; TGI `--max-batch-prefill-tokens`; SGLang `--enable-mixed-chunk` | SARATHI 2308.16369; Sarathi-Serve 2403.02310 (stall-free); DeepSpeed-FastGen 2401.08671 (Dynamic SplitFuse) |
| long-prompt limits, adaptive budget | vLLM `--long-prefill-token-threshold` (load-adaptive, #58459), `max_long_partial_prefills`; SGLang spf chunk cap | Niyama 2503.22562 (dynamic chunking); SLOs-Serve 2504.08784 |
| when waiting requests join | TGI `waiting_served_ratio`, `max_waiting_tokens`; SGLang `--min-free-slots-delay` | |
| no-eviction versus max-utilisation admission | TRT-LLM `GUARANTEED_NO_EVICT` / `MAX_UTILIZATION`; SGLang reserve and `--schedule-conservativeness` | S3 2306.06000 (length-predicted memory) |
| size-based and preemptive order | SGLang spf, hrrn, priority preemption; vLLM `--scheduling-policy priority` | FastServe 2305.05920 (skip-join MLFQ); learning to rank 2408.15792; TRAIL 2410.01035 |
| SLO-aware order | | QLM 2407.00047; Andes 2404.16283; JITServe 2504.20068 |
| locality and fairness | SGLang lpm, dfs-weight | SGLang 2312.07104; VTC 2401.00588; DLPM 2501.14312; Preble 2407.00023 |
| program and session awareness | SGLang `routing-key` (header) | Autellix 2502.13965 (PLAS, ATLAS); Parrot 2405.19888; Continuum 2511.02230 (KV time-to-live across tool calls); InferCept 2402.01869; KVFlow 2507.07400 |
| sunk-work-first, retraction | vLLM KV-holding waiting queue (#58947); SGLang `--retraction-policy` | InferCept (min-waste preserve/discard/swap) |

Disaggregated prefill and decode (DistServe 2401.09670) needs two devices; on one GPU its lesson is to keep the two
phases from stalling each other inside one step.

## What to verify on the engine in front of you

- **Is the flag read?** `--num-continuous-decode-steps` is declared in arg_groups/fields/schedule.py and read nowhere
  in 0.5.22 (only field_order.py names it): it changes nothing. `--enable-dynamic-chunking` acts only with pipeline
  parallelism. Grep the field before planning on any flag (the records' failures.md W15).
- **Does the policy start?** `shortest-prefill-first` raises without the radix cache; read the boot log after ten
  seconds rather than trusting `--help`.
- **Parity.** Mixed batches and any change to batch composition: greedy outputs identical at batch 1 and a full batch,
  and the behaviour tests on a server that has just served a traffic run (records: W1); `echo-check` after a cache change.
- **The path ran.** A new order or budget logs once when it fires; see it in the server log before reading a result.
- **Hybrids.** The Mamba strategy decides whether overlap scheduling stays on (`--mamba-radix-cache-strategy`, boot log).

## Failure modes

The measured cases behind these are rows of the records' failures.md (`explore examples --layer scheduler` for more).

- Admission that refuses or caps cold work starves lanes (W7): primers open sessions; reorder, never refuse.
- Deferring prefill on closed-loop lanes shrinks the running batch and can collapse prompt throughput (W10); a deferral is
  priced against the lane's next request, and with mixed chunking on it only adds latency.
- Mixed chunking can make a hybrid's outputs batch-dependent (W1).
- On a hybrid, every chunk end can donate a recurrent-state checkpoint: a design that cuts long prompts into smaller
  chunks multiplies the checkpoints, fills the state-slot pool and evicts the sessions' prompt-end states, so whole
  contexts are prefilled again (records: `explore examples chunk checkpoints`). Read `mamba usage` and
  re-prefilled-after-cached tokens beside the stall share; keep chunk ends on the checkpoint grid, or thin the
  donation, as part of the same design.
- A load step judged on income alone misses the loss that newly binds there, such as cache thrash (W17).
- Screens (short windows) overstate income (W11); changes judged alone on a weak base can lose alone and win together (W8).

## Retrieve more

```bash
techniques --skill serving-scheduler; techniques --signal run.ttft_p90; techniques show "mixed prefill"
grep -n "def get_next_batch_to_run\|def _get_new_batch_prefill_raw\|def update_running_batch\|def _add_request_to_queue" /ref/sglang/python/sglang/srt/managers/scheduler.py
grep -n "class PrefillAdder\|def add_one_req\|def add_chunked_req\|def preempt_to_schedule\|def calc_priority" /ref/sglang/python/sglang/srt/managers/schedule_policy.py
grep -n "def retract_decode\|def _get_decode_retraction_order\|^def release_req\|def mix_with_running" /ref/sglang/python/sglang/srt/managers/schedule_batch.py
grep -rn "num_continuous_decode_steps" /ref/sglang/python/sglang/srt/   # 2 hits: declared, ordered, never read
refs grep "kv_holding_waiting|long_prefill_token_threshold" --repos vllm --glob '*.py'
refs grep "_sort_by_hrrn|shortest_prefill|prefill_decode_interval" --repos sglang
prsearch search "scheduler shortest prefill aging" --repos sglang --state all
prsearch search "chunked prefill decode stall token budget" --repos vllm,sglang --state all
python3 $S/schedlog.py /workspace/server.log --after 300 --timeline 60
python3 $S/lanes.py /tmp/run_c8 /tmp/run_c16 --sessions '/traffic/*/data/sessions.jsonl.gz'
```

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: managers/scheduler.py, schedule_policy.py, schedule_batch.py,
scheduler_components/metrics_reporter.py and new_token_ratio_tracker.py, mem_cache/common.py, arg_groups/fields/schedule.py,
speculative/spec_info.py, observability/metrics_collector.py.
