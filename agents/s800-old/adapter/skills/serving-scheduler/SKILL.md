---
name: serving-scheduler
description: "Load when a scheduler design is taken up, or when queueing rather than per-token speed binds (queue delay in TTFT, the running cap, a latency gate): the five scheduler decisions (admission, composition, order, preemption, eviction), flag probes, prefill/decode interference and chunking, and the policy changes worth building in the engine."
---

# The scheduler: five decisions, made every step, for a workload it cannot see

cost: about 3.7k tokens to read; flag probes are traffic runs; a policy change is builder work.
skip when: queue delay is a small share of TTFT and the running cap does not bind: the engine admits what arrives.

The scheduler decides which requests run now. It is the least glamorous subsystem and usually the one
holding your income, because every one of its decisions was tuned for traffic that is not yours — and it is Python,
so a policy beyond the stock ones is a patch to `/ref/sglang`, not a flag.

## The five decisions

Strip away the naming and every engine makes the same five choices on a loop:

1. **Admission** — which waiting requests enter the running batch?
2. **Composition** — does this step run prefill, decode, or a mix?
3. **Order** — which waiting request goes first?
4. **Preemption** — when memory runs short, who gets paused, evicted, or *retracted* and restarted?
5. **Eviction** — when the cache is full, whose blocks are dropped? That one lives in the **serving-cache** skill,
   and it is not separable from admission — see below.

Find each in the source rather than guessing which flag maps to which. Search by concept: `schedule_policy`,
`retract`, `preempt`, `get_next_batch`, `budget`. Read the batch-forming loop end to end once — it is a few
hundred lines, and it produces every latency number you are graded on.

## The arithmetic

**Little's law**, applied to the decode subsystem, gives an identity worth memorizing:

```
B = λ · O · TPOT          so       output_tokens_per_sec = B / TPOT
```

`B` = running batch size, `λ` = arrival rate, `O` = mean output length. **Decode throughput is running batch
divided by per-token latency, exactly.** TPOT and concurrency are therefore not independent knobs, and the
maximum sustainable rate `λ_max = B_max / (O · TPOT(B_max))` saturates, because TPOT rises with B.

If in-flight demand exceeds what the concurrency cap can hold, **the cap is the constraint and no per-token
speedup will fix it.** That is the most common reason a configuration that looks fast fails a full-length
run.

## Why a short window lies to you, and the reason

Let ρ = λ/μ. Below saturation the queue has a stationary distribution; at or above it there is none, and
queue depth grows linearly in wall-clock: `W(t) ≈ (ρ−1)t`.

- **A diverging run's mean measures your run length, not your system.** Averaging `(ρ−1)t` over `[0,T]`
  gives `(ρ−1)T/2` — double the window, double the reported mean. A "TTFT p90 of 170 s" is a fact about a
  600-second window, not about the server.
- **Even below saturation, convergence takes time that explodes near it.** Relaxation time for an M/M/1
  queue goes as `1/(1−ρ)²`: at ρ = 0.9, tens of seconds; at ρ = 0.99, over an hour. **A short run at high
  load measures the transient from an empty queue**, and every percentile it reports is a property of the
  initial condition. Slightly *above* saturation a short run looks even better, because the ramp has not had
  time to climb. This is the theory behind "validate at full length"; it is not a style preference.

Two more measurement traps:

- **Survivorship bias.** Harnesses that report over requests *completed* within the window silently drop the
  long-queued ones, so mean and p99 both look bounded while the system diverges. Always report the count of
  unfinished requests.
- **A closed-loop harness cannot diverge, structurally.** With N fixed clients resubmitting on completion,
  `λ = N/W` — if latency rises, offered load falls and ρ can never exceed 1. Our traffic is driven by
  `concurrency`, so capacity here means the highest declared concurrency that still passes the gates:
  ladder it, and watch the gates instead of waiting for a queue to diverge.

And **μ itself falls as load rises**: per-step time grows with total context; blocks-per-request grows every
decode step, so a batch feasible at admission can be infeasible 500 tokens later; retraction wastes work
exactly when load is highest. That feedback means there may be **no stable operating point** at a rate your
nominal capacity says is fine, and that a load which is stable approached gently can collapse when reached
via a burst.

## Prefill and decode want opposite things

A decode step reads every weight to produce one token per request: arithmetic intensity ≈ **B** FLOP/byte. A
prefill chunk of C tokens reads the same weights and does C times the work: intensity ≈ **C** FLOP/byte. The
ridge point is `peak_FLOPs / bandwidth` — several hundred on a typical device. So **decode is bandwidth-bound
at every reachable batch size; prefill is compute-bound at any realistic chunk.**

That gap is the opportunity. Decode has *slack* in arithmetic intensity, so prefill tokens can ride along in
the same launch almost free — the weights were being read anyway. Conversely an unchunked prefill dropped
into a decode batch adds a lumpy compute term every in-flight decode waits on; published measurements show
per-token latency inflating **up to 28×** versus a decode-only batch.

**Chunked prefill is exact** — mask each chunk to attend to all preceding keys and it is mathematically
identical to the full prefill. What it costs:

- **O(N²) KV re-reads**: split into N chunks and chunk 1's KV is loaded N−1 times.
- **Lower intensity at small chunks** — below a few hundred tokens you pay a full weight fetch for partial
  work.
- **Tile quantization, sharper than expected**: a published measurement has chunk size **257 costing 32%
  more prefill time than 256**. Make `chunk + piggybacked_decodes` a multiple of the tile size.

The two techniques are separable and you want both: hybrid batching alone improves first-token latency and
hurts per-token; chunking alone does the reverse.

## Ordering, and the opportunity most workloads do not have

Queueing delay is a **length-skew** phenomenon, not a load phenomenon: with uniform request sizes it is
negligible even at high load; with skewed lengths it can be most of total latency. Shortest-job-first fixes
it, but output length is unknown at admission, and the prediction literature reaches rank correlations of only
~0.5-0.6 against an oracle of 0.74.

**Use only what a real server knows at admission:** the uncached prompt length (prompt minus the prefix-cache
match), the session, the cache state. Do not key on `max_tokens`: with the benchmark's `ignore_eos` it equals the
true output length, so keying on it special-cases the benchmark. The sound version is **shortest uncached prompt first, with aging** (starvation is the price of any greedy order).

**Measure the stock orders first.** `--schedule-policy` (default `fcfs`; also `lpm`, `dfs-weight`, `lof`, `random`,
`priority`, `routing-key`) ships two that key on uncached work (`managers/schedule_policy.py`):

- `shortest-prefill-first`: sorts by uncached tokens (prompt + output so far − prefix match), ties by queue entry
  time, and caps the running chunked prefill to leave budget for shorter waiting ones. **No aging**: a long
  prompt can wait indefinitely behind a stream of short ones. It refuses to start without the radix cache.
- `hrrn`: highest response ratio next with **token-based aging** — priority = prefill tokens the server processed
  since the request arrived ÷ its uncached prompt length. It ages on prefill tokens only (decode-only steps age
  nobody), and fresh arrivals all tie at 0, ordered by request id, not length.
- `lpm` and `hrrn` fall back to FCFS whenever more than 128 requests wait (`WAITING_QUEUE_PREFIX_MATCH_MAX`), i.e.
  exactly when order matters most; both drop to FCFS with the radix cache off.

Compare each with fcfs on queue delay, the TTFT tail and unfinished requests. A design goes beyond them: size
order *with* aging under a deep queue, aging that counts decode work, a session key, or preemption cost.

## Admission is where the cache gets spent

In most engines the admission budget counts **evictable cache as available capacity**: a request is admitted
if it fits in free slots *plus* what can be evicted. So admission order silently decides what gets thrown
away, and nothing in the scheduler knows it is spending your hit rate to buy one more concurrent request.
Cache policy and admission are one system.

When memory runs out mid-decode, engines either **swap** KV to host or **retract** and recompute. Recompute is often
cheaper than it sounds, because already-generated tokens re-prefill in one pass instead of re-decoding step by step.
Two things to check: what order it retracts in (a sensible default is fewest-generated-tokens, longest-input first —
most sunk cost, least progress lost), and **whether a retracted request's KV is inserted into the prefix cache before
being freed**. If it is not, that request pays a full re-prefill with no cache credit; and if it then returns to the
back of an unsorted queue, sustained pressure can starve it.

## What to verify on the engine in front of you

Flag names, defaults, and even *validity* drift between versions. Checks, each a minute, each of which has
been wrong in a shipped release:

- **Does the policy you selected actually exist?** A value can appear in the CLI's accepted list *and* in
  the published documentation while not resolving in the code, so the server raises on startup. Launch for
  ten seconds and read the log; do not trust `--help`.
- **Where does the CUDA-graph ladder stop?** A decode batch above the top captured size falls back to eager
  execution. **If per-token latency roughly doubles between two adjacent loads and then stays flat, that is
  the signature.** The ladder is settable: `--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode` and
  `--cuda-graph-config` (0.5.22); check `/ref/sglang`.
- **Does the Mamba strategy keep overlap scheduling on?** On hybrids `--mamba-radix-cache-strategy auto` (the default)
  picks `extra_buffer`, which keeps it, when overlap is on (or page > 1) and the model supports it, else `no_buffer`,
  which turns it off (`arg_groups/overrides.py`): read the boot log.

## Probes that exist as flags

Quick probes: config tuning, recorded as such; none tests a scheduler design. Confirm each in /ref/sglang.

- `--schedule-policy` (above), or `priority` with `--enable-priority-scheduling` (preemption threshold 10);
  `--retraction-policy {length,priority}` (default `length`); `--max-queued-requests` (a count cap: with a
  completion gate, only a bound on queue growth, never a way to turn requests away).
- `--enable-mixed-chunk`, **off by default**: prefill batches run without the decodes riding along. Under speculation it stays on only for EAGLE, EAGLE3, DFLASH and DSPARK
  (`supports_mixed_chunk`); NGRAM and the rest turn it off (boot-log warning). It can raise per-token latency. On
  hybrids `merge_batch` resets the mamba track fields; in an earlier engagement it made a GDN hybrid's outputs
  batch-dependent (an idle server passed the tests, a loaded one need not): ship it only after greedy
  outputs match at batch 1 and a full batch and the tests pass right after traffic (serving-plan failures.md).
- `--chunked-prefill-size` (unset = engine default; -1 disables chunking): a larger chunk stalls decode longer per
  chunk, a smaller one re-reads KV more. Ladder it against both gates; never copy a cookbook's number.

## Engine changes worth building

A probe tells you which of the five decisions is costing you. Then change the decision in the engine.

**A custom ordering policy** is usually forty lines beside `_sort_by_hrrn`: a sort key over the waiting queue
(uncached prompt length, session, aging) plus the scheduler's `processed_tokens_counter`, built once the stock
orders are measured and the gap named.

**Ideas worth porting** (Python, low-medium difficulty; their own numbers are not ours):
- *Requests already holding KV go first* (vLLM #58947): a retracted or partly prefilled request is served before
  fresh arrivals, so sunk work is not wasted.
- *Adaptive long-prefill threshold* (vLLM #57951, #58459): what counts as long moves with load.
- *Time-budget chunk sizing* (DeepInfer, no gain reported): each chunk solved from a time budget with a fitted
  quadratic cost model, so a long prompt cannot stall decode. The tile-size point above applies.

**Admission ordering that completes every request.** Completion is gated, so admission may reorder and delay but
never reject, drop or truncate. Bound the work admitted per step by a token budget sized from target TTFT times
prefill throughput, admit short uncached prompts first, and let aging promote the rest.

**A batch-formation loop written for one traffic shape.** The generic loop admits greedily with a pessimism
factor. Yours knows the length distribution and the cache state. Deliberately *withholding* prefill so
admissions batch is upstream-precedented and not a flag (capping the active chunk ships in `shortest-prefill-first`).

**A closed-loop controller on the cap.** Adapt the running cap to observed cycle time; the right cap depends on
context length, which grows during the run.

Check whether the engine ships a **scheduling simulator**: policy search in CPU seconds, not GPU hours.

## Knowing whether it worked

- Measure at full length (the duration the brief gives acceptance); report **unfinished requests** too.
- Try a change on one paired seed; a new best is hedged once on the heaviest seed. Find capacity by laddering the declared
  concurrency and keeping the highest passing load, not by reading one latency number.
- Sanity-check with Little's law: `B / TPOT` should equal observed output tokens/s. If it does not, one of
  your measurements is wrong.
- Watch **running batch, queue depth and retraction count**, not only latency. A configuration that hits its
  numbers while retracting is one load step from collapse.
- Both gates, every time. Scheduling trades first-token against per-token latency almost by definition; a
  change that improves one and quietly breaks the other is the normal outcome, not the exception.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: `fields/schedule.py` (policies, retraction, mixed chunk), `managers/schedule_policy.py` (hrrn, shortest-prefill-first, the 128 fallback), `spec_info.py`, `fields/exec_.py`, `overrides.py`.
