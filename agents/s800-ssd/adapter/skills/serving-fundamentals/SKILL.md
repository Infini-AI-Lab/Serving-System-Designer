---
name: serving-fundamentals
description: "Load on the baseline run, before pricing any design, and whenever a result or an estimate makes no sense: what the traffic asks for and what the GPU can give. The income identity (billed tokens x prices / GPU-hours = completions per second x dollars per completion) and `scripts/income.py`, which prints it for a filed run with the closed-loop law, the price of one second of first-token time and one millisecond of per-token latency, and the Amdahl ceiling of every money-map share; Little's law and the response-time law X = N / (R + Z) for agentic lanes (think time, parallel streams, the load knee); prefill against decode arithmetic intensity, the ridge point and the floors of a step (weights, KV, state) on this GPU; KV and state memory per token and per request against the lanes' working set; how to read `machine` and `workload.py` exactly. The stage pages (serving-decode, serving-prefill) split a share into parts; this page says what a share is worth and which channel a design reaches income by."
---

# What the machine and the traffic are doing

cost: about 6k tokens to read; `machine`, `workload.py` and `scripts/income.py` take seconds and no GPU.
skip when: `income.py` and `workload.py` have been read for the run you are pricing from, and the design in hand names
its channel (same-load latency or capacity at a higher load) and its share.

Every design is priced the same way: which share of request time or of GPU time it removes, by how much, and through
which channel that reaches income. This page is that arithmetic and the tools that read it from a run. It does not
split a share into its causes: serving-decode does that for the stream time, serving-prefill for first-token time, and
the layer pages (cache, scheduler, speculation, kernels, fusion, runtime, specialize) own the mechanisms.

Catalog: none. What this page leads to is built in a layer and catalogued there: the load level is serving-engagement's
"Offered load from the knee of the SLO curve" (`techniques show "knee"`), the running cap and pool split are beside it,
and the request-time splits are the stage pages'. Look a loss up with `techniques --signal ID`.

## The three tools

### `machine`: the device, the checkpoint and what the engine chose

```
machine                              # nvidia-smi line, $MODEL_PATH (else the first /models/*), /tmp/server.log's boot lines
machine --model "$MODEL_PATH"        # another checkpoint directory
machine --log /workspace/explore/servers/<stamp>-<pid>.log    # an older server's log (explore keeps the last 30)
```

What it prints, and how far to trust each line:

- **The machine**: name, memory total and used, compute capability, driver. The CPU and RAM line comes from `nproc`
  and `free -g` and is labelled "this container's share"; it is the host's (roofline's container check says so). Size
  anything on host memory or CPUs from `/sys/fs/cgroup/memory.max` and `cpu.max` (`roofline` prints its `Container`
  line; the records' failures.md W4).
- **The model**: the summed size of `*.safetensors` and the config fields `num_hidden_layers`, `hidden_size`,
  `num_attention_heads`, `num_key_value_heads`, `head_dim`, `vocab_size`, `max_position_embeddings`, `torch_dtype`,
  read from `text_config` when the config nests one, then up to eight fields whose names match linear, mamba, ssm,
  conv, full_attention, layer_types, nextn or mtp (state pools and draft heads live there). Bytes on disk are not the
  bytes a decode step reads: a vision tower is read only on image inputs, a draft head only under speculation, and a
  routed-expert model reads the experts its rows touch (serving-specialize's moe.md).
- **What the engine chose**: every distinct log line (numbers ignored) matching `max_running_requests`, `capped to`,
  `KV Cache is allocated`, `#tokens:`, `Memory pool end`, `Mamba`, `state ... pool`, `Capture cuda graph`,
  `cuda_graph_max_bs`, `avail mem`. The scheduler's boot line carries `max_total_num_tokens=`, `chunked_prefill_size=`,
  `max_prefill_tokens=`, `max_running_requests=`, `context_len=` and `available_gpu_mem=`; a silent clamp shows as a
  cap lower than the flag asked for.
- `--bandwidth` does nothing any more; what the GPU sustains is `roofline` (serving-measurement).

Run it in the first minutes and after any change to the memory split. Its numbers are capacities, never ceilings.

### `workload.py`: what the traffic asked of the server, from the client's records

```
python3 skills/serving-fundamentals/workload.py RESULT_DIR [RESULT_DIR ...]   # result.json + details.json each
```

Each block, exactly:

- **Counts.** Requests recorded, completed, failed, unfinished; primers (`primer: true`) are excluded from everything
  below, as the scorer excludes them.
- **What was asked.** p10, p50, p90, max and mean of input tokens, output tokens and `max_tokens`; the generator forces
  every completion to its requested length, so the two rows agree on completed requests. Cached input is `cached_tokens` (server-reported) over input,
  and the reading flips at 50%.
- **Where the time went.** Time to first token is `t_first - t_send`; per output token is `(t_last - t_first) / (n -
  1)` and decode speed its inverse, the quantity the scorer's p10 stream speed is taken over. "Client queue delay" is
  `t_send - t_arrival` and prints only for an open-loop workload that records `t_arrival`; the agentic replay sends when
  a lane is ready, so it has none and its queueing is inside time to first token (serving-prefill splits it).
- **What the load demanded.** The served window is first send to last finish, drain included: longer than the scoring
  window income divides by, so the demand rates here (uncached and total prefill tokens a second, output tokens a
  second) are over that span. In flight is the count of counted requests between send and finish: peak and
  time-weighted mean. It can exceed the lane count, because a lane's subagents run in parallel.
- **The reading.** Queueing over a quarter of p90 first-token time (open loop only); per-token p90 over 1.6 times p50
  (crowded batches or prefill stalls); the cache line; and, when the run had an SLO (`details.json` `slo`), each
  metric against its limit, using the numbers in `result.json` (`ttft_p90_s`, `stream_tps_p10`) and flagging a margin
  under 20% as the binding gate.

### `scripts/income.py`: the income identity, the closed loop and the ceilings of every share

```
python3 skills/serving-fundamentals/scripts/income.py RESULT_DIR
python3 skills/serving-fundamentals/scripts/income.py result.json --details /workspace/explore/traces/M7.json.gz
python3 skills/serving-fundamentals/scripts/income.py RESULT_DIR --machine /workspace/explore/roofline/machine.json \
    --model "$MODEL_PATH" --active-params 3.2 --kv-bytes-per-token 65536   # example values: yours from the config, kv_bytes.py
```

It prints four blocks. **Identity**: counted requests, primers, failures and excused aborts; uncached, cached and
output tokens; GPU-hours; income recomputed from the task's prices (`--reference`, default `/traffic/*/reference.json`)
and checked against `result.json`; the share of income each token class earns; dollars per completion. **Closed
loop**: X, mean R and its first-token part, Little's law against the measured mean in flight, lane busy share b, the
lane-clock law below, and what one second off every first token, one millisecond off every inter-token gap and 10% off
every request are worth at the same load. **Shares**: the money map (explore's own `money_map` when it is installed,
so the numbers match `explore map`) with three ceilings each. **Floors** (with `roofline machine`'s file): the ridge
point, the prefill FLOP floor, the decode weight-read floor, and with `--kv-bytes-per-token` the KV-read floor, each as
GPU-seconds and as a share of the window. A routed-expert model needs `--active-params`; the weight floor uses the
whole checkpoint, so it is high for a model with a vision tower or an unused draft head.

## Read the generator: it is what grades you

`/traffic/<name>/` holds the code acceptance runs: `README.md`, `reference.json` (parameters, prices, gates, the
reference engine at several loads) and the source. Read the source to compute demand; never build engine logic on it:
a policy keyed to the forced output length, to the requested length as a known one, to a one-token request, or to the traffic files is
special-casing the graded traffic, and a real server cannot know output length at admission. What the agentic replay does:

| fact (replay source) | what it decides |
|---|---|
| N lanes; each replays one session at a time from a seeded point, the first request a primer (`max_tokens` 1, unscored) | primers are a whole cold context prefilled for no pay; every lane's work is a chain |
| a request goes out `min(gap_s, max_gap_s)` after the one it follows, and after every stream it `waits_for` | the loop is closed: a faster reply brings the next request sooner, so latency is throughput |
| if nothing is in flight anywhere, pending start times shift to within `system_idle_cap_s` | an idle server does not wait out the recorded gaps |
| requests start during `duration_s`; in-flight ones may finish in `drain_s` | drain completions add income, the denominator stays the window |
| an abort at the drain deadline fails unless sent in the last `abort_grace_s` | the completion gate counts it: a long prompt queued late is the usual one |
| output tokens = min(reported, `max_tokens`, UTF-8 bytes of the text + 4); a short output fails the request | the server must emit every requested token past end-of-sequence; output is billed as reported, capped |
| cached tokens are `usage.prompt_tokens_details.cached_tokens`, capped at the input | a cache hit changes billing only if the task prices cached input differently |
| the SLO (p90 first token, p10 stream speed) is computed and reported; it gates only with `SLO_GATE=1` | read the task's instruction for whether it gates; income is what is graded |

A traffic run is (gate, income, SLO report). The development seed is not the evaluation seed: same distribution, a different
draw, so design for the shape and never for particular prompts.

## The income identity

```
income / GPU-h = [ p_in (I - C) + p_cached C + p_out O ] / 1e6 / (G x T / 3600)      I, C, O summed over counted completions
               = (3600 / G) x X x v          X = completions / T,  v = mean billed dollars per completion
X              = N / (R_lane + Z)            the closed loop, exact on the lanes' clock (below)
R              = TTFT + (O - 1) x TPOT       per request; its mean over requests is R
```

- **The server cannot change v.** Prompt lengths are recorded and output lengths forced, so each completion is worth
  what the traffic made it. Income moves only with X: completions in the window (and the drain).
- **Which tokens pay is a property of the traffic.** With long, growing contexts there can be tens to hundreds of
  prompt tokens per output token; then input earns most of the income even when output is priced higher (`income.py`
  prints the split). That does not make prefill the target: a completion bills its whole prompt whether it was cached
  or not, and what earns is finishing the completion sooner, which on such traffic is mostly stream time.
- **TTFT and per-token latency enter through R**, and each lane's cycle is R_lane + Z, so one second off every first
  token and (O - 1) milliseconds off a request's stream are the same kind of gain; `income.py` prints both. A
  millisecond of TPOT is worth more than it looks on long outputs.
- **Throughput at load enters through N.** The load the system holds (lanes, or a request rate) is the other factor;
  it is chosen in the config sprint's sweep and each load step (serving-engagement) and moved by any design that cuts GPU-seconds per completion.

## The closed loop: Little's law, the response-time law, the knee

```
L = X x R                         Little's law: mean requests in flight = completions per second x mean response time
X = N / (R_lane + Z)              N lanes; R_lane = N b / X busy seconds and Z = N (1 - b) / X idle seconds a completion
X <= min( N / (R_0 + Z), X_max )  the asymptotic bounds; R_0 the response time at light load, X_max the capacity
N* ~ X_max x (R_0 + Z)            the knee: below it X grows with N and R stays near R_0; above it R_lane ~ N / X_max - Z
```

`b` is the share of lane-seconds with a request at the server. A lane can have several requests in flight (parallel
subagents), so `N / X - R` from per-request R can come out negative; the lane-clock form above is exact by
construction (`income.py` prints it, and the requests in flight per busy lane). Operational analysis gives these
bounds for any closed system with no distribution assumed (Denning and Buzen; Lazowska et al., chapters 3 and 5).

What is special about an LLM server: X_max is not fixed. A decode step serves the whole batch, so capacity rises with
the batch until something stops it: the step's per-row term (KV and state bytes grow with context; serving-decode's
C(B) ~ a + b B), the KV pool (running contexts plus the lanes' cached prefixes), the state slots, the running cap, or
the top of the captured graph sizes. The knee is where that happens. `lanes.py` (serving-scheduler) measures b, Z and
per-lane throughput across loads; a per-lane throughput 10% below the lightest run is past the knee.

Two channels, and a design must say which it uses:

- **Below the knee: a shorter lane cycle at the same N.** Cutting a fraction d of every request's time shortens the
  busy part of each cycle by b d: the ceiling is `1 / (1 - b d)`. Z is the traffic's own and no server shortens it.
- **At or past the knee: capacity.** X is X_max; shortening one request's wait (a reorder) hands the wait to another
  and the mean barely moves, unless the order changes cache hits or batch size. What raises X is fewer GPU-seconds a
  completion: a cut g of the GPU time per completion lifts X_max by `1 / (1 - g)`, and it shows at a higher N, where
  something else binds (the records' failures.md W17). Price g from GPU time (`roofline run`'s phases, `hw.prefill_share`), not
  from shares of request time.

Worked, with made-up numbers: R_0 = 20 s, Z = 8 s, X_max = 0.5 completions a second, so N* ~ 14. At N = 8, X ~ 8 / 28
= 0.29: a 10% latency cut (b = 0.7) is worth `1 / (1 - 0.07)`, +7.5%. At N = 24, X = 0.5 and R_lane ~ 48 - 8 = 40 s:
the same latency cut, if it does not reduce GPU work, is worth about nothing; a 10% cut in GPU-seconds a completion is
+11% X_max at a load that uses it.

## The roofline of a step

A kernel or a step runs at `min(peak, bandwidth x intensity)`, intensity in FLOPs per byte moved (Williams, Waterman
and Patterson). The ridge `I* = peak / bandwidth` is the intensity where the two meet; take both from `roofline`
(measured, not the datasheet). Per step, for B rows each verifying E' tokens (1 without speculation) at contexts c_i:

```
FLOPs ~ 2 x P_active x B x E'  +  4 x n_q x d_h x L_att x E' x sum(c_i)     P_active: parameters a token multiplies
bytes ~ W_step  +  k x sum(c_i)  +  2 x B x s                                k: KV bytes per token, s: state bytes a row
weight GEMMs:  intensity ~ 2 B E' / w    (w bytes per weight)   -> compute-bound above B E' ~ I* x w / 2
attention:     intensity ~ 2 (n_q / n_kv) E' / kv_dtype_bytes    -> fixed by the head grouping, not by the batch
```

- **Prefill is compute-bound, decode memory-bound.** A prefill chunk is thousands of tokens over one weight read; a
  decode step is B E' tokens, usually far below `I* w / 2`. The prefill side (where n_w and the attention depth L_a
  come from, chunk sizing) is serving-prefill's.
- **Decode attention is memory-bound at any batch.** Its intensity is twice the query heads per KV head times E' over the KV
  dtype's bytes: a grouping of 8 at two bytes is 8 FLOP/byte (`2 x 8 x 1 / 2`), far below any GPU's ridge. More rows add bytes in
  proportion. What raises it is E' (a verify pass reads each row's KV once for several queries), a latent shared by all
  heads (MLA), or fewer bytes read (a shorter context the model really attends: never by dropping tokens).
- **At long context the KV term overtakes the weights.** KV reads equal the weight read when the tokens in flight reach
  `W_step / k`. With made-up numbers, 16 GB of weights and 64 KB of KV a token: 244k context tokens, four rows at 60k.
  Past that, step time follows context tokens in flight, not rows: serving-decode's b term, and the reason an agentic
  batch levels off early. A hybrid with few full-attention layers has a small k and a fixed s a row instead.
- **A routed-expert model has no fixed W_step.** Distinct experts touched grow with B x top-k until all are active
  (serving-specialize's moe.md).
- **A floor is not a forecast.** `income.py` prints the run's prefill FLOP floor and decode weight and KV floors as
  shares of the window: the GPU time the work needs at the measured ceilings. Their sum far below the window says the
  time goes elsewhere (kernels above their floor, host gaps, stalls behind prefill, an idle GPU): split it with
  serving-decode before choosing a kernel; a floor near the window says only fewer bytes or more tokens a step help.

The engine's own estimate (`--enable-mfu-metrics`) appends `est. decode TFLOPS/s`, `est. read BW` and `est. write BW`
to the decode log line and `est. prefill TFLOPS/s` to the prefill line. Its model (`_estimate_decode_perf`,
`_estimate_prefill_perf` in metrics_reporter.py) is a dense one at the model's dtype: weight bytes are charged per
token, not per step, so the read figure grows with the batch past any HBM rate; experts, linear-attention layers and a
lower KV dtype are not modelled; the rate divides by the time between log lines. Read it as a FLOP count, never as
bandwidth; `roofline run` measures the bandwidth.

## Memory: bytes per token, bytes per request, and what the lanes need held

```
k (KV bytes a token) = 2 x n_kv x d_h x L_att x dtype_bytes   (MLA: (kv_lora_rank + qk_rope_head_dim) x L x bytes)
s (state a request)  = per recurrent layer: conv state + SSM state, at mamba_ssm_dtype
pool                 = max_total_num_tokens (scheduler boot line); K and V sizes in the "KV Cache is allocated" line
rows that fit        = (pool - reserve for every running row's remaining output) / mean context
working set          ~ N x (a lane's live context: main stream plus live subagent branches)
```

`serving-cache/scripts/kv_bytes.py` computes k and s from the config and checks them against the boot log; the state
pool, slots per request and the radix strategies are serving-cache's, the host tier serving-cache's. Three
consequences that are about the traffic, not the cache:

- **A lane in think time still needs its context.** Its next request resends the conversation; if the prefix was
  evicted during the gap it is prefilled again (`map.thrash`). The pool must hold the running rows and the idle lanes'
  prefixes, so memory binds at a lower N than the running batch alone suggests (the records' failures.md W2).
- **The decode log's `token usage` is the running rows' share.** It is `1 - (available + evictable) / pool`
  (`pool_stats_observer.py`): the cache does not count. A pool at 40% usage can be full of evictable prefixes.
- **The state dtype is the checkpoint's.** Recurrent state stays at `mamba_ssm_dtype` and the KV at the task's
  precision; memory is bought with the split, the host tier and the layout, never with precision.

## The money map: what each share means

`explore map M<k>` assigns each counted request's stream time (`t_last - t_first`) to decode and its first-token time
(`t_first - t_send`) to one bucket by what the cache did: **primer** (the lane's opening request), **thrash** (it
re-prefilled at least max(1024, a tenth of its prompt) tokens an earlier finished request had cached), **cold_prefill**
(half or more of its prompt uncached), **warm_wait** (the rest). Shares are of summed request time at that run's
load. `lanes idle` is 1 - b.

| share | what it is | what it is not | split it with |
|---|---|---|---|
| decode | stream time: steps, other requests' prefill chunks run in between, drafts, host gaps | decode kernel time | serving-decode (`decode_split.py`) |
| warm_wait | first-token time of mostly cached turns: queue, head of line, a short extend at a deep prefix | queueing alone | serving-prefill (`prefill_curve.py ttft`), serving-scheduler |
| cold_prefill | first-token time of first turns and long new suffixes, their queue wait included | prefill compute alone | serving-prefill |
| thrash | first-token time of turns whose cached prefix was lost | a hit-rate number | serving-cache (`cache.*` in `roofline run`) |
| primer | first-token time of the lanes' opening requests, unbilled | a target: never treat one-token requests apart | serving-prefill, serving-cache |

## Amdahl pricing of any design

```
same load:     ceiling = 1 / (1 - b x s x (1 - 1/x))        a part of share s divided by x; b the lane busy share
               explore map's "halved" = 1 / (1 - s/2)       (b = 1, x = 2); income.py prints both and "removed" (x -> inf)
capacity:      ceiling = 1 / (1 - g)                        g the GPU-seconds a completion the design removes
two designs:   1 / (1 - b (d1 + d2))                        d_i the fraction of request time each removes, in one budget
```

- **Shares re-normalise after each step.** A 10% share becomes 12.5% of the time left after a 20% cut elsewhere;
  re-read the map after every kept change instead of adding old shares.
- **A ceiling is an upper bound.** A design that moves seconds instead of removing them (prefill deferred to protect
  streams returns as first-token wait; the records' failures.md W10) is priced on the net, and a cut that only shortens one
  request's wait at saturation is the capacity case above.
- **Price the part, not the share.** Declare the part's signal on the design (`explore edit P<k> --signal ID
  --signal-from M<k>`; `explore add` takes the same flags); the stage pages turn a share into parts with their own signals.

Worked, made-up numbers: map decode 0.60, warm_wait 0.20, cold_prefill 0.12, primer 0.08; b = 0.85. A change halving
the decode stall, a quarter of the decode share (s = 0.15, x = 2): `1 / (1 - 0.85 x 0.075)` = +6.8%. Halving warm wait
below the knee: `1 / (1 - 0.85 x 0.10)` = +9.3%, and at the knee about nothing unless it also raises hits or batch. A
speculative path at E = 2 on a step 30% longer divides the decode cycle by 2 / 1.3 = 1.54: s = 0.60, x = 1.54 gives
`1 / (1 - 0.85 x 0.60 x 0.35)` = +22%, before the batch it shrinks under memory is priced.

## From a reading to a page

| reading (tool) | meaning | next |
|---|---|---|
| lanes idle large, per-lane throughput flat across loads (`income.py`, `lanes.py`) | below the knee: latency is throughput, and the load is low | the load step (serving-engagement's knee entry), then the largest share |
| b near 1 and per-lane throughput falling with N | past the knee: capacity | designs priced on GPU-seconds a completion; what binds at the higher load |
| decode the largest share | stream time binds | serving-decode's split, then its part's lookup |
| warm_wait or cold_prefill large | first-token time binds | serving-prefill's split; serving-scheduler for order and admission |
| thrash share or `cache.*` losses large | the working set does not fit or is evicted badly | serving-cache |
| KV floor above the weight floor (`income.py --kv-bytes-per-token`) | step time follows context in flight | attention kernels (serving-kernels), verify width (serving-speculative-decoding), layout (serving-specialize) |
| floors far below the window | time above the floors: kernels, gaps, stalls, idle | serving-decode's split before any kernel; serving-runtime for host gaps |
| in flight (`workload.py`) above the `#running-req` of the decode lines | requests wait for admission: cap, pool or slots | serving-scheduler, serving-cache, serving-engagement (cap) |
| completion under 100%, or an abort outside the grace | a gate, not a slowdown | fix first |
| income recomputed differs from `result.json` | wrong price file, or tokens billed differently (capped output) | read the generator |

## What to check in the installed engine

Each is a minute with grep in `/ref/sglang/python/sglang/srt` and the boot log.

- **The scheduler's boot line** (`managers/scheduler.py`): `max_total_num_tokens`, `chunked_prefill_size`,
  `max_prefill_tokens`, `max_running_requests`, `context_len`, `available_gpu_mem` as resolved.
- **The pools** (`mem_cache/memory_pool.py`): `KV Cache is allocated. dtype: ..., #tokens: ..., K size, V size` and
  `Mamba Cache is allocated` on a hybrid.
- **The decode line** (`managers/scheduler_components/metrics_reporter.py`): `Decode batch, #running-req`, the usage
  parts (`#token`/`token usage`, or `full token usage` and `mamba usage` on a hybrid), `gen throughput (token/s)`,
  `#queue-req`. Its throughput is tokens generated since the previous decode line over wall time, every
  `--decode-log-interval` (default 40) decode steps, prefill steps in between included: not a step time.
- **The metrics** (`--enable-metrics`; `observability/metrics_collector.py`): `sglang:num_running_reqs`,
  `sglang:num_queue_reqs`, `sglang:token_usage`, `sglang:gen_throughput`, `sglang:cache_hit_rate`,
  `sglang:time_to_first_token_seconds`, `sglang:inter_token_latency_seconds`, `sglang:e2e_request_latency_seconds`.
  The engine's clocks start when a request reaches it; the client's include the frontend and the stream.
- **The estimate** (`--enable-mfu-metrics`, `arg_groups/fields/observability.py`): see the roofline section.

## Traps

- `nvidia-smi` utilisation reads 100% during a PCIe copy with every SM idle; a resource is a ceiling only when
  `roofline` measured it at one.
- A primer counted with the rest puts a cold whole-context prefill into every first-token percentile.
- `workload.py`'s served window includes the drain; income divides by the scoring window.
- The engine's throughput leaves out the client's queue and stream; the gate and income are the client's.
- Little's law is a check: `X R` far from the measured mean in flight means missing records, failures or edge effects.
- Shares are of one load. The load one step up has its own map and its own binding loss (W17).
- Screens (short windows) overstate income: load and cache take minutes to settle (W11; serving-measurement).

## The field

Roofline: Williams, Waterman, Patterson (2008 report; CACM 2009). Little's law (1961). Operational analysis and its
bounds: Denning and Buzen (1978), Lazowska et al., Quantitative System Performance (free online; chapters 3, 5).
Inference arithmetic: Pope et al., Efficiently Scaling Transformer Inference (2022), and the scaling book's inference
chapter (the critical batch for a compute-bound GEMM); LLM-Viewer's roofline survey. Phases and goodput: Splitwise
(prefill and decode as different workloads), DistServe (goodput: the rate served within both TTFT and TPOT limits),
Sarathi-Serve (the throughput-latency trade of chunking). Memory: PagedAttention; Mooncake (KV-centric serving under
overload). Metrics: Etalon (fluidity-index, per-token deadlines). Agentic loops: Continuum (KV time-to-live across tool
calls: the think time Z as cache residency).
https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html; https://doi.org/10.1287/opre.9.3.383;
https://doi.org/10.1145/356733.356735; https://homes.cs.washington.edu/~lazowska/qsp/;
https://arxiv.org/abs/2211.05102; https://jax-ml.github.io/scaling-book/inference/; https://arxiv.org/abs/2402.16363;
https://arxiv.org/abs/2311.18677; https://arxiv.org/abs/2401.09670; https://arxiv.org/abs/2403.02310;
https://arxiv.org/abs/2309.06180; https://arxiv.org/abs/2407.00079; https://arxiv.org/abs/2407.07000;
https://arxiv.org/abs/2511.02230; https://docs.sglang.io/references/production_metrics.html

## Retrieve more

```bash
python3 skills/serving-fundamentals/scripts/income.py RESULT_DIR --machine /workspace/explore/roofline/machine.json --model "$MODEL_PATH"
python3 skills/serving-scheduler/scripts/lanes.py RUN_c4 RUN_c8 RUN_c16     # b, Z, per-lane throughput, the knee
python3 skills/serving-cache/scripts/kv_bytes.py "$MODEL_PATH/config.json"   # k and s for the floors and the working set
explore map M7; roofline run M7; roofline                                   # the shares, the run against the ceilings
techniques show "knee"; techniques --signal run.income; techniques --signal map.decode
refs grep "_estimate_decode_perf|enable_mfu_metrics" --repos sglang
refs grep "num_used_tokens|get_kv_token_stats" --repos sglang
prsearch search "mfu metrics" --repos sglang --state all
grep -n "max_total_num_tokens=" /ref/sglang/python/sglang/srt/managers/scheduler.py
grep -n "def _estimate_decode_perf\|def _estimate_prefill_perf\|gen throughput" /ref/sglang/python/sglang/srt/managers/scheduler_components/metrics_reporter.py
grep -n "def get_decode_usage_msg_parts\|num_used = " /ref/sglang/python/sglang/srt/managers/scheduler_components/pool_stats_observer.py
grep -n "is allocated" /ref/sglang/python/sglang/srt/mem_cache/memory_pool.py
grep -n 'name="sglang:' /ref/sglang/python/sglang/srt/observability/metrics_collector.py
```

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: the scheduler boot line (`scheduler.py`), `is allocated`
pool lines (`memory_pool.py`), the decode line and its usage parts (`metrics_reporter.py`,
`pool_stats_observer.py`: usage excludes evictable), `decode_log_interval` default 40 and `enable_mfu_metrics`
(`fields/observability.py`), the dense estimator, the metric names (`metrics_collector.py`). The replay facts are from
`agentx-cc-256k-v2/replay.py` as shipped.
