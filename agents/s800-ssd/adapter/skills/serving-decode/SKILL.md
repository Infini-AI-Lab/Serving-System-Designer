---
name: serving-decode
description: "Load when `explore map` shows decode as a large share of request time, `run.decode_p10` sits far under the median or near a stream-speed gate, or decode designs of different layers compete: what the share contains, the identity and the script (`scripts/decode_split.py`) that split it into parts (stall behind prefill, host gap, draft, small kernels, byte floor, kernel time), each with its signal and `techniques` lookup, the step-time curve C(B) ~ a + b x B fitted from `roofline run`, worked pricing, and the decode techniques of no other layer (decode rounds, layer-split prefill, SM-partitioned prefill and decode, nano-batch overlap, several steps per host pass, host-side attention)."
---

# Decode as a stage: from the share to its parts

Reference cards: `techniques.md` beside this page holds the techniques whose subject is the decode step over time and
over the device. Every other decode technique has its card in its layer's catalog and is reached by signal:
`techniques --signal map.decode`, `techniques --stage decode`, or the lookup named beside each part below. A card is
looked up when a part's measurement matches it; a design no card holds is as valid.

cost: about 4.5k tokens to read; the split needs one filed run (`explore map`, `roofline run`) and one decode profile of a repeat run, and the script reads files only.
skip when: the decode share of the engine as it serves now is already split into the parts below, and the next design names the part it moves.

Decode techniques sit in several layers (speculative decoding, kernels, fusion, the scheduler, the engine's host path),
and a share of request time does not say which of them holds the time. This page turns the share into parts that each
have a signal and an owner. It does not say decode is the stage to work on: the share is read at the load of that run,
and what stops the next load step can be another loss (`explore map` of the higher load).

## What the share contains

`map.decode` is the sum over requests of last token minus first token, on the client's clock, over all request time.
Between a request's first and last token the GPU did four things, and only the first is that request's decode:

- **decode or verify steps** of the running batch, each committing E tokens to every row (E = 1 without speculation);
- **other requests' prefill**: when a prefill batch is ready the engine runs it before the decode batch, so every
  streaming request waits one chunk (unless decode rows ride the chunk, or a decode interval is armed: see below);
- **draft passes and their catch-up** between verifies;
- **nothing**, while the host schedules, processes results, copies or sends.

So a large decode share is not yet a statement about decode kernels. The split below says which of the four it is.

## The identity, and how to read each term

```
stream time of a request  = (N_out - 1) x C / E
C  (cycle per decode step) = T_gpu + T_gap + T_stall
T_gpu   = F + S + K + D         byte floor, small kernels, kernel time above the floor, draft and catch-up
T_gap   = C_decode_only x (1 - busy)                       host work the GPU waits for
T_stall = prefill seconds while requests stream / decode steps in the same time
```

| term | read it from | what it is |
|---|---|---|
| C in decode-only windows | `roofline run M<k>`: the decode table (step ms by batch, GB a step, floor, room) | T_gpu + T_gap at each batch the run reached |
| T_stall | a request's `(t_last - t_first) / (N_out - 1)` from `details.json` against C / E at its batch (the script) | stream time spent behind prefill; it shows first as `run.decode_p10` far under the p50 |
| busy | `profile-traffic --stage decode`, `roofline step <trace>`: GPU busy within the decode window, gap ms a step | `step.busy`; the gap is host time on the critical path |
| F | bytes a step moves (weights, KV, state) over the sustained bandwidth `roofline` measured: the floor column | `hw.decode_step`, `hw.decode_hbm` |
| S | kernels under 20 us, launches a step | `step.small_kernels` |
| K | the family table of the trace: each family's ms a step against its own bytes | `kernel.*`, `ncu.*` |
| D | draft and draft-extend spans against the verify span | `step.draft`, `kernel.spec` |
| E | accepted tokens per verify step, at the served batch | `log.accept_len` |
| eager steps | decode lines outside a graph, batch sizes between captured sizes | `log.graph_share` |

Profile a repeat of the configuration, never a run you will judge. A profile's shares are valid and its absolute times
are not; take C from the unprofiled run's decode table and the shares from the trace.

## Doing the split: `decode_split.py`

The script is `skills/serving-decode/scripts/decode_split.py` (the `scripts/` folder beside this page). It reads files
and needs no GPU.

```bash
roofline run M7 --json > /tmp/M7.roofline.json         # the decode table and the engine log's batch and accept
python3 skills/serving-decode/scripts/decode_split.py split "$RESULT_DIR" /tmp/M7.roofline.json \
    --trace /workspace/profile/<stamp>/<decode trace>.json.gz       # a profile-traffic trace of a repeat run
python3 skills/serving-decode/scripts/decode_split.py curve /tmp/M7.roofline.json /tmp/M9.roofline.json --gate G
```

`split` prints: `map.decode`; the served batch (each request's mean count of streams beside it, client clock); C(B)
fitted from the decode table and C at that batch; inter-token p10/p50/p90 measured and predicted from C(B) / E; then
one row per part (stall, host gap, draft, small kernels, byte floor, kernel time above the floor) with its share of
stream time, ms a token, share of request time, the income bound for halving it, its signal and its lookup; the
largest kernel families of the profiled decode step with their codebook ids; and, under a stream-speed gate, the p10
stream speed with and without the stall. Without `--trace` it splits stall from cycle only.

Read it as an ordering, not as exact milliseconds. The floor is the whole step's bytes, so it overlaps the draft and
small-kernel rows; the stall row uses a mean E and the client's clock, so delivery delays land in it too; a profiled
batch far from the served one is flagged, and then the shares are of another step.

## From a part to the designs against it

Take the largest part of the split, not the first row. The design against it comes from the part's measurement and the
engine's code on its path; the lookup is the reference for it. Each lookup returns cards from every skill; a card's
`measure` line decides whether it applies to this run, and a part no card fits still gets a design.

| part of stream time | signals | lookup | layer page |
|---|---|---|---|
| stall behind prefill | `run.decode_p10`, `step.prefill_ms`, `log.pending_tokens`, `hw.prefill_share` | `techniques --signal step.prefill_ms`; `techniques --signal run.decode_p10` | serving-scheduler (chunk, composition); this catalog (decode rounds, layer-split prefill, SM partitions); fewer tokens to prefill: serving-cache (`map.thrash_tokens`, `map.uncached_tokens`) |
| host gap | `step.busy`, `step.schedule_cpu`, `hw.cpu_thread`, `thread.scheduler`, `thread.tokenizer` | `techniques --signal step.busy`; `techniques --signal step.schedule_cpu` | serving-runtime; serving-fusion; this catalog (several steps per host pass) |
| eager or padded steps | `log.graph_share` | `techniques --signal log.graph_share` | serving-engagement (the captured sizes); serving-fusion |
| byte floor | `hw.decode_step`, `hw.decode_hbm` | `techniques --signal hw.decode_hbm` | more tokens a step (serving-speculative-decoding), more rows per weight read (the load, below; host-side attention here), state bytes a step (serving-specialize) |
| small kernels, gaps inside the graph | `step.small_kernels`, `kernel.norm`, `kernel.activation`, `kernel.attention_glue`, `kernel.gdn_glue`, `kernel.kv_metadata` | `techniques --signal step.small_kernels` | serving-fusion |
| a kernel family above its floor | `kernel.attention`, `kernel.gemm_bf16`, `kernel.gemm_fp8`, `kernel.moe_experts`, `kernel.gdn_recurrent`, `kernel.ssm`, `ncu.*` | `techniques --signal kernel.attention` (the family's id) | serving-kernels; ask `kda` with the trace; attention and projections both large: nano-batch overlap here |
| draft, verify and their state | `step.draft`, `kernel.spec`, `kernel.gdn_verify_state`, `kernel.state_commit`, `log.state_per_request` | `techniques --signal step.draft` | serving-speculative-decoding; serving-specialize |
| few tokens a step | `log.accept_len` | `techniques --signal log.accept_len` | serving-speculative-decoding |
| sampling and the output head | `kernel.sampling`, `kernel.gemm_bf16` | `techniques --signal kernel.sampling` | serving-runtime; serving-kernels |
| a batch smaller than memory allows | `log.queue`, `log.kv_pool`, `log.state_pool`, `log.retractions` | `techniques --signal log.queue` | serving-cache; serving-scheduler; host-side attention here |

Declare the part's signal on the design (`explore edit P<k> --signal step.busy --signal-from M<k>`; `explore add` takes
the same flags), not `map.decode` alone: every run of the design then reads back the part it claims to move.

## The step-time curve by batch

The decode table of `roofline run` gives the cycle C at each batch B the run reached; `decode_split.py curve` fits it
over that range as a fixed part and a per-row part (weighted by seconds at each batch) and prints the derived numbers:

```
C(B) ~ a + b x B                  a: weight read, launches, host gap, the draft's fixed cost
                                  b: KV and state bytes per row (b grows with context), verify rows, per-row host work
tokens/s      = E x B / C(B)      rises with B and levels off at E / b; half of that at B = a / b
stream speed  = E / C(B)          what a stream-speed gate reads; it falls as B grows
gain of one more row = E x a / (a + b x B)^2
largest B under a gate g (tokens/s per stream):  B_g = (E / g - a) / b
```

What follows from the fit, before any design is built:

- **Which term a design removes decides where it pays.** Fusion, graph coverage and host-path work cut `a`: their part
  of the cycle is `a / (a + bB)`, large at small batch and shrinking as the batch fills. Attention at long context,
  state reads and writes, and verify width cut `b`: their part grows with batch and context. Compute the share at the
  batch the committed load produces, not at batch 1.
- **A routed-expert model has no flat `a`.** Distinct experts touched grow with rows until all are active
  (serving-specialize's moe.md has the count), so fit the table as measured and do not assume weight reads are shared.
- **Context moves the curve during a run.** `b` is per row at that row's context; contexts deepen over a traffic
  run's window and lift every C(B). Fit on full-window runs, and re-read the table after a change to the cache or the load.
- **Tokens per step multiply the whole curve.** Speculation changes E, `a` (the draft) and `b` (verify rows) together;
  the comparison is E / C(B) at the served batch (serving-speculative-decoding).
- **In-flight batch is not the declared load.** With closed-loop lanes, B is about lanes times the stream share of a
  lane's cycle (`workload.py` shows in-flight over time); a design that shortens waits raises B at the same load.
- **The fit is only as wide as the table.** Two batches close together give a noisy b; a run at another load adds a
  point. A negative a or b means the table mixes contexts: read the rows.

## Worked pricing

The numbers below are made up to show the arithmetic; take yours from `decode_split.py` on your own run.

**A cut in `a` against a cut in `b`.** Fit C(B) = 6 + 0.35 B ms, E = 1. At B = 16, C = 11.6 ms (a is 52% of it);
at B = 48, C = 22.8 ms (26%). A fusion that removes 1 ms of `a` gives 11.6 / 10.6 = +9.4% tokens/s at B = 16 and
22.8 / 21.8 = +4.6% at B = 48. An attention change that removes 20% of `b` gives 11.6 / 10.48 = +10.7% at B = 16 and
22.8 / 19.44 = +17.3% at B = 48. The served batch decides which one is the larger design.

**From a part to income at the same load.** The split says map.decode = 0.60 and the stall is 30% of stream time, so
the stall is s = 0.18 of request time. A change that halves it is bounded by 1 / (1 - 0.09) = +9.9% at the same load,
and by less: subtract the lanes' idle share of their cycle (`explore map`), and add back any prefill seconds the change
defers, which return as first-token wait (`map.warm_wait`, `run.ttft_p90`).

**Host gap and several steps per host pass.** C = 12 ms at the served batch, busy 80%, so T_gap = 2.4 ms. Stepping
k = 4 times per host pass leaves 2.4 / 4 = 0.6 ms a token: C' = 10.2 ms, 15% less cycle. With map.decode = 0.60 and
no stall, s = 0.60 x 2.4 / 12 = 0.12 of request time, and the bound is 1 / (1 - 0.12 x 0.75) = +9.9%.

**Room under a gate, spent on load.** With g = 40 tokens/s a stream, E / g = 25 ms: B_g = (25 - 6) / 0.35 = 54. Cut
`a` by 1 ms and B_g = 57: three more rows fit, about 3 / 54 = 5.6% more tokens/s, and only in a run at the higher load.

**Speculation against plain decode.** Plain: C = 6 + 0.35 B. With a draft: E = 2.4, C = 8 + 0.9 B. At B = 16 the
stream speeds are 2.4 / 22.4 = 0.107 and 1 / 11.6 = 0.086 tokens/ms (+24%); at B = 48 they are 0.047 and 0.044
(+7%); they cross where 2.4 (6 + 0.35 B) = 8 + 0.9 B, at B = 107. Above the crossing the draft costs tokens.

**Layer-split prefill against a chunk.** A prompt takes 400 ms to prefill, cut into 8 chunks of 50 ms; decode steps
are 12 ms. Every streaming row waits 50 ms per chunk. Split by layers into 16 groups of 25 ms, each wait halves, and a
routed-expert model also skips 7 re-reads of the experts each chunk touched; the prompt's own first token waits for
16 decode steps between its groups (192 ms) unless the groups run beside decode on an SM partition.

## State of the art beyond the layer catalogs

Each is an entry in `techniques.md` here, with where the code is and how it fails. Gains below are the authors' own.

- **Decode rounds between prefill batches** (SGLang `prefill_decode_interval`; TGI's `waiting_served_ratio` and
  `max_waiting_tokens`): bound the stall by deferring prefill; an upstream SGLang pull request (#51508, a draft) scales the
  rounds by running over waiting requests.
- **Several decode steps per host pass** (vLLM multi-step scheduling, 2024, removed in 2025 with its V0 engine core;
  SGLang's field is declared and read nowhere in 0.5.22).
- **Layer-split prefill** (layered prefill, MLSys 2026, arXiv 2510.08055): layer groups instead of token chunks; the
  forward exists in SGLang as `forward_split_prefill`.
- **Prefill and decode multiplexed on SM partitions** (MuxWise, arXiv 2504.14489; SGLang `--enable-pdmux` with green
  contexts): decode never waits for prefill; the authors report up to 3.06x goodput.
- **Nano-batch overlap inside one device** (NanoFlow, arXiv 2408.12757): attention and projections of two nano-batches
  overlapped; the authors report 1.91x throughput on throughput-bound serving.
- **Decode attention on the host CPU** (NEO, MLSys 2025, arXiv 2411.01142): rows past the device KV pool attended on
  the CPU; the gain falls as the GPU grows and as contexts lengthen.
- **Lookahead decoding** (ICML 2024, arXiv 2402.02057): exact parallel decoding with no draft model.
- **A measured step-time table** (DeepInfer's `profile_decode_perf`; TurboSpec, arXiv 2406.14066, a closed-loop
  speculation controller): policies that read a measured cost instead of a threshold.

## How a faster step reaches income

A change that divides C by x on a share s of request time gives at most `1 / (1 - s x (1 - 1/x))` at the same load
(`explore map` prints the bound for halving each share; the script prints it for each part). It reaches income by one
of these channels, and the design should say which:

- **A shorter lane cycle at the same load.** Each lane sends its next request sooner. The bound above is cut by
  whatever part of a lane's cycle is the traffic's own gap (`lanes idle` in the map): the server cannot shorten that.
- **Room under the stream-speed gate, spent on load.** A lower C(B) raises B_g; the gain appears only in a run at the
  higher load, and that run has its own binding loss.
- **Neither.** The step is faster and the server idles: no lane was waiting on it and no gate was binding. That is a
  measurement of the channel, not of the design (the records hold such a run: `explore examples --layer fusion`).

What usually binds at the next load step, and where to read it:

| what breaks | signal | page |
|---|---|---|
| stream speed falls under the gate | `run.decode_p10` against C(B) at the new batch | this page; serving-scheduler when the tail is stall |
| first-token tail | `run.ttft_p90`, `map.warm_wait`, `log.queue`, `log.pending_tokens` | serving-scheduler |
| the working set no longer fits | `map.thrash`, `cache.capacity_loss`, `log.kv_pool` | serving-cache |
| per-request state runs out | `log.state_pool`, `log.state_per_request`, `log.retractions` | serving-cache, serving-specialize |
| batch above the captured sizes | `log.graph_share` | serving-engagement |
| the host cannot feed the step | `step.busy`, `hw.cpu_thread` | serving-runtime |

## What to verify in the installed engine

Each is a minute with `grep` in `/ref/sglang/python/sglang/srt` and the boot log; names move between versions.

- **The composition rule.** In `managers/scheduler.py`, `get_next_batch_to_run` builds a prefill batch first and runs
  the decode batch only when there is none. Read which exceptions this build has and which are on: decode rows riding
  a chunk (`enable_mixed_chunk`), and decode rounds armed after each prefill batch (`prefill_decode_interval`,
  `_should_defer_prefill`); a model-specific default can set the second (`arg_groups/model_overrides/`).
- **Whether a flag is read at all.** `grep -rln <field>` over the tree: a field that appears only under `arg_groups/`
  changes nothing (in 0.5.22, `num_continuous_decode_steps` is one).
- **The decode log line.** `Decode batch, #running-req: ..` carries the running batch, pool use, generation rate and,
  under speculation, the accept statistics: `roofline run` builds its decode table from these lines.
- **Graph coverage.** The captured decode sizes in the boot log against the batches the log lines show.
- **Overlap.** Whether the overlap loop is on for this launch (`event_loop_overlap`; the boot log says when a state
  strategy or an option turns it off; `--enable-pdmux` requires it off). Without it every host step is in T_gap.
- **Split prefill.** Whether the served model class defines `forward_split_prefill` (models/): the layer-split and
  SM-partition entries need it.
- **The engine's own stage clocks.** With `--enable-metrics`, `/metrics` has `sglang:scheduler_stage_seconds_total`
  by scheduler stage and by whether a forward was running, and `sglang:per_stage_req_latency_seconds` by request
  stage; serving-runtime reads them.

## Knowing whether it worked

- The part's own signal moved, in a paired profile at the same batch and comparable context: step ms at that batch in
  the decode table (`decode_split.py curve` on both runs prints the change in a and b), gap ms a step, launches a
  step, the family's ms a step, tokens a step, the stall row of `split`.
- Stream speed per request moved the same way on the client's clock (`run.decode_p10` and the median), on the paired
  seed. A step that is faster in the trace and not on the client is a stall or a delivery effect: read T_stall again.
- Then income on the paired seed, and one load step after it. A decode gain often shows only at the higher load, and
  there the decode share can stay where it was while income rises: judge the design on its signal and on income,
  never on the share alone.
- `parity-check` against the parent before any of these counts: a change to how prefill is cut, where attention runs
  or how a batch is split must give the parent's tokens for every request.

## Retrieve more

```bash
techniques --skill serving-decode                       # this catalog, one line an entry; `techniques show "NAME"` whole
techniques --stage decode; techniques --signal run.decode_p10; techniques --signal step.busy
refs grep "prefill_decode_interval|waiting_served_ratio|max_waiting_tokens" --repos sglang,vllm
refs grep "forward_split_prefill|SPLIT_PREFILL|green_ctx|GreenContext" --repos sglang
refs grep "num_scheduler_steps|multi_step|async_scheduling" --repos vllm
refs grep "profile_decode_perf|DecodePerfCache" --repos deepinfer
prsearch search "prefill decode interval" --repos sglang --state all
prsearch search "pd multiplexing green context" --repos sglang --state all
prsearch search "multi-step scheduling" --repos vllm --state merged
grep -n "def get_next_batch_to_run\|def _should_defer_prefill\|def event_loop_overlap" /ref/sglang/python/sglang/srt/managers/scheduler.py
grep -n "def event_loop_pdmux\|def adjust_stream_groups" /ref/sglang/python/sglang/srt/multiplex/multiplexing_mixin.py
grep -rn "Decode batch" /ref/sglang/python/sglang/srt/managers/scheduler_components/metrics_reporter.py
```

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: `get_next_batch_to_run` (prefill before decode), `prefill_decode_interval`, `_should_defer_prefill` and `_arm_prefill_decode_interval`, `enable_mixed_chunk`, `num_continuous_decode_steps` (declared under arg_groups/ only), the `Decode batch` log line (`metrics_reporter.py`), `event_loop_overlap`, `enable_pdmux` and its checks (`validation_hook.py`), `event_loop_pdmux`, `forward_split_prefill` and `ForwardMode.SPLIT_PREFILL`, `sglang:scheduler_stage_seconds_total` and `sglang:per_stage_req_latency_seconds` (`metrics_collector.py`).
