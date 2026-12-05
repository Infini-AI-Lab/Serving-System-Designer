---
name: serving-prefill
description: "Load when `explore map` shows cold prefill or warm wait as a large share of request time, `run.ttft_p90` or the first-token tail binds the next load step, or prefill designs of different layers compete: what those shares contain on long multi-turn traffic with prefix reuse and subagent streams, the identity that splits first-token time into parts (frontend, queue before admission, head of line behind a long prompt, the request's own chunks, decode steps between them, the first token's way out), the signal and `techniques` lookup for each, the prefill step-time curve by new tokens and cached depth, the chunk-size trade against decode stalls, and how a faster prefill reaches income."
---

# Prefill as a stage: from first-token time to its parts

Reference cards: `techniques.md` beside this page holds only the techniques whose subject is the prefill step itself:
its size by depth, its share of the step budget, and how it shares the GPU with decode. Every other prefill technique
has its card in its layer's catalog and is reached by signal: `techniques --stage prefill`, `techniques --signal
map.cold_prefill`, `techniques --signal map.warm_wait`, or the lookup named beside each part below. A card is looked up
when a part's measurement matches it; a design no card holds is as valid.

cost: about 3.8k tokens to read; the split needs one filed run (`explore map`, `roofline run`), the engine's stage clocks
on a repeat run, and for the curve one quiet GPU window (`prefill_curve.py probe`, minutes).
skip when: the first-token time of the engine as it serves now is already split into the parts below, and the next
design names the part it moves.

Prefill time sits in several layers (the scheduler's order and budget, the cache, the host tier, kernels, the host
path), and a share of request time does not say which of them holds it. This page turns the shares into parts that each
have a signal and an owner. It does not say prefill is the stage to work on: the shares are read at the load of that
run, and what stops the next load step can be another loss (`explore map` of the higher load).

## What the shares contain

`explore map` gives each request's whole first-token time (t_first - t_send, the client's clock) to one bucket, by what
the cache did for it (`money_map` in serving-plan's `explore`):

- **primer**: a lane's opening request (one output token, unbilled). Its prefill is a whole cold context.
- **thrash**: it re-prefilled at least max(1024, a tenth of its prompt) tokens that an earlier, finished request had
  cached. Owners: serving-cache.
- **cold_prefill** (`map.cold_prefill`): half or more of its prompt was uncached. On this traffic these are the first
  requests of streams (a subagent's first turn, a session joined midway) and turns whose new part is most of the prompt.
- **warm_wait** (`map.warm_wait`): everything else, the mostly-cached turns. Consecutive turns resend the conversation,
  so most turns are a short suffix (tool output, the next user message) over a deep cached prefix.

Two consequences. A bucket's seconds are first-token time, not prefill compute: a cold request's queue wait is in
`map.cold_prefill`, and a warm request's own small extend is in `map.warm_wait` beside its queue wait. And the warm
bucket is named for its usual cause, not measured as one: split it before assuming it is queueing.

`run.ttft_p90` is the scorer's p90 over counted requests (primers left out). Cold requests are few and long, so the p90
is often set by them or by warm requests queued behind them; read which with `prefill_curve.py ttft` (below). The SLO
on it is reported beside income; the task's instruction says whether it gates. Every prompt token is billed whether it
was cached or not (read the task's prices): a cache hit does not cut what a turn earns, it cuts its seconds.

## The identity, and how to read each term

```
first-token time  =  F + Q + H + sum over its chunks i of ( T(c_i, L_i) + D_i ) + O
F    frontend: HTTP, the token-id list parsed and checked, tokenizer manager to scheduler
Q    queue before admission: memory, running cap, state slots, the order of the waiting queue
H    head of line: steps spent on another request's chunks while this one could have run
T    its own prefill steps: c_i new tokens over L_i tokens already in the cache or prefilled (the curve below)
D    between its own chunks: decode rounds, other prefill batches
O    first token out: sampling at the last chunk, result processing, detokenizer, the stream to the client
```

| term | read it from | signals |
|---|---|---|
| F | client first-token time minus the engine's `sglang:time_to_first_token_seconds`; stage `request_process` | `thread.tokenizer`, `hw.cpu_thread` |
| Q (+H) | `sglang:queue_time_seconds` (one sample per request: wait queue to first forward); the prefill log's `#queue-req`, `#pending-token` | `log.queue`, `log.pending_tokens`, `log.kv_pool`, `log.state_pool` |
| H | prefill steps that were one request's full chunk while others queued (script in this catalog) | `log.pending_tokens`, `map.warm_wait` |
| T | `roofline step` on a profile of a repeat: EXTEND rows by bs and toks; the fitted curve | `step.prefill_ms`, `hw.prefill_tensor`, `hw.prefill_hbm`, `kernel.attention`, `kernel.gdn_prefill`, `kernel.moe_experts`, `kernel.gemm_bf16`, `kernel.gemm_fp8` |
| D | stage `chunked_prefill` (time between a request's chunk ends) minus T; the resolved `prefill_decode_interval` | `step.prefill_ms`, `run.decode_p10` |
| O | the last EXTEND span's tail in the trace; the detokenizer thread | `kernel.sampling`, `thread.tokenizer` |
| tokens to prefill at all | the map's uncached and re-prefilled tokens; the cache model in `roofline run` | `map.uncached_tokens`, `map.thrash_tokens`, `cache.capacity_loss`, `cache.policy_loss`, `cache.other_loss` |

The engine's clocks need `--enable-metrics`; read them on a repeat of the configuration, never on a run you judge.
Scrape `/metrics` before and after a traffic run (`curl -s localhost:$PORT/metrics > a.prom`) and take the means:

```python
import re, sys      # usage: python3 stages.py a.prom b.prom   (two scrapes of /metrics, a traffic run apart)
def read(path):
    out = {}
    for line in open(path):
        m = re.match(r'sglang:(queue_time_seconds|time_to_first_token_seconds|per_stage_req_latency_seconds)_(sum|count)\{(.*)\} (\S+)', line)
        if m:
            stage = re.search(r'stage="(\w+)"', m.group(3))
            key = (m.group(1) + (":" + stage.group(1) if stage else ""), m.group(2))
            out[key] = out.get(key, 0.0) + float(m.group(4))
    return out
a, b = read(sys.argv[1]), read(sys.argv[2])
for name in sorted({k for k, _ in b}):
    n = b.get((name, "count"), 0) - a.get((name, "count"), 0)
    s = b.get((name, "sum"), 0) - a.get((name, "sum"), 0)
    if n > 0: print(f"{name:<45} {n:>7.0f} samples, mean {1e3 * s / n:9.1f} ms, {s:8.1f} s in all")
```

`skills/serving-prefill/scripts/prefill_curve.py ttft RESULT_DIR samples.jsonl` gives the client-side split: for cold
and warm requests, the seconds of their own prefill work (from the fitted curve) against everything else.

## From a part to the designs against it

Take the largest part, not the first row. The design against it comes from the part's measurement and the engine's
code on its path; the lookup is the reference for it. Each lookup returns cards from every skill; a card's `measure`
line decides whether it applies to this run, and a part no card fits still gets a design.

| part of first-token time | signals | lookup | layer page |
|---|---|---|---|
| frontend ingest | `thread.tokenizer`, `hw.cpu_thread` | `techniques --signal thread.tokenizer` | serving-runtime (token-id ingest); serving-engagement (workers) |
| queue: memory, cap or state slots | `log.queue`, `log.kv_pool`, `log.state_pool`, `log.retractions` | `techniques --signal log.queue` | serving-scheduler; serving-cache; serving-engagement (running cap) |
| queue: who goes first | `map.warm_wait`, `run.ttft_p90` | `techniques --signal map.warm_wait` | serving-scheduler (shortest-first, feedback queue, cache-aware); serving-cache (prefix-aware order) |
| head of line behind a long prompt | `log.pending_tokens`, `map.warm_wait` | `techniques --signal log.pending_tokens` | this catalog (budget for short extends); serving-scheduler |
| tokens prefilled again | `map.thrash_tokens`, `cache.capacity_loss`, `cache.policy_loss`, `cache.other_loss` | `techniques --signal map.thrash` | serving-cache, its host tier (host-tier.md; a host hit costs a copy: `hw.pcie`) |
| prefix match on the host | `step.schedule_cpu`, `thread.scheduler` | `techniques --signal step.schedule_cpu` | serving-runtime |
| own chunks: compute | `step.prefill_ms`, `hw.prefill_tensor`, `kernel.attention`, `kernel.moe_experts`, `kernel.gdn_prefill` | `techniques --stage prefill`; `techniques --signal kernel.attention` | serving-kernels; serving-engagement (backends); serving-specialize |
| own chunks: bytes (KV re-read, dequantisation) | `hw.prefill_hbm` | no entry carries it yet: `techniques --signal kernel.attention`, then `refs grep` | serving-kernels |
| own chunks: fixed cost of small extends | `step.small_kernels`, `kernel.torch_glue` | `techniques --signal step.small_kernels` | this catalog (prefill graph); serving-fusion |
| between chunks, and the stall chunks put on decode | `step.prefill_ms`, `run.decode_p10` | `techniques --signal step.prefill_ms` | this catalog (chunk by depth, layer slices, SM partition); serving-decode (decode rounds); serving-scheduler (mixed chunks) |
| first token out | `kernel.sampling`, `thread.tokenizer` | `techniques --signal kernel.sampling` | serving-runtime |

Declare the part's signal on the design (`explore edit P<k> --signal log.pending_tokens --signal-from M<k>`; `explore
add` takes the same flags), not `map.warm_wait` alone: every run of the design then reads back the part it claims to move.

## The prefill step-time curve

A prefill step of n new tokens over a cached depth L costs, over the range the traffic produces:

```
T(n, L) ~ t0 + a x n + b x n x (L + n/2)
t0   fixed cost of a forward: launches, host preparation, and the weight read while n is too small to hide it
a    per token: 2 x active parameters FLOPs (GEMMs, experts) over the sustained tensor rate, plus linear-attention work
b    per query-key pair: about 4 x (query width) x (full-attention layers) FLOPs over the attention kernel's rate
```

`prefill_curve.py probe --url ...` measures it on a quiet server (random token ids, a fresh prefix per depth, then n
new tokens after it); `prefill_curve.py fit` fits it and prints the chunk table. `roofline step` rows (EXTEND by toks)
check it under traffic, but they carry no depth. What follows from the fit:

- **Memory-bound below n_w, compute-bound above.** A step reads every weight it uses once. Below
  `n_w ~ (weight bytes read) x (tensor rate) / (2 x active parameters x bandwidth)` its time is that read, whatever n
  is. For dense weights n_w is about the tensor rate over the bandwidth (a few hundred tokens on a current data-centre
  GPU: compute it from `roofline`'s measured ceilings). A routed-expert model reads every expert once n touches all of
  them while its FLOPs follow the active parameters, so n_w is larger by about total over active parameters: thousands
  of tokens. Several small extends in one prefill batch then cost about one.
- **Attention takes over with depth.** In FLOPs, attention per token equals the rest at
  `active parameters / (2 x query width x full-attention layers)`; in wall time `L_a = a / b` also scales by
  `(attention TFLOP/s) / (projection/MoE TFLOP/s)`, so on a checkpoint whose projections/MoE already run in 8-bit or
  4-bit (never below the task's precision) at 2-4x the BF16 attention rate, `L_a` is 2-4x shorter than the FLOP ratio. At equal tensor rate, a dense model with 3e10 parameters and 64 attention
  layers of width 5120 has L_a near 46k tokens; a hybrid with a quarter of its layers full attention, four times
  deeper; a routed-expert model with 3e9 active parameters and 40 layers of width 4096, near 9k. Past L_a, tokens/s
  falls as 1 / (b x L): a warm extend at a deep prefix is attention-bound even when short, and the attention kernel's
  shape there is few query rows over a long KV (read `ncu.occupancy` before assuming the kernel is at its rate).
- **Chunk size trades decode stalls against first-token time.** A prefill-only step stalls every streaming request
  for T(c, L) (serving-decode's T_stall). A cold prompt of N tokens has compute `sum_i T(c, i x c)`, nearly flat in c
  above n_w, plus `(N / c - 1) x k x C` between chunks when k decode rounds of C ms run after each chunk. Below n_w a
  smaller chunk also costs t0 and the weight read per chunk; above it, only the time between chunks.
- **A fixed chunk grows with depth.** The same c costs `a x c + b x c x L`; a chunk that fits the stall budget at the
  start of a prompt can be several times it at the end, and a warm turn's first chunk already starts deep. That is the
  case for sizing chunks by depth (this catalog).
- **A chunk costs memory.** Before graph capture the engine reserves 512 MB plus 1.5 MB per chunk token, with a floor
  on large GPUs (`pre_capture_activation_reserve_mb`); above the floor, every chunk token is KV pool taken away. Price
  it in `cache.capacity_loss` (serving-cache): raising the chunk and the graphs at once can run out of memory at capture
  (`explore negatives N10`).
- **Other forwards ride the step.** Under speculative decoding the draft model extends every chunk too (DRAFT spans
  with toks in the trace); a recurrent hybrid runs its chunk kernel and may checkpoint state at chunk boundaries
  (serving-cache). Both are in T as measured; neither is in the probe of a target without its draft.

## How a faster prefill reaches income

A change that divides a part by x, on a share s of request time, gives at most `1 / (1 - s x (1 - 1/x))` at the same
load (`explore map` prints the bound for halving each share). It reaches income by one of these channels, and the
design should say which:

- **A shorter lane cycle at the same load.** Each lane sends its next request sooner and bills its whole prompt again.
  The bound is cut by the traffic's own gaps (`lanes idle` in the map).
- **Capacity at the next load step.** Queue wait grows faster than load near saturation: for one server the wait goes
  roughly as u / (1 - u) of the prefill work, u its utilisation (`hw.prefill_share` is the GPU's part). Cutting prefill
  seconds by a fifth at u = 0.8 takes that factor from 4 to about 1.8. Closed-loop lanes bound the queue, so read this
  as direction, not a number: the gain shows in a run at the higher load, which has its own binding loss.
- **Fewer failed requests at the drain.** A request still running at the drain deadline counts as failed unless it was
  sent in the last grace window, and the completion gate allows few. A long cold prompt sent late behind a queue is the
  usual one: read the run's aborted records before and after.
- **Neither.** The prefill is faster and the server idles: lanes were waiting on their own gaps. That measures the
  channel, not the design.

What usually binds at the next load step, and where to read it:

| what breaks | signal | page |
|---|---|---|
| first-token tail | `run.ttft_p90`, `map.warm_wait`, `log.queue`, `log.pending_tokens` | this page; serving-scheduler |
| stream speed under the stall of bigger chunks | `run.decode_p10`, `step.prefill_ms` | serving-decode |
| the working set no longer fits | `map.thrash`, `cache.capacity_loss`, `log.kv_pool` | serving-cache |
| per-request state runs out | `log.state_pool`, `log.retractions` | serving-cache, serving-specialize |
| the host cannot ingest or schedule | `thread.tokenizer`, `step.schedule_cpu` | serving-runtime |

## What to verify in the installed engine

Each is a minute with `grep` in `/ref/sglang/python/sglang/srt` and the boot log; names move between versions.

- **The composition rule.** `get_next_batch_to_run` (managers/scheduler.py) runs a ready prefill batch before decode,
  so one prompt's chunks run back to back unless decode rows ride them (`enable_mixed_chunk`) or decode rounds are
  armed (`prefill_decode_interval`; serving-decode).
- **One chunked request at a time.** `chunked_req` is added first (`add_chunked_req` in managers/schedule_policy.py)
  and takes the budget; only `--schedule-policy shortest-prefill-first` caps it for shorter waiting requests
  (`shortest_prefill_chunk_limit`).
- **Chunk and budget.** `chunked_prefill_size`, `max_prefill_tokens`, `prefill_max_requests` as resolved in the
  `server_args=` boot line. `enable_dynamic_chunking` is read only with pipeline parallelism
  (`maybe_init_dynamic_chunk_sizer`): on one GPU it changes nothing.
- **The prefill graph.** Each `Prefill batch` line carries `cuda graph: True|False`; the boot log says
  `Disable prefill CUDA graph because ...` when a launch flag or an auto-disable rule turned it off.
- **The prefill log line.** `#new-token`, `#cached-token`, `#queue-req`, `#pending-token` per prefill step
  (`metrics_reporter.py`). Its `input throughput` is tokens over the time since the previous prefill line, decode
  steps included: not a step time.
- **Backend per phase.** `prefill_attention_backend` against the decode backend, in the boot log.

## Knowing whether it worked

- The part's own signal moved, at the same load and comparable depth: step ms in the chunk table or the EXTEND rows,
  queue seconds, head-of-line steps, eager share, the stage clocks' means.
- First-token time moved the same way on the client's clock, for the bucket the design targets (`prefill_curve.py
  ttft`: cold or warm), with the other bucket and `run.decode_p10` read in the same run: a prefill change often moves
  seconds from one bucket or one stage to another.
- Then income on the paired seed, and one load step after it; judge on the signal and on income, never on a share.
- `parity-check` against the parent before any of these counts: mixed batches, split forwards and new chunk
  boundaries change reduction order (the records' failures.md W1).

Ways a prefill design goes wrong: refusing or deferring cold work on closed-loop lanes starves lanes and shrinks the
running batch (the records' failures.md W7, W10); a chunk raised beside the graphs runs out of memory at capture (N10);
a probe on an idle server misses the bandwidth decode takes under load; a gain on the engine's clock can sit in the
frontend, where the client never sees it. Earlier engagements' cases: `explore examples --signal step.prefill_ms`.

## The field

SGLang: chunked prefill with a token budget, mixed chunks, decode rounds between prefill batches, PD multiplexing on SM
partitions (`--enable-pdmux`), depth-sized chunks for pipeline parallelism, breakable prefill CUDA graphs. vLLM: a
per-step token budget (`max_num_batched_tokens`), several partial prefills with a cap on long ones. TensorRT-LLM:
chunked context over paged context attention. TGI: `--max-batch-prefill-tokens`, `--waiting-served-ratio`,
`--max-waiting-tokens`. Papers: SARATHI and Sarathi-Serve (chunks and stall-free batching), TetriInfer (fixed chunks near
the compute limit), DistServe (prefill and decode on separate GPUs), semi-PD, MuxWise and Nexus (prefill and decode on
separate SM shares of one GPU), NanoFlow (overlapping compute- and memory-bound work inside one device).
https://arxiv.org/abs/2308.16369; https://arxiv.org/abs/2403.02310; https://arxiv.org/abs/2401.11181;
https://arxiv.org/abs/2401.09670; https://arxiv.org/abs/2504.19867; https://arxiv.org/abs/2504.14489;
https://arxiv.org/abs/2507.06608; https://arxiv.org/abs/2408.12757;
https://nvidia.github.io/TensorRT-LLM/advanced/gpt-attention.html;
https://huggingface.co/docs/text-generation-inference/en/reference/launcher

## Retrieve more

```bash
techniques --stage prefill; techniques --signal map.cold_prefill; techniques --signal map.warm_wait
techniques --skill serving-prefill; techniques show "chunk sized"
refs grep "max_num_partial_prefills\|long_prefill_token_threshold" --repos vllm
refs grep "chunked_prefill_size" --repos deepinfer,sglang,vllm
prsearch search "dynamic chunking"; prsearch search "PD multiplexing"; prsearch search "prefill cuda graph"
grep -n "def get_next_batch_to_run\|self.chunked_req = adder\|dynamic_chunk_sizer" /ref/sglang/python/sglang/srt/managers/scheduler.py
grep -n "def add_chunked_req\|def shortest_prefill_chunk_limit" /ref/sglang/python/sglang/srt/managers/schedule_policy.py
grep -rln "def forward_split_prefill" /ref/sglang/python/sglang/srt/models
python3 skills/serving-prefill/scripts/prefill_curve.py fit samples.jsonl --chunks 2k,4k,8k,16k --at 0,64k,128k
```

Verified against SGLang 0.5.22 on 2026-11-20: `get_next_batch_to_run`, `add_chunked_req` and
`shortest_prefill_chunk_limit`, `maybe_init_dynamic_chunk_sizer` (pp_size > 1 only), the `Prefill batch` line and its
`cuda graph:` field (`metrics_reporter.py`), the prefill graph backends (`prefill_cuda_graph_runner.py`,
`cuda_graph_hook.py`), `pre_capture_activation_reserve_mb` (`runtime_context.py`), `sglang:queue_time_seconds`,
`sglang:time_to_first_token_seconds` and the `request_process`, `prefill_forward`, `chunked_prefill` stages
(`observability/`), `enable_pdmux` (`fields/disagg.py`).
