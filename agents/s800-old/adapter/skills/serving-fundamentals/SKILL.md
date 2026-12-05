---
name: serving-fundamentals
description: "Load when the baseline run finishes, or when a result makes no sense: `workload.py` and `machine` (demand, Little's law, in-flight concurrency, the pools and caps the engine chose, which gate binds), how to read the traffic generator, and the prefill/decode, KV and state-pool arithmetic that says which term moved."
---

# Read the system and the traffic

cost: about 1.9k tokens to read; `workload.py` and `machine` take seconds and no GPU.
skip when: `workload.py` has been read for this traffic and the last run agrees with its arithmetic.

Most of what binds can be worked out before a server starts; the rest is one finished run compared with that arithmetic.

## The tools

```
machine                          # the GPU, the checkpoint's weights, the pools and running cap the engine chose, and why
machine --model DIR              # the checkpoint directory
machine --log FILE               # the server log to read the engine's choices from
workload.py /tmp/traffic         # a RESULT_DIR (result.json + details.json): distributions, cached fraction, demand,
workload.py /tmp/run_a /tmp/run_b  #   queue delay against service time, in-flight over time, which gate binds; two side by side
```

Run `machine` early and after any change to the memory split; the floor it prints is arithmetic, not a ceiling (`roofline`, serving-measurement, measures those). `workload.py` uses only the client's own
timestamps, which the SLO is measured on: run it on the baseline and any run that surprises you, and keep what it
shows as `explore fact`.

## Read the generator: it is what grades you

`/traffic/<name>/` holds the exact code acceptance runs: `README.md`, `reference.json` (the parameters you may set, the
pricing, the gates, the reference engine at several loads) and the source. Read the source: what decides your design is
never in the README. Two that have mattered here: one workload sends a **priming request per session that it then excludes from every metric**, and both workloads set **`ignore_eos`**, so
a request emits exactly `max_tokens` tokens whatever the model would rather do. Use that to compute demand.
Never build engine logic on it: a policy keyed to `ignore_eos`, to `max_tokens` as an exact length, or to the traffic files is special-casing the
benchmark, and a real server cannot know output length at admission.

| question | what it decides |
|---|---|
| request shape: input and output p50, p90, max | memory and the tail; means hide both |
| arrival: open loop (Poisson at a rate) or closed loop (a `concurrency` of sessions, each waiting for its reply) | open: past capacity the queue diverges. Closed: load limits itself, and capacity is the highest concurrency that passes the gates, found by laddering it |
| how much input is cacheable: system prompts, sessions that append, forks | `cached_tokens` per request measures it: near 0% a prefix cache is bookkeeping, near 90% it does most of the prefill |
| what is counted | excluded requests, how output tokens are counted, what completion means: work the metric does not count is unpaid |
| how income is computed | input, cached input and output prices: which tokens are worth producing faster |
| the gates, on which percentiles | p90 and p99 are different problems; a minimum (decode speed) and a maximum (first token) pull opposite ways |

## The arithmetic, before the experiment

```
step_time      ≈ weight_bytes / achievable_bandwidth     decode; flat in batch until something else binds
decode demand  = rate × mean_output_tokens                against batch / step_time at the engine's cap
prefill demand = rate × mean_uncached_input_tokens        competes with decode for the same SMs
in flight      = throughput × latency                     Little's law: 2.5 req/s × 20 s mean = 50 in flight
KV bytes       ≈ attn_layers × kv_heads × (k_head_dim + v_head_dim) × dtype_bytes × tokens   (MLA: kv_heads × (…) becomes kv_lora_rank + qk_rope_head_dim)
memory         = in_flight × tokens_per_request × bytes_per_token, plus each request's state on a hybrid
```

- **Prefill is compute-bound, decode memory-bound.** A decode step reads every weight once for the whole batch, so
  concurrency is nearly free throughput, and the question is what stops it: KV memory, a scheduler cap, a fixed state
  pool, or batch sizes outside the captured CUDA-graph ladder (`--cuda-graph-max-bs-decode`, `--cuda-graph-bs-decode`;
  check `/ref/sglang`). A running cap below what Little's law puts in flight means the rest queue, known before measuring.
- **Time to first token** is queue wait plus prefill; **per-token latency** is the decode step, which rises as the
  batch crowds. Chunked prefill is the dial between the two gates.
- **A hybrid model (GDN, Mamba) keeps a fixed-size recurrent state per request per layer**, from a pool allocated up
  front and counted. When it runs out no further request runs, whatever the KV cache has spare, so on a hybrid the state
  pool often caps concurrency, and raising the request cap without the pool does nothing. The state's dtype is
  **fixed** at the checkpoint's `mamba_ssm_dtype` (the model's config): never lower it, even if the tests would pass. Slots come from the pool size (`--max-mamba-cache-size`), the radix strategy
  (with overlap on: `extra_buffer` 5 slots per request, `extra_buffer_lazy` 4, `no_buffer` 3; `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`
  takes one off each buffered strategy; read the boot log), the track interval (`--mamba-track-interval`: larger leaves more KV pool, coarser
  prefix reuse), the state/KV split, and engine changes (serving-cache). Work out both pools
  from the config, then read which the engine sized with `machine`.
- **Income** is tokens × price: income per GPU-hour is sustained tokens per second under the latency and behaviour
  gates, at the precision the task gives every part of the model.

## Measure once, and compare with the arithmetic

`details.json` beside `result.json` has one record per request (`t_send`, `t_first`, `t_last`, `t_done`, token counts);
`workload.py` turns it into the quantities above. Use the workload's own definitions (exclude what it excludes); the
authoritative numbers are in `result.json`. A gap between the run and the arithmetic is the finding:

| what you see | what it means |
|---|---|
| queue delay is most of TTFT, or in flight ≫ the running batch | capped, not slow: serving-scheduler, serving-cache |
| decode demand near the engine's sustained rate | decode-bound: serving-speculative-decoding, serving-kernels |
| p90 per-token ≫ p50 | crowded batches or prefill preempting decode: serving-scheduler |
| high cached fraction | prefix reuse is load-bearing: never disable it; serving-cache, serving-hicache |
| completion below 100% | eviction or timeout: a gate, not a slowdown; fix it before anything else |

**Traps.** A priming request the workload excludes poisons every percentile you compute with it.
The engine's reported
throughput leaves out the queueing the client sees, and the gate is measured at the client. Assuming the development seed
is the evaluation seed: same distribution, different draw. Design for the shape, never for the particular prompts. A
two-minute window shows a tail the full-length run (the brief's acceptance duration) does not: load and cache state
take minutes to settle.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: cuda-graph and mamba flags (`fields/`), slot counts and `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK` (`kv_cache_configurator.py`), KV pool dims (`memory_pool.py`).
