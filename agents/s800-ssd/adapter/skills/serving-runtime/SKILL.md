---
name: serving-runtime
description: "Load when the GPU waits on the host or the client waits on the server's processes: `step.busy` under its share in decode, `step.schedule_cpu` or `thread.scheduler` high, `thread.tokenizer` the busiest thread, `hw.cpu_thread` at a whole core, client stream speed behind the step, step-time spikes from collector pauses, CPU throttling in the container; or when an engine-layer design is taken up. Covers the scheduler loop and its stages, what overlap hides and what turns it off, the frontend, detokenizer and their IPC, the interpreter lock and collector, cores, quota and process layout; scripts that measure host exposure; a signal-to-fix table; what to verify."
---

# The engine's runtime: the host path of a step

Catalog: `techniques.md` beside this page (`techniques --skill serving-runtime`). The host-path entries of every skill
(overlap, sync removal, per-step metadata, multi-step, worker and cadence flags) come up together by loss:
`techniques --signal step.busy`, `--signal step.schedule_cpu`, `--signal thread.scheduler`, `--signal thread.tokenizer`.
Scripts: `skills/serving-runtime/scripts/` (the `scripts/` folder beside this page); none needs the GPU to run.

cost: about 4.5k tokens to read; the split needs one repeat run with metrics on, `py-spy`, no GPU window of its own.
skip when: GPU busy within decode is near 1 at the served batch, no server thread runs a whole core, the container is
not throttled, and stream speed on the client matches the step.

Kernels, graphs and policies decide what a step computes. This page is everything else that runs for a token: the
loop that builds and launches the step, the processes that carry a request in and a token out, and the interpreter
they run in. None of it changes what the model computes; all of it can leave the GPU or the client waiting.

## The path of a request and of a token

| process (title) | threads that matter | its time delays |
|---|---|---|
| launch process: HTTP server + `TokenizerManager` | one event loop: parse and validate bodies, tokenize text, wake each stream, write its chunks | the client: first token on the way in, stream lag on the way out |
| `sglang::scheduler` | the loop (one Python thread, owns the CUDA streams); storage-tier threads, watchdog | the GPU, and through it everyone |
| `sglang::detokenizer` | one loop: incremental decode of each row's new ids | the client's stream |

IPC between them is ZMQ, pickled by default (`SGLANG_USE_PICKLE_IPC`, msgspec otherwise); token ids travel as typed
arrays. Variants change the layout: `tokenizer_worker_num` / `detokenizer_worker_num` add worker processes;
`SGLANG_RUST_SERVER=1` replaces the HTTP server, tokenizer manager and detokenizer with Rust threads inside the
scheduler process. Read which one runs before reading a profile: `ps -eo pid,nlwp,comm,args | grep -E 'sglang|python'`.

- **Only the scheduler thread's exposed time delays the GPU.** Frontend and detokenizer time delays the client.
- **Unless they compete**: too few cores, a CPU quota, or threads inside the scheduler process take the loop's core
  or its interpreter lock, and then they delay the GPU as well.

## One pass of the loop, and what a forward hides

`event_loop_overlap` (managers/scheduler.py), per pass: `ingest_requests` -> `get_next_batch_to_run` ->
`is_disable_overlap_for_batch` -> `run_batch` (launch step n) -> `process_batch_result` of step n-1 (popped from
`result_queue`) -> `launch_batch_sample_if_needed`. The stage clock uses these names:

| stage | what it does | grows with |
|---|---|---|
| `recv_requests`, `process_input_requests` | pull and decode new requests, build `Req` objects | arrivals, prompt length |
| `get_next_batch_to_run` (`process_queue`) | drop finished rows, check decode memory, order and admit the queue (a prefix match per waiting request), build the batch | running rows; queue length x context length |
| `run_batch` | per-step tensors, the launch, sampling unless deferred | rows; any synchronisation inside |
| `process_batch_result` | wait for the result copy, a Python pass over rows (finish checks, stop strings, logprobs, grammar), hand tokens to the stream, cache inserts at a request's end, the log line every `decode_log_interval` passes | rows; request ends |
| `idle` | nothing to run: the loop polls (a full core unless `--sleep-on-idle`) | nothing |

With overlap the loop launches step n before processing step n-1, so result processing and the next scheduling pass
run while the GPU works. What stays exposed:

- host time longer than the forward it hides behind (small batch, a small model, a fused or graphed step);
- work that must finish before the launch (`run_batch`'s per-step tensors, admission of the batch itself);
- any call inside the loop that waits for the GPU (`.item()`, `.tolist()`, a stream synchronise);
- everything, when overlap is off. At launch it is turned off by `--disable-overlap-schedule`, a recurrent-state cache
  strategy `no_buffer` (chosen by the `auto` strategy when overlap or paging is wanted but the model has no extra-buffer
  support, or when neither is wanted: arg_groups/overrides.py), pipeline parallelism, PD-multiplexing (its own loop,
  `event_loop_pdmux`), diffusion decoding; speculative EAGLE-family decoding then logs `Non-overlap (synchronous) spec v2
  is used`. Per batch: `SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP` between two prefills, and a grammar row under
  speculation (`grammar_needs_sync`). Grep the boot log for `overlap` before reading any host profile.

## Is the host what binds: the arithmetic

```
gap per step   G = C x (1 - busy)                C: decode cycle, busy: GPU busy within the decode window
exposed host   E ~ max(0, H_hidden - F) + H_serial      F: the forward; H_hidden runs beside it, H_serial cannot
host per step  H ~ h0 + h1 x B                   a fixed part and a Python pass over B rows (fit from two loads)
most a host change can give, at the same load = decode share x E / C   (never more than decode share x G / C)
```

Worked example (illustrative numbers): the stage clock gives `process_batch_result` 2.0 ms a pass at B = 16 and
3.6 ms at B = 48, so h1 = 0.05 ms a row and h0 = 1.2 ms. At B = 96 the pass is 6.0 ms. If the forward at 96 rows is
5 ms (a small model with graphs), 1.0 ms is exposed every step on that stage alone; with C = 7 ms and a decode share
of 0.8, removing it gives at most 0.8 x 1.0 / 7 = 11% of request time at that load, and more through the load step it
allows. At F = 25 ms the same pass hides entirely and the change gives nothing.

- **The host share grows as the step shrinks.** Every kernel, fusion or graph gain lowers F and leaves H: a hidden
  pass becomes exposed. Re-measure after each kept GPU-side change.
- **A thread at one core is not yet a bound.** The idle loop polls at a full core. It binds when busy within decode is
  under 1 at the same time; `roofline run` prints both and compares with the idle phase.
- **h1 x B is what the next load step meets.** Read H at the batch the committed load produces, not at a light one.
- **Speculation adds host work per step** (accept bookkeeping, state commits, draft staging): the same engine can be
  GPU-bound plain and host-bound speculating.

## Measuring host exposure

On a repeat run of the configuration, never one you will judge (metrics, the device timer, GC logging and `py-spy`
each add host work). None needs the GPU to be free.

```bash
S=skills/serving-runtime/scripts; P=$(pgrep -f '[s]glang::scheduler' | head -1)
# launch: --enable-metrics, and SGLANG_ENABLE_METRICS_DEVICE_TIMER=1 (else every span is labelled forward_overlap=none)
python3 $S/stage_clock.py --url http://localhost:$PORT --window 60     # stage seconds by overlap, ms/pass, GPU in forwards
python3 $S/host_cpu.py watch --seconds 60                               # cores per thread, cgroup throttling, switches
py-spy dump --pid $P                                                    # three times, seconds apart: where the loop stands
py-spy record --pid $P --duration 30 --rate 100 --threads --format raw -o /workspace/profile/sched.txt
py-spy record --pid $P --duration 30 --rate 100 --threads --gil --format raw -o /workspace/profile/gil.txt
python3 $S/gil_summary.py /workspace/profile/gil.txt --rate 100 --duration 30 --match process_batch_result
python3 $S/gc_pauses.py "$SERVER_LOG"                                   # with SGLANG_LOG_GC=1 / --gc-warning-threshold-secs
python3 $S/frontend_cost.py --prompt-tokens "$P90_PROMPT_TOKENS"        # ingest ms and chunk cost on this CPU
```

- **The stage clock** (`sglang:scheduler_stage_seconds_total{category,forward_overlap}`) splits the loop's wall time
  by stage; summed it is the loop's wall. `forward_overlap` is sampled at a span's two ends (`full`, `partial`,
  `none`), so `none` seconds outside `idle` are candidates for exposed time, not a measurement: confirm with a trace's
  gap (`roofline step`). With the device timer, `sglang:forward_execution_seconds_total{category}` is GPU time inside
  forwards (CUDA events) and `sglang:fwd_occupancy` its share of wall time. `sglang:scheduler_process_cpu_seconds_total`
  and `sglang:process_cpu_seconds_total{component=tokenizer|detokenizer}` give each process's cores.
- **`py-spy --gil`** keeps only lock holders: the main thread's share is the loop running Python, other threads'
  shares are what they took from it, and the rest of the wall is time in native code, a sync or a poll.
- **Per-request hops**: `--enable-request-time-stats-logging` and `sglang:per_stage_req_latency_seconds` give
  tokenize, dispatch, queue and forward stages; inter-token time on the client against the step is serving-decode's.

## From the signal to the technique

| measured signal | what it is | look up |
|---|---|---|
| `step.busy` < 1, stage `none` seconds in `process_batch_result` | result processing exposed | "Result processing in arrays", "Sampling deferred" |
| same, in `get_next_batch_to_run`; `calc_priority` / `match_kv_cache` frames; `log.queue` deep | queue work per pass | "Prefix match kept for waiting requests"; serving-scheduler |
| same, in `run_batch` before the launch | per-step tensors, metadata | `techniques --signal kernel.kv_metadata` (serving-fusion) |
| loop frames in `.item()` / `.tolist()` / synchronise with busy < 1 | a host wait | `techniques host sync` (serving-fusion) |
| the same frames with busy near 1 | the forward itself; not the host | serving-decode, serving-kernels |
| gap every step longer than any one stage, host work at a full core | the pass costs more than a step | "Several decode steps per host pass" (serving-decode) |
| other threads' share of lock samples | interpreter lock taken from the loop | "Threads that share the scheduler's interpreter lock" |
| step-time p99 far above p50 in decode-only windows; long collections logged | collector pauses | "Collector pauses kept out of the loop" |
| `throttled` > 0 in cpu.stat; involuntary switches on the loop's thread | quota or core contention | "Cores, quota and thread pools" |
| `thread.tokenizer`: frontend at a core, client stream slower than C / E | the shared event loop | "Frontend loop kept off the token path", "Token-id prompt ingest" |
| detokenizer at a core | per-row decode in Python | "Detokenizer with a stateful decode stream" |
| `run.ttft_p90` up with ingest ms large at the p90 prompt | ingest on the loop | "Token-id prompt ingest" |
| `hw.decode_step` room far above 1, busy < 1, weights small | one loop cannot fill the device | "Two engine processes on one device" |
| constrained rows or a server-side parser in the traffic | grammar or parser work per token | "Grammar mask computed beside the forward", "Stream parsers" |
| busy near 1, no thread at a core, no throttle | the host does not bind | another layer |

## The state of the art

- **SGLang.** The zero-overhead scheduler (v0.4): the loop runs one batch ahead with future tokens and CUDA events,
  so radix-cache work and metadata hide behind the forward (https://lmsys.org/blog/2024-12-04-sglang-v0-4/). Later:
  deferred sampling for general overlap decode (`SGLANG_ENABLE_DELAY_SAMPLE`, PR #32637); a Rust server that runs
  API, tokenizer and detokenizer as threads in the scheduler process (PR #32872, `SGLANG_RUST_SERVER`); a Rust core
  for the unified radix tree (`SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND`, default `rust`); idle collect-and-refreeze of
  the heap (PR #50883, after this build).
- **vLLM.** The v0.6 profile, reported on their blog for an 8B model on one H100: the API server took 33% of
  time, scheduling 29%, the GPU 38%; fixed by moving the API server to its own process, multi-step scheduling (PR
  #7000) and asynchronous output processing (step n's output overlaps step n+1)
  (https://vllm.ai/blog/2024-09-05-perf-update). V1 isolates an `EngineCore` loop, keeps a persistent batch updated
  by diffs with NumPy (https://vllm.ai/blog/2025-01-27-v1-alpha-release), and detokenizes with a stateful
  `DecodeStream` per request (https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/detokenizer.py). Async
  scheduling (`--async-scheduling`, PR #19970) runs the scheduler one step ahead: the PR reports 3-15% throughput,
  with TTFT slightly up by one scheduling step.
- **TensorRT-LLM.** An overlap scheduler on by default (`disable_overlap_scheduler`): step n+1 launches before step
  n's stop checks, at the cost of one extra decoding step
  (https://nvidia.github.io/TensorRT-LLM/torch/features/overlap_scheduler.html).
- **TGI**: a Rust router batches and validates in front of a Python model server over gRPC
  (https://huggingface.co/docs/text-generation-inference/en/architecture). **DeepInfer**: scheduler, sequence state,
  output processing and sample preparation in C++ (`csrc/engine`: `scheduler.hpp`, `process_output.hpp`).
- **Papers.** TaxBreak (https://arxiv.org/abs/2603.12465) splits host overhead into framework, library and launch
  time; MoE models dispatch 8-11x more kernels per output token, and host single-thread speed is first order.
  CPU-induced slowdowns (https://arxiv.org/abs/2603.22774): with too few cores, launches and tokenization stall the
  GPUs, agentic contexts make tokenization heavier while prefix reuse makes prefill lighter, and adequate cores cut
  TTFT 1.47-7.11x in their setups. XGrammar (https://arxiv.org/abs/2411.15100) overlaps mask computation with the GPU.

## What to verify in the installed engine

Under `/ref/sglang/python/sglang/srt`; names move between versions.

- **Which loop runs, and overlap per batch**: `event_loop_overlap` / `event_loop_normal`, `is_disable_overlap_for_batch`
  (managers/scheduler.py); the boot log's overlap lines.
- **When sampling runs**: `delay_sample_func` in managers/tp_worker.py and its conditions.
- **The clocks exist**: observability/scheduler_stage_metrics.py, utils/device_timer.py, observability/req_time_stats.py.
- **The collector**: the post-warmup freeze (`_freeze_gc_after_server_warmup`), which processes `/freeze_gc` reaches,
  and that `gc_threshold` is set only in the launch process (entrypoints/engine.py; children are spawned).
- **Which tree core runs**: the boot line `Using the Python TreeCore: <reason>` means the walk is in Python.
- **A flag is read**: `grep -rn <field>` outside arg_groups/ before a run is spent on it (the records' failures.md W15).
- **What the container gives**: `cat /sys/fs/cgroup/cpu.max`, `cpu.stat` throttling around a run, the loop thread's
  cores (`taskset -cp $P`); affinity and `nproc` do not show a quota.

## Keeping it exact, and knowing it worked

Host-path changes do not touch the model's arithmetic. They break outputs in four known ways: a buffer reused before
a non-blocking copy ends (wrong tokens, load-dependent); a change in which rows share a step (batch composition
changes kernel tiling and low-order bits: the records' failures.md W1); a finish noticed late (tokens past the end reach the client
or the cache); text assembled differently (detokenizer, delta streaming, parsers). So: `parity-check` against the
parent, greedy outputs equal at batch 1 and at a full batch, concatenated streamed text equal to the parent's, the
run's usage counts unchanged, and the behaviour tests on a server that has just served traffic.

It worked when, in a paired profile at the same batch, gap ms a step fell and the stage it was in shrank; then when
stream speed on the client moved; then when income moved on the paired seed, with one load step after it. A host gain
that shows in the profile and not in income freed time nothing was waiting for: read serving-decode's channels before
closing the design.

Failure modes in this layer: measuring the overlap label without the device timer (all `none`); pricing h1 at a
light batch; a quota that throttles only under the full load; pinning that collides with the traffic client; a GC
freeze that pinned warmup garbage; a frontend change that passes traffic and fails a behaviour test's request shape.

## Retrieve more

```bash
techniques --skill serving-runtime; techniques --signal step.busy; techniques --signal thread.tokenizer
techniques show "Collector pauses kept out of the loop"
refs grep "event_loop_overlap|delay_sample|copy_to_cpu" --repos sglang,vllm,deepinfer
refs grep "async_scheduling|AsyncScheduler|persistent batch|InputBatch" --repos vllm
refs grep "process_output|prepare_sample" --repos deepinfer
prsearch search "overlap scheduler host overhead"; prsearch search "gc freeze"; prsearch search "rust server tokenizer"
prsearch show sglang 32637 --diff
grep -n "def event_loop_overlap\|def is_disable_overlap_for_batch\|def launch_batch_sample_if_needed" /ref/sglang/python/sglang/srt/managers/scheduler.py
grep -rn "disable_overlap_schedule.*True\|\"disable_overlap_schedule\": True" /ref/sglang/python/sglang/srt/arg_groups
grep -rn "threading.Thread(" /ref/sglang/python/sglang/srt/managers /ref/sglang/python/sglang/srt/mem_cache
grep -n "SGLANG_ENABLE_DELAY_SAMPLE\|SGLANG_ENABLE_METRICS_DEVICE_TIMER\|SGLANG_LOG_GC\|SGLANG_USE_PICKLE_IPC" /ref/sglang/python/sglang/srt/environ.py
```

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-20: every file, function, flag, environment variable and metric
named on this page and in its catalog; the overlap label needs `SGLANG_ENABLE_METRICS_DEVICE_TIMER` (metrics_reporter.py
passes `query_forward_active` only with the device timer); `--gc-warning-threshold-secs` is installed in the
tokenizer manager only; `--gc-freeze-on-idle-secs` is not in this build.
