# Profiling a serving system

The instruments, from cheapest to most intrusive, what each one costs the server while it runs, and how to read it.
SKILL.md says which question each answers; this page is how to run and read them. Every SGLang flag, variable,
endpoint and file named here exists in the pinned engine (`/ref/sglang`, v0.5.22); the grep after each claim finds it.

| instrument | scale | cost to the server while it runs | distorts |
|---|---|---|---|
| client records (`details.json`), `explore map`, the scripts that read them | one run | none | nothing: it is the graded view |
| `roofline run` (GPU counters, sampled once a second all engagement) | one run | none you can measure (NVML GPM reads) | nothing; phase-level only |
| server log lines (`Decode batch`, `Prefill batch`) | per logged step | one line per `--decode-log-interval` decode steps | at interval 1 the logging itself is host work |
| `/metrics` (`--enable-metrics`) | between two scrapes | counter updates per request and per loop stage | little; the device timer adds CUDA events per forward |
| request logging (`--log-requests`, level 0-3) | per request | level 3 serializes every prompt and output | host time, disk; never in a judged run |
| py-spy (`record`, `dump`) | host threads | sampling from outside the process | brief pauses of the target unless `--nonblocking` |
| torch profiler (`profile-traffic`, `/start_profile`) | a few dozen steps | slows the server while it records (compare a profiled run's step time with an unprofiled one's) | absolute times; stacks and shapes add more |
| Nsight Systems (`nsys`) | a capture window, every API call | must launch the server under it | `--cuda-graph-trace=node` adds overhead to graph replays |
| Nsight Compute (`ncu`) | one kernel | serializes and replays every profiled kernel many times | everything around the kernel; clocks locked, caches flushed |

**Start with `roofline run`.** It reads a run against this GPU's measured ceilings, from counters sampled once a second
all engagement, and answers the questions that decide the next design:

| resource | what is measured | what it tells you |
|---|---|---|
| **cache** | hit rate, against LRU, perfect eviction and an infinite pool on this run's own requests | how much loss is eviction policy, how much is capacity, and how much neither explains |
| **memory** | DRAM traffic from the GPU's counters, per phase and per decode batch; KV and state pool use | bytes a step really moves, and the floor those bytes set |
| **IO** | PCIe traffic each way against the measured link | whether a host tier or a copy is the limit |
| **compute** | SM activity, occupancy, tensor and FP units, per phase | whether arithmetic units are full or the GPU is only occupied |
| **communication** | busiest server thread, GPU idle time; `roofline step` for launches per step | whether the CPU or the launch path sets the pace |
| **serving trace** | decode batch, queue, in-flight, accept length, prefill and decode rates, over time | what the load actually looked like |

**A resource is a ceiling only when `roofline` measured it at one.** `nvidia-smi` utilization says something was
running: it read 100% during a pure PCIe copy with every SM idle; it is no proof that there
is no scheduling headroom. A floor comes from bytes counted in a step, so it belongs to that step's design. Ask what
would move fewer.

## 1. The system, from its own log

SGLang reports what it is doing; read it before instrumenting anything.

```bash
grep -aE "Decode batch|Prefill batch" /tmp/server.log | tail -20     # running/queued, token usage, gen throughput, cuda graph
curl -s localhost:8000/get_server_info | python3 -m json.tool | head -40
grep -ac "Retract requests" /tmp/server.log    # requests evicted under memory pressure: a completion-gate risk
grep -aE "CUDA graph (begin|end)|KV Cache is allocated|Memory pool end|Mamba Cache is allocated" /tmp/server.log | tail
```

- **running vs queued**: running pinned at a number and queued growing means a cap (serving-scheduler), not slowness.
- **token usage / KV pool** near full: load bounded by memory, not compute (serving-cache, `pool_headroom.py`).
- **retractions**: the engine evicts running requests to survive. Each re-prefills; completion is at risk.
- **gen throughput against arithmetic**: required decode throughput is about `rate x mean_output_tokens`. If the
  engine reports less at steady state, the queue grows no matter what the latencies look like yet.
- **`cuda graph: False`** on decode lines: those steps ran eagerly (a batch above the captured ladder, a mode the
  graph does not cover): `graph_padding.py` in serving-fusion counts them.

`schedlog.py` (serving-scheduler) turns these lines into a timeline (`--timeline 60`) and skips warm-up (`--after 600`);
`stepfit.py` fits step time from them with `SGLANG_LOG_MS=1 ... --decode-log-interval 1` on one diagnostic traffic run;
`spec_log.py` splits acceptance by batch. Interval 1 logs every step: diagnostic, not judged.

## 2. The engine's counters: `/metrics`

Launch with `--enable-metrics` (a diagnostic variant: `sweep "c=<load> --enable-metrics"`, or `SERVE_EXTRA_ARGS`) and
the server exposes Prometheus text at `GET /metrics`. A counter or a histogram is cumulative since start, so a traffic
run's counters are the difference of two scrapes taken around it:

```bash
curl -s localhost:8000/metrics > /workspace/profile/before.prom
# ... the traffic run ...
curl -s localhost:8000/metrics > /workspace/profile/after.prom
python3 skills/serving-scheduler/scripts/metrics_delta.py /workspace/profile/before.prom /workspace/profile/after.prom
python3 skills/serving-runtime/scripts/stage_clock.py /workspace/profile/before.prom /workspace/profile/after.prom --wall 900
python3 skills/serving-cache/scripts/hicache_metrics.py /workspace/profile/before.prom /workspace/profile/after.prom --seconds 900
```

What the families answer (names from `srt/observability/metrics_collector.py`, `grep -o 'name="sglang:[a-z_]*"'`):

| question | series | script |
|---|---|---|
| how first-token time splits into queue and prefill | `sglang:queue_time_seconds`, `sglang:time_to_first_token_seconds`, `sglang:per_stage_req_latency_seconds` | `metrics_delta.py` |
| streaming speed as the server sees it | `sglang:inter_token_latency_seconds`, `sglang:e2e_request_latency_seconds` | `metrics_delta.py` |
| where the scheduler loop's wall time goes | `sglang:scheduler_stage_seconds_total{category, forward_overlap}`, `sglang:scheduler_idle_seconds_total`, `sglang:scheduler_process_cpu_seconds_total` | `stage_clock.py` |
| GPU time inside forwards, by mode | `sglang:forward_execution_seconds_total{category}`, `sglang:fwd_occupancy` | `stage_clock.py` |
| cache hits by tier, what prefill really computed | `sglang:cached_tokens_total`, `sglang:prefill_effective_tokens_total{mode}`, `sglang:evicted_tokens_total` | `hicache_metrics.py` |
| memory pressure | `sglang:token_usage`, `sglang:mamba_usage`, `sglang:num_retracted_requests_total`, `sglang:num_retracted_input_tokens_total` | `metrics_delta.py` |
| speculation | `sglang:spec_accept_length`, `sglang:spec_accept_rate`, `sglang:spec_verify_calls_total` | `spec_log.py` reads the log instead |
| graph coverage | `sglang:cuda_graph_passes_total{mode}` | `graph_padding.py` reads the log instead |

**The device timer.** `forward_overlap` is `none` on every span, and `sglang:forward_execution_seconds_total` and
`sglang:fwd_occupancy` stay empty, unless the server also runs with `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1`: without it
the stage recorder has no way to ask whether a forward is running (`metrics_reporter.py`: `query_forward_active` is
the device timer's `is_active`). With it, `full` means a forward was in flight at both ends of the stage's span,
`partial` at one, `none` at neither: host work labelled `none` sat on the critical path, work labelled `full` was
hidden behind the GPU. The metric's own help text says these are labels, not exact overlapped seconds. The timer also
appends `fwd occupancy: X%, fwd+idle occupancy: Y%` to each batch log line: the share of the log window's wall time the
GPU spent inside forwards, and that share plus the loop's idle time. A gap between Y and 100% is host time on the
critical path while work was waiting: a step-busy reading with no profiler. It records CUDA events around every
forward: read it on a repeat run, not one you judge.

```bash
grep -n "SGLANG_ENABLE_METRICS_DEVICE_TIMER" /ref/sglang/python/sglang/srt/environ.py
grep -n "query_forward_active\|FORWARD_OVERLAP" /ref/sglang/python/sglang/srt/managers/scheduler_components/metrics_reporter.py \
     /ref/sglang/python/sglang/srt/observability/scheduler_stage_metrics.py
```

Histogram quantiles from two scrapes are interpolated inside a bucket; when the bucket edges are too coarse for the
SLO, set them (`--bucket-time-to-first-token`, `--bucket-inter-token-latency`, `--bucket-e2e-request-latency`, each a
list of floats). `--enable-mfu-metrics` adds estimated FLOPs and bytes per GPU; they are the engine's estimates from
shapes, not counters (`roofline run` has the counters).

## 3. Per request: what the server says about each one

The client records (`details.json`) are the graded truth for latency. The server's own per-request view says where
the time went inside it:

```bash
# one diagnostic traffic run, never shipped: level 0 = metadata only; 3 = every prompt and output (large; host time)
sweep --design P<k> --why "per-request log for the copy bound" \
  "c=<load> --log-requests --log-requests-level 3 --log-requests-format json --log-requests-target /workspace/reqlog"
```

Other per-request variants, each a `sweep` variant string of its own:

| variant flags | writes |
|---|---|
| `--enable-request-time-stats-logging` | a `ReqTimeStats(rid=..., input_len=..., cached_input_len=..., output_len=..., ...)` line a finished request, in the server log |
| `--export-metrics-to-file --export-metrics-to-file-dir /workspace/reqmetrics` | one JSON record a finished request (its meta_info: cached tokens, latencies), hourly files |
| `--crash-dump-folder /workspace/crash` | the requests of the last five minutes before a crash, to reproduce it on a quiet server |

`copy_bound.py` and `spec_breakeven.py` (serving-speculative-decoding) read the level-3 JSON log; the replay's own
records already carry `cached_tokens` per request, which is what `reuse_distance.py` and `tier_sim.py` read.
Code: `srt/arg_groups/fields/observability.py` (the flags), `srt/observability/request_metrics_exporter.py`
(`sglang-request-metrics-<hour>.log`), `srt/managers/schedule_batch.py:log_time_stats`.

## 4. The step: the torch profiler

`profile-traffic` (SKILL.md) takes a real trace under real load: three windows a minute apart by default, each split
into decode and prefill by the engine's `step[KIND bs=N toks=T]` spans, each read by `roofline step`. Profile a repeat of
a configuration, never a run you will judge: the design manager marks a run that a profile overlapped as `profiled`, a
trace and not an income measurement.

```bash
profile-traffic --stage decode --steps 40 --out /workspace/profile/decode-M12
roofline step /workspace/profile/decode-M12/<window>/decode.trace.json.gz     # again, all kernels
python3 skills/serving-kernels/scripts/kernel_rank.py BASE.trace.json.gz --against NEW.trace.json.gz --stage decode
python3 skills/serving-fusion/scripts/fusion_price.py decode.trace.json.gz --kind DECODE,VERIFY
python3 skills/serving-specialize/scripts/layer_share.py decode.trace.json.gz --stage decode
```

If the tool fails, post to SGLang's endpoint yourself, and say what you want recorded: a request that omits
`with_stack` records Python stacks (the scheduler defaults it to on, `profiler_manager.py`), and stacks cost time on
every op. `num_steps` makes the server stop by itself; `output_dir` overrides `SGLANG_TORCH_PROFILER_DIR` (default /tmp).

```bash
curl -s -X POST localhost:8000/start_profile -H 'Content-Type: application/json' -d '{"output_dir": "/workspace/profile/manual",
  "num_steps": 20, "activities": ["CPU", "GPU"], "with_stack": false, "record_shapes": true}'
grep -n "class ProfileReq\b\|class ProfileReq(" -A27 /ref/sglang/python/sglang/srt/managers/io_struct.py   # every field
```

Other fields: `start_step` (skip N steps first), `profile_by_stage` with `SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=<bs>`
(start the decode capture only once a decode batch reaches that size, so a ramp is not what you record),
`detailed_annotations` (KV and request aggregates on each step), `activities: ["MEM"]` (the allocator's history,
`SGLANG_MEM_PROFILE_MAX_ENTRIES` deep), `activities: ["CUDA_PROFILER"]` (cudaProfilerStart/Stop for nsys, below).

**Reading a step.** `roofline step` prints the step time, GPU busy share, the gap, launches per step, the kernels by
time, and the time in kernels small enough that launch latency, not bytes or arithmetic, is their limit. Shares are
valid and absolute times are not.

- **The gap** is step time minus GPU busy. A large one is scheduler, Python or synchronisation overhead, and no kernel
  work fixes it. A gap that is a large share of the step is worth going after first. Confirm a gap with the
  device timer (`stage_clock.py`: the loop stage labelled `none`) or py-spy (section 7), which cost the server less.
- **Small kernels.** A thousand launches a step is real time that no bandwidth roofline counts. A step at 95% busy can
  still be far from its floor (`fusion_price.py`: S, the time in kernels under 20 us, and G, the idle time between
  kernels of one graph replay).
- **A profile window is a sample.** 20 steps are about a second of a 900 s run; batch sizes, prefix lengths and the
  prefill/decode mix change over a run. `profile-traffic` merges three windows step-weighted; `roofline run`'s counters
  cover the whole run at phase level, and `explore` multiplies the two.

**CUDA graphs and attribution.** Most of a decode step is a CUDA graph replay. The torch profiler (CUPTI) still
records each kernel the replay runs, so kernel names and durations are there; what a replayed kernel does not have is
the Python frame that captured it, so `--with-stack` attributes graph kernels to the replay call only. That is why
`profile-traffic` splits by the engine's step spans (each has a GPU copy that covers the kernels it launched, replays
included) and not by stacks. A design's own span, `profile_range("design:P<k>")` (`srt/utils/nvtx_utils.py`), shows
code that runs eagerly; inside a captured graph it records nothing, because no Python runs at replay. Measure graph
code by the kernels it adds (by name: `roofline step` lists them per design from `explore code-map`), or eagerly with
`--disable-cuda-graph` on a probe, knowing that the eager step is a different step.

## 5. A capture window, every API call: Nsight Systems

Use nsys when the question is about the timeline across processes and streams (a host thread and the GPU together, a
copy stream against compute, NCCL against kernels), or when the torch profiler's own overhead hides the effect. The
server must start under nsys, so it is a diagnostic launch, never the shipped one. The pattern SGLang documents
(docs/developer_guide/benchmark_and_profiling.mdx) records only between `/start_profile` and its end:

```bash
nsys profile --trace-fork-before-exec=true --cuda-graph-trace=node --capture-range=cudaProfilerApi \
  --capture-range-end=stop -t cuda,nvtx,osrt -o /workspace/profile/nsys-M12 \
  python3 -m sglang.launch_server <the serve.sh flags>
curl -s -X POST localhost:8000/start_profile -H 'Content-Type: application/json' \
  -d '{"start_step": 3, "num_steps": 20, "activities": ["CUDA_PROFILER"]}'
nsys stats --report cuda_gpu_kern_sum --format csv --output /workspace/profile/kern /workspace/profile/nsys-M12.nsys-rep
python3 skills/serving-kernels/scripts/kernel_rank.py /workspace/profile/kern_cuda_gpu_kern_sum.csv --steps 20
```

nsys's `--cuda-graph-trace=graph` (the default where available) shows a replay as one range; `node` shows each kernel in it
and, per NVIDIA's guide, may add significant overhead. NVTX ranges are not emitted for kernels launched from a graph:
SGLang's `--enable-layerwise-nvtx-marker` (per-layer NVTX ranges) needs `--disable-cuda-graph` to show them, which
measures an eager engine. `SGLANG_ENABLE_NVTX_SCHEDULER=1` adds NVTX ranges on the scheduler's stages (needs the `nvtx`
package). Name the output file after the run so the report sits beside its evidence.

## 6. The kernel: Nsight Compute

Only once you know the kernel's name and that it dominates. `ncu` serializes and replays kernels, so profile a
standalone reproduction with the server stopped, not the server under load (the main agent: `explore gpu --by main --
...`; a builder or `kda` queues for a GPU window with `--wait`, as below).

```bash
explore gpu --wait --by <you> --design P<k> --minutes 10 -- \
    roofline kernel --ncu <regex> -- python3 repro.py    # repro: kbench's file, the kernel at the decode shape
ncu -i <report>.ncu-rep --page details | head -60     # read a saved report again (copy it to /workspace/profile/)
# a duration to compare with the live step: clocks and caches as the server has them
ncu --clock-control none --cache-control none --kernel-name regex:<name> --launch-skip 10 --launch-count 3 \
    --set full -f -o /workspace/profile/<name> python3 repro.py
```

Two defaults change what a duration means (NVIDIA's Profiling Guide): ncu locks the SM clocks, and it flushes all GPU
caches between replay passes. A kernel that lives on L2 reuse (a small weight, a hot KV page) reads slower under ncu
than in the server, and a kernel that boosts reads slower at locked clocks. Ratios between two variants profiled the
same way hold; an absolute time to set against `roofline step`'s needs `--clock-control none --cache-control none`.
`roofline kernel --ncu` passes neither: compare its durations with each other, not with the trace. Skip the first
launches (ncu's `--launch-skip`): the first call at a shape may compile or autotune.

Read in this order:

1. **Speed of Light**: what fraction of peak memory bandwidth and peak compute you reach. Memory-bound or
   compute-bound follows from it (`ncu.memory_bound`, `ncu.tensor_pipe`).
2. **Memory Workload**: sectors per request (coalescing), L2 hit rate, DRAM throughput. For decode GEMMs, weight
   traffic dominates and bandwidth is the limit to compare against `roofline machine`.
3. **Occupancy**: achieved vs theoretical, and what limits it: registers, shared memory, block size
   (`ncu.occupancy`). Low occupancy matters only when the kernel is latency-bound.
4. **Launch statistics**: grid/block, waves per SM. A kernel with a fractional last wave wastes a whole one.
5. **Warp state**: where warps stall (long scoreboard = memory, barrier = imbalance, MIO throttle = shared memory).

`kernel_roofline.py` (serving-kernels) gives the floor for the same shape by arithmetic, so a report can be read as
"x of floor" before any change.

## 7. Host threads: py-spy, the cgroup

The scheduler loop is one Python thread; when the GPU waits on it, no kernel work helps. py-spy samples a process from
outside it (its README: low overhead, safe against production code; `--nonblocking` does not pause the target at all).

```bash
P=$(pgrep -f '[s]glang::scheduler' | head -1)
py-spy dump --pid $P                                     # one stack per thread: where a stuck server is stuck
py-spy record --pid $P --duration 30 --rate 100 --threads --gil --format raw -o /workspace/profile/gil.txt
python3 skills/serving-runtime/scripts/gil_summary.py /workspace/profile/gil.txt --rate 100 --duration 30
python3 skills/serving-runtime/scripts/host_cpu.py watch --seconds 60      # cores per thread, cgroup throttling
python3 skills/serving-runtime/scripts/gc_pauses.py /tmp/server.log        # with SGLANG_LOG_GC=1 or --gc-warning-threshold-secs
```

`--gil` keeps only the samples of the thread holding the interpreter lock: a thread that does its work in native code
with the lock released (a CUDA sync, a NCCL wait) disappears from it, so take one record with and one without.
`--native` adds C/C++ frames (Linux x86-64 and ARM). A thread at about 1.0 cores in `host_cpu.py` runs all the time; the
scheduler also reads 1.0 when it polls idle, so read it beside `sglang:scheduler_idle_seconds_total`.

## What the numbers mean for decode

`roofline run` prints, for each decode batch, the step time, the GB the counters saw that step move, and the floor
those bytes set at this GPU's sustained bandwidth. Three cautions:

- A step does not read every weight once. A routed-expert model reads a fraction, and that fraction moves with batch
  (`expert_skew.py` measures the distinct experts per forward).
- The floor holds for this step's design. Fewer bytes per step, more tokens per step and a larger batch all change it.
- Prefill and decode compete for the same SMs and the same HBM, so read each phase on its own.

`decode_split.py` (serving-decode) splits the decode share of a run into host gap, draft, small kernels, the byte floor
and kernel time above it, from `roofline run --json` and a repeat's trace.

## Keep the evidence

Traces, `.prom` scrapes, `ncu` and `nsys` reports go in `/workspace/profile/` and stay there, named after the run they
describe (`decode-M12`, `nsys-M12`). A claim in `REPORT.md` that "decode was memory-bound at 96% of achievable bandwidth"
is worth something if the report it came from is sitting next to it, and nothing if it is not. File what it showed:
`explore fact "decode: <kernel> is <share> of busy, gap <ms>/step" --from M12`.
