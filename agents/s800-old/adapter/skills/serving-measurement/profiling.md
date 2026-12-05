# Profiling a serving system

**Start with `roofline run`.** It reads a run against this GPU's measured ceilings, from counters sampled once a second
all engagement, and answers the five questions that decide the next design:

| resource | what is measured | what it tells you |
|---|---|---|
| **cache** | hit rate, against LRU, perfect eviction and an infinite pool on this run's own requests | how much loss is eviction policy, how much is capacity, and how much neither explains |
| **memory** | DRAM traffic from the GPU's counters, per phase and per decode batch; KV and state pool use | bytes a step really moves, and the floor those bytes set |
| **IO** | PCIe traffic each way against the measured link | whether a host tier or a copy is the limit |
| **compute** | SM activity, occupancy, tensor and FP units, per phase | whether arithmetic units are full or the GPU is only occupied |
| **communication** | busiest server thread, GPU idle time; `roofline step` for launches per step | whether the CPU or the launch path sets the pace |
| **serving trace** | decode batch, queue, in-flight, accept length, prefill and decode rates, over time | what the load actually looked like |

**A resource is a ceiling only when `roofline` measured it at one** (the commands are in SKILL.md). `nvidia-smi`
utilization says something was running: it read 100% during a pure PCIe copy with every SM idle, and an engagement once
took that 100% as proof there was no scheduling headroom. A floor comes from bytes counted in a step, so it belongs to
that step's design. Ask what would move fewer.

| instrument | scale | answers |
|---|---|---|
| `roofline run` | one traffic run | what binds, and what does not |
| `roofline step` on a profiler trace | one step, all layers | which kernels, how many launches, and how much is launch latency |
| `roofline kernel -- repro` | one kernel, alone | memory, compute and occupancy from the GPU's counters; `--ncu NAME` adds ncu's report |

## 1. The system, from its own counters

SGLang reports what it is doing; read it before instrumenting anything.

```bash
grep -aE "Decode batch|Prefill batch" /tmp/server.log | tail -20     # running/queued, token usage, gen throughput
curl -s localhost:8000/get_server_info | python3 -m json.tool | head -40
grep -ac "retract" /tmp/server.log        # requests evicted under memory pressure: a completion-gate risk
grep -aE "Capture cuda graph|KV Cache is allocated|Memory pool end|Mamba" /tmp/server.log | tail
```

What to take from it:

- **running vs queued** — if running is pinned at a number and queued is growing, you are capped (serving-scheduler), not slow.
- **token usage / KV pool** — if it is near full, your load is bounded by memory, not compute (serving-cache).
- **`retract`** — the engine is evicting to survive. Completion is at risk; that is a zero, not a slowdown.
- **gen throughput vs your arithmetic** — required decode throughput is roughly `rate × mean_output_tokens`. If the
  engine reports less than that at steady state, the queue is growing no matter what the latencies look like yet.

## 2. The step, with the PyTorch profiler

`profile-traffic` (SKILL.md) takes a real trace under real load. Profile a repeat of a configuration, never a run you
will judge: the profiler slows the server about 15%. If the tool fails, SGLang's own endpoints are the fallback:

```bash
profile-traffic --stage decode --steps 40 --out /workspace/profile/decode-M12
# fallback: POST /start_profile with {"output_dir": "/workspace/profile/decode"}, 20-30 s of traffic, POST /stop_profile
```

Read a trace again with `roofline step /workspace/profile/<file>.trace.json.gz`. It prints the step time, GPU busy
share, the gap, launches per step, the kernels by time, and the time spent in kernels small enough that launch latency,
not bytes or arithmetic, is their limit. The profiler costs about 15% of income while it runs, so shares are valid and absolute
times are not. Do not judge a change from a profile; judge it on paired traffic runs (SKILL.md).

- **The gap** is step time minus GPU busy. A large one is scheduler, Python or synchronisation overhead, and no kernel
  work will fix it. One engagement found a ~9 ms gap in a ~34 ms step and went after that first.
- **Small kernels.** A thousand launches a step is real time that no bandwidth roofline counts. A step at 95% busy can
  still be far from its floor.

## 3. The kernel, with `ncu`

Only once you know the kernel's name and that it dominates. `ncu` serialises and replays kernels — it is slow and it
distorts a live server, so profile a standalone reproduction, not the server under load (the main agent: `explore gpu
--by main -- ...` with its server stopped).

```bash
explore gpu --wait --by <you> --design P<k> --minutes 10 -- \
    roofline kernel --ncu <regex> -- python3 repro.py    # repro: kbench's file, the kernel at the decode shape
ncu -i <report>.ncu-rep --page details | head -60     # read a saved report again (copy it to /workspace/profile/)
```

Read in this order:

1. **Speed of Light** — what fraction of peak memory bandwidth and peak compute you reach. This immediately says
   memory-bound or compute-bound; everything else follows from it.
2. **Memory Workload** — sectors per request (coalescing), L2 hit rate, DRAM throughput. For decode GEMMs, weight
   traffic dominates and bandwidth is the limit to compare against `roofline machine`.
3. **Occupancy** — achieved vs theoretical, and what limits it: registers, shared memory, block size. Low occupancy
   only matters if you are latency-bound.
4. **Launch statistics** — grid/block, waves per SM. A kernel with a fractional last wave wastes a whole one.
5. **Warp state** — where warps stall (long scoreboard = memory, barrier = imbalance, MIO throttle = shared memory).

## What the numbers mean for decode

`roofline run` prints, for each decode batch, the step time, the GB the counters saw that step move, and the floor those
bytes set at this GPU's sustained bandwidth. Three cautions:

- A step does not read every weight once. A routed-expert model reads a fraction, and that fraction moves with batch.
- The floor holds for this step's design. Fewer bytes per step, more tokens per step and a larger batch all change it.
- Prefill and decode compete for the same SMs and the same HBM, so read each phase on its own.

## Keep the evidence

Traces and `ncu` reports go in `/workspace/profile/` and stay there. A claim in `REPORT.md` that "decode was
memory-bound at 96% of achievable bandwidth" is worth something if the report it came from is sitting next to it,
and nothing if it is not.
