---
name: serving-measurement
description: "Load when the first counted run is filed, when a profile is due (`profile-traffic`, profiling.md), and before trusting a number you will act on: paired seeds and full windows, what a micro-benchmark can and cannot tell you, run-to-run spread as the load margin only, the `roofline` tool, profilers at three scales, and validation before you commit."
---

# Measuring: how to get a number you can spend

cost: about 3.3k tokens to read; a profile costs one repeat run; `roofline run` takes seconds.
skip when: the number you will act on is already a full-length paired run, and no profile is due.

Every decision in an engagement rests on a measurement, which makes bad measurement the most expensive thing
that can happen to you — it does not fail loudly, it just sends the next four hours somewhere useless. More
income has been lost here to numbers that were not what they appeared to be than to any other cause.

**A number is a claim about three things: a configuration, a workload, and a window.** Strip any one of them
and it stops being evidence. Most of what follows is one of those three going missing.

## Measure, do not quote

The first roofline an engagement computes is usually wrong, because it comes from a datasheet.

The rule: **if you can measure it in ten minutes, never quote it.** `roofline` holds what this GPU was measured to sustain.
A datasheet floor is not a ceiling. Its BF16 GEMM on an H200 read 636 TFLOP/s on a square 4096 and 29 TFLOP/s on a tall-thin 64×2048, a factor of 22 between two
shapes on one part, so no single figure is "the" compute roofline. Measure at the shape the step uses. A datasheet describes a part; you are serving a
model on a machine.

## Change one thing, against a baseline you re-measured

Two configurations that differ in four flags produce one number and no information. When a run does move, you need to
know which change moved it, or you carry useless changes forward forever.

Re-measure the baseline on the machine you are on, exactly as acceptance runs it. A comparison against a number from
the brief, from a previous session, or from a differently-started server is not a comparison. The orient stage's baseline run exists for this.

## Judging a change: search on one paired seed; the finish phase confirms finalists

Judge a change by the same command, the baseline and the change on the same seed. **Search on one seed** (its basis's
seed, a full window), each change paired with the current best. A change that beats the best there by more than the
repeat spread becomes the base, **hedged once on the heaviest seed** known; the finish phase confirms the finalists on
seeds the search never used before one ships. More seeds during the search buy confidence in a number, not a better
engine: the engine versions they displace are what moves the result. Compare per seed; a change that loses on its seed is a
measurement of that attempt. Re-measuring one configuration on one seed measures noise: leave it to the finish phase. Never skip a change because it looks small, and do not invent a
size below which a result is dismissed. A gain that holds on every seed is a gain. Closures state their scope (seed,
load, configuration, engine); other seeds and loads stay open.

## Run-to-run spread sizes the load margin, and nothing else

This section is about how far under the SLO to commit the load (system.json). It is never a threshold for judging a
change; the section above does that.

In the finish phase, the hedge (`explore budget`: the top two on the same dev seeds the search never used) and the final
full-length run of the pick show the spread. The spread you observe is a property of the
system and the only defensible basis for headroom. An engagement measured **+-0.1%** across three full-length runs and
then held back a **25% cushion** on the binding gate, because it had adopted "leave 10% margin" before measuring.
That cushion was 250x its spread, and the income inside it was given away.

So **derive the margin, never pick it.** Measure the spread, add a little, and if you want more, name what you are
protecting against and measure *that*. Recompute it whenever the configuration changes, and only then: the same
configuration's spread does not change by measuring it again.

## What a micro-benchmark can and cannot tell you

Build them. A closed-loop harness at fixed concurrency turns a ten-minute traffic run into a thirty-second
question, and that changes how many things you can try. But know exactly what you have bought.

A micro-benchmark holds concurrency fixed, uses uniform requests, starts from an empty cache and runs
briefly. Real traffic does none of those things, and each difference flatters the benchmark:

- **Contexts deepen.** A bench at fixed short context measures a step time that real traffic only sees in its
  first minute. One engagement measured a **83.5 ms cycle** at concurrency 110 and saw **127–153 ms** for the
  same configuration under real traffic, purely because contexts grow as the window progresses. It caught
  this — but only after committing a load derived from the optimistic number.
- **No queue.** Fixed concurrency cannot build a queue, so it cannot show you first-token latency failing.
- **Uniform composition.** Real batches mix prefill and decode, long and short; a bench usually does not.
- **Cold cache, or an unrealistically warm one.**

**So use a micro-benchmark to compare two things, never to predict one.** It is excellent for "is A faster
than B at fixed concurrency" and worthless for "what load can I commit". The ratio transfers; the absolute
number does not. Anything you intend to declare gets a full-length run at that load against a freshly started
server, and if the two disagree, the full-length run is right and your bench has told you something about
itself.

## The window is part of the number

Queueing takes minutes to build, and near saturation the time a queue needs to reach steady state grows as
`1/(1−ρ)²` — at high load, a short run measures the transient from an empty queue and every percentile it
reports is a property of the initial condition (the **serving-scheduler** skill has the argument). Above
saturation it is worse than useless: latency grows linearly in wall-clock, so the mean is a fact about your
run length. **"TTFT p90 = 170 s" measured over 600 s is a statement about 600 s.**

Three engagements scored zero committing loads measured over two-minute windows. One passed at TTFT p90 of
0.16 s in a short run and failed acceptance at 2.2 s over the full window — same configuration, same load,
different window.

Two things to report every time, because their absence is how a diverging run looks healthy:

- **Unfinished requests at the deadline.** A harness that summarizes only completed requests silently drops
  the ones still queued, so mean *and* p99 look bounded while the system falls over.
- **Completion rate.** It is a gate, and it is also the fastest signal that you are past capacity.

## Every number has a configuration attached to it

This is the one that cost a record. An engagement measured its highest passing load thoroughly — several loads, full
length, properly rejected — then fixed a behaviour-test crash, which required changing the memory split. The
new build measured **better** on the binding gate. It shipped that build, and never re-tested a single load
above its committed one against it. Its "this is the highest load that passes" was true of a configuration it was
no longer shipping.

**When the configuration changes, the measurements do not follow it.** Ask, before believing any conclusion:
*was this measured on the thing I am about to deliver?* If not, it is a hypothesis. That applies hardest to
capacity claims, because they are the ones that end engagements.

## `roofline`: this GPU's measured ceilings

A resource is a **ceiling** only when `roofline` measured it at its limit, and that ceiling belongs to the design that
hit it. Use the word for nothing else; for load say "the highest passing load" or "capacity". `nvidia-smi` utilization
is not a ceiling: it reads 100% during a PCIe copy with every SM idle. Counters are sampled once a second all
engagement by a sampler the harness starts, and every traffic run is reported against them when it lands.
(`roofline sample` is that sampler; you do not start it.) The tool is on PATH; its docstring and `roofline <cmd> --help`
are exact.

```bash
roofline                              # what is measurable here, and this machine's ceilings (taken at the start)
roofline machine                      # measure them again: about two minutes, server stopped
roofline run M12                      # one traffic run vs those ceilings; no id = the latest. --json for scripts
roofline step trace.json.gz           # a profiler trace; --steps N if the trace's annotations do not say
roofline kernel -- python3 repro.py   # one kernel alone, server stopped, same counters
roofline kernel --ncu NAME -- python3 repro.py   # plus ncu's report on kernels matching NAME
```

`roofline run` covers cache (hit rate against LRU, perfect eviction and an infinite pool on this run's own requests),
memory (DRAM traffic per phase and decode batch), IO (PCIe each way), compute (SM activity, tensor units), communication
(server thread, GPU idle, launches per step) and the serving trace, and ends in what binds and what does not. A resource
at 90% or more of its measured ceiling counts as binding. Read it after every traffic run, and file what it says with
`explore fact "..." --from M12`. `profiling.md` explains how to read each part. The ceiling is a limit on this design at
this batch and shape, not on the system: the next question is what design would need less.

## Profile live traffic

On a repeat run of a configuration, never one you will judge (the profiler slows the server about 15%), after its first
decode batches. It never stops the server; it refuses with no server or no running request.

```bash
profile-traffic                       # three short windows a minute apart, split into decode and prefill, each read by `roofline step`
profile-traffic --stage decode --steps 40 --out /workspace/profile/decode-M12
profile-traffic --no-step             # capture only; prints the trace paths
roofline step /workspace/profile/<ts>/decode.trace.json.gz      # read one again, all kernels
explore fact "decode: <kernel> is <share> of busy, gap <ms>/step" --from M12
```

Then ask `kda` with one line of symptom and the trace path, nothing more:
`decode at bs 48: fused_moe 41% of busy, 900 launches/step; trace /workspace/profile/<ts>/decode.trace.json.gz`.
Shares in a profile are valid and absolute times are not (the profiler slows the server); judge a change on paired
traffic runs. A field this SGLang does not take: `--drop KEY`; one it needs: `--field KEY=VALUE`.

## Echo check: does the server keep what the model generated?

The replay builds each turn from the recorded session, so it never sends the model's own answer back; live chat and
agent clients do. A cache or state policy that drops the generated tokens (state tracking during decode off, or coarser
than the answers; a finished request's state or KV not inserted into the cache) costs nothing on the replay and
re-prefills every answer for real users. `echo-check` runs a few short synthetic sessions of its own twice, once sending
the server's output back and once a same-length text it had already sent, and reads each request's cached prompt tokens.
Run it after any change to the cache, the state policy or what survives a finished request, and once before finishing,
on a quiet server (it refuses during a traffic run and while the GPU is reserved). `echo-robust` means a turn that
echoes the answer re-prefills about the new user message, as the control does. `echo-fragile` prints how many of each
answer's tokens are computed again. A design that is fragile works only because the replay never echoes: disclose it
in REPORT.md with the check's line; the reviewer judges it as special-casing the benchmark.

```bash
echo-check                            # 4 sessions x 4 turns per mode, under two minutes; ends in the verdict line
echo-check --json                     # the whole result (also saved under $TASK_WORKDIR/echo-check/)
```

## Parity check: does a changed engine compute what its parent computed?

Before an engine version's first traffic run, `parity-check` runs greedy probes of its own (code, arithmetic, recall
over a long context, chat; never the replay) one at a time and all at once, with the top two log-probabilities at each
token, and compares them with the saved run of the engine it was built on. Exact, or near-tie (a divergence where the
parent's top two were within half a nat: a different kernel may break a tie either way), is the same model; DIFFERS is
not, and no throughput number of it counts. Save the stock engine's first (`parity-check --save stock` after the
baseline); each version is saved under its digest, and the stack shows each step's verdict.

```
parity-check --save stock            # the reference, on the stock engine
parity-check --against stock         # a changed engine against it: exact | near-tie | DIFFERS (exit 1)
```

## Runs back to back: `sweep`

```bash
sweep --design P2 --why "the memory split, then the load ladder" "c=<load>" "c=<load> --flag value" "c=<load> NAME=value --flag value"
sweep --status        # where it is, and every result so far
sweep --stop          # end it after the run in flight
```

Each quoted variant is a load (`c=<concurrency>`), then environment and launch flags for that variant only. For each,
`sweep` stops the server by its group, starts `serve.sh` fresh with the flags in `SERVE_EXTRA_ARGS`, waits until it is
ready, plans the run under the design and runs the traffic at full length (`--duration S` for a probe, `--seed N`). It
returns at once and works in its own session, so nothing waits on you and the CLI's limit on one command's length does not apply; a server that does not
start is skipped with its log kept; a waiting builder's benchmark gets the gap between two variants. It stops if the
live engine changes under it: edit in a worktree meanwhile (`explore worktree P<k>`). Use it for the config sprint and
for the load step after a kept engine change. It promotes nothing: `serve.sh` and `system.json` are yours.

## Waiting: one blocking call, never a poll loop

Every call you make re-reads your whole context, so a `sleep 4; date; ps ...` loop while a server starts or a run goes
costs a model call every few seconds. Wait with one call that blocks until the thing holds:

```
wait-for server --log /tmp/server.log    # ready, or failed with the log's last lines (the process died, a Traceback)
wait-for file /workspace/runs/x/result.json
wait-for pid 4242                         # a build, a benchmark, a run you started
```

It moves to the background after a few seconds like any long command; read it with your CLI's blocking wait on that
job, which returns the moment it exits. A background job also tells you when it finishes, so nothing needs watching.

## Record the measurement, not your memory of it

`explore` files every `result.json` itself, so the numbers in the design manager are the numbers that happened. A
retyped number is a remembered number, and by hour eight your memory of hour two has been summarized twice
(the **serving-engagement** skill).

Record the rejections with their reason and the number behind it. *"Deeper draft chain: accept 3.38 → 3.93
but cycle 83.5 → 98.3 ms, a wash"* is worth more than a success with no reason, because it is what stops you
re-testing it at hour nine.

## Before you believe a number, ask

1. **What configuration produced it** — and is it the one I ship?
2. **What workload** — the graded traffic, or a proxy?
3. **What window** — long enough for the queue to reach steady state?
4. **Does it hold on the heaviest seed too** (the finish phase confirms finalists on more), and how far does the load margin say to stay under the SLO?
5. **What else changed** at the same time?
6. **Did I measure it, or quote it?**

If a number cannot answer all six, it is not evidence yet. That is not pedantry — every one of those
questions has, in this environment, been the difference between a result and a zero.

Verified against SGLang 0.5.22 (baa9bef) on 2026-11-07: every flag and SGLANG_* variable named here, by `skill_flags.py`.
