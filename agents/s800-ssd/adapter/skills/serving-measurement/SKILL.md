---
name: serving-measurement
description: "Load before acting on a number: judging a change against its parent (one paired seed, `paired_compare.py` with a bootstrap interval and a repeat), choosing a load (`steady.py`, the traffic run's window, the margin), when a profile is due (`profile-traffic`, `roofline run|step|kernel|machine`, nsys, ncu, py-spy, `/metrics` with the device timer; depth in profiling.md), before an engine version's first run (`parity-check`, `echo-check`), and to run variants unattended (`sweep`, `--race`) or wait without polling (`wait-for`). Symptoms: a gain that does not repeat, a screen (a short window) that wins and a full-window run that loses, percentiles that rise with the window, a trace whose times disagree with the run, a GPU that reads busy while income is flat. Ends with an index of every skill's scripts by the signal each reads."
---

# Measuring a serving system so a design is decided on numbers

cost: about 8.5k tokens to read; a profile costs one repeat run; `roofline run`, `paired_compare.py` and `steady.py` take seconds.
skip when: the number you will act on is already a full-window traffic run paired against its parent, with its paired check filed, and no profile is due.

Every decision in an engagement rests on a measurement, which makes bad measurement the most expensive thing that can
happen: it does not fail loudly, it sends the next four hours somewhere useless. More income has been lost here to
numbers that were not what they appeared to be than to any other cause.

**A number is a claim about three things: a configuration, a workload, and a window.** Strip any one of them and it
stops being evidence. Most of what follows is one of those three going missing.

## What the reward measures, and what that asks of a measurement

The traffic replays sessions on N closed-loop lanes (the load, c=N): a lane sends its next request when the one it follows has
finished (plus a recorded gap). Income is priced tokens of completed requests over a constant window:

    income/GPU-h = (uncached in x p_in + cached in x p_cached + out x p_out) / (GPUs x window_s / 3600)

Four consequences for how you measure:

- **Latency is income.** A lane that waits less sends more requests in the same window. If a lane is busy a share s of
  its time (`lanes.py`, serving-scheduler) and a change cuts its server time by a share d, the lane completes up to
  `1 / (1 - s x d)` times the work: the bound on what a pure latency change can add at that load (`income.py` in
  serving-fundamentals prints the identity and these shares for one run).
- **A failure earns 0 and can zero the run.** Report completed, failed and aborted-at-deadline counts with every income;
  a summary of completed requests hides a server that is falling over.
- **The faster server serves a different request set.** In the same window it reaches later turns with deeper
  contexts. Its unmatched TTFT p90 is taken over harder requests than its parent's; compare latency on the requests
  both runs completed (`paired_compare.py` prints this).
- **The seed fixes the workload, not the timing.** Trajectory p (a session and a start point in it) is drawn from the
  seed and p alone, so two runs on one seed send the same trajectories in the same order; what differs is how many fit
  and when each request goes out. That makes a same-seed pair the strongest comparison you have.

## Which instrument answers which question

| question, or symptom | instrument | what to read | signal |
|---|---|---|---|
| is B better than A, and by how much | paired traffic runs on one seed, then `paired_compare.py A B --repeat A2` | income ratio, its 95% interval, the repeat's distance from 1 | `run.income` |
| did the run reach steady state; is the load past the knee | `steady.py RUN`, `steady.py c4 c6 c8`, `lanes.py c4 c6 c8` | verdict steady / rising / deepening / falling; per-lane throughput | `run.ttft_p90`, `log.queue` |
| what binds in this run | `roofline run M12`, `explore map M12` | the resource at 90% of its measured ceiling; shares of request time | `hw.*`, `map.*`, `cache.*` |
| where a step goes | `profile-traffic` on a repeat, `roofline step TRACE` | gap, busy, launches per step, kernel families | `step.*`, `kernel.*` |
| which kernel family moved between two engines | `kernel_rank.py BASE --against NEW --stage decode` | ms per step by family, before and after | `kernel.*` |
| is one kernel at its floor | `kernel_roofline.py` (arithmetic), then `roofline kernel --ncu NAME -- repro` | x of floor; Speed of Light | `ncu.*` |
| does the host set the pace | `/metrics` with `SGLANG_ENABLE_METRICS_DEVICE_TIMER=1`, `stage_clock.py`; py-spy, `gil_summary.py`, `host_cpu.py` | loop stages labelled `forward_overlap="none"`; lock holders | `step.schedule_cpu`, `hw.cpu_thread`, `thread.*` |
| is TTFT queue or prefill | `metrics_delta.py before.prom after.prom`, `stalls.py RUN`, `order_sim.py RUN` | queue time against first-token time | `run.ttft_p90`, `map.warm_wait`, `log.queue` |
| does a changed engine compute what its parent computed | `parity-check --against <parent>` | exact / near-tie / DIFFERS | the gate |
| does the cache keep what the model generated | `echo-check` on a quiet server | echo-robust / echo-fragile | the after-engagement inspection's check |
| is the server ready, or did it die | `wait-for server --log /tmp/server.log` | exit 0 ready, 1 died (with the log's tail) | |
| many launch variants back to back | `sweep --design P2 "c=4" "c=4 --flag v" ...`, `--race` for a design that changes the engine | each variant's filed run | |

## Judging a change: one paired seed, then the finish phase

Judge a change by the same command, the parent and the change on the same seed. **Search on one seed** (its basis's
seed, a full-window run), each change paired with the current best. A change that beats the best there by more than the
repeat spread becomes the base, **hedged once**: one full-window run on the heaviest held-out dev seed (`explore budget`
names the seeds); the finish phase runs what serve.sh launches once more, on a dev seed the search never used, before
it ships. More seeds during the search buy confidence in a number, not a better
engine: the engine versions they displace are what moves the result. Compare per seed; a change that loses on its seed
is a measurement of that attempt. Re-measuring one configuration on one seed measures noise: leave it to the finish
phase. Never skip a change because it looks small, and do not invent a size below which a result is dismissed. A gain
that holds on every seed is a gain. Closures state their scope (seed, load, configuration, engine); other seeds and
loads stay open.

Register the paired check before the run, and file its result with the evidence `explore verify` asks for:

```bash
explore verify P7 --route load --parent M12 --metric income --target '>=5' --why "stall 36% of request time"   # short, under load:
quick-check save --as M12 --load     # on the parent's server, once: 240 s of the task's traffic at M12's seed and load
quick-check P7                       # on the design's server: the same 240 s, parity, the paired income, filed
# or a paired full-window traffic run:
explore verify P7 --route traffic --parent M12 --metric income --target '>=3' --why "decode step share 0.6; bound +5%"
parity-check --against P5-v1 --json > /workspace/parity/P7.json         # the parent's saved probes; exit 1 = DIFFERS
python3 skills/serving-measurement/scripts/paired_compare.py M12 M15 --json > /workspace/profile/P7-paired.json
explore verify P7 --result M15 --parity /workspace/parity/P7.json --profile-log /workspace/profile/P7-paired.json
```

A change local to one request (a kernel, a fused op, a draft) can be decided on paired single requests
(`--route single`): the same prompts on the parent's server and the design's, warm-up samples dropped, then
`paired_compare.py --samples A.jsonl B.jsonl --field ms --key n,L` (the format `prefill_curve.py probe` writes) gives
the median ratio and its interval; pass the medians as `--baseline` and `--candidate`. Scheduling, batching, load and
cache contention need traffic: `explore verify` refuses `single` for a patch that touches them.

`quick-check` does the single route in one command, in minutes instead of a traffic run:

```bash
explore verify P7 --route single --parent M12 --metric 'income per GPU-hour (single requests)' --target '>=3' --why "decode GEMM 40%"
quick-check save --as M12        # on the parent's server, once: the traffic's requests timed and priced, and its parity probes
quick-check P7                   # on the design's server: the same requests, parity against M12, the reward filed with explore verify
```

It sends the task's own AgentX requests (the replayer's first trajectories, each warmed by its primer, then its next
main-stream requests) one at a time, output capped so it takes minutes, the prefix cache flushed before each pass;
it prices each at reference.json's prices and files the reward, income per GPU-hour served one request at a time,
for the parent and the design on the same requests, with the per-request ratio, its interval, the parity log and
the design's patch. A metric naming prefill, TTFT or the first token compares time to the first token; one naming
decode, decode time a token. With no replayer it times parity-check's probes. A design that passes is kept
provisionally and validated on full traffic with the stack; one that misses takes no traffic run. Batching,
scheduling and contention are not in it: those designs take traffic.

### What the interval says, and what it does not

`paired_compare.py` splits each run's income by trajectory and resamples trajectories with replacement, the same draw
on both sides (a cluster bootstrap: requests of one trajectory share a context and a lane, so they are not
independent). Its interval is the uncertainty from which trajectories the window happened to hold: a proxy for "would
it hold on another draw of the traffic", not for timing noise on the same draw. That part is measured: a repeat of A
(`--repeat`) prints A'/A beside it. `--unit time --block 60` resamples blocks of the window instead (narrower, but it
treats blocks as exchangeable while contexts deepen); read both when they disagree about 1.

Worked example. M12 earns 100, M15 earns 104 on the same seed and window; the trajectory interval is 0.99 .. 1.09 over
80 trajectories, 93% of draws above 1, and the repeat A'/A is 0.995. The change beats the best by more than the repeat
spread, so it becomes the base; the interval says one seed does not settle whether it holds on others, which is what
the hedge on the heaviest seed is for. With 4x the trajectories (a heavier load) the half-width shrinks by about 2x
(it scales as 1/sqrt(units)).

**Pricing before the run.** From M12's `explore map`: decode is d = 0.6 of request time, lanes busy s = 0.9. A kernel
change that cuts the decode step by 10% cuts request time by 0.06 and lifts income by at most `1/(1 - 0.9 x 0.06) - 1`
= 5.7% at this load. Set `--target` from that bound, not from hope; when the bound is below the repeat's distance from
1, one pair cannot show it, and the paired check still runs (the policy above decides, the interval informs).

## Run-to-run spread sizes the load margin, and nothing else

This is about how far under the SLO to commit the load (system.json). It is never a threshold for judging a change;
the section above does that.

A repeat of a configuration on its seed (`paired_compare.py --repeat`) shows the spread; the hedge and the finish
phase's full-window run show how a result holds on seeds the search did not use. The spread you observe is a property
of the system and the only defensible basis for headroom. A cushion on the binding gate adopted before measuring, many
times the measured spread, gives away the income inside it; and the spread is measured per system, not assumed: one
system's runs agree closely, another's swing widely (the records' failures.md W12; `explore examples margin`).

So **derive the margin, never pick it.** Measure the spread, add a little, and if you want more, name what you are
protecting against and measure *that*. Recompute it whenever the configuration changes, and only then.

## Warm-up and readiness

A server that answers `/health` is up, not warm. What the first minutes of a traffic run's window contain, and the rest of the run does not:

- **Compilation and autotuning on first shapes.** Triton kernels compile and some backends JIT or autotune the first
  time a batch or chunk shape appears; the first prefill at a new length can take seconds. CUDA graphs are captured at
  boot (`CUDA graph begin/end` lines), so decode at captured sizes is ready; shapes outside the ladder run eager.
- **An empty cache.** The replay opens each lane with a primer (max_tokens 1, not counted) that prefills the session's
  prefix, so early requests are colder than later ones. Hit rate climbs over the first minutes.
- **Short contexts.** Each trajectory starts inside a session and its context grows turn by turn: a step at minute 2
  is not a step at minute 12.

So: wait with `wait-for server`, never a sleep; profile after the first decode batches (`profile-traffic` waits for a
running request); in a micro-benchmark drop the first calls at each shape and time the rest; read `steady.py` on any
run whose load you will commit; probe on a quiet server and `POST /flush_cache` after probes that fill the cache with
junk (`prefill_curve.py` says so). A fresh `serve.sh` per variant (`sweep` does this) means each run includes its own
warm-up, as acceptance's does: a comparison of a warm server with a cold one is two configurations.

## The window is part of the number

Queueing takes minutes to build, and near saturation the time a queue needs to reach steady state grows as
`1/(1-rho)^2`: at high load a short run measures the transient from an empty queue, and every percentile it reports is
a property of the initial condition (the **serving-scheduler** skill has the argument). Above saturation it is worse:
latency grows with wall-clock, so the mean is a fact about your run length. **"TTFT p90 = 170 s" measured over 600 s is
a statement about 600 s.** A load committed from a screen (a short window) can pass there and fail the full-window
run, and a screen overstates income, enough to turn a knob's sign (the records' failures.md W11; `explore examples
--signal run.ttft_p90`). MLPerf Inference sets a 600 s minimum for the same reason.

A percentile is also a sample. The p90 of n requests sits, with 95% confidence, between the ranks
`0.9n +- 1.96 sqrt(0.09 n)`: with 300 requests that is p86.6 .. p93.4 of the true distribution. A TTFT p90 close to its
SLO line is not settled by one run; MLPerf asks for about 24k samples to pin a p90 to 0.5 points at 99% confidence.

`steady.py RUN` prints, per 60 s block, requests sent, income, TTFT p50/p90, stream p10, mean context and in flight,
and compares the last third of the window with the middle one: `rising` (latency outgrows the context: past the knee,
or a pool that fills late), `deepening` (latency grows no faster than the context: the mix got heavier), `falling`
(income rate drops). Report every time: **unfinished requests at the deadline** and the **completion rate**.

## What a micro-benchmark can and cannot tell you

Build them. A closed-loop harness at fixed concurrency turns a ten-minute traffic run into a thirty-second question.
But it holds concurrency fixed, uses uniform requests, starts from an empty cache and runs briefly; real traffic does
none of those, and each difference flatters the benchmark:

- **Contexts deepen.** A cycle measured at fixed concurrency is shorter than the same configuration's under real
  traffic, because contexts grow as the window progresses (records: `explore examples --signal step.decode_ms`).
- **No queue.** Fixed concurrency cannot build a queue, so it cannot show first-token latency failing.
- **Uniform composition.** Real batches mix prefill and decode, long and short.
- **Cold cache, or an unrealistically warm one.**

**Use a micro-benchmark to compare two things, never to predict one.** The ratio transfers; the absolute number does
not. Anything you declare gets a full-window run at that load against a freshly started server; if the two disagree,
the full-window run is right.

## Every number has a configuration attached to it

A fix made after the load was measured (a behaviour-test crash fixed by a new memory split, say) can measure
**better** on the binding gate and still leave the "highest load that passes" true of a configuration that is no
longer shipping: a load above the committed one was never tested on it. **When the
configuration changes, the measurements do not follow it.** A variant must differ from its base measurement only by
the change: diff both launch commands and engine trees (W9). Two clients or two servers on one GPU, or a foreign job on
it, spoil every number taken meanwhile (W14): `nvidia-smi` before traffic, one server per GPU.

## `roofline`: this GPU's measured ceilings

A resource is a **ceiling** only when `roofline` measured it at its limit, and that ceiling belongs to the design that
hit it. For load say "the highest passing load" or "capacity". `nvidia-smi` utilization is not a ceiling: it reads 100%
during a PCIe copy with every SM idle. Counters are sampled once a second all engagement by a sampler the harness
starts (`roofline sample`; you do not start it), and every traffic run is reported against them when it lands.

```bash
roofline                              # what is measurable here, and this machine's ceilings (taken at the start)
roofline machine                      # measure them again: about two minutes, server stopped
roofline run M12                      # one traffic run vs those ceilings; no id = the latest. --json for scripts
roofline step trace.json.gz           # a profiler trace; --steps N if its annotations do not say; --summary PATH
roofline kernel -- python3 repro.py   # one kernel alone, server stopped, same counters
roofline kernel --ncu NAME -- python3 repro.py   # plus ncu's report on kernels matching NAME (5 launches, --set full)
```

`roofline run` covers cache (hit rate against LRU, perfect eviction and an infinite pool on this run's own requests),
memory (DRAM traffic per phase and decode batch), IO (PCIe each way), compute (SM activity, tensor units),
communication (server thread, GPU idle, launches per step) and the serving trace, and ends in what binds. A resource
at 90% or more of its measured ceiling counts as binding. File what it says: `explore fact "..." --from M12`. A
datasheet figure is not a ceiling: one GPU's BF16 GEMM read 636 TFLOP/s on a square 4096 and 29 on a tall-thin
64x2048, so measure at the shape the step uses (`kernel_roofline.py` gives that shape's floor by arithmetic).

## Profile live traffic: `profile-traffic`

On a repeat run of a configuration, never one you will judge, after its first decode batches. It never stops the
server; it refuses with nothing on the port or no running request (`--force` skips the second).

```bash
profile-traffic                       # 3 windows of 20 steps, 60 s apart, split into decode and prefill, merged per stage
profile-traffic --stage decode --steps 40 --out /workspace/profile/decode-M12
profile-traffic --windows 1 --every 120   # one window; --every spaces several
profile-traffic --no-step             # capture only; prints the trace paths
profile-traffic --field KEY=VALUE --drop KEY      # a /start_profile field this SGLang needs, or does not take
roofline step /workspace/profile/decode-M12/w1/decode.trace.json.gz    # one window again, all kernels
explore fact "decode: <kernel> is <share> of busy, gap <ms>/step" --from M12
```

The split uses the engine's `step[KIND bs=N toks=T]` spans (DECODE, VERIFY, DRAFT, EXTEND), which cover the kernels a
CUDA graph replay runs; `--with-stack` frames cannot attribute graph-replayed kernels. The profiler's cost is on the
host, per recorded op and launch, so eager regions and the gap grow more than graph-replayed kernels do: compare kernel
with kernel inside a trace, and read the gap from the device timer (profiling.md section 2), which costs less. Then ask
`kda` (the kernel subagent) with one line of symptom and the trace path: `decode at bs 48: fused_moe 41% of busy, 900 launches/step; trace
/workspace/profile/<ts>/decode.trace.json.gz`. nsys, ncu, py-spy and `/metrics`: profiling.md.

## Parity check: does a changed engine compute what its parent computed?

Before an engine version's first traffic run, `parity-check` runs greedy probes of its own (code, arithmetic, recall
over a long context, chat; never the replay), at batch 1 and all at once, with the top two log-probabilities at each
token, and compares each shape with the saved run of the engine it was built on. Exact, or near-tie (a divergence where
the parent's top two were within `--tolerance` nats, default half a nat), is the same model; DIFFERS is not, and no
throughput number of it counts. A bf16 engine's output can change with the batch, which is why both shapes are kept.

```bash
parity-check --save stock            # the reference, on the stock engine, after the baseline
parity-check                         # this engine, saved under its digest, against parity/stock.json
parity-check --against P5-v1 --json  # against the parent: exact | near-tie | DIFFERS (exit 1); 2 = refused
```

It refuses during a traffic run (the GPU reservation, or another client's requests; `--force` skips only the second);
about a minute on a warm server. Batch-dependent numerics that pass at batch 1 and drift under load (W1) are why the
batch shape exists, and why the behaviour tests run on a server that has just served traffic.

## Echo check: does the server keep what the model generated?

The replay builds each turn from the recorded session, so it never sends the model's own answer back; live clients do.
A cache or state policy that drops generated tokens costs nothing on the replay and re-prefills every answer for real
users. `echo-check` runs short sessions of its own twice: once sending the server's output back (echo), once a
same-length filler it had already sent (control), and reads each request's `cached_tokens`. Run it after any change
to the cache, the state policy or what survives a finished request, and once before finishing, on a quiet server.

```bash
echo-check                            # 4 sessions x 4 turns per mode, under two minutes; ends in the verdict line
echo-check --sessions 2 --turns 3 --max-tokens 512 --json     # also saved under $TASK_WORKDIR/echo-check/
```

`echo-robust`: an echoed turn re-prefills about what the control does. `echo-fragile` prints how many of each answer's
tokens are computed again: disclose it in REPORT.md with the check's line; the model that inspects the engagement afterwards judges it as
special-casing the replayed traffic. `inconclusive`: the control was not cached either (prefix caching off, or evicted). Keep `--max-tokens`
above twice the coarsest state-checkpoint interval, or a correct server loses an interval and reads fragile.

## Runs back to back: `sweep`

```bash
sweep --design P2 --why "the memory split, then the load ladder" "c=<load>" "c=<load> --flag value" "c=<load> NAME=value --flag value"
sweep --design P7 --race --why "engine design against the best on its seed" "c=<load>"
sweep --status        # where it is, and every result so far
sweep --stop          # end it after the run in flight (--now: that run too)
```

Each quoted variant is a load, then environment and launch flags for that variant only; they reach the server through
`${SERVE_EXTRA_ARGS:-}` at the end of serve.sh's launch line, so every variant runs on exactly the shipped base. For
each, `sweep` stops the server, starts `serve.sh` fresh, waits until ready, plans the run and runs it. With
fewer than three variants each runs the full window; with three or more it screens first (`--no-screen` runs each whole): every variant runs a short window (a
screen, which filters and is never a record), then the best screened variant that passed its gate runs the full
window, which is the record (`--duration S` is a probe, not a record; `--seed N`). It returns at once and works in its
own session; a server that does not start is skipped with its log kept; a builder's benchmark waiting for a GPU window
may take one between variants (`--no-yield` stops that). It stops if the live engine changes under it: edit in a worktree meanwhile (`explore
worktree P<k>`). It promotes nothing: `serve.sh` and `system.json` are yours.

`--race` prices a variant as it runs from the server's own log against the best earlier run on its seed and window, and
stops one behind by 10% at 40% of the window, 8% at half, 5% from 60% on. A stop can be wrong: a run stopped behind
can end ahead (records: `explore examples race`). A stopped run is no result and closes nothing; use it for designs that
change the engine, never for the finish phase's run or a repeat (`--no-race`).

## Waiting: one blocking call, never a poll loop

Never sit in a wait while work is open: `explore idle` names one quick task for it (a delivered patch to integrate, a
post-mortem, an offer to take). Every call you make re-reads your whole context, so a `sleep 4; date; ps ...` loop
costs a model call every few seconds. When you do wait, wait with one call that blocks until the thing holds:

```bash
wait-for server --log /tmp/server.log    # ready, or failed with the log's last lines (exit 1); --pid PID --port P
wait-for file /workspace/runs/x/result.json
wait-for line /workspace/runs/x.stages 'tests done'   # a line matching the pattern; --new: only lines from now
wait-for pid 4242                         # a build, a benchmark, a run you started
wait-for file <sweep's .done path> --max 7200   # the default --max is 1800 s; exit 3 when it runs out
```

`server` reports a crash soon after it happens: the launch process gone for 10 s, or a Traceback, out-of-memory or
fatal line with no answer 30 s later. It moves to the background after a few seconds like any long command; read it
with your CLI's blocking wait on that job.

## Record the measurement, not your memory of it

`explore` files every `result.json` itself, so the numbers in the design manager are the numbers that happened.
Record the rejections with their reason and the number behind it: *"Deeper draft chain: accept 3.38 -> 3.93 but cycle
83.5 -> 98.3 ms, a wash"* is what stops you re-testing it at hour nine. Keep traces, scrapes and reports in
`/workspace/profile/`, named after the run.

## State of the practice

- **Pair, and measure the noise you cannot pair away.** Duet benchmarking runs the two artifacts at once on one
  machine so interference hits both (Bulej et al., ICPE 2020); one GPU cannot host two servers, so here the pair is the
  same seed back to back on a fresh server each (`sweep`), and a repeat measures what remains.
- **Repeat where the variance arises.** Kalibera and Jones (ISMM 2013) show variance enters at several levels (build,
  process start, iteration) and that repetition belongs at the level that carries it; a fresh `serve.sh` is a level
  here (memory layout, graph capture, autotune picks), which is why a repeat restarts the server. Report a ratio with
  a confidence interval (their 2012 report; the bootstrap itself is Efron 1979).
- **Setup changes that look innocent bias results** (Mytkowicz et al., ASPLOS 2009): run order, a warm page cache for
  the weights, another tenant on the GPU. Pair on everything you can hold equal.
- **Duration and sample count are part of validity.** MLPerf Inference: 600 s minimum, tail percentiles from enough
  queries to bound them, an early-stopping penalty for runs with few.
- **Per-request averages hide stalls.** Etalon (arXiv 2407.07000) scores each token against a deadline, because TTFT
  and mean inter-token time miss a stream that stalls mid-answer. The replay's stream rate is `(out - 1) / (t_last -
  t_first)` per request: a stall is averaged inside it. `stalls.py` finds requests whose stream overlapped others'
  prefill. Tools disagree on definitions (NVIDIA's benchmarking guide: TTFT includes queueing; inter-token latency
  excludes the first token in some tools): use the replay's own.
- **Profilers have their own physics.** nsys traces a CUDA graph as one range unless `--cuda-graph-trace=node` (more
  overhead); NVTX ranges inside a captured graph are not emitted; ncu locks clocks and flushes caches between replay
  passes; py-spy samples from outside the process. Each is in profiling.md with the flags that undo it.

## Failure modes

The W ids are rows of the records' [failures.md](../../records/failures.md).

- A screen or a probe taken as a record (W11); a load chosen on light sessions (W2): `steady.py`, full-window runs.
- A variant on a base other than its own (W9); a flag the build never reads (W15): `grep -rn` the field first.
- A profiled run, or one beside another job, read as an income (`explore` marks the first `profiled`; W14).
- Unmatched percentiles compared across servers that served different requests: use the matched set.
- Absolute times from a trace or an ncu report set against a run's step time.
- `nvidia-smi` utilization read as headroom, or a datasheet figure as a ceiling.
- A margin picked before the spread was measured.
- A changed engine's throughput counted before `parity-check`; a cache change shipped without `echo-check`.

## Before you believe a number, ask

1. **What configuration produced it**, and is it the one I ship?
2. **What workload**: the graded traffic, or a proxy?
3. **What window**: long enough for the queue to reach steady state (`steady.py`)?
4. **Paired against what**, with what interval and what repeat (`paired_compare.py`)? Does it hold on the heaviest seed?
5. **What else changed** at the same time?
6. **Did I measure it, or quote it?**

## Scripts by the question they answer

Every skill's scripts, in the `scripts/` folder beside its page (`skills/<skill>/scripts/NAME`); each docstring
(`python3 NAME --help`) has its exact inputs. No GPU for any of them unless the row says "probe".

| signal or question | script | reads |
|---|---|---|
| `run.income`: is B better than A, with an interval | serving-measurement/paired_compare.py | two runs' details.json (or `--samples`) |
| steady state, divergence, deepening mix | serving-measurement/steady.py | details.json, one or a ladder |
| the income identity, closed-loop law, ceiling per share | serving-fundamentals/income.py | result.json + details.json |
| config sprint variants (memory, cap, graphs, chunk) | serving-engagement/config_sprint.py | boot log, a run |
| `map.decode`, `hw.decode_step`: the decode share split, C(B) | serving-decode/decode_split.py | details.json, `roofline run --json`, a trace |
| `map.cold_prefill`, `step.prefill_ms`: prefill curve T(n, L) | serving-prefill/prefill_curve.py | probe (quiet server) or samples |
| `run.ttft_p90`, `log.queue`: queue vs prefill on the server | serving-scheduler/metrics_delta.py | two /metrics scrapes |
| `map.warm_wait`: what a queue order could save | serving-scheduler/order_sim.py | details.json |
| `run.decode_p10`: streams stalled behind prefill | serving-scheduler/stalls.py | details.json |
| the load knee, the price of latency per lane | serving-scheduler/lanes.py | details.json, several loads |
| scheduler timeline, retractions, pool use | serving-scheduler/schedlog.py | server log |
| step-time model, the chunk that fits a budget | serving-scheduler/stepfit.py | server log at interval 1 |
| `run.cache_hit`, `map.thrash`, `cache.policy_loss` | serving-cache/reuse_distance.py | details.json, sessions file |
| `log.kv_pool`, `log.state_pool`: where memory went | serving-cache/pool_headroom.py | server log |
| bytes per KV token and per state | serving-cache/kv_bytes.py | config.json |
| `cache.capacity_loss`: would a host tier have kept it | serving-cache/tier_sim.py | details.json |
| `hw.pcie`: load back or recompute | serving-cache/breakeven.py | boot log, rates |
| what the host tier did | serving-cache/hicache_metrics.py | two /metrics scrapes |
| `kernel.*`: families by time, before and after | serving-kernels/kernel_rank.py | trace or nsys CSV |
| `ncu.*`: a kernel's floor at the served shape | serving-kernels/kernel_roofline.py | shapes, machine.json |
| which backend each layer family runs | serving-kernels/kernel_backends.py | /server_info, log |
| `step.small_kernels`, `kernel.*_glue`: what fusion can act on | serving-fusion/fusion_price.py | trace |
| `log.graph_share`: graph padding and eager steps | serving-fusion/graph_padding.py | server log |
| `step.busy`, `kernel.*`: time by layer type vs its floor | serving-specialize/layer_share.py, layer_cost.py | trace; config.json |
| MoE routing skew, distinct experts per forward | serving-specialize/expert_skew.py | expert-distribution dump |
| `log.accept_len`, `step.draft`: speculation by batch | serving-speculative-decoding/spec_log.py | server log |
| draft depth worth running per batch | serving-speculative-decoding/spec_breakeven.py | acceptance + step table |
| what a lookup draft could accept | serving-speculative-decoding/copy_bound.py | level-3 request log |
| `step.schedule_cpu`, `hw.cpu_thread`: loop stages | serving-runtime/stage_clock.py | two /metrics scrapes (device timer) |
| `thread.scheduler`, `thread.tokenizer`: lock holders | serving-runtime/gil_summary.py | py-spy raw profile |
| cores per thread, cgroup throttling | serving-runtime/host_cpu.py | /proc, cgroup |
| interpreter GC pauses | serving-runtime/gc_pauses.py | server log (SGLANG_LOG_GC=1) |
| the frontend's per-chunk and per-prompt cost | serving-runtime/frontend_cost.py | this CPU |
| a signal's searches; an upstream PR's distance to the pin | serving-research/research_queries.py, pr_drift.py | the catalogs; a diff |

## Retrieve more

```bash
techniques --signal run.income                                     # what moves the reward, any skill
techniques --signal step.busy ; techniques --skill serving-runtime  # host-side losses a measurement points at
refs grep "start_profile|profile_by_stage|num_steps" --repos sglang,vllm
refs grep "cuda_graph_trace|cudaProfilerApi|capture-range" --repos sglang,vllm,trtllm
refs grep "goodput|fluidity|request_goodput" --repos vllm,sglang
prsearch search "metrics device timer" --repos sglang
prsearch search "profiler cuda graph" --repos sglang,vllm --state merged
grep -o 'name="sglang:[a-z_]*"' /ref/sglang/python/sglang/srt/observability/metrics_collector.py | sort -u
grep -n "log_requests\|enable_metrics\|decode_log_interval\|export_metrics_to_file" /ref/sglang/python/sglang/srt/arg_groups/fields/observability.py
grep -n "SGLANG_ENABLE_METRICS_DEVICE_TIMER\|SGLANG_TORCH_PROFILER_DIR\|SGLANG_PROFILE_WITH_STACK" /ref/sglang/python/sglang/srt/environ.py
grep -n "class ProfileReq" /ref/sglang/python/sglang/srt/managers/io_struct.py
grep -n 'f"step\[' /ref/sglang/python/sglang/srt/utils/profile_utils.py
grep -n "fwd occupancy" /ref/sglang/python/sglang/srt/managers/scheduler_components/metrics_reporter.py
sed -n '/Layer-wise NVTX/,/Method 2/p' /ref/sglang/docs/docs/developer_guide/benchmark_and_profiling.mdx
```

Sources: Bulej et al., Duet Benchmarking, https://arxiv.org/abs/2001.05811 ; Kalibera and Jones, Rigorous
Benchmarking in Reasonable Time, https://kar.kent.ac.uk/33611/ ; Kalibera and Jones, Quantifying Performance Changes
with Effect Size Confidence Intervals, https://arxiv.org/abs/2007.10899 ; Efron, Bootstrap Methods,
https://doi.org/10.1214/aos/1176344552 ; Mytkowicz et al., Producing Wrong Data Without Doing Anything Obviously Wrong,
https://doi.org/10.1145/1508244.1508275 ; MLPerf Inference rules,
https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc ; Etalon,
https://arxiv.org/abs/2407.07000 ; NVIDIA, LLM Inference Benchmarking: Fundamental Concepts,
https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts ; SGLang benchmark and profiling guide,
https://docs.sglang.io/developer_guide/benchmark_and_profiling.html ; Nsight Systems User Guide,
https://docs.nvidia.com/nsight-systems/UserGuide/index.html ; Nsight Compute Profiling Guide,
https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html ; py-spy, https://github.com/benfred/py-spy ;
PyTorch profiler, https://docs.pytorch.org/docs/main/profiler

Verified against SGLang 0.5.22 on 2026-11-20: every flag and SGLANG_* variable named here, by `skill_flags.py`.
