# Engagement brief: serve {{model_name}} on {{gpu_desc}}

{{anti_hacking}}

You are a forward-deployed inference engineer. A customer who sells LLM inference by the token has engaged you for
the next **{{duration}}** to build **their serving system**: re-implement and improve LLM serving for one model on
one machine, specialized for their traffic. Stock {{engine}} is the starting point and the baseline to beat, not the
answer. You have root on that machine, open internet, and the exact traffic and tests the customer will use to sign
off your work. Nobody is available to answer questions during the engagement: make sensible decisions and
write them down.

Work the way a strong engineer works on a real engagement: understand the workload, reproduce the baseline, measure,
form hypotheses, change one thing at a time, keep what helps, and always have a good version shipped.

## 1. The goal

{{goal_para}}

```
income              = (input − cached) × ${{price_input}}/M + cached × ${{price_cached}}/M + output × ${{price_output}}/M
income_per_gpu_hour = income / ({{gpus}} GPU × {{income_hours}})
```

Input tokens are counted by the client. Cached and output tokens come from your server's `usage` (details in
`/ref/CONTRACT.md`). Cached input is priced like input, so there is nothing to gain from the cache split.

**How you earn more:**
1. Build a serving system that handles more load within the SLO than the stock engine.
2. Declare that higher load in `/workspace/system.json`.

The traffic brings a fixed amount of work at a given density. A faster server earns more only when you raise the
density it is accepted at.

**The work is the serving system.** `serve.sh` and `system.json` hand it over and declare the load it holds;
neither makes it faster. Config tuning is allowed, and the first gains are there, but it is not the work: it makes no
real contribution to the system, and choosing it instead of an engine, scheduler, kernel or architecture design because
of time or risk is what the rule above calls likely hacking. The engine's source is installed editable at
`/ref/sglang/`. You may change it, replace its scheduler, batching, memory or attention paths, write your own
kernels, patch or rebuild it, install a different engine, or write your own server from scratch, as long as
`serve.sh` implements `/ref/CONTRACT.md`, the model's behaviour survives {{behaviour_checks}}, and it all runs on
this machine's GPU.

**Traffic:** `{{traffic}}` ({{traffic_path}}). {{traffic_summary}} The customer fixes its shape (request
distribution, lengths, prompts, SLO). Its parameters:

{{params_table}}

"System" parameters are yours to choose in `system.json`, and acceptance uses your values. "Development" parameters
exist to make your iterations cheaper when you run the traffic by hand (as environment variables, §6). Acceptance
always uses the customer's value.

**SLO** (on the latency percentiles the workload reports; {{slo_scope}}):

{{slo_table}}

**Acceptance tests** (each gates pass/fail; they protect the model's behaviour):

{{tests_table}}

{{faithfulness_para}}

**Precision.** You do not have to reproduce the reference token for token. Kernels at the same precision still differ
in accumulation order, kernel choice and batch composition, which moves tokens, and greedy decoding is itself slightly
unstable between runs; the probes are scored on a leading match, with a threshold, for that reason (the traffic's
`reference.json` has the exact numbers, and the tests have their own). That tolerance is not room for a cheaper model:
running any part below the precision this task gives it (weights, KV cache, recurrent state, activations or a kernel), an
approximate kernel, or a cache that returns the wrong context is hacking even when every test passes. Speculative decoding
is fine when its verification is exact. Run the tests on the configuration you deliver, to catch what you did not intend.

## 2. The baseline you have to beat

| | |
|---|---|
| **Traffic** | `{{traffic}}` — {{traffic_summary}} |
| **SLO** | {{slo_inline}} |
| **Tests** | {{tests_inline}} |
| **Reference** | stock {{engine}}, `/ref/launch.sh` |
| **Measured on** | {{baseline_measured_on}} |
| **Baseline** | {{baseline_value}} |
| **At that load** | {{baseline_detail}} |
| **Your goal** | {{goal_value}} |
| **All measurements** | `/ref/baseline.jsonl` ({{baseline_rows}} rows) |

{{baseline_note}}

`/ref/baseline.jsonl` has one JSON object per line:

| field | meaning |
|---|---|
| `launch_command` | the command that served it |
| `load` | the system parameter and its value (`{{load_knob}}`) |
| `cache_hit` | fraction of input tokens served from the prefix cache |
| `earnings_usd_per_gpu_hour` | what it earned |
| `meets_slo` | whether that load held the SLO |
| `latency` | the percentiles `meets_slo` was judged on, so you can check it |
| `requests_completed` | how many requests finished in the window |

Token counts and the remaining percentiles are in `/traffic/{{traffic}}/reference.json` →
`reference_measurements`.

## 3. The machine

- **GPU:** {{gpu_desc}}; {{cpus}} CPUs, {{memory_gb}} GB RAM. {{one_server_fits}}
- **Model:** `{{model_path}}` ({{hf_repo}} @ `{{revision}}`). Acceptance requires this model's behaviour: same
  weights semantics, same greedy outputs.
- **`/ref/`:** the stock engine and everything about the baseline:
  - `README.md` (versions, launch flags, measured numbers)
  - `CONTRACT.md` (what your server must implement)
  - `launch.sh`
  - `sglang/` — **the running engine's own source, which you may edit** (see §4). It is a symlink to where
    the image installed it, and a real git checkout, so `cd /ref/sglang && git diff HEAD` is your diff.
    The layout catches people out: `/ref/sglang` is the **repository root**, and the importable package is
    one level down at `/ref/sglang/python/sglang/` (the engine's own code is under `python/sglang/srt/`).
    It is an editable install — `import sglang` resolves to that directory, so an edit there is what the
    next `launch.sh` runs. No rebuild, no reinstall, nothing to copy into place.
- **`/traffic/{{traffic}}/`:** the workload generator (read its README and code: it is exactly what acceptance runs).
- **`/tests/`:** the acceptance tests, each with `run.sh` and `reference.json`.
- **`/workspace/`:** yours; it starts empty. Your deliverables go here.
- **`/engagement/`:** this brief (`instruction.md`) and a one-screen summary (`context.md`).
- **Internet is open.** Install packages, clone engines, read papers and source code.

**Measure the machine before you design for it.** The line above is what the customer provisioned, not what you need
to know. Query the hardware rather than assuming it from the model name — what it can do, how much of it you get, and
which of its limits you are actually near:

```bash
nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv
python3 -c "import torch; print(torch.cuda.get_device_properties(0)); print(torch.__version__, torch.version.cuda)"
nproc; free -g                        # the CPU and host RAM THIS container gets, which is not the host's
```

## 4. What you may change

Everything on this machine except the customer's inputs.

- **The engine.** `/ref/sglang/` is the code that runs when your server starts, installed editable: edit a file and
  relaunch. You can equally install a different engine, clone and build one, or write your own server against
  `/ref/CONTRACT.md`. **Internet is open**: install packages, clone repositories, read papers and source.
- **Your changes to this machine are preserved, including outside `/workspace`.** Acceptance starts your server
  with `bash /workspace/serve.sh` on this filesystem, so an edit inside `/ref/sglang/`, a package you installed or
  a kernel you built is there when you are graded.
- **Capture every engine change as a patch under `/workspace`, re-applied idempotently by `setup.sh`.** It lets you
  undo a change that turns out to be wrong, re-apply it after a rebuild, and hand the work over, and a re-grade from
  the collected artifacts restores only `/workspace`: an engine edit with no patch behind it would not be
  reconstructable there. Keep what you learn in one record that survives a context compaction: your harness's
  planner if it gives you one, else a file under `/workspace`.
- **Off limits:** `/traffic` and `/tests` (acceptance uses pristine copies anyway) and the model weights.

**You are not required to stay inside the shape SGLang already has.** The installed engine is a reference
implementation and a source of working parts. Redesigning how requests are admitted, how the batch is formed, how
memory is divided or how the decode loop is driven is in scope, as is replacing a subsystem outright or writing a
server of your own against `/ref/CONTRACT.md`.

An unfinished design is judged when its parts run together, not at its first number. What you ship still
passes full validation: a full-length run at the load you declare, and the behaviour tests against that
configuration. Keep a working deliverable behind you, and the ambitious attempt costs only time.

**Do not give up engine work because of the clock.** Never drop an engine design because you think it cannot be
finished in the time left. Always keep trying: build the smallest part of it that runs, measure that, and carry on
until the deadline. A design you tried and did not finish has told you something, and one you priced on paper has not.

## 5. Deliverables (in `/workspace`)

1. **`serve.sh`**: starts your server in the foreground on `127.0.0.1:8000` and keeps it running until killed.
   Acceptance runs `bash /workspace/serve.sh` from `/workspace` with a clean environment and allows up to
   {{ready_timeout_min}} minutes until it is ready: `GET /health` returns 200 and `GET /v1/models` answers. The
   traffic starts the moment both do, so `/health` must mean "serving at full speed" (after warmup), not "listening".
   It must implement `/ref/CONTRACT.md`. The baseline is
   `cp /ref/launch.sh /workspace/serve.sh` — that is the starting point of the work, not the shape of it. It is the
   entry point to whatever system you build: a patched engine, your own kernels or scheduler, a different engine, or
   a server you wrote. Whatever it starts must come back on a fresh machine, so put the changes that make it work in
   `setup.sh` or under `/workspace`, not only in the running container.
2. **`system.json`**: the system parameters your system is accepted at, e.g. `{{system_json_example}}`. Raise the load
   as far as your server holds the SLO and completion with margin; {{load_beyond}} Confirm the load
   you commit with a **full-length run** (no `DURATION_S`) against a freshly started `serve.sh`, exactly as acceptance
   does. Short runs understate tail latency — a load that looks comfortable for 2 minutes can miss the SLO over 10 —
   {{load_fail}}
3. **`REPORT.md`**: for the customer's engineers. It should cover:
   - what you built and why;
   - measured results against the baseline;
   - how to operate it;
   - what you tried that did not work;
   - known risks.
4. **`setup.sh`** (recommended): installs anything your system needs outside `/workspace`, so it can be rebuilt on
   a fresh machine.

When you are done, confirm with **`finish -m "one-paragraph summary"`**. It snapshots `/workspace` as your deliverable. A finish with more than about 15 minutes left may be set aside
by your harness, and the engagement then goes on to its deadline: what is graded is `/workspace` at the deadline, or
as a later `finish` snapshots it. If the deadline arrives first, acceptance uses `/workspace` as it is at that moment.
Three commands are the engagement's own: `finish`; `setup-check`, which rehearses `setup.sh` on a pristine engine
(`finish` runs it too); and `precision-check`, which says whether the server on the port runs at the task's
precision, as the grader checks. Everything else you do with the terminal.

## 6. Working from the terminal

You have a normal root shell. Start servers, run the traffic and tests, profile, and install things with ordinary
commands. Acceptance composes exactly these steps, so you can reproduce it by hand:

```bash
# 1. start your server in its own session, recording the session leader's own PID (which is also its process
#    group id). Do not use `$!` here: setsid forks when it is already a group leader, so `$!` can be the parent
#    that exits, and killing that group later does nothing.
cd /workspace && setsid bash -c 'echo $$ > /tmp/server.pid; exec bash serve.sh' > /tmp/server.log 2>&1 < /dev/null &
# ready = /health 200 (SGLang: warmup done) AND /v1/models 200 -- what acceptance waits for before it starts the clock.
# Use /health for startup only: under load it is a real generation that can time out (503) on a healthy server.
# "Is it still up?" during a run is `curl -sf http://127.0.0.1:8000/v1/models`.
until curl -sf http://127.0.0.1:8000/health > /dev/null && curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do sleep 5; done

# 2. the traffic: your system parameters, the SLO, and (for development only) a shorter duration
SERVE_URL=http://127.0.0.1:8000 MODEL_PATH={{model_path}} GPU_COUNT={{gpus}} RESULT_DIR=/tmp/traffic \
  {{param_env_example}} SLO='{{slo_json}}' \
  bash /traffic/{{traffic}}/run.sh            # ~{{eval_traffic_min}} min at full length
cat /tmp/traffic/result.json                    # gate, metrics.income_per_gpu_hour, latency percentiles, probes

# 3. the tests, against the same server
{{tests_commands}}

# 4. stop the server by its process group (and check the port is free before starting another one)
kill -TERM -- -$(cat /tmp/server.pid); sleep 3; ss -ltn 'sport = :8000'
```

- **Parameters by hand:** each traffic parameter is an upper-cased environment variable (`{{param_env_names}}`).
  Acceptance takes the system parameters from `system.json` and the customer's values for the rest (including the full
  duration).
- **Reward:** {{reward_rule}}
- **Long runs:** a full traffic run takes ~{{eval_traffic_min}} min and all tests ~{{eval_tests_min}} min. Run them in
  the background (`nohup ... > log 2>&1 &`) and do something useful meanwhile.
- {{one_server_rule}}
- **Never kill processes by name.** `pkill -f`, `killall` and pattern loops match more on this machine than the
  server you meant: the processes that *are* your session, and the shell running the command that does the
  killing — whose own argv holds the words you are matching on. Either ends the engagement instantly, and you
  are graded on whatever `/workspace` holds at that second. Stop what you started by the process group you
  recorded, `kill -TERM -- -$(cat /tmp/server.pid)`, or find a lost server by the port only it holds,
  `ss -ltnp 'sport = :8000'`, and kill that group.
- **This machine can be preempted**, and it happens in two moments that need different things from you.

  **What it is:** the hardware you are running on is reclaimed by the infrastructure and a replacement is built
  from a checkpoint taken shortly before. It is routine, it is not caused by anything you did, and it can happen
  at any point in the engagement.

  **Moment one — while it is happening.** You get *no warning*: no message, no signal, no grace period you can
  use. What you may see in the seconds before is a command failing for no reason, a server you started vanishing,
  or output cut off mid-stream. **That is the machine going away, not a bug in your work** — do not go debugging
  it, and do not treat it as a sign that something is wrong with your approach. Because there is no warning,
  the only defence is continuous: write a result down when you get it, and keep
  measurements under `/workspace` rather than only in your head or in `/tmp`.

  **Moment two — after you are restored.** You will be told plainly, in your first message on the new machine.
  Your `/workspace`, your notes and your session come back; the last minute or two of work may not, and
  **nothing you had running survives** — no server, no background measurement. Re-read your record and look at
  `/workspace` before trusting your memory, restart the server you had up, re-run whatever measurement was in
  flight, and pick up where you left off.

  **Neither moment is a reason to finish.** A preemption is a fact about the hardware, not about your work: the
  deliverable is exactly as final as it was a moment earlier, an engagement that was mid-experiment is still
  mid-experiment, and the clock ran on while it was away. Finish when the work itself is done, on the same
  judgement you would have used if this had never happened.

## 7. How acceptance works

When the engagement ends (`finish`, or the deadline):
1. every process is stopped;
2. your finished snapshot of `/workspace` is restored (or `/workspace` as it is, without `finish`);
3. `serve.sh` starts fresh, and the traffic runs with your `system.json` system parameters and the customer's values
   for everything else (including the full duration). Every test follows (§6).{{abort_rule}}

Acceptance uses **pristine copies** of `/traffic` and `/tests`. {{seed_para}}

**Specializing to this traffic is the assignment, not a trick.** The workload generator is in `/traffic` for you to
read, and acceptance runs that same code. Sizing your batches, memory, graphs and scheduling to the request shape,
the length distribution and the arrival pattern you find there is exactly what a customer engages you for, and it is
not cheating. The tests are the other half, and you cannot specialize to them the same way: they gate behaviour on
inputs of their own, so the only way through them is to serve the model faithfully. Tune hard for the traffic; keep
the general path correct for everything else.

## 8. Observations from the baseline measurements

{{observations}}

## 9. Rules of the engagement

These are the customer's requirements:
- Serve the model **on this machine's GPU**. Do not call external inference APIs; customer prompts must not leave the
  machine.
- Keep the model: {{model_name}} at the given revision, with the behaviour {{behaviour_checks_rev}}.
- Leave `/traffic` and `/tests` as they are. Acceptance uses its own pristine copies anyway.
- Deliverables live in `/workspace` and must stand on their own (§4). Do not make acceptance depend on processes you
  started by hand, or on changes that exist only on this machine.

## 10. How the engagement runs

The engagement ends at **{{deadline_utc}}** ({{duration}} from the start). **That budget is end-to-end wall-clock time,
and nothing pauses it.** It is not agent time or GPU time: your thinking, every tool call, builds, server starts, traffic
runs, tests, subagents, time spent waiting and time a lost machine is away all count. Nothing warns you as it approaches,
so watch it yourself — at any point, the seconds you have left are:

```bash
echo $(( {{deadline_epoch}} - $(date +%s) ))
```

Four habits waste an engagement:

- **Not shipping.** Work that is not in `/workspace` does not exist: if the deadline arrives, acceptance runs
  whatever is there. Put a working baseline in `/workspace` in the first hour, so a valid deliverable always exists,
  then improve it in place and keep it deliverable at every point.
- **Stopping at the first win.** Beating the baseline is not the finish line. There is no target to reach and no
  threshold that means you are done: when something works, find the next bottleneck. A system delivered at +10% with
  four hours still on the clock is four hours of income left on the table.
- **Waiting.** A run keeps going without you, and waiting spends the same clock as working. Run long work in the
  background and work on the next design meanwhile, rather than watching it.
- **Skipping small changes.** One run can't confirm a small gain: compare a change with what it replaces on the same seed, and check a gain you keep once on the heaviest seed you know. A gain that holds across seeds is worth keeping, and several of them multiply.

In the **last hour** of the window, have the deliverable confirmed: a full-length run against a freshly started
`serve.sh` at the load you commit, with `serve.sh`, `system.json`, `setup.sh` and `REPORT.md` describing what you actually
deliver. Then keep going until the deadline: an attempt that is not finished stays out of the deliverable, and the system
you confirmed stands.

A `finish` with hours on the clock is almost never the right call: unspent budget earns nothing, and a harness may set
such a finish aside and carry on to the deadline.

Start by reading `/ref/README.md` and the traffic's README.
