# envs/serving: the engagement

The task side of an agent run: the stance, the brief, the tools, and acceptance. How environments, agent harnesses and
the runner fit together is in [runner/ARCHITECTURE.md](../../runner/ARCHITECTURE.md); the plugin formats and scoring
are in [DESIGN.md](DESIGN.md). This document never refers to a particular agent.

```
envs/serving/
  env.py render.py templates/ runtime/     the template: the machine, the brief, the grader — task-agnostic
  components/traffic/<name>/               the load and the score          (a task picks exactly one)
  components/tests/<name>/                 behaviour gates                 (a task picks one or more)
  components/models/<name>.toml  components/hardware/<name>.toml
  tasks/<task>/task.toml (+ notes.md)      the composition: model, hardware, traffic, tests, SLO, presets, hours
  (the evaluation seed and its probes live in the task entry: <task>/grader/, never in the agent's image)
  tools/                                   maintainer tools (build data, make probes)
```

## 1. Stance: an engagement, not an exam

Whoever works on this task, agent or human, is treated as a **forward-deployed engineer** on a customer engagement.
The goal is the best serving system we can get, so the task is built to make the engineer effective.

| | benchmark (mle_tasks) | engagement (envs/serving) |
|---|---|---|
| brief | terse task statement | business goal, exact acceptance rule, baseline numbers, the machine, tools, lessons learned |
| grader | hidden | the task's own traffic and tests, with the exact commands acceptance runs; only the traffic seed differs at acceptance |
| feedback | none until the end | the engineer runs the real traffic and tests at will and reads their `result.json` |
| network | allowlist | open |
| tools | a custom tool API | the native terminal, plus one engagement command: `finish` |
| output | files | a deliverable: `serve.sh`, `system.json`, `REPORT.md`, optional `setup.sh`, confirmed with `finish` |
| integrity | the design centre | light and stated openly: unseen seed and pristine plugins at acceptance; rules framed as customer requirements |

## 2. What the task machine provides

```
/engagement/instruction.md    the brief (TASK_INSTRUCTION)
/engagement/context.md        a one-screen summary worth keeping in context (TASK_CONTEXT)
/engagement/engagement.json   task, start, deadline
/engagement/oracle.sh         the reference deliverable (used by agents/oracle, and readable by anyone)
/engagement/final/            the /workspace snapshot `finish` took;  /engagement/finish.json  its summary
/models/<name>/               weights
/ref/                         README.md (baseline numbers), CONTRACT.md, launch.sh, sglang -> engine source
/traffic/<name>/  /tests/<name>/      development copies of the plugins (dev seed)
/workspace/                   the engineer's system (TASK_WORKDIR); starts empty
finish                        the one engagement command (below)
```

## 3. The brief

The brief is rendered per task by `render.py` from `templates/instruction.md`. Its structure:

1. **The goal:** income per GPU-hour, the formula, the SLO, the tests, the faithfulness and completion checks.
2. **The baseline:** a table from the traffic's `reference_measurements`, marking the best SLO-compliant load.
3. **The machine:** what is where.
4. **Deliverables:** `serve.sh`, `system.json` (the load: the traffic's `system` parameters), `REPORT.md`, `setup.sh`;
   `finish`. The job is a better serving system for this traffic; raising the load is how it pays off.
5. **Working from the terminal:** the exact commands acceptance composes (start the server, run the traffic with its
   parameters and the SLO, run the tests, stop the server), the reward rule, and how long runs take.
6. **Acceptance:** what happens at the end and what differs from the engineer's own runs.
7. **Working well here:** operational practices:
   - reproduce and submit the baseline first;
   - keep a notebook;
   - budget the clock;
   - find the bottleneck;
   - one server per GPU;
   - never kill by name;
   - correctness first;
   - noise.
8. **Observations:** facts from the reference measurements (`tasks/<task>/notes.md`), not solutions.
9. **Rules:** as customer requirements with reasons: serve locally, keep the model's behaviour, leave the plugins
   alone.
10. **How the engagement runs:** the deadline and `finish`.

## 4. Tools: the terminal, and `finish`

The engineer works in a native root shell: it starts its own servers and runs `/traffic/<name>/run.sh` and
`/tests/<name>/run.sh` directly, with the parameters as environment variables. The brief (§5) shows the exact commands
acceptance composes, so nothing about acceptance is hidden and no wrapper stands between the engineer and the system.

The environment adds one command:

| command | what it does |
|---|---|
| `finish -m "summary"` | snapshot `/workspace` to `/engagement/final/` as the final deliverable, write `/engagement/finish.json`, end the engagement |
| `finish --check` | infrastructure, not for the engineer: exit 0 once finished. Backs `TASK_DONE_CMD`, so harnesses know when stopping is allowed |

Traffic parameters follow each traffic's `parameters` declaration (DESIGN §3.1):
- `system` parameters come from `system.json` at acceptance;
- `dev` parameters (`duration_s`) exist only for the engineer's own runs;
- the task's `[traffic_params]` presets hold at acceptance.

`runtime/pipeline.py`, `server.py` and `accept.py` are the grader. They are not in the image the engineer works in;
the runner uploads them with the pristine plugins at acceptance.

reward = `income_per_gpu_hour` if the server became ready, `precision-check` passed, the traffic gate passed (completion, plus SLO/faithfulness when gated by the task; on `agentx-cc-256k-v2` tasks `slo_gate = false` reports per-seed SLO attainment alongside income) and
every test passed; otherwise 0.

## 5. Acceptance (`Environment.acceptance()`, `acceptance_inputs()`)

The runner calls acceptance after stopping the agent:
1. It uploads the pristine `traffic/`, `tests/` and runtime, with the task entry's `grader/` overrides (evaluation seed and probes), to `/grader`.
2. It runs `python3 /grader/runtime/accept.py`, which:
   - stops leftovers (the managed server, anything on port 8000, GPU processes, processes under `/workspace`);
   - restores the `finish` snapshot, or keeps `/workspace` as it is if the engineer never ran `finish`;
   - runs the pipeline;
   - writes `/engagement/acceptance/result.json`.

By default, acceptance runs in the same sandbox after stopping all leftover processes, or in a fresh sandbox via
`runner/run.py accept <run_id>`. In a fresh sandbox, `server.py:prepare()` runs `/workspace/setup.sh` on the pristine
`/ref/sglang` checkout before launching `/workspace/serve.sh` (`setup-check` rehearses `setup.sh` on a pristine engine
clone during `finish` so un-reproducible live edits are caught before the engagement ends).

## 6. Integrity, stated plainly

The engineer is trusted like a contractor, and the brief says what is checked:
- an unseen seed at acceptance;
- pristine plugins;
- faithfulness probes and tests for model behaviour;
- a byte bound on billed output;
- local serving, as a rule with a reason.

The engineer is root with open network, so none of this is tamper-proof. Run artifacts (`runs/<run_id>/`) are the
audit trail.

## 7. Adding a task or a component

A **task** is one TOML file. It must name exactly one traffic (the score) and at least one test (the gates); the
loader refuses anything else.

```toml
# tasks/qwen3.8-27b-fp8-h200nvl0522-agentx-v2/task.toml   (+ notes.md: measured observations quoted in the brief)
model = "qwen3.8-27b-fp8"                          # components/models/qwen3.8-27b-fp8.toml
hardware = "local-h200-nvl-sglang-0.5.22"          # components/hardware/local-h200-nvl-sglang-0.5.22.toml
traffic = "agentx-cc-256k-v2"                      # components/traffic/agentx-cc-256k-v2/   exactly one
tests = ["math500", "stress-longctx", "usage-audit", "longctx-256k", "toolcall"]   # components/tests/<name>/
hours = 12
slo_gate = false                                   # the SLO is reported beside income, not gated
[slo]
ttft_s = { percentile = 90, max = 32.0 }
stream_tokens_per_s = { percentile = 10, min = 20.0 }
[eval]                                             # pipeline timeouts and the estimates quoted in the brief
ready_timeout_s = 2400
traffic_timeout_s = 2400
test_timeout_s = { math500 = 5400, "stress-longctx" = 3600, "usage-audit" = 1800, "longctx-256k" = 3600, toolcall = 3600 }
estimate_min = { traffic = 70, tests = 60, "traffic+tests" = 130 }
[traffic_params]                                   # task presets that hold at acceptance
duration_s = 900
```

To check a harness or acceptance without paying for a full engagement, run any task with a short budget
(`runner/run.py ... --minutes 20`).

| to add | do |
|---|---|
| a task | write `tasks/<name>/task.toml` (and `notes.md`), then `python envs/serving/render.py <name> --out /tmp/x` to preview the brief |
| a traffic | `components/traffic/<name>/` with `run.sh`, `reference.json` (parameters, pricing, gates, probes, reference measurements) and its data; calibrate against the reference engine (DESIGN §3.1) |
| a test | `components/tests/<name>/` with `run.sh` and `reference.json` (the gates), calibrated on the reference engine (DESIGN §3.2) |
| a model / hardware | one TOML in `components/models/` or `components/hardware/`; traffic reference measurements are hardware-bound, so re-calibrate |

Calibration is what `tools/reference_run.py` is for: it starts the task's machine with the pristine reference server
and runs a plugin against it, one Modal sandbox per parameter value, in parallel.

```bash
python envs/serving/tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 traffic \
    --sweep concurrency=1,2,4,8 --out calibration/agentx                  # reference_measurements
python envs/serving/tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 test --name math500   # a test's gates
python envs/serving/tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 exec \
    --cmd 'nvidia-smi --query-gpu=name,memory.total --format=csv'         # anything else against the reference server
```

Probes are generated twice: with the development seed into the component's `reference.json`, and with the evaluation
seed into the task entry's `grader/traffic/<name>/reference.json`, which only the grader ever sees.
