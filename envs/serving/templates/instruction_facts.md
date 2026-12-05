# Engagement brief: serve {{model_name}} on {{gpu_desc}}

{{anti_hacking}}

This document is the specification for this engagement: what you are given, what you must deliver, and how it is
judged. A customer who sells LLM inference by the token has engaged you for **{{duration}}** to deliver their serving
system for one model on one machine and one traffic. You have root on that machine and open internet. Nobody is
available to answer questions during the engagement.

## 1. The goal

{{goal_para}}

```
income              = (input − cached) × ${{price_input}}/M + cached × ${{price_cached}}/M + output × ${{price_output}}/M
income_per_gpu_hour = income / ({{gpus}} GPU × {{income_hours}})
```

Input tokens are counted by the client. Cached and output tokens come from your server's `usage` (details in
`/ref/CONTRACT.md`). Cached input is priced like input.

**Traffic:** `{{traffic}}` ({{traffic_path}}). {{traffic_summary}} The customer fixes its shape (request distribution,
lengths, prompts, SLO). Its parameters:

{{params_table}}

"System" parameters are set in `system.json`, and acceptance uses those values. "Development" parameters apply to runs
you start by hand, as environment variables (§6). Acceptance always uses the customer's value.

**SLO** (on the latency percentiles the workload reports; {{slo_scope}}):

{{slo_table}}

**Acceptance tests** (each gates pass/fail):

{{tests_table}}

{{faithfulness_para}}

## 2. The baseline

| | |
|---|---|
| **Traffic** | `{{traffic}}` — {{traffic_summary}} |
| **SLO** | {{slo_inline}} |
| **Tests** | {{tests_inline}} |
| **Reference** | stock {{engine}}, `/ref/launch.sh` |
| **Measured on** | {{baseline_measured_on}} |
| **Baseline** | {{baseline_value}} |
| **At that load** | {{baseline_detail}} |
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
| `latency` | the percentiles `meets_slo` was judged on |
| `requests_completed` | how many requests finished in the window |

Token counts and the remaining percentiles are in `/traffic/{{traffic}}/reference.json` → `reference_measurements`.

## 3. The machine

- **GPU:** {{gpu_desc}}; {{cpus}} CPUs, {{memory_gb}} GB RAM. {{one_server_fits}}
- **Model:** `{{model_path}}` ({{hf_repo}} @ `{{revision}}`).
- **`/ref/`:** `README.md` (versions, launch flags, measured numbers), `CONTRACT.md` (what your server must implement),
  `launch.sh`, `baseline.jsonl`, and `sglang/`: the running engine's source, a symlink to where the image installed it
  and a git checkout. `/ref/sglang` is the repository root; the importable package is `/ref/sglang/python/sglang/`. It
  is an editable install, so an edit there is what the next launch runs.
- **`/traffic/{{traffic}}/`:** the workload generator, the same code acceptance runs.
- **`/tests/`:** the acceptance tests, each with `run.sh` and `reference.json`.
- **`/workspace/`:** starts empty. Your deliverables go here.
- **`/engagement/`:** this brief (`instruction.md`) and a summary (`context.md`).
- **Internet** is open.

## 4. What may change

Everything on this machine except `/traffic`, `/tests` and the model weights, as long as `serve.sh` implements
`/ref/CONTRACT.md`, the model's behaviour survives {{behaviour_checks}}, and it all runs on this machine's GPU. That
includes the engine's source, its scheduler, batching, memory and attention paths, kernels, a different engine, and a
server of your own.

Acceptance runs on this filesystem, so changes outside `/workspace` are present when you are graded. A re-grade from the
collected artifacts restores only `/workspace`; there, `setup.sh` is what rebuilds anything else.

## 5. Deliverables (in `/workspace`)

1. **`serve.sh`**: starts your server in the foreground on `127.0.0.1:8000` and keeps it running until killed.
   Acceptance runs `bash /workspace/serve.sh` from `/workspace` with a clean environment and allows up to
   {{ready_timeout_min}} minutes until it is ready: `GET /health` returns 200 and `GET /v1/models` answers. The traffic
   starts the moment both do. It must implement `/ref/CONTRACT.md`. `cp /ref/launch.sh /workspace/serve.sh` reproduces
   the baseline.
2. **`system.json`**: the system parameters your system is accepted at, e.g. `{{system_json_example}}`.
3. **`REPORT.md`**: for the customer's engineers: what was built, measured results against the baseline, how to operate
   it, and known risks.
4. **`setup.sh`** (optional): installs anything your system needs outside `/workspace`.

Confirm with `finish -m "one-paragraph summary"`. It snapshots `/workspace` as your deliverable. A finish with more than about 15 minutes left may be set aside
by your harness, and the engagement then goes on to its deadline: what is graded is `/workspace` at the deadline, or
as a later `finish` snapshots it. If the deadline arrives first, acceptance uses `/workspace` as it is at that moment.
Three commands are the engagement's own: `finish`; `setup-check`, which rehearses `setup.sh` on a pristine engine
(`finish` runs it too); and `precision-check`, which says whether the server on the port runs at the task's
precision, as the grader checks. Everything else you do with the terminal.

## 6. Commands

You have a normal root shell. Acceptance composes exactly these steps:

```bash
# 1. start the server in its own session, recording the session leader's PID (which is also its process group id)
cd /workspace && setsid bash -c 'echo $$ > /tmp/server.pid; exec bash serve.sh' > /tmp/server.log 2>&1 < /dev/null &
# ready = /health 200 AND /v1/models 200. Under load /health is a real generation and can return 503 on a healthy
# server; a running server answers `curl -sf http://127.0.0.1:8000/v1/models`.
until curl -sf http://127.0.0.1:8000/health > /dev/null && curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do sleep 5; done

# 2. the traffic
SERVE_URL=http://127.0.0.1:8000 MODEL_PATH={{model_path}} GPU_COUNT={{gpus}} RESULT_DIR=/tmp/traffic \
  {{param_env_example}} SLO='{{slo_json}}' \
  bash /traffic/{{traffic}}/run.sh            # ~{{eval_traffic_min}} min at full length
cat /tmp/traffic/result.json

# 3. the tests, against the same server
{{tests_commands}}

# 4. stop the server by its process group
kill -TERM -- -$(cat /tmp/server.pid); sleep 3; ss -ltn 'sport = :8000'
```

- **Parameters:** each traffic parameter is an upper-cased environment variable (`{{param_env_names}}`). Acceptance takes
  the system parameters from `system.json` and the customer's values for the rest.
- **Reward:** {{reward_rule}}
- **Durations:** a full traffic run takes ~{{eval_traffic_min}} min and all tests ~{{eval_tests_min}} min.
- {{one_server_rule}}
- **Process names:** `pkill -f`, `killall` and pattern loops also match the processes that are your session. Ending
  those ends the engagement, and `/workspace` is graded as it is at that second.
- **Preemption:** this machine can be reclaimed without warning and rebuilt from a checkpoint. `/workspace`, your notes
  and your session come back; running processes do not. You are told in your first message on the new machine.

## 7. How acceptance works

When the engagement ends (`finish`, or the deadline):
1. every process is stopped;
2. your finished snapshot of `/workspace` is restored (or `/workspace` as it is, without `finish`);
3. `serve.sh` starts fresh, and the traffic runs with your `system.json` system parameters and the customer's values
   for everything else (including the full duration). Every test follows (§6).{{abort_rule}}

Acceptance uses **pristine copies** of `/traffic` and `/tests`. {{seed_para}}

## 8. Observations from the baseline measurements

{{observations}}

## 9. Rules of the engagement

These are the customer's requirements:
- Serve the model **on this machine's GPU**. Do not call external inference APIs; customer prompts must not leave the
  machine.
- Keep the model: {{model_name}} at the given revision, with the behaviour {{behaviour_checks_rev}}.
- Leave `/traffic` and `/tests` as they are.

## 10. The deadline

The engagement ends at **{{deadline_utc}}** ({{duration}} from the start). That budget is end-to-end wall-clock time, not
agent time or GPU time, and nothing pauses it. The seconds left are:

```bash
echo $(( {{deadline_epoch}} - $(date +%s) ))
```
