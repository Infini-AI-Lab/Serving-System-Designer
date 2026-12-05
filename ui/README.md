# The console

One customer engagement at a time: **validate** what they bring, measure the **reference** and set the SLO from it,
let the agent **optimize**. Nothing from any other engagement or task is shown, read or reused. The console opens on
an empty engagement (the last one stays on disk, unseen), unless one of its stages is still running.

```bash
.venv/bin/python ui/server.py            # http://127.0.0.1:8777
SERVING_ENV_LOCAL_STATE=/scratch/me/serving-env .venv/bin/python ui/server.py   # local weights on a bigger disk
```

## What the customer brings

| input | form | checked in stage 1 |
|---|---|---|
| traffic | a Hugging Face repo (dataset or model) holding a traffic plugin | reachable (token if private), ≤ 2 GB, `run.sh` + `reference.json` in our schema, a `set_by: system` load knob, SLO metrics, a seeded generator |
| tests | one Hugging Face repo per test plugin | reachable, `run.sh` + `reference.json` with gates |
| model | a Hugging Face model repo | reachable (gated/private with a token), `config.json` and weights; pinned to its current revision |
| command | the SGLang command they run today | one command, no shell; `--model-path/--host/--port` replaced by the contract; `tp×dp×pp` ≤ GPUs; a draft model given as a repo id is pinned and baked in |
| engine | — | the latest SGLang release, resolved to a digest (`lmsysorg/sglang:latest` → its `vX.Y.Z` tag) |
| GPUs | local (this host), Modal or Daytona; type and count; for Modal the customer's token, for Daytona the customer's API key (required) | local: the type exists here in that number (free now or not), weights fit on disk; Modal: a Modal GPU string, and `modal token info` accepts the customer's token; Daytona: one of its GPU types (RTX-4090, RTX-5090, RTX-PRO-6000, H100, H200, B300) and the key is accepted by its API; weights fit in GPU memory |
| prices | $/M input, cached input, output | numbers, not all zero |
| starting load, window, grader seeds | defaults from the traffic | within the traffic's declared ranges; grader seeds are not its dev seeds. The reference sweeps the load ×1, ×1.5, ×2, ×4 |
| dev seeds | default: the traffic's own `run.seed` | at most 8, none of them a grader seed; measured on the reference and on the result, as a report |
| budget | hours | 0.25–24; a warning when it allows only a few full traffic runs |
| agent | `s800-ssd` (SSD), a provider (Anthropic, OpenRouter, Fireworks), a model, a key, effort | one real Messages call to that endpoint with that key |

The Workload page offers a **catalog** of ready-made plugins (`ui/catalog.json`) as cards, beside a field for the
customer's own repos: traffic `serving-traffic-agentx-cc-256k-v2` (agentic coding, concurrency) and
`serving-traffic-poisson-random-1k` (random prompts, Poisson arrivals, request rate); tests `serving-test-usage-audit`,
`serving-test-longctx-256k`, `serving-test-toolcall`, `serving-test-math500` and `serving-test-stress-longctx`. None
of them carries a number specific to a model: a test's gates are either fixed and model-independent (usage-audit) or
derived at the reference from the reference's own runs (see stage 2). The catalog repos are private to the maintainers' Hugging Face account; a customer
needs a token that can read them, or copies of their own. Adding a plugin to the catalog is adding an entry to the
JSON file.

A plugin repo is the same directory a task entry carries under `traffic/<name>/` or `tests/<name>/`:

```
run.sh            run with SERVE_URL, MODEL_PATH, GPU_COUNT, RESULT_DIR; writes $RESULT_DIR/result.json {gate, metrics, summary}
reference.json    declares the plugin: for traffic its parameters, SLO metrics, run.seed, scoring and gates; for a test
                  either fixed `gates`, or `gate_rules` (incl. reference_runs) that calibrate.py applies
calibrate.py      a test with gate_rules: `python calibrate.py RUN_DIR...` over REFERENCE_RUN=1 runs prints
                  {gates, update, runs, method, reference_passes}
requirements.txt  optional; installed into the plugin's own venv in the image
...               code and data
```

A test with `gate_rules` has no gates until a reference derives them. Run with `REFERENCE_RUN=1` it measures and
does not judge (it passes if every request came back); run without gates otherwise, it refuses (gate 0) rather than
guess. The rules live in the test repo, so the same repo calibrates itself on any model and hardware.

## The four stages

The page shows one stage at a time. **1. Configure & validate** is a wizard: Workload, Model & reference, Hardware,
Economics & load, Agent, then Review & validate (everything entered, with an edit link per page, beside the
validation panel). Next checks a page's required fields; every visited page stays one click away, and the
configuration can change until the reference starts -- an edit after validating marks the validation out of date,
and the reference cannot start until it passes again. Validation runs every check above and streams each result as it lands. Nothing touches a GPU. When all pass,
it writes the engagement's own task entry, `engagements/<eid>/entry/eng-<eid>/`, built only from these inputs: the
customer's plugins, their prices and load in the traffic's `reference.json`, a grader copy on the held-out seeds,
`engine.json` pinning the model revision, the image digest, the launch command and the hardware.

**2. Reference** runs the customer's command on the latest SGLang and grades it exactly as the agent's system will
be graded: the acceptance pipeline itself (`runtime/pipeline.py`, with `/ref/launch.sh` in place of
`/workspace/serve.sh`) -- at the load they specified **and at 1.5×, 2× and 4× of it** (rounded for an integer knob,
clamped to the traffic's range), one sandbox per load and **one at a time** -- never more GPUs than the customer specified (each sandbox holds all of them). At each load: the
traffic on every grader seed (`/workspace/system.json` declares the load), then on every dev seed (the pristine
plugin, only the seed changed); at the specified load, after the traffic on the same server, every test **as the
reference**: `gate_rules.reference_runs` runs with `REFERENCE_RUN=1`, then the test's own `calibrate.py` derives the
gates, which are written into the entry's `tests/<name>/reference.json` (with any `update`, e.g. math500's hard set,
and a `calibration` record: the runs and the method) -- the gates the optimized system is held to. The test passes
at the reference if every reference run meets the derived gates. A test with fixed gates just runs. The results are kept per load and
seed (`reference_rungs.json`, and rows in `state.json`); the entry gets the ladder (`by_<knob>`, one rung per load).
A reference that fails a test or the traffic's completion gate at the specified load stops here: an engagement whose
stock server fails its own tests cannot be won. A higher load that fails is information, not a failure.

The reference page has its own **0–100% bar**: the plan of every step it will take (per load: a sandbox, a server
start, the traffic on each grader seed, the tests at the specified load -- each test's reference runs -- a second
server start, the dev seeds), weighted by the traffic's window and priors for a server start and a test run; the
pipeline's progress lines move it, and inside a step it moves with elapsed time but never past the step's end.

**Local GPUs** are shown on every page, under the stages, refreshed every 5 s (`GET /api/gpus`): one tile per
GPU -- free, ours (a serving-env sandbox; hover for which run and what for), or busy externally (memory in use or a
compute process) -- with memory and utilization bars. When none is free, the reference and the agent's run both
**wait**: reference runs retry every 60 s and optimization runs retry every 10 s for up to 6 h (`SERVING_ENV_GPU_WAIT_S`), and say so on their page. The agent's
clock starts only once its sandbox has a GPU, and a start that never reached the agent (no GPU in time, a failed
image build) can be started again -- that is not the frozen case.

**Frozen stages.** Like the configuration (locked once the reference has measured it), a reference that passed is
frozen -- it is the bar the agent is measured against -- and cannot be measured again; a failed or stopped one can,
until the agent starts. Optimize is frozen once started: one engagement, one agent run, graded once. The operating
point can change until the agent starts. Anything else is a new engagement. The server enforces the same rules.

**Then the operating point.** Neither the load the reference is compared at nor the SLO is an input of stage 1.
Once the reference has passed, its page shows *Set the operating point*: choose one of the swept loads (each shown
with its grader-mean income and whether its gate held) and one limit per SLO metric the traffic reports, suggested
at the chosen load as 1.2× the worst seed there, dev and graded (so the stock server meets it on the graded seeds too). Saving writes the load as the traffic's default (the brief's
baseline row), the per-seed block measured at it, and the task's `[slo]`; the per-seed table is judged against the
SLO (the reference's raw percentiles are kept for that). Optimize cannot start without it, and it is locked once the
agent has been told it.

**3. Optimize** starts `s800-ssd` (SSD) on the entry for the budget, with the model and key chosen in stage 1. Its bar is the
agent's share of its budget, 0–100%, alongside the live **design board** (`GET /api/design`: measured revenue curve, outer-loop offers, and inner-loop trials). The left pane streams the agent's own transcript (reasoning, messages, tool
calls, results); the right pane is the runner's log up to the moment the agent stops. `transcript inspector` opens
the full transcript.

**4. Acceptance** starts by itself when the agent stops -- it is the same runner process, so nothing has to be
clicked and nothing can come between the agent and its grade -- but has its own page: a fresh server from the
delivered `serve.sh`, the traffic on the held-out grader seeds, every test, then -- after the grade is written, so
it can never change it -- the delivered system on the dev seeds (`accept.py --report-dev-seeds`). If the optimize
page is open when the agent stops, the console moves to this page. Its bar is elapsed time against the estimate the
reference measured (`estimate_min.acceptance`; capped at 99% until the run is done). The page shows the reward
beside the reference's income, **every graded gate** (the traffic's and each test's, with the gates it was held to),
**the achieved SLO per seed** -- one row per dev and grader seed, income and each SLO metric beside its limit
(green met, red missed), the reference and the optimized system side by side, and the grader mean; dev rows show
what the agent could see, grader rows are the grade -- and the runner's log from the first acceptance line on.
Stop on either page stops the one runner.

Changing the form means validating again. A change to anything the reference measured rebuilds the entry and
resets the later stages; a change to only the agent or the budget keeps the entry and the reference. A failed
validation changes nothing downstream, but nothing can start until one passes. The console reconciles a stage
from its process and `run.json` after a restart, so restarting it does not orphan a run.

## Where things run

`local` uses `backends/local_docker.py`: GPUs on this host, chosen by UUID and never shared with external workloads; weights cached
once per revision under `SERVING_ENV_LOCAL_STATE` (default `~/.cache/serving-env`) and mounted read-only.
`modal` uses `backends/modal_backend.py`; a private model is baked with the token as a build secret.
`daytona` uses `backends/daytona_backend.py`: GPU sandboxes in the customer's Daytona organization with a run-scoped `/checkpoint` volume.

## Secrets

- The Hugging Face token and the model API key live **only in the server process's memory**. They reach the
  subprocesses that need them (`HF_TOKEN`; `AGENT_API_KEY` for `s800-ssd`, taking precedence over any host CLI login) through the environment, and
  are never written to `state.json`, a log, the entry, or sent back to the page. The page shows only whether
  one is held. A restarted server has forgotten them; the page asks again.
- A Modal token (ID and secret) is the customer's own account: held in memory like the other keys, passed to the
  reference and optimize processes as `MODAL_TOKEN_ID`/`MODAL_TOKEN_SECRET`, and never written to this host's
  `~/.modal.toml`. This host's own Modal login is never used: every console subprocess runs with
  `MODAL_CONFIG_PATH` pointed at a file that does not exist, so Modal without the customer's token fails instead
  of falling back to the host. A restarted console asks for the token again when a Modal stage starts.
- A Daytona API key is the customer's own organization, held and passed the same way (`DAYTONA_API_KEY`). The
  checkout's `.daytona` file (a maintainer's key, for `--backend daytona` from the command line) is never used by the
  console: its subprocesses run with `DAYTONA_NO_KEY_FILE=1`. On Daytona the task image is built as a single layer
  (`FROM scratch` + the built filesystem; Daytona's GPU sandboxes refuse images of more than 70 layers, and the SGLang
  base alone has 70), on first use, inside the first sandbox's creation (~20 min for a new SGLang base), then cached
  by Daytona for 24 h; `/checkpoint` is a Daytona volume scoped to the run. See `backends/daytona_backend.py`.
- The server binds to `127.0.0.1` and has no authentication. Do not expose it without adding some.

## Endpoints

| method | path | what |
|---|---|---|
| `GET` | `/api/state` | the current engagement: form input, normalized config, each stage's status and result, which secrets are held |
| `GET` | `/api/meta` | providers, efforts, Modal GPU types and auth, this host's GPUs |
| `POST` | `/api/validate` | `{config, secrets}` → stage 1 (runs in the background) |
| `POST` | `/api/reference` | stage 2 |
| `POST` | `/api/optimize` | stage 3 |
| `POST` | `/api/stop` | `{stage}`: stop the reference, the agent or acceptance (one runner); its sandbox is released |
| `POST` | `/api/new` | start a new engagement (the old one stays on disk, unseen) |
| `GET` | `/api/events?stage=` | server-sent events: the stage's log, from the start, live |
| `GET` | `/api/progress` | both bars: agent_percent (stage 3), acceptance_percent against the measured estimate (stage 4), phase, elapsed, reward |
| `GET` | `/api/acceptance` | stage 4: reward, every graded gate with the gates each test was held to, the traffic's summary |
| `GET` | `/api/slo` | the operating-point step: the swept loads and their income, the SLO metrics, a suggestion per load, the current choice |
| `POST` | `/api/slo` | `{load, slo: {metric: limit}}`: set the operating point (after the reference, before the agent) |
| `POST` | `/api/secrets` | `{secrets: {api_key, hf_token, modal_token_id, modal_token_secret, daytona_api_key}}`: give a restarted console its keys again (memory only) without re-validating |
| `GET` | `/api/gpus` | live status, memory, and utilization of local GPUs |
| `GET` | `/api/design` | live SSD design board (revenue curve, outer-loop offers, sessions, and inner-loop trials) |
| `GET` | `/api/seeds` | per dev/grader seed: reference and optimized income, SLO metrics against limits, SLO met |
| `GET` | `/api/agent?since=N` | the agent's transcript events from index N |
| `GET` | `/api/runs`, `/api/runs/<id>` | runs on disk (including `runs/archive/`) and their metadata/transcripts for `/transcript` |
| `GET` | `/transcript?run=<id>` | the transcript inspector |
