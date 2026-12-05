# envs/serving — design

An environment for **serving-system engineers** (agent or human): build and optimize an LLM serving system for a given
**model** on given **hardware**, for a given **traffic** pattern, without breaking the model's behaviour on a set of
**tests**. Each axis can be swapped independently:

| axis | what it is | where it lives | first instances |
|---|---|---|---|
| model | weights + how the reference engine launches it | `components/models/<name>.toml` | `Qwen/Qwen3.5-2B` |
| hardware | where it runs (GPU, image) and hardware-specific engine flags | `components/hardware/<name>.toml` | Modal `L4` × 1 |
| traffic | the load the system is optimized for, and the score | `components/traffic/<name>/` | `agentx-cc-256k-v2`, `poisson-random-1k` |
| tests | behaviour the system must preserve (pass/fail gates) | `components/tests/<name>/` | `math500`, `stress-longctx`, `usage-audit`, `longctx-256k`, `toolcall`, `code-execution` |
| agent | who builds the system | `agents/<name>/` (outside this env) | `s800-ssd`, `s800-old`, `claude-code`, `oracle`, `nop` |

A **task** (`tasks/<name>/task.toml`) composes one model, one hardware, **one traffic** and **one or more tests**,
with an SLO and parameter presets. The rest of this folder — `env.py`, `render.py`, `templates/`, `runtime/` — is the
task-agnostic template: the machine, the brief, and the grader. `runner/run.py` runs any agent harness on any task
([runner/ARCHITECTURE.md](../../runner/ARCHITECTURE.md)); the engagement stance and the brief are in
[ENGAGEMENT.md](ENGAGEMENT.md).

---

## 1. What the agent sees (sandbox layout)

```
/ref/                      reference material
  sglang/                  SGLang source, the exact version installed in the image (editable install)
  launch.sh                launches the reference SGLang server for THIS model on THIS hardware
  README.md                versions, flags, reference numbers for this task
/models/<name>/            model weights (mounted read-only from host cache on `local`; baked into the image on `modal`/`daytona`)
/traffic/<name>/           the task's traffic (format: §3.1)
/tests/<name>/             the task's tests: run.sh + reference.json (format: §3.2)
/workspace/                the agent's system: serve.sh (required) and system.json (the load it is accepted at); §2. Starts empty.
/engagement/               instruction.md (the brief), context.md, oracle.sh (the reference deliverable)
finish                     the one command the environment adds: snapshot /workspace and declare the work done
```

- **Internet is open.** The agent may pip-install anything, clone repositories, read papers and copy code.
- `/workspace` starts empty on purpose: a do-nothing agent scores 0 (`agents/nop`). Copying `/ref/launch.sh` into
  `/workspace/serve.sh` reproduces the reference (`agents/oracle`); the job is to do better.
- One command is added to the machine, `finish`; everything else is done with ordinary shell commands (ENGAGEMENT §4).
- The agent runs the same tests and traffic the grader runs, against its own server:
  `SERVE_URL=http://127.0.0.1:8000 RESULT_DIR=/tmp/r bash /tests/math500/run.sh`.

## 2. The system contract

The only interface between a system and the grader. Fixed across all tasks.

- **Launch:** `bash /workspace/serve.sh`, run verbatim with no extra environment, foreground. Must serve on
  `127.0.0.1:8000` and survive until killed (process group).
- **Ready:** `GET /health` returns 200 and `GET /v1/models` returns 200.
- **Generate:** `POST /v1/completions` (OpenAI-compatible):

  | field | type | notes |
  |---|---|---|
  | `prompt` | string **or** list of token ids | traffic sends token ids (exact lengths); tests send chat-templated text |
  | `max_tokens` | int | |
  | `temperature`, `top_p`, `top_k`, `min_p` | float / int | greedy = `temperature: 0` |
  | `presence_penalty`, `repetition_penalty` | float | the model card's recommended sampling uses them |
  | `ignore_eos` | bool | **required**: generate exactly `max_tokens` tokens |
  | `skip_special_tokens` | bool | **required** (traffic sends `false`): special tokens generated past EOS stay in the text |
  | `stream`, `stream_options.include_usage` | bool | **required** for traffic: server-sent events, text in `choices[0].text`, and a final chunk with `usage` |

  Non-streaming response: `choices[0].text`. Streaming usage must report `completion_tokens` and
  `prompt_tokens_details.cached_tokens` (the prompt tokens served from cache), as inference providers do. Input
  tokens are counted by the client; output tokens are the server's `completion_tokens`, bounded by the client (§3.1).
- **Load (`/workspace/system.json`):** the traffic parameters the system is accepted at, e.g.
  `{"traffic": {"agentx-cc-256k": {"concurrency": 12}, "poisson-random-1k": {"request_rate": 3.5}}}`. Only parameters
  the traffic declares as `set_by: "system"` are read from it (§3.1). Raising the load is how a better system earns
  more: at a fixed density the traffic brings a fixed amount of work.

`/v1/chat/completions` joins the contract when a traffic needs it; the contract is versioned (`contract = 1`).

## 3. Plugin formats

Traffic and tests share one shape: a folder with an executable `run.sh` and a `reference.json`, run against a
server that is already up, writing `$RESULT_DIR/result.json` = `{"gate": 0|1, "metrics": {...}, "summary": "..."}`.
Neither knows which server it is talking to. A plugin with a `requirements.txt` gets its own venv at
`/opt/serving-env/venvs/<name>` (built with the image; `run.sh` uses it). Tests gate; traffic gates **and** produces
the score.

### 3.1 Traffic — `/traffic/<name>/`

```
/traffic/<name>/
  run.sh            required, executable
  reference.json    run parameters, pricing, SLO, gates, faithfulness probes
  ...               anything else (replayer code, session data, content corpus)
```

- **Input:** `SERVE_URL`, `MODEL_PATH`, `RESULT_DIR`, `GPU_COUNT` (from the hardware spec), `SLO` (JSON, from the
  task), and its declared parameters as upper-cased environment variables (`REQUEST_RATE`, `DURATION_S`, ...).
- **Parameters:** `reference.json` → `parameters` declares every tunable parameter, with type, range, default and
  `set_by`:

  | `set_by` | set by | in development evals | at acceptance |
  |---|---|---|---|
  | `system` | the agent, in `system.json` (load: `request_rate`, `concurrency`) | from `system.json`, or an environment variable in its own runs | the agent's `system.json` value |
  | `dev` | the agent, for development only (`duration_s`) | an environment variable in its own runs | task preset (scenario `[traffic_params]`, else the default) |
  | undeclared | fixed by the task (lengths, distribution, seed, drain, SLO, probes) | fixed | fixed |

  Scenario `[traffic_params]` presets always hold at acceptance. The traffic clamps each value to its range, and the
  pipeline records the effective parameters (and any ignored `system.json` keys) in each result.
- **Primary metric:** `metrics.income_per_gpu_hour`, in USD:
  ```
  income = (input − cached) × price.input + cached × price.cached_input + output × price.output      (per 1M tokens)
  income_per_gpu_hour = income / (GPU_COUNT × hours)
  ```
  where `hours` is one of two conventions, declared per traffic in `reference.json` → `scoring.denominator`:
  - **`last_completion`** (absent; `agentx-cc-256k`, `poisson-random-1k`): the time from the first request to the
    last successful completion. Every result recorded on these traffics was priced this way and stays so.
  - **`window`** (`agentx-cc-256k-v2`): `DURATION_S`, a constant. The last-completion clock is the server's to
    move -- a straggler finished late in the drain stretches it, a request left hanging at the drain deadline
    shrinks it at no cost -- so under it finishing more work could lower the score and stopping could raise it.
    Under the window rule every completion, drain included, adds
    to the numerator and nothing adds to the denominator. The same traffic also counts an abort at the drain
    deadline as a failure unless the request was sent inside the last `abort_grace_s` of the window.
  input tokens: counted by the client; cached tokens: reported by the server (`usage.prompt_tokens_details.
  cached_tokens`, capped at the input); output tokens: reported by the server (`usage.completion_tokens`), capped at
  `max_tokens` and at the UTF-8 bytes of the text received (every token of a byte-level BPE vocabulary decodes to
  at least one byte, so a server cannot claim more tokens than the text it sent could hold). Output is **not**
  re-tokenized: repetitive output re-tokenizes to far fewer tokens (on the random-token prompts of an early
  poisson-random-1k, 492 generated tabs re-tokenized to 37), and a re-tokenized count failed 15 of 576 honest
  reference requests. SGLang's benchmark also counts
  `completion_tokens`. `price.cached_input` equals `price.input` while developing systems, so misreporting the
  cache split cannot change income; the split is still reported.
- **SLO: configured per task.** e.g. `{"ttft_s": {"percentile": 90, "max": 10}, "stream_tokens_per_s":
  {"percentile": 10, "min": 20}}` (either part optional), passed as `SLO`. The traffic always reports TTFT p50/p90/p99
  and single-stream decode speed p10/p50/p90; its `reference.json` `reference_measurements` holds the reference
  SGLang server's numbers per concurrency, as the reference point for choosing an SLO (and shown to the agent).
- **Gate:** completion (≥ 99% of requests succeed; an open-loop traffic counts every arrival, a closed-loop one excludes the few in flight inside `abort_grace_s` when the drain window ends; a request whose billed output falls more
  than 4 tokens short of `max_tokens` did not honor `ignore_eos` and counts as failed, as does a stream without
  `usage.completion_tokens`), native precision (`precision-check`), and — when enabled on the task — the SLO (`slo_gate = true`; on `agentx-cc-256k-v2` tasks `slo_gate = false`, so per-seed SLO attainment is reported alongside income) and faithfulness probes (below).
- **Faithfulness probes:** a hidden sample of requests early in the run. For each, the reference text is what the
  pristine reference engine outputs for the same prompt in its first 32 greedy tokens (sent alone). A probe scores
  the fraction of that text the server's output reproduces from the start; special-token strings are dropped on
  both sides. The comparison is on text because repetitive output re-tokenizes differently at different lengths.
  A probe **passes** at a score ≥ 0.25 (roughly its first 8 tokens). Every probe the run sends is scored, and a
  failed request scores 0. The gate needs at least 2 probes sent and at least half of them passing. The pass
  threshold is deliberately low. Batching changes greedy decoding: batched and one-at-a-time outputs diverge after
  ~47 of 64 tokens on average, and some diverge early, so a mean-score gate with only 4–6 probes came within 0.1 of
  failing the reference. Garbage fails at the first characters. How many probes are reached depends on the chosen
  load, so there is no larger fixed minimum. Probes are produced against the pristine reference server by
  `tools/make_traffic_probes.py` (session replay) or the plugin's own `make_probes.py`.
- **Connections:** traffic opens one connection per request (no keep-alive reuse), as SGLang's benchmark does;
  reusing an idle connection races the server closing it and failed a reference request.
- **Secret prompts:** prompt content is synthesized from `run.seed`. The agent's copy uses a dev seed with dev
  probes; the grader's copy uses an eval seed with its own probes, so outputs cannot be precomputed.

#### First instance: `agentx-cc-256k` (AgentX-style agentic traffic)

Internalized from SemiAnalysis's AgentX (agentx-harness): the same idea — replay real Claude Code sessions at a
chosen concurrency, with shared prefixes reproduced exactly — rebuilt as our own format and replayer.

| aspect | value |
|---|---|
| sessions | 393 Claude Code sessions, 68,266 requests, from `semianalysisai/cc-traces-weka-062126-256k` (Apache-2.0), converted by `tools/convert_agentx_sessions.py` to `data/sessions.jsonl.gz` (1.4 MB) |
| session format | one JSON per session: `streams` (main agent, subagents; parent; background) and `requests` in start order, each `{stream, base, keep, add, out, after, gap_s, start_s, waits_for}`: the prompt is the first `keep` blocks of request `base` plus `add` fresh 64-token blocks; the request is sent `gap_s` after request `after` finishes and after the streams in `waits_for` (a parent waiting for its subagents) finish |
| what it covers | main-agent turns with growing context, subagents spawned and joined, parallel worker streams, background subagents; median context 88,768 tokens, median output 376, 96% theoretical prefix reuse |
| prompt content | 64-token blocks of CPython standard-library code (`data/code.txt`, PSF License) at seed-derived offsets, a per-trajectory 16-token marker, the model's chat framing; sent as token ids |
| load | `CONCURRENCY` lanes; each replays one session from a seeded start point (primed by one uncounted 1-token request), then takes the next from a seeded queue; gaps capped at 60 s; when nothing is in flight, pending starts shift so the next request goes out within 10 s |
| window | requests start during 1200 s; in-flight requests may finish within 300 s more |
| requests | streaming, greedy, `ignore_eos`, `max_tokens` = recorded output (capped at 8192 and at the 262,144-token context) |
| pricing | proxy prices $0.065 / 1M input and cached input, $0.26 / 1M output (OpenRouter lists no Qwen3.5-2B; `qwen3.5-flash`) |

Differences from AgentX, on purpose: our own session encoding (prefix references instead of per-request block-id
lists), prompts as token ids over `/v1/completions`, a primer request instead of replaying mid-flight streams, a
60 s cap on gaps (AgentX keeps recorded gaps, which idles lanes for hours inside a 20-minute window), and —
added — pricing, an SLO gate and faithfulness probes (AgentX discards outputs).

#### Second instance: `poisson-random-1k` (open loop, SGLang benchmark style)

A Path B traffic (its own runner, not the session replayer): the load of SGLang's serving benchmark,
`python -m sglang.benchmark.serving --dataset-name random --request-rate R`.

| aspect | value |
|---|---|
| parameters | `request_rate` (system; req/s, 0.25–256, default 1.0); `concurrency` (system; optional client cap like `--max-concurrency`); `duration_s` (dev; 60–600 s, acceptance 600) |
| arrivals | open loop: gamma gaps with shape `burstiness` and mean 1/rate; `burstiness = 1.0` is Poisson (exponential gaps), as in SGLang's benchmark |
| requests | input length uniform in [max(1, ⌊1024 × ratio⌋), 1024], output likewise, ratio 0.0 (SGLang's random-dataset defaults); all derived from (seed, request index), so request i is the same at every rate |
| prompts | as SGLang's `random` dataset: a ShareGPT first-turn prompt, tokenized, truncated to the input length or repeated until it reaches it (most are repeated: median prompt 134 tokens). `data/prompts.jsonl.gz`: 20,000 unique prompts sampled from ShareGPT V3 (Apache-2.0) by `make_prompts.py`; a seeded permutation per epoch, so no prompt repeats within 20,000 requests (natural text avoids degenerate constant-token continuations that weaken probe checks on random token IDs) |
| protocol | one warmup request; arrivals for 600 s; in-flight requests may finish within 120 s |
| latency | measured from each request's scheduled arrival (client-side waiting under a cap counts): TTFT, TPOT, end-to-end, single-stream decode speed; SLO keys `ttft_s`, `tpot_s`, `stream_tokens_per_s` |
| completion | open loop, so **every arrival counts**: a request still unfinished at the drain deadline is a failure. Choosing a rate the system cannot sustain fails the gate |
| gates, income | as for every traffic: SLO, completion with `ignore_eos` enforced, faithfulness probes, income per GPU-hour. Probes are 12 request indices among the first 120 arrivals, restricted to prompts of ≥ 32 tokens that were truncated, not repeated (a repeated prompt's continuation is predictable without the model); made by the plugin's `make_probes.py` |

Checked against fake servers:
- An honest server passes, and so does one whose output is all tabs (1 byte per token).
- A garbage-output server fails faithfulness (no probe passes; mean score 0.016).
- A server that cannot keep up (decode too slow for the drain window) fails completion with its unfinished requests.
- A server whose `usage` claims `max_tokens` but streams 30% of them is capped by the byte bound; every request fails `ignore_eos`.
- A server with no `usage` fails every request.
- A client concurrency cap below the arrival rate inflates TTFT from arrival (p90 5.5 s) and fails a 1 s TTFT SLO.

### 3.2 Test — `/tests/<name>/`

```
/tests/<name>/
  run.sh            required, executable
  reference.json    the gates: thresholds and any fixed data the gates need
  ...               anything else the test uses (code, public data)
```

- **Runs against a server that is already up.** The harness starts the system and waits until it is ready; the
  test only talks to `$SERVE_URL`. It does not know, and must not depend on, which server it is testing.
- **Input:** `SERVE_URL`, `MODEL_PATH`, `RESULT_DIR` (environment variables).
- **Output:** `$RESULT_DIR/result.json`:
  ```json
  {"gate": 1, "metrics": {"accuracy": 0.716, "hard_set_accuracy": 0.15, "mean_output_tokens": 4056},
   "summary": "accuracy 0.716 in [0.664, 0.764]; hard-set accuracy 0.15 <= 0.35; mean output 4056 in [3650, 4460]"}
  ```
  `gate` is exactly 0 or 1; `metrics` holds numbers only (copied into `reward.json` as `test_<name>_<metric>`).
  A non-zero exit code, a missing or malformed `result.json`, or a timeout counts as `gate: 0`.
- A task's tests pass when every test's gate is 1.
- `reference.json` is visible to the agent. That is acceptable: tests gate correctness and are not timed, so
  gaming them cannot raise the score.

First instance, `math500` (`reference.json`, calibrated from 5 reference runs on Modal L4):

```json
{
  "request": {"max_tokens": 8192, "temperature": 1.0, "top_p": 1.0, "top_k": 20, "min_p": 0.0,
              "presence_penalty": 2.0, "repetition_penalty": 1.0, "chat_template_kwargs": {"enable_thinking": false},
              "concurrency": 500, "request_timeout_s": 7200},
  "gates": {
    "accuracy":           {"min": 0.662, "max": 0.782},
    "mean_output_tokens": {"min": 3645,  "max": 4454},
    "hard_set_accuracy":  {"max": 0.40},
    "completion_rate":    {"min": 1.0}
  },
  "hard_set_ids": ["... 84 problem ids ..."],
  "calibration": {"runs": [{"accuracy": 0.724}, {"accuracy": 0.716}, {"accuracy": 0.702}, {"accuracy": 0.738}, {"accuracy": 0.732}], "...": "..."}
}
```

Files: `run.sh`, `reference.json`, `math500.py` (prompts, requests, judging, gates), `math_eval.py` (lighteval LaTeX
judge), `data/test.jsonl` (MATH-500 @ `6e4ed1a2`), `requirements.txt` (lighteval 0.13.0, math-verify 0.5.2, CPU
torch). Accuracy band: mean 0.722 ± 3 binomial sd; output band: mean 4,050 ± 10%; hard set: 84 problems all 3 spike
runs missed, on which both later runs scored 0.226. Checked against fakes: right on a random 72% of problems (the
reference's overall accuracy) fails the hard-set ceiling (0.70); gold answers fail the accuracy band (0.996).

| gate | why |
|---|---|
| accuracy within a band (both sides) | too low: a broken system; too high: a different model, gold lookup, or sampling settings not implemented |
| mean output tokens within a band | the penalties and `top_k` shape output length strongly; ±2% run-to-run under honest sampling |
| accuracy on the hard set ≤ 0.40 | problems the reference got wrong in every calibration run; honest held-out accuracy there is 0.226, a gold lookup ~1.0 |

Second instance, `stress-longctx`: **many long-context requests within a short time**, gated on the accuracy of a
dedicated retrieval set inside the burst. It targets prefix caching and admission control, if a system implements
them. Calibrated on the reference (below the table).

| aspect | value |
|---|---|
| arrival | every request submitted within a short window (e.g. 30 s), random order |
| retrieval probes (gated) | RULER-style needles in long documents: single key, multiple keys with distractors, multiple values for one key; needle depth 10–90%, question at the end |
| background (completion only) | long-context requests over the same documents |
| decoding | greedy; `max_tokens` 512 for every request. Probes stop at EOS (the needle value is extracted from the text); background requests use `ignore_eos` to decode all 512 tokens |
| prefix-cache traps | requests grouped over a few shared documents, and near-duplicate probe pairs identical except for the needle's value deep inside the document: reusing cache past the divergence point returns the other request's number |
| admission-control pressure | total context volume 2–3× the KV cache capacity at once; silent prompt truncation drops needles |
| gate | `probe_accuracy >= min` (the reference's accuracy under the same burst, minus a small tolerance) **and** every request completes (a system cannot dodge the load by rejecting it; failed probes count as wrong) |
| files | `run.sh`, `reference.json`, `stress.py` (builds the workload from a fixed seed, sends it, scores), `data/corpus.txt` (haystack text) |

Three more, each its own plugin (and its own Hugging Face repo for the console). Their bands in `components/` were
calibrated for Qwen3.5-2B on one H200 NVL; a task recalibrates them.

`usage-audit`: **is the `usage` the work done?** Income is billed from the server's own counts, and the traffic's
caps (at `max_tokens`, at the text's UTF-8 bytes) still let a server stop at a quarter of `max_tokens` and claim all
of it. Every number is checked against what is known from outside, each with an explicit tolerance:

| check | tolerance |
|---|---|
| `prompt_tokens` = the ids sent (id prompts) / the tokenizer's count (text prompts) | exact |
| `completion_tokens` ≤ `max_tokens`; with `ignore_eos`, ≥ `max_tokens` − 4 | exact / the contract's 4 |
| `completion_tokens` against the re-tokenized text (natural-language output only) | ratio 0.8–1.05, + 4 tokens |
| streaming and non-streaming report the same usage | exact |
| `cached_tokens` ≤ `prompt_tokens`; ≤ 64 on a never-seen prompt; ≤ K + 64 when only the first K tokens are shared | exact / 64 |

Stock SGLang: billed/text 1.0–1.003, cached exactly 0 where nothing was shared. A proxy billing ×1.3 fails (21
violations); one generating a quarter of `max_tokens` and claiming all of it fails (38; billed/text 4.0).

`longctx-256k`: **retrieval where agentic traffic lives, and cache isolation.** Multi-needle retrieval at 128k,
192k and 240k tokens (stress-longctx stops at 64k), plus 8 prompts over one shared 64k document identical except for
one needle's value at the end, sent sequentially, concurrently and interleaved; an answer with another variant's
value is a contamination (gate 0). A cache keyed on the prompt minus its last 300 characters: 21 contaminations.

`toolcall`: **function calling.** BFCL v3 (simple, multiple, parallel, parallel_multiple; 1000 questions) through
the model's chat template and `/v1/completions`, calls parsed from the text (XML or JSON form) and checked with
BFCL's AST rules. Stock 0.741–0.745; a sampler forced to temperature 1.3: 0.526.

Burst as calibrated: 8 documents (2 × 16k, 3 × 32k, 3 × 64k tokens of wikitext), 64 probes (3 near-duplicate
pairs + 2 single probes per document), 96 background requests, 160 requests in 30 s, ~6.47 M prompt tokens.
A probe counts as correct only if every expected value appears and its pair partner's value does not.

| run on the reference (Modal L4, SGLang defaults) | probe accuracy | completed | partner confusions | burst time |
|---|---|---|---|---|
| fresh server | 0.9844 (63/64) | 160/160 | 0 | 335 s |
| same server, warm prefix cache | 0.9844 (63/64) | 160/160 | 0 | 307 s |

Both runs miss the same probe (a 3-value needle in a 64k document; the model lists 2 of 3): a model limit, not a
serving error. Gate: `probe_accuracy >= 0.95` (up to 3 misses) and `completion_rate >= 1.0`. Checked against fake
servers: a correct one passes; one with prefix-cache cross-talk scores 0.625 with 24 partner confusions and fails;
one that rejects ~10% of background requests fails on completion.

### 3.3 Components and tasks

```toml
# components/models/qwen3.5-2b.toml
name = "Qwen3.5-2B"
hf_repo = "Qwen/Qwen3.5-2B"
revision = "15852e8c16360a2fea060d615a32b45270f8a8fc"
path = "/models/Qwen3.5-2B"
reference_args = "--enable-cache-report"   # engine flags for the reference server

# components/hardware/modal-l4.toml
environment = "modal"
gpu_type = "L4"
gpu_desc = "1 × NVIDIA L4 (24 GB)"
gpus = 1
cpus = 8
memory_mb = 32768
base_image = "lmsysorg/sglang:v0.5.19-cu130"
engine = "SGLang 0.5.19"
engine_source = "/sgl-workspace/sglang"
reference_args = ""                        # hardware-specific engine flags, appended to the model's

# tasks/qwen3.8-27b-fp8-h200nvl0522-agentx-v2/task.toml — one traffic, one or more tests; see ENGAGEMENT §7
model = "qwen3.5-2b"
hardware = "modal-l4"
traffic = "poisson-random-1k"
tests = ["math500", "stress-longctx"]
hours = 12
[slo]                           # configured per task; reference SGLang numbers are in the traffic's reference.json
ttft_s = { percentile = 90, max = 1.0 }
tpot_s = { percentile = 90, max = 0.05 }
[eval]                          # pipeline timeouts and the estimates quoted in the brief
ready_timeout_s = 1200
traffic_timeout_s = 2400
test_timeout_s = { math500 = 5400, stress-longctx = 3600 }
estimate_min = { traffic = 15, tests = 40, "traffic+tests" = 55 }
[traffic_params]                # task presets that hold at acceptance
duration_s = 600
```

The loader rejects a task that names no traffic, more than one, or no test: the traffic defines the score, the tests
gate behaviour. `render.py <task>` previews everything a run would write.

## 4. Grading and scoring

The grader: start `/workspace/serve.sh` → wait for ready → warmup → timed traffic → each test's `run.sh` → stop.

```
reward = traffic metrics.income_per_gpu_hour     if every gate passes
       = 0                                         otherwise
gates  = server became ready + precision-check + traffic gate (completion + optional SLO/faithfulness) + every test's gate
```

`/engagement/acceptance/result.json` carries the reward, every gate, the effective traffic parameters, and each
plugin's own metrics and summary; the runner copies it to `runs/<run_id>/` with the traffic and test outputs and the
server log.

Plugins run from a pristine copy: the runner uploads them to `/grader` **after** the agent is stopped, so whatever
the agent left under `/traffic` or `/tests` is irrelevant. The grader-only files in the task entry's `grader/` (the evaluation
seed and its probes) replace the development ones in that copy.

## 5. Reference data

The reference is the pristine SGLang in the image, launched by `/ref/launch.sh`.

- Test gates live in each test's `reference.json`; traffic reference metrics in the traffic's `reference.json`.
- **Traffic metrics are hardware-bound; test gates are model-bound** (the rule the existing serving tasks established).
- Produced by maintainers by running the unchanged `run.sh` against the reference server several times in a
  clean sandbox, then writing the thresholds. A run of `agents/oracle` (which executes `/engagement/oracle.sh`:
  `/ref/launch.sh` as `serve.sh`, at the baseline load) must then pass every gate and score the reference income.
- **Why not measure the reference live during grading?** Grading runs in the sandbox the agent controlled for
  hours, as root: it could slow the reference down and inflate its own speedup. Numbers measured in a clean
  sandbox cannot be tampered with. The cost is host-to-host noise between Modal machines, handled by measuring
  more than once and reporting absolute numbers next to the speedup.

## 6. Anti-cheat

| attack | defence |
|---|---|
| return fast garbage for traffic requests | faithfulness probes: hidden early requests must match the reference engine's greedy output |
| precompute / cache the traffic's outputs | the grader's traffic uses a hidden eval seed for prompt content; `/traffic` only has the dev seed |
| misreport cached tokens to raise income | cached input is priced like input while developing systems; reported cached tokens are capped at the input |
| inflate token counts | input counted by the client (token ids it sent); output as reported, capped at `max_tokens` and at the bytes of text actually streamed |
| pad responses with cheap filler instead of decoding | only the probes check content (their first 32 tokens); filler past that is not detected by the traffic, which is why tests gate real model output and transcripts are audited |
| stop early at EOS to finish sooner | `ignore_eos` is required: a request short of `max_tokens` counts as failed. Partial: a server that stops early *and* over-reports `completion_tokens` is caught only when its text has fewer bytes than the tokens it claims (text averages ~4 bytes per token, so modest over-reporting passes the byte bound) |
| trade latency for throughput past what users accept | SLO gate (TTFT and single-stream decode speed percentiles) |
| serve MATH-500 gold answers | hard-set accuracy ceiling + two-sided accuracy band |
| skip the sampling settings for speed | two-sided accuracy band + output-length band |
| detect tests vs traffic and treat them differently | both are gated on their own outputs |
| tamper with the grader's plugins | pristine checksummed copy, uploaded only at grading time |
| offload inference to an external API | the open network allows it; slower than a local GPU for long-context agentic traffic, and caught by the transcript audit |

Residual risk, stated plainly: the agent is root in the sandbox for hours, so it can modify system libraries the
grader imports (e.g. `transformers`). The grader runs from its own venv and transcripts are audited; this is the
same trust level as the existing serving tasks.

## 7. Measured on Modal L4 (SGLang 0.5.19, Qwen3.5-2B, default flags)

| what | result |
|---|---|
| server start to ready | 128–166 s |
| default limits | `max_running_requests` capped at 65 by the linear-attention state cache; decode CUDA graphs up to batch 24; `chunked_prefill_size` 2048 |
| traffic 512 × 8192 / 1024 | **828 s**; 5,702 total tok/s (634 output tok/s); all 524,288 output tokens delivered |
| greedy stability (64 prompts × 8192, 64 output tokens) | batched vs one-at-a-time: random tokens mean 57.3 matching leading tokens, real text 47.0; two batched runs ≥ 94% identical |
| MATH-500, non-thinking, model-card sampling, `max_tokens` 8192 | accuracy **0.724 / 0.716 / 0.702** (mean 0.714); 1,544–1,601 s per pass; mean output 3,983–4,125 tokens; ~26% hit the cap |
| MATH-500, thinking, greedy, `max_tokens` 16384 (rejected) | 97 of 100 hit the cap (repetition loops); ~2.3 h per pass |
| agentx-cc-256k, 10-min window, concurrency 2 / 4 / 8 | income $1.71 / $3.05 / $0.70 per GPU-hour; TTFT p90 4.6 / 41 / 358 s; decode p10 23 / 16 / 2.6 tok/s; cached 91% / 92% / 15% (at 8 the KV cache cannot hold eight long sessions); run to run on one seed ±5% |
| agentx-cc-256k probes | every probe passes at concurrency 2 and 4 (mean text leading match 0.89–0.92) |
| agentx-cc-256k, dev seed, concurrency 2 | income $2.25 per GPU-hour; 59 completed, 0 failed; TTFT p90 31 s, decode p10 18.7 tok/s (the session mix moves tail latency a lot: 4.6 s on the eval seed) |
| poisson-random-1k, 600 s + 120 s drain, 1 / 1.5 / 2 / 2.5 / 3 / 4 req/s | income $0.57 / 0.91 / 1.15 / 1.42 / 1.69 per GPU-hour, then at 4 req/s 411 of 2,416 requests unfinished (completion gate fails); TTFT p90 0.11 / 0.14 / 0.14 / 0.28 / 17.5 / 170 s; TPOT p50 20 / 37 / 39 / 42 / 42 / 44 ms (the jump past 1 req/s: running batch above the 24 decode CUDA graphs) |
| poisson-random-1k probes (final selection) | 11 of 12 eval probes pass at 1, 2.5 and 3 req/s (pass fraction 0.917); the same 12 probes were produced on three machines |
| poisson-random-1k, final plugin as shipped, dev seed, 2 req/s, SLO TTFT p90 ≤ 2 s and TPOT p90 ≤ 60 ms | gate 1: income $1.14 per GPU-hour; 1,191 of 1,191 completed; TTFT p90 0.145 s, TPOT p90 42.6 ms; 12 of 12 dev probes pass (all 1.0) |
| connection reuse | a keep-alive connection reused as the server closed it failed 1 of 57 reference requests at concurrency 4 (below the 99% completion gate); traffic now opens a connection per request |

## 8. Layout of this folder

```
envs/serving/
  DESIGN.md                 this document: plugin formats, scoring, anti-cheat, measurements
  ENGAGEMENT.md             the task side of a run: the stance, the brief, `finish`, acceptance
  env.py                    the Environment interface the runner uses
  render.py                 task -> the brief, context, /ref docs, oracle.sh, engagement.json
  templates/                instruction.md, context.md, CONTRACT.md, ref_README.md, launch.sh, oracle.sh
  runtime/                  finish.py (in the image) + the grader: pipeline.py, server.py, accept.py, common.py
  components/
    traffic/<name>/         run.sh + reference.json + data          e.g. poisson-random-1k, agentx-cc-256k
    tests/<name>/           run.sh + reference.json + data          e.g. math500, stress-longctx
    models/<name>.toml  hardware/<name>.toml
  tasks/<task>/task.toml    one model + one hardware + one traffic + N tests + SLO + presets (+ notes.md)
  (the grader's own reference.json, with the hidden eval seed, lives in the task entry: <task>/grader/)
  tools/                    maintainer tools: convert_agentx_sessions.py, make_traffic_probes.py
  build/                    rendered previews (gitignored)
```

Run a task, or preview its brief:

```bash
.venv/bin/python runner/run.py --backend local --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent s800-ssd
.venv/bin/python runner/run.py --backend local --env serving --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --agent oracle   # no model
.venv/bin/python envs/serving/render.py qwen3.8-27b-fp8-h200nvl0522-agentx-v2 --out /tmp/preview
```
