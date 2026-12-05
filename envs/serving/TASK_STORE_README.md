---
license: other
tags: [llm-serving, benchmark, calibration]
---

# Serving System Designer — Task Store Entries

One directory per task. A task is a combination — **model × hardware × traffic × tests** — and everything
that can only be known by measuring that combination lives here. The code repository keeps the recipe
(`task.toml`, four lines naming components); this dataset keeps the measurements.

Adding a task is adding a directory. `tools/task_check.py` decides whether it is valid, and a run refuses to
start on a task that is not.

## Shipped tasks (`envs/serving/tasks/`)

| task | model | GPU | traffic | reference (`$/GPU-h @ load`) |
|---|---|---|---|---|
| `qwen3.6-35b-a3b-h200nvl0522-agentx-v2` | Qwen3.6-35B-A3B (BF16 MoE) | 1× H200 NVL | `agentx-cc-256k-v2` | $33.18 @ c=4 (grader mean) |
| `qwen3.8-27b-fp8-h200nvl0522-agentx-v2` | Qwen3.8-27B FP8 (GDN + MTP) | 1× H200 NVL | `agentx-cc-256k-v2` | $25.51 @ c=1 (grader mean) |
| `nemotron3.5-super-vl-120b-a12b-nvfp4-h200nvl-agentx-v2` | Nemotron 3.5 Super NVFP4 | 1× H200 NVL | `agentx-cc-256k-v2` | $14.27 @ c=4 (grader mean) |
| `qwen3.5-9b-h200nvl-agentx-v2` | Qwen3.5-9B (BF16 GDN) | 1× H200 NVL | `agentx-cc-256k-v2` | $32.28 @ c=4 (grader mean) |
| `inkling-2-mini-h200nvl-agentx-v2` | Inkling-2-Mini (BF16 MLA + DSA) | 1× H200 NVL | `agentx-cc-256k-v2` | $20.97 @ c=4 (grader mean) |
| `qwen3.8-flash-next-awq-int4-2xh200nvl-agentx-v2` | Qwen3.8-Flash-Next AWQ-INT4 | 2× H200 NVL | `agentx-cc-256k-v2` | $81.71 @ c=16 (grader mean) |
| `qwen3.6-35b-a3b-2xl40-agentx-v2` | Qwen3.6-35B-A3B (BF16 MoE) | 2× L40 | `agentx-cc-256k-v2` | $5.74 @ c=1 (grader mean) |

`tools/symmetry.py --from-dataset` checks that every entry has had the same work done to it: a grader-seed
baseline measured rather than copied, three runs behind every band, and a faithfulness gate backed by that
task's own reference. It is not a check that the numbers match -- they must not.

## What an entry contains

```
<task-id>/
  task.toml                          the recipe: model, hardware, traffic, tests, hours, [slo], [eval]
  notes.md                           (optional) measured facts the brief quotes
  engine.json                        the engine pinned by image digest, plus model/draft revisions
  README.md                          what this task is
  traffic/<name>/                    run.sh, replay.py, requirements.txt, data/, reference.json
                                     (reference.json → `scoring.denominator` names the income convention;
                                      absent = last completion, "window" = the traffic window — see below)
  tests/<name>/                      run.sh, code, requirements.txt, data/, reference.json
  grader/traffic/<name>/reference.json    the hidden evaluation set — NEVER shipped to the agent
  grader/tests/<name>/reference.json      (optional; tests have no hidden seed by default)
```

Roughly 8–13 MB. Two tasks that replay the same traffic each carry their own self-contained copy so that
calibrations, test bands, and pricing stay isolated per model and GPU rather than leaking across tasks via
shared overlays.

## A run reads its entry and nothing else

Every run -- the runner on either backend, a re-grade, the calibration tools, the console -- builds its whole
picture of the task from this directory: `task.toml` for the recipe, `engine.json` for the model revision, the
reference launch command, the hardware and the image **by digest**, `traffic/` and `tests/` for the code and
calibration, `grader/` for acceptance, `notes.md` for the brief. Nothing is read from the repo's `tasks/` or
`components/` at run time; those are inputs to `tools/task_build.py` and nothing else. Two tasks built from the
same model component therefore share no live configuration: editing a component changes a task only when its
entry is rebuilt and pushed.

Each run asks the Hub for the entry's current revision (no stale local copy) and records it in `run.json` as
`task_source`. The two exceptions are explicit and recorded: `SERVING_ENV_LOCAL_TASKS=1` (a task being calibrated,
not yet on the dataset; the runner also needs `--allow-local-task`) and `SERVING_ENV_OFFLINE=1` (the Hub is
unreachable and you accept this host's last copy). `tools/selftest.py` proves it by rendering every task with
`components/` and `tasks/` replaced by empty directories.

## The two seeds

Not interchangeable, and confusing them is the most expensive mistake available here.

| | seed | who sees it | what it decides |
|---|---|---|---|
| **dev** | `traffic/<name>/reference.json` → `run.seed` (+ `calibration.dev_seeds`) | the agent, in `/traffic` | **what the agent can run.** The reference's numbers on each dev seed ship in `reference_measurements.by_seed`. On v1 tasks the SLO also gates here and every dev seed must be one the stock server clears; on v2 tasks the SLO is the customer's and gates nowhere |
| **grader** | `grader/traffic/<name>/reference.json` → `run.seed` (+ `calibration.grader_seeds`) | nobody but acceptance | **income and the SLO outcome are measured here**, one traffic run per grader seed on the delivered system; reward = mean income (when the other gates pass), `slo_met` recorded per seed |

They are different workloads. On one task (Qwen3.8-27B on an RTX PRO 6000), seed 1 puts 5.88M input tokens through the
600 s window and seed 20260915 puts 2.80M. The same reference earns **$13.2183** on one and **$7.5932** on
the other, for reasons no server controls. A reward of $9.0878 read against the first looks like a 31%
regression; against the second it is a 20% improvement.

Record both beside every reward. `env.summarize_acceptance()` does this automatically.

Seeds are lists. `calibration.dev_seeds` / `calibration.grader_seeds` may hold several; a scalar `run.seed`
reads as a list of one, which is what every existing task is. When there are several, acceptance runs the
traffic once per seed: the SLO gate is read from the dev-seed runs, the reward from the grader-seed runs.
Before declaring more than one dev seed, read "Pitfalls" — at c=1 a 600 s window replays ONE session, so a
"seed" is a single session and no threshold calibrated across such seeds means anything.

## Two income conventions

`traffic/<name>/reference.json` → `scoring.denominator`:

| convention | traffics | income_per_gpu_hour |
|---|---|---|
| **last completion** (absent) | `poisson-random-1k` | income / (GPUs × hours from the first request to the last completion) |
| **window** | `agentx-cc-256k-v2` | income / (GPUs × `duration_s` / 3600) — a constant |

The last-completion clock is the server's to move: a straggler finished late in the drain stretches it, a
request left hanging at the drain deadline shrinks it at no cost. So under it finishing more work could lower
the score and stopping could raise it — on the 9B stock ladder, c=8 reads as 45% of c=1 under v1 and 65%
under v2, the difference being the wait for stragglers. Every result recorded on a v1 traffic was priced by
that rule and stays so; the fix is a new traffic, and its references are **measured with the v2 plugin, never
re-priced from a v1 sibling** (`task_check` rejects a rung without `window_seconds`). A window traffic also
counts an abort at the drain deadline as a failure unless the request was sent inside the last
`abort_grace_s`, and its completion gate allows one failure regardless of size.

## Adding a task

A task being calibrated cannot be in the dataset yet -- what it is missing is the measurements the
calibration produces. `tools/reference_run.py` therefore reads the local build (`build/tasks/<id>`, via
`SERVING_ENV_LOCAL_TASKS`) and says so on every run. The runner never does: a graded run gets the dataset
entry or nothing.

```bash
# 1. scaffold — refuses unknown components, writes task.toml with [slo] placeholders
python3 tools/task_new.py --task <id> --model <m> --hardware <hw> --traffic <t> --tests <a> <b>

# 2. the reference ladder, on the DEV seed: the rows of /ref/baseline.jsonl
python3 tools/reference_run.py --task <id> traffic --sweep concurrency=1,2,4,8 --no-slo --out logs/<id>-ladder

# 3. the SLO, from that ladder. Fill in [slo] in task.toml.
#    Leave the reference ~25% of margin and check the next rung up misses unmistakably.
#    THEN check where that limit lands on the grader seed (step 5) — see "Pitfalls".

# 4. each test's bands, from repeated runs of the reference (3+, so the band reflects real spread)
python3 tools/reference_run.py --task <id> test --name <a>

# 5. the grader's own copy: the reference measured on the GRADER seed
python3 tools/reference_run.py --task <id> traffic --set concurrency=<n> --no-slo \
    --put <grader-ref>:/traffic/<t>/reference.json --out logs/<id>-grader-baseline

# 6. build, check, push
python3 tools/task_build.py --task <id> --push
```

## Before you enable faithfulness probes — read this

**Default: OFF.** A task ships without `gates.faithfulness`, and probes are still sent and scored
(`probes_checked`, `probe_mean_leading_match` land in the result) — they simply do not decide the reward.

The reason is measured, not theoretical. Probes are recorded against the reference **at idle**, one request
at a time. Graded, they are ordinary requests inside replayed traffic, with different batch composition and
chunked prefill. On a Qwen3.8-27B task on an RTX PRO 6000, the pristine reference — byte-identical to the config
that recorded the probes — scored this on its own probe set under traffic:

```
req 15  0.078      req  7  1.0
req 22  0.079      req 13  1.0
req 16  0.080      req 14  1.0
                   req 19  1.0
                   req 20  1.0        n=8, pass at 0.25: 5/8 = 0.625
```

Bimodal: exact, or diverged within the first few tokens. At the inherited `pass_fraction_min: 0.5`, the
reference clears its own gate by one probe. **Two more divergences and the reference fails itself.**

If you want probes to gate, the burden is:

1. **Record them under the conditions they will be scored under** — inside traffic at the graded load, not
   at idle. Probes recorded at idle measure the tokenizer and the batcher, not the server.
2. **Calibrate both thresholds from a distribution**, not from one run: several honest-but-differently-
   configured servers (a different `mem-fraction`, a different prefill chunk size), and set
   `probe_pass_match` below the observed minimum with real margin.
3. **Check the sample size at the graded load.** `position` is the lane index, so at concurrency 1 only
   position 0's probes are reachable. `--positions 8 --per-position 2` puts 14 of 16 probes in lanes that
   never run; `--positions 4 --per-position 8` gives 8 checked instead of 2.
4. **Drop any grader probe whose text the agent can already read.** At `compare_tokens: 32` a model often
   opens long-context answers with the same boilerplate, so distinct prompts share a 32-token prefix: 8 of
   32 grader probes for a Qwen3.5-9B task on an L40S had text identical to a dev probe's, with no coordinate
   overlap at all. A grader probe whose text is visible is not hidden. selftest asserts this.

## Before you rely on the output-token byte bound — check the tokenizer

The traffic scorer bills output tokens as

```python
min(usage.completion_tokens,            # what the server claims
    max_tokens,                          # what it was permitted
    len(text.encode()) + OUTPUT_SLACK)   # what is physically possible
```

That third term is an anti-cheat: a server cannot inflate `completion_tokens` past the bytes it actually
streamed. **It assumes every token decodes to at least one byte**, which is true for byte-level BPE (Qwen,
Llama-3, GPT-2 lineage) and is not a safe assumption in general — a vocabulary with tokens that decode to
the empty string would make the bound bite honest servers.

Check it for a new model before trusting the bound:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(MODEL_PATH)
specials = set(tok.all_special_ids)
empty = [i for i in range(len(tok)) if i not in specials and tok.decode([i]) == ""]
print(f"{len(empty)} non-special tokens decode to zero bytes")   # 0 -> the byte bound is sound
```

Run on `Qwen/Qwen3.5-2B` (vocab 248,077) this reports **0**, so the bound is sound for the Qwen family.

If that count is not 0, do not gate on the byte bound: bill from `usage.completion_tokens` capped at
`max_tokens` only, and rely on the `ignore_eos` completion check to catch short generation.

**Do not use re-tokenization to count output.** Decode-then-encode round trips are not exact identities:
valid `ignore_eos` completions can re-tokenize several tokens short of `max_tokens`, causing a zero-tolerance
length gate to reject valid servers. Count what the server reports, bound it by what is physically possible,
and tier the gate by failure kind.

## The experiments, and where every number goes

Seven SGLang runs produce a task. Each one is a real server on the task's GPU; none of the numbers can be
derived, copied from a sibling task, or estimated. Roughly **3–4 GPU-hours** end to end for a 27B; less for
a small model that loads faster.

Run them in this order — steps 3 and 5 depend on the ladder, and 6 depends on nothing but is slowest.

### 0. Pre-flight: does the reference even serve this traffic?

```bash
python3 tools/reference_run.py --task <id> traffic --set concurrency=1 --set duration_s=120 --no-slo \
    --out logs/<id>-preflight
```

**Read:** `metrics.requests_failed`, `metrics.trajectories_started`, and `max_total_num_tokens` in the fetched
`server.log`.
**Check:** the KV pool must exceed the traffic's p100 prompt. On the 27B, `--mamba-full-memory-ratio 6.08`
left `max_total_num_tokens 88,544` against a **median** prompt of 88,768 — the reference rejected 50.1% of
requests with "Input length exceeds the maximum allowed length" and could not have passed any gate. The fix
(ratio 1.25 → 294,656 tokens) belongs in `components/models/<model>.toml` → `reference_args`, **not** in a
calibration file.
**Check also:** `trajectories_started` at the calibration load over the real window (step 1 reports it per
rung). In single digits, a run replays a handful of sessions and every number you are about to calibrate is a
draw of those sessions, not a property of the traffic. Lengthen the window or raise the load before going on.
**Goes nowhere.** This run exists to fail cheaply. ~10 min.

### 1. The reference ladder, DEV seed

```bash
python3 tools/reference_run.py --task <id> traffic --sweep concurrency=1,2,4,8 --no-slo \
    --out logs/<id>-ladder            # one sandbox per rung, in parallel
```

**Goes into** `traffic/<name>/reference.json` → `reference_measurements`:

| field | from `metrics` |
|---|---|
| `.engine`, `.hardware`, `.window` | written by hand: the image tag + flags, the GPU, the window and drain |
| `.by_concurrency.<N>.income_per_gpu_hour` | recompute at the task's prices — the stored value uses whatever prices were in the file when the run happened |
| `.by_concurrency.<N>.requests_completed` / `.requests_failed` | direct |
| `.by_concurrency.<N>.input_tokens` / `.cached_tokens_reported` / `.output_tokens` | direct |
| `.by_concurrency.<N>.served_seconds` | direct |
| `.by_concurrency.<N>.ttft_s.{p50,p90,p99}` | from `ttft_p{50,90,99}_s` |
| `.by_concurrency.<N>.stream_tokens_per_s.{p10,p50,p90}` | from `stream_tps_p{10,50,90}` |

**Do not** store `cache_hit`, `meets_slo` or anything else derivable — `render.py` computes them on demand so
derived figures never go stale when prices or thresholds change.

**Consumed by:** `/ref/baseline.jsonl` (one row per rung) and §2 of the brief. ~20 min per rung, parallel.

### 2. Prices — no run

`traffic/<name>/reference.json` → `pricing_usd_per_million_tokens.{input,cached_input,output}`. Use the
model's real served price. `cached_input` equals `input` on purpose: cached tokens are self-reported, and
equal prices remove any incentive to misreport the split. Say so in `.note`.

### 3. The SLO — no run; the customer's requirement

`task.toml` → `[slo]` is what the customer requires, not a reading of the reference — the reference is a
reference. Two ways a task can treat it:

- **`slo_gate = false`** (v2 tasks): the SLO is **reported, not gated**. Acceptance measures it on every grader
  seed beside income; the result is the pair (SLO met?, income) per seed. Completion, faithfulness and the tests
  still gate. Dev seeds are the draws the agent can run, with the reference's numbers on each in
  `reference_measurements.by_seed`; a seed the stock server runs cold on is information, not a trap.
- **unset / `true`** (v1 tasks): the SLO gates the run. Then every dev seed must be one the stock server clears
  with margin (`task_check` enforces it), or the task ships a gate its own reference fails.

Avoid setting gated SLOs solely from extreme single-session outliers across dev seeds when cold-prefill draw
variance would make the resulting threshold non-binding on typical runs.

### 4. Faithfulness probes, DEV seed — the set the agent can see

```bash
python3 tools/reference_run.py --task <id> exec --put tools/make_traffic_probes.py \
    --cmd '$PLUGIN_PY /tmp/make_traffic_probes.py /traffic/<t> /tmp/dev-ref.json --seed <dev> \
           --positions 4 --per-position 8 --within 20' \
    --fetch /tmp/dev-ref.json --out logs/<id>-probes
```

The tool writes a whole `reference.json` with `run.seed` and `faithfulness.probes` replaced. **Copy those
two fields** into `traffic/<name>/reference.json`; leave everything else alone, and update
`calibration.probes` to say the seed and count it actually holds (`task_check` compares them). ~25 min.

### 5. The grader set, GRADER seed — never shipped to the agent

Two runs, or one if you reuse the server.

```bash
# 5a. probes at the grader seed
python3 tools/reference_run.py --task <id> exec --put tools/make_traffic_probes.py \
    --cmd '$PLUGIN_PY /tmp/make_traffic_probes.py /traffic/<t> /tmp/grader-ref.json --seed <grader> \
           --positions 4 --per-position 8 --within 20' \
    --fetch /tmp/grader-ref.json --out logs/<id>-grader-probes

# 5b. the reference's OWN income on that seed, by putting 5a's file in place first
python3 tools/reference_run.py --task <id> traffic --set concurrency=<best> --no-slo \
    --put <grader-ref>:/traffic/<t>/reference.json --out logs/<id>-grader-baseline
```

**5a goes into** `grader/traffic/<name>/reference.json` — the whole file: `run.seed`,
`faithfulness.probes`, `calibration.probes`, and the task's own prices and gates.
**5b goes into** the same file → `reference_measurements.by_concurrency.<best>`, same fields as step 1.

**Consumed by:** `env.summarize_acceptance()`, which records both seeds beside every reward and computes
`income_vs_grader_seed`. Without 5b a reward has nothing valid to be compared against. ~25 min + ~20 min.

### 6. Test bands — three runs minimum each

```bash
python3 tools/reference_run.py --task <id> test --name math500          # x3
python3 tools/reference_run.py --task <id> test --name stress-longctx   # x3
```

**math500** → `tests/math500/reference.json`:

| field | how |
|---|---|
| `calibration.runs[]` | one entry per run: `{source, accuracy, mean_output_tokens, hard_set_accuracy}` |
| `calibration.engine` / `.hardware` | this task's engine string and GPU |
| `calibration.method` | the arithmetic you used, so the band can be re-derived |
| `gates.accuracy.{min,max}` | mean − ~5× the observed spread; `max` 1.0 |
| `gates.mean_output_tokens.{min,max}` | mean ± 10% |
| `hard_set_ids[]` | the problems wrong in **every** run — this is the anti-cheat set |
| `gates.hard_set_accuracy.max` | above what the reference scores on them (it scores 0.0), below a lookup |
| `request.*` | the model card's recommended sampling; `chat_template_kwargs.enable_thinking` |

**stress-longctx** → `tests/stress-longctx/reference.json`:

| field | how |
|---|---|
| `calibration.runs[]` | `{server, probe_accuracy, completion_rate, probe_partner_confusions, burst_wall_s}` |
| `gates.probe_accuracy.min` | below the reference's worst run |
| `workload.background_min_output_tokens` | below the **minimum** output count seen across runs, not the mean |
| `workload.background_short_band` | 0.9 — below this fraction of the floor counts as truncation, not noise |
| `gates.requests_failed.max` / `.requests_truncated.max` | 0 — a dropped or genuinely short request is the server |
| `gates.requests_short.max` | a few, of the request count — this absorbs the tokenizer round trip |

~90 min for math500, ~20 min for stress-longctx, per run.

### 7. The engine pin — automatic

`tools/task_build.py` resolves the image digest from the registry API and writes `engine.json`:
`image`, `image_digest`, `engine`, `source_path_in_image`, `reference_launch_command`, `model.{name,hf_repo,
revision,path}`, `hardware.*`, and `draft_model.*` when speculative decoding is used. Nothing to run — but
check `image_digest` is not `null`, or the entry pins a mutable tag.

### Where a number must NEVER go

- Into the brief's prose. `render.py` builds §2 from the measurements; there is no hand-written baseline.
- Into `components/`. Those files are shared across tasks that compose the component; any hardware- or
  model-specific number placed there will misdescribe other tasks.
- Into a `notes` field. Rejected by `task_check`: fields carry measurements, prose carries conclusions, and
  the conclusions are the engagement's job.

## Measuring engine memory: hold the GPU fixed or you measure the card

The KV pool is sized from free memory sampled *after* weights load, and that varies between instances of
the same GPU. On an L40S, identical flags gave:

```
Load weight end. avail mem=29.20 GB  ->  KV 270,066 tokens, max_mamba_cache_size 82
Load weight end. avail mem=26.22 GB  ->  KV 231,312 tokens, max_mamba_cache_size 69
```

A 14% swing with nothing changed. Two runs at the same state agreed to 0.06%. Comparing pools across
sandboxes with different post-load free memory can invert apparent flag effects; launching configs under
matched memory state shows both levers behave monotonically. **Compare `Load weight end. ... avail mem=` before comparing pools.**

The sizing path, verified against the v0.5.19 source:

```
R       = free_after_weights - pre_model_load_memory * (1 - mem_fraction_static)
B_mamba = R * r/(1+r)                              r = mamba_full_memory_ratio (default 0.9)
K       = (B_mamba - p(1+D)) / (p(1 + D/ratio))    ratio = 5 for extra_buffer with overlap
max_running_requests = K // ratio
tokens  = (R - mamba_state - intermediate) // cell_size
```

`mem_fraction_static` is monotone *increasing* in the pool; it cannot shrink it. Both levers work, and they
trade differently: `mem_fraction` buys context **and** concurrency, while lowering the ratio buys context by
**spending** concurrent requests. Prefer `mem_fraction`.

Check the usable context directly rather than extrapolating from the pool -- speculative decoding reserves a
chunk of it. Send prompts at the traffic's p100 length and see what is accepted.

## What `task_check.py` enforces

**complete** — `task.toml`, `engine.json`, and for the traffic and every test: `run.sh`, `reference.json`,
and its code or data.

**coherent** — every calibration names *this* task's GPU; no per-model side blocks
(`calibration["qwen3.8-27b"]` is how a half-migrated file hides); no prose `notes` under
`reference_measurements` or `calibration`; every object matches `schema.py`, with any key in neither the
required nor the optional list rejected.

**isolated** — no metadata file mentions another task's model or GPU. Data payloads are exempt: the WikiText
corpus contains "702B" and means nothing by it.

**the grader set** — present; measured on this task's GPU; prices identical to the agent's copy; a seed
**different** from the agent's; probes present; and its own description matching the file it is in.

## Calibration pitfalls

- **An SLO set on the dev seed that does not bind on the grader seed.** Session mixes vary across seeds (for
  example, 41.4 s TTFT p90 on one draw versus 0.70 s on another). Set the SLO from the dev seed, then verify
  where it lands on the grader seed before finalizing it.
- **A threshold set from one run.** Single-run minimums can miss normal decode/tokenize round-trip spread;
  use at least three reference runs for any calibrated band.
- **Zero-tolerance rates over small samples.** Requiring `completion_rate >= 1.0` across 160 requests fails on
  a single round-trip count artifact. Tier by failure kind instead: `requests_failed <= 0`,
  `requests_truncated <= 0`, `requests_short <= 5`.
- **Interpretation in the data files.** Fields carry measurements; prose carries conclusions, and drawing
  conclusions belongs to the agent. `notes` is rejected for this reason.
