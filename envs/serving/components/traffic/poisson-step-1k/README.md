# poisson-step-1k

Open-loop ShareGPT load with a step increase and decrease in arrival rate. The same service runs continuously
through baseline, peak and recovery; existing requests keep running when the rate changes. The score is **income
per GPU-hour over the arrival window**, with completion and optional faithfulness gates. Like
`poisson-random-1k`, supplying `SLO` enables hard SLO checks; this plugin does not read `SLO_GATE`.

## Run it

```bash
SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=<the model in §3 of the brief> RESULT_DIR=/tmp/step \
REQUEST_RATE=2 SLO='{"ttft_s": {"percentile": 90, "max": 2}, "tpot_s": {"percentile": 90, "max": 0.1}}' \
bash /traffic/poisson-step-1k/run.sh
cat /tmp/step/result.json
```

Parameters (`reference.json` → `parameters`):

| parameter | set by | range | meaning |
|---|---|---|---|
| `request_rate` | the system (`/workspace/system.json`) | 0.25–256 req/s, default 1 | baseline rate; phase multipliers determine the other rates |
| `concurrency` | the system (`/workspace/system.json`) | 1–4096, default none | optional client cap; waiting counts towards latency |
| `duration_s` | development only (`DURATION_S=...`) | 60–600 s, default 600 | total arrival window; acceptance uses the task's preset |

For example: `{"traffic": {"poisson-step-1k": {"request_rate": 2}}}`. The task owns the phase fractions and
rate multipliers in `reference.json` → `run.phases`; they are fixed during optimization.

## What it sends

The default 600 s schedule is:

| phase | interval | rate at `REQUEST_RATE=2` |
|---|---|---|
| baseline | 0–120 s | 2 req/s |
| peak | 120–240 s | 10 req/s |
| recovery | 240–600 s | 2 req/s |

The configured rate changes immediately at each boundary. Each phase has independent exponential gaps, so the
actual count in any second is random, not exactly its nominal rate. No request is forced at a boundary. Shorter
development runs scale all phase lengths proportionally. The schedule is open loop: server responses do not
control arrivals. After the arrival window there is one shared 120 s drain; requests still waiting or running at
its deadline are cancelled and counted as failures, including late arrivals.

Requests use the same bundled 20,000 ShareGPT first-turn prompts and seed/index-based lengths as
`poisson-random-1k`. Input and output lengths are uniform in [1, 1024] tokens by default. Prompts are truncated or
repeated to the input length. Changes to the rate schedule do not change the content of request i. The source,
revision and SHA-256 of the bundled data are recorded in `reference.json`; `make_prompts.py` rebuilds it.

Requests stream through `/v1/completions`, greedy, `ignore_eos: true`, with usage reporting. One warmup request is
not counted. Client-side concurrency waiting counts in latency, and every scheduled arrival counts in completion.
`make_probes.py` generates optional model/seed-specific faithfulness probes, as in the original Poisson plugin.

## Results and calibration

`result.json` follows the existing `{gate, metrics, summary}` format. Overall token billing, completion and SLO
checks follow `poisson-random-1k`; the income denominator is the fixed arrival window, so finishing work during
drain cannot reduce the score. `metrics.phases` adds completion counts, TTFT/e2e p90 and outstanding requests at
each phase boundary. Phase completion and latency group by **scheduled arrival**, even when a request finishes
in a later phase or during drain. These counts do not measure completions per second within a phase.

`outstanding_at_end` counts all previously arrived requests unfinished at that boundary, including requests
waiting for the client concurrency cap. It is an external backlog observation, not an engine queue or KV-cache
measurement. It cannot alone prove when the service fully recovered. Aggregate latencies can hide a short peak;
inspect phase metrics alongside the overall result. No arbitrary recovery threshold is shipped as a gate.

The completion threshold is **>= 99%** of all arrivals. Missing output usage, output more than four tokens short
of the requested length, HTTP errors and unfinished requests at the drain deadline count as failures. Configured
faithfulness probes add their own check. Peak latency, boundary backlog and recovery latency are reported;
there is no separate recovery pass/fail threshold.

See [saved result analysis](ANALYSIS.md) for tables and plots generated from `result.json` and `details.json`.
