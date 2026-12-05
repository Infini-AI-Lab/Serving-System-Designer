# poisson-random-1k

Open-loop load with Poisson arrivals and random-length ShareGPT prompts — SGLang's serving benchmark
(`python -m sglang.benchmark.serving --dataset-name random --request-rate R`). Requests keep arriving at the rate you
choose whether or not your server keeps up. The score is **income per GPU-hour**, as long as the SLO holds.

## Run it

```bash
SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=<the model in §3 of the brief> RESULT_DIR=/tmp/poisson \
REQUEST_RATE=2 SLO='{"ttft_s": {"percentile": 90, "max": 2}, "tpot_s": {"percentile": 90, "max": 0.1}}' \
bash /traffic/poisson-random-1k/run.sh
cat /tmp/poisson/result.json
```

Parameters (`reference.json` → `parameters`):

| parameter | set by | range | meaning |
|---|---|---|---|
| `request_rate` | the system (`/workspace/system.json`) | 0.25–256 req/s, default 1.0 | mean Poisson arrival rate |
| `concurrency` | the system (`/workspace/system.json`) | 1–4096, default none | client-side cap on requests in flight, like `--max-concurrency`; a capped request waits, and the wait counts towards its latency |
| `duration_s` | development only (`DURATION_S=...` in your own runs) | 60–600 s | arrival window; acceptance uses the scenario's value (600 s) |

Acceptance runs the same `run.sh` with the scenario's SLO, your `system.json` load, e.g.
`{"traffic": {"poisson-random-1k": {"request_rate": 3.5}}}`, and the full duration.

## What it sends

- **Arrivals:** exponential gaps with mean 1/rate (Poisson), for 600 s; in-flight requests may finish within 120 s more.
- **Requests:** input length uniform in [1, 1024] tokens, output length uniform in [1, 1024] (SGLang's defaults
  `--random-input-len 1024 --random-output-len 1024 --random-range-ratio 0.0`). The prompt is a ShareGPT first-turn
  prompt (`data/prompts.jsonl.gz`, 20,000 of them), tokenized and truncated to the input length, or repeated until it
  reaches it, as SGLang's `random` dataset does. Request i is identical at every rate; no prompt is used twice within
  20,000 requests.
- `POST /v1/completions`, `prompt` as token ids, `stream: true`, `stream_options.include_usage`, `temperature: 0`,
  `ignore_eos: true`, `skip_special_tokens: false`, `max_tokens` = the output length. One warmup request first, not
  counted.

## Where everything else lives

This file describes the traffic and nothing else. Scoring, prices, the SLO and the acceptance gates are in
`/engagement/instruction.md`; the reference server's measured numbers for this model and GPU are in
`reference.json` → `reference_measurements`. Neither is repeated here: this file is shared by every task that
replays this traffic, so a price or a measurement written into it is wrong for the next model or the next GPU.
