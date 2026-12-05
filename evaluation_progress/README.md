# `evaluation_progress/` — Summarized Benchmark Results

This directory holds the summarized evaluation tables for **Serving System Designer (SSD)**, following the same layout as [`Server-Bench`](https://github.com/Infini-AI-Lab/Server-Bench) and [`Compression-Bench`](https://github.com/Infini-AI-Lab/Compression-Bench). Raw per-run transcripts and sandbox artifacts (`runs/`) are not committed to the repository.

| File | Description |
| --- | --- |
| [`main_results.csv`](main_results.csv) | Main 10-hour held-out evaluation across all six H200 NVL deployments and the 2× L40 hardware generalization deployment: SSD (`s800-ssd`, Claude Sonnet 5.5 at maximum effort), 10-hour SMAC configuration search (`SMAC-tuned`), and stock SGLang (`Reference SGLang`), ordered by mean held-out revenue (`reward_usd_per_gpu_h`). |
| [`ablations.csv`](ablations.csv) | Controlled 4-hour architecture ablations separating guidance, inner loop, outer loop, and asynchronous loop overlap (`Nemotron 3.5 Super`), 10-hour single-loop comparisons against `Goal only` and `Plain Claude Code` (`Qwen3.8-27B FP8`), and multiplicative subsystem speedup factors across the six 10-hour deployments. |

## Evaluation Protocol

- **Metric (`reward_usd_per_gpu_h`):** Mean token revenue in USD per GPU-hour across three unseen evaluation seeds (`20260915`, `20260917`, `20260918`) on `agentx-cc-256k-v2` (900 s request-arrival window + up to 300 s drain) at native checkpoint precision. Any submission that fails server startup, ≥99% request completion, native precision (`precision-check`), or any of the five behavioral/accuracy test suites (`math500`, `stress-longctx`, `usage-audit`, `longctx-256k`, `toolcall`) receives `0`.
- **Latency SLOs (`worst_p90_ttft_s`, `worst_p10_tps`, `slo_seeds_met`):** Worst-seed p90 time-to-first-token (s) and worst-seed p10 single-stream decode speed (tokens/s) across the three held-out seeds, plus how many of the three held-out seeds met both latency targets (`slo_gate = false` reports SLO attainment alongside revenue). Where SMAC's top development-revenue candidate missed an SLO on held-out seeds, the first SMAC candidate meeting all-seed SLOs (`SMAC-tuned (all-SLO)`) is also listed.
- **API Cost (`api_cost_usd`, `outer_api_cost_usd`):** Public list-price token expenditure across the full 10-hour engagement and the outer loop's share of that spend. An empty cell denotes a field not applicable to a non-LLM baseline or not separately tabulated in the paper.

## Columns (`main_results.csv`)

| Column | Meaning |
| --- | --- |
| `deployment`, `task`, `gpus`, `budget_h` | Deployment name, task ID under `envs/serving/tasks/`, GPU configuration, and optimization wall-clock budget (hours). |
| `rank` | Rank by `reward_usd_per_gpu_h` within each deployment. |
| `system`, `kind`, `agent_cli`, `reasoning_effort` | Evaluated system (`SSD (Claude Sonnet 5.5)`, `SMAC-tuned (10h)`, `SMAC-tuned (all-SLO)`, `Reference SGLang`), category (`agent`, `baseline`, `reference`), agent CLI (`claude-code`), and reasoning effort (`max`). |
| `status`, `tests_passed` | Acceptance gate verdict (`passed` / `not passed`) and behavioral/accuracy test suites passed (`5/5`). |
| `reward_usd_per_gpu_h`, `concurrency` | Mean held-out revenue (`$/GPU-h`) and delivered session concurrency `c` (`system.json`). |
| `seed1_usd_per_gpu_h`, `seed2_usd_per_gpu_h`, `seed3_usd_per_gpu_h` | Held-out revenue (`$/GPU-h`) on seeds `20260915`, `20260917`, and `20260918`. |
| `worst_p90_ttft_s`, `worst_p10_tps`, `slo_seeds_met` | Worst held-out seed p90 TTFT (s), worst held-out seed p10 stream decode TPS (tok/s), and fraction of held-out seeds meeting both SLO bounds. |
| `x_reference`, `x_tuned` | Held-out revenue ratio relative to `Reference SGLang` and `SMAC-tuned (10h)`. |
| `api_cost_usd`, `outer_api_cost_usd` | Total agent API token cost (USD at list prices) and the outer loop's share (USD). |
