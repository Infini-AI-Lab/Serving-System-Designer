# Reference: stock {{engine}} on {{gpu_desc}}

`/ref/launch.sh` is the baseline system:

```bash
{{launch_cmd}}
```

- **Engine:** {{engine}}, preinstalled (image `{{base_image}}`); its source is at `/ref/sglang` (editable install, so
  changes take effect on the next launch).
- **Model:** `{{model_path}}` = {{hf_repo}} @ `{{revision}}`.
- **What your server must implement:** `/ref/CONTRACT.md`.

## Baseline on the workload `{{traffic}}` (SLO: {{slo_inline}})

Baseline: {{baseline_value}} — {{baseline_detail}}. Measured on {{baseline_measured_on}}.
{{baseline_note}}

All {{baseline_rows}} measurements are in `/ref/baseline.jsonl`, one JSON object per line:
`launch_command`, `load`, `cache_hit`, `earnings_usd_per_gpu_hour`, `meets_slo`, `latency`,
`requests_completed`.

Full per-run numbers (TTFT, TPOT and end-to-end percentiles, decode speed, token counts) are in
`/traffic/{{traffic}}/reference.json` → `reference_measurements`.

## Acceptance tests on the reference

{{tests_table}}

Gates and calibration runs: `/tests/<name>/reference.json`.
