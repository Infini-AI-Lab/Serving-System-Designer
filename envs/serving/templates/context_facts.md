# Engagement summary

- **Goal:** maximize income per GPU-hour for `{{traffic}}` on {{gpu_desc}}, with the SLO ({{slo_inline}}) and every
  test ({{tests_inline}}). Baseline: {{baseline_value}}; all {{baseline_rows}} measurements in `/ref/baseline.jsonl`.
- **System parameters:** {{system_params_inline}}, in `/workspace/system.json`.
- **Deadline:** {{deadline_utc}} (unix {{deadline_epoch}}). The budget is end-to-end wall-clock time, not agent time or GPU time.
- **Brief:** `/engagement/instruction.md`. **Contract:** `/ref/CONTRACT.md`.
- **Deliverables:** `/workspace/serve.sh`, `/workspace/system.json`, `/workspace/REPORT.md`, optional `setup.sh`.
- **Done:** `finish -m "summary"` snapshots `/workspace` and ends the engagement.
