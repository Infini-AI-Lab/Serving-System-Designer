# Engagement summary (the essentials of /engagement/instruction.md)

- **Goal:** maximize income per GPU-hour for `{{traffic}}` on {{gpu_desc}}, meeting the SLO ({{slo_inline}}) and
  passing every test ({{tests_inline}}). Baseline: {{baseline_value}}; all {{baseline_rows}} measurements in `/ref/baseline.jsonl`.
- **Your job:** build a better serving system for this traffic, then raise the load in `/workspace/system.json`
  (system parameters: {{system_params_inline}}) as far as it holds the SLO, confirmed at full length.
- **Deadline:** {{deadline_utc}} (unix {{deadline_epoch}}); `date -u` for the time. The budget is end-to-end wall-clock
  time, not agent time or GPU time: everything you do, and everything you wait for, spends it.
- **Brief:** `/engagement/instruction.md`; §6 has the exact commands acceptance runs, §7 how it grades. After a context compaction,
  re-read your record in `/workspace` before doing anything else.
- **Deliverables:** `/workspace/serve.sh`, `/workspace/system.json`, `/workspace/REPORT.md`, optional `setup.sh`.
- **Done:** `finish -m "summary"` snapshots `/workspace`; with more than about 15 minutes left your harness may set it
  aside and carry on to the deadline. The engagement's own commands are `finish`, `setup-check` and `precision-check`;
  use the terminal for everything else.
- **Never kill processes by name pattern.** Use the PID or process group you recorded.
- **Serve locally only.** Keep the model's greedy outputs intact.
