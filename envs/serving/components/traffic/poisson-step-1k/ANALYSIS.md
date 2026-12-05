# Saved-result analysis

`analyze.py` reads saved `result.json` and `details.json` files. It does not launch a model, alter the plugin,
re-score a run or change its gate. Each `--run` names a directory containing those two files.

From the repository root, for example:

```bash
python envs/serving/components/traffic/poisson-step-1k/analyze.py \
  --run step=/path/to/step-results \
  --run control=/path/to/control-results \
  --out /tmp/step-analysis-seed2
```

The analysis environment needs matplotlib to generate plots. Add `--tables-only` to use the standard library
only. Install optional plotting dependencies in an analysis environment, rather than changing serving-engine
dependencies. The output directory must not exist; choose a new name for each analysis.

Outputs:

- `summary.csv` and `summary.md`: overall outcomes and the last 120 s arrival cohort.
- `phases.csv`: configured rates, arrival-cohort completion/latency, and phase-boundary outstanding counts.
- `windows.csv`: 60 s windows with configured/observed arrival rates, completion event rates, cohort latencies
  and outstanding requests at the window end. Drain windows are included.
- `analysis.json`: source paths, run configuration, original checks and analysis settings.
- `<label>-timeline.png` and `.pdf`: each run's request rates, latency cohorts and outstanding-request curve.

`--window-s`, `--tail-s` and `--min-samples` change analysis settings only. By default windows with fewer than
10 successful first-token observations are flagged as sparse and omitted from latency plots, but their estimates
remain in CSV. Ten samples is a display heuristic, not a confidence guarantee; inspect counts and use longer
windows when needed. Empty cohorts have blank/null latency and completion-rate entries, not zero latency.

Latency is grouped by when a request was scheduled to arrive, even if it completes later. Completion event rate
instead counts successful completions by their actual end time. Failed requests remain in completion statistics
but do not contribute to latency percentiles. Outstanding counts include client-side waiting and measure request
lifecycle, not engine queue length, KV-cache allocation or resource release.

The existing plugin rounds arrival offsets to milliseconds, so the analysis reconstructs each run's origin from
the median of `t_arrival - arrival_s`, with approximately 0.5 ms timing uncertainty. Absolute monotonic clocks are
never compared across runs. Per-run plots avoid assuming that runs with different lengths have aligned phases.

The tool adds no recovery threshold or automatic recovery-time claim. Before comparing two runs, review hardware,
launch configuration, warmup/cache state, seeds and request mix.
