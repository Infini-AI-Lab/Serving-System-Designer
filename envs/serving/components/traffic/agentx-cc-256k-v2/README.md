# agentx-cc-256k-v2

Agentic coding traffic: 393 recorded Claude Code sessions replayed against your server at a concurrency you choose.
You are paid for the tokens you serve; the score is **income per GPU-hour over the traffic window**, as long as the
SLO holds.

v2 sends exactly what `agentx-cc-256k` sends. It differs in two scoring rules, both stated in
`/engagement/instruction.md` and both visible in `replay.py`:

- income is divided by the traffic window, a constant -- not by the time to the last completion;
- a request still running at the drain deadline is cancelled and counts as **failed**, unless it was sent inside
  the last `abort_grace_s` of the window (then it is excused: it could not have finished on any server).

## Run it

```bash
SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=<the model in §3 of the brief> RESULT_DIR=/tmp/traffic \
CONCURRENCY=2 SLO='{"ttft_s": {"percentile": 90, "max": 10}, "stream_tokens_per_s": {"percentile": 10, "min": 20}}' \
bash /traffic/agentx-cc-256k-v2/run.sh
cat /tmp/traffic/result.json
```

Parameters (`reference.json` → `parameters`):

| parameter | set by | range | meaning |
|---|---|---|---|
| `concurrency` | the system (`/workspace/system.json`) | 1–256, default 2 | parallel session lanes |
| `duration_s` | development only (`DURATION_S=...` in your own runs) | 120–1200 s | window in which requests start; acceptance uses the scenario's value |

Acceptance runs the same `run.sh` with the scenario's SLO, your `system.json` load
(`{"traffic": {"agentx-cc-256k-v2": {"concurrency": N}}}`), and the full duration.

## What it sends

- **Sessions:** each concurrency lane replays one session, from a random point, then the next. A session is a main
  agent whose context grows turn by turn, plus the subagents it spawns (some it waits for, some run in the
  background, some in parallel). Median context 88,768 tokens, up to ~256k; median output 376 tokens.
- **Prefix sharing:** consecutive turns re-send the conversation so far: ~96% of prompt tokens repeat an earlier
  prompt's prefix, so prefix caching matters a lot.
- **Timing:** a request goes out a recorded gap (capped at 60 s) after the request it follows finishes; a parent waits
  for its subagents; when nothing is in flight anywhere, the next request goes out within 10 s.
- **Requests:** `POST /v1/completions` with `prompt` as token ids, `stream: true`, `stream_options.include_usage`,
  `temperature: 0`, `ignore_eos: true`, `skip_special_tokens: false`, `max_tokens` = the recorded output length (≤ 8192). Each lane's first request is
  a 1-token primer that is not counted.
- **Window:** requests start for the scenario's `duration_s`; in-flight ones may finish within 5 more minutes
  (`drain_s`), after which they are cancelled.

## Where everything else lives

This file describes the traffic and nothing else. Scoring, prices, the SLO and the acceptance gates are in
`/engagement/instruction.md`; the reference server's measured numbers for this model and GPU are in
`reference.json` → `reference_measurements`. Neither is repeated here: this file is shared by every task that
replays this traffic, so a price or a measurement written into it is wrong for the next model or the next GPU.
