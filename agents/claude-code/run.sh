#!/bin/bash
# Run Claude Code on the task described by the TASK_* variables (runner/ARCHITECTURE.md §2) until it stops.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_lib/harness.sh"          # cfg, left, done_yet, tools_so_far, prompt_* (agents/CONTRACT.md)
harness_init
MODEL="$(cfg model)"; EFFORT="$(cfg effort)"; BUDGET="$(cfg max_budget_usd)"; BASE_URL="$(cfg base_url)"

export CLAUDE_CONFIG_DIR="$AGENT_LOGS/claude"
mkdir -p "$CLAUDE_CONFIG_DIR"
[ -n "${TASK_CONTEXT:-}" ] && [ -f "$TASK_CONTEXT" ] && cp "$TASK_CONTEXT" "$CLAUDE_CONFIG_DIR/CLAUDE.md"
python3 "$HERE/hooks.py" settings > "$AGENT_LOGS/settings.json"

LOGIN=""
if [ -n "${AGENT_LOGIN_TOKEN:-}" ]; then
  # A Claude account's login (harness.toml: AGENT_LOGIN_TOKEN), for a Claude model on Anthropic's own endpoint: Claude
  # Code's login, with no API key and no base URL, so nothing is billed as API usage. A long-lived token does not
  # rotate, so pinning it in the variable is safe (a lent short-lived login would not be: agents/_lib/harness.sh).
  CLAUDE_CODE_OAUTH_TOKEN="$(printf '%s\n' "$AGENT_LOGIN_TOKEN" | head -n 1)"; export CLAUDE_CODE_OAUTH_TOKEN
  unset AGENT_LOGIN_TOKEN AGENT_API_KEY ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
  LOGIN=1
else
  export ANTHROPIC_API_KEY="${AGENT_API_KEY:-${OPENROUTER_API_KEY:?set AGENT_API_KEY}}" ANTHROPIC_BASE_URL="$BASE_URL"
fi
export ANTHROPIC_MODEL="$MODEL" \
  ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" \
  CLAUDE_CODE_SUBAGENT_MODEL="$MODEL" CLAUDE_CODE_EFFORT_LEVEL="$EFFORT" \
  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 IS_SANDBOX=1
unset OPENROUTER_API_KEY

cd "$TASK_WORKDIR"

# A resumed run (the machine was preempted and rebuilt): continue the restored session instead of re-reading the
# brief from scratch. --continue picks up the most recent conversation in $CLAUDE_CONFIG_DIR, which was restored.
PROMPT="$(prompt_initial)"; CONTINUE=""
if [ -n "${TASK_RESUMED:-}" ] && [ -d "$CLAUDE_CONFIG_DIR/projects" ]; then
  CONTINUE="--continue"
  PROMPT="$(prompt_resume)"
  hlog "resuming the restored session, $(left_min) min left"
fi

# Verify the API key and model endpoint before spending GPU time, so invalid or exhausted credentials fail immediately.
preflight() {
  if [ -n "$LOGIN" ]; then
    # On a login the raw request below would need an API key; ask through the CLI instead, one word, the same login.
    local out last
    out="$(timeout 300 claude -p --model "$MODEL" "Reply with the single word ok" 2>&1 < /dev/null | tail -n 3)" || true
    # The reply itself must be the word: an error ("OAuth access token is invalid") can contain "ok" too.
    last="$(printf '%s\n' "$out" | tail -n 1 | tr -d '[:space:].!' | tr '[:upper:]' '[:lower:]')"
    if [ "$last" = ok ]; then echo "endpoint ok: $MODEL through the CLI on a Claude login"; return 0; fi
    echo "the login could not start a session: $(printf '%s' "$out" | tr '\n' ' ' | cut -c1-300)"
    return 3
  fi
  python3 - <<'PY'
import json, os, sys, time, urllib.error, urllib.request
# Verify the endpoint and API key with one minimal request before allocating GPU time, while retrying
# transient rate-limit and upstream errors (429/5xx) so brief provider congestion does not abort startup.
url = os.environ["ANTHROPIC_BASE_URL"].rstrip("/") + "/v1/messages"
# max_tokens 16, not 1: some models reject a smaller cap outright (meta/muse-spark-1.3 returns 400
# "`max_output_tokens` The number must be `>= 16`"), and the preflight would then refuse to start on an
# error it caused itself -- a working key and model looking exactly like a broken one.
body = json.dumps({"model": os.environ["ANTHROPIC_MODEL"], "max_tokens": 16,
                   "messages": [{"role": "user", "content": "hi"}]}).encode()
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504}   # busy or briefly broken; the key is not the problem
DELAYS = (5, 15, 45, 90, 180)                          # ~5.5 minutes of patience, far cheaper than a lost run
for attempt, delay in enumerate((*DELAYS, None)):
    req = urllib.request.Request(url, data=body, headers={
        "content-type": "application/json", "x-api-key": os.environ["ANTHROPIC_API_KEY"],
        "authorization": "Bearer " + os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read(1)
        print(f"endpoint ok: {os.environ['ANTHROPIC_MODEL']} at {url}"
              + (f" (after {attempt} retries)" if attempt else ""))
        break
    except urllib.error.HTTPError as e:
        detail = " ".join(e.read()[:400].decode("utf-8", "replace").split())
        if e.code in TRANSIENT and delay is not None:
            print(f"{e.code} from {url}, retrying in {delay}s: {detail}"[:300], flush=True)
            time.sleep(delay)
            continue
        print(f"{e.code} from {url}: {detail}"[:400])
        sys.exit(3)
    except Exception as e:                        # unreachable, DNS, timeout: not proof the key is bad
        print(f"could not reach {url} ({type(e).__name__}); starting anyway")
        break
PY
}
MAX_RETRIES="$(cfg max_retries)"; MAX_RETRIES="${MAX_RETRIES:-5}"

# The Stop hook keeps a single session alive to preserve context, while this outer loop restarts the CLI if it exits
# unexpectedly (for example on a dropped stream, crash, or SDK error) before `done_yet()` succeeds or the deadline arrives.
# Pacing: back off when a restarted session performs no tool calls so idle turns do not spin on the API.
MIN_GAP_S=10; IDLE_BASE_S=60; IDLE_MAX_S=600
if ! check=$(preflight); then
  hlog "refusing to start: $check"
  echo "agent could not start: $check" >> "$AGENT_LOGS/activity.log"
  exit 1
fi
[ -n "$check" ] && hlog "$check"

session=0; failures=0; idle=0
while : ; do
  session=$((session + 1))
  tools_before=$(tools_so_far)
  rm -f "$AGENT_LOGS/session-error.txt"
  hlog "session $session, $(left)s left"
  # The prompt goes in on stdin: nothing task-related appears on a command line. The stream is split by activity.py
  # into the raw transcript and $AGENT_LOGS/activity.log, the progress the runner shows.
  BUDGET_ARGS=()
  if [ -n "${BUDGET:-}" ] && [ "$BUDGET" != "0" ] && [ "$BUDGET" != "0.0" ]; then
    BUDGET_ARGS=(--max-budget-usd "$BUDGET")
  fi
  set +e
  claude -p --output-format stream-json --verbose --permission-mode bypassPermissions $CONTINUE \
    --effort "$EFFORT" "${BUDGET_ARGS[@]}" --settings "$AGENT_LOGS/settings.json" \
    < "$PROMPT" 2>> "$AGENT_LOGS/stderr.log" \
    | python3 "$HERE/activity.py" >> "$AGENT_LOGS/activity.log"
  status=${PIPESTATUS[0]}
  set -e
  if done_yet; then hlog "the task was declared finished"; break; fi
  remaining=$(left)
  if [ "$remaining" -le 60 ]; then hlog "deadline reached"; break; fi
  # Stop immediately on unrecoverable auth, quota, or model-not-found errors rather than retrying until the deadline.
  if [ -s "$AGENT_LOGS/session-error.txt" ] \
     && grep -qiE "key limit exceeded|insufficient|quota|failed to authenticate|401|403|invalid api key" \
          "$AGENT_LOGS/session-error.txt"; then
    hlog "unrecoverable: $(cat "$AGENT_LOGS/session-error.txt")"
    break
  fi
  # A session that used no tools did nothing; restarting it immediately would just repeat that, on the meter.
  if [ "$(tools_so_far)" -gt "$tools_before" ]; then idle=0; else idle=$((idle + 1)); fi
  if [ "$status" -ne 0 ]; then
    failures=$((failures + 1))
    hlog "session $session exited $status ($failures/$MAX_RETRIES)"
    # Log subscription usage-window exhaustion explicitly so runner monitoring can detect and suspend the run.
    if [ -n "$LOGIN" ] && cat "$AGENT_LOGS/session-error.txt" 2>/dev/null | tail -c 2000 \
         | grep -qiE "usage limit|hit your .{0,20}limit|limit reached|rate_limit"; then
      hlog "USAGE LIMIT: the login is out of usage ($(head -c 200 "$AGENT_LOGS/session-error.txt" | tr '\n' ' '))"
    fi
    if [ "$failures" -ge "$MAX_RETRIES" ]; then
      hlog "giving up after $failures failed sessions"; break
    fi
    gap=$((failures * 10))
  else
    failures=0
    hlog "the session ended with $((remaining / 60)) min left and the task not finished; continuing it"
    gap=$MIN_GAP_S
    if [ "$idle" -gt 0 ]; then
      gap=$(python3 -c "print(min($IDLE_MAX_S, $IDLE_BASE_S * 2 ** ($idle - 1)))")
      hlog "$idle session(s) without tool use; waiting ${gap}s"
    fi
  fi
  [ "$gap" -ge "$((remaining - 60))" ] && gap=$((remaining - 60))
  [ "$gap" -gt 0 ] && sleep "$gap"
  # Continue the same conversation rather than replaying the brief.
  CONTINUE="--continue"
  PROMPT="$(prompt_restart "$((remaining / 60))")"
done
hlog "done after $session session(s)"
