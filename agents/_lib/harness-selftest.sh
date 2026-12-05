#!/bin/bash
# The credit pause, the error classes and the stop marker of agents/_lib/harness.sh. Usage: bash agents/_lib/harness-selftest.sh
cd "$(dirname "$0")/../.." && LOGS=$(mktemp -d) && trap 'rm -rf "$LOGS"' EXIT && bash /dev/stdin "$LOGS" <<'TEST'
set -e
source agents/_lib/harness.sh
export AGENT_LOGS=$1 AGENT_CONFIG='{"base_url":"http://stub"}' TASK_INSTRUCTION=/dev/null TASK_WORKDIR=/tmp TASK_DEADLINE=$(( $(date +%s) + 3600 ))
harness_init
k() { printf '%s' "$1" > $AGENT_LOGS/session-error.txt; session_error_kind; }
[ "$(k '403: {"message":"Key limit exceeded (total limit). $50.00 of $50.00 used"}')" = billing ]
[ "$(k '403 Failed to authenticate. API Error: 403 Key limit exceeded')" = billing ]
[ "$(k 'HTTP 402 Payment Required')" = billing ]
[ "$(k '401 Unauthorized: invalid api key')" = terminal ]
[ -z "$(k 'No endpoints found matching your provider preferences')" ]
[ "$(k 'deepseek/x is not a valid model ID')" = terminal ]
[ -z "$(k '429 rate limited, retry after 10s')" ]
[ -z "$(k '503 upstream error')" ]
[ -z "$(k 'stream ended at byte 4020')" ]
[ "$(retry_gap 1)" = 10 ] && [ "$(retry_gap 3)" = 40 ] && [ "$(retry_gap 9)" = 300 ]
k 'Key limit exceeded' > /dev/null
PARK_POLL_S=1; ( sleep 3; touch $AGENT_LOGS/resume-now ) & 
park_for_credit; [ -s $AGENT_LOGS/pauses.jsonl ] && grep -q "operator said so" $AGENT_LOGS/pauses.jsonl
grep -q "PAUSED" $AGENT_LOGS/activity.log && grep -q "RESUMED" $AGENT_LOGS/activity.log
grep -q "ran out of credit" "$(prompt_after_credit)"
TASK_DEADLINE=$(( $(date +%s) + 200 )); PARK_FLOOR_S=300
if park_for_credit; then echo "FAIL: parked past the deadline"; exit 1; fi
harness_supervised; [ -e $AGENT_LOGS/harness-supervised ] && [ ! -e $AGENT_LOGS/harness-stopped ]
harness_stopped "deadline reached"; grep -q deadline $AGENT_LOGS/harness-stopped
echo "ok: billing parks until credit or the operator, ends at the deadline; auth ends; transient errors retry"
# The finish floor follows the agent's own finish gate: 5% of a 12-hour budget is 36 minutes, more than the 15-minute floor.
date +%s > $AGENT_LOGS/engagement-start; TASK_DEADLINE=$(( $(date +%s) + 43200 ))
[ "$(finish_floor_s)" = 900 ] || { echo "FAIL: with no gate the floor is not FINISH_FLOOR_S: $(finish_floor_s)"; exit 1; }
AGENT_CONFIG='{"base_url":"http://stub","finish_gate_fraction":0.05}'
[ "$(finish_floor_s)" -ge 2150 ] && [ "$(finish_floor_s)" -le 2160 ] || { echo "FAIL: the floor ignores the gate: $(finish_floor_s)"; exit 1; }
echo "ok: a finish the agent's gate allows is not set aside"
# A lent login (runner/claude_login.py): a 401 is a wait for the next token, not the end; without one it stays terminal.
CC='Failed to authenticate. API Error: 401 OAuth access token is invalid.'
[ "$(k "$CC")" = terminal ] || { echo "FAIL: without a lent login a 401 is not terminal"; exit 1; }
export AGENT_LOGIN_FILE=$AGENT_LOGS/login-token; umask 077; printf 'sk-ant-oat01-first' > $AGENT_LOGIN_FILE
[ "$(k "$CC")" = login ] && [ "$(k '401 Unauthorized')" = login ] || { echo "FAIL: a 401 under a lent login is not a login wait"; exit 1; }
[ "$(k 'Key limit exceeded')" = billing ] || { echo "FAIL: billing lost to the login class"; exit 1; }
login_from_file; [ "$CLAUDE_CODE_OAUTH_TOKEN" = sk-ant-oat01-first ] || { echo "FAIL: the session did not take the lent token"; exit 1; }
k "$CC" > /dev/null; TASK_DEADLINE=$(( $(date +%s) + 3600 )); LOGIN_POLL_S=1
( sleep 2; printf 'sk-ant-oat01-second' > $AGENT_LOGIN_FILE.new; mv $AGENT_LOGIN_FILE.new $AGENT_LOGIN_FILE ) &
park_for_login || { echo "FAIL: the new login did not end the wait"; exit 1; }
login_from_file; [ "$CLAUDE_CODE_OAUTH_TOKEN" = sk-ant-oat01-second ] || { echo "FAIL: the resumed session kept the old token"; exit 1; }
grep -q "login expired" "$(prompt_after_login)" || { echo "FAIL: the resume prompt does not say why"; exit 1; }
# With the runner's credentials file beside the token, the session's .credentials.json is a link to it and no variable
# pins a token: Claude Code re-reads the file when it changes, so a running session takes the next renewal.
printf '{"claudeAiOauth":{"accessToken":"sk-ant-oat01-second"}}' > $AGENT_LOGS/credentials.json
export CLAUDE_CONFIG_DIR=$AGENT_LOGS/cli-config CLAUDE_CODE_OAUTH_TOKEN=sk-ant-oat01-stale
login_from_file
[ -z "${CLAUDE_CODE_OAUTH_TOKEN:-}" ] && [ "$(readlink $CLAUDE_CONFIG_DIR/.credentials.json)" = $AGENT_LOGS/credentials.json ] || \
  { echo "FAIL: the session's login is not a link to the runner's credentials file"; exit 1; }
login_from_file; [ -L $CLAUDE_CONFIG_DIR/.credentials.json ] || { echo "FAIL: a second session lost the link"; exit 1; }
rm -f $AGENT_LOGS/credentials.json; unset CLAUDE_CONFIG_DIR
grep -rq "sk-ant-oat01" $AGENT_LOGS/harness.log $AGENT_LOGS/activity.log 2>/dev/null && { echo "FAIL: a token reached a log"; exit 1; }
TASK_DEADLINE=$(( $(date +%s) + 30 )); if park_for_login; then echo "FAIL: waited for a login past the deadline"; exit 1; fi
unset AGENT_LOGIN_FILE
echo "ok: a lent login: each session takes the newest token; a 401 waits for the next one, never past the deadline"
TEST
