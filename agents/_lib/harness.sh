# Shared helpers for agent harnesses. Sourcing this is optional: agents/CONTRACT.md is the requirement, this file is
# only the tedious half of meeting it, written once. Everything here is deliberately small and predictable, because
# a harness holds a run worth hours and dollars and its bugs surface where they are hardest to watch.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/../_lib/harness.sh"
#   harness_init                       # check the task interface, make the directories
#   PROMPT="$(prompt_initial)"         # the brief, plus TASK_CONTEXT if the environment gave one
#   ... run the agent with < "$PROMPT" ...
#   done_yet && break                  # the agent declared itself finished
#   PROMPT="$(prompt_restart "$(left)")"
#
# Every prompt an agent is given is written under $AGENT_LOGS/prompts/, so a finished run shows exactly what it was
# told and when -- the same place for every harness, which is what makes two agents' runs comparable.

PROMPTS=""   # set by harness_init

harness_init() {
    : "${TASK_INSTRUCTION:?}" "${TASK_WORKDIR:?}" "${TASK_DEADLINE:?}" "${AGENT_LOGS:?}" "${AGENT_CONFIG:?}"
    PROMPTS="$AGENT_LOGS/prompts"
    mkdir -p "$PROMPTS"
    # Every S800 run has the model's whole 1M context: a smaller window compacts early, and below 131k dsh never did.
    # Claude Code's own models are left at the window it knows (write_context_window).
    local window; window="$(cfg context_window)"
    case "$(cfg model)" in claude-*) ;; *)
      [ "${window:-0}" -ge 1048576 ] 2> /dev/null \
        || hlog "WARNING: context_window is ${window:-unset}, under the model's 1048576: a smoke setting, or a mistake" ;;
    esac
}

hlog() { echo "[harness] $*" >> "$AGENT_LOGS/harness.log"; }

# One value out of the harness's [config] table, with the runner's --set overrides already applied.
cfg() { python3 -c "import json,os,sys; print(json.loads(os.environ['AGENT_CONFIG']).get(sys.argv[1], ''))" "$1"; }

# Claude Code gives a model it does not know a 200k-token window (its modelUsage says contextWindow 200000), so DeepSeek
# V4.1 Flash, a 1M model, compacted at a fifth of its context. CLAUDE_CODE_MAX_CONTEXT_TOKENS sets the window; it takes
# `context_window` from the config. Claude Code's own models keep the window it knows (Sonnet 5.5: 1,000,000), which a
# larger figure would overfill. Codex and dsh read the same setting in their own config (agents/_lib/cli/<cli>/driver.sh).
write_context_window() {
  local window; window="$(cfg context_window)"
  case "$MODEL" in claude-*) return 0 ;; esac
  [ -n "$window" ] && [ "$window" != 0 ] || return 0
  export CLAUDE_CODE_MAX_CONTEXT_TOKENS="$window"
  hlog "Claude Code's context window for $MODEL: $window tokens"
}

# Claude Code asks for at most 32,000 output tokens a request from a model it does not know (2.1.322; its own models get
# their maximum, 128,000), and thinking counts toward that limit: at a high effort a long turn is cut off. `max_output_tokens`
# (the driver's default: 65,536, what dsh reserved for DeepSeek V4.1 Flash) raises it. Claude Code's own models keep theirs.
write_output_limit() {
  local limit; limit="$(cfg max_output_tokens)"
  case "$MODEL" in claude-*) return 0 ;; esac
  [ -n "$limit" ] && [ "$limit" != 0 ] || return 0
  export CLAUDE_CODE_MAX_OUTPUT_TOKENS="$limit"
  hlog "Claude Code's output limit for $MODEL: $limit tokens a request"
}

# Claude Code prices a model it does not know at a default rate ($5 in, $25 out, $0.50 cache read per million tokens,
# its cost basis "unknown"), so its total_cost_usd and --max-budget-usd were 37x too high for DeepSeek V4.1 Flash on
# OpenRouter. Its only price setting is modelPricing in the managed settings, so with `price_usd_per_mtok` set
# ([input, output, cache read, cache write] in $ per million tokens) this writes that table for $MODEL. The sandbox
# runs as root; a CLI started with no price keeps its own. Claude Code ignores a row with a price outside 0-10,000 $/Mtok.
# agents/_lib/cli/claude-code/model-test.sh verifies this against the pinned CLI.
write_model_pricing() {
  local price; price="$(cfg price_usd_per_mtok)"
  [ -n "$price" ] && [ "$price" != "[]" ] || return 0
  if python3 - "$MODEL" "$price" "${CLAUDE_MANAGED_SETTINGS:-/etc/claude-code/managed-settings.json}" <<'PY'
import json, os, sys
model, price, path = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
if len(price) != 4:
    sys.exit(f"price_usd_per_mtok needs [input, output, cache read, cache write], got {price}")
try:
    settings = json.load(open(path))
except (OSError, ValueError):
    settings = {}
table = settings.setdefault("modelPricing", {}).setdefault("overrides", {})
table[model] = dict(zip(("input", "output", "cacheRead", "cacheWrite"), map(float, price)))
os.makedirs(os.path.dirname(path), exist_ok=True)
with open(path, "w") as f:
    json.dump(settings, f, indent=2)
PY
  then hlog "Claude Code prices $MODEL at \$$price per million tokens (input, output, cache read, cache write)"
  else hlog "could not write the price of $MODEL: Claude Code reports its default rate"
  fi
}

# The deadline is TASK_DEADLINE, unless the runner moved this run's deadline since the harness started: it writes the one in
# force to $AGENT_LOGS/task-deadline (runner/run.py DEADLINE_FILE; `run.py resume RUN --extend-min N` on a live sandbox).
left() { python3 -c "
import os, time
try: d = float(open(os.path.join(os.environ.get('AGENT_LOGS', '/agent-logs'), 'task-deadline')).read())
except (OSError, ValueError): d = float(os.environ['TASK_DEADLINE'])
print(int(d - time.time()))"; }
left_min() { echo $(( $(left) / 60 )); }

# Has the agent declared the task finished? False when the environment offers no such command.
done_yet() { [ -n "${TASK_DONE_CMD:-}" ] && $TASK_DONE_CMD > /dev/null 2>&1; }

# When an agent calls `finish` with budget remaining, set the snapshot aside and continue the session until the deadline
# (following serverbench's `harness/lifecycle/run.py`), grading once at the end.
#
# `TASK_SET_ASIDE_FINISH_CMD` archives the early finish so acceptance grades `/workspace` at the deadline or a `finish`
# within the final `FINISH_FLOOR_S`. Consecutive idle finishes (under 180 s and at most 4 tool calls) back off up to
# five minutes rather than ending the engagement early. Set `resume_after_finish = false` in harness config to disable.
FINISH_FLOOR_S=900; FINISH_IDLE_S=180; FINISH_IDLE_CALLS=4; FINISH_IDLE_GAP_S=${FINISH_IDLE_GAP_S:-30}
FINISH_IDLE=0
# Minimum remaining time below which a `finish` stands: the larger of `FINISH_FLOOR_S` and the harness's own finish
# gate (`finish_gate_fraction` of budget or `finish_floor_s`), so a `finish` permitted by the agent's Stop hook is not
# set aside when too little time remains for another full measurement and test cycle.
finish_floor_s() {
  ENGAGEMENT_START="$(cat "$AGENT_LOGS/engagement-start" 2>/dev/null)" FRACTION="$(cfg finish_gate_fraction)" \
  FLOOR="$FINISH_FLOOR_S" STEP="$(cfg finish_floor_s)" python3 -c "
import os, time
start = float(os.environ.get('ENGAGEMENT_START') or 0) or time.time()
budget = max(0.0, float(os.environ['TASK_DEADLINE']) - start)
def num(name):
    try: return float(os.environ.get(name) or 0)
    except ValueError: return 0.0
# finish_floor_s (a harness's own, S800: one validated step): never more than a third of the budget, so a short
# engagement can still finish.
print(int(max(float(os.environ['FLOOR']), num('FRACTION') * budget, min(num('STEP'), budget / 3))))"
}
resume_finish() {   # $1: seconds the session took; $2: tool calls it made. 0: resumed, with $PROMPT set; 1: it stands.
  local remaining aside
  [ "$(cfg resume_after_finish)" = False ] && return 1
  [ -n "${TASK_SET_ASIDE_FINISH_CMD:-}" ] || return 1
  remaining=$(left)
  [ "$remaining" -gt "$(finish_floor_s)" ] || return 1
  if [ "$1" -lt "$FINISH_IDLE_S" ] && [ "$2" -le "$FINISH_IDLE_CALLS" ]; then
    FINISH_IDLE=$((FINISH_IDLE + 1))
  else
    FINISH_IDLE=0
  fi
  aside=$($TASK_SET_ASIDE_FINISH_CMD 2>&1) || { hlog "could not set the finish aside: $aside"; return 1; }
  hlog "declared finished with $((remaining / 60)) min left: set aside in $aside; resuming the session"
  if [ "$FINISH_IDLE" -gt 0 ]; then
    local gap=$(( FINISH_IDLE * FINISH_IDLE_GAP_S > 300 ? 300 : FINISH_IDLE * FINISH_IDLE_GAP_S ))
    hlog "that finish followed no work; waiting ${gap}s"; sleep "$gap"
  fi
  PROMPT="$(prompt_finished_early "$((remaining / 60))")"
  return 0
}

# Credit exhaustion parks the session instead of ending the engagement (following serverbench's `billing.py`), polling
# OpenRouter every `PARK_POLL_S` until credit is restored or `$AGENT_LOGS/resume-now` is touched (for example after
# rotating keys on a provider without a balance endpoint), then resuming the same conversation. The wall-clock deadline
# still bounds the wait when no external runner suspends the sandbox.
BILLING_RE='key limit exceeded|insufficient (credit|balance|fund|quota)|exceeded your current quota|payment required|out of credits?|credit balance|spend(ing)? limit|(^|[^0-9])402([^0-9]|$)'
# Failures no wait or retry can fix, so the engagement ends on them: a rejected key, a model the endpoint will not serve.
# "No endpoints found" is not one: it is what OpenRouter says while the providers serving a model are down.
TERMINAL_RE='failed to authenticate|invalid api key|incorrect api key|(^|[^0-9])401([^0-9]|$)|unauthorized|model not found|not a valid model'
PARK_POLL_S=${PARK_POLL_S:-60}; PARK_FLOOR_S=${PARK_FLOOR_S:-300}; MIN_USABLE_USD=0.25
# A session that fails (a dropped stream, a 429, a 5xx) is retried until the deadline, as serverbench does, with a
# backoff that doubles to SESSION_RETRY_MAX_S; MAX_SESSIONS is only the runaway ceiling (serverbench: 400 launches).
SESSION_RETRY_BASE_S=10; SESSION_RETRY_MAX_S=300; MAX_SESSIONS=400

# A conversation too long for the model: resuming it resends the same history and fails the same way.
OVERFLOW_RE='context overflow|context.length|context_length_exceeded|maximum context|prompt is too long|input is too long'
session_error_kind() {   # billing | login | terminal | overflow | nothing, from the error the activity filter kept for the last session
  local f="$AGENT_LOGS/session-error.txt"
  [ -s "$f" ] || return 0
  if grep -qiE "$BILLING_RE" "$f"; then echo billing
  elif [ -n "${AGENT_LOGIN_FILE:-}" ] && grep -qiE "$LOGIN_RE" "$f"; then echo login
  elif grep -qiE "$TERMINAL_RE" "$f"; then echo terminal
  elif grep -qiE "$OVERFLOW_RE" "$f"; then echo overflow
  fi
}

# This server's Claude Code login, lent by the runner (runner/claude_login.py). Its access token lives about 8 hours; the
# host refreshes it and the runner writes each new one to $AGENT_LOGIN_FILE, and a credentials file holding it (no
# refresh token) beside it. A renewal revokes the old token at once. Claude Code re-reads its .credentials.json when the
# file changes, so the session's is a link to the runner's, and a running session, subagents too, takes each new token
# at its next call. Passing `CLAUDE_CODE_OAUTH_TOKEN` directly would pin the initial token across renewals and cause 401
# errors once rotated; the environment variable is used only as a fallback when no credentials file is present.
# A session that fails on the login anyway (Claude Code: "Failed to authenticate. API Error: 401 OAuth access token is
# invalid.") waits for the next one instead of ending the engagement: without a lent login that 401 is terminal.
LOGIN_RE='oauth|authenticat|(^|[^0-9])401([^0-9]|$)'
LOGIN_POLL_S=${LOGIN_POLL_S:-30}
login_from_file() {
  [ -n "${AGENT_LOGIN_FILE:-}" ] && [ -s "$AGENT_LOGIN_FILE" ] || return 0
  LOGIN_USED="$(sha256sum < "$AGENT_LOGIN_FILE" | cut -c1-16)"
  LOGIN_CREDENTIALS="$(dirname "$AGENT_LOGIN_FILE")/credentials.json"
  if [ -s "$LOGIN_CREDENTIALS" ] && [ -n "${CLAUDE_CONFIG_DIR:-}" ]; then
    mkdir -p "$CLAUDE_CONFIG_DIR" && ln -sfn "$LOGIN_CREDENTIALS" "$CLAUDE_CONFIG_DIR/.credentials.json"
    unset CLAUDE_CODE_OAUTH_TOKEN
  else
    LOGIN_CREDENTIALS=""
    CLAUDE_CODE_OAUTH_TOKEN="$(cat "$AGENT_LOGIN_FILE")"; export CLAUDE_CODE_OAUTH_TOKEN
  fi
}
park_for_login() {       # 0: a new login arrived (resume); 1: the deadline came first
  local waited=0 now
  hlog "the session failed on its login ($(head -c 160 "$AGENT_LOGS/session-error.txt" | tr '\n' ' ')); waiting for a new one"
  while [ "$(left)" -gt 60 ]; do
    now="$(sha256sum < "$AGENT_LOGIN_FILE" 2>/dev/null | cut -c1-16)"
    if [ -s "$AGENT_LOGIN_FILE" ] && [ "$now" != "${LOGIN_USED:-}" ]; then
      PARKED_MIN=$((waited / 60)); hlog "a new login arrived after ${waited}s; resuming"; return 0
    fi
    sleep "$LOGIN_POLL_S"; waited=$((waited + LOGIN_POLL_S))
  done
  return 1
}

retry_gap() {            # $1: failed sessions in a row
  python3 -c "print(int(min($SESSION_RETRY_MAX_S, $SESSION_RETRY_BASE_S * 2 ** ($1 - 1))))"
}

# What the key has left, as OpenRouter says: a number of dollars, "unlimited", or nothing when it cannot be asked (not
# OpenRouter, no key, or a transient network error). An empty reply is not treated as zero: the wait continues until a
# balance is confirmed or `resume-now` is touched.
credit_left() {
  BASE_URL="$(cfg base_url)" python3 - <<'PY' 2>/dev/null
import json, os, urllib.request
# AGENT_API_KEY, or the CLI's own variable where a harness dropped the first once the CLI had its copy (vanilla and
# s800-minimal on Claude Code): without the second name a run parked for credit could never see the key refilled.
key, base = os.environ.get("AGENT_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or "", os.environ.get("BASE_URL", "")
if key and "openrouter.ai" in base:
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": "Bearer " + key})
    data = json.load(urllib.request.urlopen(req, timeout=20)).get("data") or {}
    left = data.get("limit_remaining")
    print("unlimited" if data.get("limit") is None else left if isinstance(left, (int, float)) else "")
PY
}

# Track spend directly from the API key balance every `CREDIT_EVERY_S` into `credit.jsonl` and `harness.log`, since
# neither dsh nor Codex reports dollar cost and static per-token estimates can diverge from provider billing. When a key
# is shared across runs, the observed draw rate is an upper bound on this run's spend.
CREDIT_EVERY_S=${CREDIT_EVERY_S:-1800}
credit_watch() {
  local prev="" left
  while sleep "$CREDIT_EVERY_S"; do
    left=$(credit_left)
    [ -n "$left" ] && [ "$left" != unlimited ] || continue
    echo "{\"t\": $(date +%s), \"left\": $left}" >> "$AGENT_LOGS/credit.jsonl"
    if [ -n "$prev" ]; then
      hlog "the API key has $(LEFT=$left PREV=$prev EVERY=$CREDIT_EVERY_S python3 -c "import os; l, p, e = (float(os.environ[k]) for k in ('LEFT', 'PREV', 'EVERY')); print(f'\${l:.2f} left; it drew \${(p - l) * 3600 / e:.2f}/h over the last {e / 60:.0f} min')")"
    else
      hlog "the API key has \$$left left"
    fi
    prev=$left
  done
}

park_for_credit() {      # 0: credit restored or resume-now touched; 1: deadline reached first
  local began why="" credit
  began=$(date +%s)
  rm -f "$AGENT_LOGS/resume-now"
  # Signal `runner/run.py` on its next poll to snapshot the container, stop the run clock, and resume once credit is
  # restored. The in-container polling loop below handles unmonitored runs or runs with under 15 minutes remaining.
  head -c 300 "$AGENT_LOGS/session-error.txt" 2>/dev/null | tr '\n' ' ' > "$AGENT_LOGS/credit-exhausted"
  hlog "PAUSED: the API key is out of credit ($(head -c 300 "$AGENT_LOGS/session-error.txt" | tr '\n' ' ')). Raise its limit,"\
       "or replace the key and touch $AGENT_LOGS/resume-now; the session resumes then. The deadline is not moved."
  echo "harness PAUSED: the API key is out of credit; waiting for it, $(left_min) min left" >> "$AGENT_LOGS/activity.log"
  while [ -z "$why" ]; do
    if [ "$(left)" -le "$PARK_FLOOR_S" ]; then
      hlog "the deadline arrived while paused for credit"
      echo "harness: the deadline arrived while paused for credit" >> "$AGENT_LOGS/activity.log"
      return 1
    fi
    sleep "$PARK_POLL_S"
    if [ -e "$AGENT_LOGS/resume-now" ]; then why="the operator said so"; rm -f "$AGENT_LOGS/resume-now"; continue; fi
    credit=$(credit_left)
    if [ "$credit" = unlimited ] || { [ -n "$credit" ] && python3 -c "import sys; sys.exit(float('$credit') < $MIN_USABLE_USD)"; }; then
      why="the key has credit again (\$$credit)"
    fi
  done
  PARKED_MIN=$(( ($(date +%s) - began) / 60 ))
  python3 -c "import json,sys; print(json.dumps({'from': $began, 'to': $(date +%s), 'why': sys.argv[1]}))" "$why" \
    >> "$AGENT_LOGS/pauses.jsonl"
  hlog "resumed after $PARKED_MIN min paused: $why"
  echo "harness RESUMED after $PARKED_MIN min paused for credit: $why; $(left_min) min left" >> "$AGENT_LOGS/activity.log"
  return 0
}

prompt_after_login() {
    local mins="${1:-$(left_min)}"
    { context
      echo "Your session was cut off because its login expired, not because of anything you did. The login was renewed"
      echo "after $PARKED_MIN minutes, and the engagement goes on in this same conversation. The deadline is the one you had:"
      echo "$mins minutes are left. Whatever you had running in the background may have ended with the session: check the"
      echo "server and any measurement in flight before trusting your memory of them, then carry on."
      _finish_line
    } > "$PROMPTS/after-login.txt"
    echo "$PROMPTS/after-login.txt"
}

prompt_after_credit() {
    local mins="${1:-$(left_min)}"
    { context
      echo "Your session was cut off because the API key ran out of credit, not because of anything you did. The"
      echo "engagement was paused for $PARKED_MIN minutes until the key had credit again, and it goes on in this same"
      echo "conversation. The deadline is the one you had: $mins minutes are left, and the paused time is spent."
      echo "Whatever you had running in the background may have ended with the session: check the server and any"
      echo "measurement in flight before trusting your memory of them, then carry on with the most valuable next step."
      _finish_line
    } > "$PROMPTS/after-credit.txt"
    echo "$PROMPTS/after-credit.txt"
}

# Why the harness stopped, for the runner: a harness that exits without saying why was killed or crashed, and the
# runner starts it again in place while time is left (runner/run.py, drive). Written on every deliberate stop.
harness_stopped() { echo "$1" > "$AGENT_LOGS/harness-stopped"; hlog "stopping: $1"; }
harness_supervised() {
  rm -f "$AGENT_LOGS/harness-stopped"; touch "$AGENT_LOGS/harness-supervised"
  [ -s "$AGENT_LOGS/engagement-start" ] || date +%s > "$AGENT_LOGS/engagement-start"   # kept across resumes and reopens
}

prompt_finished_early() {
    local mins="$1"
    { echo "You ran \`finish\` with $mins minutes of the budget left. The engagement runs to its deadline, so it goes on:"
      echo "unspent budget earns nothing, and nothing has been graded."
      echo
      echo "Your finish has been set aside. What is graded is $TASK_WORKDIR as it stands at the deadline, or as a \`finish\`"
      echo "run in the last $(( $(finish_floor_s) / 60 )) minutes snapshots it, so keep it deliverable whenever you stop to"
      echo "change it. Nothing you had running was stopped. Carry on with the engagement: the brief is unchanged, in"
      echo "$TASK_INSTRUCTION."
      echo
      echo "A long conversation is not a reason to stop: when your context fills, it is compacted and you carry on."
      [ -n "${FINISH_EARLY_ADVICE:-}" ] && echo "$FINISH_EARLY_ADVICE"   # a method's own words (agents/s800-old/run.sh); none by default
      _finish_line
    } > "$PROMPTS/finished-early.txt"
    echo "$PROMPTS/finished-early.txt"
}

# How many tool calls the agent has made, from the activity log. `grep -c` prints 0 AND exits 1 when nothing matches,
# so the count is captured rather than falling through to an `|| echo 0` that would emit "0\n0".
tools_so_far() { local n; n=$(grep -c '^tool ' "$AGENT_LOGS/activity.log" 2>/dev/null) || true; echo "${n:-0}"; }

# What the environment wants kept in the agent's view. Never copy this into $TASK_WORKDIR: that directory is the
# deliverable, and a harness file written there is graded as the agent's work (contract rule 4).
context() { if [ -n "${TASK_CONTEXT:-}" ] && [ -f "$TASK_CONTEXT" ]; then cat "$TASK_CONTEXT"; echo; fi; }

_finish_line() {
    [ -n "${TASK_FINISH_CMD:-}" ] && echo "When the deliverable is final, validated the way it is graded, and the" \
        "deadline is near, run: $TASK_FINISH_CMD \"a one-paragraph summary\""
}

# The first thing the agent is told: the brief, whole and unedited.
prompt_initial() {
    cp "$TASK_INSTRUCTION" "$PROMPTS/initial.txt"
    echo "$PROMPTS/initial.txt"
}

# Reopen an engagement that finished early (`runner/run.py reopen`; `TASK_REOPENED=1`). The sandbox is rebuilt from the
# last synced state while preserving the existing deliverable unless the agent updates it.
prompt_reopened() {
    local mins="${1:-$(left_min)}"
    { context
      echo "REOPENED. The engagement ended early, with most of the budget left, and the operator has reopened it."
      [ -n "${TASK_REOPEN_REASON:-}" ] && { echo; echo "$TASK_REOPEN_REASON"; }
      echo
      if [ "${TASK_REOPEN_CLOCK:-}" = stopped ]; then
        # runner/run.py reopen --fault: the host or the runner ended it, so its clock stopped when it was stopped.
        echo "You were stopped by a fault, not by anything you did, and the time since was not counted: you have the"
        echo "$mins minutes you had left then. The machine was rebuilt from your last saved state: $TASK_WORKDIR and your notes are as you left them,"
      else
        echo "The deadline is the one you had: $mins minutes are left. The time since it ended has been spent, and"
        echo "the machine was rebuilt from your last saved state: $TASK_WORKDIR and your notes are as you left them,"
      fi
      echo "nothing you had running survives, and no server is up. Your deliverable stands as it is unless you change"
      echo "it. The brief is unchanged, in $TASK_INSTRUCTION."
      echo
      echo "A long conversation is not a reason to stop: when your context fills, it is compacted and you carry on,"
      echo "and if a session ends the harness starts another. Carry on with the engagement until the deadline."
      _finish_line
    } > "$PROMPTS/resume.txt"
    echo "$PROMPTS/resume.txt"
}

# The machine was preempted and rebuilt, and $AGENT_LOGS was restored (TASK_RESUMED=1).
prompt_resume() {
    local mins="${1:-$(left_min)}"
    [ -n "${TASK_REOPENED:-}" ] && { prompt_reopened "$mins"; return; }
    { context
      echo "PREEMPTED. This is the moment the brief describes: the hardware running this engagement was reclaimed"
      echo "without warning and a replacement has been built. You were given no signal before it -- if a command"
      echo "seemed to fail for no reason, or a server vanished, that was this, not a bug in your work."
      echo
      echo "Your workspace, your notes and your session were restored from a checkpoint taken shortly before it,"
      echo "so the last minute or two may be missing, and nothing you had running survives: no server, no"
      echo "background measurement."
      echo
      echo "What to do now: re-read your notes and the state of $TASK_WORKDIR before trusting your memory, restart"
      echo "the server you had up, re-run whatever measurement was in flight, and carry on with $mins minutes left."
      echo "The brief is unchanged, in $TASK_INSTRUCTION."
      echo
      echo "**You do not need to stop, and you should not.** This is a fact about the hardware, not about your"
      echo "work. The deliverable is exactly as final as it was a moment ago, an engagement that was"
      echo "mid-experiment is still mid-experiment, and the time it cost you is not a signal that the job is"
      echo "done. Finish only when the work itself is done, on the judgement you would have used without this."
      _finish_line
    } > "$PROMPTS/resume.txt"
    echo "$PROMPTS/resume.txt"
}

# The conversation outgrew the model's context window (session_error_kind: overflow). Resuming it resends the same
# history and fails the same way, so the next session is a new conversation: this, then the first prompt again. Facts
# only; a method adds its own line through FRESH_ADVICE. $1: minutes left; $2: the first prompt's file.
prompt_fresh() {
    local mins="${1:-$(left_min)}"
    { echo "Your previous conversation filled the model's context window and could not go on, so this is a new one: none"
      echo "of it is in your context. There are $mins minutes left. Your files under $TASK_WORKDIR are the record of what"
      echo "was done. A server or run you started may still be going: check the port and your PID files before starting"
      echo "it again."
      [ -n "${FRESH_ADVICE:-}" ] && echo "$FRESH_ADVICE"
      echo; cat "$2"
    } > "$PROMPTS/fresh.txt"
    echo "$PROMPTS/fresh.txt"
}

# The agent's session ended while the engagement is still open. The harness cannot tell a deliberate stop from a
# dropped connection, so it says so rather than asserting either (contract rule 2).
prompt_restart() {
    local mins="${1:-$(left_min)}"
    { context
      echo "Your session ended while the engagement is still open, so it has been restarted. The harness cannot tell"
      echo "whether you chose to stop or something cut you off; if it was the latter, a command may have been"
      echo "interrupted -- a server still coming up, a measurement whose result you never read, a file half written."
      echo "There are $mins minutes left. Check the state of $TASK_WORKDIR and anything you had running before"
      echo "trusting your memory of it, then continue with the most valuable next step toward the goal in"
      echo "$TASK_INSTRUCTION. If instead you are genuinely done, say so rather than stopping silently, so the"
      echo "engagement ends on your decision."
      _finish_line
    } > "$PROMPTS/restart.txt"
    echo "$PROMPTS/restart.txt"
}

# Between turns of a turn-loop harness. `$2` non-empty means the last turn used no tools.
prompt_nudge() {
    local mins="${1:-$(left_min)}" idle="${2:-}"
    { context
      echo "You are mid-engagement, working on the task in $TASK_INSTRUCTION. There are $mins minutes left before"
      echo "the deadline. Continue with the most valuable next step toward the goal; re-read your own notes first"
      echo "if you have lost track."
      [ -n "$idle" ] && echo "Your last turn did no work. If the deliverable is final and nothing left is worth the" \
          "remaining time, say so by declaring the task finished rather than repeating yourself."
      _finish_line
    } > "$PROMPTS/nudge.txt"
    echo "$PROMPTS/nudge.txt"
}
