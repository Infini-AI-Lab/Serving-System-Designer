# Claude Code. Sourced by agents/_lib/cli/cli.sh after it resolved driver.json into $AGENT_LOGS/cli.json; the interface
# is agents/_lib/cli/README.md. Where the method's files land (both roots), the always-on file, the subagents' directory
# and the wording are in driver.json.

driver_setup() {
  # CLAUDE_CONFIG_DIR relocates all user-level paths -- memory, skills, agents, settings, and the session store --
  # so $HOME/.claude is not read while it is set. Both roots are still populated (driver.json) so that skill and
  # configuration files remain available if a subprocess unsets CLAUDE_CONFIG_DIR and falls back to $HOME/.claude.
  export CLAUDE_CONFIG_DIR="$CLI_HOME"
  mkdir -p "$CLAUDE_CONFIG_DIR"
}

driver_configure() {
  # A Claude subscription token works through the CLI only, so it takes its own variable and the default endpoint.
  if [[ "$AGENT_API_KEY" == sk-ant-oat* ]]; then
    export CLAUDE_CODE_OAUTH_TOKEN="$AGENT_API_KEY"
    unset ANTHROPIC_API_KEY ANTHROPIC_BASE_URL
  else
    export ANTHROPIC_API_KEY="$AGENT_API_KEY" ANTHROPIC_BASE_URL="$BASE_URL"
  fi
  export ANTHROPIC_MODEL="$MODEL" \
    ANTHROPIC_DEFAULT_OPUS_MODEL="$MODEL" ANTHROPIC_DEFAULT_SONNET_MODEL="$MODEL" ANTHROPIC_DEFAULT_HAIKU_MODEL="$MODEL" \
    CLAUDE_CODE_SUBAGENT_MODEL="$MODEL" \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_DISABLE_AUTO_MEMORY=1 IS_SANDBOX=1
  # The effort goes on the command line only (driver_session's --effort): the main agent and every subagent run at it,
  # and a role page may name its own (`effort:` in its frontmatter; S800's reviewer runs lighter). CLAUDE_CODE_EFFORT_LEVEL
  # overrides a role page's effort, so it must stay unset: effort-test.sh checks both on the pinned CLI.
  unset CLAUDE_CODE_EFFORT_LEVEL
  # The skill listing's budget is 1% of the context window by default, and over it Claude Code drops descriptions, the
  # least-invoked skills' first (code.claude.com/docs/en/skills). S800's fifteen skills list about 10k characters before
  # Claude Code's own, so a fixed budget keeps every description whatever window the model has.
  export SLASH_COMMAND_TOOL_CHAR_BUDGET="${SLASH_COMMAND_TOOL_CHAR_BUDGET:-40000}"
  # Raise Bash default and maximum timeouts above the CLI's 600 s background cap so full traffic windows (900 s plus
  # server startup and drain) can complete without truncation: 30 minutes default, up to 4 hours explicit.
  # Kept identical across all harnesses using this driver so runs remain comparable.
  export BASH_DEFAULT_TIMEOUT_MS="${BASH_DEFAULT_TIMEOUT_MS:-1800000}" BASH_MAX_TIMEOUT_MS="${BASH_MAX_TIMEOUT_MS:-14400000}"
  write_model_pricing                 # agents/_lib/harness.sh: the real price of a model the CLI does not know
  write_context_window                # agents/_lib/harness.sh: the model's whole context, not the CLI's 200k guess
  write_output_limit                  # agents/_lib/harness.sh: a model the CLI does not know gets room to think and answer
  # OpenRouter's provider routing (`openrouter_routing`, which the DeepSeek arms set: one provider keeps the prompt cache
  # and the weights the same all run). Claude Code merges CLAUDE_CODE_EXTRA_BODY into the body of every request it sends,
  # and OpenRouter's Messages endpoint reads `provider` as its chat endpoint does; dsh sends the same field
  # (patch_dsh.py). Only on an OpenRouter endpoint; model-test.sh checks it end to end.
  local body=""
  if [[ "$BASE_URL" == *openrouter.ai* ]]; then
    body="$(python3 -c 'import json, os
r = json.loads(os.environ["AGENT_CONFIG"]).get("openrouter_routing")
print(json.dumps({"provider": r}) if r else "")')"
  fi
  if [ -n "$body" ]; then
    export CLAUDE_CODE_EXTRA_BODY="$body"
    hlog "OpenRouter routing for $MODEL, in every request: $body"
  else
    unset CLAUDE_CODE_EXTRA_BODY
  fi
}

# Only for a subscription token: the generic preflight (cli_preflight) speaks the API directly, which that token cannot
# do. It has a config directory of its own, or a resumed run's --continue would find this session instead of the agent's.
driver_preflight() {
  login_from_file                     # agents/_lib/harness.sh: this server's login, when the runner lends it
  [ -n "${CLAUDE_CODE_OAUTH_TOKEN:-}${LOGIN_CREDENTIALS:-}" ] || return 2
  local config delay
  config=$(mktemp -d)
  [ -z "${LOGIN_CREDENTIALS:-}" ] || ln -s "$LOGIN_CREDENTIALS" "$config/.credentials.json"   # the link, as the session's
  for delay in 30 120 0; do
    # stdout too: the CLI prints why it failed there ("You've hit your weekly limit"), and stderr stays empty.
    if CLAUDE_CONFIG_DIR="$config" timeout 180 claude -p --model "$MODEL" --max-turns 1 "Reply with the single word ok" \
         < /dev/null > "$AGENT_LOGS/preflight.err" 2>&1; then
      echo "endpoint ok: $MODEL through the CLI"
      rm -rf "$config"
      return 0
    fi
    # A subscription's usage limit lasts hours or days: waiting out the retries only spends the run's clock.
    grep -q -i -E "hit your .*limit|usage limit|limit reached" "$AGENT_LOGS/preflight.err" && break
    sleep "$delay"
  done
  rm -rf "$config"                      # it held a link to the lent credentials file
  echo "the CLI could not reach $MODEL: $(head -c 300 "$AGENT_LOGS/preflight.err")"
  return 3
}

driver_has_session() { [ -d "$CLAUDE_CONFIG_DIR/projects" ]; }

driver_restart_note() { :; }

driver_session() {                # $1: the prompt file; $2: --continue, or empty for a new session
  login_from_file                     # the newest token the runner wrote (agents/_lib/harness.sh); nothing without one
  local input="$1"
  # The method's goal (AGENT_GOAL_FILE): a new session starts as `/goal <the goal>`, Claude Code's session goal (a
  # condition an evaluator checks after every turn; the session keeps working until it holds), and is told to read its
  # first message from the prompt file. A continued session keeps the goal: Claude Code restores an active one.
  if [ -z "$2" ] && [ -s "${AGENT_GOAL_FILE:-}" ] && [ ! -e "$AGENT_LOGS/goal-tried" ]; then
    : > "$AGENT_LOGS/goal-tried"        # once: a new session after it (none was left to continue) takes the brief itself
    input="$AGENT_LOGS/goal-prompt.txt"
    { printf '/goal %s Your first message, the engagement brief with the harness notes, is the file %s: read it whole before anything else, then work.' \
        "$(tr '\n' ' ' < "$AGENT_GOAL_FILE")" "$1"; } > "$input"
  fi
  # cli_bare disables the CLI's bundled skills, Workflow tool, MCP servers, and built-in plugins so only core CLI
  # tools and the harness's own additions remain active.
  local bare=()
  if [ "$(cfg cli_bare)" = True ]; then
    export CLAUDE_CODE_DISABLE_BUNDLED_SKILLS=1 CLAUDE_CODE_DISABLE_WORKFLOWS=1
    bare=(--strict-mcp-config)
    python3 - "$AGENT_LOGS/settings.json" <<'PY'
import json, sys
p = sys.argv[1]
d = json.load(open(p))
d.setdefault("enabledPlugins", {}).update({"cc-plugin-plugin-authoring@builtin": False})
json.dump(d, open(p, "w"))
PY
  fi
  # Omit --max-budget-usd when BUDGET is 0 or unset: passing it injects a per-turn budget notice into context, and
  # subscription logins are not billed by dollar cap.
  local budget=()
  case "${BUDGET:-0}" in 0|0.0|"") ;; *) budget=(--max-budget-usd "$BUDGET") ;; esac
  claude -p --output-format stream-json --verbose --permission-mode bypassPermissions $2 "${bare[@]}" \
    --effort "$EFFORT" "${budget[@]}" --settings "$AGENT_LOGS/settings.json" \
    < "$input" 2>> "$AGENT_LOGS/stderr.log" \
    | MEMORY_TRACE_DIR="$MEMORY_TRACE" python3 "$DRIVER/activity.py" >> "$AGENT_LOGS/activity.log"
  return "${PIPESTATUS[0]}"
}
