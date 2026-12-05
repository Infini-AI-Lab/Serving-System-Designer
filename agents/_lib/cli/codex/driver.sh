# The Codex CLI. Sourced by agents/_lib/cli/cli.sh after it resolved driver.json into $AGENT_LOGS/cli.json; the interface
# is agents/_lib/cli/README.md. One session is one `codex exec`, and `codex exec resume` continues it by thread id.

driver_setup() {
  export CODEX_HOME="$CLI_HOME"
  mkdir -p "$CODEX_HOME"
  # A lent ChatGPT login (runner/codex_login.py): the runner keeps the file current, outside the synced logs, and the
  # CLI reads it through this link. With a key (AGENT_API_KEY and an API endpoint) there is no such file.
  if [ -n "${AGENT_CODEX_AUTH:-}" ]; then ln -sfn "$AGENT_CODEX_AUTH" "$CODEX_HOME/auth.json"; fi
}

# The ChatGPT login has no key to try against an API endpoint: the preflight is one one-word session of the CLI itself.
# 2 hands back to the shared preflight (a key and an API endpoint).
driver_preflight() {
  [ -n "${AGENT_CODEX_AUTH:-}" ] || return 2
  local out
  if out="$(cd /tmp && codex exec --json --skip-git-repo-check -c 'model_reasoning_effort="low"' "Reply with the single word ok" < /dev/null 2>&1)" \
      && grep -q '"turn.completed"' <<< "$out"; then
    echo "endpoint ok: $MODEL on the Codex login"
    return 0
  fi
  echo "the Codex login could not run $MODEL: $(grep -E '"(error|turn.failed)"' <<< "$out" | tail -n 1 | cut -c1-300)"
  return 1
}

driver_configure() {
  cli_hooks                          # $CODEX_HOME/hooks.json: the method's hooks, through main_only.py
  # Resolve context_window from AGENT_CONFIG or fall back to driver.json's default via cli.py so Codex configures the
  # full model context limit instead of its smaller built-in default.
  CODEX_WINDOW="$(python3 "$CLI_LIB/cli.py" setting "$DRIVER" context_window 2>/dev/null)" python3 - > "$CODEX_HOME/config.toml" <<'PY'
import json, os
cfg = json.loads(os.environ["AGENT_CONFIG"])
cfg.setdefault("context_window", os.environ.get("CODEX_WINDOW") or None)
base = str(cfg["base_url"]).rstrip("/")
quote = json.dumps
login = bool(os.environ.get("AGENT_CODEX_AUTH"))
print(f'model = {quote(cfg["model"])}' + ('' if login else '\nmodel_provider = "s800"') + f'\nmodel_reasoning_effort = {quote(cfg["effort"])}')
print('approval_policy = "never"\nsandbox_mode = "danger-full-access"\nproject_doc_max_bytes = 262144')
if cfg.get("context_window"):
    print(f'model_context_window = {int(cfg["context_window"])}')
if login:
    # The ChatGPT login: the CLI's own provider and its auth.json (driver_setup); no key and no endpoint of ours.
    print('[features]\nhooks = true\nmulti_agent = true')
else:
    print('[model_providers.s800]\nname = "S800 endpoint"')
    print(f'base_url = {quote(base if base.endswith("/v1") else base + "/v1")}')
    print('env_key = "AGENT_API_KEY"\nwire_api = "responses"\n[features]\nhooks = true\nmulti_agent = true')
PY
}

driver_has_session() { [ -s "$AGENT_LOGS/main-session-id" ]; }

driver_restart_note() { :; }

driver_session() {                # $1: the prompt file; $2: --continue, or empty for a new session
  local flags=(--json --dangerously-bypass-approvals-and-sandbox --dangerously-bypass-hook-trust --skip-git-repo-check)
  if [ -n "$2" ] && driver_has_session; then
    codex exec resume "${flags[@]}" "$(cat "$AGENT_LOGS/main-session-id")" - < "$1" 2>> "$AGENT_LOGS/stderr.log" \
      | python3 "$DRIVER/activity.py" >> "$AGENT_LOGS/activity.log"
  else
    local input="$1"
    # The method's goal (AGENT_GOAL_FILE): a new thread starts as `/goal <the goal>` (Codex's goals feature, on by
    # default since 0.16x), told to read its first message from the prompt file; a resumed thread keeps it.
    if [ -s "${AGENT_GOAL_FILE:-}" ] && [ ! -e "$AGENT_LOGS/goal-tried" ]; then
      : > "$AGENT_LOGS/goal-tried"      # once: a new thread after it (none was left to resume) takes the brief itself
      input="$AGENT_LOGS/goal-prompt.txt"
      # `codex exec` passes the line to the model to register via create_goal; instruct verbatim copying so the model
      # does not paraphrase away workflow requirements.
      { printf '/goal %s\n\nThe line above is your goal: set it now with your goal tool (create_goal), its objective the text after /goal, word for word, not a summary. Your first message, the engagement brief with the harness notes, is the file %s: read it whole before anything else, then work.\n' \
          "$(tr '\n' ' ' < "$AGENT_GOAL_FILE")" "$1"; } > "$input"
    fi
    codex exec "${flags[@]}" -C "$TASK_WORKDIR" - < "$input" 2>> "$AGENT_LOGS/stderr.log" \
      | python3 "$DRIVER/activity.py" >> "$AGENT_LOGS/activity.log"
  fi
  return "${PIPESTATUS[0]}"
}
