# DeepSeek Harness (dsh, github.com/deepseek-ai/deepseek-harness). Sourced by agents/_lib/cli/cli.sh after it resolved
# driver.json into $AGENT_LOGS/cli.json; the interface is agents/_lib/cli/README.md. One session is one
# `dsh --profile headless` process, resumed by its session id. Its fixes and settings are beside this file: install.sh
# and patch_dsh.py (the image), profile.py (the profile patch, with the reasons for each setting), activity.py (the
# event stream), skill_names.py, and preface.md (what its tools are called here).

driver_setup() {
  export DSH_HOME="$CLI_HOME"
  mkdir -p "$DSH_HOME/profiles"
  # The image's profile holds the hook plugin; a copy under $AGENT_LOGS keeps sessions with the run, for resume.
  [ -d "$DSH_HOME/profiles/headless" ] || cp -r "${DSH_PROFILE_HOME:-/opt/dsh-home}/profiles/headless" "$DSH_HOME/profiles/"
}

# What the preface needs to know of this run: how many web searches it may make (0: none, and the preface says so).
driver_preface_facts() {
  echo "searches=$(python3 "$DRIVER/profile.py" --search-budget 2>/dev/null || echo 0)"
}

driver_configure() {
  export DSH_PERMISSION_MODE=danger-full-access      # the sandbox is the boundary; this also sets approval to never
  cli_hooks                                          # $DSH_HOME/hooks.json: the method's hooks, through main_only.py
  python3 "$DRIVER/profile.py" "$DSH_HOME/$ALWAYS_ON" "$DSH_HOME/hooks.json" \
    > "$DSH_HOME/profiles/headless/cordis.patch.yml"
}

driver_has_session() { [ -s "$AGENT_LOGS/main-session-id" ]; }

# After dsh-superagent's recovery note. The harness's own prompt already says to check the state; these are the two
# things it cannot know without knowing how this CLI runs jobs.
driver_restart_note() {
  echo
  echo "Background jobs ended with the previous session: a server or measurement started as a job is gone, and one started"
  echo "with setsid may still be running. Check its PID file and the port before you start it again."
  echo "Do not repeat an operation that already completed; finish what was interrupted."
}

driver_session() {                # $1: the prompt file; $2: --continue, or empty for a new session
  local resume=()
  if [ -n "$2" ] && driver_has_session; then resume=(--session-id "$(cat "$AGENT_LOGS/main-session-id")"); fi
  dsh --profile headless --json "${resume[@]}" - < "$1" 2>> "$AGENT_LOGS/stderr.log" \
    | MEMORY_TRACE_DIR="$MEMORY_TRACE" python3 "$DRIVER/activity.py" >> "$AGENT_LOGS/activity.log"
  return "${PIPESTATUS[0]}"
}
