# The CLI under a method: sourced by the method's run.sh, after agents/_lib/harness.sh. README.md beside this file says
# what a driver owns and what the method owns.
#
#   source "$HERE/../_lib/cli/cli.sh"
#   cli_load "$HERE" || { ...refuse, saying "$CLI_ERROR"...; }   # the driver AGENT_CONFIG's `harness` names, sourced
#   driver_setup                     # its home
#   cli_install                      # the method's skills, subagents, learned layer and process_safety.md, in every root
#   cli_preface ROOT; cli_context ROOT   # the always-on file's first parts, in this CLI's words
#   driver_configure                 # endpoint, model, effort, hook file
#   cli_preflight                    # one real request before an hour is spent
#   driver_session PROMPT [--continue]
#
# cli_load sets CLI (the driver's name), DRIVER (its directory), CLI_NAME (its process, for the kill rule), CLI_HOME,
# ALWAYS_ON / ALWAYS_ON_NAME (the always-on file and how a prompt names it), INSTALL_ROOTS (where the CLI reads; the
# first is where the tools go on PATH), PREFLIGHT_PATH / PREFLIGHT_SHAPE, KEY_ENV (the variable it reads the key from)
# and MEMORY_TRACE (the method's documentation tracker, for the stream reader); and writes $AGENT_LOGS/cli.json, which
# the method's hooks and tools read for this CLI's vocabulary and capabilities.

CLI_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cli_load() {                      # $1: the method's directory (it holds method.json)
  METHOD_DIR="$1"
  local vars
  if ! vars="$(python3 "$CLI_LIB/cli.py" resolve "$METHOD_DIR" 2>&1)"; then
    CLI_ERROR="$vars"
    return 1
  fi
  eval "$vars"
  source "$DRIVER/driver.sh"
}

cli_get() { python3 "$CLI_LIB/cli.py" get "$1"; }
cli_vocab() { python3 "$CLI_LIB/cli.py" vocab "$@"; }
cli_hooks() { python3 "$CLI_LIB/cli.py" hooks "$METHOD_DIR" "$AGENT_LOGS/settings.json"; }
cli_context() { python3 "$CLI_LIB/render.py" context "$METHOD_DIR" "$1" 2>> "$AGENT_LOGS/harness.log"; }

cli_preface() {                   # $1: an install root. What goes before the always-on layer: the CLI's own tool names.
  local facts=()
  if declare -F driver_preface_facts > /dev/null; then mapfile -t facts < <(driver_preface_facts); fi
  python3 "$CLI_LIB/render.py" preface "$METHOD_DIR" "$1" "${facts[@]}" 2>> "$AGENT_LOGS/harness.log"
}

cli_install() {                   # a failure is logged, not fatal: a twelve-hour run must not end on one page
  local said line
  said="$(python3 "$CLI_LIB/install_method.py" "$METHOD_DIR" 2>&1)" || hlog "install: a page kept a marker it could not fill"
  while IFS= read -r line; do [ -n "$line" ] && hlog "$line"; done <<< "$said"
  return 0
}

cli_preflight() {                 # prints why it refused, and returns non-zero, when the key or the model cannot work
  if declare -F driver_preflight > /dev/null; then
    local said code=0
    said=$(driver_preflight) || code=$?
    if [ "$code" != 2 ]; then
      echo "$said"
      return "$code"
    fi
  fi
  PREFLIGHT_BASE="$BASE_URL" PREFLIGHT_PATH="$PREFLIGHT_PATH" PREFLIGHT_SHAPE="$PREFLIGHT_SHAPE" PREFLIGHT_MODEL="$MODEL" \
  python3 - <<'PY'
import json, os, sys, time, urllib.error, urllib.request
# Verify the endpoint and API key with one minimal request before allocating GPU time, while retrying
# transient rate-limit and upstream errors (429/5xx) so brief provider congestion does not abort startup.
url = os.environ["PREFLIGHT_BASE"].rstrip("/") + os.environ["PREFLIGHT_PATH"]
model, key = os.environ["PREFLIGHT_MODEL"], os.environ["AGENT_API_KEY"]
# max_tokens 16, not 1: some models reject a smaller cap outright (meta/muse-spark-1.3 returns 400
# "`max_output_tokens` The number must be `>= 16`"), and the preflight would then refuse to start on an
# error it caused itself -- a working key and model looking exactly like a broken one.
shape = {"messages": {"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
         "responses": {"max_output_tokens": 16, "input": "hi"}}[os.environ["PREFLIGHT_SHAPE"]]
body = json.dumps({"model": model, **shape}).encode()
TRANSIENT = {408, 409, 425, 429, 500, 502, 503, 504}   # busy or briefly broken; the key is not the problem
DELAYS = (5, 15, 45, 90, 180)                          # ~5.5 minutes of patience, far cheaper than a lost run
for attempt, delay in enumerate((*DELAYS, None)):
    req = urllib.request.Request(url, data=body, headers={
        "content-type": "application/json", "x-api-key": key,
        "authorization": "Bearer " + key, "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read(1)
        print(f"endpoint ok: {model} at {url}"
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
