#!/bin/bash
# Is a Claude Code version safe to pin? One command, no model, no key, no GPU:
#   bash agents/_lib/cli/claude-code/upgrade-check.sh 2.1.330            # a version from npm
#   bash agents/_lib/cli/claude-code/upgrade-check.sh                    # the version driver.json pins now
#   bash agents/_lib/cli/claude-code/upgrade-check.sh latest --base IMG  # on another base image
# It installs that version in a throwaway image on top of a local task image (the CLI's own install, with the network),
# then runs every real-CLI test with the network off, against the scripted model:
#   contract-test.sh  the hooks, payloads, tools and stream the harness reads
#   effort-test.sh    each agent's effort, the reviewer's light start, the output limit of an unknown model
#   model-test.sh     a model Claude Code does not know: its name, routing, price and window
#   skills-test.sh    every skill's description and body reach the model whole
# When all pass, pinning the version is one line: "version" in driver.json `config` (nothing else names it). When one
# fails, its output says which assumption the new version broke; that is the only place to patch.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(cd "$HERE/../../../.." && pwd)"
VERSION=""; BASE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --base) BASE="$2"; shift 2 ;;
    *) VERSION="$1"; shift ;;
  esac
done
VERSION="${VERSION:-$(python3 -c "import json; print(json.load(open('$HERE/driver.json'))['config']['version'])")}"
# The base: a task image this host already has, for its python3 and bash (nothing of the task is used). One that carries
# Node.js already is taken first; one without it (built for nop, oracle or a reference run) gets Node.js in the throwaway
# layer, the version install.sh installs, so a failed install below is about the Claude Code version and nothing else.
NODE_VERSION="$(sed -n 's/^NODE_VERSION=//p' "$HERE/install.sh")"
if [ -z "$BASE" ]; then
  fallback=""
  for img in $(docker images --format '{{.Repository}}:{{.Tag}}' | grep '^serving-env/task:'); do
    has() { docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void --entrypoint sh "$img" -c "$1" > /dev/null 2>&1; }
    if has 'command -v npm && command -v python3 && command -v bash'; then BASE="$img"; break; fi
    if [ -z "$fallback" ] && has 'command -v curl && command -v python3 && command -v bash'; then fallback="$img"; fi
  done
  BASE="${BASE:-$fallback}"
fi
[ -n "$BASE" ] || { echo "no serving-env/task image with python3, bash and npm or curl on this host: give one with --base IMAGE"; exit 2; }
TAG="serving-env/cli-check:$(echo "$VERSION" | tr -c 'A-Za-z0-9_.\n-' '_')"
echo "Claude Code $VERSION on $BASE"
docker build -q -t "$TAG" - > /dev/null <<EOF || { echo "FAIL: could not install @anthropic-ai/claude-code@$VERSION"; exit 2; }
FROM $BASE
RUN command -v npm > /dev/null || curl -fsSL https://nodejs.org/dist/v$NODE_VERSION/node-v$NODE_VERSION-linux-x64.tar.gz | tar -xz -C /usr/local --strip-components=1
RUN npm install -g @anthropic-ai/claude-code@$VERSION > /dev/null 2>&1 && claude --version
EOF
trap 'docker rmi "$TAG" > /dev/null 2>&1' EXIT
run() { docker run --rm --network none -e NVIDIA_VISIBLE_DEVICES=void --add-host openrouter.ai.test:127.0.0.1 \
          -v "$REPO/agents:/agents:ro" --entrypoint bash "$TAG" "$@"; }
GOT="$(run -c 'claude --version' | awk '{print $1}')"        # the number, when a tag such as `latest` was asked for
echo "installed: $GOT"
fail=0
for t in contract-test effort-test model-test skills-test; do
  out="$(run "/agents/_lib/cli/claude-code/$t.sh" 2>&1)"; code=$?
  if [ "$code" = 0 ]; then
    echo "ok    $t: $(echo "$out" | grep '^ok' | tail -1 | cut -c1-150)"
  else
    fail=1; echo "FAIL  $t (exit $code):"; echo "$out" | grep -E "FAIL|^  -|not |lack" | head -20 | sed 's/^/        /'
  fi
done
if [ "$fail" = 0 ]; then
  echo "Claude Code $GOT keeps every assumption the harness makes. To pin it: \"version\": \"$GOT\" in $HERE/driver.json"
else
  echo "Claude Code $GOT breaks an assumption above. Patch the place the failing test names, and run this again."
fi
exit "$fail"
