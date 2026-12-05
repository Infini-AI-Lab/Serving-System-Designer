#!/bin/bash
# Image layer: Node.js (official tarball, no apt) and the pinned Claude Code CLI. Runs as root with network.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE_VERSION=22.23.2
CLAUDE_CODE_VERSION="$(python3 "$HERE/../cli.py" setting "$HERE" version)"     # AGENT_CONFIG's, else driver.json's
if ! command -v node >/dev/null; then
  curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.gz" \
    | tar -xz -C /usr/local --strip-components=1
fi
npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"
claude --version
