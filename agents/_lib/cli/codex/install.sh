#!/bin/bash
# Image layer: Node.js (official tarball, no apt) and the pinned Codex CLI. Runs as root with network.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE_VERSION=22.23.2
VERSION="$(python3 "$HERE/../cli.py" setting "$HERE" codex_version)"          # AGENT_CONFIG's, else driver.json's
if ! command -v node >/dev/null; then
  curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.gz" \
    | tar -xz -C /usr/local --strip-components=1
fi
npm install -g --no-fund --no-audit "@openai/codex@${VERSION}"
codex --version
