#!/bin/bash
# Image layer: Node.js, the pinned DeepSeek Harness CLI, and a headless profile holding its Claude-compatible hook
# plugin. Runs as root with network; the sandbox installs nothing at run time.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NODE_VERSION=24.22.2                       # dsh's engines field asks for >= 24.9
PNPM_VERSION=12.16.1                       # `dsh plugin` forwards to pnpm
VERSION="$(python3 "$HERE/../cli.py" setting "$HERE" dsh_version)"   # AGENT_CONFIG's, else driver.json's
major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
if [ "$major" -lt 24 ]; then
  rm -rf /usr/local/lib/node_modules/npm /usr/local/lib/node_modules/corepack   # unpacking over an older npm breaks both
  curl -fsSL "https://nodejs.org/dist/v${NODE_VERSION}/node-v${NODE_VERSION}-linux-x64.tar.gz" \
    | tar -xz -C /usr/local --strip-components=1
fi
npm install -g --no-fund --no-audit "@deepseek-ai/dsh@${VERSION}" "pnpm@${PNPM_VERSION}"
dsh --version
# At the job limit dsh would kill a foreground command at its 5 s timeout without saying why; refuse it instead.
python3 "$HERE/patch_dsh.py" "$(npm root -g)/@deepseek-ai/dsh"

# The exact version, not `latest`: npm's latest tag is on 0.0.1-rc.5, which dsh's plugin manager refuses as incompatible.
# The protocol package is the plugin's peer, and a profile does not install peers by itself.
export DSH_HOME=/opt/dsh-home
dsh --profile headless --dump-default-config > /dev/null
dsh plugin --profile headless add "@deepseek-ai/dsh-hooks-claude-code@${VERSION}" \
    "@deepseek-ai/dsh-hook-protocol@${VERSION}"
