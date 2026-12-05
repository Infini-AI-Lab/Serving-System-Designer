#!/bin/bash
# Image layer: the pinned CLI (Claude Code, or dsh with harness=deepseek) from its driver, the same install agents/s800-old
# has (agents/_lib/cli/<name>/install.sh), plus the upstream Nsight Compute report skill. KernelWiki is left out: this arm
# carries the reference skills only.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG']).get('harness') or 'claude-code')")"
bash "$HERE/../_lib/cli/$HARNESS/install.sh"

KDA_SKILLS_DIR="${KDA_SKILLS_DIR:-/opt/kda-skills}"
mkdir -p "$KDA_SKILLS_DIR"
if git clone --depth 1 -q "https://github.com/mit-han-lab/ncu-report-skill.git" "$KDA_SKILLS_DIR/ncu-report-skill" 2>/dev/null; then
  echo "skill ncu-report-skill: $(git -C "$KDA_SKILLS_DIR/ncu-report-skill" rev-parse --short HEAD)"
  rm -rf "$KDA_SKILLS_DIR/ncu-report-skill/.git"
else
  echo "skill ncu-report-skill: unavailable at build time, continuing without it" >&2
fi
