#!/bin/bash
# Image layer: the pinned CLI (Claude Code, or dsh with harness=deepseek) from its driver, the same install agents/s800-old
# has (agents/_lib/cli/<name>/install.sh). Nothing else: the baseline installs no skills.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG']).get('harness') or 'claude-code')")"
bash "$HERE/../_lib/cli/$HARNESS/install.sh"
