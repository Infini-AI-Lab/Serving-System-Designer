#!/bin/bash
# Image layer: the CLI the `harness` setting names (its driver's install.sh, agents/_lib/cli/<name>/), then what the
# method needs whichever CLI runs it. Runs as root with network.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARNESS="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG']).get('harness') or 'claude-code')")"
bash "$HERE/../_lib/cli/$HARNESS/install.sh"

# Hermit, for the stream that improves this run's copy of S800 after each main benchmark (agents/s800-old/hermit). In a
# virtual environment of its own, so the engine's Python is untouched. Only when `hermit_package` names what to install
# (a pip requirement such as hermit-harness==0.2.0); a failure is not fatal: the engagement runs without the stream.
HERMIT_PACKAGE="$(python3 -c "import json,os; print(json.loads(os.environ['AGENT_CONFIG']).get('hermit_package') or '')")"
if [ -n "$HERMIT_PACKAGE" ]; then
  # Hermit needs Python 3.12 or newer. The image's own python3 is used when it is that; otherwise uv, which the task
  # image carries for its test environments, makes the environment with a Python of its own.
  hermit_venv() {
    if python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' && python3 -m venv /opt/hermit \
         && /opt/hermit/bin/pip install -q "$HERMIT_PACKAGE"; then return 0; fi
    rm -rf /opt/hermit
    command -v uv > /dev/null && uv venv -q --seed --python 3.12 /opt/hermit \
      && /opt/hermit/bin/pip install -q "$HERMIT_PACKAGE"
  }
  if hermit_venv && /opt/hermit/bin/python -c "import hermit; print('hermit', hermit.__version__, 'on python', __import__('sys').version.split()[0])"; then :
  else echo "hermit: $HERMIT_PACKAGE could not be installed, continuing without the stream" >&2; fi
fi

# The Kernel Design Agents skills (NVlabs/kda ships these as submodules from mit-han-lab). They are already Claude
# Code skills, with their own descriptions, so the model invokes them when the question fits: ncu-report-skill for
# reading Nsight Compute output, KernelWiki for Blackwell/Hopper kernel work -- the latter will correctly decline on
# hardware it does not cover, which is most of what this environment runs today.
#
# Cloned rather than vendored: they carry their own licences and we distribute nothing. A failure here is not fatal,
# because an engagement without them is diminished, not broken.
KDA_SKILLS_DIR="${KDA_SKILLS_DIR:-/opt/kda-skills}"
mkdir -p "$KDA_SKILLS_DIR"
for repo in ncu-report-skill KernelWiki; do
  if git clone --depth 1 -q "https://github.com/mit-han-lab/${repo}.git" "$KDA_SKILLS_DIR/${repo}" 2>/dev/null; then
    echo "kda skill ${repo}: $(git -C "$KDA_SKILLS_DIR/${repo}" rev-parse --short HEAD)"
    rm -rf "${KDA_SKILLS_DIR:?}/${repo}/.git"   # the history is not wanted in the image
  else
    echo "kda skill ${repo}: unavailable at build time, continuing without it" >&2
  fi
done
