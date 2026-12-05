#!/bin/bash
# One-time host setup using uv (re-run after pulling submodule updates):
#   1. Initializes git submodules at their pinned commits:
#      - third_party/hermit (v0.2.0, matching hermit_package in agents/s800-ssd/harness.toml)
#      - third_party/harbor (v0.25.0)
#   2. Creates .venv (Python 3.12+) via uv and installs requirements.txt (including editable third_party/hermit).
#   3. Creates ~/.cache/hermit/harbor-venv (or $HERMIT_HARBOR_VENV) via uv and installs editable third_party/harbor.
#   4. Verifies imports, version parity, and host runtime tools (Docker, bubblewrap, Modal auth).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$PWD"

# 1. Submodules
if [ -e .git ]; then
  git submodule sync -q --recursive
  git submodule update --init --recursive
fi
for d in third_party/harbor third_party/hermit; do
  [ -f "$d/pyproject.toml" ] || {
    echo "setup: $d is empty. Clone with: git clone --recurse-submodules <repo-url> (or run: git submodule update --init --recursive)" >&2
    exit 1
  }
done

# Ensure uv >= 0.13.5 (required by third_party/harbor's uv_build>=0.13.5,<0.14)
export PATH="$HOME/.local/bin:$PATH"
uv_ok() {
  command -v uv > /dev/null && python3 -c 'import subprocess, sys; v = subprocess.check_output(["uv", "--version"], text=True).split()[1]; sys.exit(tuple(int(x) for x in v.split(".")[:3]) < (0, 13, 5))' 2> /dev/null
}
if ! uv_ok; then
  if command -v uv > /dev/null; then
    echo "setup: upgrading uv to >= 0.13.5"
    uv self update 2> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  else
    echo "setup: installing uv into ~/.local/bin"
    curl -LsSf https://astral.sh/uv/install.sh | sh
  fi
fi
command -v uv > /dev/null || { echo "setup: uv could not be installed (https://docs.astral.sh/uv/)" >&2; exit 1; }
uv_ok || { echo "setup: third_party/harbor requires uv >= 0.13.5 (found $(uv --version)); upgrade uv via: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2; exit 1; }

new_enough() { [ ! -L "$1" ] && [ -x "$1/bin/python" ] && "$1/bin/python" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; }

# 2. Runner & Hermit environment (.venv) via uv
if [ -L .venv ]; then
  rm -f .venv
fi
if ! new_enough .venv; then
  [ -e .venv ] && echo "setup: .venv Python is older than 3.12: recreating with uv"
  rm -rf .venv
  uv venv -q --python ">=3.12" .venv
fi
uv pip install -q --python .venv/bin/python -r requirements.txt

# 3. Harbor environment ($HERMIT_HARBOR_VENV) via uv
HARBOR_VENV="${HERMIT_HARBOR_VENV:-$HOME/.cache/hermit/harbor-venv}"
if [ -L "$HARBOR_VENV" ]; then
  rm -f "$HARBOR_VENV"
fi
if ! new_enough "$HARBOR_VENV"; then
  rm -rf "$HARBOR_VENV"
  mkdir -p "$(dirname "$HARBOR_VENV")"
  uv venv -q --python ">=3.12" "$HARBOR_VENV"
fi
uv pip install -q --python "$HARBOR_VENV/bin/python" -e "$ROOT/third_party/harbor"

# 4. Verify imports and version parity
ok=1
pinned="$(sed -n 's/^version = "\(.*\)"/\1/p' third_party/hermit/pyproject.toml | head -1)"
sandbox="$(sed -n 's/^hermit_package = "hermit-harness==\([^"]*\)".*/\1/p' agents/s800-ssd/harness.toml)"
[ "$pinned" = "$sandbox" ] || {
  echo "setup: third_party/hermit is $pinned but agents/s800-ssd/harness.toml installs hermit-harness==$sandbox in sandboxes: pin one version" >&2
  ok=0
}
hermit_v="$(.venv/bin/python -c 'import hermit, hermit.agent.evolver.base, hermit.task, huggingface_hub, modal, daytona, mcp, jsonschema, yaml, pytest; print(hermit.__version__)' 2>&1)" \
  && echo "hermit $hermit_v in .venv ($(.venv/bin/python -V)); command: .venv/bin/hermit" \
  || { echo "setup: Hermit or runner dependencies failed to import in .venv: $hermit_v" >&2; ok=0; }
harbor_v="$("$HARBOR_VENV/bin/harbor" --version 2>&1 | tail -1)" \
  && "$HARBOR_VENV/bin/python" -c 'import harbor.trial.trial, harbor.agents.factory, harbor.environments.docker.docker' \
  && echo "harbor $harbor_v at $HARBOR_VENV/bin/harbor ($("$HARBOR_VENV/bin/python" -V))" \
  || { echo "setup: Harbor failed to run from $HARBOR_VENV: $harbor_v" >&2; ok=0; }
[ "$ok" = 1 ] || exit 1
echo "venv ready: .venv/bin/python"

command -v docker > /dev/null || echo "note: no docker on PATH: the local backend and Harbor's task environments need Docker (with the NVIDIA container toolkit for GPUs)"
command -v bwrap > /dev/null || echo "note: no bwrap on PATH: Hermit's sandboxes need bubblewrap (apt install bubblewrap / dnf install bubblewrap)"
if [ ! -f "$HOME/.modal.toml" ] && [ -z "${MODAL_TOKEN_ID:-}" ]; then
  echo "Modal is not authenticated yet. Run:  .venv/bin/modal token new"
fi
