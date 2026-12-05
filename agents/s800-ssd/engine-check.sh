#!/bin/bash
# What does an SGLang version change for S800? One command, no GPU, no model:
#   bash agents/s800-ssd/engine-check.sh v0.5.23          # a tag or branch of sgl-project/sglang (a shallow clone, kept)
#   bash agents/s800-ssd/engine-check.sh /path/to/sglang  # a checkout
# S800 does not name the engine's version anywhere it acts on: the task pins it (its hardware component's base_image),
# the tools find the engine at $TASK_ENGINE, and the pages are corrected for the installed engine at run time (the
# "This engine" section of the always-on file). So a new pin needs no change here. This shows what that run will see:
#   1. whether what S800's tools assume of the engine's source still holds (the only place a tool could need a patch);
#   2. the "This engine" section an agent on this version would be given;
#   3. the pages' own check, when this is the version they were last checked on.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REF="${1:?a tag or branch of sgl-project/sglang, or a path to a checkout}"
if [ -d "$REF/python/sglang" ]; then SRC="$REF"; else
  SRC="${SGLANG_CHECK_DIR:-$HOME/.cache/ssd-refs}/sglang-$REF"
  [ -d "$SRC/python/sglang" ] || git clone -q --depth 1 --branch "$REF" https://github.com/sgl-project/sglang "$SRC" \
    || { echo "could not fetch sgl-project/sglang at $REF"; exit 2; }
fi
echo "== what S800's tools assume of $SRC"
python3 "$HERE/skill_flags.py" --tools --engine "$SRC"; tools=$?
echo; echo "== what an agent on this version is told"
python3 "$HERE/skill_flags.py" --notes --engine "$SRC"
echo; echo "== the pages against the version they were checked on"
python3 "$HERE/skill_flags.py" --record --check --engine "$SRC"
echo
if [ "$tools" = 0 ]; then echo "ok: S800 needs no change for this engine; pin it in the task's hardware component (base_image)."
else echo "FAIL: a tool's assumption above does not hold on this engine; that tool is the place to patch."; fi
exit "$tools"
