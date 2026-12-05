#!/bin/bash
# The codebook (adapter/skills/serving-plan/codebook.json and the page generated from it, codebook.md; the generator
# and the rules of a row are skills/serving-plan/codebook_page.py): the json loads, ids are
# unique, rows carry their keys and allowed values, design families exist in designs.md, owners exist as skills or
# subagents, every row without a field says how it is read (summary or profile), kernel rows match roofline's KERNELS
# families one to one, the page is what codebook_page.py writes, and every code path:function resolves in the SGLang
# 0.5.22 tree when it is on this machine (~/.cache/ssd-refs/sglang-v0.5.22, or $SGLANG_REF). No GPU.
# Usage: bash agents/s800-ssd/test_codebook.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLAN="$HERE/skills/serving-plan"
REF="${SGLANG_REF:-$HOME/.cache/ssd-refs/sglang-v0.5.22}"
fail() { echo "FAIL: $*"; exit 1; }

python3 - "$HERE" "$REF" <<'EOF' || fail "codebook.json checks"
import importlib.machinery
import importlib.util
import json
import re
import sys
from pathlib import Path

here, ref = Path(sys.argv[1]), Path(sys.argv[2])
plan = here / "skills" / "serving-plan"
errors = []
bad = errors.append

try:
    data = json.loads((here / "adapter" / "skills" / "serving-plan" / "codebook.json").read_text())
except (OSError, ValueError) as e:
    print(f"codebook.json does not load: {e}")
    sys.exit(1)
rows = data.get("signals")
if not isinstance(rows, list) or not rows:
    print("codebook.json has no signals")
    sys.exit(1)

spec = importlib.util.spec_from_file_location("codebook_page", plan / "codebook_page.py")
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)
families = set(re.findall(r"^\*\*([A-Z]+\d+)\.", (here / "adapter" / "skills" / "serving-plan" / "designs.md").read_text(), re.M))
owners = {p.name for p in (here / "adapter" / "skills").iterdir() if (p / "SKILL.md").is_file()} | \
         {p.stem for d in ("subagents", "adapter/agents") for p in (here / d).glob("*.md") if not p.stem.startswith("_")}
if len(families) < 20:
    bad(f"designs.md: only {len(families)} family ids found ({sorted(families)}); the pattern no longer matches it")

ids = [r.get("id") for r in rows]
for dup in sorted({i for i in ids if ids.count(i) > 1}):
    bad(f"duplicate id {dup}")
for r in rows:
    errors += cb.row_problems(r, families, owners)                # the rules of a row: codebook_page.py

# Kernel rows against roofline's registry: one row per family, by its exact string.
path = here / "skills" / "serving-measurement" / "roofline"
spec = importlib.util.spec_from_loader("roofline_tool", importlib.machinery.SourceFileLoader("roofline_tool", str(path)))
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
registry = {k[1] for k in tool.KERNELS}
rows_fam = [r.get("family") for r in rows if r.get("family")]
for f in sorted(registry - set(rows_fam)):
    bad(f"roofline family {f!r} has no kernel row")
for f in sorted(set(rows_fam) - registry):
    bad(f"kernel row family {f!r} is not in roofline's KERNELS")
for f in sorted({f for f in rows_fam if rows_fam.count(f) > 1}):
    bad(f"family {f!r} has more than one row")

# Code paths against the 0.5.22 tree, when it is here.
root = ref / "python" / "sglang"
if root.is_dir():
    checked = sum(len(r.get("code") or []) for r in rows)
    for r in rows:
        errors += cb.code_problems(r, root)
    print(f"code: {checked} path:function references checked in {ref.name}")
else:
    print(f"code: skipped, no SGLang tree at {ref}")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print(f"codebook.json: {len(rows)} rows, {len(registry)} kernel families, checks pass")
EOF

# The page is the generator's output.
BOOK="$HERE/adapter/skills/serving-plan"
python3 "$PLAN/codebook_page.py" --stdout | diff -u "$BOOK/codebook.md" - > /dev/null \
  || fail "codebook.md is stale: run python3 agents/s800-ssd/skills/serving-plan/codebook_page.py"
echo "codebook.md: up to date ($(wc -c < "$BOOK/codebook.md") characters)"

# What may not enter a skill: no task identities, model names or tuned constants.
python3 "$HERE/skill_lint.py" "$BOOK/codebook.md" "$BOOK/codebook.json" || fail "skill_lint on the codebook"
echo "PASS"
