#!/bin/bash
# s800-ssd's adapter, which every engagement's stream changes and promote.py carries on: it passes its own check as it
# stands, and its history and bank read.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S800="$HERE"                       # a full agent: the code beside the adapter is its own
PY="${PY:-python3}"
"$PY" - "$HERE" "$S800" <<'EOF' || exit 1
import importlib.machinery, importlib.util, json, shutil, sys, tempfile
from pathlib import Path
here, s800 = Path(sys.argv[1]), Path(sys.argv[2])
def load(path, name):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
sys.path.insert(0, str(s800 / "hermit"))
import make_copy
with tempfile.TemporaryDirectory() as tmp:
    merged = Path(tmp) / "merged"
    shutil.copytree(here / "adapter", merged, ignore=shutil.ignore_patterns("__pycache__", "history.*"))
    make_copy.ADAPTER = merged
    root, copy, files = make_copy.build(None, Path(tmp) / "work")
    issues = load(copy / ".hermit" / "check.py", "rrsi_check").check(str(copy))
    if issues:
        sys.exit(f"FAIL: the adapter does not pass its own check: {issues[:3]}")
history = here / "adapter" / ".hermit" / "history.jsonl"
rows = [json.loads(l) for l in history.read_text().splitlines() if l.strip()] if history.is_file() else []
bank = json.loads((here / "hermit" / "bank" / "bank.json").read_text())
print(f"ok: the adapter is complete ({len(files)} files) and passes its check; {len(rows)} engagement(s) in its history, {len(bank['entries'])} change(s) in its bank")
EOF
"$PY" -m py_compile "$S800/hermit/promote.py" || { echo "FAIL: promote.py does not compile"; exit 1; }
if [ -f "$HERE/../../evaluation_results/rrsi_evolves.py" ]; then
  "$PY" -m py_compile "$HERE/../../evaluation_results/rrsi_evolves.py" || { echo "FAIL: rrsi_evolves.py does not compile"; exit 1; }
fi
echo "s800-ssd adapter check PASS"
