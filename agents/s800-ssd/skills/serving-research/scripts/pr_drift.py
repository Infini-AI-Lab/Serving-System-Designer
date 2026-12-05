#!/usr/bin/env python3
"""pr_drift.py: how far an upstream pull request is from the pinned engine, before you try to backport it.

    curl -sL https://github.com/sgl-project/sglang/pull/12345.diff -o /workspace/pr12345.diff
    pr_drift.py /workspace/pr12345.diff                      against $TASK_ENGINE or /ref/sglang
    pr_drift.py pr.diff --engine /ref/sglang --apply-check   also `git apply --check` (reads, changes nothing)
    pr_drift.py pr.diff --remap /workspace/pr12345.pin.diff  the diff with moved paths rewritten, and the apply line
    pr_drift.py pr.diff --json

A PR is written against upstream main, which moves ahead of the pin: files get moved or split, helpers it calls may
have been added by an earlier PR, and the flag it extends may not exist yet. For each file the diff touches it says:

  same      the file is at the same path and the hunks' context lines are in it (the share found)
  moved     no file at that path, but one with the same name elsewhere: remap the path, then compare
  missing   neither: a file created upstream by an earlier PR, a dependency to backport first or to rewrite
  new       the PR creates it (fine, unless the pin already has one)

and, from the added lines: the `sglang` imports whose module or name the pin lacks (the dependencies), the launch flags
and SGLANG_* variables they introduce or use and whether the pin has them, and the test files (often depend on upstream
test helpers; port the assertion, not the file). Output `prsearch show sglang N --diff --max-lines 100000` works too:
the text before the first `diff --git` is skipped.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

FLAG = re.compile(r"(?<![\w-])--([a-z][a-z0-9]+(?:-[a-z0-9]+)+)\b")
ENV = re.compile(r"\bSGLANG_[A-Z0-9_]*[A-Z0-9]\b")
IMPORT = re.compile(r"^\s*from\s+(sglang[\w.]*)\s+import\s+\(?([\w,\s]+)")
HUNK = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@\s?(.*)")


def engine_dir(arg):
    for c in (arg, os.environ.get("TASK_ENGINE"), "/ref/sglang"):
        if c and (Path(c) / "python/sglang").is_dir():
            return Path(c)
    sys.exit("pr_drift: no engine (pass --engine DIR; /ref/sglang in the sandbox)")


def parse(text):
    """The files of a unified diff: path, old path, status and hunks (header context, ' '/'-' lines, '+' lines)."""
    files, cur, hunk = [], None, None
    for line in text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            cur = {"old": parts[2][2:], "path": parts[3][2:], "status": "modified", "hunks": []}
            files.append(cur)
            hunk = None
        elif cur is None:
            continue
        elif line.startswith("new file mode"):
            cur["status"] = "new"
        elif line.startswith("deleted file mode"):
            cur["status"] = "deleted"
        elif line.startswith("rename from "):
            cur["old"], cur["status"] = line[12:], "renamed"
        elif (m := HUNK.match(line)):
            hunk = {"at": int(m.group(1)), "where": m.group(3).strip(), "context": [], "added": []}
            cur["hunks"].append(hunk)
        elif hunk is not None and line[:1] in (" ", "-") and not line.startswith("--- "):
            hunk["context"].append(line[1:])
        elif hunk is not None and line.startswith("+") and not line.startswith("+++ "):
            hunk["added"].append(line[1:])
    return files


class Engine:
    def __init__(self, root):
        self.root = root
        out = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True).stdout.splitlines()
        self.files = out or [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
        self.byname = {}
        for f in self.files:
            self.byname.setdefault(Path(f).name, []).append(f)
        self._grep = {}

    def text(self, rel):
        try:
            return (self.root / rel).read_text(errors="replace")
        except OSError:
            return ""

    def mentions(self, word):
        if word not in self._grep:
            r = subprocess.run(["git", "-C", str(self.root), "grep", "-l", "-I", "-F", "-e", word, "--", "python"],
                               capture_output=True, text=True)
            self._grep[word] = len(r.stdout.splitlines())
        return self._grep[word]

    def module(self, dotted):
        base = "python/" + dotted.replace(".", "/")
        for c in (base + ".py", base + "/__init__.py"):
            if (self.root / c).is_file():
                return c
        return None


def judge(f, eng):
    row = {"path": f["path"], "status": f["status"], "hunks": len(f["hunks"]), "notes": []}
    target = f["old"] if f["status"] in ("modified", "renamed", "deleted") else f["path"]
    if "/test" in "/" + f["path"] or Path(f["path"]).name.startswith("test_"):
        row["notes"].append("test file: port the assertion, not the file")
    if f["status"] == "new":
        row["verdict"] = "new" if not (eng.root / f["path"]).exists() else "new, but the pin already has this path"
    elif (eng.root / target).is_file():
        row["verdict"] = "same"
    else:
        alt = [p for p in eng.byname.get(Path(target).name, []) if p != target]
        row["verdict"] = "moved" if alt else "missing"
        if alt:
            row["notes"].append("pinned at " + ", ".join(alt[:3]))
            target = alt[0]
    if row["verdict"] in ("same", "moved") and f["hunks"]:
        have = {ln.strip() for ln in eng.text(target).splitlines()}
        ctx = [c.strip() for h in f["hunks"] for c in h["context"] if len(c.strip()) > 6]
        found = sum(c in have for c in ctx)
        row["context"] = f"{found}/{len(ctx)}"
        if ctx and found < 0.8 * len(ctx):
            row["notes"].append(f"only {found} of {len(ctx)} context lines are in the pinned file: the code moved under it")
        gone = [h["where"] for h in f["hunks"] if h["where"] and h["where"].split("(")[0].strip() not in eng.text(target)]
        if gone:
            row["notes"].append("hunk anchors absent in the pin: " + "; ".join(g[:60] for g in gone[:3]))
    added = [a for h in f["hunks"] for a in h["added"]]
    deps = []
    for a in added:
        m = IMPORT.match(a)
        if not m:
            continue
        mod = eng.module(m.group(1))
        if not mod:
            deps.append(f"module {m.group(1)}")
            continue
        src = eng.text(mod)
        deps += [f"{m.group(1)}.{n}" for n in (x.strip() for x in m.group(2).split(",")) if n and n not in src]
    if deps:
        row["notes"].append("imports the pin lacks: " + ", ".join(dict.fromkeys(deps)))
    row["deps"] = list(dict.fromkeys(deps))
    flags = {"--" + x for a in added for x in FLAG.findall(a)}
    envs = {x for a in added for x in ENV.findall(a)}
    row["flags"] = {fl: bool(eng.mentions(fl) or eng.mentions(fl[2:].replace("-", "_"))) for fl in sorted(flags)}
    row["envs"] = {e: bool(eng.mentions(e)) for e in sorted(envs)}
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diff")
    ap.add_argument("--engine")
    ap.add_argument("--apply-check", action="store_true", help="run `git apply --check` against the engine (no change)")
    ap.add_argument("--remap", metavar="OUT", help="write the diff with each moved file's path rewritten to the pinned one")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    eng = Engine(engine_dir(a.engine))
    files = parse(Path(a.diff).read_text(errors="replace"))
    if not files:
        sys.exit("pr_drift: no `diff --git` sections in the file (fetch the PR with .diff, or prsearch show --diff)")
    rows = [judge(f, eng) for f in files]
    check = None
    if a.apply_check:
        r = subprocess.run(["git", "-C", str(eng.root), "apply", "--check", "-v", str(Path(a.diff).resolve())],
                           capture_output=True, text=True)
        check = {"ok": r.returncode == 0, "out": (r.stdout + r.stderr).strip().splitlines()[-12:]}
    if a.remap:
        text = Path(a.diff).read_text(errors="replace")
        for f, r in zip(files, rows):
            if r["verdict"] == "moved":
                pinned = next(n[len("pinned at "):].split(", ")[0] for n in r["notes"] if n.startswith("pinned at "))
                text = text.replace(f["path"], pinned).replace(f["old"], pinned)
        Path(a.remap).write_text(text)
        skip = [r["path"] for r in rows if r["verdict"] == "missing" or "test file" in " ".join(r["notes"])]
        print(f"wrote {a.remap}. In a worktree of the engine (explore worktree P<k>):\n"
              "  git fetch --depth <the PR's commits + 3> https://github.com/<org>/<repo>.git pull/<N>/head   # its base blobs\n"
              f"  git apply --reverse --check {a.remap} 2>/dev/null && echo 'already applied' || \\\n"   # never apply a patch twice
              "  git apply --3way " + " ".join(f"--exclude='{x}'" for x in skip)
              + f" {a.remap}\n  git diff --name-only --diff-filter=U    # the files left with conflict markers: the work\n")
    if a.json:
        return print(json.dumps({"engine": str(eng.root), "files": rows, "apply_check": check}, indent=1))
    count = {}
    for r in rows:
        count[r["verdict"].split(",")[0]] = count.get(r["verdict"].split(",")[0], 0) + 1
        print(f"{r['verdict']:8s} {r['path']}  ({r['hunks']} hunks" + (f", context {r['context']}" if r.get("context") else "") + ")")
        for n in r["notes"]:
            print(f"         - {n}")
        for k in ("flags", "envs"):
            for name, have in r[k].items():
                print(f"         - {name}: {'in the pin' if have else 'new (the PR adds it, or an earlier PR did)'}")
    print("\n" + ", ".join(f"{v} {k}" for k, v in count.items()) + f" of {len(rows)} files; engine {eng.root}")
    if check:
        print(f"git apply --check: {'applies cleanly' if check['ok'] else 'does not apply'}")
        print("\n".join("  " + x for x in check["out"]))
    if count.get("missing") or any(r["deps"] for r in rows):
        print("Backport the missing files and imports first (find the PR that added each: prsearch search \"<name>\"), "
              "or rewrite the change against the pinned code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
