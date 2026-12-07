#!/usr/bin/env python3
"""Build one engagement's own copy of S800's adapter for the Hermit learner, and the template root the check compares
it with.

    python3 agents/s800-ssd/hermit/make_copy.py [--live ROOT] --out DIR

S800's adapter is `agents/s800-ssd/adapter`: everything of S800 a learner may change, in one directory under its
ADAPTER.md (the map the agent is given), with `skills/` (the pages and the method's settings), `agents/` (three role
pages), `records/` (the one store of earlier engagements' examples, mistakes and patterns, installed at the root's
records/ beside skills/; the outer loop may add to it) and `.hermit/` (the manifest, the check, the learner's guide).

  DIR/root   the adapter's fixed part (`.hermit/`, `exports.yaml`, `README.md`) with a copy of S800's skill lint and a
             baseline of the learnable files as they are now: each one's size and the lint findings it already has.
             Hermit's check holds every later version against it.
  DIR/copy   the root plus the learnable files themselves.

`--live` is an install root of this run: there the adapter's files are the ones the agent reads, with every
placeholder filled for its CLI, so the learner edits the text the agent sees. Without it (a developer's host) the
files come from `agents/s800-ssd/adapter` itself. Tools and their data are not in the adapter and stay out of the copy.
"""
import argparse
import fnmatch
import hashlib
import importlib.machinery
import importlib.util
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
S800 = HERE.parent
ADAPTER = S800 / "adapter"
FIXED = (".hermit", "exports.yaml", "README.md")       # the adapter's fixed part: what a learner reads and may not change
CODEBOOK = "skills/serving-plan/codebook.json"
# Fixed files kept among the skills (.hermit/adapter.yaml's `fixed`): each skill's discovered cards and their rules page.
# Only tools/harvest_discoveries.py --promote writes them, so they are not in the copy a learner edits, and the learner's
# check refuses a file it adds under these paths.
FIXED_IN_SKILLS = ("skills/*/discovered.md", "skills/serving-research/discovered-cards.md")


def fixed_in_skills(rel):
    return any(fnmatch.fnmatch(rel, pattern) and rel.count("/") == pattern.count("/") for pattern in FIXED_IN_SKILLS)


def load(path, name):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def learnable():
    """The adapter's learnable files, as paths in it: ADAPTER.md, every file under skills/ but the fixed ones
    (FIXED_IN_SKILLS), every role page, every page of the records."""
    out = ["ADAPTER.md"] if (ADAPTER / "ADAPTER.md").is_file() else []
    out += sorted(rel for rel in (p.relative_to(ADAPTER).as_posix() for p in (ADAPTER / "skills").rglob("*") if p.is_file())
                  if not fixed_in_skills(rel))
    out += sorted(p.relative_to(ADAPTER).as_posix() for p in (ADAPTER / "agents").glob("*.md"))
    out += sorted(p.relative_to(ADAPTER).as_posix() for p in (ADAPTER / "records").glob("*.md"))
    return out


def live_dirs(root):
    """(skills, agents) of an install root: a CLI keeps its role pages under `agents/` or `subagents/`."""
    root = Path(root)
    agents = next((root / d for d in ("agents", "subagents") if (root / d).is_dir()), root / "agents")
    return root / "skills", agents


def pages(live=None):
    """{path in the adapter: the file it comes from}. From an install root when one is given: the adapter's files where
    the agent reads them, and any page a learned layer added to one of the adapter's skills. A file S800 keeps with its
    tools (`agents/s800-ssd/skills`: a generated page, data) is not the adapter's and is left out."""
    if not live:
        return {rel: ADAPTER / rel for rel in learnable()}
    skills, agents = live_dirs(live)
    out = {}
    for rel in learnable():
        src = (Path(live) / rel if rel == "ADAPTER.md" or rel.startswith("records/") else skills / rel[len("skills/"):]
               if rel.startswith("skills/") else agents / rel[len("agents/"):])
        if src.is_file():
            out[rel] = src
        elif rel.startswith("agents/") and any(agents.glob(Path(rel).stem + ".*")):
            # A CLI that keeps a role in a form of its own (Codex: a custom agent in TOML, written from the page at
            # install). The copy holds the page as the adapter has it, so that the adapter is whole; such a CLI's role
            # pages are not on the surface (stream.py), since a changed page could not be laid over what it reads.
            out[rel] = ADAPTER / rel
    own = {p.name for p in (ADAPTER / "skills").iterdir() if p.is_dir()}
    for path in sorted(skills.rglob("*.md")) if skills.is_dir() else []:
        rel = path.relative_to(skills)
        if rel.parts[0] in own and not (S800 / "skills" / rel).is_file() and not fixed_in_skills(f"skills/{rel.as_posix()}"):
            out.setdefault(f"skills/{rel.as_posix()}", path)
    return dict(sorted(out.items()))


def owners(live):
    """Who a codebook row may name as its owner: every skill of the adapter and every role S800 has. From S800's own
    pages, not from the install: a run's config can leave a role out (harness.toml `subagents_off`), and the row that
    names it is still right."""
    roles = [p.stem for d in (S800 / "subagents", ADAPTER / "agents") for p in d.glob("*.md")]
    roles += [p.stem for p in live_dirs(live)[1].glob("*")] if live else []
    return sorted({p.name for p in (ADAPTER / "skills").iterdir() if p.is_dir()} | {r for r in roles if not r.startswith("_")})


def build(live, out, engine=None, surface=None):
    out = Path(out)
    root, copy = out / "root", out / "copy"
    for d in (root, copy):
        if d.exists():
            shutil.rmtree(d)
    root.mkdir(parents=True)
    for name in FIXED:
        src = ADAPTER / name
        if src.is_dir():
            shutil.copytree(src, root / name, ignore=shutil.ignore_patterns("__pycache__", "baseline.json", "skill_lint.py", "codebook_page.py"))
        else:
            shutil.copy2(src, root / name)
    shutil.copy2(S800 / "skill_lint.py", root / ".hermit" / "skill_lint.py")
    shutil.copy2(S800 / "skills" / "serving-plan" / "codebook_page.py", root / ".hermit" / "codebook_page.py")
    shutil.copy2(S800 / "skills" / "serving-plan" / "search_policy.py", root / ".hermit" / "search_policy.py")
    lint = load(S800 / "skill_lint.py", "s800_skill_lint")
    explore = load(S800 / "skills" / "serving-plan" / "explore", "s800_explore_settings")
    found = pages(live)
    files = {}
    for rel, src in found.items():
        entry = {"bytes": src.stat().st_size, "sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
        if rel.endswith((".md", ".json")):
            entry["findings"] = sorted({(rule, " ".join(line.split())) for _, rule, line in lint.lint(src)})
        files[rel] = entry
    baseline = {"files": files, "tunables": {k: [low, high] for k, (_, low, high) in explore.TUNABLES.items()},
                "policy": {k: [low, high] for k, (_, low, high) in explore.POLICY_KNOBS.items()}}
    if surface:
        # This engagement's editable surface: every other file of the adapter stays as it is now (the check compares
        # its digest), whatever the adapter's manifest allows in general.
        baseline["surface"] = list(surface)
    book = found.get(CODEBOOK)
    if book:
        # The codebook's rows as they are now: what the tools read each signal by stays, and no row is removed. The
        # engine's source, when this run has it, is where a row's code references are checked.
        page = load(S800 / "skills" / "serving-plan" / "codebook_page.py", "s800_codebook_page")
        rows = json.loads(book.read_text()).get("signals", [])
        tree = Path(engine) / "python" / "sglang" if engine else None
        baseline["codebook"] = {"owners": owners(live), "engine": str(tree) if tree and tree.is_dir() else "",
                                "rows": {r["id"]: {**{k: r.get(k) for k in page.WIRED}, "code": r.get("code") or []} for r in rows}}
    (root / ".hermit" / "baseline.json").write_text(json.dumps(baseline, indent=1) + "\n")
    shutil.copytree(root, copy)
    for rel, src in found.items():
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, copy / rel)
    return root, copy, files


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", help="an install root of this run (default: agents/s800-ssd/adapter itself)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", help="the engine's source: a codebook row's code references are checked against it")
    ap.add_argument("--surface", action="append", help="a file a revision may change in this engagement (repeat); default: all")
    a = ap.parse_args()
    root, copy, files = build(a.live, a.out, a.engine, a.surface)
    size = sum(f["bytes"] for f in files.values())
    print(f"{copy}: {len(files)} files, {size // 1000} KB (the adapter's fixed part and its baseline: {root})")


if __name__ == "__main__":
    sys.exit(main())
