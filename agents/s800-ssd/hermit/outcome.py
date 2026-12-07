#!/usr/bin/env python3
"""Save the S800 adapter an engagement ended with, beside the serving system it built: both are the engagement's
outcome.

    python3 agents/s800-ssd/hermit/outcome.py --live ROOT --out DIR [--start DIR] [--stream DIR] [--always-on FILE]

  --live       an install root of this run (it holds ADAPTER.md, `skills/` and the role pages): what the agent reads now
  --out        where the outcome is written: $AGENT_LOGS/s800-final (synced to the run's record on the host; never
               /workspace, which is the deliverable and is graded as the agent's own work)
  --start      the copy made when the engagement began ($AGENT_LOGS/hermit/copy), for the list of what changed
  --stream     the Hermit stream's directory ($AGENT_LOGS/hermit), for its revisions and updates
  --always-on  the always-on file this run was given
  --explore    the design manager's store (default: $TASK_WORKDIR/explore), for the engagement's numbers in CHANGES.md:
               the three numbers (`explore loops`) and, beside them, the discoveries made and written up

What it writes: a Hermit adapter, laid out as agents/s800-ssd/adapter is, and the record of how it came about:
  ADAPTER.md, skills/, agents/   the adapter's learnable files as the run left them
  .hermit/, exports.yaml         the adapter's fixed part (the manifest, the check, the learner's guide)
  always-on.md       the always-on file the agent was given (S800's fixed rules, with ADAPTER.md composed in)
  changes.patch      a unified diff of every page and setting against the copy the run began with
  CHANGES.md         the engagement's numbers (the three, and the discoveries made and written up), the revisions (what
                     changed, why, from which records, what followed) and every update step
  README.md          what this directory is and how the next engagement can start from it

It is called when the engagement starts (so a run without the stream, or one cut off, still has its S800 saved) and
again by the stream after every version it lays over the live pages. Plain Python: no Hermit, no model.
"""
import argparse
import difflib
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_copy  # noqa: E402


def collect(live):
    """{path in the outcome: source}: the adapter's learnable files where this run's agent reads them."""
    return make_copy.pages(live)


def records_of(stream):
    """(the revisions, the updates) of the stream: what the learner deployed with what followed, and every step it
    made with its result and its time (evolver/streaming_rrsi.py writes both). ([], []) without a stream."""
    stream = Path(stream) if stream else None
    if not stream:
        return [], []
    try:
        revisions = json.loads((stream / "revisions.json").read_text())
    except (OSError, ValueError):
        revisions = []
    updates = []
    if (stream / "updates.jsonl").is_file():
        for line in (stream / "updates.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
                if row.get("result") != "ended":             # the stream's own ending is not an update
                    updates.append(row)
            except ValueError:
                continue
    return revisions, updates


def installs_of(stream):
    """Return `(installed_count, relaid_count, refused_count)` from `installed.jsonl` (`pipeline.install`, `stream.relay_laid`)
    and Hermit's `steps.jsonl` (`repaired`), counting versions actually installed over the live pages rather than raw proposals."""
    stream = Path(stream) if stream else None
    installed = relaid = refused = 0
    if not stream:
        return installed, relaid, refused
    if (stream / "installed.jsonl").is_file():
        for line in (stream / "installed.jsonl").read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            installed += bool(row.get("adapter") and row.get("files"))
            relaid += bool(row.get("relaid"))
    for steps in sorted((stream / "hermit").glob("*/steps.jsonl")) if (stream / "hermit").is_dir() else []:
        for line in steps.read_text().splitlines():
            try:
                refused += bool(json.loads(line).get("repaired"))
            except ValueError:
                continue
    return installed, relaid, refused


def numbers_of(explore):
    """Lines for CHANGES.md: the three numbers the harness is judged by and the discoveries (designs no card held that
    paid, made and written up), read from the design manager's memory (skills/serving-plan/loops.py). [] without one."""
    import os
    explore = Path(explore) if explore else Path(os.environ.get("TASK_WORKDIR", "/workspace")) / "explore"
    try:
        memory = json.loads((explore / "memory.json").read_text())
    except (OSError, ValueError):
        return []
    try:
        sys.path.insert(0, str(HERE.parent / "skills" / "serving-plan"))
        import loops
        m = loops.metrics(memory)
        d = m.get("discoveries") or {}
        found = ([f"Discoveries: {d.get('made', 0)} made, {d.get('written_up', 0)} written up"
                  + (f" ({', '.join(d['ids'])})" if d.get("ids") else "") + ". A written-up discovery is drafted into a reference "
                  "card after the engagement (tools/harvest_discoveries.py).", ""]
                 if os.environ.get("S800_DISCOVERIES", "1") != "0" else [])
        return ["## The engagement's numbers", "", loops.summary(m), ""] + found
    except Exception as e:  # noqa: BLE001  the numbers never cost the outcome
        return ["## The engagement's numbers", "", f"(not read: {type(e).__name__}: {e})", ""]


def save(live, out, start=None, stream=None, always_on=None, explore=None):
    out = Path(out)
    files = collect(live)
    tmp = out.with_name(out.name + ".new")
    if tmp.exists():
        shutil.rmtree(tmp)
    for rel, src in files.items():
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, tmp / rel)
    for name in make_copy.FIXED:                             # the adapter's fixed part, so the outcome is an adapter too
        src = make_copy.ADAPTER / name
        if name == "README.md":
            continue                                         # the outcome has a README of its own
        if src.is_dir():
            shutil.copytree(src, tmp / name, ignore=shutil.ignore_patterns("__pycache__", "baseline.json", "skill_lint.py", "codebook_page.py"))
        elif src.is_file():
            shutil.copy2(src, tmp / name)
    if always_on and Path(always_on).is_file():
        shutil.copy2(always_on, tmp / "always-on.md")
    diff, changed = [], []
    if start and Path(start).is_dir():
        for rel, src in files.items():
            old = Path(start) / rel
            if not old.is_file():
                continue                                    # a page the copy does not hold (a fixed role page): not the stream's
            a, b = old.read_text(errors="replace").splitlines(keepends=True), src.read_text(errors="replace").splitlines(keepends=True)
            if a != b:
                changed.append(rel)
                diff += list(difflib.unified_diff(a, b, f"start/{rel}", f"final/{rel}"))
        for rel in sorted(p.relative_to(start).as_posix() for p in Path(start).rglob("*.md")
                          if p.is_file() and not p.relative_to(start).parts[0].startswith(".")):
            if rel not in files and rel not in ("README.md",):
                changed.append(rel + " (removed)")
    (tmp / "changes.patch").write_text("".join(diff))
    revisions, updates = records_of(stream)
    cell = lambda text, n=300: " ".join(str(text or "").split())[:n].replace("|", "/")
    lines = ["# What changed in this engagement's S800 adapter", "",
             f"Saved {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}. "
             + (f"{len(changed)} of {len(files)} files differ from the copy the engagement began with "
                f"(`changes.patch`)." if start else "No starting copy was given: the files are as the run left them."), ""]
    lines += numbers_of(explore)
    if changed:
        lines += ["## Files", ""] + [f"- `{rel}`" for rel in changed] + [""]
    if revisions:
        lines += ["## Revisions", "",
                  "Each was reviewed and deployed unmeasured (`deployed_unvalidated`): nothing here shows it made the serving "
                  "result better. `read` is what the learner later saw the agent do with it.", "",
                  "| id | after | file | status | read | what changed | why (the records it rests on) |", "|---|---|---|---|---|---|---|"]
        for r in revisions:
            where = ", ".join(r.get("files") or [str(r.get("file"))])
            what = ("a reminder, page unchanged" if r.get("kind") == "reminder" else ("an example for this task, " if r.get("kind") == "extension" else "")
                    + "+" + str(r.get("words_added")) + " words")
            lines.append(f"| {r.get('id')} | {r.get('boundary')} | `{where}` ({what}) | {r.get('status')} | "
                         f"{r.get('outcome') or 'not read'} | {cell(r.get('summary'))} | {cell(r.get('failure'))} "
                         f"({', '.join(str(i) for i in (r.get('evidence_ids') or [])[:6])}) |")
        lines.append("")
    if updates:
        took = [u.get("timings", {}).get("total_s") or 0 for u in updates]
        installed, relaid, refused = installs_of(stream)
        deployed = installed if (Path(stream) / "installed.jsonl").is_file() else sum(1 for u in updates if u.get("result") == "deployed")
        lines += ["## Updates", "", f"{len(updates)} steps, {deployed} deployed (versions installed over the live pages), "
                  f"{refused} refused by the adapter's check, {relaid} laid back after a reinstall, "
                  f"{sum(1 for u in updates if u.get('result') == 'extended')} examples added, "
                  f"{sum(1 for u in updates if u.get('result') == 'reminded')} reminders, "
                  f"{sum(1 for u in updates if u.get('result') == 'rolled_back')} rolled back; the learner took {sum(took) / 60:.0f} min "
                  "in all, beside the agent.", "", "| step | boundary | opened by | result | min | reason |", "|---|---|---|---|---|---|"]
        for u in updates:
            lines.append(f"| {u.get('step')} | {u.get('boundary')} | {u.get('trigger')} | {u.get('result')} | "
                         f"{(u.get('timings', {}).get('total_s') or 0) / 60:.1f} | {cell(u.get('reason'), 240)} |")
        lines.append("")
    if not revisions and not updates:
        lines += ["No stream ran in this engagement (Hermit was off or not installed), or it has not reached an update: this is "
                  "the S800 adapter it was given.", ""]
    (tmp / "CHANGES.md").write_text("\n".join(lines))
    (tmp / "README.md").write_text(
        "# The S800 adapter this engagement ended with\n\n"
        "An engagement has two outcomes: the serving system in `/workspace`, and the S800 that built it. This is the\n"
        "second, as a Hermit adapter laid out like `agents/s800-ssd/adapter`: `ADAPTER.md` (the map the agent was given),\n"
        "`skills/` (the pages, the method's settings `skills/serving-plan/tunables.toml`, the harness's policy\n"
        "`skills/serving-plan/policy.toml` and the tools under `skills/learned-tools/`), `agents/` (the role\n"
        "pages) and `.hermit/` (the manifest, the check, the learner's guide), as the run left them. `CHANGES.md` says\n"
        "what the Hermit stream changed and why; `changes.patch` is the same as a diff against the copy the run began\n"
        "with; `always-on.md` is the always-on file the agent was given.\n\n"
        "The files are the ones this run's CLI read, so a placeholder S800 fills per CLI is already filled. To start\n"
        "another engagement from it, lay `skills/` and `agents/` over `agents/s800-ssd/learned/` (the layer S800 installs\n"
        "over its own pages), after an operator has read `changes.patch`: a page learned on one task carries to the\n"
        "next only where it states a mechanism, not this task's numbers.\n")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return len(files), len(changed), len(revisions)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start")
    ap.add_argument("--stream")
    ap.add_argument("--always-on")
    ap.add_argument("--explore")
    a = ap.parse_args()
    files, changed, steps = save(a.live, a.out, a.start, a.stream, a.always_on, a.explore)
    print(f"{a.out}: {files} files, {changed} changed since the start, {steps} revisions")


if __name__ == "__main__":
    sys.exit(main())
