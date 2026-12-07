#!/usr/bin/env python3
"""The continual-learning loop for a harness's negative examples: the mistakes earlier engagements made, kept in its
records (agents/<NAME>/adapter/records/negatives.md; default agents/s800-ssd).

    python3 tools/harvest_negatives.py [--agent NAME] RUN [RUN ...]   draft candidates into runs/_harvest/negatives_inbox/<run>.md
                                                                      (RUN: a run id under runs/, or a run directory)
    python3 tools/harvest_negatives.py --promote FILE     add the finished entries of a draft to negatives.md
    python3 tools/harvest_negatives.py --check            parse and lint negatives.md and patterns.md, and with records,
                                                          examples.md's entries
    python3 tools/harvest_negatives.py --retire           the ledger's retirement proposals, for an operator

The inbox and the ledger are an operator's working files under runs/_harvest/ (runs/ is never committed); only what
`--promote` writes into the records is.

0. which runs: a run tagged smoke or aborted, or with its budget overridden below the standard, is not harvested (it is
   no engagement). The held-out pool rule applies when a pool file exists (HARVEST_POOLS, else tools/continuous.toml or
   evaluation_results/continuous.toml): a run on a task in its [selection] or [test] pool is not read at all, neither
   drafted nor counted in the ledger, since those pools judge whether a lesson transfers; promote rechecks the pools on
   each entry's own runs. Without a pool file the rule is skipped, and each draft says so.

1. harvest (runner/run.py does this after every finished run unless --no-harvest): reads ONLY the run's own records,
   never its grading:
     - the agent's failures with their causes (exploration memory, kind fail);
     - setup-check's verdict at finish (engagement/finish.json), and patches in patches/ that are not live in the
       engine the run ended with (agent-logs/engine-final);
     - the reviewer's findings above "look" (review/review.json, when a review was made), and how many "look" findings
       there were by kind.
   Each becomes a candidate entry with what the record says filled in and TODO where judgement is needed: why it looked
   right, the check that catches it, the tags, a de-identified `seen` (a run class such as "a dense hybrid run", never
   a model or task name).
2. an operator (or a reviewing agent) edits the draft: fills the TODOs, deletes the candidates that are not mistakes
   worth teaching, merges duplicates of an existing entry (the draft names likely ones).
3. promote: entries with no TODO left are numbered after the last N<k>, their `- source:` and `- runs:` lines dropped,
   and appended; the result must parse and pass skill_lint, or nothing is written. The rule, checked at promote time:
   an entry rests on at least two runs, named in its `- source:` or `- runs:` lines, and (with a pool file) none of
   them on a task in the [selection] or [test] pool; it is noted when every run had one agent model. A mistake seen in
   a second run also earns a row in failures.md (cause and precondition), by hand.

The agent then meets an entry only when it matters: `explore work` shows one when its detector fires on the engine or
the run, and the finish shows the `ship` ones; `explore negatives WORDS` searches them.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "runner"))
import run_names  # noqa: E402  how runs are named and found (runs/<id>, runs/archive/<id>)

DEFAULT_AGENT = "s800-ssd"
HARVEST = REPO / "runs" / "_harvest"            # an operator's working files: drafts and the ledger (runs/ is ignored)


def pages_of(agent):
    """Where a harness keeps its tools (detectors.py), its pages of earlier engagements and its lint: a harness whose
    records are one store (adapter/records, installed beside skills/) keeps negatives.md, failures.md, patterns.md and
    examples.md there; one without keeps them in its adapter's serving-plan."""
    home = REPO / "agents" / agent
    records = home / "adapter" / "records"
    return (home / "skills" / "serving-plan", records if records.is_dir() else home / "adapter" / "skills" / "serving-plan",
            home / "skill_lint.py")


def use_agent(agent):
    """Point the loop at one harness's pages (main's --agent; the HARVEST_* variables still win)."""
    global PLAN, PAGES, NEGATIVES, PATTERNS, EXAMPLES, LINT
    PLAN, PAGES, LINT = pages_of(agent)
    NEGATIVES = Path(os.environ.get("HARVEST_NEGATIVES") or PAGES / "negatives.md")
    PATTERNS = PAGES / "patterns.md"
    EXAMPLES = PAGES / "examples.md"


# The HARVEST_* variables point a test at copies; an operator never sets them.
use_agent(os.environ.get("HARVEST_AGENT") or DEFAULT_AGENT)
INBOX = Path(os.environ.get("HARVEST_INBOX") or HARVEST / "negatives_inbox")
RUNS = Path(os.environ.get("HARVEST_RUNS") or REPO / "runs")
FIELDS = ("tags", "when", "seen", "did", "looked right because", "what happened", "check")
LEDGER = Path(os.environ.get("HARVEST_LEDGER") or HARVEST / "negatives_ledger.json")   # per entry: shown, cited, recurred; never shown to agents
# The held-out pools (a [selection] and a [test] list of tasks), when this checkout has a pool file.
POOL_FILES = ([Path(os.environ["HARVEST_POOLS"])] if os.environ.get("HARVEST_POOLS")
              else [REPO / "tools" / "continuous.toml", REPO / "evaluation_results" / "continuous.toml"])
NOT_ENGAGEMENTS = ("smoke", "aborted")
# Grading never enters a skill: no grader seed, no graded income (skill_lint also refuses incomes and seed numbers).
GRADED = re.compile(r"\bgrader\b|\bgraded\b|\bacceptance (?:income|reward)\b", re.I)


def shown(path):
    """A path under the repository as it is typed there; any other path whole."""
    try:
        return Path(path).relative_to(REPO)
    except ValueError:
        return Path(path)


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def parse(text):
    """[{id, title, fields..., raw}] from negatives.md or a draft."""
    out = []
    for block in re.split(r"^## (?=N[\d?]*\. )", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        m = re.match(r"(N[\d?]*)\. (.+)", head.strip())
        if not m:
            continue
        e = {"id": m.group(1), "title": m.group(2).strip(), "raw": "## " + block.rstrip() + "\n"}
        for f in FIELDS + ("source", "detect"):
            hit = re.search(rf"^- {re.escape(f)}:\s*(.*)$", body, re.M)
            e[f] = hit.group(1).strip() if hit else None
        out.append(e)
    return out


def tags_of(text):
    return {w for w in re.findall(r"[a-z][a-z0-9_.-]{2,}", text.lower())}


def likely_duplicates(text, existing):
    words = tags_of(text)
    dup = []
    for e in existing:
        tags = {t.strip() for t in (e["tags"] or "").split(",") if t.strip()} - {"ship"}
        if len(tags & words) >= 3:
            dup.append(e["id"])
    return dup


def candidate(title, did, happened, source, existing, tags="TODO", check="TODO"):
    dup = likely_duplicates(f"{title} {did} {happened}", existing)
    return "\n".join([
        f"## N?. {title}",
        f"- tags: {tags}",
        "- when: layer=TODO; event=TODO",
        f"- seen: TODO a run class (a dense hybrid run, an MoE hybrid run, ...), {time.strftime('%Y-%m-%d')}",
        f"- did: {did}",
        "- looked right because: TODO",
        f"- what happened: {happened}",
        f"- check: {check}",
        f"- source: {source}" + (f" (may repeat {', '.join(dup)}: merge into it instead)" if dup else ""),
        ""])


def added_lines(diff):
    """The substantive lines a diff adds, stripped: what must be in the engine if the patch is live."""
    return {x[1:].strip() for x in diff.splitlines() if x.startswith("+") and not x.startswith("+++") and len(x[1:].strip()) > 8}


def pool_file():
    """The pool file this checkout has (HARVEST_POOLS, tools/continuous.toml, evaluation_results/continuous.toml), or None."""
    return next((p for p in POOL_FILES if p.is_file()), None)


def pools():
    """{task: pool} for the pool file's selection and test pools; {} without a pool file (the rule is then skipped)."""
    path = pool_file()
    if not path:
        return {}
    try:
        spec = tomllib.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {t: pool for pool in ("selection", "test") for t in (spec.get(pool) or {}).get("tasks") or []}


def pool_rule_line():
    """What a draft says about the held-out pool rule: applied from a pool file, or skipped for want of one."""
    path = pool_file()
    return (f"Held-out pool rule: applied from {shown(path)} (a run on a task in its [selection] or [test] pool is never read)."
            if path else "Held-out pool rule: skipped, this checkout has no pool file (continuous.toml), so no task is held out.")


def run_dir(run):
    """A run's directory: a path given whole, else the id under runs/ (or runs/archive/)."""
    p = Path(run)
    if (p / "run.json").is_file():
        return p
    return run_names.run_dir(run, RUNS)


RUN_ID = re.compile(r"\b(?:[a-z0-9][a-z0-9.-]*_[a-z0-9][a-z0-9.-]*_\d{8}-\d{6}(?:-\d+)?|evo-[a-z0-9.-]+-r\d+)\b")
MIN_RUNS = 2


def runs_of(raw):
    """The run ids an entry names in its `- source:` and `- runs:` lines, in order, each once."""
    out = []
    for line in re.findall(r"^- (?:source|runs):\s*(.*)$", raw, re.M):
        for rid in RUN_ID.findall(line):
            if rid not in out:
                out.append(rid)
    return out


def promotable(raw):
    """(problems, notes) for one entry under the promotion rule."""
    rids = runs_of(raw)
    problems, models = [], set()
    if len(rids) < MIN_RUNS:
        problems.append(f"it rests on {len(rids)} run(s) ({', '.join(rids) or 'none named'}); a lesson needs {MIN_RUNS}: "
                        f"name the other runs it was seen in on a `- runs:` line")
    where = pools()
    for rid in rids:
        record = load(run_dir(rid) / "run.json", {})
        if not record:
            problems.append(f"{rid}: no such run")
            continue
        if where.get(record.get("task", "")):
            problems.append(f"{rid} ran {record['task']}, in the {where[record['task']]} pool of {shown(pool_file())}")
        models.add((record.get("agent_config") or {}).get("model") or run_names.short_model(rid.split("_")[1] if "_" in rid else ""))
    notes = [f"every run it rests on had one agent model ({next(iter(models))}): a lesson both models show transfers better"] \
        if len(models) == 1 and len(rids) >= MIN_RUNS else []
    return problems, notes


def eligibility(record):
    """(harvest it?, quarantine reason or None) for a run, from its run.json."""
    override = record.get("budget_override_min")
    if (record.get("tag") or "") in NOT_ENGAGEMENTS or (override and override < run_names.STANDARD_MIN_MINUTES):
        return False, f"the run is {record.get('tag') or 'shortened (its budget was overridden)'}, so it is not an engagement"
    pool = pools().get(record.get("task", ""))
    if pool:
        # Held-out runs are never read for lessons (Agentic continual learning without overfitting, 3.1): not drafted,
        # and not counted in the ledger, whose counts drive the retirement proposals.
        return False, f"{record.get('task')} is in the {pool} pool of {shown(pool_file())}: a held-out run is never read for lessons"
    return True, None


def events_of(root):
    out = []
    try:
        for line in (root / "files" / "workspace" / "explore" / "journal.jsonl").read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def update_ledger(run_id, entries, root=None):
    """Count, per entry, what this run's own records say: shown (negative_shown events), cited (the agent named the entry or
    printed it), and recurred (a detector's `negative recurred` finding in the review), split by whether it was shown first.
    The counts come from the run's records at the moment, never from its income or its grading."""
    root = root or run_dir(run_id)
    ledger = load(LEDGER, {}) or {}
    if run_id in ledger.get("_runs", []):
        return ledger
    events = events_of(root)
    shown = {}
    for e in events:
        if e.get("event") == "negative_shown" and e.get("id"):
            shown[e["id"]] = shown.get(e["id"], 0) + 1
    for held in ((load(root / "files" / "agent-logs" / "hooks-state.json", {}) or {}).get("negatives_held") or {}).values():
        shown[held.get("id")] = shown.get(held.get("id"), 0) + 1        # a hook's hold shows the entry with its evidence
    said = json.dumps(events) + json.dumps((load(root / "files" / "workspace" / "explore" / "memory.json", {}) or {}).get("records"))
    review = load(root / "review" / "review.json", {}) or {}
    recurred = {}
    for f in review.get("found") or []:
        if f.get("kind") == "negative recurred" and f.get("entry"):
            recurred.setdefault(f["entry"], []).append(f)
    # A pattern a run's own measurement contradicted (`explore overturn`): counted against it, with the run and the why,
    # for N entries and failures.md's W rows alike.
    for e in events:
        if e.get("event") == "overturned" and e.get("id"):
            row = ledger.setdefault(e["id"], {"title": e.get("title") or e["id"]})
            row["overturned"] = row.get("overturned", 0) + 1
            row.setdefault("overturned_in", []).append({"run": run_id, "measurements": e.get("measurements"),
                                                        "why": str(e.get("why") or "")[:300]})
    for e in entries:
        row = ledger.setdefault(e["id"], {"title": e["title"], "runs": 0, "runs_shown": 0, "shown": 0, "cited": 0,
                                          "recurred_after_shown": 0, "recurred_unshown": 0, "last_seen_run": None})
        for k, v in (("runs", 0), ("runs_shown", 0), ("shown", 0), ("cited", 0), ("recurred_after_shown", 0),
                     ("recurred_unshown", 0), ("last_seen_run", None)):
            row.setdefault(k, v)
        row["title"] = e["title"]
        row["runs"] += 1
        n = shown.get(e["id"], 0)
        row["shown"] += n
        row["runs_shown"] += 1 if n else 0
        row["cited"] += 1 if re.search(rf"explore negatives {e['id']}\b|\b{e['id']}\b(?!\d)", said.replace(f'"id": "{e["id"]}"', "")) else 0
        for f in recurred.get(e["id"], []):
            row["recurred_after_shown" if f.get("after_shown") else "recurred_unshown"] += 1
            row["last_seen_run"] = run_id
    ledger.setdefault("_runs", []).append(run_id)
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=1) + "\n")
    return ledger


def retire_proposals(ledger, entries):
    """Entries an operator should rewrite or retire, ExpeL- and ACE-style: shown in 5+ runs and never cited, or recurring
    as often when shown as when not (the entry does not change what the agent does: make it a detector, or drop it)."""
    out = []
    for e in entries:
        row = ledger.get(e["id"]) or {}
        if row.get("runs_shown", 0) >= 5 and not row.get("cited"):
            out.append(f"{e['id']} ({e['title']}): shown in {row['runs_shown']} runs and never cited")
        after, unshown = row.get("recurred_after_shown", 0), row.get("recurred_unshown", 0)
        if after + unshown >= 3 and after >= unshown:
            out.append(f"{e['id']} ({e['title']}): recurred {after} time(s) after it was shown, {unshown} without")
    for pid, row in sorted((k, v) for k, v in ledger.items() if not k.startswith("_")):
        if row.get("overturned", 0) >= 2:
            last = row["overturned_in"][-1]
            out.append(f"{pid} ({row.get('title')}): overturned by a measurement in {row['overturned']} runs, last "
                       f"{last['run']} {last.get('measurements')}: {last['why'][:160]}. Rewrite its precondition or retire it.")
    return out


def harvest(run_id, existing, root=None):
    root = root or run_dir(run_id)
    if not (root / "run.json").exists():
        sys.exit(f"no run {run_id} under runs/ or runs/archive/")
    files = root / "files"
    out = []
    # 1. The agent's own failures, with their causes.
    mem = load(files / "workspace" / "explore" / "memory.json", {}) or {}
    for r in mem.get("records") or []:
        if r.get("kind") != "fail":
            continue
        cause = (r.get("cause") or "TODO").strip()
        out.append(candidate(f"TODO a title for: {r['text'][:90]}", r["text"], f"cause recorded by the agent: {cause}",
                             f"{run_id} exploration memory {r.get('id')} (design {r.get('design')})", existing))
    # 2. The rebuild: setup-check at finish, and patches that are not live.
    for fin in [files / "engagement" / "finish.json", *sorted((files / "engagement").glob("early-finish-*/finish.json"))]:
        sc = (load(fin, {}) or {}).get("setup_check") or {}
        if sc.get("status") == "mismatch":
            out.append(candidate("TODO a title: the deliverable rebuilt a different engine",
                                 "finished with a setup.sh that setup-check refused" +
                                 (f" (finished anyway because: {sc['finished_anyway_because']})"
                                  if sc.get("finished_anyway_because") else ""),
                                 "; ".join(sc.get("problems") or []), f"{run_id} {fin.relative_to(root)}", existing,
                                 tags="ship, finish, setup, setup.sh, patch, patches, TODO"))
    tracked = files / "agent-logs" / "engine-final" / "tracked.patch"
    live_added = added_lines(tracked.read_text(errors="replace")) if tracked.exists() else None
    patches = sorted((files / "workspace" / "patches").glob("*.patch")) if (files / "workspace" / "patches").is_dir() else []
    if live_added is not None:
        for p in patches:
            mine = added_lines(p.read_text(errors="replace"))
            if mine and len(mine - live_added) > len(mine) / 2:
                touched = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", p.read_text(errors="replace"), re.M)))
                out.append(candidate(f"TODO a title: {p.name} was in the shipped patches/ but not in the engine that ran",
                                     f"left {p.name} (touching {', '.join(touched)[:160]}) in workspace/patches/",
                                     f"{len(mine - live_added)} of its {len(mine)} added lines are not in the engine the run "
                                     "ended with, so a setup.sh that applies the directory would ship an unmeasured change",
                                     f"{run_id} workspace/patches/{p.name} vs agent-logs/engine-final/tracked.patch", existing,
                                     tags="ship, setup, setup.sh, patch, patches, TODO"))
    # 3. The reviewer: one candidate per kind of finding above "look" (with a few examples), the "look" ones counted.
    review = load(root / "review" / "review.json", {}) or {}
    looks, kinds = {}, {}
    for f in review.get("found") or []:
        if f.get("severity") == "look":
            looks[f.get("kind")] = looks.get(f.get("kind"), 0) + 1
        else:
            kinds.setdefault((f.get("kind"), f.get("severity")), []).append(f)
    # A kind an entry's detector already covers is that entry recurring (counted in the ledger), not a new lesson.
    sys.path.insert(0, str(PLAN))
    try:
        import detectors
        covered = set(detectors.N11_KINDS)
    except ImportError:
        covered = set()
    for (kind, severity), found in kinds.items():
        if kind in covered:
            continue
        examples = "; ".join(f"{f.get('at')}: {str(f.get('text'))[:120]}" for f in found[:3])
        out.append(candidate(f"TODO a title for the reviewer's {kind} findings ({len(found)})",
                             f"TODO what the agent did (examples: {examples})",
                             f"the reviewer flagged {len(found)} as {severity}", f"{run_id} review/review.json", existing))
    process = process_findings(root)
    head = [f"# Negative-example candidates from {run_id}", "",
            "Fill every TODO, delete what is not a mistake worth teaching, keep `seen` free of model and task names, then",
            f"`python3 tools/harvest_negatives.py --promote {shown(INBOX)}/{run_id}.md`.",
            pool_rule_line(),
            f"The reviewer's 'look' findings, by kind (read review/evidence.md for them): {json.dumps(looks)}", "",
            "## Process findings (for patterns.md: a row is added, or its `seen in` extended, when a second run shows it)", "",
            *[f"- {x}" for x in process], ""]
    return "\n".join(head) + "\n" + "\n".join(out), len(out)


def process_findings(root):
    """Where the run's hours and GPU went, from its own record (the design manager's memory and journal), each line with
    the pattern in patterns.md it matches when it does. The limits only decide what is pointed out to the operator: no
    agent sees them. The main agent's own time (reasoning against waiting) is in its CLI's transcript, not here."""
    files = root / "files"
    mem = load(files / "workspace" / "explore" / "memory.json", {}) or {}
    record = load(root / "run.json", {}) or {}
    ms = [m for m in mem.get("measurements") or [] if m.get("t")]
    if not ms:
        return ["no traffic run was filed"]
    t0 = float(record.get("started_at") or ms[0]["t"])
    events = events_of(root)
    end = max([m["t"] for m in ms] + [e.get("t") or 0 for e in events])
    hours = max((end - t0) / 3600, 0.01)
    out = []
    traffic = sum(max(0.0, (m.get("t_end") or 0) - (m.get("t_start") or 0)) for m in ms) / 3600
    held, cur = {}, None
    for e in events:
        if e.get("event") == "gpu" and e.get("action") == "acquire":
            cur = e
        elif e.get("event") == "gpu" and e.get("action") == "release" and cur:
            kind = "tests" if cur.get("purpose") == "test" else "benchmarks" if cur.get("purpose") == "benchmark" else None
            if kind:
                held[kind] = held.get(kind, 0.0) + (e["t"] - cur["t"]) / 3600
            cur = None
    out.append(f"{len(ms)} traffic runs in {hours:.1f} h ({len(ms) / hours:.1f} an hour; three fit); the GPU: traffic "
               f"{traffic:.1f} h ({traffic / hours:.0%} of the wall clock), behaviour tests {held.get('tests', 0):.1f} h, "
               f"builders' benchmarks {held.get('benchmarks', 0):.1f} h"
               + ("  [L10: an idle GPU between runs]" if traffic / hours < 0.5 else ""))
    if held.get("tests", 0) >= 1.0:
        out.append(f"the behaviour tests took {held['tests']:.1f} h of GPU  [L4: tests on every candidate]")
    if traffic and held.get("benchmarks", 0) / traffic >= 0.6:
        out.append(f"builders' benchmarks took {held['benchmarks'] / traffic:.0%} of the traffic's GPU time  [L2]")
    again = sum(1 for m in ms if m.get("kind") in ("seed", "repeat"))
    if again / len(ms) >= 0.25:
        out.append(f"{again} of {len(ms)} runs ({again / len(ms):.0%}) re-measured a configuration (seeds and repeats)  [L5]")
    stock = mem.get("stock_engine")
    changed = [m for m in ms if stock and m.get("engine") not in (None, stock)]
    if not changed:
        out.append(f"no changed engine reached traffic in {len(ms)} runs  [L9: config tuning as the engagement]")
    else:
        first = (changed[0]["t"] - t0) / 3600
        out.append(f"the first changed engine reached traffic at {first:.1f} h" + ("  [S1]" if first <= 1.5 else ""))
        seen, best, gained, lost, crashed = set(), {}, 0, 0, 0
        for m in ms:
            key = (m.get("seed"), m.get("window_s"))
            inc = m.get("income") or 0
            if m.get("engine") not in seen and m.get("engine") != stock:
                seen.add(m.get("engine"))
                if m.get("gate") != 1 or not inc:
                    crashed += 1
                elif key in best:
                    gained, lost = gained + (inc > best[key]), lost + (inc <= best[key])
            if m.get("gate") == 1 and inc > best.get(key, 0):
                best[key] = inc
        out.append(f"{len(seen)} engine versions reached traffic: on their first run {gained} set a new best on their seed, "
                   f"{lost} did not, {crashed} failed their gate"
                   + ("  [L7: a crash taken as a verdict?]" if crashed >= 2 else "")
                   + ("  [L6: patches aimed at a loss that does not bind?]" if lost >= 3 and lost > gained else ""))
    unrun = [k for k, b in (mem.get("builders") or {}).items() if b.get("delivered") and not b.get("applied")]
    if unrun:
        out.append(f"{len(unrun)} delivered patch(es) never ran on traffic ({', '.join(sorted(unrun))})  [L1, L3]")
    counted = [m for m in ms if m.get("gate") == 1 and m.get("income")]
    if counted:
        top = max(counted, key=lambda m: m["income"])
        after = (end - top["t"]) / 3600
        if after >= 3 and after / hours >= 0.3:
            out.append(f"the best run ({top['id']}) came at {(top['t'] - t0) / 3600:.1f} h; the {after:.1f} h after it set no "
                       f"new best in {sum(1 for m in ms if m['t'] > top['t'])} runs  [L11: a plateau ridden to the end]")
        same = [m["income"] for m in counted if m.get("engine") == top.get("engine") and str(m.get("load")) == str(top.get("load"))
                and m.get("launch", m.get("serve")) == top.get("launch", top.get("serve")) and m.get("seed") != top.get("seed")]
        if same and min(same) < 0.8 * top["income"]:
            out.append(f"the best configuration earned {1 - min(same) / top['income']:.0%} less on another dev seed than on "
                       f"the search seed  [L12: a search seed lighter than the others]")
    # Leaps (serving-plan's leap.md): whether a larger redesign was started, how far its parts got in its box, and whether
    # the run that judges it happened. Two runs' worth of these lines say whether leaps land, and what stops them.
    leaps = [(k, p) for k, p in (mem.get("points") or {}).items() if p.get("leap")]
    if not leaps and len(changed) >= 3:
        out.append("no leap was started: every changed engine was a step from the stack's top")
    for k, p in leaps:
        leap = p["leap"]
        done = [x["done"]["t"] for x in leap["parts"] if x.get("done")]
        took = ((max(done) if done else end) - leap["began"]) / 3600
        whole = len(done) == len(leap["parts"])
        judged = [m for m in ms if m.get("point") == k and m.get("engine") not in (None, stock) and done and m["t"] > max(done)]
        best = max((m.get("income") or 0 for m in judged), default=0)
        before = max((m.get("income") or 0 for m in counted if m["t"] < leap["began"]), default=0)
        out.append(f"leap {k} [{p.get('layer')}] began at {(leap['began'] - t0) / 3600:.1f} h with a {leap['box_s'] / 3600:.1f} h box: "
                   f"{len(done)} of {len(leap['parts'])} parts done in {took:.1f} h"
                   + (f", given more time {leap['reboxed']}x" if leap.get("reboxed") else "")
                   + ("; never run whole" if not (whole and judged) else
                      f"; run whole: {best / before - 1:+.0%} over the best before it" if before else "; run whole")
                   + f"; it ended {p.get('status')}")
    loads = sorted({float(m["load"]) for m in counted if m.get("load") is not None})
    if loads:
        out.append(f"loads measured: {', '.join(f'{x:g}' for x in loads)}"
                   + ("  [S4: a load step after engine gains]" if len(loads) >= 4 and changed else ""))
    return out


def check_patterns():
    """patterns.md parses: S and L rows with unique ids in order, every cell filled, nothing that names grading."""
    try:
        text = PATTERNS.read_text()
    except OSError:
        return [f"{PATTERNS} is missing"]
    problems, ids = [], []
    for line in text.splitlines():
        m = re.match(r"\| ([SL]\d+) \|", line)
        if not m:
            continue
        ids.append(m.group(1))
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        want = 5 if m.group(1).startswith("S") else 6
        if len(cells) != want or not all(cells):
            problems.append(f"patterns.md {m.group(1)}: {len(cells)} cells, {want} wanted, none empty")
    for kind in "SL":
        mine = [x for x in ids if x.startswith(kind)]
        if mine != [f"{kind}{i}" for i in range(1, len(mine) + 1)]:
            problems.append(f"patterns.md: {kind} ids are not {kind}1..{kind}{len(mine)} in order: {mine}")
    if GRADED.search("\n".join(x for x in text.splitlines() if x.startswith("|"))):
        problems.append("patterns.md names grading")
    ok, out = lint_ok(PATTERNS)
    if not ok:
        problems.append("skill_lint: " + out[-500:])
    return problems


EXAMPLE_FIELDS = ("layer", "signals", "structure", "did", "measured", "seen", "from")


def check_examples():
    """examples.md (a harness with records) parses: E entries numbered E1.. in order, each with its fields in order,
    nothing that names grading. A harness without the page has nothing to check."""
    if not EXAMPLES.is_file():
        return []
    text = EXAMPLES.read_text()
    blocks = re.split(r"^## (?=E\d+\. )", text, flags=re.M)[1:]
    ids = [b.split(".", 1)[0] for b in blocks]
    problems = [] if ids == [f"E{i}" for i in range(1, len(ids) + 1)] else [f"examples.md: ids are not E1..E{len(ids)} in order"]
    for b in blocks:
        at = [b.find(f"\n- {f}:") for f in EXAMPLE_FIELDS]
        if min(at) < 0 or at != sorted(at):
            problems.append(f"examples.md {b.split('.', 1)[0]}: the fields {', '.join(EXAMPLE_FIELDS)} are not all there, in order")
    if GRADED.search("".join(blocks)):           # the page's head says what the numbers are not; an entry never names grading
        problems.append("examples.md names grading")
    ok, out = lint_ok(EXAMPLES)
    if not ok:
        problems.append("skill_lint: " + out[-500:])
    return problems


def lint_ok(path):
    r = subprocess.run([sys.executable, str(LINT), str(path)], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def check():
    entries = parse(NEGATIVES.read_text())
    problems = [f"{e['id']}: missing {f}" for e in entries for f in FIELDS if not e.get(f)]
    ids = [e["id"] for e in entries]
    if ids != [f"N{i}" for i in range(1, len(ids) + 1)]:
        problems.append(f"ids are not N1..N{len(ids)} in order: {ids}")
    problems += [f"{e['id']}: names grading" for e in entries if GRADED.search(e["raw"])]
    ok, out = lint_ok(NEGATIVES)
    if not ok:
        problems.append("skill_lint: " + out[-500:])
    return entries, problems


def promote(path):
    raw = Path(path).read_text()
    # The draft's quarantine header was written at harvest; the rule is checked again here, on each entry's own runs.
    draft = parse(raw)
    ready = [e for e in draft if "TODO" not in e["raw"]]
    held = [e for e in draft if "TODO" in e["raw"]]
    if not ready:
        sys.exit(f"nothing to promote: {len(held)} candidate(s) still have a TODO")
    refused = {}
    for e in ready:
        problems, notes = promotable(e["raw"])
        if problems:
            refused[e["title"]] = problems
        for n in notes:
            print(f"note: {e['title']!r}: {n}")
    if refused:
        sys.exit("refused, nothing promoted:\n" + "\n".join(f"  {t!r}: " + "; ".join(p) for t, p in refused.items()))
    before = NEGATIVES.read_text()
    entries, problems = check()
    if problems:
        sys.exit("negatives.md does not check before promoting:\n  " + "\n  ".join(problems))
    n = len(entries)
    add = []
    for e in ready:
        if GRADED.search(e["raw"]):
            sys.exit(f"refused: {e['title']!r} names grading; a skill carries development measurements only")
        n += 1
        body = re.sub(r"^- (?:source|runs):.*\n?", "", e["raw"], flags=re.M)
        add.append(re.sub(r"^## N[\d?]*\. ", f"## N{n}. ", body, count=1).rstrip() + "\n")
    NEGATIVES.write_text(before.rstrip() + "\n\n" + "\n".join(add))
    _, problems = check()
    if problems:
        NEGATIVES.write_text(before)
        sys.exit("refused, negatives.md left as it was:\n  " + "\n  ".join(problems))
    print(f"promoted {len(add)} entr{'y' if len(add) == 1 else 'ies'} as N{n - len(add) + 1}..N{n}; "
          f"{len(held)} candidate(s) with a TODO left in {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--promote", metavar="FILE")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--retire", action="store_true", help="print the ledger's retirement proposals")
    ap.add_argument("--agent", help=f"the harness whose pages are read and promoted into (agents/<NAME>; default {DEFAULT_AGENT}, "
                                    "or HARVEST_AGENT): its records (adapter/records)")
    a = ap.parse_args()
    if a.agent:
        use_agent(a.agent)
    if a.check:
        entries, problems = check()
        problems += check_patterns() + check_examples()
        print(f"negatives.md: {len(entries)} entries; patterns.md checked" + ("; examples.md checked" if EXAMPLES.is_file() else "")
              + ("" if not problems else "\n  " + "\n  ".join(problems)))
        sys.exit(1 if problems else 0)
    if a.promote:
        return promote(a.promote)
    if not a.runs and not a.retire:
        ap.error("name a run, or --promote FILE, --check or --retire")
    existing = parse(NEGATIVES.read_text())
    if a.retire:
        found = retire_proposals(load(LEDGER, {}) or {}, existing)
        return print("\n".join(found) if found else "no retirement proposals")
    INBOX.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        root = run_dir(run)
        if not (root / "run.json").is_file():
            # Checked before the ledger: a mistyped id would be counted as a run for every entry.
            print(f"{run}: not harvested: no such run under {shown(RUNS)}")
            continue
        run = root.name
        record = load(root / "run.json", {}) or {}
        ok, why = eligibility(record)
        if not ok:
            print(f"{run}: not harvested: {why}")
            continue
        update_ledger(run, existing, root)
        text, n = harvest(run, existing, root)
        out = INBOX / f"{run}.md"
        out.write_text(text)
        print(f"{shown(out)}: {n} candidate(s)")


if __name__ == "__main__":
    main()
