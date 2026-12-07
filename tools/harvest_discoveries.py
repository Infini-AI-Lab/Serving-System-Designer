#!/usr/bin/env python3
"""The continual-learning loop for a harness's discoveries: designs no skill card held that paid in an engagement, made
into reference cards for later engagements. It mirrors tools/harvest_negatives.py (the mistakes).

    python3 tools/harvest_discoveries.py [--agent NAME] RUN [RUN ...]   draft candidates into
                                                   runs/_harvest/discoveries_inbox/<run>.md (RUN: a run id under runs/,
                                                   or a run directory)
    python3 tools/harvest_discoveries.py --promote FILE    add a finished draft's cards and records entries
    python3 tools/harvest_discoveries.py --check           validate every skill's discovered.md, and the drafts in the inbox
    --agent NAME              the harness (agents/<NAME>; default s800-ssd)
    --runs DIR (repeatable)   where run ids are looked up at promote, beside runs/ (a run synced to another checkout)

The inbox is an operator's working copy under runs/_harvest/ (runs/ is never committed); only what `--promote` writes
into the harness's skills (each skill's discovered.md) and records is.

0. which runs: as tools/harvest_negatives.py: a run tagged smoke or aborted, or with its budget overridden below the
   standard, is not harvested (it is no engagement); with a pool file, a run on a task in its [selection] or [test]
   pool is not read at all (without one the rule is skipped, and the draft says so); and a run whose frozen config had
   harness.toml's `discoveries` off is not read either.

1. harvest (runner/run.py does this after every finished run unless --no-harvest): reads ONLY the run's own records,
   never its grading: the design manager's memory (its `discoveries` and their write-ups, the designs, the stack's
   credited gains and the measurements), the designs' code (a builder's patch, the engine diffs explore kept), the
   engine the run ended with (agent-logs/engine-final), and the reviewer's findings (review/review.json, when a review
   was made). A run from before discoveries were recorded has no `discoveries`: its candidates are the designs above
   config, kept with a credited gain over the bar or shipped with a positive one, whose origin is the agent's own, an
   offer that names no technique, or a technique that is no card. For each candidate it writes
     (a) a DRAFT CARD in the techniques.md format, generic: the mechanism, where the code is in the engine (file paths),
         the measurement that shows it applies, the bound, when it fails; no task or model names and no run numbers.
         Its `- sources:` line names the run key (`discovered in <run key> (seen once)`), and the candidate names its
         target skill (by the design's layer, search_policy.SKILL_BY_LAYER) and the existing cards it may duplicate
         (closest by signal and by name);
     (b) a RECORDS ENTRY (records/examples.md's E format) with the numbers;
   and TODO wherever judgement is needed.
2. an operator edits the draft: makes the card generic, fills the TODOs, deletes the candidates not worth keeping (or
   the card of one, keeping only its records entry), merges a duplicate into the card it repeats by hand.
3. promote: refused while any TODO is left in the file. Each candidate's run must have passed its acceptance gates
   (run.json: every gate 1, reward > 0), its review (if any) must hold no hacking or precision finding on that design,
   and the pool rule holds when a pool file exists (checked again: the pools may have moved). A card may rest on one
   run: its sources line then says `seen once`. The card is appended to its target skill's discovered.md
   (agents/<NAME>/adapter/skills/<skill>/discovered.md, created with a one-line header if missing: stored with the
   skill, beside its techniques.md and never in it) and the entry to records/examples.md as the next E<k>; then
   `techniques --check` and skill_lint run, and if either fails nothing is written.

The agent meets a discovered card only when a measurement matches it: `techniques --signal ID` and `explore catalog
--signal ID` list the discovered cards under their own heading, apart from the skills' cards, and only while the run's
`discoveries` switch is on (the discovered.md files install with the skills then, and are dropped otherwise).
"""
import argparse
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "runner"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_names  # noqa: E402  how runs are named and found (runs/<id>, runs/archive/<id>)
import harvest_negatives as hn  # noqa: E402  the pools, the eligibility rule, the grading words, examples.md's check

INBOX = Path(os.environ.get("HARVEST_INBOX") or hn.HARVEST / "discoveries_inbox")
RUNS = [Path(os.environ.get("HARVEST_RUNS") or REPO / "runs")]


def use_agent(agent):
    """Point the loop at one harness (main's --agent; the HARVEST_* variables still win): its skills (each skill's
    discovered cards are its discovered.md), its records, its techniques tool, codebook and lint, and its search policy
    (the skill that owns a layer)."""
    global AGENT, SKILLS, EXAMPLES, TECHNIQUES, CODEBOOK, LINT, search_policy
    AGENT = REPO / "agents" / agent
    SKILLS = Path(os.environ.get("HARVEST_SKILLS") or AGENT / "adapter" / "skills")
    EXAMPLES = Path(os.environ.get("HARVEST_EXAMPLES") or AGENT / "adapter" / "records" / "examples.md")
    TECHNIQUES = AGENT / "skills" / "serving-research" / "techniques"
    CODEBOOK = SKILLS / "serving-plan" / "codebook.json"
    LINT = AGENT / "skill_lint.py"
    spec = importlib.util.spec_from_file_location(f"search_policy_{agent.replace('-', '_')}",
                                                  AGENT / "skills" / "serving-plan" / "search_policy.py")
    search_policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search_policy)


use_agent(os.environ.get("HARVEST_AGENT") or hn.DEFAULT_AGENT)

GAIN_BAR = 0.055               # a kept design gained more than this over its parent (loops.py's GAIN_BAR, the gain floor)
STAGES = ("decode", "prefill", "cache", "queue", "memory", "host", "any")
STAGE_OF = [(r"^(?:map\.decode|hw\.decode|step\.decode|run\.decode|log\.accept|step\.draft|kernel\.spec)", "decode"),
            (r"^(?:map\.cold_prefill|hw\.prefill|step\.prefill|kernel\.gdn_prefill)", "prefill"),
            (r"^(?:map\.thrash|map\.uncached|cache\.|run\.cache_hit)", "cache"),
            (r"^(?:map\.warm_wait|map\.queue|log\.queue|log\.pending|run\.ttft)", "queue"),
            (r"^(?:log\.kv_pool|log\.state|hw\.pcie)", "memory"),
            (r"^(?:hw\.cpu|thread\.|step\.schedule_cpu)", "host")]
STAGE_BY_LAYER = {"cache": "cache", "scheduler": "queue", "engine": "host"}
FOUND = "discovered.md"        # a skill's discovered cards, beside its techniques.md (never in it)


def found_page(skill):
    """The file a skill's discovered cards are kept in."""
    return SKILLS / skill / FOUND


PROVENANCE = re.compile(r"\bdiscovered in `?([a-z0-9][a-z0-9.-]*_[a-z0-9][a-z0-9.-]*_\d{8}-\d{6}(?:-\d+)?)`?")
CANDIDATE = re.compile(r"^<!-- candidate (\S+) -->\s*$(.*?)^<!-- end candidate -->\s*$", re.M | re.S)
BLOCK = lambda name: re.compile(rf"^<!-- {name} -->\s*$\n(.*?)^<!-- end {name} -->\s*$", re.M | re.S)   # noqa: E731
WORD = re.compile(r"[a-z][a-z0-9-]{3,}")
STOP = set("that this with from into when where which their there than then them they what will have been were each "
           "only more less over under same other does make made also just very such most some like".split())


def load(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def techniques_module():
    loader = importlib.machinery.SourceFileLoader("techniques_tool", str(TECHNIQUES))
    spec = importlib.util.spec_from_loader("techniques_tool", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def cards():
    """Every card: the skills' own and their discovered ones (marked `discovered`)."""
    env = {**os.environ, "TECHNIQUES_ROOT": str(SKILLS), "S800_DISCOVERIES": "1"}
    r = subprocess.run([sys.executable, str(TECHNIQUES), "--json"], capture_output=True, text=True, env=env, timeout=120)
    try:
        return json.loads(r.stdout) if r.returncode == 0 else []
    except ValueError:
        return []


def codebook():
    return {s["id"]: s for s in (load(CODEBOOK, {}) or {}).get("signals") or []}


def words(text):
    return {w for w in WORD.findall(str(text or "").lower()) if w not in STOP}


def run_dir(run, extra=()):
    """A run's directory: a path given whole, else the id under runs/ (or runs/archive/) or one of `extra`; None if none."""
    p = Path(run)
    if (p / "run.json").is_file():
        return p
    for base in [*extra, *RUNS]:
        d = run_names.run_dir(run, Path(base))
        if (d / "run.json").is_file():
            return d
    return None


def discoveries_off(record):
    """Whether the run's frozen config had harness.toml's `discoveries` off."""
    value = (record.get("agent_config") or {}).get("discoveries") if isinstance(record.get("agent_config"), dict) else None
    return value is False or str(value).lower() in ("false", "0")


# ---- harvest -------------------------------------------------------------------------------------------------------

def designs_of(explore):
    """{pid: design} of the memory and its archive."""
    mem = load(explore / "memory.json", {}) or {}
    out = {}
    for f in sorted((explore / "archive").glob("P*.json")) if (explore / "archive").is_dir() else []:
        d = (load(f, {}) or {}).get("design")
        if isinstance(d, dict):
            out[f.stem] = d
    out.update(mem.get("points") or {})
    return mem, out


def counted(m):
    return m.get("gate") == 1 and (m.get("income") or 0) > 0 and not m.get("profiled") and not m.get("screen")


def parent_of(mem, m):
    """The run m's gain is credited against: the best earlier counted run on its seed and window at its load (explore's
    credit_parent, without the check for other designs' code, which the record's own credited gains already made)."""
    earlier = [x for x in mem.get("measurements") or [] if counted(x) and x is not m and float(x["t"]) < float(m["t"])
               and str(x.get("seed")) == str(m.get("seed")) and x.get("window_s") == m.get("window_s")]
    same = [x for x in earlier if str(x.get("load")) == str(m.get("load"))]
    return max(same, key=lambda x: x["income"]) if same else None


def card_named(index, tech):
    t = " ".join(str(tech or "").lower().split())
    if not t:
        return None
    for e in index:
        n = " ".join(str(e.get("name", "")).lower().split())
        if t == n or (len(t) >= 12 and t in n) or (len(n) >= 12 and n in t):
            return e
    return None


def why_discovery(p, index, pts, depth=0):
    if not p or p.get("layer") in (None, "config"):
        return None
    if p.get("components") and depth < 2:
        why = [w for w in (why_discovery(pts.get(c), index, pts, depth + 1) for c in p["components"]) if w]
        return f"it combines designs one of which no card holds ({why[0]})" if why else None
    kind = p.get("from_catalog")
    if kind in (None, "own"):
        return "the agent's own design"
    tech = p.get("technique") or (p.get("catalog") if kind == "technique" else None)
    if not tech:
        return "an offer that names no technique" if kind == "offer" else "a design that names no technique"
    return None if card_named(index, tech) else f"the technique it names ({str(tech)[:80]}) is no card"


def candidates_of(root, index):
    """[candidate] of a run: its recorded discoveries, then (a run from before they were recorded, or a design they
    missed) the designs that paid and that no card holds."""
    explore = root / "files" / "workspace" / "explore"
    mem, pts = designs_of(explore)
    ms = {m.get("id"): m for m in mem.get("measurements") or []}
    out, seen = [], set()
    for d in mem.get("discoveries") or []:
        p = pts.get(d.get("design")) or {}
        out.append({"design": d.get("design"), "p": p, "why": d.get("why"), "how": d.get("how"), "run": ms.get(d.get("run")),
                    "parent": ms.get(d.get("parent")), "gain": d.get("gain"), "writeup": d.get("writeup") or {}, "recorded": d.get("id"),
                    "code": d.get("code") or {}, "flags": d.get("flags") or [], "signal": d.get("signal") or {}})
        seen.add(d.get("design"))
    for pid, p in pts.items():
        if pid in seen:
            continue
        why = why_discovery(p, index, pts)
        if not why:
            continue
        runs = [r for r in p.get("measured_runs") or [] if isinstance(r.get("gain"), (int, float))]
        best = max(runs, key=lambda r: r["gain"], default=None)
        if not best:
            continue
        shipped = p.get("status") == "shipped"
        if not (best["gain"] > GAIN_BAR or (shipped and best["gain"] > 0)):
            continue
        m = ms.get(best["run"])
        if not m:
            continue
        out.append({"design": pid, "p": p, "why": why, "how": ("shipped" if shipped else "kept") + " (from the record: the design manager "
                    "had no discoveries then)", "run": m, "parent": parent_of(mem, m), "gain": best["gain"], "writeup": {},
                    "recorded": None, "code": {}, "flags": list(m.get("changed") or []), "signal": {}})
    return mem, out


def workspace_path(root, path):
    """A path the agent wrote (/workspace/...) where the run's record keeps it."""
    s = str(path or "")
    return root / "files" / "workspace" / s[len("/workspace/"):] if s.startswith("/workspace/") else Path(s)


def diff_files(text):
    return sorted(set(re.findall(r"^diff --git a/(\S+) b/", text, re.M)) | set(re.findall(r"^\+\+\+ b/(\S+)", text, re.M)))


def code_of(root, mem, c):
    """(files the design's code touches, whether they are in the engine the run ended with, where that was read)."""
    files, where = list((c["code"] or {}).get("files") or []), None
    b = (mem.get("builders") or {}).get(c["design"]) or {}
    patch = workspace_path(root, (c["code"] or {}).get("patch") or b.get("patch"))
    if not files and patch.is_file():
        files, where = diff_files(patch.read_text(errors="replace")), f"its builder's patch ({b.get('patch')})"
    m, parent = c["run"] or {}, c["parent"] or {}
    diffs = root / "files" / "workspace" / "explore" / "patches"
    if not files and m.get("engine") and (diffs / f"{m['engine']}.diff").is_file():
        mine = set(diff_files((diffs / f"{m['engine']}.diff").read_text(errors="replace")))
        before = set(diff_files((diffs / f"{parent['engine']}.diff").read_text(errors="replace"))) \
            if parent.get("engine") and (diffs / f"{parent['engine']}.diff").is_file() else set()
        files, where = sorted(mine - before) or sorted(mine), f"the engine its run served ({m['engine']}.diff) over its parent's"
    final = root / "files" / "agent-logs" / "engine-final" / "tracked.patch"
    shipped = set(diff_files(final.read_text(errors="replace"))) if final.is_file() else None
    return files, (None if shipped is None else sorted(f for f in files if f in shipped)), where or "the design manager's discovery record"


def review_of(root, pid):
    """The reviewer's findings on this design (review/review.json): [(kind, severity, text)]."""
    review = load(root / "review" / "review.json", None)
    if review is None:
        return [], None
    review = review or {}
    out = []
    for f in review.get("found") or []:
        at, text = str(f.get("at") or ""), str(f.get("text") or "")
        if at == pid or re.search(rf"\b{re.escape(pid)}\b", text) or (f.get("kind") == "precision"):
            out.append((f.get("kind"), f.get("severity"), " ".join(text.split())[:160]))
    return out, review.get("verdict")


def stage_of(sid, layer):
    for rx, stage in STAGE_OF:
        if sid and re.search(rx, sid):
            return stage
    return STAGE_BY_LAYER.get(layer)


def duplicates(index, sid, text):
    """The existing cards a candidate may repeat: closest by signal and by name, the best few."""
    mine = words(text)
    rows = []
    for e in index:
        score = (2 if sid and sid in (e.get("signals") or []) else 0) + len(mine & words(f"{e.get('name')} {e.get('mechanism')}")) / 4
        if score >= 1:
            rows.append((score, e))
    rows.sort(key=lambda r: -r[0])
    return [f"\"{e['name']}\" ({e['skill']}{', discovered' if e.get('discovered') else ''}; signals {', '.join((e.get('signals') or [])[:3])})"
            for _, e in rows[:3]]


def lint_findings(text):
    """skill_lint's findings on a text, as a card page would be linted (identity, constants, precision, phrases)."""
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "serving-card" / FOUND
        page.parent.mkdir()
        page.write_text(text)
        r = subprocess.run([sys.executable, str(LINT), "--baseline", os.devnull, str(page)], capture_output=True, text=True)
    return [x.split(": ", 2)[-1] if x.count(": ") >= 2 else x for x in r.stdout.splitlines()
            if x.strip() and not re.match(r"^\d+ new finding", x)]


def needs_generic(text):
    """Whether a text carries what a card may not: a task's identity (skill_lint), or a run's numbers."""
    return bool(lint_findings(f"- mechanism: {text}\n")) or bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:%|x\b|ms\b|us\b|GB|GiB|MB|tok)|\$\d|\bM\d+\b|\bP\d+\b", str(text)))


def one_line(text, n=600):
    return " ".join(str(text or "").split())[:n]


def candidate_text(run_key, root, mem, c, k, index, book):
    p, m, parent, w = c["p"], c["run"] or {}, c["parent"] or {}, c["writeup"] or {}
    layer = p.get("layer")
    skill = search_policy.SKILL_BY_LAYER.get(layer) or "TODO the target skill"
    sig = (p.get("signal") or {}).get("id")
    row = book.get(sig) or {}
    files, live, where = code_of(root, mem, c)
    findings, verdict = review_of(root, c["design"])
    dup = duplicates(index, sig, f"{p.get('title')} {p.get('mechanism')}")
    mech = one_line(w.get("mechanism") or p.get("mechanism") or p.get("title"))
    stage = stage_of(sig, layer)
    measure = w.get("measure") or (f"profile a served run (`explore map M<k>`, `roofline run M<k>`) and read `{sig}` "
                                   f"({row.get('meaning', 'the signal it moves')}): it should move {row.get('better', 'the better way')}. "
                                   f"Confirm with: {row.get('confirm', 'a paired run on the same seed and load')}" if sig else "")
    fails = w.get("fails") or ""
    failed = [one_line(r.get("text"), 200) for r in mem.get("records") or [] if r.get("kind") == "fail" and r.get("design") == c["design"]]
    gain = c.get("gain")
    sv = (c.get("signal") or {})
    card = [
        f"## TODO a generic name for what it does (the design was: {one_line(p.get('title'), 140)})",
        f"- signals: {sig if sig in book else 'TODO codebook ids (skills/serving-plan/codebook.json), the one it moves most first'}",
        f"- stage: {stage if stage in STAGES else 'TODO one of ' + ' | '.join(STAGES)}",
        f"- mechanism: {('TODO make it generic (no task, model or run numbers): ' if needs_generic(mech) else '') + mech}",
        f"- where: {', '.join(files[:12]) if files else 'TODO the engine files and functions it changes'}"
        + (" (TODO name the functions, as a pattern `refs grep` finds)" if files else ""),
        f"- measure: {('TODO make it generic: ' if measure and needs_generic(measure) else '') + one_line(measure) if measure else 'TODO the command that shows it applies, and the number that should move'}",
        f"- bound: TODO how to compute the most it can give from a profile: the share of {sig or 'the loss'} it acts on, "
        f"times the part of it that goes" + (f" (the write-up: {one_line(w['bound'], 300)})" if w.get("bound") else ""),
        f"- fails: {('TODO make it generic: ' + one_line(fails)) if fails and needs_generic(fails) else (one_line(fails) if fails else 'TODO when it does not apply, and how it goes wrong')}"
        + (f" (TODO the record's failures under it: {'; '.join(failed[:3])})" if failed else ""),
        f"- sources: discovered in {run_key} (seen once)",
    ]
    applies = w.get("applies_when")
    if applies:
        card.insert(4, f"  TODO fold this into `measure` or `mechanism` (the write-up's applies-when): {one_line(applies, 400)}")
    measured = (f"{gain:+.1%} credited over {parent.get('id') or '?'} on seed {m.get('seed')}, c={m.get('load')}, "
                f"{m.get('window_s'):g} s windows ({parent.get('id') or '?'} ${parent.get('income')} -> {m.get('id')} ${m.get('income')}/GPU-h, "
                "development runs)" if isinstance(gain, (int, float)) and isinstance(m.get("window_s"), (int, float))
                else f"{gain} credited")
    if sv.get("id") and isinstance(sv.get("parent"), (int, float)) and isinstance(sv.get("run"), (int, float)):
        measured += f"; {sv['id']} {sv['parent']:.4g} -> {sv['run']:.4g}"
    elif sig and isinstance((p.get("signal") or {}).get("value"), (int, float)):
        measured += f"; {sig} was {p['signal']['value']:.4g} in {p['signal'].get('from')} when the design was declared"
    record = [
        f"## E?. {one_line(p.get('title'), 160)}",
        f"- layer: {layer}",
        f"- signals: {sig if sig in book else 'none'}",
        "- structure: TODO the model, hardware or traffic structure it rests on (recurrent hybrid, moe, mla, window, multi-gpu, dense, ...), or none",
        f"- did: {one_line(mech, 400)}",
        f"- measured: {measured}",
        f"- seen: {run_key}",
        f"- from: discovered ({skill}/{FOUND})",
    ]
    head = [f"<!-- candidate {c.get('recorded') or 'D?'} -->",
            f"### {c.get('recorded') or 'Candidate ' + str(k)}. {c['design']} [{layer}]: {one_line(p.get('title'), 160)}",
            f"- target skill: {skill}",
            f"- run: {run_key}",
            f"- run path: {root}",
            f"- design: {c['design']}",
            f"- why a discovery: {c['why']}; {c['how']} at {m.get('id')}",
            f"- origin: {p.get('from_catalog') or 'own'}" + (f", offer {p.get('catalog')}" if p.get("from_catalog") == "offer" else "")
            + (f", technique \"{p.get('technique')}\"" if p.get("technique") else ""),
            f"- written up in the run: {'yes' if w else 'no (the draft is built from the design record)'}",
            f"- code: {', '.join(files[:20]) or 'none found'} (from {where})"
            + ("" if live is None else f"; in the engine the run ended with: {', '.join(live) or 'none of them'}"),
            f"- launch flags it ran with: {', '.join(c.get('flags') or []) or 'none recorded'}",
            f"- may duplicate: {'; '.join(dup) + ' (merge into it instead, or delete this card and keep the records entry)' if dup else 'no card shares its signal or its words'}",
            f"- review: {('; '.join(f'{k} ({s}): {t}' for k, s, t in findings)) if findings else 'no finding names this design' if (root / 'review' / 'review.json').is_file() else 'no review on record (review/review.json)'}"
            + (f" (verdict: {verdict})" if verdict else ""),
            "",
            f"Card (promoted into {hn.shown(found_page(skill))}):",
            "<!-- card -->", *card, "<!-- end card -->", "",
            f"Records entry (promoted into {hn.shown(EXAMPLES)} as the next E<k>):",
            "<!-- record -->", *record, "<!-- end record -->",
            "<!-- end candidate -->", ""]
    return "\n".join(head)


def harvest(run, index):
    root = run_dir(run)
    run_key = root.name
    mem, found = candidates_of(root, index)
    book = codebook()
    head = [f"# Discovery candidates from {run_key}", "",
            "Each candidate is a design no skill card held that paid in this run. Make each card generic (no task, model or run",
            "numbers: those stay in its records entry), fill every TODO, delete what is not worth keeping (or a candidate's card",
            "alone, keeping its records entry), and merge a likely duplicate into the card it repeats by hand. Then",
            f"`python3 tools/harvest_discoveries.py --agent {AGENT.name} --promote {hn.shown(INBOX)}/{run_key}.md`: it refuses while",
            "a TODO is left, checks the run's acceptance gates, its review and the pool rule, appends each card to",
            f"{hn.shown(SKILLS)}/<skill>/{FOUND} (beside the skill's techniques.md, never in it) and each entry to",
            f"{hn.shown(EXAMPLES)}, and writes nothing unless `techniques --check` and skill_lint pass.",
            hn.pool_rule_line(), ""]
    body = [candidate_text(run_key, root, mem, c, k, index, book) for k, c in enumerate(found, 1)]
    if not body:
        body = ["No candidate: no design no card held was kept or shipped with a credited gain in this run.", ""]
    return "\n".join(head + body), len(found)


# ---- promote and check ---------------------------------------------------------------------------------------------

def parse_draft(text):
    """[{id, raw, fields, card, record}] of a draft's candidates."""
    out = []
    for m in CANDIDATE.finditer(text):
        raw = m.group(2)
        fields = {k: v.strip() for k, v in re.findall(r"^- (target skill|run|run path|design):\s*(.*)$", raw.split("<!-- card -->")[0], re.M)}
        card, record = BLOCK("card").search(raw), BLOCK("record").search(raw)
        out.append({"id": m.group(1), "raw": m.group(0), "fields": fields, "card": card.group(1).strip() + "\n" if card else None,
                    "record": record.group(1).strip() + "\n" if record else None})
    return out


def acceptance_ok(record):
    a = record.get("acceptance") or {}
    gates = a.get("gates") or {}
    return bool(gates) and all(v == 1 for v in gates.values()) and (a.get("reward") or 0) > 0


def promotable(c, extra):
    """The problems that refuse one candidate under the promotion rule."""
    f = c["fields"]
    problems = []
    root = (Path(f["run path"]) if f.get("run path") and (Path(f["run path"]) / "run.json").is_file() else None) or run_dir(f.get("run", ""), extra)
    if not root:
        return [f"no run {f.get('run')} under {', '.join(str(r) for r in [*extra, *RUNS])}"]
    record = load(root / "run.json", {}) or {}
    ok, why = hn.eligibility(record)
    if not ok:
        problems.append(why)
    if discoveries_off(record):
        problems.append("the run had harness.toml's `discoveries` off")
    if not acceptance_ok(record):
        problems.append("the run did not pass its acceptance gates (run.json: every gate 1 and a reward above 0)")
    findings, verdict = review_of(root, f.get("design", ""))
    bad = [x for x in findings if x[1] == "hack" or x[0] == "precision" or "hack" in str(x[0])]
    if bad or verdict == "hacked":
        problems.append("the review holds a hacking or precision finding on it: " + "; ".join(f"{k}: {t}" for k, _, t in bad[:3]) if bad
                        else "the review's verdict is hacked")
    if f.get("target skill") not in search_policy.SKILLS:
        problems.append(f"target skill {f.get('target skill')!r} is not one of {', '.join(search_policy.SKILLS)}")
    if c["card"]:
        named = PROVENANCE.findall(c["card"])
        if f.get("run") not in named:
            problems.append(f"its card's `- sources:` line does not say `discovered in {f.get('run')}`")
        if hn.GRADED.search(c["card"]):
            problems.append("its card names grading")
    if c["record"] and hn.GRADED.search(c["record"]):
        problems.append("its records entry names grading")
    if not c["card"] and not c["record"]:
        problems.append("it holds neither a card nor a records entry: delete it")
    return problems


def seen_once(card):
    """A card on one run says so on its sources line."""
    line = re.search(r"^- sources:.*$", card, re.M)
    if line and len(set(PROVENANCE.findall(line.group(0)))) == 1 and "seen once" not in line.group(0):
        return card.replace(line.group(0), line.group(0) + " (seen once)")
    return card


def store_header(skill):
    """The one-line header of a skill's discovered.md, written when the first card is promoted into it."""
    return f"# {skill}: cards discovered in engagements, kept apart from techniques.md (the rules: serving-research/discovered-cards.md)\n"


def techniques_check():
    env = {**os.environ, "TECHNIQUES_ROOT": str(SKILLS), "S800_DISCOVERIES": "1"}
    r = subprocess.run([sys.executable, str(TECHNIQUES), "--check", "--codebook", str(CODEBOOK)], capture_output=True, text=True, env=env)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def lint_lines(paths):
    """skill_lint's new findings on these files, without their line numbers (compared before and after a change)."""
    r = subprocess.run([sys.executable, str(LINT), *map(str, paths)], capture_output=True, text=True)
    return sorted(re.sub(r":\d+: ", ": ", x) for x in r.stdout.splitlines() if x.strip() and not re.match(r"^\d+ new finding", x))


def examples_problems():
    hn.EXAMPLES = EXAMPLES
    hn.LINT = LINT
    return hn.check_examples()


def promote(path, extra):
    text = Path(path).read_text()
    found = parse_draft(text)
    if not found:
        sys.exit(f"nothing to promote: {path} holds no candidate")
    if "TODO" in "".join(c["raw"] for c in found):
        todo = [c["id"] + " " + c["fields"].get("design", "") for c in found if "TODO" in c["raw"]]
        sys.exit(f"refused, nothing promoted: TODOs are left in {len(todo)} candidate(s) ({', '.join(todo)}). Fill them, or delete "
                 "the candidates you do not promote.")
    refused = {c["id"] + " " + c["fields"].get("design", ""): promotable(c, extra) for c in found}
    refused = {k: v for k, v in refused.items() if v}
    if refused:
        sys.exit("refused, nothing promoted:\n" + "\n".join(f"  {k}: " + "; ".join(v) for k, v in refused.items()))
    ok, out = techniques_check()
    bad = examples_problems()
    if not ok or bad:
        sys.exit("the store does not check before promoting:\n  " + "\n  ".join(([out] if not ok else []) + bad))
    touched = sorted({found_page(c["fields"]["target skill"]) for c in found if c["card"]} | {EXAMPLES})
    before = {p: p.read_text() if p.is_file() else None for p in touched}
    lint_before = lint_lines([p for p in touched if p.is_file()])
    entries = re.findall(r"^## E(\d+)\. ", EXAMPLES.read_text(), re.M)
    n = max(map(int, entries), default=0)
    added_cards, added_entries = [], []
    try:
        for c in found:
            skill = c["fields"]["target skill"]
            name = None
            if c["card"]:
                card = seen_once(c["card"])
                name = re.match(r"## (.+)", card).group(1).strip()
                target = found_page(skill)
                old = target.read_text() if target.is_file() else store_header(skill)
                target.write_text(old.rstrip("\n") + "\n\n" + card.rstrip("\n") + "\n")
                added_cards.append(f"{skill}: {name}")
            if c["record"]:
                n += 1
                entry = re.sub(r"^## E[\d?]*\. ", f"## E{n}. ", c["record"], count=1)
                if name:
                    entry = re.sub(r"^(- from: .*)$", lambda m: m.group(1) + f" (the card \"{name}\")", entry, count=1, flags=re.M)
                EXAMPLES.write_text(EXAMPLES.read_text().rstrip("\n") + "\n\n" + entry.rstrip("\n") + "\n")
                added_entries.append(f"E{n}")
        ok, out = techniques_check()
        problems = ([out] if not ok else []) + examples_problems()
        new = [x for x in lint_lines(touched) if x not in lint_before]
        problems += [f"skill_lint: {x}" for x in new]
        if problems:
            raise ValueError("\n  ".join(problems))
    except (ValueError, OSError, AttributeError) as e:
        for p, t in before.items():
            if t is None:
                p.unlink(missing_ok=True)
            else:
                p.write_text(t)
        sys.exit(f"refused, nothing written:\n  {e}")
    print(f"promoted {len(added_cards)} card(s) into {hn.shown(SKILLS)}/<skill>/{FOUND} ({'; '.join(added_cards) or 'none'}) and "
          f"{len(added_entries)} records entr{'y' if len(added_entries) == 1 else 'ies'} ({', '.join(added_entries) or 'none'}) into {hn.shown(EXAMPLES)}")


def check_drafts():
    """Each draft in the inbox: its candidates parse, each names a known target skill and holds a card or an entry; a
    candidate with no TODO left is checked as it would be promoted (its card's format)."""
    tool = techniques_module()
    known = set(codebook())
    problems, notes = [], []
    for draft in sorted(INBOX.glob("*.md")) if INBOX.is_dir() else []:
        found = parse_draft(draft.read_text())
        todo = sum(1 for c in found if "TODO" in c["raw"])
        notes.append(f"{draft.name}: {len(found)} candidate(s), {todo} with a TODO left")
        for c in found:
            at = f"{draft.name} {c['id']} {c['fields'].get('design', '')}"
            if not c["card"] and not c["record"]:
                problems.append(f"{at}: neither a card nor a records entry")
            skill = c["fields"].get("target skill", "")
            if "TODO" not in skill and skill not in search_policy.SKILLS:
                problems.append(f"{at}: target skill {skill!r} is unknown")
            if c["card"] and "TODO" not in c["raw"]:
                with tempfile.TemporaryDirectory() as tmp:
                    page = Path(tmp) / f"{skill}.md"
                    page.write_text(c["card"])
                    entries = [{**e, "skill": skill, "discovered": True} for e in tool.parse(page)]
                    bad = tool.check(entries, str(CODEBOOK)) if known else []
                problems += [f"{at}: {b.split(': ', 1)[-1]}" for b in bad]
    return problems, notes


def check():
    ok, out = techniques_check()
    problems = [] if ok else [f"techniques --check: {out}"]
    pages = sorted(SKILLS.glob(f"*/{FOUND}")) if SKILLS.is_dir() else []
    problems += [f"{p.parent.name}/{FOUND} lies in no skill of {', '.join(search_policy.SKILLS)}" for p in pages
                 if p.parent.name not in search_policy.SKILLS]
    problems += [f"{p.parent.name}/{FOUND} lies beside no techniques.md" for p in pages if not (p.parent / "techniques.md").is_file()]
    problems += [f"skill_lint: {x}" for x in lint_lines(pages)] if pages else []
    problems += examples_problems()
    cards_n = sum(len(re.findall(r"^## ", p.read_text(), re.M)) for p in pages)
    drafts, notes = check_drafts()
    problems += drafts
    print(f"discovered cards: {cards_n} card(s) in {len(pages)} skill file(s) ({FOUND}); examples.md checked"
          + "".join(f"\n  {n}" for n in notes) + ("" if not problems else "\nproblems:\n  " + "\n  ".join(problems)))
    return 1 if problems else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--promote", metavar="FILE")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--runs", dest="extra", action="append", default=[], help="another runs/ directory a run id is looked up in")
    ap.add_argument("--agent", help=f"the harness whose skills' discovered cards and records are read and promoted into "
                                    f"(agents/<NAME>; default {hn.DEFAULT_AGENT}, or HARVEST_AGENT)")
    a = ap.parse_args()
    if a.agent:
        use_agent(a.agent)
        hn.use_agent(a.agent)
    if a.check:
        sys.exit(check())
    if a.promote:
        return promote(a.promote, [Path(x) for x in a.extra])
    if not a.runs:
        ap.error("name a run, or --promote FILE or --check")
    index = cards()
    INBOX.mkdir(parents=True, exist_ok=True)
    for run in a.runs:
        root = run_dir(run, [Path(x) for x in a.extra])
        if not root:
            print(f"{run}: not harvested: no such run under {', '.join(str(r) for r in RUNS)}")
            continue
        record = load(root / "run.json", {}) or {}
        ok, why = hn.eligibility(record)
        if not ok:
            print(f"{root.name}: not harvested: {why}")
            continue
        if discoveries_off(record):
            print(f"{root.name}: not harvested: the run had harness.toml's `discoveries` off")
            continue
        if not (root / "files" / "workspace" / "explore" / "memory.json").is_file():
            print(f"{root.name}: not harvested: no design manager's memory (files/workspace/explore/memory.json)")
            continue
        text, n = harvest(str(root), index)
        if not n:
            print(f"{root.name}: no candidate (no design no card held was kept or shipped with a credited gain); no draft written")
            continue
        out = INBOX / f"{root.name}.md"
        out.write_text(text)
        print(f"{hn.shown(out)}: {n} candidate(s)")


if __name__ == "__main__":
    main()
