#!/usr/bin/env python3
"""Carry what one engagement's stream learned into the harness the next engagement starts from.

    python3 agents/s800-ssd/hermit/promote.py --run runs/<id> --agent agents/s800-ssd [--dry-run]

A harness that improves over engagements needs the step RRSI has between rounds: the candidate replaces the incumbent
only when it earned it. Inside an engagement the stream deploys changes "unvalidated": each passed its test (a
decision replay and a critic, or the code's checks and a critic) and nothing more. This step decides which of them
the next engagement starts with. It is mechanical: no model, no GPU.

  kept      a revision or an example that both analysts later read as `observed` (the agent, or a subagent, was seen
            to do what the change said it would) more often than as `contradicted`, and that was not withdrawn.
            That reading is the attribution of the edit's own prediction (done.json's expected_behavior).
  not kept  everything else: never exercised, contradicted, rolled back, or a reminder (it changed no page). These
            stay in the run's record and go into the harness's bank as candidates, so a later engagement's proposer
            can take one up when the same failure shows again; they are not in the pages the next agent reads.

Four rules keep the harness from fitting the engagement it learned in:

  1. evidence   only a change whose prediction was observed is carried (above);
  2. identity   the adapter's check runs on the result (.hermit/check.py with S800's lint): a page that names the
                engagement's model, GPU, traffic, runs or numbers as targets is refused, and nothing is carried;
  3. cost       the pages may grow by at most GROWTH_WORDS net over one engagement. Over that, the changes with the
                least support are left out, newest first: every word is read by every later agent, in every loop;
  4. scope      an example is carried out of the page it was added to and into the records (records/examples.md, the
                one store of earlier engagements' examples), as an entry that names this engagement and holds only where
                its own measurement (`shows as`) is seen again. No page keeps examples of an earlier engagement.

The change is carried as a change, not as a file: the learner edited the pages as the agent's CLI rendered them, so
each kept change is transplanted onto the harness's own source page by the lines around it. One that does not fit
(the source differs there) is left out and said so.

What is written, all under the harness's directory (--agent):
  adapter/                       its pages and settings, with the kept changes; the examples in adapter/records/examples.md
  adapter/.hermit/history.jsonl  one row per engagement: its three numbers, what was kept and what was not. Never
                                 includes final acceptance scores, since the adapter enters subsequent sandboxes.
  adapter/.hermit/history.md     the same for a reader: the learner's analysts are shown it in the next engagement
  skills/serving-plan/priors.json   the harness's data, beside `explore`: how first proposals went, by the loss they
                                 attacked and their layer. `explore rank` shows it beside the agent's own order (a
                                 fact, not a rank). It is not a page, so it is not in the adapter
  hermit/bank/bank.json          the engagement's revisions and refusals folded into the harness's bank (bank.py)
"""
import argparse
import difflib
import importlib.machinery
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
S800 = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(S800 / "skills" / "serving-plan"))
import bank as bank_module  # noqa: E402
import loops  # noqa: E402
import make_copy  # noqa: E402

GROWTH_WORDS = 500          # net words the pages may gain over one engagement
EXAMPLES_NOW = "## Examples from this engagement"
EXAMPLES_KEPT = "## Examples from earlier engagements"     # legacy in-page heading migrated into `records/examples.md`
RECORDS_EXAMPLES = "records/examples.md"
LAYERS = ("cache", "scheduler", "speculative", "kernel", "fusion", "engine", "architecture", "runtime", "config", "process")
SKILL_LAYER = {"serving-cache": "cache", "serving-scheduler": "scheduler", "serving-speculative-decoding": "speculative",
               "serving-kernels": "kernel", "serving-fusion": "fusion", "serving-runtime": "runtime", "serving-specialize": "architecture",
               "serving-engagement": "process", "serving-plan": "process", "serving-measurement": "process"}
STRUCTURES = ("recurrent hybrid", "moe", "mla", "window", "vision tower", "looped", "multi-gpu", "dense")
SIGNAL = re.compile(r"\b(?:run|map|cache|hw|log|step|kernel|thread|ncu)\.[a-z][a-z0-9_]+\b")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def load(path, name):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


USES_MIN = 2                # a tool is carried when the agent called it at least this often after it arrived


def verdict(rev, used=None):
    """(kept?, why) for one deployed change. A self-improving step's tool is kept by its use: the agent called it, and most calls
    worked. A self-improving step's rule is kept when a later review read it as having helped. A change of the earlier pipeline is
    kept by the readings both analysts gave of it afterwards."""
    if rev.get("kind") == "reminder":
        return False, "a reminder changed no page"
    if rev.get("status") != "deployed_unvalidated":
        return False, f"it was {str(rev.get('status')).replace('_', ' ')}" + (f" ({rev.get('defect')})" if rev.get("defect") else "")
    if rev.get("kind") == "ability":
        u = (used or {}).get(rev.get("tool")) or {}
        uses, failed = int(u.get("uses") or 0), int(u.get("failed") or 0)
        if rev.get("effect") == "harmful":
            return False, "a later self-improving step read it as harmful"
        if uses < USES_MIN:
            return False, f"the agent called it {uses} time(s) after it arrived, under {USES_MIN}: a tool that is not used is not carried"
        if failed * 2 > uses:
            return False, f"{failed} of its {uses} calls failed"
        return True, f"called {uses} times after it arrived ({failed} failed)"
    if rev.get("kind") == "rule":
        return (True, "a later self-improving step read it as having helped") if rev.get("effect") == "helped" else \
               (False, f"no later self-improving step read it as having helped ({rev.get('effect') or 'not read'})")
    seen = [o.get("outcome") for o in rev.get("outcomes") or []]
    yes, no = seen.count("observed"), seen.count("contradicted")
    if not yes:
        return False, ("it was read as contradicted and never as observed" if no else
                       "it was never read as observed: nothing shows the agent did what it predicted")
    if yes <= no:
        # A reading of `contradicted` says the agent was seen not to do what the change predicted. A change read both
        # ways has to have been followed more often than not: the first Opus evolve had one that the agent followed,
        # then ran three windows against, then followed again.
        return False, f"read as observed {yes} time(s) and as contradicted {no}: not followed more often than not"
    return True, f"read as observed {yes} time(s)" + (f", contradicted {no}" if no else ", never contradicted")


def transplant(source, before, after):
    """`source` with the change that turned `before` into `after`, or None when it does not fit. The three are one
    page: as the harness keeps it, and as the learner had it before and after its edit (rendered for the agent's
    CLI, so a line may differ from the source's). Each changed region is placed by the unchanged lines it sits in."""
    if source == before:
        return after
    s, b, a = (x.splitlines(keepends=True) for x in (source, before, after))
    at = {}
    for bi, si, n in difflib.SequenceMatcher(None, b, s, autojunk=False).get_matching_blocks():
        for k in range(n):
            at[bi + k] = si + k
    out = list(s)
    ops = [op for op in difflib.SequenceMatcher(None, b, a, autojunk=False).get_opcodes() if op[0] != "equal"]
    for _, i1, i2, j1, j2 in reversed(ops):
        if i2 > i1:
            if any(i not in at for i in range(i1, i2)) or at[i2 - 1] - at[i1] != i2 - 1 - i1:
                return None                         # the lines it replaces are not in the source as the learner saw them
            lo, hi = at[i1], at[i2 - 1] + 1
        elif i1 - 1 in at:
            lo = hi = at[i1 - 1] + 1
        elif i1 in at:
            lo = hi = at[i1]
        elif i1 == 0:
            lo = hi = 0
        else:
            return None
        out[lo:hi] = a[j1:j2]
    return "".join(out)


def words(text):
    return len(text.split())


def carry_examples(text, rel="", engagement=""):
    """A page whose examples were added in the engagement just ended (or one that still holds examples of earlier ones):
    the examples leave the page and become entries of the records (records/examples.md: `## E<k>. title` and its fields,
    numbered when they are appended). Returns (the page without them, the entries as records text without their number)."""
    entries = []
    for head in (EXAMPLES_NOW, EXAMPLES_KEPT):
        m = re.search(re.escape(head) + r"\n(.*?)(?=^## |\Z)", text, re.S | re.M)
        if not m:
            continue
        for block in re.findall(r"^### E\d+\.[^\n]*\n(?:(?!^### |^## ).*\n?)*", m.group(1), re.M):
            entries.append(record_entry(block, rel, engagement if head == EXAMPLES_NOW else "an earlier engagement"))
        text = text[:m.start()] + text[m.end():]
    return text, entries


def record_entry(block, rel, engagement):
    """One page example (`### E<k>. title [layer]`, shows as, where, mechanism, smallest test) as a records entry."""
    head, _, body = block.partition("\n")
    title = re.sub(r"^### E\d+\.\s*", "", head).strip()
    tag = re.search(r"\s*\[([^\]]+)\]\s*$", title)
    title = title[:tag.start()].strip() if tag else title
    field = lambda k: (re.search(rf"^- {k}:\s*(.+)$", body, re.M) or [None, ""])[1].strip()  # noqa: E731
    layer = (tag.group(1).strip().lower() if tag else "")
    if layer not in LAYERS:
        parts = rel.split("/")
        layer = SKILL_LAYER.get(parts[1] if len(parts) > 1 and parts[0] == "skills" else "", "process")
    low = " ".join(block.lower().split())
    signals = sorted(set(SIGNAL.findall(low)))
    structure = [s for s in STRUCTURES if re.search(rf"\b{re.escape(s)}\b", low)]
    did = "; ".join(x for x in (field("mechanism"), f"where: {field('where')}" if field("where") else "") if x)
    measured = "; ".join(x for x in (f"shows as: {field('shows as')}" if field("shows as") else "",
                                     f"untested until a run of a changed engine: {field('smallest test')}" if field("smallest test") else "") if x)
    return (f"{title}\n- layer: {layer}\n- signals: {', '.join(signals) or 'none'}\n- structure: {', '.join(structure) or 'none'}\n"
            f"- did: {did or 'none'}\n- measured: {measured or 'none'}\n- seen: {engagement or 'an earlier engagement'}\n- from: {rel or 'none'}\n")


def append_examples(records, entries):
    """The records' examples.md with the entries appended, numbered after the last one there."""
    last = max((int(n) for n in re.findall(r"^## E(\d+)\. ", records, re.M)), default=0)
    out = records.rstrip("\n") + "\n"
    for n, e in enumerate(entries, last + 1):
        out += f"\n## E{n}. {e.rstrip()}\n"
    return out


def priors_of(memory, old=None, archive=None):
    """How the engagement's first proposals and candidate runs went, by the loss they attacked and their layer, added to
    the rows of earlier engagements. No task is named: a row is a layer and one of the money map's gaps."""
    rows = {(r["gap"], r["layer"]): dict(r) for r in (old or {}).get("rows") or []}
    points = {**(archive or {}), **(memory.get("points") or {})}
    def row(pid):
        p = points.get(pid) or {}
        key = (p.get("gap") or "any", p.get("layer") or "?")
        return rows.setdefault(key, {"gap": key[0], "layer": key[1], "first": 0, "first_worked": 0, "passes": 0, "paid": 0, "gains": []})
    for c in loops.cycles(memory):
        if not c["passes"]:
            continue
        first = row(c["first"]["design"])
        first["first"] += 1
        first["first_worked"] += int(bool(c["first"]["worked"]))
        for p in c["passes"]:
            r = row(p["design"])
            r["passes"] += 1
            r["paid"] += int(bool(p["paid"]))
            if p["paid"] and p["gain"] is not None:
                r["gains"] = (r["gains"] + [round(p["gain"], 4)])[-40:]
    return {"engagements": int((old or {}).get("engagements") or 0) + 1,
            "about": "How candidate runs went in earlier engagements of this harness, by the loss a design attacked (the money map's gap) and "
                     "its layer: how often a first proposal there set a new best, how often any run there paid, and the gains of those that did. "
                     "Other models, traffic and GPUs: a fact to weigh, not a rank.",
            "rows": sorted(rows.values(), key=lambda r: (r["gap"], r["layer"]))}


def history_page(rows):
    out = ["# This harness's engagements so far", "",
           "One row an engagement the harness learned in, oldest first: its three numbers, and what its stream's changes came to. "
           "The pages you are reading hold the changes that were kept. Compare the engagement you are in with these at the same "
           "elapsed time; they were other runs, and some on other models.", "",
           "| engagement | hours | loops closed | min a pass | speedup, final | speedup, averaged | first proposal | changes kept / deployed |",
           "|---|---|---|---|---|---|---|---|"]
    for n, r in enumerate(rows, 1):
        lp, sp, fp = r["loop"], r["speedup"], r["first_proposal"]
        f = lambda x, s="": "-" if x is None else f"{x:.2f}{s}"  # noqa: E731
        out.append(f"| {n} | {r['minutes'] / 60:.1f} | {lp['closed']} in {lp['passes']} runs | {f(lp.get('pass_minutes_median'))} | {f(sp['final'], 'x')} | "
                   f"{f(sp['accumulated'], 'x')} | {fp['worked']} of {fp['of']} | {len(r['kept'])} / {r['deployed']} |")
    out += ["", "Speedup reached by each two-hour mark:"]
    out += [f"- engagement {n}: " + (", ".join(f"{int(k) // 60} h {v:.2f}x" for k, v in (r["speedup"].get("at_min") or {}).items()) or "no mark reached")
            for n, r in enumerate(rows, 1)]
    return "\n".join(out) + "\n"


def promote(run, agent, dry=False, growth=GROWTH_WORDS):
    run, agent = Path(run), Path(agent)
    stream = run / "files" / "agent-logs" / "hermit"
    memory = read_json(run / "files" / "workspace" / "explore" / "memory.json", {}) or {}
    record = read_json(run / "run.json", {}) or {}
    revisions = read_json(stream / "revisions.json", []) or []
    adapter = agent / "adapter"
    if not (adapter / "ADAPTER.md").is_file():
        sys.exit(f"promote: {adapter} is not an adapter (no ADAPTER.md)")
    report = {"run": run.name, "t": time.time(), "deployed": sum(1 for r in revisions if r.get("kind") != "reminder"), "kept": [], "left": []}
    with tempfile.TemporaryDirectory(dir=str(agent)) as tmp:
        tmp = Path(tmp)
        # The incumbent, as the check sees it: the base harness's adapter with this harness's own files over it.
        merged = tmp / "merged"
        shutil.copytree(S800 / "adapter", merged, ignore=shutil.ignore_patterns("__pycache__", "baseline.json"))
        shutil.copytree(adapter, merged, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "baseline.json", "history.*"))
        make_copy.ADAPTER = merged
        root, copy, _ = make_copy.build(None, tmp / "work")
        pages = lambda: {p.relative_to(copy).as_posix(): p.read_text(errors="replace") for p in sorted(copy.rglob("*"))  # noqa: E731
                         if p.is_file() and not p.relative_to(copy).as_posix().startswith(".hermit/") and p.name not in ("README.md", "exports.yaml")}
        start = pages()
        net = 0
        used = {}
        tools = [r for r in revisions if r.get("kind") == "ability" and r.get("tool")]
        if tools:
            # How often the agent called each tool after it arrived, from its CLI's own session log (trajectory.py).
            import trajectory
            calls = trajectory.calls(run / "files" / "agent-logs")
            for r in tools:
                used[r["tool"]] = trajectory.uses(calls, [r["tool"]], float(r.get("t") or 0))[r["tool"]]
        report["used"] = used
        for rev in revisions:
            ok, why = verdict(rev, used)
            if not ok:
                report["left"].append({"id": rev.get("id"), "kind": rev.get("kind"), "why": why, "summary": rev.get("summary")})
                continue
            parts = rev.get("parts") or [{"file": rev.get("file")}]
            new, fits = {}, True
            for n, part in enumerate(parts):
                rel = str(part.get("file"))
                before, after = stream / "revisions" / rev["id"] / f"{n}.before", stream / "revisions" / rev["id"] / f"{n}.after"
                src = copy / rel
                if part.get("new") and not src.is_file() and rel not in new and after.is_file():
                    text = after.read_text(errors="replace")            # a file the change added (a self-improving step's tool)
                else:
                    text = transplant(new.get(rel, src.read_text(errors="replace")), before.read_text(errors="replace"), after.read_text(errors="replace")) \
                        if src.is_file() and before.is_file() and after.is_file() else None
                if text is None:
                    fits = False
                    break
                new[rel] = text
            if not fits:
                report["left"].append({"id": rev["id"], "kind": rev.get("kind"), "summary": rev.get("summary"),
                                       "why": f"it does not fit the harness's own `{rel}`: the page differs there from what the learner edited"})
                continue
            # The growth rule counts what every later agent reads: pages. A tool is called, not read.
            gain = sum(words(t) - (words((copy / rel).read_text(errors="replace")) if (copy / rel).is_file() else 0)
                       for rel, t in new.items() if rel.endswith(".md"))
            if net + gain > growth and gain > 0:
                report["left"].append({"id": rev["id"], "kind": rev.get("kind"), "summary": rev.get("summary"),
                                       "why": f"the pages gained {net} words from this engagement already and this adds {gain}: over the {growth}-word rule"})
                continue
            for rel, text in new.items():
                (copy / rel).parent.mkdir(parents=True, exist_ok=True)
                (copy / rel).write_text(text)
            net += gain
            report["kept"].append({"id": rev["id"], "kind": rev.get("kind"), "files": [str(p.get("file")) for p in parts], "words": gain,
                                   "summary": rev.get("summary"), "why": why, "serves": rev.get("serves")})
        moved = []
        for rel, text in pages().items():
            if rel.endswith(".md") and rel != RECORDS_EXAMPLES and (EXAMPLES_NOW in text or EXAMPLES_KEPT in text):
                carried, entries = carry_examples(text, rel, f"the engagement {run.name}")
                (copy / rel).write_text(carried)
                moved += entries
        if moved:
            store = copy / RECORDS_EXAMPLES
            store.parent.mkdir(parents=True, exist_ok=True)
            store.write_text(append_examples(store.read_text(errors="replace") if store.is_file() else "# Examples from earlier engagements\n", moved))
        issues = load(copy / ".hermit" / "check.py", "s800_promote_check").check(str(copy)) if report["kept"] else []
        report.update({"words": net, "examples_moved": len(moved), "check": [f"{i.get('path')}: {i.get('problem')}" for i in issues][:8]})
        changed = {rel: text for rel, text in pages().items() if text != start.get(rel)} if not issues else {}
        if issues:
            report["left"] += [{**k, "why": "the adapter's check refused the result: " + "; ".join(report["check"])[:300]} for k in report["kept"]]
            report["kept"] = []
        numbers = loops.metrics(memory)
        row = {"engagement": run.name, "task": record.get("task"), "model": (record.get("agent_config") or {}).get("model"),
               "t": report["t"], "minutes": numbers["minutes"], "loop": numbers["loop"], "speedup": numbers["speedup"],
               "first_proposal": numbers["first_proposal"],
               "deployed": report["deployed"], "kept": [k["id"] for k in report["kept"]],
               "left": [{"id": x["id"], "why": x["why"]} for x in report["left"]], "words": net, "files": sorted(changed)}
        report["row"] = row
        if dry:
            return report
        for rel, text in changed.items():
            (adapter / rel).parent.mkdir(parents=True, exist_ok=True)
            (adapter / rel).write_text(text)
    meta = adapter / ".hermit"
    meta.mkdir(parents=True, exist_ok=True)
    with open(meta / "history.jsonl", "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
    rows = [json.loads(line) for line in (meta / "history.jsonl").read_text().splitlines() if line.strip()]
    (meta / "history.md").write_text(history_page(rows))
    priors = agent / "skills" / "serving-plan" / "priors.json"
    priors.parent.mkdir(parents=True, exist_ok=True)
    archive = {p.stem: (read_json(p, {}) or {}).get("design") or {} for p in sorted((run / "files" / "workspace" / "explore" / "archive").glob("P*.json"))}
    priors.write_text(json.dumps(priors_of(memory, read_json(priors, {}), archive), indent=1) + "\n")
    # The harness's own bank: every change of the engagement with its readings, and every refusal. This harness learns
    # on the engagements it is given, so the rule that keeps S800's lessons off held-out tasks is not asked here.
    path = agent / "hermit" / "bank" / "bank.json"
    bank = bank_module.load(path)
    if stream.is_dir() and run.name not in (bank.get("runs") or []):
        bank_module.fold(bank, stream, run.name)
        bank_module.save(bank, path)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--growth-words", type=int, default=GROWTH_WORDS)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    r = promote(a.run, a.agent, a.dry_run, a.growth_words)
    if a.json:
        return print(json.dumps(r, indent=1, default=str))
    print(f"{r['run']}: {len(r['kept'])} of {r['deployed']} changes kept ({r.get('words', 0):+d} words)" + (" [dry run: nothing written]" if a.dry_run else ""))
    for k in r["kept"]:
        print(f"  kept {k['id']} ({k['kind']}, {', '.join(k['files'])}, {k['words']:+d} words): {str(k['summary'])[:140]}  [{k['why']}]")
    for x in r["left"]:
        print(f"  left {x['id']} ({x.get('kind')}): {x['why']}")
    for c in r.get("check") or []:
        print(f"  check: {c}")


if __name__ == "__main__":
    sys.exit(main())
