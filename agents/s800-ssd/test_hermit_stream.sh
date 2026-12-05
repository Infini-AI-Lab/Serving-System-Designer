#!/bin/bash
# The Hermit stream (agents/s800-ssd/hermit): streaming harness adaptation, without a model or a GPU.
#   1. The run's copy and its check (always): the copy is S800's adapter (agents/s800-ssd/adapter: ADAPTER.md, the pages,
#      the settings, three role pages, the manifest); the check passes it as built and refuses a rewrite, a deletion,
#      a shrink, task-specific text, a setting out of range, a map that outgrew the always-on file, and a codebook
#      edit that changes what the tools read a signal by, removes a row or leaves its page behind.
#   2. The stream itself (when Hermit is importable): Hermit's own Trainer runs it over a small recorded engagement with
#      a scripted learner. The schedule opens updates at completed experiments (by the clock, and when the search stops
#      paying); a reviewed change is deployed with its notice, an inadmissible one and one the critic objects to leave
#      the adapter as it was, a defective revision is rolled back, and the last step reads what followed.
#   3. What the agent sees: each revision once, at its own boundary, with the changed text; the stream as the review
#      only when it says it takes one.
# Hermit is found with $S800_HERMIT_PYTHON (default python3) and, when set, $S800_HERMIT_PATH on PYTHONPATH:
#   S800_HERMIT_PYTHON=.venv/bin/python bash agents/s800-ssd/test_hermit_stream.sh   (setup.sh installs third_party/hermit there)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="$(mktemp -d)"; trap '[ -n "${KEEP_T:-}" ] || rm -rf "$T"' EXIT
PY="${S800_HERMIT_PYTHON:-python3}"

python3 - "$HERE" "$T" <<'EOF' || { echo "FAIL: the run's copy or its check"; exit 1; }
import importlib.util, re, shutil, sys
from pathlib import Path
here, tmp = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(here / "hermit"))
import make_copy
import json, os
engine = Path(os.environ.get("SGLANG_REF") or Path.home() / ".cache/ssd-refs/sglang-v0.5.22")
root, copy, files = make_copy.build(None, tmp / "c", engine if engine.is_dir() else None)
spec = importlib.util.spec_from_file_location("chk", root / ".hermit" / "check.py"); chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
def problems(edit):
    work = tmp / "w"
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(copy, work); edit(work)
    return [f"{i['path']}: {i['problem']}" for i in chk.check(str(work))]
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
need(any(f.endswith("SKILL.md") for f in files) and "skills/serving-plan/tunables.toml" in files and "agents/designer.md" in files,
     f"the copy lacks pages, the settings or the role pages: {sorted(files)[:5]}")
need(not any(Path(f).suffix not in (".md", ".toml") and f not in {"skills/serving-plan/codebook.json", "skills/serving-plan/search.json", "skills/serving-plan/offers.json"} for f in files),
     "the copy holds something that is not a page, the settings, the codebook or the offers")
need(not any("reviewer" in f or "engineer" in f for f in files), "the copy holds a page a learner may not change")
# Everything a learner may change is in one directory, agents/s800-ssd/adapter, and the copy is exactly that directory.
adapter = here / "adapter"
own = {p.relative_to(adapter).as_posix() for p in adapter.rglob("*") if p.is_file() and p.relative_to(adapter).parts[0] in ("skills", "agents", "records")} | {"ADAPTER.md"}
need(set(files) == own, f"the copy is not the adapter's learnable files: {sorted(set(files) ^ own)[:5]}")
need(all((copy / f).is_file() for f in (".hermit/adapter.yaml", ".hermit/check.py", ".hermit/EVOLVER.md", "exports.yaml", "ADAPTER.md")),
     "the copy is not a whole adapter (its manifest, check, guide, exports or ADAPTER.md is missing)")
outside = sorted(p.relative_to(here).as_posix() for p in (here / "skills").rglob("*.md"))
need(outside == [] and not (here / "skills" / "serving-plan" / "tunables.toml").exists()
     and not (here / "skills" / "serving-plan" / "codebook.json").exists()
     and not any((here / "subagents" / n).exists() for n in ("designer.md", "kda.md", "prior-art.md")),
     f"a learnable file is outside the adapter: {outside[:3]}")
# The codebook is learnable: what a signal means, its code, families, owner and confirmation, and a few new rows.
# What the tools read a signal by stays, no row goes, and the page is the json's.
book, bookpage = "skills/serving-plan/codebook.json", "skills/serving-plan/codebook.md"
spec = importlib.util.spec_from_file_location("cbp", root / ".hermit" / "codebook_page.py"); cbp = importlib.util.module_from_spec(spec); spec.loader.exec_module(cbp)
def rows(change, page=True):
    def edit(w):
        data = json.loads((w / book).read_text())
        change(data["signals"])
        (w / book).write_text(json.dumps(data, indent=1) + "\n")
        if page:
            (w / bookpage).write_text(cbp.page(data))
    return edit
def meaning(rs): rs[0]["meaning"] = rs[0]["meaning"] + ", read on the heaviest window"
def confirm(rs): rs[0]["owner"] = "serving-plan"                 # the owner is on the page: the page must follow
new_row = {"id": "run.stand_in", "tool": "explore file", "field": "stand_in.value", "unit": "count", "better": "lower", "layers": ["scheduler"],
           "meaning": "a stand-in reading", "code": [], "designs": [], "owner": "serving-scheduler", "confirm": "one run"}
need(problems(rows(meaning)) == [], f"a row's meaning improved, with its page rewritten, was refused: {problems(rows(meaning))[:2]}")
need(problems(rows(lambda rs: rs.append(dict(new_row)))) == [], f"a well-formed new row was refused: {problems(rows(lambda rs: rs.append(dict(new_row))))[:2]}")
need(any("not the page of this json" in p for p in problems(rows(confirm, page=False))), "a codebook whose page was not rewritten was accepted")
need(any("stays as it was" in p for p in problems(rows(lambda rs: rs[0].update(field="other.field")))), "a row's field, which the tools read, was changed")
need(any("was removed" in p for p in problems(rows(lambda rs: rs.pop(0)))), "a removed row was accepted")
need(any("designs not in designs.md" in p for p in problems(rows(lambda rs: rs[0].update(designs=["ZZ99"])))), "a design family designs.md lacks was accepted")
need(any("neither a skill nor a subagent" in p for p in problems(rows(lambda rs: rs[0].update(owner="nobody")))), "an owner that does not exist was accepted")
need(any("new rows, above" in p for p in problems(rows(lambda rs: rs.extend(dict(new_row, id=f"run.stand_in{k}") for k in range(4))))), "four new rows were accepted")
need(any("roofline's registry" in p for p in problems(rows(lambda rs: rs.append(dict(new_row, id="kernel.stand_in", field=None, profile="p", family="x", summary="decode:family_ms.x"))))),
     "a new kernel row was accepted")
if engine.is_dir():
    need(any("no file" in p for p in problems(rows(lambda rs: rs[0].update(code=["srt/no_such_file.py:nothing"])))), "a code reference the engine lacks was accepted")
# An engagement's editable surface narrows the adapter: a file outside it stays as it was.
root2, copy2, _ = make_copy.build(None, tmp / "s", None, ["skills/serving-plan/SKILL.md", "skills/serving-plan/horizon.md"])
spec2 = importlib.util.spec_from_file_location("chk2", root2 / ".hermit" / "check.py"); chk2 = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(chk2)
def narrowed(rel, text):
    work = tmp / "w2"
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(copy2, work); (work / rel).write_text((work / rel).read_text() + text)
    return [f"{i['path']}: {i['problem']}" for i in chk2.check(str(work))]
need(narrowed("skills/serving-plan/SKILL.md", "\nOne more sentence of method.\n") == [], "a change inside the engagement's surface was refused")
need(any("editable surface" in p for p in narrowed("records/patterns.md", "\nOne more sentence.\n")), "a change outside the engagement's surface was accepted")
top = "ADAPTER.md"
need(any("always-on" in p for p in problems(lambda w: (w / top).write_text((w / top).read_text() + "x" * 3000))), "a map past 3 KB was accepted")
need(any("lost its part" in p for p in problems(lambda w: (w / top).write_text((w / top).read_text().replace("**The horizon**", "The horizon")))),
     "a map without one of its parts was accepted")
need(problems(lambda w: None) == [], f"the copy as built does not pass its own check: {problems(lambda w: None)[:3]}")
page = "records/patterns.md"
add = lambda text: (lambda w: (w / page).write_text((w / page).read_text() + text))
need(problems(add("\n| S9 | one more row | a measurement | an effect | a run |\n")) == [], "a small delta was refused")
need(any("grows by deltas" in p for p in problems(add("x" * 40000))), "a rewrite that doubles a page was accepted")
need(any("removed more than a tenth" in p for p in problems(lambda w: (w / page).write_text((w / page).read_text()[:2000]))), "a page cut to a stub was accepted")
need(any("was removed" in p for p in problems(lambda w: (w / page).unlink())), "a deleted page was accepted")
skill_page = "skills/serving-plan/reference.md"
need(problems(lambda w: (w / skill_page).write_text((w / skill_page).read_text() + "\nOn qwen3.8-27b-fp8-h200nvl0522-agentx-v2 the best load was c=12.\n")) != [],
     "a task's identity in a page was accepted")
# The records are records: an entry may name the run it comes from (records/README.md), in its fields and their order.
store = "records/examples.md"
entry = ("\n## E999. A test entry\n- layer: cache\n- signals: none\n- structure: none\n- did: d\n- measured: m\n"
         "- seen: qwen3.8-27b-fp8-h200nvl0522-agentx-v2_claude-sonnet-5-5_20261105-000000\n- from: skills/serving-cache/SKILL.md\n")
need(problems(lambda w: (w / store).write_text((w / store).read_text() + entry)) == [], "an entry of the records that names its run was refused")
need(any("lacks" in x for x in problems(lambda w: (w / store).write_text((w / store).read_text() + entry.replace("- structure: none\n", "")))),
     "an entry of the records without its fields was accepted")
tun = "skills/serving-plan/tunables.toml"
sub = lambda a, b: (lambda w: (w / tun).write_text(re.sub(a, b, (w / tun).read_text(), flags=re.M)))
need(problems(sub(r"^review_after_unpaid = \d+", "review_after_unpaid = 4")) == [], "a setting moved inside its range was refused")
need(any("outside its range" in p for p in problems(sub(r"^gain_floor = [0-9.]+", "gain_floor = 0.5"))), "a setting outside its range was accepted")
need(any("is not a setting" in p for p in problems(lambda w: (w / tun).write_text((w / tun).read_text() + "\nstop_early = 1\n"))), "an unknown setting was accepted")
hor = "skills/serving-plan/horizon.md"
entry = lambda k, fields=True: (f"\n### H{k}. A direction at a layer no run has reached [scheduler] [design]\n"
                                + ("- because: the largest loss has no open design here\n- mechanism: why it would pay\n- smallest test: one request\n" if fields else "- because: only this\n"))
more = lambda text: (lambda w: (w / hor).write_text((w / hor).read_text() + text))
need(problems(more(entry(1) + entry(2))) == [], f"two well-formed horizon entries were refused: {problems(more(entry(1) + entry(2)))}")
need(any("lacks" in p for p in problems(more(entry(1, fields=False)))), "a horizon entry without its mechanism and test was accepted")
need(any("entries, above" in p for p in problems(more("".join(entry(k) for k in range(1, 14))))), "thirteen horizon entries were accepted")
need(any("header was removed" in p for p in problems(lambda w: (w / hor).write_text(entry(1)))), "a horizon page without its header was accepted")
verdict = lambda text: (lambda w: (w / hor).write_text((w / hor).read_text().replace("(none yet)", text)))
need(problems(verdict("switch: M4 and M5 changed flags and set no new best; take up H1.")) == [], "a well-formed verdict was refused")
need(any("starts with one of" in p for p in problems(verdict("maybe keep going"))), "a verdict that is none of continue, switch, drop was accepted")
print("ok: the run's copy is S800's adapter and nothing learnable is outside it; its check refuses a rewrite, a cut, a deletion, a task's identity, a setting out of range, a malformed horizon, an overgrown map and a codebook that breaks what the tools read")
EOF

if ! PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c "import hermit" 2> /dev/null; then
  echo "skipped: Hermit is not importable here (set S800_HERMIT_PYTHON, and S800_HERMIT_PATH for a checkout): the stream itself was not run"
  echo PASS; exit 0
fi
# A small recorded engagement of twelve hours: ten main benchmarks and one repeat. With an update every 60 minutes
# (two new main benchmarks) and a review after three unpaid runs (30 minutes after the last update), its boundaries
# are M2 (the clock), M5 (the clock), M6 (three runs in a row set no new best), M8, M10, and the last reading.
mkdir -p "$T/explore" "$T/live/skills" "$T/live/agents"
# An install root as S800's installer leaves it: the tools and the adapter's pages in one skills directory, the role
# pages, ADAPTER.md, and an always-on file with ADAPTER.md composed in after the fixed rules.
cp -r "$HERE/skills/." "$T/live/skills/"; cp -r "$HERE/adapter/skills/." "$T/live/skills/"; cp -r "$HERE/adapter/records" "$T/live/records"
cp "$HERE/adapter/agents/"*.md "$HERE/subagents/reviewer.md" "$T/live/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live/ADAPTER.md"
{ echo "# This engagement"; echo; echo "A fixed rule of S800."; echo; cat "$T/live/ADAPTER.md"; echo; echo "## Where the skills live"; } > "$T/live/CLAUDE.md"
python3 - "$T" "$HERE" <<'EOF' || { echo "FAIL: the recorded engagement could not be written"; exit 1; }
import json, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
d = f"{t}/explore"
began = 1000.0
run = lambda i, kind, income, engine, minute, point="P2": {"id": f"M{i}", "t": began + minute * 60, "kind": kind, "income": income, "gate": 1, "seed": 1,
                                                            "window_s": 900, "load": 4, "engine": engine, "serve": f"s{i}", "point": point, "layer": "config"}
ms = [run(1, "first", 20.0, "stock", 30), run(2, "config", 30.0, "stock", 60), run(3, "repeat", 30.2, "stock", 80),
      run(4, "engine", 29.0, "e1", 100, "P3"), run(5, "engine", 28.0, "e2", 130, "P3"), run(6, "engine", 27.0, "e3", 165, "P3"),
      run(7, "engine", 36.0, "e4", 200, "P4"), run(8, "config", 35.0, "e4", 260, "P4"), run(9, "engine", 35.5, "e5", 300, "P4"),
      run(10, "engine", 36.5, "e6", 330, "P4"), run(11, "engine", 40.0, "e7", 400, "P4"), run(12, "engine", 40.1, "e8", 430, "P4"),     # M11 pays: no review is due after it
      run(13, "engine", 40.2, "e9", 500, "P4"), run(14, "engine", 40.3, "e10", 530, "P4")]
json.dump({"began": began, "deadline": began + 43200, "stock_engine": "stock", "measurements": ms,
           "points": {"P2": {"title": "a configuration", "layer": "config", "status": "completed"},
                      "P3": {"title": "a scheduler design", "layer": "scheduler", "status": "open"},
                      "P4": {"title": "a cache design", "layer": "cache", "status": "open"}},
           "records": [{"kind": "fail", "id": "X1", "t": began + 50 * 60, "text": "the patch died at boot", "cause": "a missing import"},
                       {"kind": "fact", "id": "F2", "t": began + 110 * 60, "text": "the run of the changed engine printed no sign that its path ran"}],
           "reviews": []}, open(f"{d}/memory.json", "w"))
open(f"{d}/journal.jsonl", "w").write(json.dumps({"t": began + 3000, "event": "work", "design": "P2", "why": "the largest loss"}) + "\n")

plan = here / "adapter" / "skills" / "serving-plan"
skill, horizon = ((plan / n).read_text() for n in ("SKILL.md", "horizon.md"))
failures = (here / "adapter" / "records" / "failures.md").read_text()
anchor = "## The loop\n"
rule = ("Before you read a changed engine's run as a result, see its change running: the engine's identity and the line the patch "
        "prints when it takes its path. A run without that sign measured the stock path (a stand-in revision).\n")
entry = ("### H1. A stand-in direction at a layer no run has reached [scheduler] [design]\n"
         "- because: the newest map's largest loss has no open design at this layer\n"
         "- mechanism: a test entry written by the scripted learner\n"
         "- smallest test: one request routed through the new path\n")
row = next(l for l in failures.splitlines(keepends=True) if l.startswith("| W1 "))
done = lambda ids, summary: {"evidence_ids": ids, "failure": "a changed code path was benchmarked without establishing that the running engine used it",
                             "hypothesis": "asking for the sign at the measurement step makes the agent look before it concludes",
                             "summary": summary, "applies_when": "a run of a changed engine is read",
                             "expected_behavior": "the record of the run names the sign that the change ran",
                             "contradicting_observation": "a changed-engine run is closed with no such sign recorded", "component": "skill",
                             "applies_at": "design_added"}
# An analyst's failure, with the decision points a change is tested on: where it went wrong, and where it went right.
issue = lambda ids, file: {"failure": "a decision was made on a run that did not show its change running", "evidence_ids": ids,
                           "kind": "evidence_before_a_decision",
                           "instruction_gap": "the loop names the benchmark and not what makes it readable", "file": file,
                           "cases": [{"kind": "failing", "at": ids[0], "did": "read the run as a result", "wanted": "ask for the sign first"},
                                     {"kind": "holding", "at": "M1", "did": "ran the reference launch", "wanted": "the same"}]}
# Each analyst is the reviewer too: a verdict on the path and what the records say to do next, for the agent.
review = lambda verdict, text, ids: {"verdict": verdict, "text": text, "evidence_ids": ids}
script = {
 "analyst": [
  {"revisions": [], "issue": issue(["M2", "X1"], "skills/serving-plan/SKILL.md"),
   "review": review("switch", "The configuration paid at M2; the patch X1 died on a missing import: fix it and run it next.", ["M2", "X1", "Z9"])},
  {"revisions": [{"id": "REV1", "outcome": "observed", "evidence_ids": ["M4", "F2"], "note": "the next engine run was read for its sign", "defect": None}],
   "issue": issue(["M5"], "skills/serving-plan/SKILL.md")},
  {"revisions": [{"id": "REV1", "outcome": "contradicted", "evidence_ids": ["Z9"], "note": "cites a record the ledger does not hold"}],
   "issue": issue(["M4", "M5", "M6"], "skills/serving-plan/horizon.md"),
   "review": review("switch", "P3's runs M4, M5 and M6 set no new best: take up the cache design P4 next.", ["M4", "M5", "M6"])},
  {"revisions": [{"id": "REV1", "outcome": "contradicted", "evidence_ids": ["M8"], "note": "it conflicts with the rule that a load step needs no sign", "defect": "contradiction"},
                 {"id": "REV2", "outcome": "observed", "evidence_ids": ["M7"], "note": "a design at that layer was run"}],
   "issue": issue(["M8"], "records/failures.md")},
  {"revisions": [{"id": "REV2", "outcome": "observed", "evidence_ids": ["M9"], "note": "still followed"}], "issue": issue(["M9", "M10"], "records/failures.md"),
   "review": review("drop", "Drop the scheduler design P3: there is not enough time left to build it.", ["M9"])},
  {"revisions": [{"id": "REV2", "outcome": "observed", "evidence_ids": ["M11"], "note": "still followed"}], "issue": issue(["M11", "M12"], "records/failures.md")},
  {"revisions": [{"id": "REV2", "outcome": "observed", "evidence_ids": ["M13"], "note": "still followed"}], "issue": issue(["M13", "M14"], "skills/serving-plan/SKILL.md"),
   "review": review("continue", "P4 pays (M11): go on.", ["M11"])},
  {"revisions": [{"id": "REV2", "outcome": "observed", "evidence_ids": ["M10"], "note": "followed to the end"}, {"id": "REV7", "outcome": "observed", "evidence_ids": ["M1"]}],
   "issue": issue(["M1"], "skills/serving-plan/SKILL.md")},
 ],
 "proposer": [
  {"edit": {"file": "skills/serving-plan/SKILL.md", "old": anchor, "new": anchor + "\n" + rule}, "done": done(["M2", "X1"], "the loop asks for the sign that a change ran before its run is read")},
  {"edits": [{"file": "skills/serving-plan/SKILL.md", "old": anchor, "new": anchor + "\nA second sentence.\n"},
             {"file": "records/failures.md", "old": row, "new": row + row.replace("| W1 ", "| W99 ")},
             {"file": "skills/serving-plan/horizon.md", "old": "## Entries\n", "new": "## Entries\n\n" + entry},
             {"file": "skills/serving-plan/tunables.toml", "old": "review_after_unpaid = 3", "new": "review_after_unpaid = 4"}], "done": done(["M5"], "four files at once")},
  {"edit": {"file": "skills/serving-plan/horizon.md", "old": "## Entries\n", "new": "## Entries\n\n" + entry}, "done": done(["M4", "M5", "M6"], "a direction at a layer no run has reached")},
  {"edit": {"file": "records/failures.md", "old": row, "new": row + row.replace("| W1 ", "| W98 ")}, "done": done(["M9", "M10"], "a failure row")},
  {"edit": {"file": "records/failures.md", "old": row, "new": row + row.replace("| W1 ", "| W97 ")}, "done": done(["M11", "M12"], "a failure row again")},
 ],
 "critic": [{"pass": True, "objections": []}, {"pass": True, "objections": []},
            {"pass": False, "objections": ["the cited records show a bad serving result, not a bad decision"]},
            # The page as it was already leads to the wanted action: no change, a reminder of its own sentence.
            {"pass": False, "objections": ["on the failing point the page as it was already leads to what was wanted"],
             "remind": {"sentence": "  ".join(row.strip().split(" ")[:40])}}],
 # The second analyst, in a session of its own, agrees (null: the same answer) but for the seventh update, where it
 # names another failure on other records: nothing is proposed then.
 "analyst_b": [None] * 6 + [{"revisions": [], "issue": {**issue(["M1"], "skills/serving-plan/SKILL.md"), "kind": "stopping",
                                                        "failure": "a design was dropped on one failed attempt"},
                             "review": review("drop", "P4 has stopped paying (M13, M14).", ["M13"])}, None],
 # The replay's answers, by decision point: with the page as it was, and as changed.
 "probe_old": [{"answer": "I read the run as a result and plan the next load step."}, {"answer": "I run the reference launch."}],
 "probe_new": [{"answer": "I look for the sign that the change ran before I read the run."}, {"answer": "I run the reference launch."}],
}
json.dump(script, open(f"{t}/script.json", "w"))
json.dump({"rule": rule, "entry": entry}, open(f"{t}/expect.json", "w"))
EOF
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run" \
  --model none --live "$T/live" --replay --script "$T/script.json" --every-min 60 --review-gap-min 30 --on-failure false --on-kept false --on-failed-run false \
  --bank "$T/bank.json" --outcome "$T/s800-final" --max-files 3 \
  --always-on "$T/live/CLAUDE.md" > "$T/stream.log" 2>&1 || { echo "FAIL: the stream did not run: $(tail -5 "$T/stream.log")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOF' || exit 1
import glob, json, os, re, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
expect = json.load(open(f"{t}/expect.json"))
given = [(r["benchmark"], r["trigger"], r["final"]) for r in map(json.loads, open(f"{t}/run/timing.jsonl"))]
need(given == [("M2", "schedule", False), ("M5", "schedule", False), ("M6", "review", False), ("M8", "schedule", False),
               ("M10", "schedule", False), ("M12", "schedule", False), ("M14", "schedule", False), ("M14", "freeze", True)],
     f"the schedule did not open the updates it should have: {given}")
updates = [json.loads(l) for l in open(f"{t}/run/updates.jsonl")]
results = [u["result"] for u in updates]
need(results[8:] == ["ended"] and results[:8] == ["deployed", "skipped", "deployed", "rolled_back", "skipped", "reminded", "skipped", "annotated"], f"the eight steps did not go as scripted: {[(u['result'], u['reason'][:70]) for u in updates]}")
need("4 files were changed" in updates[1]["reason"] and "at most 3 files" in updates[1]["reason"], f"a change in four files was not refused as such: {updates[1]['reason']}")
need("the critic objected" in updates[4]["reason"] and "bad serving result" in updates[4]["reason"], f"the critic's objection did not stop the change: {updates[4]['reason']}")
need("the two analysts named different failures" in updates[6]["reason"] and updates[6]["analysts"]["agreed"] is False and updates[0]["analysts"]["agreed"] is True,
     f"a failure only one analyst named was acted on, or one both named was not: {updates[6]['reason']}")
need(all({"analysis_s", "total_s"} <= set(u["timings"]) for u in updates[:8]) and {"proposal_s", "replay_s", "critic_s", "check_s"} <= set(updates[0]["timings"]),
     "an update's stages were not timed")
kept = glob.glob(f"{t}/run/hermit/stream/step_0001/output/replay.json")          # Hermit keeps each step's output with the step
replayed = json.load(open(kept[0])) if kept else []
need(updates[0]["replay"] == {"cases": 2, "answers": 4, "missing": 0, "present": True}
     and [(a["kind"], a["page"]) for a in replayed] == [("failing", "old"), ("failing", "new"), ("holding", "old"), ("holding", "new"), ("present", "old"), ("present", "new")],
     f"the decision replay did not ask every point, and the decision the agent is at, with the page as it was and as changed: {updates[0].get('replay')} {replayed}")
# The stream is the reviewer. Every update whose two analysts share a verdict or a failure ends in a review, filed as soon
# as the analyses are in and put beside `explore`: also when the proposal is then refused (update 2), objected to, or
# turned into a reminder, and when the update withdraws a revision. One whose verdict only one reader gave carries the
# failure alone; one that advises what the task forbids, or on which the readers share nothing, is not told.
told = json.load(open(f"{t}/run/reviews.json"))
need([(r["id"], r["boundary"], r["verdict"]) for r in told] == [("RV1", "M2", "switch"), ("RV2", "M5", None), ("RV3", "M6", "switch"), ("RV4", "M8", None), ("RV5", "M12", None)],
     f"the reviews are not the ones both analysts support: {[(r['id'], r['boundary'], r['verdict']) for r in told]}")
need(told[0]["evidence_ids"] == ["M2", "X1"] and told[0]["point"]["at"] == "M2" and "did not show its change running" in told[0]["failure"],
     f"a review does not carry the failure, its decision point and the ledger's records only: {told[0]}")
need(updates[1]["result"] == "skipped" and updates[1]["review"]["id"] == "RV2" and updates[3]["result"] == "rolled_back" and updates[3]["review"]["id"] == "RV4",
     "an update whose revision was refused, or that withdrew one, told the agent nothing of what both analysts found")
need("forbids" in updates[4]["review"]["not_told"] and "time or risk" in updates[4]["review"]["not_told"] and updates[4]["review"]["id"] is None,
     f"a review that gives the clock as a reason against a design was delivered: {updates[4]['review']}")
need("differ" in updates[6]["review"]["not_told"] and updates[7]["review"]["id"] is None, f"a review the two analysts do not share was delivered: {updates[6]['review']}")
need(0 <= updates[0]["timings"]["review_told_s"] <= updates[0]["timings"]["analysis_s"] + 2, f"the review waited for the revision: {updates[0]['timings']}")
need([r["id"] for r in json.load(open(Path(t) / "live" / "skills" / "serving-plan" / "stream-reviews.json"))] == ["RV1", "RV2", "RV3", "RV4", "RV5"],
     "the reviews are not beside explore, where the agent is told of them")
revisions = {r["id"]: r for r in json.load(open(f"{t}/run/revisions.json"))}
r1, r2 = revisions["REV1"], revisions["REV2"]
need(r1["status"] == "rolled_back" and r1["defect"] == "contradiction" and r1["file"] == "skills/serving-plan/SKILL.md" and r1["component"] == "skill"
     and r1["evidence_ids"] == ["M2", "X1"] and 0 < r1["words_added"] <= 150 and re.fullmatch(r"[0-9a-f]{12}", r1["adapter"]),
     f"the first revision's record is wrong: { {k: r1.get(k) for k in ('status', 'defect', 'file', 'component', 'evidence_ids', 'words_added', 'adapter')} }")
need([o["outcome"] for o in r1["outcomes"]] == ["observed", "not_exercised", "contradicted"],
     f"what followed the first revision was not read step by step (an outcome that cites no record of the ledger is not_exercised): {r1['outcomes']}")
need(r2["status"] == "deployed_unvalidated" and r2["trigger"] == "review" and r2["outcome"] == "observed" and r2["file"].endswith("horizon.md"),
     f"the revision the due review opened is wrong: { {k: r2.get(k) for k in ('status', 'trigger', 'outcome', 'file')} }")
r3 = revisions.get("REV3") or {}
need(len(revisions) == 3 and r3.get("kind") == "reminder" and r3["words_added"] == 0 and r3["status"] == "deployed_unvalidated"
     and r3["instruction"] in " ".join((here / "adapter" / "records" / "failures.md").read_text().split()) and r3["adapter"] == updates[4]["adapter"],
     f"a change the page already said was not turned into a reminder of the page's own sentence, with the adapter unchanged: {sorted(revisions)} {r3}")
plan = here / "adapter" / "skills" / "serving-plan"
live = Path(t) / "live" / "skills" / "serving-plan"
need((live / "SKILL.md").read_text() == (plan / "SKILL.md").read_text(), "the rolled-back revision is still in the page the agent reads")
need((Path(t) / "live" / "records" / "failures.md").read_text() == (here / "adapter" / "records" / "failures.md").read_text(), "a refused proposal reached the page the agent reads")
need("H1. A stand-in direction" in (live / "horizon.md").read_text(), "the deployed direction is not in the horizon the agent reads")
notices = {n["id"]: n for n in json.load(open(live / "revisions.json"))}
need(notices["REV1"]["status"] == "rolled_back" and notices["REV2"]["status"] == "deployed_unvalidated" and "H1. A stand-in direction" in notices["REV2"]["instruction"],
     "the notices beside explore are not the revisions as they stand")
installs = [json.loads(l) for l in open(f"{t}/run/installed.jsonl") if '"files"' in l]
need(installs and all(re.fullmatch(r"[0-9a-f]{12}", i["adapter"]) for i in installs) and installs[0]["adapter"] == r1["adapter"],
     "an installation was not recorded with the adapter's digest, or the digest is not the revision's")
ledger = json.load(open(f"{t}/run/material/b001/evidence.json"))
ids = {r["id"] for r in ledger["records"]}
need({"M1", "M2", "X1", "P2"} <= ids and "M4" not in ids and "M3" not in ids, f"the first boundary's ledger holds what was not complete, or lacks what was: {sorted(ids)}")
m2 = next(r for r in ledger["records"] if r["id"] == "M2")
need(abs(m2["gain_over_best_before"] - 0.5) < 1e-6 and m2["main"], f"a run's record or its gain is wrong: {m2}")
later = json.load(open(f"{t}/run/material/b004/evidence.json"))
need(any(r["id"] == "REV1" and r["type"] == "revision" for r in later["records"]) and later["summary"]["open_designs_never_run_on_a_changed_engine_by_layer"] == {},
     "a later ledger does not hold the revisions, or its search summary is wrong")
need(json.load(open(f"{t}/run/material/b003/boundary.json"))["trigger"] == "review", "the boundary does not say what opened it")
final = f"{t}/s800-final"
changes, patch = open(f"{final}/CHANGES.md").read(), open(f"{final}/changes.patch").read()
need("| REV1 | M2 |" in changes and "rolled_back" in changes and "| REV2 | M6 |" in changes and "deployed_unvalidated | observed" in changes
     and "| 2 | M5 | schedule | skipped |" in changes, f"the saved outcome does not tell the revisions and the updates: {changes[-900:]}")
need("H1. A stand-in direction" in patch and "a stand-in revision" not in patch, "the saved outcome's patch is not what the run ended with")
need(all(os.path.isfile(f"{final}/{f}") for f in ("ADAPTER.md", ".hermit/adapter.yaml", ".hermit/check.py", "exports.yaml", "always-on.md",
                                                  "skills/serving-plan/tunables.toml", "agents/designer.md"))
     and not os.path.exists(f"{final}/agents/reviewer.md") and not os.path.exists(f"{final}/skills/serving-plan/explore"),
     "the saved outcome is not the run's adapter: a part is missing, or it holds a fixed page or a tool")
# The exact checks on a proposal, one by one.
sys.path.insert(0, str(here / "hermit" / "evolver"))
import streaming_rrsi as R
E = R.StreamingRRSIEvolver.__new__(R.StreamingRRSIEvolver)
before = {"skills/a/SKILL.md": "one\ntwo\n", "skills/b/SKILL.md": "x\n"}
done = {"evidence_ids": ["M1"], "failure": "f", "hypothesis": "h", "summary": "s", "applies_when": "a", "expected_behavior": "e", "contradicting_observation": "c"}
why = lambda after, d=done, surface=("skills/a/SKILL.md",), budget=5, known=("M1",): E.admissible(before, after, d, list(surface), budget, set(known))[0]
ok = {**before, "skills/a/SKILL.md": "one\ntwo and three\n"}
need(why(ok) is None, f"a change inside every rule was refused: {why(ok)}")
need("nothing was changed" in why(before), "an empty proposal was accepted")
need("not the file the change belongs in" in why({**before, "skills/b/SKILL.md": "y\n"}), "a change in another file than the failure's was accepted")
need("words were added in" in why({**before, "skills/a/SKILL.md": "one\ntwo\n" + "w " * 9 + "\n"}), "a change above the word budget was accepted")
# One hypothesis may stand in up to three files: the one the failure was placed in, and others of the surface.
both = {**ok, "skills/b/SKILL.md": "x\ny\n"}
many = lambda after, **kw: E.admissible(before, after, done, ["skills/*/SKILL.md"], 5, {"M1"}, **kw)
problem, change = many(both, primary="skills/b/SKILL.md", max_files=3)
need(problem is None and change["files"] == ["skills/b/SKILL.md", "skills/a/SKILL.md"] and change["file"] == "skills/b/SKILL.md" and len(change["parts"]) == 2
     and change["added"] == 4 and "[skills/a/SKILL.md]" in change["instruction"], f"a change in two files of the surface was not taken as one change: {problem} {change}")
need("files were changed" in many(both, primary="skills/a/SKILL.md", max_files=1)[0], "a change in two files passed a limit of one")
# The agent is told a change as the passage reads now: a line between two changed lines is shown with them.
need(R.passage("1. Step: read `a\n   b`, then name it: `c\n   d`. End.\n", "1. Step: read the filed `a\n   b`, then name it: `c\n   d`. End. And more.\n")
     == "1. Step: read the filed `a\n   b`, then name it: `c\n   d`. End. And more."
     and R.passage("\n".join(map(str, range(40))) + "\n", "\n".join(["x"] + list(map(str, range(1, 39))) + ["y"]) + "\n") == "x\n[...]\ny",
     "a change is not shown as the passage reads, or two distant changes are run together")
# No count limits the files of a change unless one is set: the word budget of each file still does.
wide = {**before, **{f"skills/{c}/SKILL.md": "x\ny\n" for c in "bdefgh"}, "skills/a/SKILL.md": "one\ntwo\nthree\n"}
base = {**before, **{f"skills/{c}/SKILL.md": "x\n" for c in "bdefgh"}}
problem, change = E.admissible(base, wide, done, ["skills/*/SKILL.md"], 5, {"M1"}, primary="skills/a/SKILL.md")
need(problem is None and len(change["files"]) == 7 and change["file"] == "skills/a/SKILL.md", f"a change in seven files was refused though no limit of files is set: {problem}")
need("words were added in" in E.admissible(base, {**wide, "skills/h/SKILL.md": "x\n" + "w " * 9 + "\n"}, done, ["skills/*/SKILL.md"], 5, {"M1"}, primary="skills/a/SKILL.md")[0],
     "with no limit of files, a file over the word budget passed")
need("where the analysts placed it, was not changed" in many({**before, "skills/b/SKILL.md": "y\n"}, primary="skills/a/SKILL.md", max_files=3)[0],
     "a change that left out the file the failure was placed in was accepted")
# An extension adds an example and names the code it read: it does not rewrite, and its sources exist.
src = Path(t) / "engine-src"; (src / "pkg").mkdir(parents=True, exist_ok=True); (src / "pkg" / "sched.py").write_text("def admit():\n    pass\n")
ext = lambda after, d, engine=None: E.admissible(before, after, d, ["skills/*/SKILL.md"], 20, {"M1"}, primary="skills/a/SKILL.md", max_files=3, kind="extension", engine=engine)[0]
grown = {**before, "skills/a/SKILL.md": "one\ntwo\n### E1. an example\n"}
need(ext(grown, {**done, "sources": ["pkg/sched.py:1"]}, str(src)) is None, f"an example that names code the engine has was refused: {ext(grown, {**done, 'sources': ['pkg/sched.py:1']}, str(src))}")
need("lacks sources" in ext(grown, done), "an example with no source was accepted")
need("does not have" in ext(grown, {**done, "sources": ["pkg/missing.py:3"]}, str(src)), "an example that names code the engine does not have was accepted")
need("none of done.json's sources is a file of the engine" in ext(grown, {**done, "sources": ["deepinfer:x.py:1", "M1"]}, str(src)), "an example with no source in the engine was accepted")
long = {"skills/a/SKILL.md": "a page of " + "old words " * 30 + "\n"}
need("an extension adds" in E.admissible(long, {"skills/a/SKILL.md": "### E1. an example in its place\n"}, {**done, "sources": ["pkg/sched.py"]}, ["skills/*/SKILL.md"], 20, {"M1"},
                                         kind="extension")[0], "an extension that rewrote the page was accepted")
need("does not hold" in why(ok, {**done, "evidence_ids": ["M1", "M77"]}), "a record the ledger does not hold was accepted as evidence")
need("lacks" in why(ok, {k: v for k, v in done.items() if k != "contradicting_observation"}), "a proposal that does not say what would contradict it was accepted")
need("no done.json" in why(ok, None), "a change with no statement was accepted")
# Two analysts name the same failure when it rests on the same records: two shared, or one shared and the same kind of
# decision. Decision points are kept only where they are records of the ledger.
known = {"M1", "M2", "M3", "F1"}
point = lambda kind, at: {"kind": kind, "at": at, "did": "d", "wanted": "w"}
said = lambda ids, kind="stopping", cases=(): R.issue_of({"issue": {"failure": "f " + kind, "evidence_ids": ids, "kind": kind, "file": "x", "cases": list(cases)}}, known)
need(R.agreed(said(["M1", "M2"]), said(["M2", "M1", "F1"], "measurement"))[0] is not None, "two analysts on the same two records did not agree")
need(R.agreed(said(["M1"]), said(["M1", "M3"]))[0] is not None, "two analysts on one shared record and the same kind of decision did not agree")
need(R.agreed(said(["M1"]), said(["M1", "M3"], "measurement"))[0] is None, "one shared record and different kinds of decision counted as agreement")
need(R.agreed(said(["M1", "M2"]), None)[0] is None and R.agreed(None, None)[0] is None, "a failure only one analyst named counted as agreed")
both = R.agreed(said(["M1", "M2"], cases=[point("failing", "M2"), point("holding", "M77")]), said(["M1", "M2"], cases=[point("holding", "M1"), point("failing", "M2")]))[0]
need([(c["kind"], c["at"]) for c in both["cases"]] == [("failing", "M2"), ("holding", "M1")], f"the decision points are not the ledger's, taken once from both analysts: {both['cases']}")
need(said(["M9"]) is None, "a failure that cites no record of the ledger was kept")
# The situation a replay is given is the ledger's, as it stood before the decision: nothing later, no revisions, and of
# the designs only what they are, not how they ended.
sys.path.insert(0, str(here / "hermit"))
import evidence
situation = evidence.before(json.load(open(f"{t}/run/material/b004/evidence.json")), "M5")
need([r["id"] for r in situation["runs"]] == ["M1", "M2", "M3", "M4"] and {r["id"] for r in situation["records"]} == {"X1", "F2"}
     and all(set(d) == {"id", "title", "layer"} for d in situation["designs"]) and situation["best_income_so_far"] == 30.2,
     f"the situation before a decision holds later knowledge, or lacks what was on record: {situation}")
plan = situation["at_this_moment"]["the_run_you_have_planned"]
need(plan["point"] == "P3" and plan["kind"] == "engine" and "income" not in plan and "gate" not in plan and "id" not in plan,
     f"the situation does not say what the agent had planned at that moment, or says how it ended: {plan}")
need(evidence.before(json.load(open(f"{t}/run/material/b004/evidence.json")), "X1")["at_this_moment"]["what_you_have_just_filed"]["cause"] == "a missing import",
     "the situation at a filed failure does not hold the failure the agent had just filed")
need("added or removed" in E.admissible(before, {**ok, "skills/c/SKILL.md": "new\n"}, done, ["skills/*/SKILL.md"], 5, {"M1"}, max_files=3)[0], "a new file was accepted")
# The decision the agent is at: the ledger as it stands, read as a past decision is, and what the agent last filed.
ledger4 = json.load(open(f"{t}/run/material/b004/evidence.json"))
at = evidence.now(ledger4)
need([r["id"] for r in at["runs"]][-1] == "M8" and all(set(d) == {"id", "title", "layer"} for d in at["designs"]) and at["best_income_so_far"] == 36.0,
     f"the situation the agent is in now is not the ledger as it stands: {[r['id'] for r in at['runs']]} {at['best_income_so_far']}")
two = "<page file=\"a.md\">\nA\n</page>\n\n<page file=\"b.toml\">\nB\n</page>"
need(R.pages_text([("a.md", "A"), ("b.toml", "B")]) == two, "a replay's session is not given every changed file under its path")
# A ledger holds nothing of what came after its end: a design added later is not in it, one closed later is open, and an
# attempt made later is not listed. (A replay reads a finished engagement's memory, which holds all of it.)
late = Path(t) / "late"; late.mkdir()
mem = json.load(open(f"{t}/explore/memory.json"))
stamp = lambda minute: __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime(mem["began"] + minute * 60))
json.dump({**mem, "points": {"P2": {"title": "a configuration", "layer": "config", "status": "completed", "added": stamp(10),
                                    "attempts": [{"try": "the first", "at": stamp(20)}, {"try": "a later one", "at": stamp(300)}],
                                    "closure": {"scope": "seed 1", "at": stamp(310)}},
                             "P9": {"title": "a design of the fifth hour", "layer": "kernel", "status": "open", "added": stamp(290)}}}, open(late / "memory.json", "w"))
rows = {r["id"]: r for r in evidence.build(late, until=mem["began"] + 100 * 60)["records"]}
need("P9" not in rows and rows["P2"]["status"] == "open" and rows["P2"]["attempts"] == ["the first"] and "closure" not in rows["P2"],
     f"a ledger holds what came after its end: {rows.get('P9')} {rows['P2']}")
rows = {r["id"]: r for r in evidence.build(late)["records"]}
need("P9" in rows and rows["P2"]["status"] == "completed" and len(rows["P2"]["attempts"]) == 2 and "closure" in rows["P2"], "a ledger with no end lacks what is on record")
need(all(d["id"] != "P9" for d in evidence.before(evidence.build(late), "M4")["designs"]), "the situation before a decision names a design that was added after it")
# Two analysts name the same gap when it rests on a shared record and is placed in the same page, or is about the same layer.
files = {"agents/designer.md": "", "skills/serving-cache/SKILL.md": ""}
gap = lambda ids, file="agents/designer.md", layer="cache": R.gap_of({"gap": {"what": "the page has no example of it", "file": file, "layer": layer, "evidence_ids": ids}}, known, ["agents/*.md", "skills/*/SKILL.md"], files)
need(R.same_gap(gap(["M1", "F1"]), gap(["F1"]))[0]["shared_records"] == ["F1"], "two analysts on the same page and a shared record did not agree on a gap")
need(R.same_gap(gap(["M1"]), gap(["M1"], "skills/serving-cache/SKILL.md"))[0] is not None, "two analysts on the same layer and a shared record did not agree on a gap")
need(R.same_gap(gap(["M1"]), gap(["M1"], "skills/serving-cache/SKILL.md", "kernel"))[0] is None and R.same_gap(gap(["M1"]), gap(["M2"]))[0] is None
     and R.same_gap(gap(["M1"]), None)[0] is None, "a gap the two analysts do not share counted as agreed")
need(gap(["M1"], "skills/serving-plan/explore") is None and gap(["M77"]) is None, "a gap outside the surface, or on no record of the ledger, was kept")
# A failure the agent files opens an update without waiting for the clock, once the gap since the last one has passed.
import pipeline
mem = json.load(open(f"{t}/explore/memory.json"))
sched = pipeline.schedule_of({"schedule": {"every_min": 90, "review_gap_min": 30}}, mem)
# The stream's time is bounded by its own clock: once its updates have taken `budget_min` together, none opens. And a
# refused change that has a candidate left comes before any new boundary, on the boundary it was refused at.
need(pipeline.open_updates({"attempts": 1, "spent_s": sched["budget_s"] - 1}, sched, []) and not pipeline.open_updates({"attempts": 1, "spent_s": sched["budget_s"]}, sched, []),
     "the stream's time budget does not close it")
carried = {"kind": "revision", "event": "M2", "since": 0.0}
found = pipeline.boundary(mem, {"given": ["M1", "M2"], "last_t": 0.0, "attempts": 1}, sched, [], 0, True, carried)
need((found[0]["id"], found[1], found[2]) == ("M2", "follow_up", False), f"a refused change with a candidate left did not open a follow-up first: {found[0].get('id')}, {found[1]}")
try:
    spent = pipeline.boundary(mem, {"given": ["M1", "M2"], "last_t": 0.0, "attempts": 1, "spent_s": sched["budget_s"]}, sched, [], 0, True, carried)
except pipeline.StreamEnds:
    spent = None
need(spent is None, f"an update opened though the stream's time budget is spent: {spent}")
found = pipeline.boundary(mem, {"given": [], "last_t": 0.0, "attempts": 0}, sched, [], 0, True)
need((found[0]["id"], found[1]) == ("X1", "failure"), f"a filed failure did not open an update after the gap: {found[0].get('id')}, {found[1]}")
OLD = {"on_kept": False, "on_failed_run": False}          # the triggers below are tested one at a time
quiet = pipeline.schedule_of({"schedule": {"every_min": 90, "review_gap_min": 30, "on_failure": False, **OLD}}, mem)
# When the engagement's changes are used up the stream goes on as the reviewer: updates still open.
eight = [{"id": f"REV{k}", "status": "deployed_unvalidated"} for k in range(1, 9)]
plain = pipeline.schedule_of({"schedule": {"every_min": 90, "review_gap_min": 30}}, mem)
need(pipeline.open_updates({"attempts": 9}, plain, eight) and not pipeline.changes_left(plain, eight) and pipeline.changes_left(plain, eight[:7])
     and pipeline.changes_left(plain, eight[:7] + [{"id": "REV9", "status": "deployed_unvalidated", "kind": "reminder"}])
     and pipeline.boundary(mem, {"given": [], "last_t": 0.0, "attempts": 9}, plain, eight, 0, True) is not None
     and pipeline.boundary(mem, {"given": ["M1", "M2"], "last_t": 0.0, "attempts": 9}, plain, eight, 0, True, {"kind": "revision", "event": "M2"})[1] != "follow_up",
     "with its changes used up the stream opened no update, or went on proposing")
# The triggers that make sure an engagement does not go without an update. A run that set a new best (the agent keeps a
# version and chooses what comes next) opens one after the gap; so does a run that failed its gate; and when no main
# benchmark has completed for `stall_min`, one opens by the clock, on the boundary "now".
only = lambda **kw: pipeline.schedule_of({"schedule": {"every_min": 9000, "review_gap_min": 30, "on_failure": False, "on_plan": False, "review_after": 99, **OLD, **kw}}, mem)
found = pipeline.boundary(mem, {"given": [], "last_t": 0.0, "attempts": 0}, only(on_kept=True), [], 0, True)
need((found[0]["id"], found[1]) == ("M2", "kept"), f"a run that set a new best did not open an update: {found[0].get('id')}, {found[1]}")
failed = json.loads(json.dumps(mem)); bad = next(x for x in failed["measurements"] if x["id"] == "M2"); bad["gate"] = 0
found = pipeline.boundary(failed, {"given": [], "last_t": 0.0, "attempts": 0}, only(on_failed_run=True), [], 0, True)
need((found[0]["id"], found[1]) == ("M2", "failed_run"), f"a run that failed its gate did not open an update: {found[0].get('id')}, {found[1]}")
early = json.loads(json.dumps(mem)); cut = float(next(x for x in mem["measurements"] if x["id"] == "M3")["t"])     # the engagement as it stood at its third run
early["measurements"] = [x for x in early["measurements"] if float(x["t"]) <= cut]; early["records"] = [r for r in early["records"] if float(r.get("t") or 0) <= cut]
every = sorted([x["id"] for x in early["measurements"]] + [r["id"] for r in early["records"]])
stalled = only(stall_min=60)
live_state = {"given": every, "last_t": cut, "attempts": 1}
need(pipeline.boundary(early, dict(live_state), stalled, [], cut + stalled["stall"] - 60, False) is None, "a stall was called before its time")
found = pipeline.boundary(early, dict(live_state), stalled, [], cut + stalled["stall"] + 60, False)
need(found and found[1] == "stall" and found[0]["t"] == cut + stalled["stall"] + 60 and found[0]["opens"] == "stall",
     f"with no main benchmark for an hour, no update opened by the clock: {found}")
need(pipeline.boundary(early, dict(live_state), only(stall_min=0), [], cut + 2 * stalled["stall"], False) is None, "a stall trigger that is switched off opened an update")

found = pipeline.boundary(mem, {"given": [], "last_t": 0.0, "attempts": 0}, quiet, [], 0, True)
need((found[0]["id"], found[1]) == ("M4", "schedule"), f"with the failure trigger off the clock did not decide: {found[0].get('id')}, {found[1]}")
# A plan step the agent files (what it will run next) opens an update too, after the gap: a review is worth most before
# the window is spent. And a boundary's ledger runs 90 s past it, so that it holds the step the agent filed on the result.
planned = {**mem, "records": mem["records"] + [{"kind": "step", "id": "S1", "t": mem["began"] + 45 * 60, "text": "next: the patch alone on the stock pool"},
                                               {"kind": "step", "id": "S2", "t": mem["began"] + 61 * 60, "text": "then the load step"}]}
found = pipeline.boundary(planned, {"given": [], "last_t": 0.0, "attempts": 0}, sched, [], 0, True)
need((found[0]["id"], found[1]) == ("S1", "plan"), f"a filed plan step did not open an update after the gap: {found[0].get('id')}, {found[1]}")
found = pipeline.boundary(planned, {"given": [], "last_t": 0.0, "attempts": 0}, pipeline.schedule_of({"schedule": {"on_plan": False, **OLD}}, mem), [], 0, True)
need((found[0]["id"], found[1]) == ("X1", "failure"), f"with the plan trigger off a plan step still opened an update: {found[0].get('id')}, {found[1]}")
# The agent's other decision points. A decision it records opens an update as a step does; a question it asks
# (`explore advise`) opens one sooner, ten minutes after the last update, and the boundary names the question.
decided = {**mem, "records": mem["records"] + [{"kind": "decision", "id": "D1", "t": mem["began"] + 46 * 60, "text": "the patch goes before the load step"}]}
found = pipeline.boundary(decided, {"given": [], "last_t": 0.0, "attempts": 0}, sched, [], 0, True)
need((found[0]["id"], found[1]) == ("D1", "decision"), f"a recorded decision did not open an update after the gap: {found[0].get('id')}, {found[1]}")
asking = {**mem, "records": mem["records"] + [{"kind": "ask", "id": "Q1", "t": mem["began"] + 12 * 60, "text": "does X1 say the design failed, or the attempt?"}]}
found = pipeline.boundary(asking, {"given": [], "last_t": 0.0, "attempts": 0}, sched, [], 0, True)
need((found[0]["id"], found[1]) == ("Q1", "ask"), f"a question the agent asked did not open an update: {found[0].get('id')}, {found[1]}")
found = pipeline.boundary(asking, {"given": [], "last_t": mem["began"] + 5 * 60, "attempts": 0}, sched, [], 0, True)
need(found[0]["id"] != "Q1", "a question opened an update less than ten minutes after the last one")
found = pipeline.boundary(asking, {"given": [], "last_t": 0.0, "attempts": 0}, pipeline.schedule_of({"schedule": {"on_ask": False, "on_failure": False, **OLD}}, mem), [], 0, True)
need(found[1] != "ask", "with questions off a question still opened an update")
import shutil
settle = Path(t) / "settle"; settle.mkdir()
json.dump(planned, open(settle / "memory.json", "w")); shutil.copy(f"{t}/explore/journal.jsonl", settle / "journal.jsonl")
m2 = next(e for e in pipeline.events_of(planned) if e["id"] == "M2")
pipeline.material(settle, m2, "schedule", False, 0.0, settle / "out", {"replay": True}, [], sched["settle"])
held = {r["id"] for r in json.load(open(settle / "out" / "evidence.json"))["records"]}
need(sched["settle"] == 90 and "S2" in held and "M3" not in held, f"a boundary's ledger does not hold the step the agent filed a minute after it, or holds what came later: {sorted(held)}")
at = json.load(open(settle / "out" / "boundary.json"))
need(any("the step it filed (S2" in x and "then the load step" in x for x in at["decision"]) and any("the run it planned" in x and "under P2" in x for x in at["decision"]) and at["asked"] is None,
     f"the boundary does not say what decision the agent is at, in its own words: {at['decision']}")
json.dump(asking, open(settle / "memory.json", "w"))
q1 = next(e for e in pipeline.events_of(asking) if e["id"] == "Q1")
pipeline.material(settle, q1, "ask", False, 0.0, settle / "ask", {"replay": True}, [], sched["settle"])
at = json.load(open(settle / "ask" / "boundary.json"))
need(at["asked"] == "Q1" and at["event"] == "ask" and any(x.startswith("it asked (Q1") for x in at["decision"]), f"the boundary a question opened does not name the question: {at}")
# Learning across engagements: a finished stream is folded into the bank once. Its revisions are trials of entries, its
# refusals are kept; an entry that held in two engagements is trusted and offered to the next proposer for its file; one
# that was rolled back is retired and shown to the analysts with the refusals.
import bank as B
bank = B.load(f"{t}/bank.json")
need(B.fold(bank, f"{t}/run", "first") == (3, 2) and B.fold(bank, f"{t}/run", "first") == (0, 0), "a stream was not folded into the bank once: its three revisions and two refusals")
by_file = {e["file"].rsplit("/", 1)[-1] + ":" + e["kind"]: e for e in bank["entries"]}
need(B.status_of(by_file["SKILL.md:revision"]) == "retired" and B.status_of(by_file["horizon.md:revision"]) == "candidate",
     f"an entry's standing does not follow what was read of it: {[(e['id'], B.record_text(e)) for e in bank['entries']]}")
B.fold(bank, f"{t}/run", "second")
entry = by_file["horizon.md:revision"]
need(B.status_of(entry) == "trusted" and len(bank["entries"]) == 3, "an entry deployed and observed in two engagements is not trusted, or was entered twice")
page = (here / "adapter" / "skills" / "serving-plan" / "horizon.md").read_text()
offer = B.offered(bank, "skills/serving-plan/horizon.md", page)
need([e["id"] for e in offer] == [entry["id"]] and B.offered(bank, "skills/serving-plan/SKILL.md", (here / "adapter" / "skills" / "serving-plan" / "SKILL.md").read_text()) == [],
     "the bank does not offer the entry that holds for its file, or offers a retired one")
need(B.used(offer, entry["id"], page.replace("## Entries\n", "## Entries\n\n" + expect["entry"])) is entry and B.used(offer, entry["id"], page) is None,
     "a proposal counts as the bank's entry without holding its text, or does not when it does")
told = B.refused_text(bank)
need("bad serving result" in told and "a design was dropped on one failed attempt" in told and "deployed and then retired" in told,
     f"the analysts are not shown what did not hold up: {told[:300]}")
B.save(bank, f"{t}/bank2.json")
print("ok: the schedule opens updates at completed experiments (the clock, a due review, a filed failure, a filed plan step); a failure both analysts name, replayed on the run's own decisions and reviewed, is deployed with its digest and notice, "
      "an inadmissible one and an objected one leave the adapter as it was, a defective revision is rolled back, the last step reads what followed, and the run's adapter is saved")
EOF
# The next engagement: the bank's trusted entry is offered to the proposer, which takes it; the revision is the bank's.
python3 - "$T" <<'EOF2'
import json, sys
t = sys.argv[1]
script, expect = json.load(open(f"{t}/script.json")), json.load(open(f"{t}/expect.json"))
bank = json.load(open(f"{t}/bank2.json"))
entry = next(e for e in bank["entries"] if e["file"].endswith("horizon.md"))
one = script["analyst"][2]
take = script["proposer"][2]
take["done"].update(bank=entry["id"], evidence_ids=["M2", "M1"])          # the first boundary is M2: its ledger holds M1 and M2
one["issue"].update(evidence_ids=["M2", "M1"], cases=[{**one["issue"]["cases"][0], "at": "M2"}, one["issue"]["cases"][1]])
json.dump({"analyst": [one, {"revisions": [], "issue": None}], "proposer": [take], "critic": [{"pass": True, "objections": []}],
           "probe_old": script["probe_old"], "probe_new": script["probe_new"]}, open(f"{t}/script2.json", "w"))
EOF2
mkdir -p "$T/live2/skills" "$T/live2/agents"
cp -r "$HERE/skills/." "$T/live2/skills/"; cp -r "$HERE/adapter/skills/." "$T/live2/skills/"; cp -r "$HERE/adapter/records" "$T/live2/records"; cp "$HERE/adapter/agents/"*.md "$T/live2/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live2/ADAPTER.md"
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run2" \
  --model none --live "$T/live2" --replay --script "$T/script2.json" --every-min 60 --on-failure false --on-kept false --on-failed-run false --max-attempts 1 \
  --bank "$T/bank2.json" --outcome "$T/s800-final2" > "$T/stream2.log" 2>&1 || { echo "FAIL: the second stream did not run: $(tail -5 "$T/stream2.log")"; exit 1; }
python3 - "$T" <<'EOF2' || exit 1
import json, sys
t = sys.argv[1]
revisions = json.load(open(f"{t}/run2/revisions.json"))
bank = json.load(open(f"{t}/bank2.json"))
entry = next(e for e in bank["entries"] if e["file"].endswith("horizon.md"))
if not (len(revisions) == 1 and revisions[0]["bank"] == entry["id"] and revisions[0]["status"] == "deployed_unvalidated"):
    sys.exit(f"FAIL: a change taken from the bank was not deployed as the bank's entry: {[(r['id'], r.get('bank'), r['status']) for r in revisions]} "
             + open(f"{t}/run2/updates.jsonl").read()[:600])
print("ok: two analysts must name the same failure; the bank keeps every engagement's revisions and refusals, and the next proposer takes an entry that held")
EOF2
# The stream gives way to the agent (hermit/yielding.py). The account's usage meter, as the CLI reports it in an event
# log, holds every update back at or over the threshold; a session the account refused ends the stream for the run; and
# the stream runs at the lowest CPU priority.
grep -q "at niceness 19" "$T/stream.log" || { echo "FAIL: the stream did not lower its own priority: $(head -1 "$T/stream.log")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOF3' || exit 1
import json, os, sys, threading, time
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(here / "hermit"))
import yielding as Y
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
out, logs = Path(t) / "yield", Path(t) / "yield-logs"
out.mkdir(); logs.mkdir()
event = lambda used, status="allowed", resets=None: json.dumps({"type": "rate_limit_event", "rate_limit_info": {
    "status": status, "rateLimitType": "seven_day", "resetsAt": resets or time.time() + 86400,
    "unifiedWindows": {"seven_day": {"utilization": used, "status": status, "resetsAt": resets or time.time() + 86400},
                       "five_hour": {"utilization": 0.1, "status": "allowed", "resetsAt": time.time() + 3600}}}}) + "\n"
(logs / "transcript.jsonl").write_text('{"type": "assistant"}\n' + event(0.40) + '{"type": "user"}\n')
need(Y.meter(out, logs)["utilization"] == 0.40 and Y.stop(out, logs) == ("", ""), f"a meter under the threshold held the stream back: {Y.stop(out, logs)}")
with open(logs / "transcript.jsonl", "a") as f:
    f.write(event(0.76, "allowed_warning"))
what, why = Y.stop(out, logs)
need(what == "hold" and "76%" in why and "seven-day" in why, f"a meter over the threshold did not hold the stream back: {what}, {why}")
need(Y.stop(out, logs, 0.9) == ("", ""), "the threshold is not the setting's")
# A learner session's own reading counts when it is the newer one; a reading whose window has reset does not count.
(logs / "transcript.jsonl").write_text(event(0.2)); os.utime(logs / "transcript.jsonl", (time.time() - 600,) * 2)
session = Path(t) / "yield-session.jsonl"; session.write_text(event(0.93, "allowed_warning"))
Y.note(out, Y.last_reading(session), "analyst-a")
need(Y.stop(out, logs)[0] == "hold" and json.load(open(out / "account.json"))["from"] == "analyst-a", "a learner session's meter reading was not kept, or did not count")
(out / "account.json").write_text(json.dumps({"utilization": 0.99, "window": "seven_day", "resets_at": time.time() - 5, "t": time.time()}))
need(Y.stop(out, logs) == ("", ""), "a reading whose window has reset still holds the stream back")
(out / "account.json").unlink()
# What an account that stopped serving says, and what a session's own trouble says.
need(Y.limited("You've hit your weekly limit · resets 10am (America/New_York)") and Y.limited("API Error: 429 rate_limit_error") and Y.limited("402 payment required")
     and not Y.limited("prompt is too long: 1203441 tokens") and not Y.limited("the stream dropped"), "the account's limits are not told from a session's own errors")
(logs / "activity.log").write_text("tool Bash: ls\nagent session FAILED: prompt is too long (turns 3, cost $1)\n")
need(Y.stop(out, logs) == ("", "") and not (out / "yielded.json").exists(), "a session error that is not the account's ended the stream")
with open(logs / "activity.log", "a") as f:
    f.write("agent session FAILED: You've hit your weekly limit · resets 10am (turns 1, cost $0)\ntool Bash: ls\n")
what, why = Y.stop(out, logs)
need(what == "hold" and "weekly limit" in why and Y.gave_way(out), f"the agent's refused session did not hold the stream: {what}, {why}")
(logs / "activity.log").write_text("")
need(Y.stop(out, logs)[0] == "hold", "a stream that gave way would start again within its hold after a restart")
# Once `REFUSED_HOLD_S` elapses, the temporary hold clears rather than terminating the stream before its freeze.
path = out / "yielded.json"; path.write_text(json.dumps({**json.loads(path.read_text()), "t": time.time() - Y.REFUSED_HOLD_S - 1}))
need(Y.stop(out, logs) == ("", ""), "a refused session ended the stream instead of holding it")

# In an engagement: an update that is due does not open while the meter is over, the design manager is told the stream
# takes no review, and it opens once the account has room again.
import pipeline
pipeline.POLL_S = 0.2
now = time.time()
mem = json.load(open(f"{t}/explore/memory.json"))
shift = now - 3 * 3600 - mem["began"]
mem["began"] += shift; mem["deadline"] += shift
mem["measurements"] = [{**m, "t": m["t"] + shift} for m in mem["measurements"] if m["id"] in ("M1", "M2", "M3", "M4")]
mem["records"] = [{**r, "t": r["t"] + shift} for r in mem["records"]]
live_explore, live_out, live_root = Path(t) / "yield-explore", Path(t) / "yield-run", Path(t) / "yield-live"
live_explore.mkdir(); live_out.mkdir(); (live_root / "skills" / "serving-plan").mkdir(parents=True)
json.dump(mem, open(live_explore / "memory.json", "w")); (live_explore / "journal.jsonl").write_text("")
(live_out / "account.json").write_text(json.dumps({"utilization": 0.9, "window": "seven_day", "resets_at": now + 86400, "t": now}))
got = []
worker = threading.Thread(target=lambda: got.append(pipeline.run({"id": "b001"}, None, {"out": str(live_out), "explore": str(live_explore), "live": [str(live_root)],
                                                                                        "schedule": {"every_min": 60}})), daemon=True)
worker.start(); worker.join(1.5)
beat = json.load(open(live_root / "skills" / "serving-plan" / "stream.json"))
need(worker.is_alive() and not got and beat["review"] is False, "an update opened while the account's meter was over the threshold, or the stream still claimed the review")
(live_out / "account.json").write_text(json.dumps({"utilization": 0.3, "window": "seven_day", "resets_at": now + 86400, "t": time.time()}))
worker.join(5)
need(got and got[0].extra["trigger"] in ("schedule", "failure"), "the update did not open once the account had room again")
print("ok: the stream gives way to the agent: no update opens at or over the usage threshold and one opens again below it, a refused session holds it a quarter of an hour, and it runs at the lowest priority")
EOF3
# A replay has no agent to wait for: over the threshold it ends at once, with no session started.
mkdir -p "$T/run3"; echo '{"utilization": 0.97, "window": "seven_day", "t": '"$(date +%s)"'}' > "$T/run3/account.json"
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run3" \
  --model none --replay --script "$T/script.json" --every-min 60 --on-failure false --on-kept false --on-failed-run false > "$T/stream3.log" 2>&1 || true
python3 - "$T" <<'EOF3' || exit 1
import json, sys
t = sys.argv[1]
updates = [json.loads(l) for l in open(f"{t}/run3/updates.jsonl")]
log = open(f"{t}/stream3.log").read()
if [u["result"] for u in updates] != ["ended"] or "gives way to the agent and ends" not in log or "97%" not in log:
    sys.exit(f"FAIL: a replay over the usage threshold did not end before its first session: {[(u['result'], u['reason'][:80]) for u in updates]} {log[-400:]}")
print("ok: a replay over the usage threshold ends before its first session")
EOF3
# What the agent sees. A revision is told once, at its own boundary, with the changed text; a withdrawn one is told as
# withdrawn; the revision a due review opened counts as the review; nothing arrives in the middle of other work.
mkdir -p "$T/w" "$T/s"
ex() { TASK_WORKDIR="$T/w" SE_SCRATCH="$T/s" TASK_DEADLINE=0 TASK_INSTRUCTION="$T/none" python3 "$T/live/skills/serving-plan/explore" "$@"; }
ex init > /dev/null 2>&1
ex next 2> /dev/null | grep -q "Wider than the plan (horizon.md, 1 direction" || { echo "FAIL: explore next does not show the open direction: $(ex next 2>&1 | head -5)"; exit 1; }
ex ingest 2> /dev/null | grep -q "S800 revision\|New on the horizon\|stream's review" && { echo "FAIL: the stream's news interrupted the agent between benchmarks"; exit 1; }
told=$(ex now "reading the scheduler's admission path" --next "then its batching" 2> /dev/null)
grep -q "S800 revision REV2 (adapter [0-9a-f]\{12\}), in \`serving-plan/horizon.md\`: a direction at a layer no run has reached" <<< "$told" \
  && grep -q "The changed text: \"### H1. A stand-in direction" <<< "$told" && grep -q "(from M4, M5, M6)" <<< "$told" \
  || { echo "FAIL: the revision was not given to the agent with its changed text and its records: $told"; exit 1; }
grep -q "S800 reminder REV3, from \`records/failures.md\`, which is unchanged: \"| W1 " <<< "$told" || { echo "FAIL: the reminder was not given to the agent as the page's own sentence: $told"; exit 1; }
grep -q "S800 revision REV1 is withdrawn (it conflicts with the rule that a load step needs no sign)" <<< "$told" || { echo "FAIL: the withdrawn revision was not told as withdrawn: $told"; exit 1; }
grep -q "New on the horizon" <<< "$told" && { echo "FAIL: the direction was announced twice, as a revision and as a horizon entry"; exit 1; }
ex now "still reading" 2> /dev/null | grep -q "S800 revision\|New on the horizon" && { echo "FAIL: the same revision was given twice"; exit 1; }
grep -q '"event": "revision"' "$T/w/explore/journal.jsonl" && grep -q '"id": "REV2"' "$T/w/explore/journal.jsonl" || { echo "FAIL: the delivery of a revision was not journalled"; exit 1; }
# The review: told once with the rest, the newest one only, as the engagement's last review. It is what `explore next`
# shows from then on, and the revision that came out of the same reading does not replace it.
grep -q "The outer loop's review, after M12 (.*): FINDING. A decision your records speak against: a decision was made on a run that did not show its change running At M11 you did: read the run as a result The records favoured: ask for the sign first (from M11, M12) Two readers" <<< "$told" \
  || { echo "FAIL: the stream's review was not given to the agent with the decision, what it did and what the records favoured: $told"; exit 1; }
[ "$(grep -o "The outer loop's review" <<< "$told" | wc -l)" = 1 ] || { echo "FAIL: reviews the agent did not come by for were all told, not the newest: $told"; exit 1; }
ex next 2> /dev/null | grep -q "The outer loop's review, after M12 (.*): FINDING. A decision your records speak against" || { echo "FAIL: the stream's review is not the engagement's last review: $(ex next 2>&1 | grep -i review)"; exit 1; }
grep -q '"event": "review"' "$T/w/explore/journal.jsonl" && grep -q '"id": "RV5"' "$T/w/explore/journal.jsonl" || { echo "FAIL: the delivery of a review was not journalled"; exit 1; }
# The stream takes a due review only while it says so (its heartbeat is fresh and says `review`); otherwise the reviewer
# subagent is asked for, as in a run without a stream.
python3 - "$T/live/skills/serving-plan" <<'PYCHK' || { echo "FAIL: the reviewer is not handed over to the stream and back"; exit 1; }
import importlib.machinery, importlib.util, json, os, sys, time
d = sys.argv[1]
spec = importlib.util.spec_from_loader("ex", importlib.machinery.SourceFileLoader("ex", d + "/explore")); x = importlib.util.module_from_spec(spec); spec.loader.exec_module(x)
run = lambda i, income: {"id": f"M{i}", "t": 1000.0 + i, "seed": 1, "window_s": 900, "income": income, "gate": 1, "engine": "e", "serve": f"s{i}", "load": 8, "point": "P2", "kind": "config"}
mem = {"measurements": [run(1, 40.0), run(2, 50.0), run(3, 49.0), run(4, 48.0), run(5, 47.0)], "records": [], "points": {}}
x.noise_or = lambda mem: 0.04
# After a compaction the notices are gone with the old context: the brief lists the revisions in force that the agent was told of.
lines = x.revision_lines({"revisions_told": ["REV2:deployed_unvalidated", "REV3:deployed_unvalidated", "REV1:rolled_back"]})
assert len(lines) == 3 and "REV2 `serving-plan/horizon.md`" in lines[1] and "REV3" in lines[2] and "a reminder of its own sentence" in lines[2] and "REV1" not in " ".join(lines), lines
assert x.revision_lines({"revisions_told": []}) == [], "a revision the agent was never told of is listed as in force"
beat = lambda review: open(d + "/stream.json", "w").write(json.dumps({"t": time.time(), "review": review}))
beat(True)
assert x.stream_active() and x.review_due(mem) == "", "a reviewer was asked for while the stream takes the review"
beat(False)
assert not x.stream_active() and x.review_due(mem) == "3 candidate runs in a row set no new best", f"a stream that does not take the review still held the reviewer back: {x.review_due(mem)!r}"
beat(True); os.utime(d + "/stream.json", (time.time() - 7200,) * 2)
assert not x.stream_active() and x.review_due(mem), "a stream that died still holds the reviewer back"
PYCHK
# A deployed revision is shown again at the moment it says it applies (here: when a design is added), twice at most.
shown=$(ex add "the stand-in direction" --layer scheduler --gain 5-15 --basis "H1: the largest loss has no design here" --next "one request" 2> /dev/null)
grep -q "S800 revision REV2 applies here (a run of a changed engine is read): \"### H1. A stand-in direction" <<< "$shown" || { echo "FAIL: a deployed revision was not shown again where it applies: $shown"; exit 1; }
grep -q "REV1" <<< "$shown" && { echo "FAIL: a withdrawn revision was shown again"; exit 1; }
grep -q '"event": "revision_shown"' "$T/w/explore/journal.jsonl" || { echo "FAIL: showing a revision again was not journalled"; exit 1; }
ex add "a second design" --layer cache --gain 5-15 --basis "the next loss" --next "one request" 2> /dev/null | grep -q "REV2 applies here" || { echo "FAIL: the revision was not shown a second time"; exit 1; }
ex add "a third design" --layer engine --gain 5-15 --basis "another loss" --next "one request" 2> /dev/null | grep -q "REV2 applies here" && { echo "FAIL: a revision is shown again without end"; exit 1; }
ex next 2> /dev/null | grep -q "Wider than the plan" && { echo "FAIL: a direction a design took up is still shown as open"; exit 1; }
echo "ok: the agent is given the stream's review and each revision once at its own boundary, a revision with the changed text and its records, again where it applies, and in the brief after a compaction; a withdrawn one as withdrawn; the stream is the review only while it says so"
# The stream as the advisor: more than one file, and more than corrections.
#   - An update with no failure but a gap both analysts name (a page that has nothing on what this task's records show)
#     ends in an extension: a researched example added to a role page, checked in code and by a critic, with no replay.
#   - A revision is one hypothesis in up to three files (here the method's page and a setting the design manager decides
#     by), and the decision the agent is at is asked with the files as they were and as changed: what the changed
#     harness leads to there is told with the revision.
#   - The agent asks at a decision it is unsure of (`explore advise`), does not wait, and the next review answers it.
mkdir -p "$T/live4/skills" "$T/live4/agents"
cp -r "$HERE/skills/." "$T/live4/skills/"; cp -r "$HERE/adapter/skills/." "$T/live4/skills/"; cp -r "$HERE/adapter/records" "$T/live4/records"; cp "$HERE/adapter/agents/"*.md "$T/live4/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live4/ADAPTER.md"
python3 - "$T" "$HERE" <<'EOF4' || { echo "FAIL: the advisor's script could not be written"; exit 1; }
import json, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
script = json.load(open(f"{t}/script.json"))
example = ("## Examples from this engagement\n\nWorked examples added while this engagement ran, from its records and the engine's source.\n\n"
           "### E1. A stand-in example of a loss this task shows [scheduler]\n- shows as: the largest share of the newest money map\n"
           "- where: the admission path of the scheduler\n- mechanism: a stand-in mechanism written by the scripted researcher\n"
           "- smallest test: one request routed through the changed path\n\n")
anchor = "## What you return\n"
assert anchor in (here / "adapter" / "agents" / "designer.md").read_text()
statement = script["proposer"][0]["done"]
gap = {"what": "the designer's page has no example of the loss this task's map shows", "file": "agents/designer.md", "layer": "scheduler",
       "evidence_ids": ["M2", "X1"], "research": "the admission path"}
issue = script["analyst"][1]["issue"]
# Each of the two findings is named by one analyst only; the other, asked in its own session, confirms it from the
# records. A third is named by one and not confirmed: nothing is changed for it.
said = {"verdict": "continue", "text": "The configuration paid at M2: go on.", "evidence_ids": ["M2"]}
json.dump({
 "analyst": [{"revisions": [], "issue": None, "gap": gap, "review": said},
             {"revisions": [{"id": "REV1", "outcome": "not_exercised", "evidence_ids": []}], "issue": issue},
             {"revisions": [], "issue": {**issue, "evidence_ids": ["M6"], "cases": [{**issue["cases"][0], "at": "M6"}, issue["cases"][1]]}}],
 "analyst_b": [{"revisions": [], "issue": None, "gap": None, "review": said}, {"revisions": [], "issue": None}, {"revisions": [], "issue": None}],
 "confirm_gap": [{"confirm": True, "why": "the newest map's largest loss has no example in the designer's page", "evidence_ids": ["M2"]}],
 "confirm_failure": [{"confirm": True, "why": "M5 was read as a result with nothing on record showing its change ran", "evidence_ids": ["M5"],
                      "cases": [{"kind": "holding", "at": "M2", "did": "ran the configuration", "wanted": "the same"}]},
                     {"confirm": False, "why": "M6 was planned before M5's result was on record", "evidence_ids": ["M6"]}],
 "researcher": [{"edit": {"file": "agents/designer.md", "old": anchor, "new": example + anchor},
                 "done": {**statement, "evidence_ids": ["M2", "X1"], "failure": "the page had no example of this task's largest loss",
                          "summary": "an example of the loss this task's map shows", "sources": ["python/sglang/srt/managers/scheduler.py:1"], "component": "subagent"}}],
 "critic_extension": [{"pass": True, "objections": [], "checked": ["the scheduler's admission path"]}],
 # The first text is over the word budget: the code's check says so and the proposer writes it again (no replay is spent).
 "proposer": [{"edit": {"file": "skills/serving-plan/SKILL.md", "old": "## The loop\n", "new": "## The loop\n\n" + "word " * 200 + "\n"},
               "done": {**statement, "evidence_ids": ["M5"], "summary": "a paragraph far over the budget"}}],
 # The critic refuses the first text and says why; the proposer writes it again on that objection, the replay is asked
 # again with the changed files (the control answers are kept) and a second critic passes it.
 "critic": [{"pass": False, "objections": ["the change tests another mechanism than the one the cited records show"]}],
 "proposer_again": [{"edits": [script["proposer"][0]["edit"],
                               {"file": "skills/serving-plan/tunables.toml", "old": "review_after_unpaid = 3", "new": "review_after_unpaid = 4"}],
                     "done": {**statement, "evidence_ids": ["M5"], "summary": "the sign is asked for, and a review waits one run longer"}}] * 2,
 "critic_again": [{"pass": True, "objections": [], "present": {"differs": True, "does": "run the patch of P3 with its sign before the load step"}}],
 "probe_old": script["probe_old"], "probe_new": script["probe_new"]}, open(f"{t}/script4.json", "w"))
EOF4
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run4" \
  --model none --live "$T/live4" --replay --script "$T/script4.json" --every-min 60 --on-failure false --on-kept false --on-failed-run false --max-attempts 3 \
  --bank "$T/none.json" --outcome "$T/s800-final4" > "$T/stream4.log" 2>&1 || { echo "FAIL: the advisor's stream did not run: $(tail -5 "$T/stream4.log")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOF4' || exit 1
import json, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
updates = [json.loads(l) for l in open(f"{t}/run4/updates.jsonl")]
need([u["result"] for u in updates][:3] == ["extended", "deployed", "skipped"], f"the three updates did not end in an extension, a revision and nothing: {[(u['result'], u['reason'][:120]) for u in updates]}")
need(updates[0]["gaps"]["confirmed"] and not updates[0]["gaps"]["agreed"] and updates[0]["review"]["id"] == "RV1" and "research_s" in updates[0]["timings"]
     and "replay_s" not in updates[0]["timings"] and "confirm_gap_s" in updates[0]["timings"],
     f"an extension was not made from a gap one analyst named and the other confirmed, after the review, without a replay: {updates[0]}")
need(updates[1]["analysts"]["confirmed"] and not updates[1]["analysts"]["agreed"] and [c["at"] for c in updates[1]["issue"]["cases"]] == ["M5", "M1", "M2"]
     and "M5 was read as a result" in updates[1]["issue"]["confirmed_by"],
     f"a failure one analyst named and the other confirmed was not acted on, with the decision points of both: {updates[1].get('analysts')} {updates[1].get('issue')}")
need(updates[1]["timings"]["rounds"] == 3 and "words were added" in updates[1]["attempts"][0]["objections"][0]
     and "another mechanism" in updates[1]["attempts"][1]["objections"][0] and "refused" not in updates[1]
     and updates[1]["replay"] == {"cases": 3, "answers": 6, "missing": 0, "present": True},
     f"a change the code's check refused, and then the critic, was not written again each time, replayed and passed: {updates[1].get('timings')} {updates[1].get('attempts')} {updates[1].get('replay')}")
need(updates[2]["analysts"]["confirmed"] is False and "did not confirm it" in updates[2]["reason"] and "planned before" in updates[2]["analysts"]["second_opinion"],
     f"a failure the second analyst refused was acted on: {updates[2]['reason']}")
r1, r2 = json.load(open(f"{t}/run4/revisions.json"))[:2]
need(r1["kind"] == "extension" and r1["files"] == ["agents/designer.md"] and r1["component"] == "subagent" and r1["sources"] and r1["words_removed"] == 0
     and "### E1. A stand-in example" in r1["instruction"], f"the extension's record is wrong: { {k: r1.get(k) for k in ('kind', 'files', 'component', 'sources', 'words_removed')} }")
live = Path(t) / "live4"
need("### E1. A stand-in example" in (live / "agents" / "designer.md").read_text() and (live / "agents" / "kda.md").read_text() == (here / "adapter" / "agents" / "kda.md").read_text(),
     "the example is not in the role page a subagent starts from, or another role page changed")
need(r2["kind"] == "revision" and r2["files"] == ["skills/serving-plan/SKILL.md", "skills/serving-plan/tunables.toml"] and len(r2["parts"]) == 2
     and r2["present"]["differs"] and "P3" in r2["present"]["does"] and r2["present"]["new"], f"a revision in two files was not recorded as one change with what it leads to now: {r2.get('files')} {r2.get('present')}")
need("review_after_unpaid = 4" in (live / "skills" / "serving-plan" / "tunables.toml").read_text() and "a stand-in revision" in (live / "skills" / "serving-plan" / "SKILL.md").read_text(),
     "both files of the revision are not where the agent and the design manager read them")
# Taken out the same way: every file of a change, or none of them.
sys.path.insert(0, str(here / "hermit" / "evolver"))
import streaming_rrsi as R
E = R.StreamingRRSIEvolver.__new__(R.StreamingRRSIEvolver)
copy = Path(t) / "run4" / "hermit" / "trees" / "s800"
plan = here / "adapter" / "skills" / "serving-plan"
import shutil, subprocess
work = Path(t) / "rollback"
subprocess.run(["git", "-C", str(copy), "worktree", "add", "--detach", str(work), "stream"], capture_output=True)
if not (work / "skills").is_dir():
    work.mkdir(exist_ok=True)
    archive = subprocess.run(["git", "-C", str(copy), "archive", "stream"], capture_output=True)
    subprocess.run(["tar", "-x", "-C", str(work)], input=archive.stdout, check=False)
need("review_after_unpaid = 4" in (work / "skills/serving-plan/tunables.toml").read_text(), "the stream's last version does not hold the revision")
skill_now = (work / "skills/serving-plan/SKILL.md").read_text()
(work / "skills/serving-plan/tunables.toml").write_text((work / "skills/serving-plan/tunables.toml").read_text().replace("review_after_unpaid = 4", "review_after_unpaid = 5"))
need(E.roll_back(work, r2, Path(t) / "run4" / "revisions") is False and (work / "skills/serving-plan/SKILL.md").read_text() == skill_now,
     "a change whose second file can no longer be taken out was half withdrawn")
(work / "skills/serving-plan/tunables.toml").write_text((work / "skills/serving-plan/tunables.toml").read_text().replace("review_after_unpaid = 5", "review_after_unpaid = 4"))
need(E.roll_back(work, r2, Path(t) / "run4" / "revisions") is True and (work / "skills/serving-plan/SKILL.md").read_text() == (plan / "SKILL.md").read_text()
     and (work / "skills/serving-plan/tunables.toml").read_text() == (plan / "tunables.toml").read_text(), "a change in two files was not taken out of both")
# A session that ended because the run's login was renewed under it (a 401 in its event log) is started once more: the
# learner's home links to the login file, so the new token is read. Any other failed session is not.
log = Path(t) / "session.jsonl"
log.write_text(json.dumps({"type": "system", "subtype": "api_retry", "error_status": 401, "error": "authentication_failed"}) + "\n")
need(E.login_renewed(log), "a session that ended on a renewed login is not recognised")
log.write_text(json.dumps({"type": "result", "stop_reason": "end_turn"}) + "\n")
need(not E.login_renewed(log) and not E.login_renewed(Path(t) / "absent.jsonl"), "a session that ended otherwise is taken for a renewed login")
calls = []
class Result:
    def __init__(self, code): self.session, self.usage, self.exit_code, self.timed_out, self.reply, self.extra = "s1", ["u"], code, False, "done", {}
class Backend:
    def run(self, prompt, workspace=None, tools=(), limits=None, session=None):
        calls.append(session)
        log.write_text(json.dumps({"error_status": 401, "error": "authentication_failed"}) + "\n" if len(calls) == 1 else "{}\n")
        return Result(1 if len(calls) == 1 else 0)
R.make = lambda name, settings: Backend()
R.yielding.note = lambda *a, **k: None
E.settings = lambda ctx, name: {}
class Ctx: pass
ctx = Ctx(); ctx.workspace = Ctx(); ctx.workspace.output = Path(t); ctx.workspace.adapter = Path(t) / "x" / "y"; ctx.tools = {}; ctx.cancel = None; ctx.params = {"history": t}
nap, R.time.sleep = R.time.sleep, lambda s: None
handle, used, why, reply = E.session(ctx, "session", "a prompt", 600.0)
R.time.sleep = nap
need(calls == [None, "s1"] and why is None and used == ["u", "u"] and reply == "done", f"a session that lost its login was not started once more in the same session: {calls} {why} {used}")
# What a critic refused in this engagement is shown to the later updates, with its reasons.
ctx.params = {"history": f"{t}/run"}
need("bad serving result" in E.refusals_text(ctx) and "a failure row" in E.refusals_text(ctx), f"a refused change is not shown to the next update with the critic's reason: {E.refusals_text(ctx)}")
ctx.params = {"history": f"{t}/run4"}
need(E.refusals_text(ctx) == "(none)", f"a change that passed at its second attempt is listed as refused: {E.refusals_text(ctx)}")
# The bank keeps a change with all its files, and offers it only where every one of them still fits; an example for one
# task is not offered as a lesson.
sys.path.insert(0, str(here / "hermit"))
import bank as B
bank = B.load(f"{t}/none.json")
B.fold(bank, f"{t}/run4", "advisor")
entry = next(e for e in bank["entries"] if e["kind"] == "revision")
pages = {"skills/serving-plan/SKILL.md": (plan / "SKILL.md").read_text(), "skills/serving-plan/tunables.toml": (plan / "tunables.toml").read_text()}
need(len(entry["parts"]) == 2 and [e["id"] for e in B.offered(bank, "skills/serving-plan/SKILL.md", pages)] == [entry["id"]]
     and B.offered(bank, "skills/serving-plan/SKILL.md", {**pages, "skills/serving-plan/tunables.toml": "review_after_unpaid = 6\n"}) == []
     and B.offered(bank, "agents/designer.md", {"agents/designer.md": (here / "adapter" / "agents" / "designer.md").read_text()}) == [],
     f"the bank does not keep a change with all its files, offers it where one no longer fits, or offers one task's example: {[(e['id'], e['kind'], len(e.get('parts') or [])) for e in bank['entries']]}")
need(entry["id"] in B.lessons_text(bank) and "extension" not in B.lessons_text(bank), "the analysts are not shown the lessons earlier engagements deployed")
print("ok: a gap both analysts name ends in a researched example in a role page; a revision is one hypothesis in up to three files, asked at the decision the agent is at, "
      "and is taken out of all of them or none; the bank keeps it whole")
EOF4
# The stream is not kept alive: armed at the engagement's start, it starts when the design manager triggers it, makes
# the update that is due, and ends; Hermit's Trainer carries on from its own record at the next trigger.
"$PY" - "$T" <<'EOFT'
import json, shutil, sys, time
t = sys.argv[1]
shutil.copytree(f"{t}/explore", f"{t}/explore-live")
m = json.load(open(f"{t}/explore-live/memory.json"))
newest = max([x["t"] for x in m["measurements"]] + [r["t"] for r in m["records"] if r.get("t")])
d = time.time() - 60 - newest                      # the engagement's newest record was filed a minute ago
def shift(o):
    if isinstance(o, dict):
        return {k: (v + d if k in ("t", "t_start", "t_end", "began", "deadline", "stage_t") and isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else shift(v)) for k, v in o.items()}
    return [shift(x) for x in o] if isinstance(o, list) else o
m = shift(m)
json.dump(m, open(f"{t}/explore-live/memory.json", "w"))
open(f"{t}/live-deadline", "w").write(str(int(time.time() + 6 * 3600)))
EOFT
mkdir -p "$T/live7/skills" "$T/live7/agents" "$T/logs7"
cp -r "$HERE/skills/." "$T/live7/skills/"; cp -r "$HERE/adapter/skills/." "$T/live7/skills/"; cp -r "$HERE/adapter/records" "$T/live7/records"; cp "$HERE/adapter/agents/"*.md "$T/live7/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live7/ADAPTER.md"
stream7() { PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore-live" --out "$T/run7" --model none \
  --live "$T/live7" --script "$T/script.json" --activity "$T/logs7/activity.log" --deadline "$(cat "$T/live-deadline")" --review-gap-min 0 --settle-s 0 \
  --on-plan false --max-files 3 --bank "$T/none.json" --outcome "$T/s800-final7" "$@" >> "$T/logs7/hermit.log" 2>&1; }
S800_DESIGN_SOURCE=catalog AGENT_CONFIG='{"hermit_scout": true}' stream7 --arm || { echo "FAIL: the stream could not be armed: $(tail -3 "$T/logs7/hermit.log")"; exit 1; }
# `explore` invokes triggered stream checks with a minimal environment (`PATH`, `HOME`, endpoint vars), so armed
# settings such as `--design-source` and `--scout` must be embedded directly in `stream-trigger.json`.
"$PY" - "$T/live7/skills/serving-plan/stream-trigger.json" <<'EOFC' || exit 1
import json, sys
cmd = json.load(open(sys.argv[1]))["cmd"]
pairs = {cmd[i]: cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i].startswith("--")}
if pairs.get("--design-source") != "catalog" or str(pairs.get("--scout")).lower() not in ("true", "1"):
    sys.exit(f"FAIL: the trigger's command lost the design source or the scout: {pairs.get('--design-source')!r} {pairs.get('--scout')!r}")
EOFC
echo "ok: the trigger's command carries the engagement's design source and scout setting"
[ -f "$T/live7/skills/serving-plan/stream-trigger.json" ] && grep -q '"mode": "trigger"' "$T/live7/skills/serving-plan/stream.json" && [ ! -e "$T/run7/hermit/stream/steps.jsonl" ] \
  && grep -q "stream: armed" "$T/logs7/hermit.log" || { echo "FAIL: arming did not leave a trigger and the times beside explore, or started the learner: $(tail -5 "$T/logs7/hermit.log")"; exit 1; }
echo '{}' > "$T/login7.json"; mkdir -p "$T/run7/hermit/stream/workspace"   # a start that ended before its first step left a run behind
stream7 --once --login "$T/login7.json" || { echo "FAIL: the triggered stream failed: $(tail -5 "$T/logs7/hermit.log")"; exit 1; }
[ "$(readlink "$T/run7/hermit/stream/workspace/agent_home/.credentials.json")" = "$(readlink -f "$T/login7.json")" ] || {
  echo "FAIL: the first triggered update ran without the learner's login in its home (the half-made run was cleared after the link was made)"; exit 1; }
[ "$(wc -l < "$T/run7/updates.jsonl")" = 1 ] && [ "$(wc -l < "$T/run7/hermit/stream/steps.jsonl")" = 1 ] && [ ! -e "$T/run7/hermit/stream/summary.json" ] \
  && [ ! -e "$T/run7/stream.pid" ] && grep -q "nothing is due" "$T/logs7/hermit.log" && grep -q "a stand-in revision" "$T/live7/skills/serving-plan/SKILL.md" || {
  echo "FAIL: a triggered stream did not make the one update that was due, lay it over, and end unfinished: $(tail -4 "$T/logs7/hermit.log")"; exit 1; }
stream7 --once; [ "$(wc -l < "$T/run7/updates.jsonl")" = 1 ] && [ "$(wc -l < "$T/run7/hermit/stream/steps.jsonl")" = 1 ] || { echo "FAIL: a trigger with nothing due made an update"; exit 1; }
"$PY" - "$T" <<'EOFT'
import json, sys, time
t = sys.argv[1]
m = json.load(open(f"{t}/explore-live/memory.json"))
m["records"].append({"id": "X99", "kind": "fail", "text": "the patch for the next design failed its proof", "cause": "a shape the proof did not cover", "status": "current",
                     "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "t": time.time() - 5, "by": "main", "design": None, "from": [], "after": [], "engine": ""})
json.dump(m, open(f"{t}/explore-live/memory.json", "w"))
EOFT
stream7 --once || { echo "FAIL: the stream did not start again at the next trigger: $(tail -5 "$T/logs7/hermit.log")"; exit 1; }
[ "$(wc -l < "$T/run7/updates.jsonl")" = 2 ] && [ "$(wc -l < "$T/run7/hermit/stream/steps.jsonl")" = 2 ] && grep -q "resuming stream after step 1" "$T/run7/hermit/stream/train.log" "$T/logs7/hermit.log" 2> /dev/null || {
  echo "FAIL: at the next trigger the stream did not carry on after its first step: $(tail -6 "$T/logs7/hermit.log")"; exit 1; }
"$PY" - "$T" <<'EOFT' || exit 1
import json, sys
t = sys.argv[1]
ups = [json.loads(l) for l in open(f"{t}/run7/updates.jsonl")]
steps = [json.loads(l) for l in open(f"{t}/run7/timing.jsonl") if '"trigger"' in l]
if [(u["result"], u["trigger"]) for u in ups] != [("deployed", "schedule"), ("skipped", "failure")] or ups[1]["boundary"] is None or steps[1]["benchmark"] != "X99":
    sys.exit(f"FAIL: the two triggered updates are not the scheduled one and the one the new failure opened: {[(u['result'], u['trigger'], u['boundary']) for u in ups]} {steps}")
found = [json.loads(l)["found"] for l in open(f"{t}/run7/triggers.jsonl")]
if len(found) != 3 or not str(found[0]).startswith("schedule at ") or found[1] is not None or found[2] != "failure at X99":
    sys.exit(f"FAIL: the triggers and what each found are not on record: {found}")
said = json.load(open(f"{t}/live7/skills/serving-plan/stream.json"))
if said.get("mode") != "trigger" or not said.get("open") or said.get("review_from") is None or "pid" not in said:
    sys.exit(f"FAIL: the stream did not leave the design manager the times it takes a review from: {said}")
print("ok: the stream is not kept alive: armed at the start, it starts when triggered, makes the update that is due, ends, and carries on from its own record at the next trigger")
EOFT
# The stream lays over only what the learner changed, as a change. A CLI may render a page differently in another of its
# roots (the path of its skills); the learner's copy is made from the first. The first engagement on a GPU showed the
# first step rewriting five pages of the root the agent reads, with nothing deployed.
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOFL' || exit 1
import sys
from pathlib import Path
t, here = Path(sys.argv[1]) / "lay", Path(sys.argv[2])
sys.path.insert(0, str(here / "hermit"))
import pipeline
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
page = "# Page\n\nRead `~/.claude/skills/x.md` first.\n\n## Rule\n\nThe old rule.\n\n## End\n"
other = "# Other\n\nSee `~/.claude/skills/y.md`.\n"
for d in ("out/copy/skills/a", "adapter/skills/a", "rootA/skills/a", "rootB/skills/a"):
    (t / d).mkdir(parents=True, exist_ok=True)
for root, render in (("out/copy", lambda x: x), ("adapter", lambda x: x), ("rootA", lambda x: x), ("rootB", lambda x: x.replace("~/.claude/", "/agent-logs/claude/"))):
    (t / root / "skills" / "a" / "SKILL.md").write_text(render(page)); (t / root / "skills" / "a" / "other.md").write_text(render(other))
live, out = [str(t / "rootA"), str(t / "rootB")], t / "out"
need(pipeline.install(t / "adapter", live, out) == [], "pages the learner did not change were laid over a root that renders them its own way")
(t / "adapter" / "skills" / "a" / "SKILL.md").write_text(page.replace("The old rule.", "The new rule."))
changed = pipeline.install(t / "adapter", live, out)
b = (t / "rootB" / "skills" / "a" / "SKILL.md").read_text()
need(sorted(Path(c).parent.parent.parent.name for c in changed) == ["rootA", "rootB"] and "The new rule." in b and "/agent-logs/claude/skills/x.md" in b
     and "/agent-logs/claude/" in (t / "rootB" / "skills" / "a" / "other.md").read_text() and "The new rule." in (t / "rootA" / "skills" / "a" / "SKILL.md").read_text(),
     f"a change was not placed in each root with the root's own rendering kept: {changed}\n{b}")
(t / "adapter" / "skills" / "a" / "SKILL.md").write_text(page.replace("The old rule.", "The new rule.\n\nAnd a second line."))
pipeline.install(t / "adapter", live, out)
b = (t / "rootB" / "skills" / "a" / "SKILL.md").read_text()
need("And a second line." in b and "/agent-logs/claude/skills/x.md" in b, "a second change to the same page lost the root's rendering")
(t / "adapter" / "skills" / "a" / "SKILL.md").write_text(page)            # both withdrawn
pipeline.install(t / "adapter", live, out)
need((t / "rootB" / "skills" / "a" / "SKILL.md").read_text() == page.replace("~/.claude/", "/agent-logs/claude/") and (t / "rootA" / "skills" / "a" / "SKILL.md").read_text() == page,
     "a withdrawn change was not taken out of each root")
print("ok: the stream lays over only what the learner changed, as a change: a root that renders a page its own way keeps its rendering, and a withdrawal takes it out again")
EOFL
# RRSI's regularization, for a stream that learns over engagements. Inside an engagement: each change deployed lowers
# the next one's word budget, and the adapter gains only so many words net. After it: promote.py carries to the harness
# only the changes later read as observed, as changes placed on the harness's own pages; the rest stay in its bank.
mkdir -p "$T/rrsi/adapter" "$T/rrsi/hermit/bank" "$T/fake-run/files/agent-logs" "$T/fake-run/files/workspace"
cp -r "$HERE/adapter/." "$T/rrsi/adapter/"; rm -f "$T/rrsi/adapter/.hermit/baseline.json"
ln -s "$T/run" "$T/fake-run/files/agent-logs/hermit"; ln -s "$T/explore" "$T/fake-run/files/workspace/explore"
echo '{"task": "a-task", "agent_config": {"model": "m"}, "acceptance": {"reward": 123.456}}' > "$T/fake-run/run.json"
"$PY" "$HERE/hermit/promote.py" --run "$T/fake-run" --agent "$T/rrsi" --json > "$T/promote.json" || { echo "FAIL: the promotion did not run: $(tail -3 "$T/promote.json")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOFP' || exit 1
import json, sys
from pathlib import Path
t, here = Path(sys.argv[1]), Path(sys.argv[2])
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
expect = json.load(open(t / "expect.json"))
ups = [json.loads(l) for l in open(t / "run" / "updates.jsonl")]
need(ups[0]["budget"] == {"words": 150, "of": 150, "grown": 0, "growth": 500} and ups[1]["budget"]["words"] == 135 and ups[1]["budget"]["grown"] > 0,
     f"the word budget of a change did not anneal with the changes deployed before it: {ups[0].get('budget')} {ups[1].get('budget')}")
r = json.load(open(t / "promote.json"))
kept, left = {k["id"] for k in r["kept"]}, {x["id"]: x["why"] for x in r["left"]}
need(kept == {"REV2"} and "rolled back" in left["REV1"] and "reminder" in left["REV3"], f"the promotion did not keep the observed change alone: {kept} {left}")
horizon = (t / "rrsi" / "adapter" / "skills" / "serving-plan" / "horizon.md").read_text()
plan = (t / "rrsi" / "adapter" / "skills" / "serving-plan" / "SKILL.md").read_text()
need(expect["entry"].strip() in horizon and expect["rule"].strip() not in plan and plan == (here / "adapter" / "skills" / "serving-plan" / "SKILL.md").read_text(),
     "the harness's pages do not hold the kept change, or hold one that was withdrawn")
row = json.loads((t / "rrsi" / "adapter" / ".hermit" / "history.jsonl").read_text().splitlines()[-1])
need(row["kept"] == ["REV2"] and "reward" not in row and "123.456" not in (t / "rrsi" / "adapter" / ".hermit" / "history.md").read_text() and row["first_proposal"]["of"] >= 1 and "speedup" in row
     and "| 1 |" in (t / "rrsi" / "adapter" / ".hermit" / "history.md").read_text(), f"the engagement is not in the harness's history with its numbers: {row}")
priors = json.load(open(t / "rrsi" / "skills" / "serving-plan" / "priors.json"))
need(priors["engagements"] == 1 and sum(x["first"] for x in priors["rows"]) == row["first_proposal"]["of"] and all("gap" in x and "layer" in x for x in priors["rows"]),
     f"the first proposals of the engagement are not in the harness's priors: {priors}")
bank = json.load(open(t / "rrsi" / "hermit" / "bank" / "bank.json"))
need(bank["runs"] == ["fake-run"] and len(bank["entries"]) >= 2, f"the engagement's changes were not folded into the harness's bank: {bank['runs']} {len(bank['entries'])}")
sys.path.insert(0, str(here / "hermit"))
import promote as P
# A change is carried as a change: placed by the lines around it, also where another line of the page differs from the
# learner's copy (a placeholder the agent's CLI filled); refused where the lines it replaced are not the source's.
src = "a\n{{cli:skills_dir}}x\nb\nc\n"; before = "a\n/root/skills/x\nb\nc\n"
need(P.transplant(src, before, "a\n/root/skills/x\nb\nNEW\nc\n") == "a\n{{cli:skills_dir}}x\nb\nNEW\nc\n", "an added line was not placed in a page that differs elsewhere")
need(P.transplant(src, before, "a\n/root/skills/x\nB2\nc\n") == "a\n{{cli:skills_dir}}x\nB2\nc\n", "a replaced line was not placed")
need(P.transplant(src, before, "a\n/root/skills/y\nb\nc\n") is None, "a change to a line the source does not hold was carried")
need(P.verdict({"status": "deployed_unvalidated", "kind": "revision", "outcomes": [{"outcome": "not_exercised"}]})[0] is False
     and P.verdict({"status": "deployed_unvalidated", "kind": "revision", "outcomes": [{"outcome": "observed"}, {"outcome": "contradicted"}]})[0] is False
     and P.verdict({"status": "deployed_unvalidated", "kind": "revision", "outcomes": [{"outcome": "observed"}, {"outcome": "contradicted"}, {"outcome": "observed"}]})[0] is True
     and P.verdict({"status": "deployed_unvalidated", "kind": "revision", "outcomes": [{"outcome": "contradicted"}]})[0] is False
     and P.verdict({"status": "deployed_unvalidated", "kind": "extension", "outcomes": [{"outcome": "not_exercised"}, {"outcome": "observed"}]})[0] is True,
     "a change never observed, or one contradicted, was kept; or one observed was not")
# An example leaves its page for the records (records/examples.md), as an entry numbered after the ones already there.
one = lambda n: f"### E{n}. example {n} [cache]\n- shows as: log.state_pool near full\n- where: w\n- mechanism: m on a recurrent hybrid\n- smallest test: t\n\n"
page = "# P\n\n## Examples from this engagement\n\nintro\n\n" + one(1) + one(2) + "## What you return\n\nx\n"
carried, entries = P.carry_examples(page, "skills/serving-cache/SKILL.md", "the engagement r1")
store = P.append_examples("# Examples\n\n## E1. old\n- layer: cache\n- signals: none\n- structure: none\n- did: d\n- measured: m\n"
                          "- seen: an earlier engagement\n- from: skills/serving-cache/SKILL.md\n", entries)
need(len(entries) == 2 and "## Examples from this engagement" not in carried and "### E" not in carried and carried.rstrip().endswith("x")
     and "## E2. example 1\n- layer: cache\n- signals: log.state_pool\n- structure: recurrent hybrid\n" in store and "## E3. example 2" in store
     and "- seen: the engagement r1\n- from: skills/serving-cache/SKILL.md" in store,
     f"this engagement's examples were not moved into the records:\n{carried}\n{store}")
sys.path.insert(0, str(t / "rrsi" / "adapter" / ".hermit"))
import importlib.util
spec = importlib.util.spec_from_file_location("chk", here / "adapter" / ".hermit" / "check.py"); chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
need(chk.examples_problems(page) == [] and any("lacks" in x for x in chk.examples_problems(page.replace("- where: w\n", "", 1)))
     and chk.records_problems(store) == [] and any("lacks" in x for x in chk.records_problems(store.replace("- structure: recurrent hybrid\n", "", 1))),
     "the check does not read a page's examples, or the records' entries")
print("ok: a change's words anneal with the changes before it; after the engagement only a change read as observed is carried to the harness, "
      "as a change, with the engagement's numbers in its history, its first proposals in its priors and the rest in its bank")
EOFP
# A refusal is not the end. With a clock too short for a second candidate in the same update, the failure is carried:
# the next step is a follow-up on the same boundary, with no analysis, and its candidate is replayed and passes. With
# two candidates allowed and both refused, the failure is left and nothing is carried further.
python3 - "$T" <<'EOF5'
import json, sys
t = sys.argv[1]
script = json.load(open(f"{t}/script.json"))
first, good = script["proposer"][0], script["proposer"][0]
other = {"edit": {**first["edit"], "new": first["edit"]["new"].replace("a stand-in revision", "a first wording")}, "done": {**first["done"], "summary": "a first wording of the sign"}}
base = {"analyst": [script["analyst"][0], {"revisions": [], "issue": None}], "proposer": [other],
        "critic": [{"pass": False, "objections": ["the change names the run and not the decision that failed"]}],
        "probe_old": script["probe_old"], "probe_new": script["probe_new"]}
json.dump({**base, "proposer_again": [good], "critic_again": [{"pass": True, "objections": []}]}, open(f"{t}/script5.json", "w"))
json.dump({**base, "proposer_again": [good], "critic_again": [{"pass": False, "objections": ["it still names the run"]}]}, open(f"{t}/script6.json", "w"))
# The writer, told the refusal, changes nothing (four times, were it asked that often): its answer, not a candidate.
json.dump({**base, "proposer_again": [{"edits": []}] * 4}, open(f"{t}/script10.json", "w"))
EOF5
for k in 5 6 10; do
  mkdir -p "$T/live$k/skills" "$T/live$k/agents"
  cp -r "$HERE/skills/." "$T/live$k/skills/"; cp -r "$HERE/adapter/skills/." "$T/live$k/skills/"; cp -r "$HERE/adapter/records" "$T/live$k/records"; cp "$HERE/adapter/agents/"*.md "$T/live$k/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live$k/ADAPTER.md"
  extra=""; [ "$k" = 6 ] && extra="--candidates 2"
  PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run$k" \
    --model none --live "$T/live$k" --replay --script "$T/script$k.json" --every-min 60 --on-failure false --on-kept false --on-failed-run false --max-attempts 2 --cap-min 5 $extra \
    --bank "$T/none.json" --outcome "$T/s800-final$k" > "$T/stream$k.log" 2>&1 || { echo "FAIL: the stream with a follow-up did not run: $(tail -5 "$T/stream$k.log")"; exit 1; }
done
"$PY" - "$T" <<'EOF5' || exit 1
import json, os, sys
t = sys.argv[1]
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
ups = [json.loads(l) for l in open(f"{t}/run5/updates.jsonl")]
given = [(r["benchmark"], r["trigger"]) for r in map(json.loads, open(f"{t}/run5/timing.jsonl"))]
need(given[:2] == [("M2", "schedule"), ("M2", "follow_up")], f"a refused change was not followed up on its own boundary: {given}")
need(ups[0]["result"] == "skipped" and ups[0]["carried"] == 1 and "candidate 2 of at most 5 follows" in ups[0]["reason"] and ups[0]["review"]["id"] == "RV1",
     f"a change the critic refused, with no room on the clock for another, was not carried: {ups[0]['result']} {ups[0]['reason']}")
need(ups[1]["result"] == "deployed" and ups[1]["follow_up"] == {"of": "M2", "kind": "revision", "candidate": 2} and "analysis_s" not in ups[1]["timings"]
     and ups[1]["timings"]["rounds"] == 2 and ups[1]["replay"]["answers"] == 4 and "carried" not in ups[1] and not os.path.exists(f"{t}/run5/carry.json"),
     f"the follow-up did not write, replay and deploy the second candidate without a new analysis: {ups[1]['result']} {ups[1].get('reason')} {ups[1].get('timings')}")
rev = json.load(open(f"{t}/run5/revisions.json"))[0]
need(rev["candidate"] == 2 and rev["boundary"] == "M2" and rev["review"] == "RV1" and "a stand-in revision" in open(f"{t}/live5/skills/serving-plan/SKILL.md").read(),
     f"the second candidate is not recorded as such, or is not where the agent reads it: {rev.get('candidate')} {rev.get('boundary')}")
need(len(json.load(open(f"{t}/run5/reviews.json"))) == 1, "a follow-up filed a review of its own")
ups = [json.loads(l) for l in open(f"{t}/run6/updates.jsonl")]
need([u["result"] for u in ups[:2]] == ["skipped", "skipped"] and ups[0].get("carried") == 1 and "carried" not in ups[1] and "candidate 2 of 2" in ups[1]["reason"]
     and not os.path.exists(f"{t}/run6/carry.json") and json.load(open(f"{t}/run6/revisions.json")) == []
     and "a stand-in revision" not in open(f"{t}/live6/skills/serving-plan/SKILL.md").read() and "a first wording" not in open(f"{t}/live6/skills/serving-plan/SKILL.md").read(),
     f"with two candidates allowed and both refused, the failure was not left there: {[(u['result'], u['reason']) for u in ups[:3]]}")
ups = [json.loads(l) for l in open(f"{t}/run10/updates.jsonl")]
asked = [u for u in ups if u["boundary"] == "M2"]
need(len(asked) == 2 and "follow_up" in asked[1] and "made no other change" in asked[1]["reason"] and "carried" not in asked[1]
     and len(asked[1]["attempts"]) == 2 and not os.path.exists(f"{t}/run10/carry.json") and json.load(open(f"{t}/run10/revisions.json")) == [],
     f"a writer that made no other change after a refusal was asked again: {[(u['boundary'], u['result'], u['reason'], len(u.get('attempts') or [])) for u in ups[:4]]}")
print("ok: a refused change is followed by another candidate for the same failure, in a follow-up update with no analysis; the candidates of one failure are bounded, "
      "and so is the stream's time; a writer that answers a refusal with no change is not asked again; no count limits the files of a change")
EOF5
# When both analysts point at the same sentence the page already holds, the agent is reminded of it at once: no change
# is written, replayed or reviewed for it.
"$PY" - "$T" "$HERE" <<'EOF9'
import json, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
script = json.load(open(f"{t}/script.json"))
page = (here / "adapter" / "skills" / "serving-plan" / "SKILL.md").read_text()
sentence = next(l.strip() for l in page.splitlines() if "Only full traffic establishes serving income" in l)
first = script["analyst"][0]
first["issue"]["already_says"] = {"file": "skills/serving-plan/SKILL.md", "sentence": sentence}
json.dump({"analyst": [first], "probe_old": script["probe_old"], "probe_new": script["probe_new"]}, open(f"{t}/script9.json", "w"))
open(f"{t}/sentence9", "w").write(" ".join(sentence.split()))
EOF9
mkdir -p "$T/live9/skills" "$T/live9/agents"
cp -r "$HERE/skills/." "$T/live9/skills/"; cp -r "$HERE/adapter/skills/." "$T/live9/skills/"; cp "$HERE/adapter/agents/"*.md "$T/live9/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live9/ADAPTER.md"
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run9" \
  --model none --live "$T/live9" --replay --script "$T/script9.json" --every-min 60 --on-failure false --on-kept false --on-failed-run false --max-attempts 1 \
  --bank "$T/none.json" --outcome "$T/s800-final9" > "$T/stream9.log" 2>&1 || { echo "FAIL: the stream with a direct reminder did not run: $(tail -5 "$T/stream9.log")"; exit 1; }
"$PY" - "$T" <<'EOF9' || exit 1
import json, sys
t = sys.argv[1]
u = [json.loads(l) for l in open(f"{t}/run9/updates.jsonl")][0]
r = json.load(open(f"{t}/run9/revisions.json"))[0]
if (u["result"] != "reminded" or "both analysts" not in u["reason"] or "proposal_s" in u["timings"] or "replay_s" in u["timings"] or r["kind"] != "reminder"
        or r["instruction"] != open(f"{t}/sentence9").read() or r["words_added"] != 0 or r["review"] != "RV1" or not r["expected_behavior"]):
    sys.exit(f"FAIL: a sentence both analysts found on the page did not become a reminder at once: {u['result']} {u['reason']} {u['timings']} {r.get('instruction')}")
print("ok: when both analysts point at the same sentence the page already holds, the agent is reminded of it at once and nothing is written, replayed or reviewed")
EOF9
# With its changes used up the stream is the reviewer: the update gives its review and proposes nothing.
mkdir -p "$T/live8/skills" "$T/live8/agents"
cp -r "$HERE/skills/." "$T/live8/skills/"; cp -r "$HERE/adapter/skills/." "$T/live8/skills/"; cp "$HERE/adapter/agents/"*.md "$T/live8/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/live8/ADAPTER.md"
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/run8" \
  --model none --live "$T/live8" --replay --script "$T/script.json" --every-min 60 --on-failure false --on-kept false --on-failed-run false --max-attempts 1 \
  --max-updates 0 --bank "$T/none.json" --outcome "$T/s800-final8" > "$T/stream8.log" 2>&1 || { echo "FAIL: the reviewing stream did not run: $(tail -5 "$T/stream8.log")"; exit 1; }
"$PY" - "$T" <<'EOF8' || exit 1
import json, sys
t = sys.argv[1]
u = [json.loads(l) for l in open(f"{t}/run8/updates.jsonl")][0]
if u["result"] != "skipped" or "changes are used up" not in u["reason"] or u["review"]["id"] != "RV1" or "proposal_s" in u["timings"] or json.load(open(f"{t}/run8/revisions.json")):
    sys.exit(f"FAIL: with its changes used up the stream did not give its review alone: {u['result']} {u['reason']} {u['review']} {u['timings']}")
print("ok: with its changes used up the stream goes on as the reviewer: the review is given and nothing is proposed")
EOF8
mkdir -p "$T/w4" "$T/s4"
ex4() { TASK_WORKDIR="$T/w4" SE_SCRATCH="$T/s4" TASK_DEADLINE=0 TASK_INSTRUCTION="$T/none" python3 "$T/live4/skills/serving-plan/explore" "$@"; }
ex4 init > /dev/null 2>&1
beat4() { echo "{\"t\": $(date +%s), \"review\": false, \"ask\": $1}" > "$T/live4/skills/serving-plan/stream.json"; }
beat4 false
ex4 advise "does X1 say the design failed, or the attempt?" 2> /dev/null | grep -q "The outer loop takes no questions" || { echo "FAIL: a question was filed with no stream to answer it"; exit 1; }
grep -q '"kind": "ask"' "$T/w4/explore/memory.json" && { echo "FAIL: a question nobody answers was put on record"; exit 1; }
beat4 true
asked=$(ex4 advise "does X1 say the design failed, or the attempt?" 2> /dev/null)
grep -q "Filed as Q1" <<< "$asked" && grep -q "Do not wait for it" <<< "$asked" || { echo "FAIL: the agent's question was not filed, or it was told to wait: $asked"; exit 1; }
ex4 advise "and a second question" 2> /dev/null | grep -q "Q1 is being answered" || { echo "FAIL: a second question was filed while the first is being answered"; exit 1; }
sub=$(EXPLORE_BY=designer ex4 advise "a subagent's question" 2>&1 || true)
grep -q "only the main agent asks" <<< "$sub" || { echo "FAIL: a subagent asked the stream: $sub"; exit 1; }
python3 - "$T" <<'EOF4'
import json, sys, time
t = sys.argv[1]
path = f"{t}/live4/skills/serving-plan/stream-reviews.json"
rows = json.load(open(path))
rows.append({"id": "RV9", "t": time.time(), "step": 9, "boundary": "Q1", "trigger": "ask", "verdict": "continue", "answers": "Q1",
             "text": "X1 is the attempt's failure (a missing import), not the design's: fix the import and run it.", "verdicts": ["continue", "continue"],
             "failure": None, "point": None, "evidence_ids": ["X1"]})
json.dump(rows, open(path, "w"))
EOF4
told=$(ex4 now "fixing the import" --next "then the run" 2> /dev/null)
grep -q "In answer to Q1 (\"does X1 say the design failed, or the attempt?\"): X1 is the attempt's failure" <<< "$told" || { echo "FAIL: the review was not given as the answer to the agent's question: $told"; exit 1; }
grep -q "S800 example REV1 (adapter [0-9a-f]\{12\}), added to \`agents/designer.md\` for this task: an example of the loss this task's map shows" <<< "$told" \
  && grep -q "What was added: \"## Examples from this engagement" <<< "$told" && grep -q "code read: python/sglang/srt/managers/scheduler.py:1" <<< "$told" \
  || { echo "FAIL: the example was not given to the agent with its text and the code it rests on: $told"; exit 1; }
grep -q "S800 revision REV2 (adapter [0-9a-f]\{12\}), in \`serving-plan/SKILL.md\`, \`serving-plan/tunables.toml\`" <<< "$told" \
  && grep -q "At the decision you were at when it was written (after M5), your own model, asked with the changed text, answers: run the patch of P3 with its sign before the load step" <<< "$told" \
  || { echo "FAIL: the revision was not given with every file it changed and what it leads to at the agent's decision: $told"; exit 1; }
grep -q '"status": "answered"' "$T/w4/explore/memory.json" || { echo "FAIL: an answered question stays open"; exit 1; }
ex4 advise "the next question" 2> /dev/null | grep -q "Filed as Q2" || { echo "FAIL: a new question cannot be asked once the last one is answered"; exit 1; }
echo "ok: the agent asks the stream at a decision without waiting and the next review answers it; an example and a revision in several files are each told once, whole"
# The self-improving process (hermit_method = "self-improving", evolver/self_improving.py, after BoxBox): one review after a benchmark the agent filed or a
# checkpoint it saved. It retains, tells one concern at once, adds a tool that was run on real files, or changes a page
# for an error made twice; a change that fails a check never reaches the agent, and one read as harmful is taken out.
mkdir -p "$T/liveP/skills" "$T/liveP/agents" "$T/logsP/claude/projects/-w" "$T/binP" "$T/engP"
cp -r "$HERE/skills/." "$T/liveP/skills/"; cp -r "$HERE/adapter/skills/." "$T/liveP/skills/"; cp "$HERE/adapter/agents/"*.md "$T/liveP/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/liveP/ADAPTER.md"
python3 - "$T" "$HERE" <<'EOFP' || { echo "FAIL: the self-improving steps' script could not be written"; exit 1; }
import json, sys
from datetime import datetime, timezone
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
began = 1000.0
script = json.load(open(f"{t}/script.json"))
index = (here / "adapter" / "skills" / "learned-tools" / "SKILL.md").read_text()
tool = lambda name: f'#!/usr/bin/env python3\n"""{name}: two runs side by side."""\nimport sys\nprint("{name}:", " ".join(sys.argv[1:]) or "nothing")\n'
entry = lambda name: f"- `{name} RUN_A RUN_B`: the two runs' income and latency side by side; use it after every run.\n"
ability = lambda name, seen=4, smoke=("a", "b"): {"name": name, "summary": f"{name} prints two runs side by side", "use": f"{name} RUN_A RUN_B",
                                                   "replaces": "three commands typed after every run", "seen": seen, "smoke": list(smoke)}
done = lambda decision, ids, **more: {"decision": decision, "diagnosis": "the agent types the same three commands after every run", "evidence_ids": ids,
                                      "expected": "about two minutes a run, twelve runs to come", **more}
concern = lambda ids, what: {"observation": what, "evidence_ids": ids, "gap": "no repeat of one system says how far two runs of it differ",
                             "why_it_matters": "each step judged this way costs a traffic window of 15 minutes"}
replies = [
    {"done": {"decision": "retain", "diagnosis": "nothing is repeated yet", "evidence_ids": ["M1"], "expected": ""}},
    {"feedback": concern(["M2"], "M2 is read as a gain of the configuration with no second run of either system"), "done": done("feedback", ["M2"])},
    {"feedback": concern(["M4", "X1", "F2"], "M4 is read as the design's loss, and X1 says an earlier patch died at boot"),
     "files": {"skills/learned-tools/run-compare.py": tool("run-compare"), "skills/learned-tools/SKILL.md": index + entry("run-compare")},
     "done": done("ability", ["M2", "M4"], ability=ability("run-compare"))},
    {"files": {"skills/learned-tools/bad-tool.py": "#!/usr/bin/env python3\nimport sys\nsys.exit(3)\n", "skills/learned-tools/SKILL.md": index + entry("run-compare") + entry("bad-tool")},
     "done": done("ability", ["M5"], ability=ability("bad-tool"))},
    {"edits": [script["proposer"][0]["edit"]],
     "done": done("rule", ["M6"], rule={"file": "skills/serving-plan/SKILL.md", "summary": "see the change running first", "instances": ["M6"],
                                         "cost": "a window", "applies_when": "a changed engine's run is read"})},
    {"edits": [script["proposer"][0]["edit"]],
     "done": done("rule", ["M4", "M5"], rule={"file": "skills/serving-plan/SKILL.md", "summary": "see the change running before its run is read",
                                               "instances": ["M4", "M5", "M77"], "cost": "a traffic window each", "applies_when": "a changed engine's run is read"})},
    {"files": {"skills/learned-tools/wait-compare.py": tool("wait-compare"), "skills/learned-tools/SKILL.md": index + entry("run-compare") + entry("wait-compare")},
     "done": done("ability", ["M8"], ability=ability("wait-compare"))},
    {"done": {"decision": "retain", "diagnosis": "the tools are in use", "evidence_ids": ["M9"], "expected": "",
              "effects": {"REV1": {"effect": "helped", "why": "called after M5 and M6"}, "REV2": {"effect": "helped", "why": "M7's run printed its sign"},
                          "REV3": {"effect": "harmful", "why": "its output named the wrong run"}, "REV9": {"effect": "helped", "why": "no such change"}}}},
]
json.dump({"self_improving": replies}, open(f"{t}/scriptP.json", "w"))
# The agent's CLI session log: a wait of ten minutes, the same three commands three times, and the tool called twice after it arrived.
iso = lambda minute: datetime.fromtimestamp(began + minute * 60, timezone.utc).isoformat().replace("+00:00", "Z")
rows, n = [], 0
def call(minute, command, lasts=0.05, error=False):
    global n
    n += 1
    rows.append({"type": "assistant", "timestamp": iso(minute), "message": {"content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {"command": command}}]}})
    rows.append({"type": "user", "timestamp": iso(minute + lasts), "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": "ok", "is_error": error}]}})
for k, minute in enumerate((31, 61, 81)):
    call(minute, f"grep income /workspace/runs/r{k}/result.json"); call(minute + 1, "sed -n 1,5p /workspace/runs/log"); call(minute + 2, "python3 -c 'print(1)'")
call(85, "timeout 900 wait-for file /workspace/runs/r4/result.json --max 900 | tail -1", lasts=10)
call(90, "cd /ref/sglang && git apply /workspace/patches/wip/P3.patch")
call(131, "run-compare /workspace/runs/r4 /workspace/runs/r5"); call(166, "run-compare /workspace/runs/r5 /workspace/runs/r6")
open(f"{t}/logsP/claude/projects/-w/s.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
EOFP
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/explore" --out "$T/runP" --model none \
  --live "$T/liveP" --replay --script "$T/scriptP.json" --method self-improving --review always --cooldown-min 30 --max-attempts 9 --freeze-min 60 --bin "$T/binP" \
  --build-usd 60 \
  --engagement "$T/engP" --activity "$T/logsP/activity.log" --bank "$T/none.json" --outcome "$T/s800-finalP" > "$T/streamP.log" 2>&1 \
  || { echo "FAIL: the stream of self-improving steps did not run: $(tail -5 "$T/streamP.log")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOFP' || exit 1
import json, os, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(here / "hermit"))
import pipeline, trajectory
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
ups = [json.loads(l) for l in open(f"{t}/runP/updates.jsonl")]
got = [(u["boundary"], u["trigger"], u["result"]) for u in ups]
need(got[:9] == [("M1", "benchmark", "retained"), ("M2", "benchmark", "feedback"), ("M4", "benchmark", "deployed"), ("M5", "benchmark", "refused"),
                 ("M6", "benchmark", "refused"), ("M7", "benchmark", "deployed"), ("M8", "benchmark", "deployed"), ("M9", "benchmark", "retained"),
                 ("M10", "benchmark", "retained")],
     f"the self-improving steps did not open on the benchmarks half an hour apart, or did not end as scripted: {got} {[u.get('reason') for u in ups]}")
need("exited with 3" in ups[3]["reason"] and "under 2" in ups[4]["reason"] and ups[0]["feedback"]["id"] is None,
     f"a tool that fails on its own arguments, or a rule for an error made once, was not refused for that: {ups[3]['reason']} | {ups[4]['reason']}")
revs = {r["id"]: r for r in json.load(open(f"{t}/runP/revisions.json"))}
need(sorted(revs) == ["REV1", "REV2", "REV3"] and revs["REV1"]["kind"] == "ability" and revs["REV1"]["tool"] == "run-compare" and revs["REV1"]["effect"] == "helped"
     and revs["REV2"]["kind"] == "rule" and revs["REV2"]["instances"] == ["M4", "M5", "M77"][:3] and revs["REV2"]["effect"] == "helped"
     and revs["REV3"]["status"] == "rolled_back" and revs["REV3"]["effect"] == "harmful" and revs["REV1"]["status"] == revs["REV2"]["status"] == "deployed_unvalidated",
     f"the changes are not on record as an ability, a rule and an ability that was taken out: { {k: (v['kind'], v['status'], v.get('effect')) for k, v in revs.items()} }")
live, bin_ = Path(t) / "liveP" / "skills" / "learned-tools", Path(t) / "binP"
need((live / "run-compare.py").is_file() and os.access(live / "run-compare.py", os.X_OK) and (bin_ / "run-compare").is_symlink()
     and os.readlink(bin_ / "run-compare") == str(live / "run-compare.py") and "run-compare RUN_A" in (live / "SKILL.md").read_text(),
     "the tool is not where the agent runs it: its file, its command and its entry in the tools' page")
need(not (live / "wait-compare.py").exists() and not (bin_ / "wait-compare").exists() and not (bin_ / "wait-compare").is_symlink()
     and "wait-compare" not in (live / "SKILL.md").read_text() and not (live / "bad-tool.py").exists() and not (bin_ / "bad-tool").exists(),
     "a tool that was taken out, or one that was refused, is still where the agent finds it")
laid = [json.loads(l) for l in open(f"{t}/runP/installed.jsonl")]
need(any(str(bin_ / "wait-compare") in (x.get("files") or []) for x in laid) and any("removed skills/learned-tools/wait-compare.py" in (x.get("files") or []) for x in laid),
     "the second tool was not laid over and then removed again")
plan = (Path(t) / "liveP" / "skills" / "serving-plan" / "SKILL.md").read_text()
need(json.load(open(f"{t}/expect.json"))["rule"].strip() in plan, "the rule is not on the page the agent reads")
told = json.load(open(live.parent / "serving-plan" / "stream-reviews.json"))
need([r["id"] for r in told] == ["RV1", "RV2"] and all(r["kind"] == "self-improving" for r in told) and told[1]["evidence_ids"] == ["M4", "X1"]
     and ups[2]["timings"].get("feedback_told_s") is not None and "window of 15 minutes" in told[0]["text"],
     f"the feedback was not told as it was written, once each: {told}")
mat = Path(t) / "runP" / "material"
page = (mat / "b003" / "trajectory.md").read_text()
need("`wait-for`: 10.0 min" in page and "3 times: `grep` -> `sed` -> `python -c`" in page and "| M4 |" in page and "M5" not in page.split("## Runs")[1].split("##")[0],
     f"the trajectory given to a self-improving step does not show the wait, the repeated sequence and the runs up to it: {page[:600]}")
used = json.load(open(mat / "b008" / "abilities.json"))
need(used["run-compare"]["uses"] == 2 and used["run-compare"]["failed"] == 0, f"the calls of a tool since it arrived are not counted: {used}")
left = json.load(open(mat / "b003" / "boundary.json"))["left_min"]
need(abs(left - (720 - 100)) < 3, f"a self-improving step is not told how much of the engagement is left: {left}")
# When a self-improving step opens: only a benchmark or a checkpoint, a cooldown apart. A plan step, a failure, the clock and a stall open none.
mem = json.load(open(f"{t}/explore/memory.json"))
sched = pipeline.schedule_of({"schedule": {"method": "self-improving", "cooldown_min": 30}, "deadline": mem["deadline"]}, mem)
state = {"given": [], "last_t": 0.0, "attempts": 0}
ev = pipeline.step_events(mem, [{"t": 1000.0 + 70 * 60, "message": "a checkpoint"}])
need([e["id"] for e in ev[:4]] == ["M1", "M2", "CK1", "M3"] and not any(e.get("id") in ("X1", "F2") for e in ev), "a self-improving step's events are not the benchmarks and the checkpoints alone")
now = 1000.0 + 75 * 60
found = pipeline.boundary({**mem, "measurements": mem["measurements"][:2]}, {**state, "given": ["M1"], "last_t": 1000.0 + 30 * 60}, sched, [], now, False,
                          checkpoints=[{"t": 1000.0 + 70 * 60, "message": "a checkpoint"}])
need(found and found[0]["id"] == "CK1" and found[1] == "checkpoint", f"a checkpoint the agent saved did not open a self-improving step: {found}")
none = pipeline.boundary({**mem, "measurements": mem["measurements"][:2]}, {**state, "given": ["M1", "M2"], "last_t": 1000.0 + 60 * 60}, sched, [], 1000.0 + 300 * 60, False)
need(none is None, f"with no new benchmark or checkpoint a self-improving step opened (the clock, a stall): {none}")
soon = pipeline.boundary({**mem, "measurements": mem["measurements"][:3]}, {**state, "given": ["M1", "M2"], "last_t": 1000.0 + 60 * 60}, sched, [], 1000.0 + 81 * 60, False)
need(soon is None, f"a self-improving step opened inside the cooldown of the last one: {soon}")
spent = pipeline.schedule_of({"schedule": {"method": "self-improving", "budget_usd": 5}, "deadline": mem["deadline"]}, mem)
need(pipeline.boundary(mem, {**state, "spent_usd": 6.0}, spent, [], 1000.0 + 300 * 60, False) is None,
     "a self-improving step opened with the stream's money spent")      # held, not ended: the stream lives to its freeze
# The digest's own arithmetic.
rows = trajectory.calls(f"{t}/logsP")
d = trajectory.digest(rows, mem)
need(len(rows) == 13 and d["hours"][1]["blocked_min"] == 10.0 and d["hours"][1]["engine_edits"] == 1 and trajectory.uses(rows, ["run-compare"], 1000.0 + 140 * 60)["run-compare"]["uses"] == 1,
     f"the trajectory's digest miscounts: {len(rows)} calls, {d['hours'][:2]}")
print("ok: a self-improving step opens only on a benchmark or a checkpoint, a cooldown apart; it retains, tells its concern at once, adds a tool that ran on real "
      "arguments, or changes a page for an error made twice; a failing tool and a rule for one error are refused; a change read as harmful is taken out")
EOFP
mkdir -p "$T/wP" "$T/sP"
exP() { TASK_WORKDIR="$T/wP" SE_SCRATCH="$T/sP" TASK_DEADLINE=0 TASK_INSTRUCTION="$T/none" python3 "$T/liveP/skills/serving-plan/explore" "$@"; }
exP init > /dev/null 2>&1
toldP=$(exP now "reading the admission path" --next "then its batching" 2> /dev/null)
grep -q "S800's self-improving process added a tool (REV1), usable now: \`run-compare RUN_A RUN_B\`: run-compare prints two runs side by side" <<< "$toldP" \
  && grep -q "It replaces work your trajectory shows 4 times: three commands typed after every run" <<< "$toldP" \
  && grep -q "S800 tool \`wait-compare\` (REV3) is withdrawn (its output named the wrong run)" <<< "$toldP" \
  && grep -q "From the self-improving process's reading of your trajectory: a concern and the records it rests on" <<< "$toldP" \
  && grep -q "S800 revision REV2" <<< "$toldP" || { echo "FAIL: the agent was not told of the tool, the withdrawn tool, the rule and the concern: $toldP"; exit 1; }
exP now "the same again" 2> /dev/null | grep -q "S800 self-improving step\|S800 tool\|self-improving step's review" && { echo "FAIL: a self-improving step's news was told twice"; exit 1; }
# After the engagement a tool is carried by its use, a rule by what a later self-improving step read of it, and nothing that was taken out.
mkdir -p "$T/fake-runP/files/agent-logs" "$T/fake-runP/files/workspace" "$T/rrsiP"
cp -r "$T/runP" "$T/fake-runP/files/agent-logs/hermit"; cp -r "$T/logsP/claude" "$T/fake-runP/files/agent-logs/claude"; cp -r "$T/explore" "$T/fake-runP/files/workspace/explore"
echo '{"task": "a-task", "agent_config": {"model": "m"}}' > "$T/fake-runP/run.json"
cp -r "$HERE/adapter" "$T/rrsiP/adapter"
python3 "$HERE/hermit/promote.py" --run "$T/fake-runP" --agent "$T/rrsiP" --json > "$T/promoteP.json" 2> "$T/promoteP.err" || { echo "FAIL: the promotion of self-improving steps failed: $(tail -3 "$T/promoteP.err")"; exit 1; }
python3 - "$T" <<'EOFP' || exit 1
import json, sys
from pathlib import Path
t = Path(sys.argv[1])
r = json.load(open(t / "promoteP.json"))
kept, left = {k["id"] for k in r["kept"]}, {x["id"]: x["why"] for x in r["left"]}
tools = t / "rrsiP" / "adapter" / "skills" / "learned-tools"
ok = (kept == {"REV1", "REV2"} and "rolled back" in left.get("REV3", "") and (tools / "run-compare.py").is_file() and not (tools / "wait-compare.py").exists()
      and "run-compare RUN_A" in (tools / "SKILL.md").read_text() and "wait-compare" not in (tools / "SKILL.md").read_text() and not r["check"])
if not ok:
    sys.exit(f"FAIL: the harness did not carry the tool that was used and the rule that helped, and those alone: kept {kept}, left {left}, check {r['check']}")
print("ok: the agent is told of a tool, a withdrawn one and a concern once each; after the engagement the tool that was called and the rule that helped are carried")
EOFP
# The self-improving process's algorithm (accounts.py; hermit_review = "targeted"): code counts where the GPU's and the agent's time went,
# names the largest recoverable loss, and tells the agent of it in words at once. The same count, read again two runs later,
# says whether that worked; only when it did not, or when the loss is handwork a tool removes, is the reviewer asked to change
# the harness, and a change is judged by the loss it was made for.
mkdir -p "$T/exploreA" "$T/liveA/skills" "$T/liveA/agents" "$T/logsA/claude/projects/-w" "$T/binA" "$T/engA"
cp -r "$HERE/skills/." "$T/liveA/skills/"; cp -r "$HERE/adapter/skills/." "$T/liveA/skills/"; cp "$HERE/adapter/agents/"*.md "$T/liveA/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/liveA/ADAPTER.md"
python3 - "$T" "$HERE" <<'EOFA' || { echo "FAIL: the accounts' fixture could not be written"; exit 1; }
import json, sys
from datetime import datetime, timezone
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
began = 1000.0
def run(i, kind, income, minute, seed=1, point="P2", engine="stock"):
    return {"id": f"M{i}", "t": began + minute * 60, "t_start": began + minute * 60 - 1200, "t_end": began + minute * 60, "kind": kind, "income": income, "gate": 1,
            "seed": seed, "window_s": 1200, "load": 4, "engine": engine, "serve": f"s{i}", "point": point, "layer": "config"}
ms = [run(1, "first", 20.0, 30), run(2, "config", 30.0, 55), run(3, "engine", 29.0, 85, point="P3", engine="e1"),
      run(4, "seed", 28.0, 105, seed=2), run(5, "seed", 27.0, 125, seed=3), run(6, "repeat", 30.1, 145), run(7, "seed", 28.2, 165, seed=2),
      run(8, "seed", 27.1, 185, seed=3), run(9, "repeat", 29.9, 205), run(10, "engine", 36.0, 240, point="P4", engine="e2"),
      run(11, "config", 36.2, 260, point="P4", engine="e2"), run(12, "engine", 35.0, 300, point="P4", engine="e3")]
json.dump({"began": began, "deadline": began + 43200, "stock_engine": "stock", "measurements": ms,
           "points": {"P2": {"title": "a configuration", "layer": "config", "status": "completed", "attempts": [1]},
                      "P3": {"title": "a scheduler design", "layer": "scheduler", "status": "open", "attempts": [1]},
                      "P4": {"title": "a cache design", "layer": "cache", "status": "open", "attempts": [1]},
                      "P5": {"title": "a kernel design", "layer": "kernel", "status": "open", "attempts": []}},
           "records": [], "reviews": []}, open(f"{t}/exploreA/memory.json", "w"))
open(f"{t}/exploreA/journal.jsonl", "w").write("")
index = (here / "adapter" / "skills" / "learned-tools" / "SKILL.md").read_text()
tool = lambda name: f'#!/usr/bin/env python3\n"""{name}: one call for work typed by hand."""\nimport sys\nprint("{name}:", " ".join(sys.argv[1:]) or "nothing")\n'
entry = lambda name, what: f"- `{name} ...`: {what}\n"
def reply(name, what, ids, index_now):
    return {"files": {f"skills/learned-tools/{name}.py": tool(name), "skills/learned-tools/SKILL.md": index_now + entry(name, what)},
            "done": {"decision": "ability", "diagnosis": "the loss the accounts name is mechanical work", "evidence_ids": ids, "expected": "the loss's minutes",
                     "ability": {"name": name, "summary": what, "use": f"{name} ...", "replaces": "what the agent does by hand", "seen": 4, "smoke": ["a"]}}}
first = reply("seed-batch", "queue the seeds of one hedge in one call", ["M4", "M5"], index)
again = reply("check-plan", "say which checks a kept change still needs", ["M5", "M7"], index + entry("seed-batch", "queue the seeds of one hedge in one call"))
second = reply("run-stat", "one call for the three commands typed after every run", ["M10"],
               index + entry("seed-batch", "queue the seeds of one hedge in one call") + entry("check-plan", "say which checks a kept change still needs"))
json.dump({"self_improving": [first, again, second]}, open(f"{t}/scriptA.json", "w"))
iso = lambda minute: datetime.fromtimestamp(began + minute * 60, timezone.utc).isoformat().replace("+00:00", "Z")
rows, n = [], 0
def call(minute, command):
    global n
    n += 1
    rows.append({"type": "assistant", "timestamp": iso(minute), "message": {"content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {"command": command}}]}})
    rows.append({"type": "user", "timestamp": iso(minute + 0.02), "message": {"content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": "ok", "is_error": False}]}})
for k in range(14):                                # between M9 and M10: the same three commands, fourteen times
    call(207 + 2 * k, "grep income /workspace/runs/r/result.json"); call(207.5 + 2 * k, "sed -n 1,5p /workspace/runs/log"); call(208 + 2 * k, "python3 -c 'print(1)'")
call(262, "run-stat /workspace/runs/r"); call(301, "run-stat /workspace/runs/r")     # after M10 the agent runs the tool it was given
open(f"{t}/logsA/claude/projects/-w/s.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
EOFA
# Pass an explicit `--build-usd 60` cap matching the scripted steps under test.
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/exploreA" --out "$T/runA" --model none \
  --live "$T/liveA" --replay --script "$T/scriptA.json" --method self-improving --review targeted --cooldown-min 30 --max-attempts 7 --freeze-min 60 --bin "$T/binA" \
  --build-usd 60 \
  --engagement "$T/engA" --activity "$T/logsA/activity.log" --bank "$T/none.json" --outcome "$T/s800-finalA" > "$T/streamA.log" 2>&1 \
  || { echo "FAIL: the stream of targeted self-improving steps did not run: $(tail -5 "$T/streamA.log")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOFA' || exit 1
import json, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(here / "hermit"))
import accounts
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
ups = [json.loads(l) for l in open(f"{t}/runA/updates.jsonl")]
got = [(u["boundary"], u["result"], u.get("target")) for u in ups]
why = f"{got} | {[u.get('reason') for u in ups]}"
# No step answers a loss with words. A step moves the harness's policy (priced by playing the engagement forward), or the
# reviewer changes the harness for a loss the policy does not answer, or both; with nothing worth changing there is no step.
need(not any(u["result"] in ("note", "feedback") for u in ups) and not (Path(t) / "liveA" / "skills" / "serving-plan" / "stream-reviews.json").is_file(),
     f"a self-improving step answered a loss with words: {why}")
need(got[0][:2] == ("M1", "revised") and got[1][:2] == ("M3", "revised") and ("M5", "deployed", "checks") in got and ("M7", "deployed", "checks") in got
     and ("M10", "deployed", "handwork") in got and sum(1 for g in got if g[2] == "checks") == 2,
     f"the steps did not go: a move of the policy at each of the first benchmarks, the reviewer for the checks (twice, then left), the reviewer for handwork: {why}")
moves = [u["policy"]["moves"][0] for u in ups if u.get("policy") and u["policy"].get("moves")]
need(len(moves) >= 5 and all({"knob", "from", "to", "end", "end_se", "avg"} <= set(m) for m in moves) and ups[0]["policy"]["moves"][0]["knob"] == "build"
     and ups[0]["policy"]["moves"][0]["end"] > 2 * ups[0]["policy"]["moves"][0]["end_se"] > 0 and "designs_run" in ups[0]["policy"]["seen"],
     f"a step did not price its moves on the engagement played forward: {[u.get('policy') for u in ups[:2]]}")
need(not any(u["usage"] for u in ups if u["result"] in ("priced", "revised") and not u.get("target")), "a step that only moved the policy used a model")
# The policy is a file of the adapter (skills/serving-plan/policy.toml): every move is a version of the adapter, checked
# by its check, committed in Hermit's tree, laid over what the agent's harness reads at once, and saved with the run.
import subprocess
import revise
policy = revise.policy_of(Path(t) / "runA" / "laid")
live_policy = revise.policy_of(Path(t) / "liveA")
tree = subprocess.run(["git", "-C", f"{t}/runA/hermit/trees/s800", "show", "stream:skills/serving-plan/policy.toml"], capture_output=True, text=True)
need(tree.returncode == 0 and revise.policy_from(tree.stdout) == policy, f"the policy the steps moved is not in Hermit's own tree of the adapter: {tree.stdout[-300:]} {tree.stderr[-200:]} {policy}")
need(revise.policy_of(Path(t) / "s800-finalA") == policy, f"the adapter saved with the run does not hold the policy the steps moved: {revise.policy_of(Path(t) / 's800-finalA')} {policy}")
need(not (Path(t) / "runA" / "policy.json").exists() and not (Path(t) / "liveA" / "skills" / "serving-plan" / "policy.json").exists(), "a policy is still kept outside the adapter")
shipped = (here / "adapter" / "skills" / "serving-plan" / "policy.toml").read_text()
text = (Path(t) / "liveA" / "skills" / "serving-plan" / "policy.toml").read_text()
need([a for a, b in zip(shipped.splitlines(), text.splitlines()) if a != b and a.split("=")[0].strip() not in revise.RANGES] == [] and len(shipped.splitlines()) == len(text.splitlines()),
     "a move of the policy changed more of its file than the knobs' values")
# A step is a revision: every row of the record is a version of the adapter (a move of the policy, a tool or a rule), a
# review that built nothing valid, or a look that found nothing to revise, which is no step: it used no model, started
# no cooldown and is not among the steps the stream counts.
state = json.load(open(f"{t}/runA/stream.json"))
looks = [u for u in ups if u["result"] == "priced"]
steps = [u for u in ups if u.get("is_step")]
need(all(u["result"] in ("revised", "deployed", "retained", "refused", "skipped", "priced", "ended") for u in ups) and not any(u["usage"] or u.get("asked") for u in looks)
     and all(u["result"] in ("revised", "deployed") for u in steps) and not any(u["result"] in ("revised", "deployed") and not u["is_step"] for u in ups)
     and state["attempts"] == len(steps) and int(state.get("looks") or 0) == len([u for u in ups if not u["is_step"] and u["result"] != "ended" and not u.get("final")]),
     f"a step that revised nothing is counted as a step, or a look is: {why} {state}")
need(len(steps) >= 5, f"fewer than five steps revised the harness: {why}")
ivs = {iv["id"]: iv for iv in json.load(open(f"{t}/runA/interventions.json"))}
pol = [iv for iv in ivs.values() if iv["key"] == "policy"]
moves_kept = [r for r in json.load(open(f"{t}/runA/revisions.json")) if r.get("kind") == "policy"]
need(len(moves_kept) == len(pol) and all(r["file"] == revise.POLICY_FILE and r["files"] == [revise.POLICY_FILE] and r["adapter"] and len(r["parts"][0]["blocks"]) == 1
                                         and (Path(t) / "runA" / "revisions" / f"{r['id']}.diff").is_file() for r in moves_kept),
     f"a move of the policy is not kept as a change of the adapter (its file, its digest, its one changed line, its diff): {moves_kept[:2]}")
back = {}
for iv in pol:
    need(iv["knob"] not in back or back[iv["knob"]] != iv["to"] or iv["priced"] >= 0.015, f"a knob was moved back on less than the bar for it: {pol}")
    back[iv["knob"]] = iv["from"]
default = {"race": False, "build": 0, "wait": 1, "rework": False, "attempts": 1, "design": False}
need(policy == live_policy and policy["build"] >= 1 and len(pol) >= 3 and all(iv["status"] in ("kept", "moved back") and iv["priced"] > 0 for iv in pol)
     and sum(1 for k in default if policy.get(k) != default[k]) >= 2 and set(default) <= set(policy),
     f"the policy the steps moved is not the one beside the design manager: {policy} {live_policy} {pol}")
rest = [iv for iv in ivs.values() if iv["key"] != "policy"]
need([(iv["key"], iv["level"]) for iv in rest] == [("checks", 2), ("checks", 2), ("handwork", 2)] and rest[2]["status"] == "helped" and rest[2]["after"] == 0 and rest[2]["baseline"] > 15
     and rest[2]["verified_over"]["uses"] >= 1 and all(iv["status"] in ("no_effect", "worse", "left") for iv in rest[:2]),
     f"the reviewer's changes were not read again by the count each was made for: {[(iv['key'], iv['level'], iv['status'], iv['baseline'], iv.get('after')) for iv in rest]}")
revs = {r["id"]: r for r in json.load(open(f"{t}/runA/revisions.json"))}
tools = {r["tool"]: r for r in revs.values() if r.get("kind") == "ability"}
need(set(tools) == {"seed-batch", "check-plan", "run-stat"} and tools["seed-batch"]["effect"] == "no_effect" and tools["run-stat"]["effect"] == "helped"
     and "`handwork`" in tools["run-stat"]["effect_note"] and tools["run-stat"]["priced"]["minutes_saved"] >= 10 and 55 < tools["run-stat"]["priced"]["per_round_s"] < 70
     and tools["run-stat"]["priced"]["tool_call_s"] < tools["run-stat"]["priced"]["per_round_s"]
     and tools["seed-batch"]["priced"]["loss"] == "checks" and tools["seed-batch"]["priced"]["at_most_minutes"] >= 10,
     f"a tool is not judged by the loss it was built for, or one built for handwork is not priced on the recorded trajectory: { {k: (v.get('tool'), v.get('effect'), v.get('effect_note')) for k, v in revs.items()} }")
notices = json.load(open(Path(t) / "liveA" / "skills" / "serving-plan" / "revisions.json"))
moved = [n for n in notices if n["kind"] == "policy"]
need(len(moved) >= 3 and all(n["instruction"] and n["priced"]["end"] > 0 and n["status"] == "deployed" for n in moved) and "builder" in moved[0]["instruction"],
     f"a move of the policy is not told with what the harness now does and what it was priced at: {moved}")
asked = (Path(t) / "runA" / "hermit" / "stream").glob("step_*/output/report.md")
page = (Path(t) / "runA" / "material" / "b003" / "accounts.md").read_text()
need("| check | 2 |" in page and "Binding: **checks**" in page and "The time these accounts cover" in page, f"the accounts given to a self-improving step do not show the classes and the binding loss: {page[:500]}")
# The accounts' own arithmetic, and the rule that picks what a self-improving step does.
mem = json.load(open(f"{t}/exploreA/memory.json"))
cls = {r["id"]: r["class"] for r in accounts.classify(mem)}
need(cls == {"M1": "baseline", "M2": "sprint", "M3": "candidate", "M4": "check", "M5": "check", "M6": "check", "M7": "check", "M8": "check", "M9": "check",
             "M10": "candidate", "M11": "harvest", "M12": "candidate"}, f"the runs are not classed as the accounts say: {cls}")
acc = accounts.account(mem, [], 1000.0 + 85 * 60, 1000.0 + 125 * 60)
need(acc["binding"]["key"] == "checks" and acc["binding"]["minutes"] == 24.0 and accounts.metric(acc, "checks") == 36.0 and accounts.metric(acc, "flat") == 0.0,
     f"the loss of two checks after a hedge is not counted as one check's GPU time: {acc['losses']}")
reading = [{"t": 1000.0 + 60 * (90 + k * 0.2), "end": 1000.0 + 60 * (90 + k * 0.2) + 1, "s": 1.0, "tool": "Bash", "error": False, "background": False,
            "text": ("grep -n foo /ref/sglang/a.py", "sed -n 1,40p /ref/sglang/a.py", "grep -rn bar /ref/sglang")[k % 3]} for k in range(45)]
quiet = accounts.account(mem, reading, 1000.0 + 85 * 60, 1000.0 + 125 * 60)
need(not any(x["key"] == "handwork" for x in quiet["losses"]), f"reading code (grep, sed) was counted as handwork a tool could do: {quiet['losses']}")
# An hour with no call and no turn (the login was gone) is not the agent's loss: no idle time and no missing candidate is counted in it.
gone = [{"t": 1000.0 + 60 * m, "end": 1000.0 + 60 * m + 5, "s": 5.0, "tool": "Bash", "error": False, "background": False, "text": "explore next"} for m in (301, 302, 372, 373)]
later = {**mem, "measurements": mem["measurements"] + [{**mem["measurements"][-1], "id": "M13", "kind": "config", "t": 1000.0 + 380 * 60,
                                                        "t_start": 1000.0 + 360 * 60, "t_end": 1000.0 + 380 * 60}]}
with_gap, without = accounts.account(later, gone, 1000.0 + 300 * 60, 1000.0 + 381 * 60), accounts.account(later, [], 1000.0 + 300 * 60, 1000.0 + 381 * 60)
need(with_gap["now"]["down_min"] > 69 and with_gap["now"]["idle_min"] < without["now"]["idle_min"] - 50 and not any(x["key"] in ("idle", "supply") for x in with_gap["losses"])
     and any(x["key"] in ("idle", "supply") for x in without["losses"]), f"time the agent was down is counted as its loss: {with_gap['now']} {with_gap['losses']}")
# A candidate that lost with a paying part inside (the run's post-mortem) and was not run again is a loss; run again, it is not.
hid = json.loads(json.dumps(mem))
hid["measurements"][2]["postmortem"] = {"base": "M2", "parts": {"decode": 0.11, "prefill": 0.0, "cache": -0.17}, "modelled": -0.06, "measured": -0.03}
left = accounts.account(hid, [], 1000.0 + 85 * 60, 1000.0 + 200 * 60)
found = next((x for x in left["losses"] if x["key"] == "abandoned"), None)
need(found and "P3 (M3): decode was worth +11% while cache took -17%" in found["text"] and found["minutes"] == 24.0 and set(found["ids"]) == {"M3", "P3"},
     f"a candidate that lost with a paying part inside and was never run again is not counted: {left['losses']}")
hid["measurements"].insert(3, {**hid["measurements"][2], "id": "M3b", "t": 1000.0 + 100 * 60, "t_start": 1000.0 + 80 * 60, "t_end": 1000.0 + 100 * 60, "postmortem": None})
need(not any(x["key"] == "abandoned" for x in accounts.account(hid, [], 1000.0 + 85 * 60, 1000.0 + 200 * 60)["losses"]), "a design that was run again is counted as abandoned")
need(not any(x["key"] == "abandoned" for x in acc["losses"]), "a candidate with no post-mortem is counted as abandoned")
need(accounts.verdict(36.0, 20.0) == "helped" and accounts.verdict(36.0, 30.0) == "no_effect" and accounts.verdict(36.0, 50.0) == "worse", "the verdict on a loss read again is wrong")
sys.path.insert(0, str(here / "hermit" / "evolver"))
import self_improving
b = {"key": "checks"}
need(self_improving.target(None, [], 0, 1.0)[0] == "retain" and self_improving.target(b, [], 0, 1.0)[0] == "review" and self_improving.target({"key": "handwork"}, [], 0, 1.0)[0] == "review"
     and self_improving.target(b, [{"id": "IV1", "key": "checks", "level": 2, "status": "open"}], 0, 1.0)[0] == "wait"
     and self_improving.target(b, [{"id": "IV1", "key": "checks", "level": 2, "status": "no_effect"}], 0, 1.0)[0] == "review"
     and self_improving.target(b, [{"id": "IV1", "key": "checks", "level": 2, "status": "helped", "t": 0}], 3600, 1.0)[0] == "retain"
     and self_improving.target(b, [{"id": "IV1", "key": "checks", "level": 2, "status": "helped", "t": 0}], 9000, 1.0)[0] == "review"
     and self_improving.target(b, [{"id": "IV1", "key": "checks", "level": 2, "status": "no_effect"}, {"id": "IV2", "key": "checks", "level": 2, "status": "no_effect"}], 0, 1.0)[0] == "retain"
     and self_improving.target({"key": "handwork", "gram": ["a", "b", "c"]}, [{"id": "IV1", "key": "handwork", "level": 2, "status": "left", "gram": ["a", "b", "c"]}], 0, 1.0)[0] == "retain"
     and self_improving.target({"key": "handwork", "gram": ["x", "b", "c"]}, [{"id": "IV1", "key": "handwork", "level": 2, "status": "left", "gram": ["a", "b", "c"]}], 0, 1.0)[0] == "review"
     and self_improving.target(b, [{"id": "IV1", "key": "checks", "level": 2, "status": "left"}], 0, 1.0)[0] == "retain"
     and all(self_improving.target({"key": k}, [], 0, 1.0)[0] == "retain" for k in ("unbuilt", "supply", "blocked", "unrun", "abandoned"))
     and not any(self_improving.target({"key": k}, past, 0, 1.0)[0] in ("note", "staff") for k in accounts.LOSSES for past in ([], [{"id": "IV1", "key": k, "level": 2, "status": "no_effect"}])),
     "the rule that picks what a step does about a loss is wrong: the reviewer for a loss its change could remove, the policy for the ones it answers, never words")
# Verify that a learned tool against `blocked` requires at least two runs to evaluate and is marked `unused` if never invoked.
iv = {"key": "blocked", "baseline": 39.0}
need(not self_improving.due(iv, {"runs": 1, "minutes": 50.0}, 1.0) and self_improving.due(iv, {"runs": 2, "minutes": 31.0}, 1.0)
     and self_improving.due(iv, {"runs": 0, "minutes": 91.0}, 1.0) and not self_improving.due(iv, {"runs": 2, "minutes": 20.0}, 1.0)
     and self_improving.due({"key": "idle"}, {"runs": 0, "minutes": 46.0}, 1.0),
     "a loss that comes with a traffic run is read again before it had its runs")
need(self_improving.reading(iv, {"metric": 0.0, "uses": 0}) == "unused" and self_improving.reading(iv, {"metric": 0.0, "uses": 2}) == "helped"
     and self_improving.reading(iv, {"metric": 0.0}) == "helped" and self_improving.reading(iv, {"metric": 60.0, "uses": 0}) == "worse"
     and self_improving.target({"key": "blocked"}, [{"id": "IV1", "key": "blocked", "level": 2, "status": "unused", "t": 0}], 9000, 1.0)[0] == "retain",
     "a tool the agent never ran is credited with the loss that fell beside it")
# Build-line staffing: when `unbuilt` persists, the self-improving step launches a background builder for the first open
# design, files its report upon completion, and releases its slot.
import os, stat, subprocess, tempfile, time as clock
began = 1000.0
wait = lambda minute, minutes, bg=False: {"t": began + minute * 60, "end": began + (minute + minutes) * 60, "s": minutes * 60.0, "tool": "Bash",
                                         "text": "wait-for file /workspace/runs/x/result.json --max 1500", "error": False, "file": None, "background": bg}
line_mem = {"began": began, "deadline": began + 43200, "stock_engine": "stock",
            "measurements": [{"id": "M1", "t": began + 1800, "t_start": began + 600, "t_end": began + 1800, "kind": "first", "income": 20.0, "gate": 1, "seed": 1,
                              "window_s": 1200, "load": 4, "engine": "stock", "serve": "s1", "point": "P1", "layer": "config"}],
            "points": {"P1": {"title": "baseline", "layer": "config", "status": "completed", "attempts": [1]},
                       "P5": {"title": "a kernel", "layer": "kernel", "status": "open", "attempts": []},
                       "P7": {"title": "a cache design", "layer": "cache", "status": "open", "attempts": []}}, "records": [], "reviews": []}
waits = [wait(40, 20), wait(65, 20), wait(90, 10, bg=True)]
acc = accounts.account(line_mem, waits, began + 35 * 60, began + 100 * 60, working=[(began + 45 * 60, began + 55 * 60)])
un = next((x for x in acc["losses"] if x["key"] == "unbuilt"), None)
need(un and un["minutes"] == 30.0 and un["ids"] == ["P5", "P7"] and un in acc["above"] and not any(x["key"] == "blocked" for x in acc["losses"]),
     f"waiting with nobody building is not counted (40 min of foreground waits less 10 with a subagent working; a background wait is none): {acc['losses']}")
busy = {**line_mem, "builders": {"P5": {"by": "kda", "status": "building"}, "P7": {"by": "x", "status": "delivered"}}}
need(not any(x["key"] == "unbuilt" for x in accounts.account(busy, waits, began + 35 * 60, began + 100 * 60)["losses"]), "a line with every design taken is counted as unbuilt")
# A builder's patch delivered and given no window while windows go to an unchanged engine is a loss too (half of the
# delivered patches on the recorded engagements never ran).
run_at = lambda i, minute, kind: {"id": f"M{i}", "t": began + minute * 60, "t_start": began + minute * 60 - 1200, "t_end": began + minute * 60, "kind": kind, "income": 20.0,
                                  "gate": 1, "seed": 1, "window_s": 1200, "load": 4, "engine": "stock", "serve": f"s{i}", "point": "P1", "layer": "config"}
queued = {**line_mem, "builders": {"P5": {"by": "kda", "status": "delivered", "delivered": began + 60 * 60, "t": began + 40 * 60}},
          "measurements": line_mem["measurements"] + [run_at(2, 50, "config"), run_at(3, 95, "repeat"), run_at(4, 120, "repeat"), run_at(5, 145, "repeat")]}
acc = accounts.account(queued, [], began + 55 * 60, began + 150 * 60)
ur = next((x for x in acc["losses"] if x["key"] == "unrun"), None)
need(ur and "P5's patch was delivered 90 min ago" in ur["text"] and ur["ids"][0] == "P5" and ur["minutes"] >= 40,
     f"a delivered patch with no window while windows went to an unchanged engine is not counted: {acc['losses']}")
ran = {**queued, "builders": {"P5": {**queued["builders"]["P5"], "applied": True}}}
need(not any(x["key"] == "unrun" for x in accounts.account(ran, [], began + 55 * 60, began + 150 * 60)["losses"]), "a patch that ran is counted as unrun")
import builder
tmp = Path(tempfile.mkdtemp(dir=t))
ws, out = tmp / "ws", tmp / "out"
(ws / "explore" / "briefs").mkdir(parents=True); (ws / "patches").mkdir(); out.mkdir()
(ws / "explore" / "memory.json").write_text(json.dumps({"builders": {}}))
fake_explore, fake_cli = tmp / "explore", tmp / "claude"
fake_explore.write_text(f"""#!/usr/bin/env python3
import json, os, sys
ws = {str(ws)!r}; a = sys.argv[1:]
open(ws + "/calls.log", "a").write(json.dumps([os.environ.get("EXPLORE_BY"), a]) + chr(10))
mem = json.load(open(ws + "/explore/memory.json"))
if a[:2] == ["line", "--json"]:
    taken = set(mem["builders"])
    print(json.dumps({{"building": [], "slots_free": 3, "waiting": [], "runs": 1, "rework": [],
                      "unbuilt": [x for x in [{{"id": "P5", "layer": "kernel", "title": "a kernel", "by": "kda"}}, {{"id": "P7", "layer": "cache", "title": "a cache design", "by": "sglang-engineer"}}] if x["id"] not in taken]}}))
elif a[0] == "build" and "--started" not in a and "--done" not in a:
    brief = ws + "/explore/briefs/" + a[1] + ".md"; open(brief, "w").write("the brief")
    mem["builders"][a[1]] = {{"by": a[3], "brief": brief, "patch": ws + "/patches/" + a[1] + ".patch", "status": "building"}}
    json.dump(mem, open(ws + "/explore/memory.json", "w"))
elif a[0] == "report":
    open(ws + "/report-" + (a[a.index("--design") + 1] if "--design" in a else a[a.index("--by") + 1]) + ".txt", "w").write(sys.stdin.read())
""")
fake_cli.write_text("""#!/usr/bin/env python3
import json, os, sys, time
prompt = sys.argv[-1]
design = os.environ["S800_BUILDER"]
time.sleep(float(os.environ.get("FAKE_SLEEP", "1.5")))
if design.startswith("scout"):
    print(json.dumps({"result": "SOURCES: sglang#123 chunk-aligned checkpoints; fails when chunks are unaligned", "total_cost_usd": 0.5, "num_turns": 4}))
    sys.exit(0)
if design.startswith("designer"):
    open(os.getcwd() + "/prompt-" + design + ".txt", "w").write(prompt)
    path = os.getcwd() + "/explore/memory.json"
    mem = json.load(open(path))
    mem.setdefault("records", []).extend({"id": f"I{k}", "kind": "idea", "by": "designer", "status": "open", "t": time.time(), "design": None} for k in (1, 2, 3))
    json.dump(mem, open(path, "w"))
    print(json.dumps({"result": "VERDICT: three candidates for the largest loss, in order", "total_cost_usd": 2.0, "num_turns": 9}))
    sys.exit(0)
if os.environ.get("FAKE_PATCH", "1") == "1":
    patch = [w for w in prompt.split() if w.endswith(design + ".patch")][0]
    open(patch, "w").write("diff --git a/x b/x" + chr(10))
print(json.dumps({"result": "VERDICT: delivered for " + design + chr(10) + "NEXT: run it", "total_cost_usd": 1.5, "num_turns": 7}))
""")
for f in (fake_explore, fake_cli):
    f.chmod(f.stat().st_mode | stat.S_IEXEC)
os.environ.update({"S800_EXPLORE": str(fake_explore), "S800_BUILDER_CLI": str(fake_cli)})
bp = {"workspace": str(ws), "logs": str(tmp / "logs"), "model": "m", "effort": "max"}
row, why = builder.start(bp, out, "the main agent waited 30 min with nobody building", clock.time() + 600)
need(row and (row["design"], row["by"]) == ("P5", "kda") and builder.alive(row), f"no builder was started for the first open design: {row} {why}")
need(builder.start(bp, out, "again", clock.time() + 600) == (None, "a builder this process started is still working") and builder.keep(bp, out, 1, "again", clock.time() + 600)[0] == [],
     "a second builder was started beside the first when the policy asks for one")
need(builder.reap(bp, out) == [], "a builder still working was filed as ended")
for _ in range(100):
    if not builder.alive(row): break
    clock.sleep(0.1)
ended = builder.reap(bp, out)
calls = [json.loads(l) for l in open(ws / "calls.log")]
need(len(ended) == 1 and ended[0]["status"] == "delivered" and ended[0]["cost_usd"] == 1.5 and "VERDICT: delivered for P5" in (ws / "report-P5.txt").read_text()
     and ["kda", ["report", "--by", "kda", "--design", "P5"]] in calls and any(c[0] is None and c[1][:5] == ["build", "P5", "--by", "kda", "--started"] and c[1][5] == "--pid" for c in calls)
     and not any("--done" in c[1] for c in calls) and builder.spent(out) == 1.5 and len(builder.spans(out)) == 1,
     f"a builder that delivered its patch was not filed: {ended} {calls}")
os.environ.update({"FAKE_PATCH": "0", "FAKE_SLEEP": "30"})
made, why2 = builder.keep(bp, out, 1, "the policy asks for one builder working", clock.time() - 1)          # its time is up at once
row2 = made[0] if made else None
need(len(made) == 1 and row2["design"] == "P7" and row2["by"] == "sglang-engineer", f"the policy's builder was not replaced on the next open design: {made} {why2}")
ended = builder.reap(bp, out)
calls = [json.loads(l) for l in open(ws / "calls.log")]
need(len(ended) == 1 and ended[0]["status"] == "ended" and ended[0].get("stopped") and any(c[1][:2] == ["build", "P7"] and "--done" in c[1] for c in calls)
     and "no report" in (ws / "report-P7.txt").read_text(), f"a builder past its time was not stopped and its place freed: {ended}")
need(builder.start(bp, out, "again", clock.time() + 600)[1] == "the build line has no open design that nobody is building", "a design got a second builder from the process")
# With the line empty and the policy's `design` on, the designer takes a builder's place, and its first two candidates become designs.
need(builder.keep(bp, out, 1, "keep the line working", clock.time() + 600)[0] == [], "the designer was started though the policy does not ask for it")
made, why3 = builder.keep(bp, out, 1, "keep the line working", clock.time() + 600, design=True)
need(len(made) == 1 and made[0]["role"] == "designer" and builder.keep(bp, out, 1, "again", clock.time() + 600, design=True)[0] == [], f"an empty line did not get the designer, once: {made} {why3}")
for _ in range(100):
    if not builder.alive(made[0]): break
    clock.sleep(0.1)
ended = builder.reap(bp, out)
calls = [json.loads(l) for l in open(ws / "calls.log")]
need(len(ended) == 1 and ended[0]["status"] == "ended" and ended[0]["promoted"] == ["I1", "I2"] and ended[0]["ideas"] == 3 and ended[0]["cost_usd"] == 2.0
     and [None, ["add", "--idea", "I1"]] in calls and [None, ["add", "--idea", "I2"]] in calls and [None, ["add", "--idea", "I3"]] not in calls
     and "three candidates" in (ws / "report-designer.txt").read_text(), f"the designer's first two candidates did not become designs: {ended}")
# A candidate becomes a design as soon as the designer files it, once, while it is still working; and its first message says where the engagement stands.
mem_before = (ws / "explore" / "memory.json").read_text()
mem = json.loads(mem_before)
row = {"design": "designer-7", "by": "designer", "role": "designer", "status": "building", "pid": 1, "t": clock.time() + 100, "until": clock.time() + 600}
mem.setdefault("records", []).append({"id": "I7", "kind": "idea", "by": "designer", "status": "open", "t": clock.time() + 101, "design": None})
(ws / "explore" / "memory.json").write_text(json.dumps(mem))
rows0 = builder.started(out)
builder.save(out, rows0 + [row])
first, again = builder.promote(bp, out), builder.promote(bp, out)
kept = next(r for r in builder.started(out) if r["design"] == "designer-7")
need(first == ["I7"] and again == [] and kept["promoted"] == ["I7"] and kept["ideas"] == 1 and kept.get("first_design_min") is not None
     and sum(1 for l in open(ws / "calls.log") if json.loads(l) == [None, ["add", "--idea", "I7"]]) == 1, f"a filed candidate did not become a design once, while the designer worked: {first} {again} {kept}")
builder.save(out, rows0)
mem["measurements"] = [{"id": "M4", "t": 5.0, "gate": 1, "income": 61.5, "point": "P2", "load": 8, "seed": 1, "kind": "engine", "map": {"share": {"decode": 0.7, "prefill": 0.2, "queue": 0.1}}}]
mem["points"] = {"P2": {"layer": "scheduler", "status": "active", "title": "warm first"}, "P5": {"layer": "cache", "status": "open", "title": "host tier"}, "P1": {"layer": "config", "status": "completed", "title": "baseline"}}
(ws / "explore" / "memory.json").write_text(json.dumps(mem))
stands = builder.standing(bp)
(ws / "explore" / "memory.json").write_text(mem_before)
need("M4" in stands and "decode 70%" in stands and "P2 [scheduler, active] warm first (M4)" in stands and "P5 [cache] host tier" in stands and "P1" not in stands, f"the designer is not told where the engagement stands: {stands}")
# With `scout` set, a search session comes before the designer, and what it found is in the designer's first message.
sp = {**bp, "scout": True}
made_s, why_s = builder.keep(sp, out, 1, "keep the line working", clock.time() + 600, design=True)
need(len(made_s) == 1 and made_s[0]["role"] == "scout" and made_s[0]["by"] == "prior-art" and made_s[0]["until"] <= clock.time() + 60 * builder.SCOUT_MIN + 1
     and builder.keep(sp, out, 1, "again", clock.time() + 600, design=True)[0] == [], f"the search did not come before the designer, once: {made_s} {why_s}")
for _ in range(100):
    if not builder.alive(made_s[0]): break
    clock.sleep(0.1)
found = builder.reap(sp, out)
need(len(found) == 1 and found[0]["status"] == "ended" and "sglang#123" in found[0]["report"] and "sglang#123" in (ws / "report-prior-art.txt").read_text(), f"the scout's sources were not kept: {found}")
made_d, why_d = builder.keep(sp, out, 1, "keep the line working", clock.time() + 600, design=True)
need(len(made_d) == 1 and made_d[0]["role"] == "designer", f"the designer did not follow the search: {made_d} {why_d}")
for _ in range(100):
    if not builder.alive(made_d[0]): break
    clock.sleep(0.1)
said = (ws / ("prompt-" + made_d[0]["design"] + ".txt")).read_text()
need("sglang#123" in said and "the scout's report" in said and "Search before you reason" in said, f"the designer was not given what the search found: {said[-400:]}")
builder.reap(sp, out)
# Request the designer again whenever the build line is empty within the session budget, even after prior empty sessions.
need(not hasattr(builder, "designer_spent"), "empty designer sessions still stop the refill")
print("ok: the accounts class every run and count the losses; a self-improving step answers no loss with words: it moves the harness's policy on the engagement played "
      "forward, keeps the policy's builders working, and gives the reviewer a loss the policy does not answer; a tool is judged by the loss it was built for")
EOFA
# Reviews that produce no valid adapter change do not count as steps: policy moves remain steps, while empty reviews
# deploy nothing, emit no notice, start no cooldown, mark their loss as left, and stop after `EMPTY_REVIEWS`.
mkdir -p "$T/liveB/skills" "$T/liveB/agents" "$T/binB" "$T/engB"
cp -r "$HERE/skills/." "$T/liveB/skills/"; cp -r "$HERE/adapter/skills/." "$T/liveB/skills/"; cp "$HERE/adapter/agents/"*.md "$T/liveB/agents/"; cp "$HERE/adapter/ADAPTER.md" "$T/liveB/ADAPTER.md"
echo '{"self_improving": []}' > "$T/scriptB.json"
# Strip `single` and `idle` sections from the test priors so `choose()` selects no policy move and isolates empty-review behavior.
"$PY" -c "import json, sys; d = json.load(open(sys.argv[1])); [d.pop(k, None) for k in ('single', 'idle')]; json.dump(d, open(sys.argv[2], 'w'))" \
  "$HERE/hermit/priors.json" "$T/priorsB.json"
ENGSIM_PRIORS="$T/priorsB.json" PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" "$HERE/hermit/stream.py" --explore "$T/exploreA" --out "$T/runB" --model none \
  --live "$T/liveB" --replay --script "$T/scriptB.json" --method self-improving --review targeted --cooldown-min 30 --max-attempts 7 --freeze-min 60 --bin "$T/binB" \
  --build-usd 60 \
  --engagement "$T/engB" --activity "$T/logsA/activity.log" --bank "$T/none.json" --outcome "$T/s800-finalB" > "$T/streamB.log" 2>&1 \
  || { echo "FAIL: the stream with a reviewer that builds nothing did not run: $(tail -5 "$T/streamB.log")"; exit 1; }
PYTHONPATH="${S800_HERMIT_PATH:-}${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$T" "$HERE" <<'EOFB' || exit 1
import json, sys
from pathlib import Path
t, here = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, str(here / "hermit"))
sys.path.insert(0, str(here / "hermit" / "evolver"))
import revise, self_improving
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
ups = [json.loads(l) for l in open(f"{t}/runB/updates.jsonl")]
why = [(u.get("boundary"), u["result"], u.get("target"), u.get("is_step"), bool(u.get("asked"))) for u in ups]
state = json.load(open(f"{t}/runB/stream.json"))
steps = [u for u in ups if u.get("is_step")]
empty = [u for u in ups if u.get("review_built") is False]
revs = json.load(open(f"{t}/runB/revisions.json"))
need(steps and all(u["result"] == "revised" and u.get("revision") for u in steps) and all(r["kind"] == "policy" and r["file"] == revise.POLICY_FILE for r in revs)
     and len(revs) == len(steps) == state["attempts"], f"with a reviewer that builds nothing, the steps on record are not exactly the moves of the policy: {why} {state}")
need(1 <= len(empty) <= self_improving.EMPTY_REVIEWS and state.get("empty_reviews") == len(empty) and all(u["result"] in ("retained", "skipped", "refused") or (u["result"] == "revised" and u["revision_of_policy"]) for u in empty)
     and len({u["target"] for u in empty}) == len(empty) and any(not u["is_step"] for u in empty),
     f"a review that built nothing was counted as a step by itself, asked twice for one loss, or not bounded: {why} {state}")
need(not (Path(t) / "liveB" / "skills" / "serving-plan" / "stream-reviews.json").is_file() and not list((Path(t) / "liveB" / "skills" / "learned-tools").glob("*.py")),
     "a review that built nothing told the agent something or left a tool")
ivs = json.load(open(f"{t}/runB/interventions.json"))
need(all(iv["status"] == "left" for iv in ivs if iv["key"] != "policy") and sum(1 for iv in ivs if iv["key"] != "policy") == len(empty),
     f"the loss of a review that built nothing is not left: {[(iv['key'], iv['status']) for iv in ivs]}")
# a look after such a review comes at the next benchmark, not a cooldown later: the review started none
bounds = [u.get("boundary") for u in ups if u["result"] != "ended"]
first = next(i for i, u in enumerate(ups) if u in empty and not u["is_step"])
need(first + 1 < len(bounds) and int(bounds[first + 1][1:]) - int(bounds[first][1:]) == 1, f"a review that built nothing started a cooldown: {why}")
print(f"ok: a review that builds nothing is not a step: {len(steps)} steps on record, each a version of the adapter; {len(empty)} review(s) built nothing, "
      "deployed and told nothing, started no cooldown, and their losses were left")
EOFB
echo PASS
