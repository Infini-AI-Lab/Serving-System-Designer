"""StreamingRRSIEvolver: RRSI's proposal discipline for a harness that is adapted while the engagement runs.

RRSI (Hermit's `rrsi_adapter` method) searches over evaluated candidates: m proposals a round, each rolled out on an
evolve set, ranked against a noise-calibrated floor, over many rounds. One serving engagement has no evolve set and
no second trial: the engine and the plan change under every measurement, so two scores of the stream are not two
trials of one harness. This Evolver keeps the parts of RRSI that regularize a proposal, drops the parts that rank
one, and puts something in the place of each part it drops:

  kept      the analyst's reading of the evidence and of the edit history; one bounded, hypothesis-driven proposal;
            the component tag, checked against the diff; the critic's review before anything is deployed; check_spec
  dropped   candidate rollouts, the noise calibration, the empirical ranking, the score frontier

  RRSI has                               the stream has instead
  rollouts of each candidate on tasks    a decision replay: the same model is asked this engagement's own past decisions
                                         again, from the records as they stood before each, with the page as it was and
                                         as changed. No GPU.
  a noise floor                          every point is asked with the old page too (the control), and two analysts,
                                         in sessions of their own, must name the same failure before anything is proposed
  a population of candidates             a bank (../bank.py): revisions that earlier engagements deployed, with what was
                                         read of each afterwards; the proposer takes one that fits before writing one
  many rounds                            many engagements: each run's revisions and refusals are folded into the bank

What a step is. The pipeline hands over a boundary: a settled moment of the engagement, with the evidence ledger up
to it (../evidence.py). The step then runs, under one clock:

  1. two analysts, side by side, each in a session of its own that is kept across steps. Each reads the ledger and the
     history; says for every revision deployed earlier what followed (observed, contradicted, not yet exercised) and
     whether it is defective in itself; and names at most one decision-making failure that the ledger supports and
     S800's instructions did not prevent, with the decision points to test a change on: one or two that failed, one
     or two that held. A reading counts only where both give it, a defect only where both name it, and a failure only
     where both name the same one (two shared records, or the same kind of decision and one shared record).
  2. the proposer: one change, in one file of the run's editable surface, of at most `max_added_words` added words,
     from the bank where an entry fits, with done.json: the records, the suspected failure, the hypothesis, when the
     changed instruction applies, what the agent should then be seen to do, and what would contradict it. While it
     writes, the replay's old-page answers are already being asked: they depend on the decision points alone.
  3. the replay's new-page answers, side by side.
  4. the critic: a fresh session reads the diff, done.json, the cited records and the replay, and passes it or objects.

The stream as the advisor. A step is opened at a decision point of the agent, and it has three kinds
of answer. The review (below). A revision, which is the four stages above with two differences from RRSI's one
edit: it is one hypothesis in as many files of the surface as it needs (the instruction, and what the tools show and
decide by: a role page, a setting, a direction on the horizon; `max_files` sets a count, and none is set by default:
the update's clock, the word budget of each file and the critic bound a change), and the replay also asks the decision the agent is
at now, so that the agent is told what the changed harness leads to there. And an extension: when no failure can be
tested but both analysts name a gap (a page that has nothing on what this task's records show), a researcher adds one
worked example to that page from the engine's source; the code checks that it only adds and that the code it names
exists, a critic opens that code, and there is no replay because no decision went wrong.

The review. The stream is the engagement's reviewer, and a review does not wait for a revision. Each analyst also
writes a review of the path: a verdict (continue, switch, drop) and what the records say the agent should do at its
next decision. As soon as the two analyses are in (two to three minutes after the boundary), what both of them found
is told to the agent at its next boundary: the verdict where both give the same one, and the failure both named with
the decision it was made at, what the agent did there and what the records favoured. That happens whether or not a
change to a page is then proposed, survives the replay and the critic, and is deployed: a refused revision used to
mean that two readers had found a costly decision and the agent heard nothing. A review names this engagement's own
runs and designs; it goes to this agent and into no page. One that gives time or risk as a reason against a design,
or advises a precision below the task's, is not delivered (the adapter's lint).

A reminder. The replay can show that the page as it was already leads to the wanted action: then the instruction is
right and was not applied, and new words would not help. The critic refuses the change and may name that sentence
(`remind`); the page is left as it was, and the revision recorded is a reminder: the design manager tells the agent
the sentence with the records that show it was not applied, and shows it again at the moment it applies.

A second opinion, and another candidate after a refusal. What only one analyst named is put to the other, which
confirms or refuses it from the ledger. A refusal is not the end of the failure or gap a change was written for: a
candidate the code's checks refuse (over the budget, outside the surface, a record the ledger does not hold), one the
critic refuses, and one the clock ran out on are each followed by another, written on the reasons and on what the
model did with the last one's words in the replay. It is written in the same update while its clock has eight minutes
left, and otherwise in a follow-up update, which the pipeline opens next: no analysis, two thirds of an update's
clock, all of it for the candidate, its replay and a fresh critic. `candidates` (5) bounds how many one failure gets.
The adapter is as it was after every refusal, the engagement goes on, the agent is told nothing of a refusal, and
the refusals are shown to the engagement's later updates.
A defective revision is rolled back instead of proposing (the rollback is the step's one change). An accepted change
is recorded as `deployed_unvalidated`: nothing here shows it is better, only that it passed the replay and the review.

params (stream.py writes them):
  model, effort, home, env, web_search, tools   the sessions' settings, as Hermit's AgentEvolver takes them
  history          the stream's directory: revisions.json (every revision, with what followed) and updates.jsonl (every
                   step: what it did, how long each stage took, what it cost)
  surface          the files a change may touch, as paths or patterns in the adapter
  max_added_words  the budget of one change, in each file it touches; max_files: how many it may touch (0: no count)
  candidates       how many candidates one failure or gap gets, over its update and the follow-ups
  anneal_words, growth_words   RRSI's two budgets for a stream: each change deployed lowers the next one's words by
                   anneal_words (to half the budget at the least), and the adapter gains at most growth_words net in an
                   engagement, after which a change replaces text instead of adding it
  model, probe_model   the learner's model (the agent's own unless the harness names another), and the agent's model,
                   which the decision replay's probes always run on: a probe stands in for the agent
  engine           the engine's source: an extension's sources are checked against it
  cap_min          the clock of one step, all stages together. Each stage has its share (SHARES): the analysts must end
                   by 35% of it, the proposer by 60%, the replay by 78%, the critic by the end, and time a stage leaves
                   is the next one's, ensuring early stages cannot starve downstream proposal and review stages
  bank             the bank of earlier engagements' revisions (bank.json); absent or empty: nothing is offered
  probe_effort     the effort of the replay's sessions; empty: the agent's own. Every probe of a step runs concurrently,
                   so replay wall time equals the slowest single probe
  live             the install roots: a review is put beside `explore` there the moment it is filed
  logs, yield_at   the agent's log directory and the share of a usage window at which the stream gives way
                   (../yielding.py): before every stage the step asks whether the account is the agent's alone now, and
                   then starts no further session
  script           tests: a JSON file of canned replies in place of the model
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import difflib
import fnmatch
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from hermit.agent.base.interface import Limits, make
from hermit.agent.evolver.agent import AgentEvolver
from hermit.agent.evolver.base import StepContext, StepResult

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bank as bank_module  # noqa: E402
import evidence  # noqa: E402
import yielding  # noqa: E402

OUTCOMES = ("observed", "contradicted", "not_exercised")
VERDICTS = ("continue", "switch", "drop")
DEFECTS = ("invalid_command", "contradiction", "misapplied")
KINDS = ("design_choice", "evidence_before_a_decision", "reading_a_failed_experiment", "stopping", "where_to_look_next",
         "measurement", "load_and_seeds")                 # what kind of decision a failure is about: one way two analysts agree
DONE_FIELDS = ("evidence_ids", "failure", "hypothesis", "summary", "applies_when", "expected_behavior", "contradicting_observation")
APPLIES_AT = ("run_planned", "run_filed", "design_added", "design_closed", "any")     # where the design manager shows a revision again
CASES_MAX = 2               # decision points of each kind (failing, holding) the replay asks
MIN_STAGE_S = 60            # a stage is not started with less than this left on the step's clock
SHARES = {"analyst": 0.35, "proposer": 0.60, "replay": 0.78, "critic": 1.0,      # by when each stage ends, as a share of the step's clock
          "researcher": 0.70}                                                       # ... and an extension's research, in the proposer's place
PROBES_AT_ONCE = 10         # every point with the pages as they were and as changed, and the decision the agent is at
CANDIDATES = 5              # candidates written for one failure or gap, over its update and the follow-ups: a refusal is not the end
FOLLOW_UP = 2 / 3           # a follow-up update's clock, as a share of an update's: it has no analysis to make
FOLLOW_SHARES = {"analyst": 0.0, "proposer": 0.40, "researcher": 0.50, "replay": 0.68, "critic": 1.0}
EXTENSION_REMOVED = 45      # words an extension may take out: the placeholder of an empty section, or a sentence of the page that
                            # gets the condition under which the example holds instead (about two lines); it adds, it does not rewrite
REPAIR_MIN_S = 480          # another candidate is not started with less than this left on the step's clock
ANNEAL_WORDS = 15           # RRSI's annealed edit budget: each change deployed in the engagement lowers the next one's words by this,
ANNEAL_FLOOR = 0.5          # ... down to this share of the budget. Late changes have less of the engagement left to show in
GROWTH_WORDS = 500          # RRSI's cost rule: the net words the adapter may gain in one engagement. Past it a change replaces
                            # text, it does not add: every word is read by every later agent, in every loop
OPENED_BY = {"kept": "a run that set a new best: the agent keeps that version and chooses what comes next",
             "failed_run": "a run that failed its gate: what the agent does with that is the decision to look at",
             "stall": "a stall: no main benchmark has completed for an hour of a 12-hour engagement. Ask what holds the loop (a build with no "
                      "end, the same check again and again, a server that does not come up, micro-benchmarks ahead of a planned run) and say it"}
SERVES = ("loop_time", "gain_per_loop", "first_proposal")     # which of the harness's three numbers a change is to raise
EXTENSION_FIELDS = ("evidence_ids", "failure", "hypothesis", "summary", "applies_when", "expected_behavior", "contradicting_observation", "sources")
DERIVED = {"skills/serving-plan/codebook.md": "skills/serving-plan/codebook.json"}      # a page written from another file is not a change of its own


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def snapshot(adapter):
    """{path: text} of every file a learner could touch: all of the adapter but its fixed part and git's own."""
    out = {}
    for p in sorted(Path(adapter).rglob("*")):
        rel = p.relative_to(adapter).as_posix()
        if p.is_file() and not rel.startswith((".hermit/", ".git/")) and rel not in ("README.md", "exports.yaml"):
            out[rel] = p.read_text(errors="replace")
    return out


def restore(adapter, before):
    """The adapter's files as they were: a refused proposal leaves nothing behind."""
    now = snapshot(adapter)
    for rel, text in before.items():
        if now.get(rel) != text:
            (Path(adapter) / rel).write_text(text)
    for rel in set(now) - set(before):
        (Path(adapter) / rel).unlink()


def digest(files):
    h = hashlib.sha256()
    for rel in sorted(files):
        h.update(rel.encode() + b"\0" + files[rel].encode() + b"\0")
    return h.hexdigest()[:12]


def blocks(before, after):
    """The changed blocks of one file as (old text, new text), and the words added and removed."""
    a, b = before.splitlines(keepends=True), after.splitlines(keepends=True)
    out, added, removed = [], 0, 0
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        old, new = "".join(a[i1:i2]), "".join(b[j1:j2])
        out.append([old, new])
        added += len(new.split())
        removed += len(old.split())
    return out, added, removed


PASSAGE_GAP = 6             # unchanged lines between two changed places that are shown with them, so the passage reads whole


def passage(before, after):
    """Extract modified passages from `after`, including unchanged lines within `PASSAGE_GAP` lines of each edit so
    multi-line instructions read coherently in revision notices (joining distant spans with `[...]`)."""
    a, b = before.splitlines(), after.splitlines()
    spans = [[j1, j2] for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal" and j2 > j1]
    merged = []
    for lo, hi in spans:
        if merged and lo - merged[-1][1] <= PASSAGE_GAP:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return "\n[...]\n".join("\n".join(b[lo:hi]).strip("\n") for lo, hi in merged)


def component_of(rel):
    """RRSI's component vocabulary, read from the path as Hermit's rrsi-adapter template defines the evidence for each
    tag: a file under skills/ or a page of the records is `skill`, a role page `subagent`, a settings file `config`, any
    other prose `prompt`."""
    if rel.startswith(("skills/", "records/")) and rel.endswith(".md"):
        return "skill"
    if rel.startswith("agents/"):
        return "subagent"
    if rel.endswith((".toml", ".json", ".yaml")):
        return "config"
    return "prompt"


def issue_of(analysis, known):
    """An analyst's issue, kept only as far as the ledger holds it: its cited records and its decision points that are
    records of the ledger. None when it names no failure or cites nothing the ledger has."""
    issue = analysis.get("issue") if isinstance(analysis, dict) else None
    if not isinstance(issue, dict) or not str(issue.get("failure") or "").strip():
        return None
    cited = [str(i) for i in issue.get("evidence_ids") or [] if str(i) in known]
    if not cited:
        return None
    cases = [c for c in issue.get("cases") or [] if isinstance(c, dict) and c.get("kind") in ("failing", "holding")
             and str(c.get("at")) in known and str(c.get("did") or "").strip() and str(c.get("wanted") or "").strip()]
    says = issue.get("already_says") if isinstance(issue.get("already_says"), dict) else None
    return {"failure": " ".join(str(issue["failure"]).split()), "evidence_ids": cited, "kind": issue.get("kind") if issue.get("kind") in KINDS else None,
            "instruction_gap": issue.get("instruction_gap"), "file": issue.get("file"), "cases": cases,
            "already_says": {"file": str(says.get("file") or ""), "sentence": " ".join(str(says.get("sentence") or "").split())} if says else None}


def agreed(a, b):
    """(the failure both analysts named, or None; why not). The same failure is one that rests on the same records:
    two shared, or one shared and the same kind of decision. The first analyst's wording stands; the decision points
    are the first's, then the second's that it did not name."""
    if not a and not b:
        return None, "neither analyst found a decision-making failure that the ledger supports"
    if not a or not b:
        return None, "only one of the two analysts found a failure: " + (a or b)["failure"][:200]
    shared = set(a["evidence_ids"]) & set(b["evidence_ids"])
    if not (len(shared) >= 2 or (shared and a["kind"] and a["kind"] == b["kind"])):
        return None, f"the two analysts named different failures: \"{a['failure'][:150]}\" and \"{b['failure'][:150]}\""
    cases, seen = [], set()
    for c in a["cases"] + b["cases"]:
        if str(c["at"]) not in seen and sum(1 for x in cases if x["kind"] == c["kind"]) < CASES_MAX:
            seen.add(str(c["at"]))
            cases.append({k: c[k] for k in ("kind", "at", "did", "wanted")})
    return {**a, "cases": cases, "confirmed_by": b["failure"][:400], "shared_records": sorted(shared)}, ""


def gap_of(analysis, known, surface, files):
    """An analyst's gap: something this engagement's records show about the task that a page of the surface has no
    example for. Kept only as far as the ledger and the surface hold it; None otherwise."""
    gap = analysis.get("gap") if isinstance(analysis, dict) else None
    if not isinstance(gap, dict) or not str(gap.get("what") or "").strip():
        return None
    cited = [str(i) for i in gap.get("evidence_ids") or [] if str(i) in known]
    file = str(gap.get("file") or "")
    if not cited or file not in files or not any(fnmatch.fnmatch(file, pattern) for pattern in surface):
        return None
    return {"what": " ".join(str(gap["what"]).split())[:600], "evidence_ids": cited, "file": file,
            "layer": str(gap.get("layer") or "").strip().lower() or None, "research": " ".join(str(gap.get("research") or "").split())[:500]}


def same_gap(a, b):
    """(the gap both analysts named, or None; why not). The same gap rests on a shared record and is placed in the same
    page, or is about the same layer. The first analyst's wording and page stand."""
    if not a and not b:
        return None, "neither analyst found a page that lacks what this task's records show"
    if not a or not b:
        return None, "only one of the two analysts named a gap: " + (a or b)["what"][:200]
    shared = set(a["evidence_ids"]) & set(b["evidence_ids"])
    if not shared or not (a["file"] == b["file"] or (a["layer"] and a["layer"] == b["layer"])):
        return None, f"the two analysts named different gaps: \"{a['what'][:150]}\" and \"{b['what'][:150]}\""
    return {**a, "confirmed_by": b["what"][:400], "shared_records": sorted(shared)}, ""


def pages_text(pages):
    """The pages a replay's session is given, each under its path."""
    return "\n\n".join(f'<page file="{rel}">\n{text}\n</page>' for rel, text in pages)


class StreamingRRSIEvolver(AgentEvolver):
    supports_resume = True

    # ------------------------------------------------------------------------------------------------ the records
    def paths(self, ctx):
        home = Path(ctx.params["history"])
        home.mkdir(parents=True, exist_ok=True)
        return home / "revisions.json", home / "updates.jsonl", home / "revisions"

    def boundary(self, ctx):
        """The step's material: the directory the pipeline filled for this boundary (one task a step)."""
        root = ctx.workspace.learning_material / "current" / "trajectories"
        dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
        if not dirs:
            return None, {}, {"records": [], "summary": {}}
        return dirs[0], read_json(dirs[0] / "boundary.json", {}), read_json(dirs[0] / "evidence.json", {"records": [], "summary": {}})

    # ------------------------------------------------------------------------------------------------ the sessions
    def scripted(self, ctx, role, missing=None):
        """Tests: the next canned reply of this role (`missing` when the script has no such role), or None when the
        run has a model."""
        path = ctx.params.get("script")
        if not path:
            return None
        script = read_json(path, {}) or {}
        if role not in script:
            return {} if missing is None else missing
        used = ctx.workspace.state / f"script-{role}"
        n = int(used.read_text()) if used.is_file() else 0
        used.write_text(str(n + 1))
        replies = script[role] or []
        return replies[n] if n < len(replies) else {}

    def session(self, ctx, role, prompt, left, resume=None, tools=(), workspace=None, effort=None, model=None):
        """One session under the step's clock: (the handle to resume it, usage, why it failed or None, its last
        message). The learner's model is the agent's own unless the harness names another (`model`); a probe of
        the decision replay stands in for the agent and always runs on the agent's (`probe_model`). Its event log
        is kept with the step's output."""
        kind = "codex" if str(ctx.params.get("backend") or "") == "codex" else "claude"      # the CLI the engagement runs on (stream.py backend_of)
        settings = {**self.settings(ctx, kind), "log": ctx.workspace.output / f"{role}.jsonl"}
        if effort:
            settings["effort"] = effort
        if model:
            settings["model"] = model
        began = time.time()
        run = lambda handle, seconds: make(kind, settings).run(prompt, workspace=workspace or ctx.workspace.adapter.parent,
                                                                   tools=[t for name, t in ctx.tools.items() if name in tools],
                                                                   limits=Limits(timeout_s=max(1.0, seconds)), session=handle)
        result = run(resume, left)
        earlier = []
        if result.exit_code not in (0, None) and not result.timed_out and self.login_renewed(settings["log"]) and left - (time.time() - began) > MIN_STAGE_S:
            # If the host renewed the OAuth access token mid-session (revoking the prior token with HTTP 401), retry
            # once in the remaining stage budget; the symlinked credential file in `agent_home` exposes the new token.
            earlier = list(result.usage or [])
            time.sleep(3)
            result = run(result.session or resume, left - (time.time() - began))
        extra = getattr(result, "extra", None) or {}
        # Record account usage-window readings from each learner session log (`../yielding.py`), and yield to the main
        # agent if the account refuses a learner session due to quota or rate limits.
        yielding.note(ctx.params["history"], yielding.last_reading(settings["log"]), role)
        why = ("stopped by the Trainer" if ctx.cancel is not None and ctx.cancel.is_set() else "ran out of the step's clock" if result.timed_out
               else "the model's account did not serve the session (a usage limit, or the provider)"
               if extra.get("refused") or (extra.get("unavailable") and not extra.get("served")) or "usage limit" in str(result.reply or "").lower()
               or "hit your" in str(result.reply or "").lower()
               else f"the session exited with {result.exit_code}" if result.exit_code not in (0, None) else None)
        if why and why.startswith("the model's account"):
            yielding.give_way(ctx.params["history"], f"the account refused a session of the learner ({role})")
        return result.session, earlier + list(result.usage or []), why, (result.reply or "").strip()

    def login_renewed(self, log):
        """Whether a session's event log ends on the account refusing its login (a 401): the token it started with was
        renewed under it. Read from the log's tail; no token is in it."""
        try:
            with open(log, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 60000))
                tail = f.read().decode(errors="replace")
        except OSError:
            return False
        return "authentication_failed" in tail or '"error_status": 401' in tail or "OAuth token" in tail

    def gives_way(self, ctx):
        """Why this step starts no further session, or "": the account is the agent's alone now (../yielding.py)."""
        p = ctx.params
        return yielding.stop(p["history"], p.get("logs") or None, p.get("yield_at") or yielding.YIELD_AT)[1]

    def fill(self, name, ctx, **values):
        ws = ctx.workspace
        text = (HERE / "prompts" / name).read_text()
        values = {"adapter": ws.adapter, "task_info": ws.task_info, "output": ws.output, "state": ws.state, **values}
        asked = set(re.findall(r"\{([a-z_]+)\}", text))               # the names this prompt asks for (a JSON example's braces hold more than a name)
        missing = sorted(asked - set(values))
        if missing:
            raise KeyError(f"the prompt {name} asks for {', '.join(missing)}, which the step does not give it")
        for key, value in values.items():
            text = text.replace("{" + key + "}", str(value))
        return text

    # ------------------------------------------------------------------------------------------------ one step
    def step(self, ctx: StepContext) -> StepResult:
        p = ctx.params
        if (p.get("method") or "rrsi") == "self-improving":
            # One review of the agent's trajectory, after BoxBox: retain, feedback, an ability or a rule (self_improving.py).
            sys.path.insert(0, str(HERE)) if str(HERE) not in sys.path else None
            import self_improving
            return self_improving.run(self, ctx, sys.modules[__name__])
        began = time.time()
        revisions_path, updates_path, kept = self.paths(ctx)
        kept.mkdir(parents=True, exist_ok=True)
        revisions = read_json(revisions_path, []) or []
        material, boundary, ledger = self.boundary(ctx)
        # A follow-up: the last update's change was refused, and this step writes another candidate for the same failure
        # or gap. It has no analysis to make, so its clock is shorter and all of it is the candidate's.
        carry_path = Path(p["history"]) / "carry.json"
        carry = read_json(carry_path) if boundary.get("trigger") == "follow_up" else None
        follow = isinstance(carry, dict) and carry.get("kind") in ("revision", "extension")
        cap = float(p.get("cap_min") or 30) * 60 * (FOLLOW_UP if follow else 1.0)
        clock = lambda: cap - (time.time() - began)
        deadline = {role: began + cap * share for role, share in (FOLLOW_SHARES if follow else SHARES).items()}
        left = lambda role: max(0.0, deadline[role] - time.time())                       # this stage's time, to its own end
        minutes = lambda role: max(1, int(left(role) // 60))
        candidates = max(1, int(p.get("candidates") or CANDIDATES))
        script = read_json(p["script"], {}) if p.get("script") else None
        # What was written for this failure so far, in this update and the ones it follows: how many candidates, how many
        # of them a critic judged, and each with why it was refused.
        tried = {"n": int(carry.get("tries") or 0), "judged": int(carry.get("judged") or 0), "attempts": list(carry.get("attempts") or [])} if follow \
            else {"n": 0, "judged": 0, "attempts": []}

        def again(role):
            """Whether another candidate is written in this update after a refusal: the failure has candidates left, the
            clock has room for one, the account is not the agent's alone, and (tests) the script has another proposal.
            The stages' ends are then set anew in what is left of the step's clock."""
            rest = clock()
            if tried["n"] >= candidates or rest < REPAIR_MIN_S or (script is not None and role not in script) or self.gives_way(ctx):
                return False
            now = time.time()
            deadline.update({"proposer": now + rest * 0.25, "researcher": now + rest * 0.40, "replay": now + rest * 0.62, "critic": began + cap})
            return True

        def withdrawn(problem):
            """Return True if a repair attempt intentionally made no file edits (`nothing was changed`), indicating the
            writer declined to propose another candidate rather than needing further retries."""
            return problem == "nothing was changed" and len(tried["attempts"]) > 1

        def left_there(what):
            tried["n"] = candidates                     # nothing follows: no candidate in this update, no follow-up
            return finish("skipped", f"told why the last candidate was refused, the writer made no other {what}: the failure is left there, "
                                     "and later updates are shown the refusals")

        def spent(stage, since):
            timings[stage] = round(timings.get(stage, 0.0) + time.time() - since, 1)

        def earlier_text():
            """What the writer of the next candidate is told of the ones before it: the last one's reasons in full, the
            earlier ones in a line each."""
            last = tried["attempts"][-1] if tried["attempts"] else {}
            lines = [f"- {o}" for o in last.get("objections") or []]
            before_it = tried["attempts"][:-1]
            if before_it:
                lines += ["", "Earlier candidates for the same thing, refused too. Do not write one of them again:"]
                lines += [f"- \"{str(x.get('summary') or 'no summary')[:160]}\": {'; '.join(str(o) for o in x.get('objections') or [])[:300]}" for x in before_it]
            return "\n".join(lines)

        def told_of_earlier(who):
            """What a critic is told of a candidate that follows refused ones."""
            judged = [x for x in tried["attempts"] if x.get("by") == "The critic"]
            if not judged:
                return ""
            return (f"This is the {who}'s candidate {tried['n']} for this. Earlier ones were refused for:\n"
                    + "\n".join(f"- {o}" for x in judged[-2:] for o in x.get("objections") or [])
                    + "\nJudge this one on its own, by the same rules. Object as well if it only rewords an earlier one without answering those objections.")

        def left_text():
            more = candidates - tried["n"]
            return (f"This is candidate {tried['n']} of at most {candidates} for it. " + ("If it is refused too, another may follow: write the one you "
                    "think most likely to hold, not a safer wording of the last." if more > 0 else "It is the last: no further one is written."))
        known = {str(r["id"]) for r in ledger.get("records") or [] if r.get("id")}
        surface = list(p.get("surface") or [])
        surface_text = "\n".join(f"- `{s}`" for s in surface)
        max_files = max(0, int(p.get("max_files") or 0))                 # 0: no count limits the files of one change
        files_text = f"at most {max_files} files in all" if max_files else "as many further files as the one hypothesis needs"
        bank = bank_module.load(p.get("bank"))
        before = snapshot(ctx.workspace.adapter)
        timings, usage, session, handles = {}, [], ctx.session, [None, None]
        cpu = yielding.cpu_s()
        # RRSI's two budgets, for a stream. The words of one change anneal with the changes already deployed in this
        # engagement; and the adapter as a whole may gain GROWTH_WORDS net: past that a change has to replace.
        standing = [r for r in revisions if r.get("status") == "deployed_unvalidated" and r.get("kind") != "reminder"]
        full = int(p.get("max_added_words") or 150)
        budget = max(int(full * ANNEAL_FLOOR), full - int(p.get("anneal_words") if p.get("anneal_words") is not None else ANNEAL_WORDS) * len(standing))
        grown = sum(int(r.get("words_added") or 0) - int(r.get("words_removed") or 0) for r in standing)
        growth = int(p.get("growth_words") if p.get("growth_words") is not None else GROWTH_WORDS)
        growth_text = (f"The adapter has gained {grown} words net in this engagement, of {growth} it may gain: "
                       + ("this change must remove at least as many words as it adds (replace the sentence that failed)." if grown >= growth
                          else f"{growth - grown} are left, and a change that replaces text instead of adding to it spends none."))

        def over_growth(change):
            """Why the change is refused by the engagement's growth rule, or ""."""
            net = int(change["added"]) - int(change["removed"])
            return (f"the adapter has gained {grown} words net in this engagement and this change adds {net} more, past the {growth} "
                    f"it may gain: replace text instead of adding (remove at least as many words as you add)") if net > 0 and grown + net > growth else ""
        row = {"step": getattr(ctx.progress, "step", None), "t": began, "boundary": boundary.get("benchmark"),
               "trigger": boundary.get("trigger"), "final": bool(boundary.get("final"))}
        if follow:
            row["follow_up"] = {"of": carry.get("boundary"), "kind": carry["kind"], "candidate": tried["n"] + 1}
        row["budget"] = {"words": budget, "of": full, "grown": grown, "growth": growth}
        pool = ThreadPoolExecutor(max_workers=PROBES_AT_ONCE)

        def finish(result, reason="", revision=None, summary=None, status="done"):
            pool.shutdown(wait=False, cancel_futures=True)
            if result in ("skipped", "annotated", "ended", "reminded"):          # "deployed", "extended" and "rolled_back" keep the copy as changed
                restore(ctx.workspace.adapter, before)
            timings["total_s"] = round(time.time() - began, 1)
            timings["cpu_s"] = round(yielding.cpu_s() - cpu, 1)         # of this step's sessions, at the lowest priority
            if not row.get("carried"):
                carry_path.unlink(missing_ok=True)
            row.update({"result": result, "reason": reason, "revision": revision, "timings": timings,
                        "usage": [u.__dict__ for u in usage], "adapter": digest(snapshot(ctx.workspace.adapter))})
            with open(updates_path, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            revisions_path.write_text(json.dumps(revisions, indent=1, default=str) + "\n")
            line = summary or (f"no change: {reason}" if result in ("skipped", "annotated", "ended") else reason)
            (ctx.workspace.output / "report.md").write_text(line + "\n")
            return StepResult(status, line[:300], session=session, usage=usage, extra={"update": row})

        if material is None or not boundary:
            # The pipeline handed over no boundary: the engagement is past its freeze, or a replay is at its end.
            return finish("ended", "no boundary is left: the stream ends", status="stop")

        def refuse(reason, kind, role, what, held=None, answers=None):
            """A candidate was refused and this update has no room for another. A refusal is not the end of the failure
            or gap it was written for: while candidates are left, it is carried to a follow-up update, which the
            pipeline opens next and which gives its whole clock to the next candidate. The agent is told nothing of a
            refusal; the review was told before any of this."""
            stopped = ctx.cancel is not None and ctx.cancel.is_set()
            if tried["n"] < candidates and not stopped and (script is None or role in script) and not self.gives_way(ctx):
                carry_path.write_text(json.dumps({
                    "kind": kind, kind == "revision" and "issue" or "gap": what, "tries": tried["n"], "judged": tried["judged"], "attempts": tried["attempts"][-6:],
                    "boundary": row["boundary"], "event": boundary.get("event_id") or row["boundary"], "since": boundary.get("since"), "review": row["review"]["id"],
                    "no_revision": row.get("no_revision"), "held": [{"files": list(files), "answers": list(old.values())} for files, old in (held or {}).items()],
                    "replay": answers or [], "t": time.time()}, indent=1, default=str) + "\n")
                row["carried"] = tried["n"]
                return finish("skipped", f"{reason}"[:400] + f"; candidate {tried['n'] + 1} of at most {candidates} follows")
            last = f" (candidate {tried['n']} of {candidates}: it is left there, and later updates are shown the refusals)" if tried["n"] >= candidates else ""
            return finish("skipped", f"{reason}"[:400] + last)

        way = self.gives_way(ctx)
        if way:
            return finish("skipped", f"gave way to the agent before the analysis: {way}")

        first = second = None
        issue, why_not, gap, a, b, ga, gb = (carry.get("issue") if follow else None), "", None, None, None, None, None
        handles = [session, None]
        row["annotations"] = []
        row["review"] = {"id": carry.get("review") if follow else None, "verdict": None, "not_told": "a follow-up makes no review: the last update's stands"}
        if not follow:
            # ---- 1. two analysts, side by side, each in its own session: what followed each revision, and one failure
            live = [r for r in revisions if r.get("status") == "deployed_unvalidated"]
            t = time.time()
            def asks(i):
                """The analysts' prompt (the same for both, but for where each writes its answer)."""
                return self.fill("analyst.md", ctx, material=material, surface=surface_text, history=self.history_text(live), reviews=self.reviews_text(ctx),
                                 final="yes" if row["final"] else "no", trigger=OPENED_BY.get(row["trigger"], row["trigger"] or "the schedule"),
                                 decision=self.decision_text(boundary),
                                 minutes=minutes("analyst"), answer=f"analysis-{'ab'[i]}.json", kinds=" | ".join(KINDS), refused=bank_module.refused_text(bank),
                                 lessons=bank_module.lessons_text(bank), budget=budget, refusals=self.refusals_text(ctx))

            first = self.scripted(ctx, "analyst")
            if first is not None:
                asks(0)
                second = self.scripted(ctx, "analyst_b", missing=first) or first        # tests: the second agrees unless scripted otherwise
                whys = [None, None]
            else:
                other = ctx.workspace.state / "analyst-b.session"
                # Start fresh analyst sessions per update rather than resuming across 30-minute gaps after prompt caches
                # expire; prior revisions, reviews, and refusals are passed explicitly in the prompt, while within-step
                # proposer and confirmation calls still resume the current update's analyst session.
                resume = [None, None]

                def analyse(i):
                    name = f"analysis-{'ab'[i]}.json"
                    (ctx.workspace.output / name).unlink(missing_ok=True)
                    prompt = asks(i)
                    handle, used, why, _ = self.session(ctx, f"analyst-{'ab'[i]}", prompt, left("analyst"), resume=resume[i])
                    return handle, used, why, (read_json(ctx.workspace.output / name) if not why else None)

                got = list(pool.map(analyse, range(2)))
                session = got[0][0] or session
                if got[1][0]:
                    other.write_text(str(got[1][0]))
                handles = [session, got[1][0] or resume[1]]
                usage += got[0][1] + got[1][1]
                first, second, whys = got[0][3], got[1][3], [got[0][2], got[1][2]]
            timings["analysis_s"] = round(time.time() - t, 1)
            if snapshot(ctx.workspace.adapter) != before:
                restore(ctx.workspace.adapter, before)              # the analysts read; an edit one made is not a proposal
            if first is None or second is None:
                return finish("skipped", "an analysis was not finished: " + "; ".join(w or "no answer was written" for w in whys)[:200])
            row["annotations"] = self.annotate(revisions, first, second, known, row["step"])
            issue, why_not, gap, a, b, ga, gb = None, "", None, None, None, None, None
            row["review"] = {"id": None, "verdict": None, "not_told": "the last reading gives no review"}
            if not row["final"]:
                a, b = issue_of(first, known), issue_of(second, known)
                issue, why_not = agreed(a, b)
                row["analysts"] = {"first": (a or {}).get("failure"), "second": (b or {}).get("failure"), "agreed": bool(issue)}
                ga, gb = gap_of(first, known, surface, before), gap_of(second, known, surface, before)
                gap, gap_why = same_gap(ga, gb)
                row["gaps"] = {"first": (ga or {}).get("what"), "second": (gb or {}).get("what"), "agreed": bool(gap), "why_not": gap_why}
                # ---- the review: what both analysts found, told to the agent now, whatever becomes of a revision
                review, unsaid = self.review_of(ctx, first, second, issue, known, row, boundary)
                if review:
                    reviews_path = Path(p["history"]) / "reviews.json"
                    told = (read_json(reviews_path, []) or []) + [review]
                    reviews_path.write_text(json.dumps(told, indent=1, default=str) + "\n")
                    evidence.tell(p.get("live"), "stream-reviews.json", told)
                    timings["review_told_s"] = round(time.time() - began, 1)
                row["review"] = {"id": (review or {}).get("id"), "verdict": (review or {}).get("verdict"), "not_told": unsaid}

            # ---- a revision that both analysts find defective in itself is withdrawn: that is this step's one change
            for note in row["annotations"]:
                if note.get("defect"):
                    rev = next(r for r in revisions if r["id"] == note["id"])
                    if self.roll_back(ctx.workspace.adapter, rev, kept):
                        check = ctx.tools["check_spec"](path=str(ctx.workspace.adapter)) if "check_spec" in ctx.tools else {"passed": True}
                        if check.get("passed"):
                            rev.update({"status": "rolled_back", "rolled_back_t": time.time(), "defect": note["defect"],
                                        "defect_note": note.get("note", ""), "defect_evidence_ids": note.get("evidence_ids", [])})
                            return finish("rolled_back", f"{rev['id']} withdrawn ({note['defect']}): {note.get('note', '')}"[:280], rev["id"],
                                          summary=f"Withdrew {rev['id']} ({note['defect']}): {note.get('note', '')}"[:280])
                        restore(ctx.workspace.adapter, before)
                    rev["rollback_failed"] = True
            if row["final"]:
                return finish("annotated", "the last reading of the revisions; harness learning is frozen")
            if boundary.get("review_only"):
                # The engagement's changes are used up: the stream goes on as the reviewer. The readings of the deployed
                # changes above and the review are this update; nothing is proposed.
                return finish("skipped", "the engagement's changes are used up: this update is the review and the reading of what was deployed")

        def deploy(kind, change, done, after, common, extra):
            """Record an accepted change: kept so that it can be taken out again, and listed for the agent's notice."""
            rid = f"REV{len(revisions) + 1}"                 # not R<k>: those are the agent's own report records in the ledger
            self.keep(kept, rid, change, before, after)
            revisions.append({"id": rid, "kind": kind, "status": "deployed_unvalidated", **common, "adapter": digest(after),
                              "declared_component": done.get("component"), "words_added": change["added"], "words_removed": change["removed"],
                              "instruction": change["instruction"], "blocks": change["blocks"], "parts": change["parts"], **extra})
            return rid

        def purpose(done):
            """Which of the three numbers the change is to raise, and what it costs a loop, as its author states them."""
            return {"serves": done.get("serves") if done.get("serves") in SERVES else None, "loop_cost": " ".join(str(done.get("loop_cost") or "").split())[:200]}

        def checked():
            """The adapter's own check on the copy as it stands: why it refuses it, or ""."""
            t0 = time.time()
            check = ctx.tools["check_spec"](path=str(ctx.workspace.adapter)) if "check_spec" in ctx.tools else {"passed": True}
            timings["check_s"] = round(time.time() - t0, 1)
            if check.get("passed"):
                return ""
            return "; ".join(f"{i.get('path')}: {i.get('problem')}" for i in (check.get("issues") or [])[:3])[:260] or "it gave no reason"

        def extend():
            """The update's change when no decision failed but a page lacks what this task's records show: one example,
            researched in the engine's source, added where a subagent or the agent reads it. No decision went wrong, so
            there is nothing to replay: the checks in code, a critic and the adapter's check decide."""
            nonlocal session
            row["gap"] = gap
            if clock() < MIN_STAGE_S:
                return finish("skipped", "the step's clock ran out before an extension")
            way = self.gives_way(ctx)
            if way:
                return finish("skipped", f"gave way to the agent before an extension: {way}")
            done_path = ctx.workspace.output / "done.json"
            shown = {k: gap.get(k) for k in ("what", "evidence_ids", "layer", "research", "confirmed_by")}
            while True:
                attempt = tried["n"]
                tried["n"] += 1
                t = time.time()
                done_path.unlink(missing_ok=True)
                if attempt:
                    prompt = self.fill("repair.md", ctx, kind="example", by=(tried["attempts"][-1].get("by") if tried["attempts"] else "The critic"), file=gap["file"],
                                       files=files_text, budget=budget, minutes=minutes("researcher"), objections=earlier_text(), replay="", surface=surface_text,
                                       left=left_text(), what=json.dumps(shown, indent=1))
                else:
                    prompt = self.fill("researcher.md", ctx, material=material, file=gap["file"], files=files_text, budget=budget, minutes=minutes("researcher"),
                                       gap=json.dumps(shown, indent=1), surface=surface_text, history=self.history_text(revisions), refusals=self.refusals_text(ctx),
                                       growth=growth_text)
                proposal = self.scripted(ctx, "researcher_again" if attempt else "researcher")
                if proposal is None:
                    session, used, why, _ = self.session(ctx, f"researcher-{attempt + 1}" if attempt else "researcher", prompt, left("researcher"), resume=session,
                                                         tools=("check_spec",))
                    usage.extend(used)
                    if why:
                        spent("research_s", t)
                        tried["attempts"].append({"summary": None, "by": "The step's clock", "objections": [f"the example was not finished: {why}"]})
                        return refuse(f"the extension was not finished: {why}", "extension", "researcher_again", gap)
                else:
                    self.apply_script(ctx, proposal, done_path)
                spent("research_s", t)
                after = snapshot(ctx.workspace.adapter)
                done = read_json(done_path)
                problem, change = self.admissible(before, after, done, surface, budget, known, primary=gap["file"], max_files=max_files,
                                                  kind="extension", engine=p.get("engine"))
                problem = problem or over_growth(change)
                if problem:
                    # The code's checks refused it (a word over the budget, a source that is not there): the researcher
                    # cannot see those checks, so it is told the reason and writes the example again.
                    tried["attempts"].append({"summary": (done or {}).get("summary") if isinstance(done, dict) else None, "by": "The code's check",
                                              "objections": [f"it is not admissible: {problem}"]})
                    row["attempts"] = tried["attempts"][-6:]
                    restore(ctx.workspace.adapter, before)
                    if withdrawn(problem):
                        return left_there("example")
                    if again("researcher_again"):
                        continue
                    return refuse(f"the extension was not admissible{f' at candidate {attempt + 1}' if attempt else ''}: {problem}", "extension", "researcher_again", gap)
                unjudged = {"summary": done["summary"], "by": "The step's clock", "instruction": change["instruction"][:700],
                            "objections": ["the update's clock ran out before a critic read it: write it again; it may be the same example if you still hold it right"]}
                if clock() < MIN_STAGE_S:
                    tried["attempts"].append(unjudged)
                    return refuse("the step's clock ran out before the extension's review", "extension", "researcher_again", gap)
                way = self.gives_way(ctx)
                if way:
                    return finish("skipped", f"gave way to the agent before the extension's review: {way}")
                t = time.time()
                (ctx.workspace.output / "proposal.diff").write_text(change["diff"])
                cited_text = "\n".join(json.dumps(r, default=str) for r in ledger.get("records") or [] if str(r.get("id")) in set(map(str, done["evidence_ids"])))
                (ctx.workspace.output / "cited.jsonl").write_text(cited_text + "\n")
                prompt = self.fill("critic_extension.md", ctx, material=material, files=", ".join(f"`{f}`" for f in change["files"]), budget=budget,
                                   minutes=minutes("critic"), done=json.dumps(done, indent=1), surface=surface_text, attempt=told_of_earlier("researcher"),
                                   gap=json.dumps({k: gap.get(k) for k in ("what", "evidence_ids", "layer", "confirmed_by")}, indent=1))
                verdict = self.scripted(ctx, "critic_extension_again" if tried["judged"] else "critic_extension")
                if verdict is None:
                    (ctx.workspace.output / "critic.json").unlink(missing_ok=True)
                    _, used, why, _ = self.session(ctx, f"critic-{tried['judged'] + 1}" if tried["judged"] else "critic", prompt, left("critic"))      # a fresh session each time
                    usage.extend(used)
                    verdict = read_json(ctx.workspace.output / "critic.json") if not why else None
                    if verdict is None:
                        spent("critic_s", t)
                        tried["attempts"].append(unjudged)
                        return refuse(f"the extension's review was not finished: {why or 'the critic wrote no critic.json'}", "extension", "researcher_again", gap)
                spent("critic_s", t)
                tried["judged"] += 1
                if snapshot(ctx.workspace.adapter) != after:
                    restore(ctx.workspace.adapter, after)
                row["critic"] = {"pass": bool(verdict.get("pass")), "objections": [str(o)[:300] for o in verdict.get("objections") or []][:6], "replay": []}
                if verdict.get("pass"):
                    break
                row["refused"] = {"file": change["file"], "summary": done["summary"], "failure": done["failure"], "instruction": change["instruction"][:1200], "bank": None}
                # A refusal is not the end of the gap: the researcher is given the objections and writes another example,
                # here while the clock has room for one, in a follow-up update otherwise.
                tried["attempts"].append({"summary": done["summary"], "by": "The critic", "objections": row["critic"]["objections"], "instruction": change["instruction"][:700]})
                row["attempts"] = tried["attempts"][-6:]
                restore(ctx.workspace.adapter, before)
                if again("researcher_again"):
                    continue
                return refuse("the critic objected to the extension: " + "; ".join(row["critic"]["objections"]), "extension", "researcher_again", gap)
            row.pop("refused", None)
            timings["rounds"] = tried["n"]
            refused = checked()
            if refused:
                return finish("skipped", f"the adapter's check refused the extension: {refused}"[:280])
            common = {"t": time.time(), "step": row["step"], "review": row["review"]["id"], "boundary": row["boundary"], "trigger": row["trigger"],
                      "file": change["file"], "files": change["files"], "component": component_of(change["file"]), **{k: done[k] for k in DONE_FIELDS},
                      "applies_at": done.get("applies_at") if done.get("applies_at") in APPLIES_AT else "any", "failure_kind": None,
                      "cases": [], "replay": [], "outcome": None, "sources": [str(x)[:200] for x in done.get("sources") or []][:8]}
            rid = deploy("extension", change, done, after, common, {"bank": None, "candidate": tried["n"], **purpose(done)})
            where = ", ".join(change["files"])
            return finish("extended", f"{rid} in {where}: {done['summary']}", rid,
                          summary=f"{rid} ({where}, an example for this task, +{change['added']} words): {done['summary']}"[:280])

        # ---- second opinion: when only one analyst names a failure or gap, ask the other analyst in its own session
        # to confirm or reject it from the ledger before proceeding to proposal, replay, and critic review. The
        # initial review delivered to the agent above includes only unprompted consensus findings.
        def second_opinion(what, named, by, bar):
            """Ask the analyst that did not name `named` whether the records bear it out: (its answer or None)."""
            nonlocal session
            if clock() < MIN_STAGE_S or self.gives_way(ctx):
                return None
            t0 = time.time()
            reader = 1 - by
            name = f"confirm-{what}.json"
            prompt = self.fill("confirm.md", ctx, material=material, what=what, named=json.dumps(named, indent=1), bar=bar, answer=name,
                               minutes=max(1, int(min(left("proposer"), 300) // 60)))
            answer = self.scripted(ctx, f"confirm_{what}")
            if answer is None:
                (ctx.workspace.output / name).unlink(missing_ok=True)
                handle, used, why, _ = self.session(ctx, f"confirm-{what}", prompt, min(left("proposer"), 300), resume=handles[reader])
                usage.extend(used)
                if handle:
                    handles[reader] = handle
                    if reader == 0:
                        session = handle
                    else:
                        (ctx.workspace.state / "analyst-b.session").write_text(str(handle))
                answer = read_json(ctx.workspace.output / name) if not why else None
            timings[f"confirm_{what}_s"] = round(time.time() - t0, 1)
            return answer if isinstance(answer, dict) else None

        if follow and carry["kind"] == "extension":
            gap, row["no_revision"] = carry["gap"], carry.get("no_revision")
            return extend()
        if not follow:
            if not issue and bool(a) != bool(b):
                named, by = (a, 0) if a else (b, 1)
                said = second_opinion("failure", {k: named.get(k) for k in ("failure", "kind", "evidence_ids", "instruction_gap", "file", "cases")}, by,
                                      "at least two records show it, or one record shows it cost a run or more of the budget; the decision was made the way it "
                                      "says, with the facts held against it on record before it; and S800's instructions as they stood did not prevent it")
                shared = [str(i) for i in (said or {}).get("evidence_ids") or [] if str(i) in set(named["evidence_ids"])]
                row["analysts"]["confirmed"] = bool(said and said.get("confirm") and shared)
                row["analysts"]["second_opinion"] = " ".join(str((said or {}).get("why") or "no answer").split())[:400]
                if row["analysts"]["confirmed"]:
                    extra = [c for c in said.get("cases") or [] if isinstance(c, dict) and c.get("kind") in ("failing", "holding") and str(c.get("at")) in known
                             and str(c.get("did") or "").strip() and str(c.get("wanted") or "").strip()]
                    issue, why_not = agreed(named, {**named, "failure": row["analysts"]["second_opinion"], "cases": extra})
                    row.pop("refused", None)
            # ---- which change this update makes: a revision where both analysts named a failure a change can be tested on;
            # otherwise an extension, where both named a page that lacks what this task's records show
            if not issue:
                if a or b:
                    row["refused"] = {"file": (a or b).get("file"), "failure": (a or b)["failure"], "summary": "", "instruction": ""}
                    if row["analysts"].get("confirmed") is False:
                        why_not = "only one of the two analysts found a failure, and the other did not confirm it: " + (a or b)["failure"][:160]
            else:
                for kind in ("failing", "holding"):
                    if not why_not and not any(c["kind"] == kind for c in issue["cases"]):
                        why_not = f"the analysts named no {kind} decision point of the ledger to test a change on"
                if not why_not and (not any(fnmatch.fnmatch(str(issue.get("file")), pattern) for pattern in surface) or str(issue.get("file")) not in before):
                    why_not = f"the failure was placed in `{issue.get('file')}`, which is not a file of this engagement's surface"
            if why_not and not gap and bool(ga) != bool(gb):         # no revision can be made: is there a gap one of them named?
                named, by = (ga, 0) if ga else (gb, 1)
                said = second_opinion("gap", named, by,
                                      "the records show something true of this model, traffic or GPU; a page a subagent or the agent will work from again has "
                                      "nothing on it; and one worked example would close it")
                shared = [str(i) for i in (said or {}).get("evidence_ids") or [] if str(i) in set(named["evidence_ids"])]
                row["gaps"]["confirmed"] = bool(said and said.get("confirm") and shared)
                row["gaps"]["second_opinion"] = " ".join(str((said or {}).get("why") or "no answer").split())[:400]
                if row["gaps"]["confirmed"]:
                    gap = {**named, "confirmed_by": row["gaps"]["second_opinion"], "shared_records": sorted(shared)}
            if why_not:
                if not gap:
                    return finish("skipped", why_not)
                row["no_revision"] = why_not
                return extend()
        row["issue"] = {k: issue.get(k) for k in ("failure", "evidence_ids", "kind", "instruction_gap", "file", "cases", "confirmed_by")}
        # Short-circuit immediately to a reminder when both analysts cite the same existing sentence on the page,
        # avoiding unnecessary proposer, replay, and critic calls.
        said = [x.get("already_says") for x in (a, b) if x and x.get("already_says")] if not follow else []
        if len(said) == 2 and said[0]["file"] == said[1]["file"] and said[0]["file"] in before:
            page = before[said[0]["file"]]
            one, two = self.reminder(said[0], page), self.reminder(said[1], page)
            if one and two and (one in two or two in one):
                sentence = one if len(one) <= len(two) else two
                wrong = next((c for c in issue["cases"] if c["kind"] == "failing"), {})
                rid = f"REV{len(revisions) + 1}"
                revisions.append({"id": rid, "kind": "reminder", "status": "deployed_unvalidated", "t": time.time(), "step": row["step"], "review": row["review"]["id"],
                                  "boundary": row["boundary"], "trigger": row["trigger"], "file": said[0]["file"], "files": [said[0]["file"]],
                                  "component": component_of(said[0]["file"]), "evidence_ids": issue["evidence_ids"], "failure": issue["failure"],
                                  "hypothesis": "the instruction is on the page and was not applied: shown again at the decision, it is",
                                  "summary": "a reminder of an instruction the page already holds", "applies_when": str(issue.get("instruction_gap") or issue["failure"])[:300],
                                  "expected_behavior": str(wrong.get("wanted") or "the agent does what the sentence says at its next decision of this kind")[:400],
                                  "contradicting_observation": ("the same decision is made again: " + str(wrong.get("did") or issue["failure"]))[:400],
                                  "applies_at": "any", "failure_kind": issue["kind"], "cases": issue["cases"], "replay": [], "outcome": None, "adapter": digest(before),
                                  "words_added": 0, "words_removed": 0, "instruction": sentence, "blocks": [], "parts": [], "by": "both analysts"})
                return finish("reminded", f"{rid}: both analysts found the page already says it and it was not applied", rid,
                              summary=f"{rid} ({said[0]['file']}, a reminder, no change to the page): {sentence[:200]}")
        if clock() < MIN_STAGE_S:
            return finish("skipped", "the step's clock ran out before a proposal")
        way = self.gives_way(ctx)
        if way:
            return finish("skipped", f"gave way to the agent before a proposal: {way}")

        target = issue["file"]
        offered = bank_module.offered(bank, target, before)
        done_path = ctx.workspace.output / "done.json"
        present = {"kind": "present", "at": row["boundary"], "did": "", "wanted": ""}
        shown = {k: row["issue"][k] for k in ("failure", "evidence_ids", "kind", "instruction_gap", "confirmed_by")}
        # The control answers of an earlier candidate (the files as they were), by the files they were asked with: a
        # candidate that changes the same files keeps them. A follow-up brings the last update's.
        held = {tuple(h.get("files") or []): {int(x["case"]): x for x in h.get("answers") or []} for h in (carry.get("held") or [])} if follow else {}
        replayed = bool(follow and carry.get("replay"))
        if replayed:
            (ctx.workspace.output / "replay.json").write_text(json.dumps(carry["replay"], indent=1) + "\n")
        answers = []
        while True:
            attempt = tried["n"]
            tried["n"] += 1
            # ---- 2. the proposer: one hypothesis, in the file the failure was placed in and wherever else it has a place
            t = time.time()
            done_path.unlink(missing_ok=True)
            if attempt:
                prompt = self.fill("repair.md", ctx, kind="change", by=(tried["attempts"][-1].get("by") if tried["attempts"] else "The critic"), file=target,
                                   files=files_text, budget=budget, minutes=minutes("proposer"), objections=earlier_text(), surface=surface_text, left=left_text(),
                                   what=json.dumps(shown, indent=1),
                                   replay=(f"The replay of your last text is in `{ctx.workspace.output}/replay.json`: each decision point with the files as "
                                           "they were and as you changed them. Read what the model did with your words before you write new ones.") if replayed else "")
            else:
                prompt = self.fill("proposer.md", ctx, material=material, file=target, files=files_text, budget=budget, minutes=minutes("proposer"),
                                   issue=json.dumps(shown, indent=1), history=self.history_text(revisions), bank=bank_module.offered_text(offered), surface=surface_text,
                                   refusals=self.refusals_text(ctx), growth=growth_text, serves=" | ".join(SERVES))
            proposal = self.scripted(ctx, "proposer_again" if attempt else "proposer")
            if proposal is None:
                session, used, why, _ = self.session(ctx, f"proposer-{attempt + 1}" if attempt else "proposer", prompt, left("proposer"), resume=session,
                                                     tools=("check_spec",))
                usage += used
                if why:
                    spent("proposal_s", t)
                    tried["attempts"].append({"summary": None, "by": "The step's clock", "objections": [f"the change was not finished: {why}"]})
                    return refuse(f"the proposal was not finished: {why}", "revision", "proposer_again", issue, held)
            else:
                self.apply_script(ctx, proposal, done_path)
            spent("proposal_s", t)
            after = snapshot(ctx.workspace.adapter)
            done = read_json(done_path)
            problem, change = self.admissible(before, after, done, surface, budget, known, primary=target, max_files=max_files)
            problem = problem or over_growth(change)
            if problem:
                # The code's checks refused it (a word over the budget, a record the ledger does not hold). The proposer
                # cannot see those checks: it is told the reason and writes the change again. This costs no replay.
                tried["attempts"].append({"summary": done.get("summary") if isinstance(done, dict) else None, "by": "The code's check",
                                          "objections": [f"it is not admissible: {problem}"]})
                row["attempts"] = tried["attempts"][-6:]
                restore(ctx.workspace.adapter, before)
                if withdrawn(problem):
                    return left_there("change")
                if again("proposer_again"):
                    continue
                return refuse(f"the proposal was not admissible{f' at candidate {attempt + 1}' if attempt else ''}: {problem}", "revision", "proposer_again", issue, held)
            from_bank = bank_module.used(offered, done.get("bank"), after)
            unjudged = {"summary": done["summary"], "by": "The step's clock", "instruction": change["instruction"][:700],
                        "objections": ["the update's clock ran out before it was replayed and read by a critic: write it again; it may be the same change if you still hold it right"]}
            if clock() < MIN_STAGE_S:
                tried["attempts"].append(unjudged)
                return refuse("the step's clock ran out before the replay", "revision", "proposer_again", issue, held)
            way = self.gives_way(ctx)
            if way:
                return finish("skipped", f"gave way to the agent before the replay: {way}")

            # ---- 3. the replay, every answer side by side: each decision point the analysts named, and the decision
            # the agent is at now, with the changed files as they were (the control) and as changed. A candidate that
            # changes the same files as an earlier one keeps its control answers.
            t = time.time()
            (ctx.workspace.output / "proposal.diff").write_text(change["diff"])
            keep = held.get(tuple(change["files"])) or {}
            asked, answers = [], [keep[n] for n in sorted(keep)]
            for n, c in enumerate(issue["cases"] + [present], 1):
                for label, pages in (("old", before), ("new", after)):
                    if label == "new" or n not in keep:
                        asked.append(pool.submit(self.probe, ctx, f"{label}-{n}" + (f"-{attempt + 1}" if attempt else ""), n, c, label,
                                                 [(rel, pages[rel]) for rel in change["files"]], ledger, left("replay")))
            for future in asked:
                answer, used = future.result()
                answers.append(answer)
                usage += used
            answers.sort(key=lambda x: (x["case"], x["page"] != "old"))
            (ctx.workspace.output / "replay.json").write_text(json.dumps(answers, indent=1) + "\n")
            (ctx.workspace.output / "cases.json").write_text(json.dumps(issue["cases"], indent=1) + "\n")
            spent("replay_s", t)
            replayed = True
            held[tuple(change["files"])] = {x["case"]: x for x in answers if x["page"] == "old" and x["answer"]}
            tested = [x for x in answers if x["kind"] != "present"]
            now = {x["page"]: x["answer"] for x in answers if x["kind"] == "present"}
            missing = sum(1 for x in tested if not x["answer"])
            row["replay"] = {"cases": len(issue["cases"]), "answers": len(tested), "missing": missing, "present": bool(now.get("old") and now.get("new"))}
            if missing:
                tried["attempts"].append(unjudged)
                return refuse(f"the replay was not finished: {missing} of {len(tested)} answers are missing", "revision", "proposer_again", issue, held, answers)
            if clock() < MIN_STAGE_S:
                tried["attempts"].append(unjudged)
                return refuse("the step's clock ran out before the review", "revision", "proposer_again", issue, held, answers)
            way = self.gives_way(ctx)
            if way:
                return finish("skipped", f"gave way to the agent before the review: {way}")

            # ---- 4. the critic
            t = time.time()
            cited_text = "\n".join(json.dumps(r, default=str) for r in ledger.get("records") or [] if str(r.get("id")) in set(map(str, done["evidence_ids"])))
            (ctx.workspace.output / "cited.jsonl").write_text(cited_text + "\n")
            prompt = self.fill("critic.md", ctx, material=material, file=change["file"], files=", ".join(f"`{f}`" for f in change["files"]), budget=budget,
                               file_limit=f", or more than {max_files} files" if max_files else "", minutes=minutes("critic"), attempt=told_of_earlier("proposer"),
                               done=json.dumps(done, indent=1), surface=surface_text, cases=json.dumps(issue["cases"], indent=1), present=len(issue["cases"]) + 1,
                               bank=(f"The change is entry {from_bank['id']} of the bank of earlier engagements' revisions: {bank_module.record_text(from_bank)}. "
                                     "That record is about other engagements; this one's replay and records decide here.") if from_bank
                               else "The change is new: no earlier engagement deployed it.")
            verdict = self.scripted(ctx, "critic_again" if tried["judged"] else "critic")
            if verdict is None:
                (ctx.workspace.output / "critic.json").unlink(missing_ok=True)
                _, used, why, _ = self.session(ctx, f"critic-{tried['judged'] + 1}" if tried["judged"] else "critic", prompt, left("critic"))    # fresh: it has not seen the proposer think
                usage += used
                verdict = read_json(ctx.workspace.output / "critic.json") if not why else None
                if verdict is None:
                    spent("critic_s", t)
                    tried["attempts"].append(unjudged)
                    return refuse(f"the review was not finished: {why or 'the critic wrote no critic.json'}", "revision", "proposer_again", issue, held, answers)
            spent("critic_s", t)
            tried["judged"] += 1
            if snapshot(ctx.workspace.adapter) != after:
                restore(ctx.workspace.adapter, after)               # the critic reads; the proposal is what it was shown
            row["critic"] = {"pass": bool(verdict.get("pass")), "objections": [str(o)[:300] for o in verdict.get("objections") or []][:6],
                             "replay": [str(x)[:200] for x in verdict.get("replay") or []][:10]}
            # The decision the agent is at, asked with the changed files: what the changed harness leads to now. It is
            # told with the revision when the critic read the two answers as different actions; it is not part of the test.
            said = verdict.get("present") if isinstance(verdict.get("present"), dict) else {}
            at_present = {"old": str(now.get("old") or "")[:700], "new": str(now.get("new") or "")[:700], "differs": bool(said.get("differs")) and bool(now.get("new")),
                          "does": " ".join(str(said.get("does") or "").split())[:400]}
            common = {"t": time.time(), "step": row["step"], "review": row["review"]["id"], "boundary": row["boundary"], "trigger": row["trigger"], "file": change["file"],
                      "files": change["files"], "component": component_of(change["file"]), **{k: done[k] for k in DONE_FIELDS},
                      "applies_at": done.get("applies_at") if done.get("applies_at") in APPLIES_AT else "any", "failure_kind": issue["kind"],
                      "cases": issue["cases"], "replay": row["critic"]["replay"], "outcome": None}
            if verdict.get("pass"):
                break
            objections = "; ".join(row["critic"]["objections"])[:240]
            sentence = self.reminder(verdict.get("remind"), before[change["file"]])
            if sentence:
                # The instruction is already on the page and was not applied: no change to the page, a reminder instead.
                rid = f"REV{len(revisions) + 1}"
                revisions.append({"id": rid, "kind": "reminder", "status": "deployed_unvalidated", **{**common, "files": [change["file"]]}, "adapter": digest(before),
                                  "words_added": 0, "words_removed": 0, "instruction": sentence, "blocks": [], "parts": [],
                                  "summary": "a reminder of an instruction the page already holds"})
                return finish("reminded", f"{rid}: the page already says it and it was not applied ({objections})", rid,
                              summary=f"{rid} ({change['file']}, a reminder, no change to the page): {sentence[:200]}")
            row["refused"] = {"file": change["file"], "summary": done["summary"], "failure": done["failure"], "instruction": change["instruction"][:1200],
                              "bank": from_bank["id"] if from_bank else None}
            # A refusal is not the end of the failure. RRSI corrects a bad edit over many rounds; here the proposer is
            # given the critic's objections and what the model did with its words in the replay, and writes another
            # candidate: in this update while its clock has room for one, in a follow-up update otherwise. Each is
            # replayed and read by a fresh critic, told what the earlier ones were refused for.
            tried["attempts"].append({"summary": done["summary"], "by": "The critic", "objections": row["critic"]["objections"],
                                      "instruction": change["instruction"][:700], "replay": row["critic"]["replay"]})
            row["attempts"] = tried["attempts"][-6:]
            restore(ctx.workspace.adapter, before)
            if again("proposer_again"):
                continue
            return refuse(("the critic objected to this candidate too: " if tried["judged"] > 1 else "the critic objected: ") + objections,
                          "revision", "proposer_again", issue, held, answers)
        row.pop("refused", None)
        timings["rounds"] = tried["n"]
        refused = checked()
        if refused:
            return finish("skipped", f"the adapter's check refused it: {refused}"[:280])
        rid = deploy("revision", change, done, after, common, {"bank": from_bank["id"] if from_bank else None, "present": at_present, "candidate": tried["n"],
                                                                **purpose(done)})
        where = ", ".join(change["files"])
        return finish("deployed", f"{rid} in {where}: {done['summary']}", rid,
                      summary=f"{rid} ({where}, +{change['added']} words{', from the bank: ' + from_bank['id'] if from_bank else ''}): {done['summary']}"[:280])

    # ------------------------------------------------------------------------------------------------ the parts
    def history_text(self, revisions):
        if not revisions:
            return "(no revision has been deployed in this engagement)"
        out = []
        for r in revisions:
            out.append(f"- {r['id']} [{r['status']}{', a reminder: the page is unchanged' if r.get('kind') == 'reminder' else ''}] in `{r['file']}`, "
                       f"after {r.get('boundary')}: {r.get('summary')}\n"
                       f"  the instruction: {' '.join(str(r.get('instruction')).split())[:700]}\n"
                       f"  it applies when: {r.get('applies_when')}\n  then the agent should: {r.get('expected_behavior')}\n"
                       f"  it would be contradicted by: {r.get('contradicting_observation')}\n"
                       f"  read so far: {r.get('outcome') or 'not yet read'}" + (f" ({r.get('outcome_note')})" if r.get("outcome_note") else ""))
        return "\n".join(out)

    def decision_text(self, boundary):
        """The decision the agent is at, for the analysts: what it last filed that it will do, and what it asked."""
        lines = [str(x) for x in (boundary.get("decision") or []) if str(x).strip()]
        return "\n".join(f"- {x}" for x in lines) if lines else "(the records name no next step: read the plan and the newest records)"

    def apply_script(self, ctx, proposal, done_path):
        """Tests: a canned proposal's edits, and its statement."""
        for edit in proposal.get("edits") or [proposal.get("edit") or {}]:
            path = ctx.workspace.adapter / str(edit.get("file") or "")
            if edit.get("file") and path.is_file() and edit.get("old") in path.read_text():
                path.write_text(path.read_text().replace(edit["old"], edit["new"], 1))
        if proposal.get("done") is not None:
            done_path.write_text(json.dumps(proposal["done"]))

    def keep(self, kept, rid, change, before, after):
        """What a change replaced and put in its place, file by file, so that it can be taken out again."""
        home = kept / rid
        home.mkdir(parents=True, exist_ok=True)
        for n, part in enumerate(change["parts"]):
            (home / f"{n}.before").write_text(before[part["file"]])
            (home / f"{n}.after").write_text(after[part["file"]])
        (kept / f"{rid}.diff").write_text(change["diff"])

    def review_of(self, ctx, first, second, issue, known, row, boundary=None):
        """(the review the agent is told, why none). A verdict counts where both analysts give the same one; the
        failure where both named it (`issue`). The first analyst's words stand, with the records it cites that the
        ledger holds. Nothing is told when the two share neither, or when the words advise what the task forbids."""
        def read(analysis):
            x = analysis.get("review") if isinstance(analysis, dict) else None
            if not isinstance(x, dict) or x.get("verdict") not in VERDICTS or not str(x.get("text") or "").strip():
                return None
            return {"verdict": x["verdict"], "text": " ".join(str(x["text"]).split())[:900],
                    "evidence_ids": [str(i) for i in x.get("evidence_ids") or [] if str(i) in known]}
        one, two = read(first), read(second)
        same = bool(one and two and one["verdict"] == two["verdict"])
        if not same and not issue:
            return None, ("the analysts wrote no review" if not (one or two) else "the two analysts' verdicts differ and they named no common failure")
        point = next((c for c in issue["cases"] if c["kind"] == "failing"), None) if issue else None
        review = {"id": f"RV{len(read_json(Path(ctx.params['history']) / 'reviews.json', []) or []) + 1}", "t": time.time(), "step": row["step"],
                  "boundary": row["boundary"], "trigger": row["trigger"], "verdict": one["verdict"] if same else None,
                  "answers": (boundary or {}).get("asked") if same else None,     # the question the agent asked, when this update is its answer
                  "text": one["text"] if same else "", "verdicts": [(one or {}).get("verdict"), (two or {}).get("verdict")],
                  "failure": issue["failure"][:500] if issue else None, "point": point,
                  "evidence_ids": sorted(set((one["evidence_ids"] if same else []) + (issue["evidence_ids"] if issue else [])))[:10]}
        said = " ".join(str(review[k] or "") for k in ("text", "failure")) + " " + " ".join(str((point or {}).get(k) or "") for k in ("did", "wanted"))
        refused = self.forbidden(ctx, said)
        if refused:
            return None, f"the review was not delivered: it advises what the task forbids ({refused})"
        return review, None

    def forbidden(self, ctx, text):
        """What the adapter's lint refuses in advice, found in `text`: a precision below the task's, permission to stop,
        time or risk as a reason against a design. None when nothing is, or when the copy has no lint."""
        path = ctx.workspace.adapter / ".hermit" / "skill_lint.py"
        if not path.is_file():
            path = HERE.parents[1] / "skill_lint.py"
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("s800_review_lint", path)
            lint = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(lint)
        except Exception:  # noqa: BLE001  without the lint the two analysts' agreement is the guard
            return None
        if lint.PRECISION.search(text) and not lint.PRECISION_OK.search(text):
            return "precision below the task"
        return next((rule for rule, rx in lint.PHRASES if rx.search(text) and not lint.PHRASES_OK.search(text)), None)

    def refusals_text(self, ctx, n=5):
        """The changes this engagement's updates proposed that a critic refused, with its objections: an analyst that
        names the failure again, and a proposer or researcher that writes for it again, has to bring what was lacking."""
        rows = []
        try:
            lines = (Path(ctx.params["history"]) / "updates.jsonl").read_text().splitlines()
        except OSError:
            lines = []
        for raw in lines:
            try:
                u = json.loads(raw)
            except ValueError:
                continue
            critic, refused = u.get("critic") or {}, u.get("refused") or {}
            if u.get("result") == "skipped" and critic.get("objections") and refused.get("summary"):
                rows.append(f"- update {u.get('step')} (after {u.get('boundary')}), in `{refused.get('file')}`: {' '.join(str(refused['summary']).split())[:260]}\n"
                            f"  refused because: {' | '.join(str(o) for o in critic['objections'])[:700]}")
        return "\n".join(rows[-n:]) if rows else "(none)"

    def reviews_text(self, ctx):
        told = read_json(Path(ctx.params["history"]) / "reviews.json", []) or []
        if not told:
            return "(no review has been given in this engagement)"
        return "\n".join(f"- {r['id']}, after {r.get('boundary')}: {(r.get('verdict') or 'no common verdict').upper()}. {r.get('text') or ''}"
                         + (f" A decision the records speak against: {r['failure']}" if r.get("failure") else "") for r in told[-4:])

    def annotate(self, revisions, first, second, known, step):
        """The analysts' reading of each deployed revision, kept only where both give it and it cites records the ledger
        holds: an outcome one of them does not share, or without a record, is `not_exercised`; a defect counts only
        when both name one, each with a record."""
        def readings(analysis):
            out = {}
            for x in (analysis.get("revisions") or []) if isinstance(analysis, dict) else []:
                cited = [str(i) for i in x.get("evidence_ids") or [] if str(i) in known]
                outcome = x.get("outcome") if x.get("outcome") in OUTCOMES and (cited or x.get("outcome") == "not_exercised") else "not_exercised"
                out[str(x.get("id"))] = {"outcome": outcome, "evidence_ids": cited, "note": " ".join(str(x.get("note") or "").split())[:400],
                                         "defect": x.get("defect") if x.get("defect") in DEFECTS and cited else None}
            return out
        one, two = readings(first), readings(second)
        notes = []
        for rev in revisions:
            if rev.get("status") != "deployed_unvalidated" or rev["id"] not in one:
                continue
            x, y = one[rev["id"]], two.get(rev["id"]) or {"outcome": "not_exercised", "defect": None, "evidence_ids": []}
            outcome = x["outcome"] if x["outcome"] == y["outcome"] else "not_exercised"
            defect = x["defect"] if x["defect"] and y["defect"] else None
            cited = sorted(set(x["evidence_ids"]) | set(y["evidence_ids"])) if outcome != "not_exercised" or defect else x["evidence_ids"]
            note = {"id": rev["id"], "outcome": outcome, "evidence_ids": cited, "note": x["note"], "defect": defect,
                    "read": [x["outcome"], y["outcome"]]}
            rev.update({"outcome": outcome, "outcome_note": x["note"], "outcome_evidence_ids": cited, "outcome_at_step": step})
            rev.setdefault("outcomes", []).append({"step": step, "outcome": outcome, "evidence_ids": cited})
            notes.append(note)
        return notes

    def admissible(self, before, after, done, surface, budget, known, primary=None, max_files=0, kind="revision", engine=None):
        """(why not, or None; the change). Exact checks on what a proposer or a researcher left: at most `max_files` (0: any number)
        existing files of the surface, the one the change belongs in among them, each inside the word budget, with a
        done.json whose every cited record the ledger holds. A page written from another file (the codebook's) goes
        with that file and is not counted. An extension adds and does not rewrite, and names sources that exist."""
        changed = sorted(rel for rel in set(before) | set(after) if before.get(rel) != after.get(rel))
        derived = [rel for rel in changed if DERIVED.get(rel) in changed]
        changed = [rel for rel in changed if rel not in derived]
        if not changed:
            return "nothing was changed", None
        if max_files and len(changed) > max_files:
            return (f"{len(changed)} files were changed ({', '.join(changed[:4])}); a change is one hypothesis in at most {max_files} "
                    f"file{'s' if max_files > 1 else ''}"), None
        for rel in changed + derived:
            if rel not in before or rel not in after:
                return f"`{rel}` was added or removed; a change is made in existing files", None
            if not any(fnmatch.fnmatch(rel, pattern) for pattern in surface):
                return f"`{rel}` is not the file the change belongs in ({', '.join(surface)})", None
        if primary and primary not in changed:
            return f"`{primary}`, where the analysts placed it, was not changed ({', '.join(changed)} was)", None
        first = primary or changed[0]
        changed.sort(key=lambda rel: rel != first)          # the file the change belongs in comes first
        parts = []
        for rel in changed:
            pieces, added, removed = blocks(before[rel], after[rel])
            if added > budget:
                return f"{added} words were added in `{rel}`, above {budget}", None
            if kind == "extension" and removed > EXTENSION_REMOVED:
                return f"{removed} words were removed from `{rel}`: an extension adds an example, it does not rewrite the page", None
            parts.append({"file": rel, "added": added, "removed": removed, "blocks": pieces})
        if not isinstance(done, dict):
            return "no done.json was written", None
        fields = EXTENSION_FIELDS if kind == "extension" else DONE_FIELDS
        missing = [k for k in fields if not (done.get(k) if k in ("evidence_ids", "sources") else str(done.get(k) or "").strip())]
        if missing:
            return f"done.json lacks {', '.join(missing)}", None
        if not isinstance(done["evidence_ids"], list):
            return "done.json's evidence_ids is not a list", None
        unknown = [str(i) for i in done["evidence_ids"] if str(i) not in known]
        if unknown:
            return f"done.json cites records the ledger does not hold: {', '.join(unknown[:6])}", None
        if kind == "extension":
            problem = self.sources_problem(done.get("sources"), engine)
            if problem:
                return problem, None
        diff = "".join("".join(difflib.unified_diff(before[rel].splitlines(keepends=True), after[rel].splitlines(keepends=True),
                                                    f"before/{rel}", f"after/{rel}", n=2)) for rel in changed + derived)
        many = len(changed) > 1
        instruction = "\n".join((f"[{part['file']}] " if many else "") + passage(before[part["file"]], after[part["file"]])
                                for part in parts if any(new.strip() for _, new in part["blocks"]))
        return None, {"file": changed[0], "files": changed, "parts": parts, "added": sum(x["added"] for x in parts),
                      "removed": sum(x["removed"] for x in parts), "blocks": parts[0]["blocks"], "diff": diff,
                      "instruction": instruction or "(text was removed; nothing was added)"}

    def sources_problem(self, sources, engine):
        """Why an extension's sources do not hold, or None. A source is a file of the engine's source (`path` or
        `path:line`, as where.md names the tree), a related project's (`repo:path:line`) or a record id. Where the
        engine's source is at hand, every path given into it exists and at least one is given: an example for this
        task that names no code was not researched."""
        if not isinstance(sources, list) or not sources:
            return "done.json names no source: an example rests on the engine's code or a related project's, by path"
        if not engine or not Path(engine).is_dir():
            return None
        root, found, absent = Path(engine), 0, []
        for item in sources:
            head = str(item).strip().split(":")[0]
            if "/" not in head:
                continue                                # a repo-prefixed reference or a record id: not checked here
            path = Path(head) if Path(head).is_absolute() else root / head
            if path.is_file():
                found += 1
            else:
                absent.append(head)
        if absent:
            return f"done.json names source files the engine's source does not have: {', '.join(absent[:4])}"
        return None if found else "none of done.json's sources is a file of the engine's source (path, or path:line, under the tree where.md names)"

    def probe(self, ctx, name, n, case, label, pages, ledger, left):
        """Ask the same model one decision again, from the records as they stood just before it (evidence.before builds
        the situation from the ledger, so nobody can frame it), with one version of the changed files, in a fresh
        session and an empty directory. The old version's answer is the control: a holding point counts against a
        change only when the files as they were keep the decision and the changed ones move it. A `present` point is
        the decision the agent is at now (the ledger as it stands): what the changed harness leads to there is told
        with the revision. (the answer, usage)."""
        head = {"case": n, "kind": case["kind"], "at": case["at"], "page": label}
        situation = evidence.now(ledger) if case["kind"] == "present" else evidence.before(ledger, case["at"])
        if situation is None:
            return {**head, "answer": "", "why": "the record has no time in the ledger"}, []
        prompt = self.fill("probe.md", ctx, pages=pages_text(pages), situation=json.dumps(situation, indent=1, default=str))
        if ctx.params.get("script"):
            # Tests: the canned answer of this decision point, by its number (the probes run side by side, in no order).
            replies = (read_json(ctx.params["script"], {}) or {}).get(f"probe_{label}") or []
            return {**head, "answer": str((replies[(n - 1) % len(replies)] if replies else {}).get("answer") or "")}, []
        work = ctx.workspace.scratch / f"probe-{name}"
        work.mkdir(parents=True, exist_ok=True)
        _, used, why, reply = self.session(ctx, f"probe-{name}", prompt, left, workspace=work, effort=ctx.params.get("probe_effort") or None,
                                           model=ctx.params.get("probe_model") or None)
        return {**head, "answer": "" if why else reply}, used

    def reminder(self, remind, page):
        """The sentence a critic names for a reminder, when it stands in the page as it was (spaces aside); else None."""
        text = " ".join(str((remind or {}).get("sentence") or "").split()) if isinstance(remind, dict) else ""
        return text if len(text.split()) >= 5 and text in " ".join(page.split()) else None

    def roll_back(self, adapter, rev, kept):
        """Take a revision's change out again, in every file it touched. A whole file when nothing changed it since;
        otherwise its own blocks, each put back where its new text still stands once. False, with nothing written,
        when that cannot be done in one of them. A reminder changed no file: withdrawing it only stops it being shown."""
        if rev.get("kind") == "reminder":
            return True
        parts = rev.get("parts") or [{"file": rev.get("file"), "blocks": rev.get("blocks") or []}]
        texts = {}
        for n, part in enumerate(parts):
            path = Path(adapter) / str(part.get("file"))
            now = path.read_text(errors="replace") if path.is_file() else None
            saved, after = kept / rev["id"] / f"{n}.before", kept / rev["id"] / f"{n}.after"
            if not saved.is_file():
                saved, after = kept / f"{rev['id']}.before", kept / f"{rev['id']}.after"       # a record made before changes had parts
            if now is None or not saved.is_file():
                return False
            if after.is_file() and now == after.read_text():
                texts[path] = saved.read_text()
                continue
            text = now
            for old, new in part.get("blocks") or []:
                if not new or text.count(new) != 1:
                    return False
                text = text.replace(new, old, 1)
            texts[path] = text
        for path, text in texts.items():
            path.write_text(text)
        for rel, source in DERIVED.items():
            if Path(adapter) / source in texts:
                self.derive(adapter, Path(adapter) / rel)
        return True

    def derive(self, adapter, page):
        """Write a derived page again from its file (the codebook's page from its json), with the adapter's own tool."""
        tool = Path(adapter) / ".hermit" / "codebook_page.py"
        if tool.is_file():
            import subprocess
            subprocess.run([sys.executable, str(tool), "--dir", str(Path(page).parent)], capture_output=True, timeout=60, check=False)
