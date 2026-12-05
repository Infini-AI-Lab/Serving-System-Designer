"""The self-improving process: one review of the agent's trajectory, after BoxBox (Tan et al., arXiv:2611.09218), made beside a
serving engagement that is never paused.

BoxBox lets the task-solving agent call for a review of its own harness in the middle of a long performance task; a
kernel validates the revision, hot-reloads it and rolls a faulty one back, and the task goes on in the same context.
Its reviews end in one of three ways: the harness is retained, the agent gets focused feedback on this task, or a
reusable ability is added (a tool, a rule, a change of the loop). In their runs a review took 2% of the task's time,
most reviews were retentions, and the gains came from tools that fused repeated work and from feedback that named an
unsupported judgment.

Here a step is a revision of the harness, and every revision is a version of S800's adapter (agents/s800-ssd/adapter, the
Hermit adapter): Hermit checks it, commits it and keeps it, and it is laid over what the agent's harness reads.

  when        the process looks at every benchmark the agent files and every checkpoint it saves (pipeline.py). A look
              is code: the accounts, and the price of every move of the policy (seconds, no model). A look that finds
              nothing to revise is not a step: it leaves no version, tells the agent nothing, starts no cooldown and
              counts toward no budget, and the next benchmark is looked at again
  policy      one knob of the harness's policy moved (skills/serving-plan/policy.toml; revise.py): by code, priced by
              playing the rest of the engagement forward under the move
  ability     a tool under skills/learned-tools/, by the reviewer (one session of the learner's model), validated here
              (it compiles, its name is free, it runs on this engagement's real files): the hot plug-in
  rule        a change of a page, by the reviewer, only for an error the agent made twice or more

A step never ends in words alone: every recorded step must produce a concrete adapter revision. The reviewer is invoked
only for a loss priced above the intervention threshold and chooses between adding a validated tool, updating a page
rule, or retaining without change (any accompanying diagnostic concern is delivered only alongside a valid change).
Reviews that build nothing valid do not count as steps, start no cooldown, mark the loss as left, and stop invoking the
reviewer after `EMPTY_REVIEWS` empty reviews in one engagement (`review = "always"` restores BoxBox's four-way outcome
including standalone text feedback).

Every deployed change is snapshotted so `take_out` can roll it back if a subsequent review judges it harmful, and
invalid changes never reach the live harness. Standalone text reminders, multi-agent wording critics, follow-up
wording retries, and unpriced policy edits are intentionally omitted.

    run(evolver, ctx, lib)      the step; `lib` is streaming_rrsi's module (its file helpers)
"""
from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from hermit.agent.evolver.base import StepResult

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import accounts  # noqa: E402
import builder  # noqa: E402
import engsim  # noqa: E402
import revise  # noqa: E402
import evidence  # noqa: E402
import trajectory  # noqa: E402
import yielding  # noqa: E402

TOOLS = "skills/learned-tools"
INDEX = f"{TOOLS}/SKILL.md"
NAME = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
DECISIONS = ("retain", "feedback", "ability", "rule")
EFFECTS = ("helped", "no_effect", "harmful")
FEEDBACK_WORDS = 150        # the review is asked for 120; a few more are let through
FEEDBACK_PARTS = ("observation", "gap", "why_it_matters")
SEEN_MIN = 3                # an ability replaces work the trajectory shows at least this often
INSTANCES_MIN = 2           # a rule answers an error made at least this often
TOOL_BYTES = 24000
SAVES_MIN = 10.0            # a tool is admitted when, priced on the recorded trajectory, it saves this many minutes of a 12-hour
                            # engagement over the time that is left
SMOKE_S = 180
REPAIR_MIN_S = 240          # a refused change is given back to the session only with this much of the clock left
OPENED_BY = {"benchmark": "a benchmark the agent has just filed", "checkpoint": "a checkpoint the agent has just saved"}
VERIFY_RUNS, VERIFY_MIN = 2, 45.0   # an intervention is read again after this many runs, or this many minutes of a 12-hour engagement
VERIFY_AT_LEAST = {"supply": 60.0, "blocked": 30.0, "abandoned": 60.0, "unbuilt": 30.0}     # minimum elapsed scaled minutes before evaluating losses
                                    # whose remediation requires building and running a new engine candidate
RUN_BOUND = ("blocked", "crashes", "checks", "flat", "unbuilt", "unrun")    # per-run losses evaluated after `VERIFY_RUNS` runs (or `2 * VERIFY_MIN`
                                    # if fewer runs complete) so single-run intervals do not produce premature verdicts
AGAIN_MIN = 120.0           # a loss that an intervention removed and that came back is told again after this long, not sooner
FREE = "No loss is assigned to this review: read the whole trajectory and decide."
EMPTY_REVIEWS = 3           # reviews that built nothing valid, in one engagement, after which the reviewer is not asked again: a session
                            # that changes nothing is not a step, and this bounds how many there can be


# The parts of the reviewer's prompt that differ by what a step may end in (prompts/self_improving.md).
NO_WORDS = {
    "how_many": "one of three",
    "feedback_choice": "",
    "ignored": "An agent that ignored an instruction does not need the instruction again.",
    "feedback_order": ("If you have a concern to state beside an ability or a rule, write `{output}/feedback.json` before you build. It is told to the agent "
                       "with your change, and only with it: a step never ends in words alone, so a concern with no tool or rule behind it is a `retain`:"),
    "decisions": "retain | ability | rule",
    "feedback_check": "a concern has its three parts and its length;",
}
WORDS = {
    "how_many": "one of four",
    "feedback_choice": ("**feedback.** One concern about this task, told to the agent as it works. Use it for an unsupported judgment, an\n"
                        "omission, or evidence that is still open. It holds three things: the observation, with the ids of the records that\n"
                        "show it; the gap; and why it matters, with its cost in minutes, windows or income. State only the concern and its\n"
                        "basis. Do not tell the agent what to run next, do not offer a menu of next steps, and do not turn a preference into a\n"
                        "concern: a gap in the evidence does not show that another direction is better. At most 120 words.\n\n"),
    "ignored": "An agent that ignored an instruction does not need the instruction again: say in feedback what its records show, once.",
    "feedback_order": ("If your decision is feedback, or you have a concern to state beside an ability or a rule, write `{output}/feedback.json` as soon as "
                       "the diagnosis is done, before you build anything. It is delivered to the agent at once, while you go on:"),
    "decisions": "retain | feedback | ability | rule",
    "feedback_check": "feedback has its three parts and its length;",
}


POLICY_LOSSES = ("unbuilt", "supply", "blocked", "unrun", "abandoned")     # losses the harness's own policy answers (revise.py): how many builders
                                    # it keeps working and on what, which waits it moves, whether windows are raced


def target(binding, interventions, now, scale):
    """What is done about the binding loss beside the policy's own move: ("review", why) for the reviewer, who changes the
    harness (a tool, a rule on a page), or ("retain", why) and ("wait", why), which ask nobody. No loss is answered with
    words. A loss the policy answers is left to it. A loss a reviewer's change did not remove, twice, is left."""
    if not binding:
        return "retain", "no loss of this period is above the bar for a change"
    key = binding["key"]
    if key in POLICY_LOSSES:
        return "retain", f"`{key}` is answered by the harness's policy, and no move of it is worth taking now"
    past = [iv for iv in interventions if iv.get("key") == key]
    if not past:
        return "review", f"`{key}` is the largest loss a change of the harness could remove"
    last = past[-1]
    if last.get("status") == "left":
        # The reviewer looked at this loss and built nothing. It is not shown to it again; other handwork than it saw is.
        if key in accounts.TOOL_LOSSES and binding.get("gram") and binding.get("gram") != last.get("gram"):
            return "review", f"other handwork than {last['id']} was shown ({' -> '.join(binding['gram'])})"
        return "retain", f"the reviewer saw `{key}` at {last.get('boundary')} ({last['id']}) and built nothing for it"
    if last.get("status") == "open":
        return "wait", f"{last['id']} on `{key}` has not been read again yet"
    if last.get("status") == "helped":
        if now - float(last.get("t") or 0) >= AGAIN_MIN * 60 * scale:
            return "review", f"`{key}` fell after {last['id']} and is back"
        return "retain", f"`{key}` fell after {last['id']}; what is left of it is not taken up again so soon"
    if last.get("status") == "unused":
        return "retain", f"the agent was given the tool of {last['id']} for `{key}` and has not run it: it stays, and nothing more is built for that loss"
    if len([iv for iv in past if iv.get("status") not in ("helped", "open")]) < 2:
        return "review", f"{last['id']} changed the harness for `{key}` and the same count did not fall ({last.get('baseline')} -> {last.get('after')} min an hour)"
    return "retain", f"two changes for `{key}` changed nothing ({', '.join(iv['id'] for iv in past[-2:])}): it is left"


def due(iv, check, scale):
    """Whether an open intervention has had its occasions and is read again now."""
    key, runs, minutes = iv.get("key"), int(check.get("runs") or 0), float(check.get("minutes") or 0)
    if minutes < VERIFY_AT_LEAST.get(key, 0.0) * scale:
        return False
    return runs >= VERIFY_RUNS or minutes >= VERIFY_MIN * scale * (2 if key in RUN_BOUND else 1)


def reading(iv, check):
    """What became of the loss an intervention was made for. A tool the agent never ran did not remove it: `unused`,
    whatever the count did, so nothing is credited to it and it is not promoted."""
    status = accounts.verdict(float(iv["baseline"]), float(check["metric"]))
    return "unused" if check.get("uses") == 0 and status == "helped" else status


def flat(text, n=600):
    return " ".join(str(text or "").split())[:n]


def feedback_of(raw, known, earlier):
    """(the feedback as it is told, why it is not). Its three parts, records the ledger holds, its length, and not
    what an earlier self-improving step already said."""
    if not isinstance(raw, dict):
        return None, "feedback.json is not an object"
    missing = [k for k in FEEDBACK_PARTS if not flat(raw.get(k))]
    if missing:
        return None, f"the feedback lacks {', '.join(missing)}"
    ids = [str(i) for i in raw.get("evidence_ids") or [] if str(i) in known]
    if not ids:
        return None, "the feedback cites no record the ledger holds"
    sentence = lambda x: x if x.endswith((".", "!", "?")) else x + "."  # noqa: E731
    text = " ".join(sentence(flat(raw[k], 500)) for k in FEEDBACK_PARTS)
    if len(text.split()) > FEEDBACK_WORDS:
        return None, f"the feedback has {len(text.split())} words, above {FEEDBACK_WORDS}"
    for old in earlier:
        if set(ids) == set(old.get("evidence_ids") or []) or difflib.SequenceMatcher(None, text, str(old.get("text") or "")).ratio() > 0.8:
            return None, f"an earlier self-improving step said this ({old.get('id')})"
    return {"text": text, "evidence_ids": ids[:8], **{k: flat(raw[k], 500) for k in FEEDBACK_PARTS}}, None


def history_text(revisions, reviews, used, updates):
    """Earlier self-improving steps of this engagement, for the review: each ability with how often the agent called it
    since, each rule, each move of the policy, how many reviews built nothing (and, in the ablation, each feedback)."""
    out = []
    for r in reviews:
        if r.get("kind") == "self-improving":
            out.append(f"- feedback {r.get('id')} after {r.get('boundary')}: {flat(r.get('text'), 400)}")
    for r in revisions:
        if r.get("kind") == "ability":
            u = used.get(r.get("tool")) or {}
            out.append(f"- {r['id']} [{r.get('status')}] ability `{r.get('tool')}` after {r.get('boundary')}: {flat(r.get('summary'), 240)} "
                       f"Called {u.get('uses', 0)} times since ({u.get('failed', 0)} failed)."
                       + (f" Read so far: {r['effect']} ({flat(r.get('effect_note'), 160)})." if r.get("effect") else ""))
        elif r.get("kind") == "rule":
            out.append(f"- {r['id']} [{r.get('status')}] rule in `{r.get('file')}` after {r.get('boundary')}: {flat(r.get('summary'), 240)}"
                       + (f" Read so far: {r['effect']} ({flat(r.get('effect_note'), 160)})." if r.get("effect") else ""))
    for r in revisions:
        if r.get("kind") == "policy":
            out.append(f"- {r['id']} policy after {r.get('boundary')}: {r.get('summary')} (by code, priced {float((r.get('priced') or {}).get('end') or 0):+.1%} at the end).")
    kept = sum(1 for u in updates if u.get("method") == "self-improving" and u.get("result") == "retained")
    if kept:
        out.append(f"- {kept} review{'s' if kept > 1 else ''} built nothing.")
    return "\n".join(out) or "(this is the first self-improving step of the engagement)"


def change_of(lib, before, after, changed):
    """The change as it is kept and told: its parts, its words, its diff."""
    parts, added, removed, diff = [], 0, 0, []
    for rel in changed:
        old, new = before.get(rel, ""), after.get(rel, "")
        blocks, a, r = lib.blocks(old, new)
        parts.append({"file": rel, "blocks": blocks, "new": rel not in before, "gone": rel not in after})
        added, removed = added + a, removed + r
        diff += list(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True), f"a/{rel}", f"b/{rel}"))
    return {"parts": parts, "added": added, "removed": removed, "diff": "".join(diff)}


def take_out(adapter, rev, kept):
    """Take a change out of the copy again: a file it added is removed, a file it changed gets its text back (whole
    when nothing changed it since, else block by block). False, with nothing written, when a block cannot be found."""
    todo = []
    for n, part in enumerate(rev.get("parts") or []):
        path = Path(adapter) / str(part.get("file"))
        if part.get("new"):
            todo.append((path, None))
            continue
        saved, after = kept / rev["id"] / f"{n}.before", kept / rev["id"] / f"{n}.after"
        now = path.read_text(errors="replace") if path.is_file() else None
        if not saved.is_file():
            return False
        if now is None or (after.is_file() and now == after.read_text()):
            todo.append((path, saved.read_text()))
            continue
        text = now
        for old, new in part.get("blocks") or []:
            if not new or text.count(new) != 1:
                return False
            text = text.replace(new, old, 1)
        todo.append((path, text))
    for path, text in todo:
        if text is None:
            path.unlink(missing_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    return True


def ours(found, name, p):
    """Whether a command of this name on the machine is a self-improving tool of this engagement (its link, or the file
    itself under a live root): then a later self-improving step may change it."""
    try:
        real = Path(found).resolve()
    except OSError:
        return False
    return any(real == (Path(root) / TOOLS / f"{name}.py").resolve() for root in p.get("live") or []) or real.parent.name == "learned-tools"


def smoke(tool, args, cwd):
    """Run the tool as the agent would, on the arguments the review named. (ok, what it printed or why it failed)."""
    try:
        done = subprocess.run([shutil.which("python3") or sys.executable, str(tool), *[str(a) for a in args]], cwd=str(cwd), capture_output=True,
                              text=True, timeout=SMOKE_S, stdin=subprocess.DEVNULL, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        return False, f"it did not end within {SMOKE_S} s"
    except OSError as e:
        return False, f"it could not be started: {e}"
    if done.returncode != 0:
        return False, f"it exited with {done.returncode}: {flat(done.stderr or done.stdout, 300)}"
    if not (done.stdout or "").strip():
        return False, "it printed nothing"
    return True, flat(done.stdout, 400)


def run(ev, ctx, lib):
    p = ctx.params
    began = time.time()
    mode = str(p.get("review") or "targeted")
    words_alone = mode == "always"                     # only the ablation lets a step end in words (the module's docstring)
    revisions_path, updates_path, kept = ev.paths(ctx)
    kept.mkdir(parents=True, exist_ok=True)
    revisions = lib.read_json(revisions_path, []) or []
    material, boundary, ledger = ev.boundary(ctx)
    cap = float(p.get("cap_min") or 30) * 60
    clock = lambda: cap - (time.time() - began)
    adapter, output = ctx.workspace.adapter, ctx.workspace.output
    before = lib.snapshot(adapter)
    usage, timings, cpu = [], {}, yielding.cpu_s()
    handle = [None]
    row = {"step": getattr(ctx.progress, "step", None), "t": began, "method": "self-improving", "boundary": boundary.get("benchmark"),
           "trigger": boundary.get("trigger"), "final": bool(boundary.get("final"))}

    def finish(result, reason="", revision=None, status="done"):
        if row.get("asked") and not words_alone:
            row["review_built"] = result == "deployed"      # a review is work the process started; the step is what it delivers
        if row.get("revised") and result in ("retained", "refused", "skipped", "priced"):
            # The reviewer changed nothing at this step, and the policy did: the step is a revision.
            result, reason, revision = "revised", f"{row['revised']} (the review of `{row.get('target')}`: {reason})", revision or row.get("revision_of_policy")
        row["is_step"] = result in ("revised", "deployed", "feedback") or (words_alone and result in ("retained", "refused", "skipped"))
        path = Path(p["history"]) / "stream.json"
        state = lib.read_json(path, {}) or {}
        if row.get("review_built") is False:
            state["empty_reviews"] = int(state.get("empty_reviews") or 0) + 1      # bounded (EMPTY_REVIEWS); its time and cost count as any session's
        if not row["is_step"] and result != "ended" and "prev_t" in state and not row.get("final"):
            # Not a step: a look that found nothing to revise, or a review that built nothing valid. The schedule's clock
            # and the count of steps go back to where they were (pipeline.py set them when it gave this boundary), so
            # the next benchmark is looked at too.
            state.update({"last_t": state["prev_t"], "attempts": max(0, int(state.get("attempts") or 0) - 1), "looks": int(state.get("looks") or 0) + 1})
        if state and result != "ended":
            path.write_text(json.dumps(state) + "\n")
        timings["total_s"] = round(time.time() - began, 1)
        timings["cpu_s"] = round(yielding.cpu_s() - cpu, 1)
        row.update({"result": result, "reason": reason, "revision": revision, "timings": timings,
                    "usage": [u.__dict__ for u in usage], "adapter": lib.digest(lib.snapshot(adapter))})
        with open(updates_path, "a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        revisions_path.write_text(json.dumps(revisions, indent=1, default=str) + "\n")
        line = (reason if row["is_step"] and result in ("deployed", "feedback", "revised") else f"not a step, nothing to revise: {reason}" if result == "priced"
                else f"not a step, the review built nothing: {reason}" if not row["is_step"] and row.get("asked") else f"no change: {reason}")
        (output / "report.md").write_text(line + "\n")
        return StepResult(status, line[:300], session=handle[0], usage=usage, extra={"update": row})

    if material is None or not boundary:
        return finish("ended", "no boundary is left: the stream ends", status="stop")
    way = ev.gives_way(ctx)
    if way:
        return finish("skipped", f"gave way to the agent before the review: {way}")

    known = {str(r["id"]) for r in ledger.get("records") or [] if r.get("id")}
    reviews_path = Path(p["history"]) / "reviews.json"
    reviews = lib.read_json(reviews_path, []) or []
    updates = []
    try:
        updates = [json.loads(line) for line in updates_path.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        pass
    used = lib.read_json(material / "abilities.json", {}) or {}
    told = {"row": None, "why": None}
    lock = threading.Lock()

    def tell():
        """Deliver the feedback the session wrote, once: the quick reaction, before anything is built."""
        with lock:
            if told["row"] or not (output / "feedback.json").is_file():
                return
            raw = lib.read_json(output / "feedback.json")
            if raw is None:
                return                                  # still being written
            feedback, why = feedback_of(raw, known, [r for r in reviews if r.get("kind") == "self-improving"])
            refused = ev.forbidden(ctx, feedback["text"]) if feedback else None
            if refused:
                feedback, why = None, f"it advises what the task forbids ({refused})"
            if not feedback:
                told["why"] = why
                return
            review = {"id": f"RV{len(reviews) + 1}", "t": time.time(), "step": row["step"], "boundary": row["boundary"], "trigger": row["trigger"],
                      "kind": "self-improving", "verdict": None, **feedback}
            reviews.append(review)
            reviews_path.write_text(json.dumps(reviews, indent=1, default=str) + "\n")
            evidence.tell(p.get("live"), "stream-reviews.json", reviews)
            told["row"] = review
            timings["feedback_told_s"] = round(time.time() - began, 1)

    # ---- the algorithm (accounts.py): read each open intervention again by the count it was made for, then target the
    # largest recoverable loss of the period. Code decides all of this; a model is asked only when the harness is to change.
    acc = lib.read_json(material / "accounts.json", {}) or {}
    checks = lib.read_json(material / "verify.json", {}) or {}
    iv_path = Path(p["history"]) / "interventions.json"
    interventions = lib.read_json(iv_path, []) or []
    scale = float(acc.get("scale") or 1.0)
    moment = float(boundary.get("t") or time.time())
    row["verified"] = []
    for iv in interventions:
        c = checks.get(iv.get("id"))
        if iv.get("status") == "open" and c and due(iv, c, scale):
            iv.update({"after": c["metric"], "status": reading(iv, c), "verified_at": row["boundary"],
                       "verified_step": row["step"], "verified_over": {"runs": c["runs"], "minutes": c["minutes"], **({"uses": c["uses"]} if "uses" in c else {})}})
            row["verified"].append({"id": iv["id"], "key": iv["key"], "before": iv["baseline"], "after": c["metric"], "status": iv["status"]})
            # A change of the harness is judged by the loss it was made for: its record carries the reading.
            rev = next((r for r in revisions if r.get("id") == iv.get("revision")), None)
            if rev is not None:
                rev.update({"effect": "helped" if iv["status"] == "helped" else "no_effect",
                            "effect_note": f"`{iv['key']}`: {iv['baseline']} -> {c['metric']} min an hour" + (", and the agent never ran it" if iv["status"] == "unused" else ""),
                            "effect_step": row["step"]})
    binding = acc.get("binding") if isinstance(acc.get("binding"), dict) else None
    largest = (binding or {}).get("key")
    if mode == "always":
        act, reason = "review", "a review at every self-improving step"
    else:
        # The largest loss above the bar that something can still be done about: one that was left after two tries, or
        # whose intervention is still being read, does not keep the next one from being taken up.
        act, reason = target(binding, interventions, moment, scale)
        for other in (acc.get("above") or [])[1:]:
            if act == "review":
                break
            took, why_took = target(other, interventions, moment, scale)
            if took == "review":
                binding, act, reason = other, took, why_took
    empty = int((lib.read_json(Path(p["history"]) / "stream.json", {}) or {}).get("empty_reviews") or 0)
    if act == "review" and mode != "always" and empty >= EMPTY_REVIEWS:
        act, reason = "retain", f"{empty} reviews of this engagement built nothing: the reviewer is not asked again, and the policy's moves go on"
    if act == "review" and binding and mode != "always":
        # Priced before anybody is asked: the most a change can save is the loss itself, at the rate it ran, over the time
        # left (for handwork: every round of it, as if the tool cost nothing). Under the bar no session is started.
        left_h = float(boundary.get("left_min") or 0) / 60
        most = (float(binding["per_use_s"]) * float(binding.get("per_hour") or 0) * left_h / 60 if binding.get("key") == "handwork" and binding.get("per_use_s") is not None
                else float((acc.get("rate") or {}).get(binding["key"], accounts.metric(acc, binding["key"]))) * left_h)
        if most < SAVES_MIN * scale:
            act, reason = "retain", (f"`{binding['key']}` is worth at most {most:.0f} min over the {left_h:.1f} h left, under the {SAVES_MIN * scale:.0f} min "
                                     f"a change of the harness has to save: nobody is asked")
    row.update({"accounts": {"binding": largest, "losses": {x["key"]: x["minutes"] for x in acc.get("losses") or []}}, "act": act, "act_why": reason,
                "target": binding["key"] if binding and act == "review" else None})

    def opened(level, review=None, revision=None, status="open"):
        """Put the intervention on record with the count it is judged by."""
        iv = {"id": f"IV{len(interventions) + 1}", "key": binding["key"], "level": level, "t": moment, "step": row["step"], "boundary": row["boundary"],
              "baseline": float((acc.get("rate") or {}).get(binding["key"], accounts.metric(acc, binding["key"]))), "minutes": binding["minutes"],
              "status": status, "review": review, "revision": revision, **({"gram": binding["gram"]} if binding.get("gram") else {})}
        interventions.append(iv)
        row["intervention"] = iv["id"]
        return iv

    def keep_interventions():
        iv_path.write_text(json.dumps(interventions, indent=1, default=str) + "\n")

    # ---- the revision (revise.py): one move of the harness's own policy, chosen by playing the rest of the engagement
    # forward from the state the record is in, on rates the engagement's own runs have moved. Code, no model, seconds.
    policy_now = revise.policy_of(adapter)
    made, why_none = None, None
    if mode != "always":
        try:
            memory = lib.read_json(Path(p.get("explore") or Path(p.get("workspace") or "/workspace") / "explore") / "memory.json", {}) or {}
            view = {**memory, "measurements": [m for m in memory.get("measurements") or [] if float(m.get("t") or 0) <= moment + 1]}
            built = builder.started(p["history"])
            live_line = None if p.get("replay") or p.get("script") else builder.line(p)
            calls = [r for r in (trajectory.calls(p["logs"]) if p.get("logs") else []) if r["t"] <= moment]
            pri = revise.posterior(engsim.priors(), view, built, lib.read_json(Path(p.get("logs") or ".") / "hooks-state.json", {}) or {}, calls)
            state, hours = revise.state_of(view, live_line or revise.line_at(memory, moment), built, moment)
            if not p.get("build", True):
                pri["designs"], state["designs"], state["losers"] = 0, 0, 0          # no builder may be started in this run: that knob is worth nothing
            last = {}
            for iv in interventions:
                if iv.get("key") == "policy":
                    last[iv["knob"]] = iv["from"]
            # A move is priced with the builders the dollar bound still allows, not with as many as the policy would start.
            budget = len(built) + builder.room(p["history"], float(p.get("build_usd") or 0.0))
            # A Codex engagement: its CLI runs no command in the background, so the hook moves no wait and that knob stays.
            made, ranked = revise.choose(pri, state, {**policy_now, "budget": budget}, hours, last=last,
                                         held=(("wait",) if str(p.get("backend") or "") == "codex" else ()) + ("focus",))   # only the first-principles loop acts on `focus`
            row["verification_backlog"] = (live_line or {}).get("waiting", [])
            row["next_verification"] = (live_line or {}).get("next_verification")
            row["policy"] = {"was": policy_now, "state": {k: state[k] for k in ("t", "best", "designs", "order", "losers")} | {"waiting": len(state["queue"]), "building": len(state["working"])},
                             "seen": pri["seen"], "response": pri["response"], "builders_allowed": budget,
                             "moves": [{k: r[k] for k in ("knob", "from", "to", "end", "end_se", "avg")} for r in ranked[:5]]}
            if not made and ranked:
                why_none = f"the move worth most, {ranked[0]['knob']} {ranked[0]['from']} -> {ranked[0]['to']}, is priced at {ranked[0]['end']:+.1%} at the end (±{ranked[0]['end_se']:.1%})"
        except Exception as e:  # noqa: BLE001  a step that cannot price a move makes none
            why_none = f"no move could be priced ({type(e).__name__}: {e})"
    if made:
        # The move is a version of the adapter: its policy file, held to the adapter's own check like any learner's edit.
        policy_new = {**policy_now, made["knob"]: made["to"]}
        rel = revise.write_policy(adapter, policy_new)
        check = ctx.tools["check_spec"](path=str(adapter)) if "check_spec" in ctx.tools else {"passed": True}
        if not check.get("passed") or revise.policy_of(adapter) != policy_new:
            lib.restore(adapter, before)
            why_none = ("the adapter's check refused the move " + f"{made['knob']} {made['from']} -> {made['to']}: "
                        + ("; ".join(f"{i.get('path')}: {i.get('problem')}" for i in (check.get("issues") or [])[:3])[:300] or "the file does not hold it"))
            made = None
    if made:
        after = lib.snapshot(adapter)
        change = change_of(lib, before, after, [rel])
        back = next((iv for iv in reversed(interventions) if iv.get("key") == "policy" and iv.get("knob") == made["knob"] and iv.get("from") == made["to"]
                     and iv.get("status") == "kept"), None)
        if back:
            back["status"], back["moved_back_at"] = "moved back", row["boundary"]       # what this engagement showed since has priced it the other way
        rid = f"REV{len(revisions) + 1}"
        text = revise.said(made["knob"], made["to"], made["from"])
        revisions.append({"id": rid, "kind": "policy", "status": "deployed", "boundary": row["boundary"], "trigger": row["trigger"], "step": row["step"], "t": time.time(),
                          "knob": made["knob"], "from": made["from"], "to": made["to"], "summary": f"{made['knob']}: {made['from']} -> {made['to']}", "instruction": text,
                          "priced": {k: made[k] for k in ("end", "end_se", "avg", "candidates", "paid", "builders")}, "saving": bool(made.get("saving")), "seen": row["policy"]["seen"],
                          "undoes": back["id"] if back else None, "file": rel, "files": [rel], "adapter": lib.digest(after), "parts": change["parts"]})
        home = kept / rid
        home.mkdir(parents=True, exist_ok=True)
        (home / "0.before").write_text(before.get(rel, ""))
        (home / "0.after").write_text(after[rel])
        (kept / f"{rid}.diff").write_text(change["diff"])
        evidence.lay(p.get("live"), p["history"], rel, after[rel])       # in force now: the hook, `sweep` and `explore policy` read it there
        before = after                                  # what a review in this same step starts from, and goes back to
        evidence.tell(p.get("live"), "revisions.json", [{k: r.get(k) for k in ("id", "kind", "status", "file", "files", "boundary", "summary", "instruction",
                                                                                 "evidence_ids", "applies_when", "applies_at", "trigger", "step", "tool", "replaces",
                                                                                 "seen", "expected", "priced")} for r in revisions])
        interventions.append({"id": f"IV{len(interventions) + 1}", "key": "policy", "knob": made["knob"], "from": made["from"], "to": made["to"], "level": 0, "t": moment,
                              "step": row["step"], "boundary": row["boundary"], "status": "kept", "revision": rid, "priced": made["end"]})
        row.update({"intervention": interventions[-1]["id"], "revision_of_policy": rid})
        policy_now = policy_new

    def builders_kept():
        """The builders the policy asks for, brought up to their number (builder.py). Not in a replay: none is started there."""
        if not policy_now.get("build") or not p.get("build", True) or p.get("replay") or p.get("script"):
            return []
        left = float(boundary.get("left_min") or 0) - float(p.get("freeze_min") or 0) * scale
        room = builder.room(p["history"], float(p.get("build_usd") or 0.0))
        if left < builder.NEEDS_MIN or room < 1:
            return []
        started, deferred = builder.keep({**p, "out": p["history"]}, p["history"], policy_now["build"],
                                  "the self-improving process keeps the build line working", time.time() + 60 * min(builder.BUILD_MIN, left - 5),
                                  rework=bool(policy_now.get("rework")), order=int((row.get("policy") or {}).get("state", {}).get("order") or 0),
                                  attempts=int(policy_now.get("attempts") or 1), design=bool(policy_now.get("design")), most=room)
        if deferred:
            row["builders_deferred"] = deferred
        return [{"design": r["design"], "by": r["by"]} for r in started]

    row["builders_started"] = builders_kept()
    moved = (f"{rid} changed the harness's policy: {made['knob']} {made['from']} -> {made['to']}, priced at {made['end']:+.1%} of what is served at the "
             f"end (±{made['end_se']:.1%}) and {made['avg']:+.1%} over the time"
             + (f"; about {-made['builders']:.0f} builder session(s) fewer, which this engagement's results no longer price" if made.get("saving") else "") if made else "")
    row["revised"] = moved
    if act in ("retain", "wait"):
        # No loss goes to the reviewer. With a move of the policy this is a step: the harness has a new version. Without
        # one it is a look that found nothing to revise, and not a step (the record keeps which move came closest).
        keep_interventions()
        staffed = f"; {len(row['builders_started'])} builder(s) started to keep the line at {policy_now['build']}" if row["builders_started"] else ""
        if made:
            return finish("revised", moved + staffed, revision=rid)
        return finish("priced", reason + (f"; {why_none}" if why_none else "") + staffed)
    # A loss the policy does not answer goes to the reviewer in the same step: the move above is code, the review a session.

    logs = trajectory.session_logs(p["logs"]) if p.get("logs") else []
    workspace = Path(p.get("workspace") or "/workspace")
    earlier = [iv for iv in interventions if binding and iv.get("key") == binding["key"]]
    assignment = FREE if not binding or mode == "always" else (
        f"This review is assigned one loss, the largest recoverable one in `{material}/accounts.md`:\n\n> **{binding['key']}**, {binding['minutes']:.0f} min "
        f"({binding['share']:.0%} of the time the accounts cover). {binding['text']}\n\n"
        + (f"The agent was told of it at {earlier[-1].get('boundary')} ({earlier[-1].get('review')}), and the same count did not fall: "
           f"{earlier[-1].get('baseline')} -> {earlier[-1].get('after')} min an hour. Words did not change it. " if earlier else "")
        + "Decide whether a change of the harness removes this loss: a tool that does the work it is made of, or a rule on the page that led to it. "
          "If neither would, retain. Do not take up another loss in this review.")
    prompt = ev.fill("self_improving.md", ctx, material=material, minutes=max(1, int(clock() // 60)),
                     trigger=OPENED_BY.get(row["trigger"], str(row["trigger"])) + (f" ({row['boundary']})" if row["boundary"] else ""),
                     left_hours=f"{float(boundary.get('left_min') or 0) / 60:.1f}", words=int(p.get("max_added_words") or 150),
                     engine=p.get("engine") or "(no engine source in this run)", workspace=workspace,
                     session_logs=", ".join(f"`{x}`" for x in logs[-2:]) or "(none on this machine)", assignment=assignment,
                     **{k: v.replace("{output}", str(output)) for k, v in (WORDS if words_alone else NO_WORDS).items()},
                     history=history_text(revisions, reviews, used, updates))

    def ask(text, role):
        """One turn of the review's session, with the feedback watched for while it runs."""
        row["asked"] = True
        canned = ev.scripted(ctx, role)
        t0 = time.time()
        if canned is not None:
            if canned.get("feedback") is not None:
                (output / "feedback.json").write_text(json.dumps(canned["feedback"]))
            for rel, content in (canned.get("files") or {}).items():
                (adapter / rel).parent.mkdir(parents=True, exist_ok=True)
                (adapter / rel).write_text(content)
            ev.apply_script(ctx, canned, output / "done.json")
            if words_alone:
                tell()
            timings["review_s"] = round(timings.get("review_s", 0.0) + time.time() - t0, 1)
            return None
        stop = threading.Event()

        def watch():
            while words_alone and not stop.wait(2.0):     # BoxBox's quick reaction; here words wait for the change they come with
                tell()
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        try:
            session, spent, why, _ = ev.session(ctx, role, text, max(1.0, clock()), resume=handle[0], tools=("check_spec",))
        finally:
            stop.set()
            watcher.join(timeout=5)
        handle[0] = session
        usage.extend(spent)
        if words_alone:
            tell()
        timings["review_s"] = round(timings.get("review_s", 0.0) + time.time() - t0, 1)
        return why

    def judged(done):
        """A later review's reading of the earlier changes: kept with each, and a harmful one is taken out."""
        out = []
        for rid, said in (done.get("effects") or {}).items() if isinstance(done.get("effects"), dict) else []:
            rev = next((r for r in revisions if r.get("id") == rid and r.get("kind") in ("ability", "rule")), None)
            effect = (said or {}).get("effect") if isinstance(said, dict) else None
            if not rev or effect not in EFFECTS:
                continue
            rev.update({"effect": effect, "effect_note": flat((said or {}).get("why"), 300), "effect_step": row["step"]})
            if effect == "harmful" and rev.get("status") == "deployed_unvalidated" and take_out(adapter, rev, kept):
                rev.update({"status": "rolled_back", "defect": "harmful", "defect_note": rev["effect_note"], "rolled_back_at": row["step"]})
                out.append(rid)
        return out

    def problem_of(done, after, changed):
        """Why the change is refused, or "". The checks the review was told of, in code."""
        decision = done.get("decision")
        ids = [str(i) for i in done.get("evidence_ids") or []]
        unknown = [i for i in ids if i not in known]
        if unknown or not ids:
            return f"it cites records the ledger does not hold ({', '.join(unknown[:5])})" if unknown else "it cites no record"
        if not flat(done.get("diagnosis")) or not flat(done.get("expected")):
            return "done.json lacks the diagnosis or what the change is expected to save"
        tools = [rel for rel in changed if rel.startswith(TOOLS + "/") and rel.endswith(".py")]
        if revise.POLICY_FILE in changed:
            return f"{revise.POLICY_FILE} is the harness's policy: a move of it is made and priced by code, not by a review"
        if decision == "ability":
            spec = done.get("ability") if isinstance(done.get("ability"), dict) else {}
            name = str(spec.get("name") or "")
            rel = f"{TOOLS}/{name}.py"
            if not NAME.match(name) or len(name) > 32:
                return f"the tool's name `{name}` is not lower-case words joined by `-`"
            if rel not in after or rel not in changed:
                return f"no tool was written at {rel}"
            stray = [x for x in changed if not x.startswith(TOOLS + "/")]
            if stray:
                return f"an ability changes only {TOOLS}/ ({', '.join(stray[:3])} changed too): a page rule is a decision of its own"
            if int(spec.get("seen") or 0) < SEEN_MIN:
                return f"the work it replaces was seen {int(spec.get('seen') or 0)} times, under {SEEN_MIN}: not yet repeated work"
            for k in ("summary", "use", "replaces"):
                if not flat(spec.get(k)):
                    return f"the ability lacks `{k}`"
            for x in tools:
                if not re.match(r"^#!.*python", after[x]):
                    return f"{x} does not start with `#!/usr/bin/env python3`: the agent calls it as a command"
                if len(after[x].encode()) > TOOL_BYTES:
                    return f"{x} has {len(after[x].encode())} bytes, above {TOOL_BYTES}"
                try:
                    compile(after[x], x, "exec")
                except SyntaxError as e:
                    return f"{x} does not compile: {e.msg} (line {e.lineno})"
            if name not in after.get(INDEX, ""):
                return f"{INDEX} has no entry for `{name}`"
            found = shutil.which(name)
            if found and not ours(found, name, p):
                return f"`{name}` is already a command on this machine ({found}): choose another name"
            if not isinstance(spec.get("smoke"), list):
                return "the ability names no `smoke` arguments to run it on real files"
            t0 = time.time()
            ok, said = smoke(adapter / rel, spec["smoke"], workspace if workspace.is_dir() else material)
            timings["smoke_s"] = round(time.time() - t0, 1)
            row["smoke"] = {"ok": ok, "said": said}
            if not ok:
                return f"run on its own smoke arguments, {said}"
            # The tool's own micro-benchmark: what the handwork cost on the recorded trajectory against what one call of the
            # tool costs (its measured run and one turn), at the rate the handwork came, over the time that is left.
            if binding and binding.get("key") == "handwork" and binding.get("per_use_s") is not None:
                left_h = float(boundary.get("left_min") or 0) / 60
                per_call = timings["smoke_s"] + float(binding["turn_s"])
                saved = (float(binding["per_use_s"]) - per_call) * float(binding["per_hour"]) * left_h / 60
                row["priced"] = {"per_round_s": binding["per_use_s"], "tool_call_s": round(per_call, 1), "rounds_an_hour": binding["per_hour"],
                                 "hours_left": round(left_h, 1), "minutes_saved": round(saved, 1)}
                if saved < SAVES_MIN * scale:
                    return (f"priced on the recorded trajectory it saves {saved:.0f} min over the {left_h:.1f} h left (a round took {binding['per_use_s']} s, "
                            f"a call of the tool takes {per_call:.0f} s, {binding['per_hour']} rounds an hour): under {SAVES_MIN * scale:.0f} min, not worth a tool")
        elif decision == "rule":
            spec = done.get("rule") if isinstance(done.get("rule"), dict) else {}
            if tools:
                return "a rule changes pages; a tool is an ability"
            if str(spec.get("file") or "") not in changed:
                return f"the rule's file `{spec.get('file')}` was not changed"
            instances = sorted({str(i) for i in spec.get("instances") or [] if str(i) in known})
            if len(instances) < INSTANCES_MIN:
                return f"the error it answers is on record {len(instances)} time(s), under {INSTANCES_MIN}" + (": say it in feedback instead" if words_alone else ": not yet a rule")
            for k in ("summary", "cost", "applies_when"):
                if not flat(spec.get(k)):
                    return f"the rule lacks `{k}`"
            words = int(p.get("max_added_words") or 150)
            added = sum(lib.blocks(before.get(x, ""), after.get(x, ""))[1] for x in changed)
            if added > words:
                return f"it adds {added} words, above {words}"
            text = " ".join(new for x in changed for _, new in lib.blocks(before.get(x, ""), after.get(x, ""))[0])
            refused = ev.forbidden(ctx, text)
            if refused:
                return f"it advises what the task forbids ({refused})"
        if binding and mode != "always" and "priced" not in row:
            # Any other change made for a loss: the most it can save is the loss itself, at the rate it ran in the last
            # hour, over the time left. Under the bar it is not worth a change of the harness.
            left_h = float(boundary.get("left_min") or 0) / 60
            most = float((acc.get("rate") or {}).get(binding["key"], accounts.metric(acc, binding["key"]))) * left_h
            row["priced"] = {"loss": binding["key"], "minutes_an_hour": round(most / left_h, 1) if left_h else 0.0, "hours_left": round(left_h, 1),
                             "at_most_minutes": round(most, 1)}
            if most < SAVES_MIN * scale:
                return (f"the loss it is made for, `{binding['key']}`, ran at {row['priced']['minutes_an_hour']} min an hour: at most {most:.0f} min over the "
                        f"{left_h:.1f} h left, under {SAVES_MIN * scale:.0f} min: not worth a change of the harness")
        check = ctx.tools["check_spec"](path=str(adapter)) if "check_spec" in ctx.tools else {"passed": True}
        if not check.get("passed"):
            return "the adapter's check refuses it: " + ("; ".join(f"{i.get('path')}: {i.get('problem')}" for i in (check.get("issues") or [])[:3])[:300] or "no reason given")
        return ""

    def swept():
        """Remove `__pycache__` directories created during smoke testing before snapshotting adapter changes."""
        for junk in list(Path(adapter).rglob("__pycache__")):
            shutil.rmtree(junk, ignore_errors=True)
        return lib.snapshot(adapter)

    why = ask(prompt, "self_improving")
    done = lib.read_json(output / "done.json")
    done = done if isinstance(done, dict) else {}
    after = swept()
    changed = sorted(rel for rel in set(before) | set(after) if before.get(rel) != after.get(rel))
    decision = done.get("decision") if done.get("decision") in DECISIONS else None
    row.update({"decision": decision, "diagnosis": flat(done.get("diagnosis"), 900), "expected": flat(done.get("expected"), 300)})
    problem = ""
    if why and not done:
        problem = f"the review was not finished: {why}"
    elif decision in ("ability", "rule"):
        problem = "nothing was changed" if not changed else problem_of(done, after, changed)
        if problem and problem != "nothing was changed" and not why and clock() > REPAIR_MIN_S and not ev.gives_way(ctx) \
                and (not p.get("script") or "self_improving_again" in (lib.read_json(p["script"], {}) or {})):
            # Told why once, in the same session, with the time that is left: the checks are in code and the session cannot see them.
            row["repaired"] = problem[:300]
            (output / "done.json").unlink(missing_ok=True)
            again = ask(f"Your change was refused by the checks in code: {problem}\n\nYou have {max(1, int(clock() // 60))} minutes. Fix exactly "
                        f"that and write `{output}/done.json` again, or, if it cannot be fixed, restore the files you changed and write "
                        f"done.json with the decision `retain`" + (" (or `feedback`, when your feedback stands by itself)." if words_alone else "."), "self_improving_again")
            done = lib.read_json(output / "done.json")
            done = done if isinstance(done, dict) else {}
            after = swept()
            changed = sorted(rel for rel in set(before) | set(after) if before.get(rel) != after.get(rel))
            decision = done.get("decision") if done.get("decision") in DECISIONS else None
            row["decision"] = decision
            problem = (f"the repair was not finished: {again}" if again and not done else
                       "" if decision not in ("ability", "rule") else "nothing was changed" if not changed else problem_of(done, after, changed))
    elif changed:
        problem = f"the review decided `{decision or 'nothing'}` and changed {len(changed)} file(s): a change is an ability or a rule"

    if not words_alone and not problem and decision in ("ability", "rule"):
        tell()                                          # a concern the reviewer stated beside its change is told with it
    said = told["row"]
    row["feedback"] = {"id": (said or {}).get("id"), "not_told": told["why"] or ("words alone are not told: a step is a revision"
                                                                                  if not said and (output / "feedback.json").is_file() else None)}
    if problem or decision not in ("ability", "rule"):
        lib.restore(adapter, before)                    # whatever the session left: nothing of a refused change, nothing undeclared
        out = judged(done)
        row["taken_out"] = out
        if problem:
            row["refused"] = problem[:400]
        if binding and mode != "always":
            opened(2, review=(said or {}).get("id"), status="open" if said else "left")      # the reviewer's answer to the loss: words, or nothing
        keep_interventions()
        if said:
            return finish("feedback", f"{said['id']}: {said['text'][:240]}" + (f" (a change was refused: {problem[:160]})" if problem else ""))
        if problem:
            return finish("refused" if decision in ("ability", "rule") else "skipped", problem[:400])
        return finish("retained", flat(done.get("diagnosis"), 300) or "the reviewer built nothing for this loss")

    # ---- an ability or a rule that passed: kept so that it can be taken out, and laid over the live harness when the step ends
    spec = done[decision]
    change = change_of(lib, before, after, changed)
    rid = f"REV{len(revisions) + 1}"
    home = kept / rid
    home.mkdir(parents=True, exist_ok=True)
    for n, part in enumerate(change["parts"]):
        (home / f"{n}.before").write_text(before.get(part["file"], ""))
        (home / f"{n}.after").write_text(after.get(part["file"], ""))
    (kept / f"{rid}.diff").write_text(change["diff"])
    main = f"{TOOLS}/{spec['name']}.py" if decision == "ability" else str(spec["file"])
    instruction = (f"`{flat(spec['use'], 300)}`: {flat(spec['summary'], 300)}" if decision == "ability"
                   else lib.passage(before.get(main, ""), after.get(main, "")))
    revisions.append({"id": rid, "kind": decision, "status": "deployed_unvalidated", "file": main, "files": changed, "boundary": row["boundary"],
                      "step": row["step"], "trigger": row["trigger"], "t": float(boundary.get("t") or time.time()), "summary": flat(spec["summary"], 300),
                      "instruction": instruction, "failure": flat(done.get("diagnosis"), 500), "evidence_ids": [str(i) for i in done.get("evidence_ids") or []][:10],
                      "applies_when": flat(spec.get("applies_when") or spec.get("use"), 300), "expected": flat(done.get("expected"), 300),
                      "adapter": lib.digest(after), "words_added": change["added"], "words_removed": change["removed"],
                      "blocks": change["parts"][0]["blocks"], "parts": change["parts"],
                      **({"tool": spec["name"], "use": flat(spec["use"], 300), "replaces": flat(spec["replaces"], 300), "seen": int(spec["seen"]),
                          "smoke": [str(a) for a in spec["smoke"]], "priced": row.get("priced")} if decision == "ability"
                         else {"instances": [str(i) for i in spec["instances"]][:8], "cost": flat(spec["cost"], 300), "priced": row.get("priced")})})
    row["taken_out"] = judged(done)
    if binding and mode != "always":
        opened(2, review=(said or {}).get("id"), revision=rid)
    keep_interventions()
    return finish("deployed", f"{rid} ({decision}) in {main}: {flat(spec['summary'], 200)}"
                  + (f"; feedback {said['id']} was told first" if said else ""), revision=rid)
