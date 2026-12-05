"""Skill ownership and the small search policy shared by Explore and Hermit."""

import json
import math
import os
import re
from pathlib import Path


SKILLS = (
    "serving-cache", "serving-engagement", "serving-fundamentals", "serving-fusion",
    "serving-kernels", "serving-scheduler", "serving-specialize", "serving-speculative-decoding",
    "serving-runtime", "serving-decode", "serving-prefill",
)
SKILL_BY_LAYER = {"cache": "serving-cache", "config": "serving-engagement", "engine": "serving-runtime", "kernel": "serving-kernels",
                  "scheduler": "serving-scheduler", "architecture": "serving-specialize", "speculative": "serving-speculative-decoding"}
LAYER_BY_SKILL = {skill_name: layer for layer, skill_name in SKILL_BY_LAYER.items()} | {"serving-fusion": "kernel"}
FILE = "skills/serving-plan/search.json"
DIRECTION = "direction.md"                      # beside it: the review a focus or a redirect is made from (brief())
DIRECTION_FILE = "skills/serving-plan/" + DIRECTION
NORMAL = {"action": "continue"}
ACTIVE = {"verify", "redirect", "focus"}
CLOSED = {"completed", "shipped", "rejected", "parked", "infeasible"}
VERIFY_AGE_S = 300
STALL_S = 45 * 60
LEASE_S = 45 * 60
# A request's time, as the traffic profile of a counted run divides it (`explore map`): the losses a design can act on,
# and the measured signals that are a part of each. A design says which one it acts on by the signal it declares.
PROFILE_SIGNALS = {
    "map.decode": {"run.decode_p10", "step.decode_ms", "hw.decode_step", "hw.decode_hbm", "log.accept_len", "step.draft", "kernel.spec"},
    "map.cold_prefill": {"step.prefill_ms", "map.uncached_tokens", "hw.prefill_hbm", "hw.prefill_tensor", "hw.prefill_share"},
    "map.warm_wait": {"log.pending_tokens"},
    "map.thrash": {"map.thrash_tokens", "cache.capacity_loss", "cache.policy_loss", "run.cache_hit"},
    # scheduler losses (from explore.schedule_split): decode stalled behind prefill, and queue wait
    "map.stall": {"log.stall"},
    "map.queue": {"log.queue"},
}
PROFILE_STAGES = {"map.decode": "decode", "map.cold_prefill": "prefill"}
STAGE_PAGE = {"map.decode": "serving-decode", "map.cold_prefill": "serving-prefill", "map.warm_wait": "serving-prefill", "step.busy": "serving-runtime",
              "map.stall": "serving-scheduler", "map.queue": "serving-scheduler"}   # a page that splits this loss into its parts
# Where a design that declared no signal is taken to act, by its layer. A kernel, engine or architecture design can act
# on any part of a request: it has no default, and a direction review asks for its signal.
LOSS_BY_LAYER = {"cache": "map.thrash", "speculative": "map.decode", "scheduler": "map.warm_wait"}
FOCUS_MIN = 0.3            # a loss under this share of request time is not worth turning the search for
FOCUS_RATIO = 2.0          # ... and it must be this many times the share the next experiment acts on
FOCUS_REST_S = 90 * 60     # after a review of a loss was answered, overridden or ran out, none on the same loss for this long


def skill(point):
    return point.get("skill") or SKILL_BY_LAYER.get(point.get("layer"), "serving-fundamentals")


def sections(point):
    return point.get("parts") or [{"skill": skill(point), "work": point.get("mechanism") or point.get("title", "")}]


def tests(memory):
    """Only recorded paired outcomes can establish that a line of work paid."""
    history = memory.get("verification_history", [])
    yield from history
    known = {(r["design"], r["t"]) for r in history}
    for pid, point in memory.get("points", {}).items():
        check = (point.get("verification") or {}).get("result") or {}
        if isinstance(check.get("passed"), bool) and check.get("t") and (pid, check["t"]) not in known:
            yield {"design": pid, "skill": skill(point), **check}


def waiting(memory, now):
    """Return delivered patches waiting for their paired traffic test. A patch explicitly released via
    `explore search --from F<N>` is excluded unless a newer patch for that design is subsequently delivered."""
    points = memory.get("points", {})
    released = memory.get("verify_released") or {}
    for pid, builder in memory.get("builders", {}).items():
        point = points.get(pid)
        delivered = builder.get("delivered")
        if not point or point.get("status") in CLOSED or not delivered or now - delivered < VERIFY_AGE_S:
            continue
        if float(released.get(pid) or 0) >= float(delivered):
            continue
        spec = point.get("verification") or {}
        if (spec.get("result") or {}).get("t", 0) < delivered and (spec or not builder.get("applied")):
            yield pid, delivered


def majority_share(value):
    return type(value) in (int, float) and 0.5 < value <= 1


def a_share(value):
    return type(value) in (int, float) and 0 < value <= 1


def ceiling(share):
    """The most income a design could add by removing a loss entirely, as a fraction (Amdahl): the same requests
    in (1 - share) of the time."""
    return share / (1 - share) if 0 <= share < 0.99 else 99.0


def acts_on(point):
    """The request-time loss a design acts on: by the measured signal it declared, else by its layer; None when
    neither says."""
    if point.get("loss") in PROFILE_SIGNALS:            # an offer names the loss it acts on (explore offer --loss)
        return point["loss"]
    measured = point.get("signal") or {}
    if measured.get("value") is not None:
        for loss in PROFILE_SIGNALS:
            if targets(point, loss):
                return loss
    return LOSS_BY_LAYER.get(point.get("layer"))


def next_design(memory, now):
    """The design the next experiment would go to as things stand: the oldest delivered patch waiting for its paired
    test, else the design being worked, else the first of the open loop's ranking."""
    points = memory.get("points", {})
    queue = sorted(waiting(memory, now), key=lambda row: row[1])
    if queue:
        return queue[0][0]
    active = memory.get("active")
    if active in points and points[active].get("layer") != "config" and points[active].get("status") not in CLOSED:
        return active
    for loop in reversed(memory.get("loops") or []):
        if loop.get("closed"):
            continue
        for pid in loop.get("ranked") or []:
            if pid in points and points[pid].get("layer") != "config" and points[pid].get("status") not in CLOSED:
                return pid
    return None


def targets(point, signal):
    """Match a design's measured signal to a request-time loss across skill categories."""
    measured = point.get("signal") or {}
    sid = measured.get("id")
    stage = PROFILE_STAGES.get(signal)
    return (measured.get("value") is not None and
            (sid == signal or sid in PROFILE_SIGNALS[signal] or (stage is not None and measured.get("stage") == stage)))


def focus_answered(policy, memory, outcomes):
    points = memory.get("points", {})
    return ((memory.get("search_override") or {}).get("since") == policy["since"] or any(
        r["t"] > policy["since"] and targets(points.get(r["design"], {}), policy["signal"]) for r in outcomes))


def profile_focus(memory, previous, good, outcomes, now):
    """A direction review, from the newest counted run's own profile. It compares where request time goes with what
    the next experiment acts on, and turns the search when the largest loss is at least FOCUS_RATIO times the share
    that experiment could touch and no smaller than FOCUS_MIN. Nothing here names a stage: whichever loss the profile
    shows largest is the one, and an experiment that already acts on it is left alone."""
    last = float(previous.get("seen", 0))
    anchor = max((m for m in good if (m.get("map") or {}).get("share")), key=lambda m: m["t"], default=None)
    shares = anchor["map"]["share"] if anchor else {}
    largest = max(((sid, shares.get(sid[4:]) or 0.0) for sid in PROFILE_SIGNALS), key=lambda row: row[1], default=None)
    points = memory.get("points", {})
    pid = next_design(memory, now)
    on = acts_on(points.get(pid) or {}) if pid else None
    touched = float(shares.get(on[4:]) or 0.0) if on else 0.0
    # A design with no declared signal and no layer-level default loss acts on an unknown share rather than zero,
    # so do not trigger a search redirect based on a missing share estimate.
    loss = (largest if largest and pid and on is not None and on != largest[0]
            and largest[1] >= max(FOCUS_MIN, FOCUS_RATIO * touched) else None)
    if previous.get("action") == "focus":
        if now >= previous["until"] or focus_answered(previous, memory, outcomes):
            return {**NORMAL, "seen": now, "held": previous["signal"], "held_until": now + FOCUS_REST_S}
        if not anchor or anchor["t"] <= last or (loss and loss[0] == previous["signal"]):
            return previous
        if not loss:
            return {**NORMAL, "seen": anchor["t"]}
    if loss and previous.get("held") == loss[0] and now < float(previous.get("held_until") or 0):
        loss = None                               # the agent answered a review of this loss a short while ago: its decision stands
    if loss and anchor["t"] > last:
        signal, share = loss
        return directive("focus", now, anchor["t"], anchor["id"], signal=signal, share=share, ahead=pid, ahead_share=round(touched, 4))
    return None


PAUSES = "pauses.json"          # beside the agent's logs: the runner's pauses of this run ([{from, to}]; hermit/clock.py)
PAUSES_JSONL = "pauses.jsonl"   # in-container pauses appended by agents/_lib/harness.sh


def paused_intervals(logs=None):
    """[(from, to)] of the run's pauses from pauses.json and pauses.jsonl; [] when there is none."""
    base = Path(logs or os.environ.get("AGENT_LOGS") or "/agent-logs")
    raw = []
    path = base / PAUSES
    if path.is_file():
        try:
            rows = json.loads(path.read_text())
            if isinstance(rows, list):
                raw.extend(rows)
        except (OSError, ValueError):
            pass
    jpath = base / PAUSES_JSONL
    if jpath.is_file():
        try:
            for line in jpath.read_text(errors="replace").splitlines():
                if line.strip():
                    raw.append(json.loads(line))
        except (OSError, ValueError):
            pass
    out = []
    for r in raw:
        try:
            a, b = float(r["from"]), float(r["to"])
        except (KeyError, TypeError, ValueError):
            continue
        if b > a:
            out.append((a, b))
    merged = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def active_s(since, now, pauses=()):
    """The seconds from `since` to `now` outside the pauses (hermit/clock.py's active_s)."""
    since, now = float(since or 0), float(now)
    if now <= since:
        return 0.0
    return (now - since) - sum(max(0.0, min(b, now) - max(a, since)) for a, b in pauses or ())


def choose(memory, previous, now, *, use_profile=False, pauses=None):
    """The policy from here. A review that was answered is remembered through the quiet stretches after it."""
    decision = decide(memory, previous, now, use_profile=use_profile, pauses=pauses)
    if (decision.get("action") == "continue" and "held" not in decision and previous.get("held")
            and now < float(previous.get("held_until") or 0)):
        decision = {**decision, "held": previous["held"], "held_until": previous["held_until"]}
        if previous.get("action") in ACTIVE or "seen" in decision or "seen" not in previous:
            return decision
        return {**decision, "seen": previous["seen"]}
    return decision


def decide(memory, previous, now, *, use_profile=False, pauses=None):
    """Prioritize establishing a clear profile, running ready verifications, and redirecting stalled lines of work.
    Stall duration is measured on active engagement time, excluding runner pause intervals (`pauses` or $AGENT_LOGS/pauses.json)."""
    good = [m for m in memory.get("measurements", []) if m.get("gate") == 1 and (m.get("income") or 0) > 0
            and not (m.get("profiled") or m.get("screen"))]
    if not good:
        return NORMAL
    outcomes = sorted(tests(memory), key=lambda r: r["t"])
    if use_profile and (focus := profile_focus(memory, previous, good, outcomes, now)):
        return focus
    anchor = max(good, key=lambda m: (m["income"], m["t"]))
    queue = sorted(waiting(memory, now), key=lambda row: row[1])
    last = float(previous.get("seen", 0))
    if queue:
        pid = queue[0][0]
        if previous.get("action") == "verify" and previous.get("design") == pid and now < previous.get("until", 0):
            return previous
        return directive("verify", now, last, anchor["id"], design=pid)

    if previous.get("action") == "redirect" and now < previous.get("until", 0):
        moved = any(r["t"] > previous["since"] and r["skill"] != previous["skill"] for r in outcomes)
        if not moved:
            return previous
        return {**NORMAL, "seen": now}

    if len(outcomes) >= 2:
        a, b = outcomes[-2:]
        if a["t"] > last and a["design"] != b["design"] and a["skill"] == b["skill"] and not (a["passed"] or b["passed"]):
            return directive("redirect", now, now, anchor["id"], skill=b["skill"], designs=[a["design"], b["design"]], reason="two paired tests missed")

    active = memory.get("active")
    point = memory.get("points", {}).get(active) or {}
    completed = max([m["t"] for m in good] + [r["t"] for r in outcomes])
    recent = max(completed, float((memory.get("gpu_lease") or {}).get("started") or 0), last)
    if point and point.get("layer") != "config" and active_s(recent, now, paused_intervals() if pauses is None else pauses) >= STALL_S:
        return directive("redirect", now, now, anchor["id"], skill=skill(point), designs=[active], reason="45 minutes without a measured result")
    return {**NORMAL, **({"seen": last} if last else {})}


def directive(action, now, seen, anchor, **fields):
    return {"action": action, "since": now, "until": now + LEASE_S, "seen": seen, "anchor": anchor, **fields}


def read(path):
    try:
        text = path.read_text()
    except OSError:
        return NORMAL
    return json.loads(text) if valid(text) else NORMAL


def valid(text):
    def is_time(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    try:
        value = json.loads(text)
    except ValueError:
        return False
    if not isinstance(value, dict) or not is_time(value.get("seen", 0)):
        return False
    action = value.get("action")
    if action == "continue":
        return (set(value) <= {"action", "seen", "held", "held_until"} and ("held" in value) == ("held_until" in value)
                and ("held" not in value or (value["held"] in PROFILE_SIGNALS and is_time(value["held_until"]))))
    if (not isinstance(action, str) or action not in ACTIVE
            or not is_time(value.get("since")) or not is_time(value.get("until"))
            or not 0 < value["until"] - value["since"] <= LEASE_S or not re.fullmatch(r"M\d+", str(value.get("anchor")))):
        return False
    keys = {"action", "since", "until", "seen", "anchor"}
    if action == "focus":
        return (keys | {"signal", "share"} <= set(value) <= keys | {"signal", "share", "ahead", "ahead_share"}
                and isinstance(value["signal"], str) and value["signal"] in PROFILE_SIGNALS and a_share(value["share"])
                and ("ahead" not in value or bool(re.fullmatch(r"P\d+", str(value["ahead"]))))
                and ("ahead_share" not in value or (type(value["ahead_share"]) in (int, float) and 0 <= value["ahead_share"] <= 1)))
    if action == "verify":
        return set(value) == keys | {"design"} and bool(re.fullmatch(r"P\d+", str(value["design"])))
    return (set(value) == keys | {"skill", "designs", "reason"} and value["skill"] in SKILLS
            and value["reason"] in ("two paired tests missed", "45 minutes without a measured result")
            and isinstance(value["designs"], list) and 1 <= len(value["designs"]) <= 2
            and all(re.fullmatch(r"P\d+", str(pid)) for pid in value["designs"]))


def active(policy, memory, now):
    if policy.get("action") not in ACTIVE or now >= policy.get("until", 0):
        return NORMAL
    if (memory.get("search_override") or {}).get("since") == policy.get("since"):
        return NORMAL
    if policy["action"] == "focus" and focus_answered(policy, memory, tests(memory)):
        return NORMAL
    if policy["action"] == "verify" and policy["design"] not in dict(waiting(memory, now)):
        return NORMAL
    return policy


def permitted(policy, pid, point):
    if policy["action"] == "verify":
        return pid == policy["design"]
    if policy["action"] == "focus":
        return point.get("layer") == "config" or targets(point, policy["signal"])
    return policy["action"] != "redirect" or point.get("layer") == "config" or skill(point) != policy["skill"]


def explain(policy, catalog=False):
    """Format outer-loop search guidance for the main agent (`explore next`, and advisory notes on `explore work` and
    `build`). Guidance is strictly advisory and never blocks execution. When `catalog` is True, non-config designs come
    from outer-loop offers (`explore take` / `explore ask`) rather than `explore add`."""
    aside = "`explore search --from F<k> --why REASON` sets it aside"
    if policy["action"] == "verify":
        return (f"The outer loop advises running {policy['design']}'s paired check next: its patch has waited longest. This is "
                "advice; nothing is held for it. If evidence already decides it without a traffic run (its own pre-check is a "
                "NO-GO, or the loss it acts on is gone), record that as a sourced fact (`explore fact \"...\" --from M<k>`) and "
                "set the advice aside with `explore search --from F<k> --why REASON`.")
    choose = ("take an offer that acts on it (`explore take C<k>`) or, when none does, ask for one (`explore ask \"the loss "
              "and its share\" --from M<k> --signal ID`)" if catalog else "choose a design another skill covers")
    if policy["action"] == "redirect":
        return (f"The outer loop advises turning from {policy['skill']} after {policy['reason']} "
                f"({', '.join(policy['designs'])}). Re-read {policy['anchor']}'s measured loss (the direction review, "
                f"`{DIRECTION}` in the serving-plan skill, has it against every open design) and "
                + (choose.replace("acts on it", "another skill covers") if catalog else choose) +
                f". Advice only; {aside} if fresh evidence supports staying on this path.")
    if policy["action"] == "focus":
        ahead = (f" The next design in line, {policy['ahead']}, acts on {policy.get('ahead_share', 0):.0%} of it." if policy.get("ahead") else "")
        act = (choose if catalog else
               f"research a mechanism, declare its measured signal with `explore add|edit --signal {policy['signal']} --signal-from M<k>`")
        return (f"The outer loop advises {policy['signal']} ({policy['share']:.0%} of request time in {policy['anchor']}).{ahead} "
                f"The direction review is `{DIRECTION}` in the serving-plan skill: the profile, what each open design can reach, "
                f"and what the skills and the field have against this loss (`techniques --signal {policy['signal']}`). "
                f"Decide from it: {act.replace('--signal ID', '--signal ' + policy['signal'])}, and register its paired check "
                f"(`explore verify`). A measured signal for the same stage also qualifies. Advice only; {aside} if fresh "
                "evidence supports another priority.")
    return "The outer loop gives no search advice now."


LOSS_WORDS = {"map.decode": "decode (tokens being generated)", "map.cold_prefill": "cold prefill (tokens computed for the first time)",
              "map.thrash": "cache thrash (tokens computed again after eviction)", "map.warm_wait": "waiting (queued, or stalled behind other work)",
              "map.stall": "decode stall (active decode delayed by concurrent prefill chunks)",
              "map.queue": "admission queue (requests waiting for running or cache capacity)"}


def brief(memory, policy, catalog=(), scout=""):
    """The direction review a focus or a redirect is made from, as a page: where the newest counted run's request time
    goes, what each open design could reach by Amdahl's bound, the readings inside the largest loss, and what the
    skills' catalogs hold against it. Numbers and sources only; the choice of mechanism is the agent's."""
    measurements = {m["id"]: m for m in memory.get("measurements", [])}
    anchor = measurements.get(policy.get("anchor")) or {}
    shares = (anchor.get("map") or {}).get("share") or {}
    points = memory.get("points", {})
    rows = sorted(((sid, float(shares.get(sid[4:]) or 0.0)) for sid in PROFILE_SIGNALS), key=lambda row: -row[1])
    signal = policy.get("signal") or (rows[0][0] if rows else "")
    out = [f"# Direction review at {policy.get('anchor')}", "",
           "Written by the self-improving process from this engagement's own records, and replaced at the next review. "
           "It holds measurements and sources. Which mechanism to build is your decision, from them.", "",
           "**Why now:** " + (f"the next experiment in line ({policy['ahead']}) acts on {policy.get('ahead_share', 0):.0%} of request time, "
                              f"and {LOSS_WORDS.get(signal, signal)} holds {policy['share']:.0%}." if policy.get("action") == "focus" and policy.get("ahead")
                              else f"{policy.get('reason')} in {policy.get('skill')} ({', '.join(policy.get('designs') or [])})." if policy.get("action") == "redirect"
                              else f"{LOSS_WORDS.get(signal, signal)} holds {policy.get('share', 0):.0%} of request time."), "",
           f"## Where request time goes ({policy.get('anchor')}, load {anchor.get('load')}, income {anchor.get('income')})", "",
           "| loss | signal | share of request time | the most removing all of it could add |", "|---|---|---|---|"]
    out += [f"| {LOSS_WORDS.get(sid, sid)} | `{sid}` | {share:.0%} | {ceiling(share):+.0%} income |" for sid, share in rows]
    out += ["", "The last column is a ceiling (the same requests in less time), not an estimate: a design that removes a third of a "
            "loss gets a third of the time, and a claim above its loss's ceiling cannot hold.", "",
            "## What the open designs act on", "", "| design | skill | acts on | that loss's share | its ceiling | claimed gain | state |", "|---|---|---|---|---|---|---|"]
    undeclared = []
    for pid, p in points.items():
        if p.get("layer") == "config" or p.get("status") in CLOSED:
            continue
        on = acts_on(p)
        share = float(shares.get(on[4:]) or 0.0) if on else None
        declared = (p.get("signal") or {}).get("id")
        if not declared:
            undeclared.append(pid)
        gain = p.get("gain") or []
        check = (p.get("verification") or {}).get("result") or {}
        state = (f"paired test {check['gain_pct']:+.1f}%" if check.get("gain_pct") is not None else
                 "patch delivered, untested" if ((memory.get("builders") or {}).get(pid) or {}).get("delivered") else p.get("status", ""))
        out.append(f"| {pid} {str(p.get('title', ''))[:48]} | {skill(p)} | " + (f"`{declared}`" if declared else f"{on} (by its layer; no signal declared)" if on else "not declared")
                   + f" | {'' if share is None else f'{share:.0%}'} | {'' if share is None else f'{ceiling(share):+.0%}'} | "
                   + (f"{gain[0]:g}-{gain[1]:g}%" if len(gain) == 2 else "") + f" | {state} |")
    if undeclared:
        out += ["", f"No measured signal is declared for {', '.join(undeclared)}: `explore edit P<k> --signal ID --signal-from {policy.get('anchor')}` "
                "says what each acts on, from this run's own value."]
    readings = [r for r in ((anchor.get("hw") or {}).get("readings") or []) if isinstance(r, str)]
    stage = PROFILE_STAGES.get(signal)
    inside = [r for r in readings if stage and r.lower().startswith(stage)] or readings[:6]
    if inside:
        out += ["", f"## Inside {LOSS_WORDS.get(signal, signal)}: the counters of {policy.get('anchor')}", ""] + [f"- {r}" for r in inside[:8]]
        out += ["", f"A step-level breakdown (which kernels, how much host time between them) needs a profiled repeat: `profile-traffic"
                + (f" --stage {stage}" if stage else "") + "`, then `roofline step`."]
    if STAGE_PAGE.get(signal):
        out += [f"`{STAGE_PAGE[signal]}` splits this loss into its parts, each with the signal that measures it and the layer page that acts on it."]
    out += ["", f"## Designs against `{signal}`, and the skills' cards that match it", "",
            "A design comes first from this profile, this model's and engine's own code and the field's research; a design no card holds "
            "is as valid. The cards are a reference: one that matches gives where its code is, how to measure it, its bound and when it fails.", ""]
    if catalog:
        out += [f"The skills' cards hold {len(catalog)} techniques that move it (`techniques --signal {signal}`). By skill, with the first "
                "of each in a line; `techniques show NAME` prints one whole, and its `measure` line says whether it applies to this run:", ""]
        by_skill = {}
        for e in catalog:
            by_skill.setdefault(e["skill"], []).append(e)
        for name, entries in by_skill.items():
            out.append(f"- **{name}** ({len(entries)}): " + "; ".join(e["name"] for e in entries[:10]) + ("; ..." if len(entries) > 10 else "") + ".")
            out += [f"  - {e['name']}: {str(e.get('mechanism', ''))[:150]}" for e in entries[:2]]
    else:
        out += [f"`techniques --signal {signal}` lists what the skills hold against it; `refs grep` and `prsearch search` search the field."]
    if scout:
        out += ["", scout]
    out += ["", "## What is asked", "",
            f"The outer loop's advice, not a hold: one decision, from these numbers. A design that acts on `{signal}` (an offer "
            f"taken with `explore take C<k>`, or asked for with `explore ask`, where the outer loop designs) with its measured "
            f"signal declared and its paired check registered (`explore verify`), or fresh evidence that another priority is "
            f"right (`explore search --from F<k> --why REASON`). "
            "The designs already built stay in the record and can be taken up again after it."]
    return "\n".join(out) + "\n"
