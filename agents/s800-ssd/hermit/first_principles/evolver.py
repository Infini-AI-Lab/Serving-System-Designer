"""Commit and deploy a search policy through Hermit's adapter lifecycle."""

import json
import sys
import time
from pathlib import Path

from hermit.agent.evolver.base import Evolver, StepResult

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills/serving-plan"))
import search_policy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import revise  # noqa: E402  the harness's policy file and the text of a move

OFFERS = "skills/serving-plan/offers.json"     # the outer loop's designs: the design manager's catalog the main agent takes from


class FirstPrinciplesEvolver(Evolver):
    supports_resume = True

    def step(self, ctx):
        trajectories = ctx.workspace.learning_material / "current" / "trajectories"
        paths = sorted(trajectories.glob("*/search.json"))
        if not paths:
            # Terminate the Trainer run only once `freeze_at` is reached; earlier steps lacking `search.json` return
            # `"done"` without committing changes so the outer loop remains active.
            try:
                state = json.loads((Path(ctx.params["history"]) / "stream.json").read_text())
            except (OSError, ValueError, KeyError, TypeError):
                state = {}
            freeze = float(state.get("freeze_at") or 0)
            if state.get("final") or (freeze and time.time() >= freeze):
                return StepResult("stop", "No search decision remains: the freeze has come")
            return StepResult("done", "No search decision at this step: nothing is committed, and the stream goes on")
        text = paths[0].read_text()
        if not search_policy.valid(text):
            return StepResult("failed", "Hermit refused a malformed search policy")
        policy = json.loads(text)
        target = ctx.workspace.adapter / search_policy.FILE
        before = search_policy.read(target)
        # A priced move of the harness's own policy (pipeline.harness_move: revise.py on engsim), committed with it.
        moved = paths[0].with_name("policy.toml")
        move = json.loads(paths[0].with_name("harness_move.json").read_text()) if paths[0].with_name("harness_move.json").is_file() else None
        harness_before = revise.policy_of(ctx.workspace.adapter)
        harness_after = revise.policy_from(moved.read_text()) if moved.is_file() else harness_before
        if moved.is_file() and (not move or harness_after != {**harness_before, **move["move"]["to"]}):
            return StepResult("failed", "Hermit refused a harness policy that is not the priced move")
        # The outer loop's designs for the design manager (pipeline.offers_staged): appended to the adapter's offers.json.
        offers_new, offers_target = paths[0].with_name("offers.json"), ctx.workspace.adapter / OFFERS
        offers_before = json.loads(offers_target.read_text()) if offers_target.is_file() else {"offers": []}
        offers_after = json.loads(offers_new.read_text()) if offers_new.is_file() else offers_before
        had = [o.get("id") for o in offers_before.get("offers") or []]
        if [o.get("id") for o in (offers_after.get("offers") or [])][:len(had)] != had:
            return StepResult("failed", "Hermit refused offers that drop or reorder an offer already made")
        added = [o for o in offers_after.get("offers") or [] if o.get("id") not in had]
        if policy == before and harness_after == harness_before and not added:
            return StepResult("done", "The live search policy already reflects the evidence")
        if policy != before:
            target.write_text(json.dumps(policy, indent=2) + "\n")
            # The direction review a focus or a redirect was made from goes in with it, as a page of the same skill.
            page = paths[0].with_name(search_policy.DIRECTION)
            if page.is_file():
                (ctx.workspace.adapter / search_policy.DIRECTION_FILE).write_text(page.read_text())
        files = [search_policy.FILE] if policy != before else []
        if harness_after != harness_before:
            files.append(revise.write_policy(ctx.workspace.adapter, harness_after))
        if added:
            offers_target.write_text(json.dumps(offers_after, indent=1) + "\n")
            files.append(OFFERS)
        out = Path(ctx.params["history"])
        text = search_policy.explain(policy) if policy != before else ""
        if move and harness_after != harness_before:
            m = move["move"]
            said = "; ".join(revise.said(k, v, m["from"][k]) for k, v in m["to"].items())
            shown = ", ".join(f"{k} {m['from'][k]} -> {v}" for k, v in m["to"].items())
            text = (text + " " if text else "") + (f"The harness's policy moved: {shown}, priced at {m['end']:+.1%} "
                                                     f"at the deadline (±{m['end_se']:.1%}) on this engagement's own results: {said}.")
        if added:
            shown = "; ".join(f"{o['id']} [{o['field']}] {o['title']} for {o['signal']} (from {o['from']}, {o['gain'][0]:+g} to {o['gain'][1]:+g}%, "
                              f"verify {o['route']})" + (f", answering {o['answers']}" if o.get("answers") else "") for o in added)
            text = (text + " " if text else "") + (f"The outer loop offered {len(added)} design(s) to the design manager's catalog: {shown}. "
                                                     f"`explore catalog C<k>` shows one whole; `explore take C<k>` makes it a design.")
        loops = paths[0].with_name("loops.json")
        numbers = json.loads(loops.read_text()) if loops.is_file() else None
        event = {"t": time.time(), "method": "first-principles", "result": "revised", "boundary": policy.get("anchor"), "trigger": "search",
                 **({"loops": numbers} if numbers else {}),
                 "file": files[0], "files": files, "before": before, "policy": policy, "reason": text,
                 **({"harness": {"before": harness_before, "after": harness_after, "move": move["move"]}} if move and harness_after != harness_before else {}),
                 **({"offers": [o["id"] for o in added]} if added else {})}
        with (out / "updates.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        return StepResult("done", text, extra={"update": event})
