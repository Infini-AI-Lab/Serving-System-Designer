#!/usr/bin/env python3
"""Tests for outer-loop liveness, burst protection, pause-aware accounting, and resume recovery:

    PYTHONPATH=$HERMIT_PATH $HERMIT_PYTHON agents/s800-ssd/test_outer_liveness.py

1. A knob the engagement's check does not take is never written; a move the check refused is never proposed again; a
   move that only a version skew would refuse is dropped before it costs an attempt.
2. A burst of attempts, or a spent window of them, holds the policy moves (degraded) and a new window opens after the
   cooldown; the stream raises its end only at the freeze; the evolver stops the run only at the freeze.
3. A Hermit run that finished before the freeze is revived under a new name with the stream's state kept; the watchdog
   re-arms a stream whose trigger is gone and whose update died, keeps its state, backs off, and caps its restarts.
4. The resume's reinstall is undone: what the stream laid is laid back, the installed text kept where it is newer.
5. The stall redirect leaves a pause out; the pauses come from the runner's file or a long silence of the triggers.
6. A session's minutes and cost are its own result's; one the account refused is retried once the login serves again,
   and not counted as having run; CHANGES counts what was installed.
7. Offers that cannot be built before the finish phase are marked late; one priced at another load is marked stale.
"""
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hermit"))
sys.path.insert(0, str(HERE / "skills" / "serving-plan"))
import builder  # noqa: E402
import clock  # noqa: E402
import make_copy  # noqa: E402
import outcome  # noqa: E402
import pipeline  # noqa: E402
import revise  # noqa: E402
import search_policy  # noqa: E402
import stream  # noqa: E402

POLICY = "skills/serving-plan/policy.toml"


def stale_copy(out, drop=("screen",)):
    """A stream directory whose check was made by a harness that did not have `drop` yet (its baseline's knobs), with the
    adapter's policy file as that harness shipped it."""
    root, copy, _ = make_copy.build(None, out)
    for d in (root, copy):
        base = json.loads((d / ".hermit" / "baseline.json").read_text())
        for k in drop:
            base["policy"].pop(k, None)
        (d / ".hermit" / "baseline.json").write_text(json.dumps(base))
    text = "\n".join(line for line in (copy / POLICY).read_text().splitlines() if not any(line.startswith(f"{k} ") for k in drop)) + "\n"
    (copy / POLICY).write_text(text)
    return root, copy


def hermit_step(out, step, move=None, reasons=("`screen` is not a knob of the policy (attempts, build)",), run="stream"):
    """Hermit's record of one step the check refused (steps.jsonl `repaired`), as its Trainer writes it."""
    d = Path(out) / "hermit" / run
    (d / f"step_{step:04d}").mkdir(parents=True, exist_ok=True)
    update = {"t": time.time(), "files": [POLICY], **({"harness": {"move": {"knob": "+".join(move["to"]), **move}}} if move else {})}
    (d / f"step_{step:04d}" / "step_result.json").write_text(json.dumps({"status": "done", "extra": {"update": update}}))
    with open(d / "steps.jsonl", "a") as f:
        f.write(json.dumps({"step": step, "repaired": [{"path": POLICY, "restored_from": "parent", "reason": r} for r in reasons]}) + "\n")


class Skew(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.out = self.t / "out"
        self.root, self.copy = stale_copy(self.out)

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def test_a_knob_the_check_lacks_is_never_written(self):
        moved = {**revise.policy_of(self.copy), "quick": True}
        revise.write_policy(self.copy, moved)
        text = (self.copy / POLICY).read_text()
        self.assertIn("quick = true", text)
        self.assertNotRegex(text, r"(?m)^screen\b", "a knob the engagement's check does not take was written into the policy")
        module, ranges = pipeline.check_module(self.out)
        self.assertEqual(module.policy_problems(text, ranges), [], "the version the evolver writes is refused by the check")

    def test_a_skew_only_move_is_dropped_before_it_costs_an_attempt(self):
        harness = revise.policy_of(self.out / "copy")
        self.assertEqual(pipeline.move_refused(self.out, harness, {"from": {"quick": False}, "to": {"quick": True}}), "")
        why = pipeline.move_refused(self.out, harness, {"from": {"screen": True}, "to": {"screen": False}})
        self.assertIn("no knob screen", why)

    def test_a_refused_move_is_never_proposed_again(self):
        move = {"from": {"quick": False}, "to": {"quick": True}}
        hermit_step(self.out, 10, move)
        rows = pipeline.refusals(self.out)
        self.assertEqual(len(rows), 1)
        self.assertEqual(pipeline.move_key(rows[0]["move"]), pipeline.move_key(move))
        # The look that priced it already at this run would hand the same move back until it is in force: not a refused one.
        (self.out / "priced.json").write_text(json.dumps({"anchor": "M1", "t": time.time(), "move": {**move, "knob": "quick"}}))
        memory = {"measurements": [{"id": "M1", "t": time.time() - 60, "gate": 1, "income": 50.0}]}
        got = pipeline.harness_move({"out": str(self.out)}, memory, revise.policy_of(self.out / "copy"), time.time(), refused=rows)
        self.assertIsNone(got, "a move the check refused was proposed again")
        (self.out / "priced.json").write_text(json.dumps({"anchor": "M1", "t": time.time(), "move": {**move, "knob": "quick"}}))
        self.assertIsNotNone(pipeline.harness_move({"out": str(self.out)}, memory, revise.policy_of(self.out / "copy"), time.time(), refused=[]))
        # Said once, and a refusal for a knob the move never touched (a skew) gives its attempt back.
        state = {"attempts": 9}
        pipeline.refused_of(self.out, state)
        self.assertEqual(state["attempts"], 8)
        pipeline.refused_of(self.out, state)
        self.assertEqual(state["attempts"], 8, "a refusal was counted twice")
        self.assertEqual(len((self.out / "refused.jsonl").read_text().splitlines()), 1)


class Degraded(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.out = self.t / "out"
        self.out.mkdir()

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def sched(self):
        return {"max_attempts": 4, "budget_s": 1e9, "gap": 1800.0, "budget_usd": 0.0}

    def test_a_burst_holds_and_a_new_window_opens_after_it(self):
        now = time.time()
        distinct = {"attempts": 3, "recent": [[now - 5 * k, f"proposal {k}"] for k in range(pipeline.BURST_N)]}
        self.assertEqual(pipeline.degraded(self.out, distinct, self.sched(), now), "", "steps that each proposed something new were held as a loop")
        state = {"attempts": 3, "recent": [now - 5 * k for k in range(pipeline.BURST_N)]}
        why = pipeline.degraded(self.out, state, self.sched(), now)
        self.assertIn("burst", why)
        self.assertIn("burst", json.loads((self.out / "stream.json").read_text())["degraded"]["why"])
        self.assertTrue(pipeline.degraded(self.out, state, self.sched(), now + 600), "the hold ended inside its cooldown")
        self.assertEqual(pipeline.degraded(self.out, state, self.sched(), now + 1801), "")
        self.assertEqual(state["window_from"], 3)

    def test_spent_attempts_hold_never_end(self):
        now = time.time()
        state = {"attempts": 4}
        self.assertIn("attempts", pipeline.degraded(self.out, state, self.sched(), now))
        self.assertFalse(pipeline.open_updates(state, self.sched(), []))
        self.assertEqual(pipeline.degraded(self.out, state, self.sched(), now + 1801), "")
        self.assertTrue(pipeline.open_updates(state, self.sched(), []), "no new window of attempts opened after the hold")

    def test_the_look_holds_and_raises_only_at_the_freeze(self):
        explore = self.t / "explore"
        explore.mkdir()
        began = time.time() - 3600
        (explore / "memory.json").write_text(json.dumps({"began": began, "deadline": began + 36000, "measurements": []}))
        params = {"out": str(self.out), "explore": str(explore), "live": [], "deadline": began + 36000,
                  "schedule": {"method": "first-principles", "max_attempts": 4, "freeze_min": 30}}
        found, held, *_ = pipeline.look(params, {"attempts": 4, "given": []})
        self.assertIsNone(found)
        self.assertIn("attempts", held)
        self.assertTrue((self.out / pipeline.HEARTBEAT).is_file(), "a look left no heartbeat")
        params["deadline"] = time.time() + 60
        (explore / "memory.json").write_text(json.dumps({"began": began, "deadline": time.time() + 60, "measurements": []}))
        with self.assertRaises(pipeline.StreamEnds):
            pipeline.look(params, {"attempts": 0, "given": []})

    def test_the_evolver_stops_only_at_the_freeze(self):
        spec = importlib.util.spec_from_file_location("fp_evolver", HERE / "hermit" / "first_principles" / "evolver.py")
        try:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except ImportError as e:
            self.skipTest(f"Hermit is not importable here: {e}")
        material = self.t / "material"
        (material / "current" / "trajectories").mkdir(parents=True)
        ctx = types.SimpleNamespace(workspace=types.SimpleNamespace(learning_material=material, adapter=self.t / "adapter"),
                                    params={"history": str(self.out)})
        (self.out / "stream.json").write_text(json.dumps({"attempts": 64, "freeze_at": time.time() + 3600}))
        evolver = module.FirstPrinciplesEvolver.__new__(module.FirstPrinciplesEvolver)
        self.assertEqual(evolver.step(ctx).status, "done", "the run was stopped before the freeze")
        (self.out / "stream.json").write_text(json.dumps({"attempts": 64, "freeze_at": time.time() - 1}))
        self.assertEqual(evolver.step(ctx).status, "stop")


def args_for(t, deadline, began=None):
    explore = Path(t) / "explore"
    explore.mkdir(exist_ok=True)
    (explore / "memory.json").write_text(json.dumps({"began": began or time.time() - 3600, "measurements": []}))
    return types.SimpleNamespace(explore=str(explore), deadline=deadline, freeze_min=30.0, activity="", replay=False, script=None)


class Alive(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.out = self.t / "out"
        self.out.mkdir()
        self.live = self.t / "live"
        (self.live / "skills" / "serving-plan").mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def test_a_run_that_ended_early_is_revived_with_its_state(self):
        a = args_for(self.t, time.time() + 6 * 3600)
        run = self.out / "hermit" / "stream"
        run.mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({"final_commit": "e725aba6be", "stop_reason": "the Evolver stopped the run"}))
        (self.out / "stream.json").write_text(json.dumps({"attempts": 64, "given": ["M1"]}))
        self.assertEqual(stream.revive(a, self.out, pipeline), "stream-2")
        self.assertEqual(pipeline.run_name(self.out), "stream-2")
        self.assertEqual(json.loads((self.out / "revivals.jsonl").read_text())["from"], "e725aba6be")
        self.assertEqual(json.loads((self.out / "stream.json").read_text())["attempts"], 64, "the revival reset the stream's state")
        self.assertIsNone(stream.revive(a, self.out, pipeline), "a live run was revived again")
        late = self.t / "late"
        late.mkdir()
        (late / "hermit" / "stream").mkdir(parents=True)
        (late / "hermit" / "stream" / "summary.json").write_text(json.dumps({"final_commit": "x"}))
        self.assertIsNone(stream.revive(args_for(self.t, time.time() + 60), late, pipeline), "a run that ended at its freeze was revived")

    def test_the_watchdog_rearms_a_killed_stream_with_its_state(self):
        a = args_for(self.t, time.time() + 6 * 3600)
        stale_copy(self.out)
        (self.out / "laid" / "skills" / "serving-plan").mkdir(parents=True)
        (self.out / "laid" / POLICY).write_text("wait = 2\nfocus = true\n")
        state = {"attempts": 17, "given": ["M1", "M2"], "last_t": 123.0}
        (self.out / "stream.json").write_text(json.dumps(state))
        dead = os.fork()
        if dead == 0:
            os._exit(0)
        os.waitpid(dead, 0)
        (self.out / "stream.pid").write_text(str(dead))      # killed mid-update: its pid is gone
        agent = {"live": [str(self.live)]}
        calls = []

        def arm(cmd, **kw):                                    # what `stream.py --arm` does to the files the watchdog reads
            calls.append(cmd)
            for p in stream.trigger_files(agent["live"]):
                p.write_text(json.dumps({"cmd": ["true"]}))
            return types.SimpleNamespace(returncode=0)
        with mock.patch.object(stream.subprocess, "run", side_effect=arm), mock.patch.object(stream.sys, "argv", ["stream.py", "--watch", "--out", str(self.out)]):
            stream.watch(a, self.out, agent)
            w = json.loads((self.out / stream.WATCH).read_text())
            self.assertEqual(len(calls), 1, "the watchdog did not re-arm a stream whose trigger was gone")
            self.assertIn("--arm", calls[0])
            causes = " ".join(w["restarts"][0]["causes"])
            self.assertIn("trigger is gone", causes)
            self.assertIn("died", causes)
            self.assertFalse((self.out / "stream.pid").exists())
            self.assertEqual(json.loads((self.out / "stream.json").read_text()), state, "the re-arm touched the stream's state")
            self.assertEqual((self.out / "laid" / POLICY).read_text(), "wait = 2\nfocus = true\n")
            # Gone again at once: the second re-arm waits for its back-off; a cap holds the rest.
            for p in stream.trigger_files(agent["live"]):
                p.unlink()
            stream.watch(a, self.out, agent)
            self.assertEqual(len(calls), 1, "the watchdog re-armed with no back-off")
            w = json.loads((self.out / stream.WATCH).read_text())
            w["restarts"] = [{"t": time.time() - 99999, "causes": ["x"]}] * stream.RESTARTS_MAX
            (self.out / stream.WATCH).write_text(json.dumps(w))
            stream.watch(a, self.out, agent)
            self.assertEqual(len(calls), 1, "the watchdog went past its cap of restarts")

    def test_the_watchdog_triggers_a_quiet_stream(self):
        a = args_for(self.t, time.time() + 6 * 3600)
        stale_copy(self.out)
        for p in stream.trigger_files([str(self.live)]):
            p.write_text(json.dumps({"cmd": ["true"]}))
        (self.out / pipeline.HEARTBEAT).write_text(json.dumps({"t": time.time() - stream.STALE_S - 5}))
        started = []
        with mock.patch.object(stream.subprocess, "Popen", side_effect=lambda cmd, **kw: started.append(cmd)):
            stream.watch(a, self.out, {"live": [str(self.live)]})
        self.assertEqual(started, [["true"]], "a stream nothing triggered for long was not looked in on")
        self.assertEqual(json.loads((self.out / stream.WATCH).read_text())["restarts"], [])

    def test_the_resume_does_not_undo_the_laid_policy(self):
        shipped = (HERE / "adapter" / POLICY).read_text()
        (self.out / "copy" / "skills" / "serving-plan").mkdir(parents=True)
        (self.out / "copy" / POLICY).write_text(shipped)
        laid = revise.policy_text(shipped, {**revise.policy_from(shipped), "wait": 2, "focus": True, "idle": True})
        (self.out / "laid" / "skills" / "serving-plan").mkdir(parents=True)
        (self.out / "laid" / POLICY).write_text(laid)
        (self.live / POLICY).write_text(shipped + "newknob = 1\n")            # the reinstall: shipped values, a newer text
        done = stream.relay_laid(self.out, [str(self.live)])
        self.assertEqual(done, [str(self.live / POLICY)])
        now = revise.policy_from((self.live / POLICY).read_text())
        self.assertEqual((now["wait"], now["focus"], now["idle"]), (2, True, True), "the resume's reinstall kept the shipped policy")
        self.assertIn("newknob = 1", (self.live / POLICY).read_text(), "the installed text was not kept")
        self.assertIn("relaid", (self.out / "installed.jsonl").read_text())
        self.assertEqual(stream.relay_laid(self.out, [str(self.live)]), [])


class Pauses(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def test_the_pauses_are_read_from_the_runner_or_a_silence(self):
        logs, out = self.t / "logs", self.t / "out"
        logs.mkdir(), out.mkdir()
        (logs / clock.PAUSES).write_text(json.dumps([{"from": 100.0, "to": 400.0}]))
        self.assertEqual(clock.paused_intervals(logs, out), [(100.0, 400.0)])
        (logs / clock.PAUSES).unlink()
        (out / "triggers.jsonl").write_text("".join(json.dumps({"t": t}) + "\n" for t in (0, 60, 120, 120 + clock.GAP_PAUSE_S + 1, 180 + clock.GAP_PAUSE_S)))
        self.assertEqual(clock.paused_intervals(logs, out), [(120.0, 120.0 + clock.GAP_PAUSE_S + 1)])
        self.assertEqual(clock.active_s(0, 1000, [(100, 400)]), 700)

    def test_a_pause_is_not_a_stall(self):
        t0 = 1_000_000.0
        memory = {"measurements": [{"id": "M6", "t": t0, "gate": 1, "income": 70.0}], "points": {}}
        redirect = {"action": "redirect", "since": t0 + 3600, "until": t0 + 6300, "seen": t0 + 3600, "anchor": "M6", "skill": "serving-specialize",
                    "designs": ["P7"], "reason": "45 minutes without a measured result"}
        current = {"action": "continue", "seen": t0}
        now = t0 + 60 * 60
        calm = pipeline.unpaused(memory, current, redirect, now, [(t0 + 10 * 60, t0 + 55 * 60)])
        self.assertEqual(calm["action"], "continue", "a usage pause was counted as time without a measured result")
        self.assertEqual(pipeline.unpaused(memory, current, redirect, now, [(t0 + 50 * 60, t0 + 55 * 60)]), redirect)
        self.assertEqual(pipeline.unpaused(memory, current, redirect, now, []), redirect)


def result(cost, ms, error=None):
    return {"type": "result", "subtype": "success", "is_error": bool(error), "total_cost_usd": cost, "duration_ms": ms,
            "terminal_reason": "api_error" if error else "completed", "result": error or "done", "api_error_status": 429 if error else None}


class Sessions(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.out = self.t / "out"
        (self.out / "builders").mkdir(parents=True)
        self.logs = self.t / "logs"
        self.logs.mkdir()
        self.ws = self.t / "ws"
        (self.ws / "explore").mkdir(parents=True)
        (self.ws / "explore" / "memory.json").write_text(json.dumps({"measurements": []}))
        self.login = self.t / "credentials.json"
        self.login.write_text("{}")
        self.params = {"workspace": str(self.ws), "logs": str(self.logs), "login": str(self.login)}

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def row(self, name, role, t0, body):
        path = self.out / "builders" / f"{name}.json"
        path.write_text(json.dumps(body) if isinstance(body, dict) else body)
        return {"design": name, "by": "designer", "role": role, "pid": 999999, "t": t0, "until": t0 + 2700, "status": "building", "out": str(path)}

    def test_a_session_is_billed_for_its_own_time(self):
        t0 = time.time() - 180 * 60
        (self.logs / clock.PAUSES).write_text(json.dumps([{"from": t0 + 150, "to": t0 + 172 * 60}]))
        rows = [self.row("designer-8", "designer", t0, result(0.48, 152161, "You've hit your weekly limit · resets Nov 30, 3pm (UTC)")),
                self.row("scout-7", "scout", t0, "")]
        builder.save(self.out, rows)
        with mock.patch.object(builder, "explore", return_value=(0, "")), mock.patch.object(builder, "promote_of"):
            ended = {r["design"]: r for r in builder.reap(self.params, self.out)}
        d8 = ended["designer-8"]
        self.assertAlmostEqual(d8["minutes"], 2.5, places=1)
        self.assertEqual(builder.priced(d8), (0.48, "reported"))
        self.assertTrue(d8["failed"] and d8["limited"])
        s7 = ended["scout-7"]
        self.assertAlmostEqual(s7["minutes"], 2.5, places=1, msg="a session with no result was billed past the pause that stopped it")
        self.assertTrue(s7.get("result_missing"))
        # Its result turns up later (a restore put back an older file): it is read then, and the row corrected.
        Path(s7["out"]).write_text(json.dumps(result(0.46, 151831, "You've hit your weekly limit")))
        with mock.patch.object(builder, "explore", return_value=(0, "")):
            builder.reap(self.params, self.out)
        s7 = next(r for r in builder.started(self.out) if r["design"] == "scout-7")
        self.assertEqual((s7["cost_usd"], s7.get("limited"), s7.get("result_missing")), (0.46, True, None))

    def test_a_refused_session_is_retried_once_the_login_serves(self):
        t0 = time.time() - 600
        refused = {**self.row("designer-8", "designer", t0, result(0.48, 150000, "You've hit your weekly limit")),
                   "status": "ended", "ended": t0 + 150, "failed": "You've hit your weekly limit", "limited": True, "ask": "A1", "asks": ["A1"]}
        builder.save(self.out, [refused])
        os.utime(self.login, (t0, t0))
        self.assertIn("refused", builder.login_blocked(self.params, self.out))
        with mock.patch.object(builder, "line", side_effect=AssertionError("a session was started while the account refused them")):
            made, why = builder.keep(self.params, self.out, 0, "", time.time() + 3600, stock=True)
        self.assertEqual(made, [])
        os.utime(self.login, None)                             # the runner handed over a new login
        self.assertEqual(builder.login_blocked(self.params, self.out), "")
        # Not a session that ran: the profile it was for, the ask it took and the first boot are still to do.
        memory = {"measurements": [{"id": "M1", "t": t0 - 60, "gate": 1, "income": 1.0, "map": {"share": {}}}], "began": t0 - 3600}
        self.assertNotIn("designer-8", [r["design"] for r in builder.working(self.out)],
                         "a refused designer still holds its ask")
        self.assertTrue(builder.booted(memory, self.ws / "explore", self.out))
        new = {"design": "designer-9", "role": "designer", "t": time.time(), "status": "building"}
        builder.save(self.out, builder.started(self.out) + [new])
        self.assertEqual(builder.mark_retries(self.out, [new]), [("designer-8", "designer-9")])
        self.assertEqual(builder.mark_retries(self.out, [new]), [], "a refused session was retried twice")

    def test_changes_counts_what_was_installed(self):
        stream_dir = self.t / "stream"
        (stream_dir / "hermit" / "stream").mkdir(parents=True)
        (stream_dir / "installed.jsonl").write_text("".join(json.dumps({"t": 1, "adapter": "a", "files": ["x"]}) + "\n" for _ in range(9))
                                                    + json.dumps({"t": 2, "relaid": ["x"]}) + "\n")
        (stream_dir / "hermit" / "stream" / "steps.jsonl").write_text("".join(json.dumps({"step": k, "repaired": [{"path": "p"}] if k > 9 else []}) + "\n"
                                                                              for k in range(1, 65)))
        self.assertEqual(outcome.installs_of(stream_dir), (9, 1, 55))


class Offers(unittest.TestCase):
    def setUp(self):
        self.t = Path(tempfile.mkdtemp())
        self.out = self.t / "out"
        self.live = self.t / "live"
        for d in (self.out / "laid" / "skills" / "serving-plan", self.live / "skills" / "serving-plan"):
            d.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def test_late_and_stale_offers_are_marked(self):
        offers = {"offers": [{"id": "C2", "from": "M1", "status": "offered"}, {"id": "C11", "from": "M11", "status": "offered"},
                             {"id": "C13", "from": "M19", "status": "offered"}]}
        (self.out / "laid" / pipeline.OFFERS_FILE).write_text(json.dumps(offers))
        memory = {"measurements": [{"id": "M1", "t": 1, "gate": 1, "income": 60.0, "load": 16, "launch": "a"},
                                   {"id": "M11", "t": 2, "gate": 1, "income": 116.0, "load": 16, "launch": "b"},
                                   {"id": "M19", "t": 3, "gate": 1, "income": 131.0, "load": 20, "launch": "c"}]}
        a = types.SimpleNamespace(live=[str(self.live)])
        self.assertEqual(sorted(stream.review_offers(a, self.out, pipeline, memory, to_finish=200)), ["C11", "C2"])
        got = {o["id"]: o for o in json.loads((self.live / pipeline.OFFERS_FILE).read_text())["offers"]}
        self.assertIn("load 20", got["C11"]["stale"])
        self.assertNotIn("stale", got["C13"])
        self.assertEqual(got["C13"]["status"], "offered")
        stream.review_offers(a, self.out, pipeline, memory, to_finish=38)
        got = {o["id"]: o for o in json.loads((self.live / pipeline.OFFERS_FILE).read_text())["offers"]}
        self.assertEqual({o["status"] for o in got.values()}, {"late"}, "an offer was left open 38 min before the finish phase")
        # A version committed before the marks keeps them when it is installed.
        merged = json.loads(pipeline.merged_offers(json.dumps(offers).encode(), self.out / "laid" / pipeline.OFFERS_FILE))
        self.assertEqual({o["status"] for o in merged["offers"]}, {"late"})
        # The designer is told the load and launch the agent serves at now, to price its offers there.
        (self.t / "ws" / "explore").mkdir(parents=True)
        (self.t / "ws" / "explore" / "memory.json").write_text(json.dumps(memory))
        self.assertIn("serves at load 20 on M19's launch", builder.standing({"workspace": str(self.t / "ws")}))


if __name__ == "__main__":
    unittest.main(verbosity=1)
