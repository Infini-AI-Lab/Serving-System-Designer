#!/usr/bin/env python3
"""The engagement simulator and the revision it prices (hermit/engsim.py, hermit/revise.py). No GPU, no model.

    python3 agents/s800-ssd/test_revise.py
"""
import copy
import json
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hermit"))
import engsim  # noqa: E402
import revise  # noqa: E402


class Simulator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pri = engsim.priors()

    def test_the_priors_name_no_task_and_hold_no_grader_result(self):
        text = (HERE / "hermit" / "priors.json").read_text().lower()
        for word in ("qwen", "nemotron", "deepseek", "opus", "sonnet", "2026", "h200", "reward", "acceptance"):
            self.assertNotIn(word, text)

    def test_the_harness_as_it_was_reproduces_the_record(self):
        """The record: 2.55 windows an hour, about 0.46 first windows of a design an hour, 1.73x at the end (median of 14
        engagements, most of 4 to 11 hours), most of it by half time."""
        was = {"wait": 0, "screen": False}                  # the record's harness: no moved wait, no design screened first
        four, ten = engsim.expect(self.pri, was, 4, 1500), engsim.expect(self.pri, was, 10, 1500)
        self.assertAlmostEqual(four["windows"] / 4, 2.5, delta=0.2)
        self.assertTrue(0.3 < four["candidates"] / 4 < 0.65 and 0.3 < ten["candidates"] / 10 < 0.6, (four, ten))
        self.assertTrue(1.5 < four["speedup_end"] < 1.85 and 1.7 < ten["speedup_end"] < 2.1, (four, ten))
        self.assertLess(four["speedup_avg"], four["speedup_end"])
        self.assertTrue(ten["speedup_end"] / four["speedup_end"] < 1.15)         # the plateau: six more hours add little
        # the stall: in a day-long engagement the last new best comes in the first half, as in the record's long ones
        day = [engsim.simulate(self.pri, was, 24, random.Random(i))["last_best_at"] for i in range(400)]
        self.assertLess(sorted(day)[200], 0.45)

    def test_one_engagement_is_the_same_twice_and_a_policy_changes_it(self):
        a, b = (engsim.simulate(self.pri, {"build": 2}, 10, random.Random(7)) for _ in range(2))
        self.assertEqual(a, b)
        self.assertNotEqual(a, engsim.simulate(self.pri, {}, 10, random.Random(7)))

    def test_what_each_move_is_worth_from_the_start(self):
        build = engsim.worth(self.pri, {}, {"build": 2}, 4, 1500)
        race = engsim.worth(self.pri, {}, {"race": True}, 10, 1500)
        self.assertGreater(build["end"], 2 * build["end_se"])
        self.assertGreater(build["candidates"], 1)
        # a race helps most engagements a little and costs the strong ones a win: positive per engagement, lower in
        # expected income, which is what a move is priced on (engsim.worth)
        self.assertGreater(race["end_ratio"], 0)
        self.assertLess(race["end"], race["end_ratio"])
        # a wait that is moved is worth what the agent then builds: nothing when it builds nothing
        self.assertEqual(engsim.worth(self.pri, {}, {"wait": 2}, 10, 400, response=0.0)["end"], 0.0)
        self.assertGreater(engsim.worth(self.pri, {}, {"wait": 2}, 10, 1500, response=1.0)["candidates"], 0.5)

    def test_a_schedule_of_moves_is_in_force_from_its_minute(self):
        early = [engsim.simulate(self.pri, {}, 10, random.Random(i), schedule=[(20, {"build": 2})], marks=(600,))["builders_started"] for i in range(200)]
        late = [engsim.simulate(self.pri, {}, 10, random.Random(i), schedule=[(400, {"build": 2})], marks=(600,))["builders_started"] for i in range(200)]
        self.assertGreater(sum(early), sum(late))
        self.assertGreater(sum(late), 0)

    def test_this_engagements_own_runs_move_the_rates(self):
        run = lambda i, kind, point, income, minute: {"id": f"M{i}", "t": 1000.0 + minute * 60, "kind": kind, "point": point, "income": income, "gate": 1, "seed": 1, "window_s": 900}  # noqa: E731
        mem = {"began": 1000.0, "deadline": 1000.0 + 36000, "measurements": [run(1, "first", "P1", 20.0, 20), run(2, "engine", "P2", 26.0, 60), run(3, "engine", "P3", 25.0, 90),
                                                                                run(4, "engine", "P3", 25.5, 120), run(5, "engine", "P3", 24.0, 150)],
               "builders": {"P2": {"status": "delivered"}, "P3": {"status": "ended"}, "P4": {"status": "ended"}}}
        pri = revise.posterior(self.pri, mem)
        self.assertEqual(pri["seen"]["paid_by_order"], {"1": [1, 1], "2": [0, 1]})
        self.assertEqual(pri["seen"]["second_runs"], [0, 2])
        self.assertGreater(pri["live"]["1"], engsim.paid_share(self.pri["by_order"]["deciles"]["1"]))
        self.assertLess(pri["live"]["again"], engsim.paid_share(self.pri["again"]["deciles"]))
        self.assertLess(pri["builder"]["deliver"], self.pri["builder"]["deliver"])
        # second runs that never pay here make reworks worth less than the record says
        never = {**pri, "live": {**pri["live"], "again": 0.0}}
        state = {"t": 240.0, "best": 1.6, "stepped": True, "kept_engine": False, "queue": [], "designs": 0, "order": 4, "losers": 3, "working": []}
        self.assertLess(engsim.worth(never, {}, {"build": 2, "rework": True}, 10, 1200, state=state)["end"],
                        engsim.worth(self.pri, {}, {"build": 2, "rework": True}, 10, 1200, state=state)["end"])

    def test_the_state_and_the_build_line_are_read_from_the_record(self):
        run = lambda i, kind, point, income, minute: {"id": f"M{i}", "t": 1000.0 + minute * 60, "kind": kind, "point": point, "income": income, "gate": 1, "seed": 1, "window_s": 900}  # noqa: E731
        mem = {"began": 1000.0, "deadline": 1000.0 + 36000, "measurements": [run(1, "first", "P1", 20.0, 20), run(2, "config", "P1", 28.0, 40), run(3, "engine", "P2", 27.0, 80)],
               "points": {"P1": {"layer": "config"}, "P2": {"layer": "cache"}, "P3": {"layer": "kernel"}, "P4": {"layer": "scheduler"}, "P5": {"layer": "kernel"}},
               "builders": {"P3": {"t": 1000.0 + 50 * 60, "delivered": 1000.0 + 70 * 60, "status": "delivered"}, "P4": {"t": 1000.0 + 85 * 60, "status": "building"}}}
        line = revise.line_at(mem, 1000.0 + 90 * 60)
        self.assertEqual((line["waiting"], [x["id"] for x in line["unbuilt"]], [x["id"] for x in line["rework"]], [x["id"] for x in line["building"]]), (["P3"], ["P5"], ["P2"], ["P4"]))
        state, hours = revise.state_of(mem, line, (), 1000.0 + 90 * 60)
        self.assertEqual((state["t"], state["best"], state["stepped"], state["order"], state["designs"], state["losers"], len(state["queue"]), len(state["working"]), hours),
                         (90.0, 1.4, True, 1, 1, 1, 1, 1, 10.0))

    def test_a_move_is_taken_on_its_worth_and_not_taken_back_on_noise(self):
        state = {"t": 20.0, "best": 1.0, "stepped": False, "kept_engine": False, "queue": [], "designs": 6, "order": 0, "losers": 0, "working": []}
        move, ranked = revise.choose(self.pri, state, dict(revise.DEFAULT), 10, n=600)
        self.assertEqual((move["knob"], move["to"]), ("build", 1))
        self.assertGreater(move["end"], 2 * move["end_se"])
        self.assertEqual({r["knob"] for r in ranked}, {"race", "rework", "build", "wait", "design", "quick", "idle", "screen"} | ({"focus"} if engsim.priors().get("direction") else set()))
        # near the deadline nothing is worth moving, and the policy stays
        late = {**state, "t": 585.0, "best": 1.7, "stepped": True}
        self.assertIsNone(revise.choose(self.pri, late, dict(revise.DEFAULT), 10, n=300)[0])
        # going back where a knob came from needs four errors and a point and a half
        policy = {**revise.DEFAULT, "build": 1}
        mid = {"t": 200.0, "best": 1.6, "stepped": True, "kept_engine": False, "queue": [{"by": "builder", "at": 0.0}] * 3, "designs": 0, "order": 3, "losers": 0, "working": []}
        free, _ = revise.choose(self.pri, mid, policy, 10, n=600)
        held, _ = revise.choose(self.pri, mid, policy, 10, n=600, last={"build": 0})
        if free and free["knob"] == "build" and free["to"] == 0 and free["end"] < max(revise.BACK_END, revise.BACK_SE * free["end_se"]):
            self.assertFalse(held and held["knob"] == "build" and held["to"] == 0)
        self.assertIn("builder", revise.said("build", 2, 1))

    def test_the_dollar_bound_holds_for_builders_still_working_and_a_move_is_priced_with_what_it_allows(self):
        import tempfile
        import builder
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(builder.room(d, 0), builder.UNBOUNDED)          # no bound
            self.assertEqual(builder.room(d, 60.0), 2)                         # none has ended: each counts at its own cap
            builder.save(d, [{"design": "P1", "status": "building"}, {"design": "P2", "status": "building"}])
            self.assertEqual(builder.room(d, 60.0), 0)                         # two working may cost 50: a third could pass the bound
            builder.save(d, [{"design": "P1", "status": "delivered", "cost_usd": 8.0}, {"design": "P2", "status": "building"}])
            self.assertEqual(builder.room(d, 60.0), 5)                         # one ended at 8: the working one and the next count at 8
            builder.save(d, [{"design": f"P{k}", "status": "ended", "cost_usd": 20.0} for k in range(3)])
            self.assertEqual(builder.room(d, 60.0), 0)
        # with no builder left to start, more builders are worth nothing, and the process does not ask for them
        state = {"t": 200.0, "best": 1.6, "stepped": True, "kept_engine": True, "queue": [], "designs": 4, "order": 2, "losers": 1, "built_by_process": 3, "working": []}
        bound = {**revise.DEFAULT, "build": 1, "budget": 3}
        move, ranked = revise.choose(self.pri, state, bound, 10, n=400)
        up = next(r for r in ranked if (r["knob"], r["to"]) == ("build", 2))
        self.assertEqual((up["end"], up["builders"]), (0.0, 0.0))
        self.assertFalse(move and move["knob"] == "build" and move["to"] == 2)
        free = next(r for r in revise.choose(self.pri, state, {**revise.DEFAULT, "build": 1}, 10, n=400)[1] if (r["knob"], r["to"]) == ("build", 2))
        self.assertGreater(free["builders"], 0.5)

    def test_a_look_with_nothing_to_revise_is_not_a_step_and_starts_no_cooldown(self):
        """The process prices every move at every benchmark. A look that finds a move makes it, and that is a
        step: the next one comes a cooldown later at the earliest. A look that finds none changes nothing and starts
        no cooldown, so the benchmark after it is priced too. Otherwise an empty look would use the cooldown, and about
        half of an engagement's steps would change nothing."""
        now, was = revise.Controller(self.pri, 12, n=150), revise.Controller(self.pri, 12, n=150, idle=True)
        engsim.simulate(self.pri, {}, 12, random.Random(7), None, 0.5, controller=now)
        engsim.simulate(self.pri, {}, 12, random.Random(7), None, 0.5, controller=was)
        self.assertGreater(now.looks, was.looks + 3, (now.looks, was.looks))
        self.assertGreaterEqual(len(now.made), 3, now.made)
        self.assertLess(len(was.made), was.looks, "the played engagement had no look without a move: the test shows nothing")
        at = [m[0] for m in now.made]
        self.assertTrue(all(b - a >= 29 for a, b in zip(at, at[1:])), f"two steps were less than a cooldown apart: {at}")

    def test_a_spending_knob_is_moved_back_when_this_engagement_no_longer_prices_it(self):
        # Where nothing a builder brings pays (this engagement's own runs say so), a builder fewer is a move, though it gains
        # nothing; where the record's rates hold, the same state asks for a builder more.
        state = {"t": 300.0, "best": 1.6, "stepped": True, "kept_engine": True, "queue": [], "designs": 3, "order": 3, "losers": 2, "built_by_process": 4, "working": []}
        policy = {**revise.DEFAULT, "build": 2, "rework": True}
        last = {"build": 1, "rework": False}
        dead = copy.deepcopy(self.pri)
        dead["live"] = {"again": 0.0, "1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0}
        other = ("focus", "quick", "idle", "late", "race", "wait", "screen")          # knobs that spend no builder: priced near zero here, they are not the question
        move, _ = revise.choose(dead, state, policy, 10, n=600, last=last, held=other)
        self.assertTrue(move and move.get("saving") and move["builders"] <= -1 and (move["knob"], move["to"]) == ("build", 1), move)
        self.assertIsNone(revise.choose(dead, state, policy, 10, n=600, last=last, save=False, held=other)[0])
        paying, ranked = revise.choose(self.pri, state, policy, 10, n=600, last=last)
        self.assertFalse(paying and paying.get("saving"), "where the record's rates hold, a builder was taken away")
        self.assertGreater(next(r for r in ranked if (r["knob"], r["to"]) == ("build", 3))["end"], 0)
        self.assertIn("raced", revise.said("race", True, False))


if __name__ == "__main__":
    unittest.main(verbosity=1)
