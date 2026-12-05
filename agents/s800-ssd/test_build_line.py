#!/usr/bin/env python3
"""Tests that `first-principles` steps update build-line policy knobs and `stream.keep_line` maintains active builders.

    python3 agents/s800-ssd/test_build_line.py

1. pipeline.harness_move frees build, rework, attempts and design when a builder could be started, and holds them with
   `--build false`, in a replay, or when the dollar bound has no room; it prices from the policy in force, not from
   `build = 0`, and the state it prices from counts the builders this process started.
2. stream.keep_line, for the first-principles method, fills the places the policy in force asks for on every trigger
   and right after a step (not only when a builder ended), and starts nothing with `--build false`.
"""
import json
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "hermit"))
sys.path.insert(0, str(HERE / "skills" / "serving-plan"))
import builder  # noqa: E402
import pipeline  # noqa: E402
import revise  # noqa: E402


def memory(now):
    run = lambda i, minute, income, kind="engine": {"id": f"M{i}", "t": now - 36000 + minute * 60, "kind": kind, "point": f"P{i}",  # noqa: E731
                                                     "income": income, "gate": 1, "seed": 1, "window_s": 900}
    return {"began": now - 36000, "deadline": now + 3600 * 2, "measurements": [run(1, 20, 20.0, "first"), run(2, 60, 24.0), run(3, 120, 24.2)],
            "points": {"P4": {"layer": "scheduler", "title": "an open design"}}, "builders": {}}


class HarnessMove(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.seen = []
        self.was = revise.choose_joint

        def fake(pri, state, policy, hours, n=None, seed=1, last=None, held=(), point_usd=None):
            self.seen.append({"held": tuple(held), "policy": dict(policy), "state": dict(state), "point_usd": point_usd})
            return None, []
        revise.choose_joint = fake

    def tearDown(self):
        revise.choose_joint = self.was
        self.tmp.cleanup()

    def look(self, **params):
        now = time.time()
        harness = {**revise.DEFAULT, "build": 1}
        (self.out / "priced.json").unlink(missing_ok=True)
        pipeline.harness_move({"out": str(self.out), **params}, memory(now), harness, now)
        return self.seen[-1]

    def test_the_line_is_free_only_where_a_builder_can_start(self):
        free = self.look(build=True, build_usd=60)
        self.assertFalse(set(pipeline.LINE) & set(free["held"]), free["held"])
        self.assertEqual(free["policy"]["build"], 1, "the step priced from build = 0, not from the policy in force")
        self.assertFalse(set(pipeline.LINE) & set(self.look(build=True, build_usd=0.0)["held"]), "no bound held the line")
        for params in ({"build": False, "build_usd": 60}, {"build": True, "build_usd": 60, "replay": True}):
            held = self.look(**params)["held"]
            self.assertTrue(set(pipeline.LINE) <= set(held), (params, held))
        self.assertIn("wait", self.look(build=True, build_usd=60, backend="codex")["held"])

    def test_the_state_counts_this_process_s_builders(self):
        (self.out / "builders.json").write_text(json.dumps([{"design": "P4", "by": "sglang-engineer", "status": "building", "t": time.time() - 600}]))
        st = self.look(build=True, build_usd=60)["state"]
        self.assertEqual(st["built_by_process"], 1, st)


class KeepLine(unittest.TestCase):
    def setUp(self):
        import stream
        self.stream = stream
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        (self.out / "copy").mkdir()
        (self.out / "copy" / revise.POLICY_FILE).parent.mkdir(parents=True, exist_ok=True)
        (self.out / "copy" / revise.POLICY_FILE).write_text(revise.policy_text("", {**revise.DEFAULT, "build": 2, "rework": True, "design": True}))
        explore = self.out / "explore"
        explore.mkdir()
        (explore / "memory.json").write_text(json.dumps(memory(time.time())))
        self.calls = []
        self.saved = {k: getattr(builder, k) for k in ("keep", "reap", "room")}
        builder.keep = lambda params, out, target, why, until, **kw: (self.calls.append({"target": target, **kw}) or ([], None))
        builder.reap = lambda params, out: []
        builder.room = lambda out, bound, each=None: 3

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(builder, k, v)
        self.tmp.cleanup()

    def args(self, **kw):
        base = dict(method="first-principles", workspace="/workspace", engine="", explore=str(self.out / "explore"), deadline=time.time() + 6 * 3600,
                    freeze_min=60, build="true", build_usd=60.0, replay="", script="", activity="", login="", learner_model="", model="m",
                    learner_effort="", effort="max", scout="false")
        return types.SimpleNamespace(**{**base, **kw})

    def test_first_principles_fills_the_line_on_every_trigger_and_after_a_step(self):
        self.stream.keep_line(self.args(), self.out, pipeline)
        self.stream.keep_line(self.args(), self.out, pipeline, after_step=True)
        self.assertEqual(len(self.calls), 2, self.calls)
        self.assertEqual(self.calls[0]["target"], 2)
        self.assertTrue(self.calls[0]["rework"] is not None and self.calls[0]["design"] is True)

    def test_two_loops_a_low_catalog_or_an_ask_asks_for_the_designer_with_no_builder_place(self):
        """The stream's own path (no stub of keep_line): with the policy keeping no builders, a profiled run and an empty
        catalog still call builder.keep, for the designer (`stock`), and an open ask is passed on."""
        import os
        (self.out / "copy" / revise.POLICY_FILE).write_text(revise.policy_text("", dict(revise.DEFAULT)))
        mem = memory(time.time())
        mem["measurements"][-1]["map"] = {"share": {"decode": 0.8}}
        mem["asks"] = [{"id": "A1", "status": "open", "text": "decode", "signal": "map.decode", "from": "M3"}]
        (self.out / "explore" / "memory.json").write_text(json.dumps(mem))
        was = os.environ.get("S800_DESIGN_SOURCE")
        os.environ["S800_DESIGN_SOURCE"] = "catalog"
        try:
            self.stream.keep_line(self.args(), self.out, pipeline)
        finally:
            os.environ.pop("S800_DESIGN_SOURCE") if was is None else os.environ.__setitem__("S800_DESIGN_SOURCE", was)
        self.assertEqual(len(self.calls), 1, "the stream did not ask for the designer (an exception in keep_line is swallowed: read its print)")
        self.assertEqual((self.calls[0]["target"], self.calls[0]["stock"], [a["id"] for a in self.calls[0]["asks"]]), (0, True, ["A1"]))

    def test_nothing_is_started_with_build_false_or_in_a_replay(self):
        self.stream.keep_line(self.args(build="false"), self.out, pipeline)
        self.stream.keep_line(self.args(replay="r"), self.out, pipeline)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
