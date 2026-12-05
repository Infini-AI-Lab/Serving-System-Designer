#!/usr/bin/env python3
"""The harness's policy is a file of S800's adapter, and the harness the agent works under follows it. No GPU, no model.

    python3 agents/s800-old/test_policy_adapter.py

What a self-improving step changes is the adapter (agents/s800-old/adapter), the policy's knobs included
(skills/serving-plan/policy.toml). That is only worth anything if the file in the adapter is the one the agent's
harness runs by. So this installs S800 with its real installer (agents/_lib/cli/install_method.py) into a scratch
home, makes the stream's copy of the adapter from that install as an engagement does, moves knobs in the copy, and
asks the INSTALLED tools what they now do:

  explore   `explore policy --json` from the install root (the command the hook and `sweep` call)
  the hook  hooks.py's wait_moved, calling that installed `explore` on PATH: which long waits it moves
  sweep     its policy_races(): whether a window is raced when nobody asked
  the line  what the self-improving process reads to keep builders working (revise.policy_of)

and that a value no knob may have never reaches them, and that with the stream off nothing of it is installed.
"""
import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LIB = HERE.parent / "_lib" / "cli"
sys.path.insert(0, str(HERE / "hermit"))
sys.path.insert(0, str(LIB))
import evidence  # noqa: E402
import make_copy  # noqa: E402
import revise  # noqa: E402

SHIPPED = {"race": False, "build": 0, "wait": 1, "rework": False, "attempts": 1, "design": False}
WAIT = {"command": "wait-for file /workspace/runs/sweep-1.done --max 1500 2>&1 | tail -1"}


def load(path, name):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


class Installed(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="s800-policy-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.saved = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self.saved)))
        (self.tmp / "w" / "explore").mkdir(parents=True)
        (self.tmp / "logs").mkdir()
        (self.tmp / "bin").mkdir()

    def install(self, stream_on):
        """S800 as run.sh installs it for Claude Code, into this test's own home."""
        import cli as C
        import install_method
        os.environ.update({"HOME": str(self.tmp / "home"), "AGENT_LOGS": str(self.tmp / "logs"), "S800_ADAPTER": "1" if stream_on else "0",
                           "KDA_SKILLS_DIR": str(self.tmp / "none")})
        spec = C.resolve("claude-code", {}, dict(os.environ), HERE)
        install_method.install(HERE, spec, {})
        root = Path(spec["roots"][0]["path"])
        # The agent's commands, as the image links them: `explore` on PATH is the installed file.
        link = self.tmp / "bin" / "explore"
        link.unlink(missing_ok=True)
        link.symlink_to(root / "skills" / "serving-plan" / "explore")
        os.environ.update({"PATH": f"{self.tmp / 'bin'}:{os.environ['PATH']}", "TASK_WORKDIR": str(self.tmp / "w"), "SE_SCRATCH": str(self.tmp / "w"),
                           "TASK_DEADLINE": str(int(time.time()) + 7200), "EXPLORE_QUIET": "1"})
        return root

    def engagement(self):
        """An engagement with one open design above config that nobody builds: the build line has room."""
        began = time.time() - 3600
        run = {"id": "M1", "t": began + 1800, "t_start": began + 600, "t_end": began + 1800, "kind": "first", "income": 20.0, "gate": 1, "seed": 1, "window_s": 1200,
               "load": 4, "engine": "stock", "serve": "s1", "point": "P2", "layer": "config"}
        (self.tmp / "w" / "explore" / "memory.json").write_text(json.dumps({
            "began": began, "deadline": began + 43200, "stock_engine": "stock", "measurements": [run],
            "points": {"P2": {"title": "a configuration", "layer": "config", "status": "completed", "attempts": [1]},
                       "P5": {"title": "a kernel design", "layer": "kernel", "status": "open", "attempts": []}}, "records": [], "reviews": []}))
        (self.tmp / "w" / "explore" / "journal.jsonl").write_text("")

    def asked(self):
        """The policy as the agent's own command gives it: what the hook and `sweep` are told."""
        r = subprocess.run(["explore", "policy", "--json"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-400:])
        return json.loads(next(x for x in r.stdout.splitlines() if x.startswith("{")))

    def hook(self):
        h = load(HERE / "hooks.py", f"hooks_policy_{time.time_ns()}")
        h._CLI.append((None, {"name": "claude-code"}))
        return h

    def test_the_adapters_policy_is_installed_beside_the_tools_and_is_what_they_do(self):
        root = self.install(True)
        self.engagement()
        installed = root / "skills" / "serving-plan" / "policy.toml"
        self.assertEqual(installed.read_text(), (HERE / "adapter" / revise.POLICY_FILE).read_text(), "the installed policy is not the adapter's file")
        self.assertEqual(self.asked(), SHIPPED)
        self.assertEqual(revise.policy_from(installed.read_text()), SHIPPED)
        line = json.loads(subprocess.run(["explore", "line", "--json"], capture_output=True, text=True).stdout)
        self.assertTrue(line["slots_free"] and [x["id"] for x in line["unbuilt"]] == ["P5"], line)

        # The stream's copy of the adapter is made from this install, as in an engagement, and holds the policy with its ranges.
        out = self.tmp / "run"
        _, copy, files = make_copy.build(root, out, None, None)
        self.assertIn(revise.POLICY_FILE, files)
        base = json.loads((out / "root" / ".hermit" / "baseline.json").read_text())
        self.assertEqual({k: tuple(v) for k, v in base["policy"].items()}, revise.RANGES, "the check's ranges are not the knobs' ranges")
        check = load(out / "copy" / ".hermit" / "check.py", "policy_check").check
        self.assertEqual(check(str(copy)), [], "the adapter as installed does not pass its own check")

        # S800 as it ships: the first long wait of a traffic run is moved to the background, a second one is not, and no window is raced.
        h, sweep = self.hook(), load(root / "skills" / "serving-measurement" / "sweep", "sweep_installed")
        st = {}
        self.assertIsNotNone(h.wait_moved(st, "Bash", WAIT))
        self.assertIsNone(h.wait_moved(st, "Bash", WAIT))
        self.assertFalse(sweep.policy_races())

        # A step moves a knob in the learner's working version of the copy (Hermit's tree in an engagement); the version is
        # laid over the install the way the pipeline does it.
        try:
            import pipeline                    # needs Hermit (as test_hermit_stream.sh: S800_HERMIT_PATH on PYTHONPATH, or its venv)
        except ImportError:
            pipeline = None
        copy = Path(shutil.copytree(copy, self.tmp / "version"))
        moved = {**SHIPPED, "wait": 2}
        revise.write_policy(copy, moved)
        self.assertEqual(check(str(copy)), [], "a move inside a knob's range was refused by the adapter's check")
        if pipeline:
            self.assertIn(str(installed), pipeline.install(copy, [str(root)], out))
        else:
            evidence.lay([str(root)], out, revise.POLICY_FILE, (copy / revise.POLICY_FILE).read_text())
        self.assertEqual(self.asked(), moved)
        st["wait_moved"]["t"] = time.time() - 300
        self.assertIsNotNone(h.wait_moved(st, "Bash", WAIT), "with wait = 2 in the adapter, the same run's second wait was left in the foreground")

        # ... and at once, the way a step lays its own move (evidence.lay): every tool follows the next version too.
        moved = {**moved, "wait": 0, "race": True, "build": 2, "rework": True, "attempts": 2, "design": True}
        revise.write_policy(copy, moved)
        self.assertEqual(check(str(copy)), [])
        evidence.lay([str(root)], out, revise.POLICY_FILE, (copy / revise.POLICY_FILE).read_text())
        self.assertEqual(self.asked(), moved)
        st["wait_moved"]["t"] = time.time() - 300
        self.assertIsNone(h.wait_moved(st, "Bash", WAIT), "with wait = 0 in the adapter a wait was still moved")
        self.assertIsNone(h.wait_moved({}, "Bash", WAIT))
        self.assertTrue(sweep.policy_races(), "with race = true in the adapter, `sweep` does not race a window by default")
        # what the self-improving process keeps builders working by: the version in force, not the one the engagement began with
        self.assertEqual(revise.policy_of(out / "laid", out / "copy"), moved)
        if pipeline:
            self.assertEqual(pipeline.install(copy, [str(root)], out), [], "a version already laid over was laid again")
        shown = subprocess.run(["explore", "policy"], capture_output=True, text=True).stdout
        self.assertIn("2 builder", shown)

    def test_a_value_no_knob_may_have_is_refused_and_never_reaches_the_harness(self):
        root = self.install(True)
        self.engagement()
        out = self.tmp / "run"
        _, copy, _ = make_copy.build(root, out, None, None)
        check = load(out / "copy" / ".hermit" / "check.py", "policy_check_2").check
        path = copy / revise.POLICY_FILE
        good = path.read_text()
        for bad, why in ((good.replace("build = 0", "build = 7"), "from 0 to 3"), (good.replace("race = false", "race = 1"), "not true or false"),
                         (good.replace("wait = 1", "wait = true"), "from 0 to 2"), (good + "speed = 9\n", "not a knob"),
                         ("\n".join(x for x in good.splitlines() if not x.startswith("design")) + "\n", "was removed"), ("race = [\n", "does not parse")):
            path.write_text(bad)
            said = [i["problem"] for i in check(str(copy)) if i["path"] == revise.POLICY_FILE]
            self.assertTrue(said and why in said[0], (why, said))
        # Even laid over by mistake, such a file moves no tool outside a knob's range: the design manager clamps it.
        evidence.lay([str(root)], None, revise.POLICY_FILE, "race = 1\nbuild = 7\nwait = true\nattempts = 0\ndesign = \"yes\"\n")
        self.assertEqual(self.asked(), {**SHIPPED, "build": 3})
        evidence.lay([str(root)], None, revise.POLICY_FILE, "this is not toml [")
        self.assertEqual(self.asked(), SHIPPED)

    def test_with_the_stream_off_no_policy_is_installed_and_the_harness_is_s800s_own(self):
        root = self.install(False)
        self.engagement()
        self.assertFalse((root / "skills" / "serving-plan" / "policy.toml").exists())
        self.assertFalse((root / "skills" / "serving-plan" / "tunables.toml").exists())
        self.assertEqual(self.asked(), SHIPPED)
        h, st = self.hook(), {}
        self.assertIsNotNone(h.wait_moved(st, "Bash", WAIT))
        self.assertIsNone(h.wait_moved(st, "Bash", WAIT))

    def test_one_knob_a_move_and_every_move_stays_in_range(self):
        explore = load(HERE / "skills" / "serving-plan" / "explore", "explore_knobs")
        self.assertEqual({k: (lo, hi) for k, (_, lo, hi) in explore.POLICY_KNOBS.items()}, revise.RANGES)
        self.assertEqual(explore.POLICY, revise.DEFAULT)
        shipped = (HERE / "adapter" / revise.POLICY_FILE).read_text()
        self.assertEqual(revise.policy_from(shipped), revise.DEFAULT)
        arm = next((d for d in (HERE.parent / "s800-rrsi", HERE.parent / "archive" / "s800-rrsi") if d.is_dir()), None)
        if arm is not None:   # the s800-rrsi arm, when present, must ship the same policy file
            self.assertEqual((arm / "adapter" / revise.POLICY_FILE).read_text(), shipped, "s800-rrsi's own copy of the adapter has another policy file")
        seen, todo = set(), [dict(revise.DEFAULT)]
        while todo:
            pol = todo.pop()
            key = tuple(sorted(pol.items()))
            if key in seen:
                continue
            seen.add(key)
            for knob, value in revise.moves(pol):
                low, high = revise.RANGES[knob]
                self.assertTrue(isinstance(value, bool) if isinstance(low, bool) else low <= value <= high, (knob, value))
                new = {**pol, knob: value}
                text = revise.policy_text(shipped, new)
                self.assertEqual(revise.policy_from(text), new)
                self.assertEqual(explore.policy_from(text), new)
                changed = [(a, b) for a, b in zip(revise.policy_text(shipped, pol).splitlines(), text.splitlines()) if a != b]
                self.assertEqual(len(changed), 1, "a move changed more than its knob's line")
                todo.append(new)
        self.assertGreater(len(seen), 100)


if __name__ == "__main__":
    unittest.main(verbosity=1)
