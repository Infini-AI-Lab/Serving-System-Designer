#!/usr/bin/env python3
"""The two loops: the inner loop chooses designs from the design manager's catalog and builds them; the
outer loop's designer offers them, and Hermit commits the offers into the adapter.

    PYTHONPATH=$HERMIT_PATH $HERMIT_PYTHON agents/s800-ssd/test_two_loops.py

1. explore, for the main agent (S800_DESIGN_SOURCE=catalog): a design above config it makes up is refused, a config
   design is not; `explore ask` files an ask; `explore offer` is refused. For the outer designer (S800_BUILDER and
   EXPLORE_BY=designer): `explore offer` stages a C<k>.
2. Once offers.json holds it: `explore catalog --signal` lists the offer and the skills' techniques against the signal;
   `explore take C<k>` makes the design, carries the offer's fields and prints its quick check; a second take is refused;
   a technique is taken only with a gain and a basis; the ask an offer answers is no longer open.
3. The adapter's check accepts a well-formed offers.json and refuses a malformed offer.
4. pipeline.offers_staged gives the offers the adapter in force does not hold; the first-principles evolver commits them
   into offers.json, tells the agent, and refuses offers that drop one already made.
5. builder.keep starts the designer for an open ask (with no builder place asked for), not twice while it works on
   it, again once it ended with the ask unanswered, beside a designer refilling a low catalog, for a stall with no offer
   left, and for a low catalog however many designers offered nothing; builder.stalled reads a plateau.
6. In the catalog mode the agent never adds a design of its own: with no offer it asks the outer loop, and the harness
   keeps the outer loop working. Not with the catalog empty, not with an ask long unanswered, not with no outer loop
   running; its ask is filed. `advise` lets its design in with the
   catalog shown; `any` as before.
"""
import importlib.util
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_hooks():
    """hooks.py as a module of its own."""
    spec = importlib.util.spec_from_file_location(f"hooks_{time.time_ns()}", HERE / "hooks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
sys.path.insert(0, str(HERE / "hermit"))
sys.path.insert(0, str(HERE / "skills" / "serving-plan"))
import builder  # noqa: E402
import pipeline  # noqa: E402

PY = sys.executable


def install(root):
    """An install root as the agent has it: the harness's skills with the adapter's pages over them."""
    skills = Path(root) / "skills"
    shutil.copytree(HERE / "skills", skills, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(HERE / "adapter" / "skills", skills, dirs_exist_ok=True)
    return skills


class TwoLoops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.skills = install(root / "inst")
        cls.explore = cls.skills / "serving-plan" / "explore"
        cls.work, cls.scratch = root / "work", root / "scratch"
        cls.work.mkdir(), cls.scratch.mkdir()
        (root / "brief.md").write_text("# Engagement brief: serve Qwen3.8-27B-FP8 on x\n")
        cls.env = {**os.environ, "TASK_WORKDIR": str(cls.work), "SE_SCRATCH": str(cls.scratch), "TASK_INSTRUCTION": str(root / "brief.md"),
                   "TASK_DEADLINE": "0", "TECHNIQUES_ROOT": str(cls.skills), "S800_DESIGN_SOURCE": "catalog"}
        for k in ("S800_BUILDER", "EXPLORE_BY"):
            cls.env.pop(k, None)
        # an outer loop follows this engagement (its trigger and its state beside explore), as run.sh arms it
        (cls.skills / "serving-plan" / "stream-trigger.json").write_text(json.dumps({"cmd": ["true"], "log": str(root / "trigger.log")}))
        cls.state = cls.skills / "serving-plan" / "stream.json"
        cls.state.write_text(json.dumps({"mode": "trigger", "open": True, "until": time.time() + 3600}))
        cls.ex("init")
        mem = json.loads((cls.work / "explore" / "memory.json").read_text())
        mem["measurements"].append({"id": "M1", "t": time.time(), "kind": "first", "point": "P1", "income": 20.0, "gate": 1, "seed": 1,
                                    "window_s": 900, "load": "c=4"})
        (cls.work / "explore" / "memory.json").write_text(json.dumps(mem))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def ex(cls, *argv, outer=False, check=True, **extra):
        env = {**cls.env, **extra}
        if outer:
            env.update({"S800_BUILDER": "designer-1", "EXPLORE_BY": "designer"})
        r = subprocess.run([PY, str(cls.explore), *argv], env=env, capture_output=True, text=True, timeout=120)
        if check and r.returncode != 0:
            raise AssertionError(f"explore {' '.join(argv)} exited {r.returncode}: {r.stdout[-600:]} {r.stderr[-600:]}")
        return r

    def memory(self):
        return json.loads((self.work / "explore" / "memory.json").read_text())

    def commit(self):
        """What Hermit does with the staged offers: append them to offers.json where the agent reads it."""
        path = self.skills / "serving-plan" / "offers.json"
        data = json.loads(path.read_text())
        have = {o["id"] for o in data["offers"]}
        data["offers"] += [{**o, "status": "offered"} for o in self.memory().get("offers") or [] if o["id"] not in have]
        path.write_text(json.dumps(data, indent=1))

    @contextlib.contextmanager
    def an_open_offer(self, oid="C9", title="Fused gate and norm on the decode path"):
        """An installed offer the main agent can take, for the time of a block (offers.json as Hermit commits it)."""
        path = self.skills / "serving-plan" / "offers.json"
        saved = path.read_text()
        data = json.loads(saved)
        data["offers"] = data["offers"] + [{"id": oid, "title": title, "field": "kernel", "signal": "map.decode", "loss": "map.decode",
                                            "from": "M1", "gain": [3, 8], "basis": "M1: decode 80%", "sources": ["https://example.org/x"],
                                            "route": "single", "metric": "decode ms/token", "target": ">=3", "mechanism": "one kernel",
                                            "next": "fuse on one lane", "status": "offered"}]
        path.write_text(json.dumps(data, indent=1))
        try:
            yield oid
        finally:
            path.write_text(saved)

    OFFER = ("offer", "Split-KV decode at the served batch", "--field", "kernel", "--signal", "map.decode", "--from", "M1", "--share", "0.8",
             "--basis", "M1: decode 80% of request time, attention 40% of the step", "--source", "https://pytorch.org/blog/flash-decoding/",
             "--source", "Split-KV decode attention and its split count", "--gain", "4-12", "--route", "single", "--metric", "decode ms/token",
             "--target", ">=5", "--mechanism", "more CTAs fill the SMs at small batch", "--next", "num_splits by batch on one lane", "--by", "designer")

    def test_1_the_inner_loop_does_not_create_designs(self):
        # while the catalog holds an offer to choose from (with none as well: test_4)
        with self.an_open_offer():
            r = self.ex("add", "my own scheduler idea", "--layer", "scheduler", "--gain", "5-10", "--basis", "b", "--next", "n", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the outer loop designs and you choose", r.stdout + r.stderr)
        self.ex("add", "c=8", "--layer", "config", "--gain", "1-3", "--basis", "b", "--next", "n")
        r = self.ex(*self.OFFER, check=False)
        self.assertNotEqual(r.returncode, 0, "the main agent offered a design")
        r = self.ex(*self.OFFER, "--answers", "A1", outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "an offer answered an ask that does not exist")

    def test_1b_an_offer_brings_research_from_outside_the_engagement(self):
        # The outer loop researches the field; the main agent does not. An offer resting only on the
        # engine's own lines, the agent's records or a technique's name is refused; a URL, a PR or a related project's code passes.
        inside = ["/ref/sglang/python/sglang/srt/layers/attention/flashinfer_backend.py:400"
                  if x == "https://pytorch.org/blog/flash-decoding/" else x for x in self.OFFER]
        r = self.ex(*inside, outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "an offer with no source from outside the engagement was staged")
        self.assertIn("field's research", r.stdout + r.stderr)
        for source in ("sgl-project/sglang#12345", "PR 42388", "deepinfer:deepinfer/attention/split_kv.py:88"):
            self.assertTrue(self.x_external(source), source)
        for source in ("/ref/sglang/python/sglang/srt/models/qwen3_5.py:1141", "/workspace/research/pr.diff", "F31",
                       "Split-KV decode attention and its split count"):
            self.assertFalse(self.x_external(source), source)

    def x_external(self, source):
        probe = ("import importlib.machinery, importlib.util, sys\n"
                 "loader = importlib.machinery.SourceFileLoader('explore_t', sys.argv[1])\n"
                 "x = importlib.util.module_from_spec(importlib.util.spec_from_loader('explore_t', loader)); loader.exec_module(x)\n"
                 "print(x.external_source(sys.argv[2]))")
        r = subprocess.run([sys.executable, "-c", probe, str(self.explore), source], capture_output=True, text=True, timeout=60)
        return r.stdout.strip() == "True"

    def test_2_ask_offer_take(self):
        self.ex("ask", "decode is 80% of request time", "--from", "M1", "--signal", "map.decode")
        self.assertEqual([a["id"] for a in self.memory()["asks"]], ["A1"])
        out = self.ex(*self.OFFER, "--answers", "A1", outer=True).stdout
        self.assertIn("C1 staged", out)
        listing = self.ex("catalog", "--signal", "map.decode").stdout
        self.assertNotIn("C1 [kernel", listing, "an offer reached the agent before Hermit committed it")
        self.assertIn("A1", listing)
        self.commit()
        listing = self.ex("catalog", "--signal", "map.decode").stdout
        self.assertIn("C1 [kernel, serving-kernels] Split-KV decode at the served batch", listing)
        self.assertIn("The skills' technique cards for map.decode, a reference", listing)
        self.assertNotIn("Open asks", listing, "the ask C1 answers is still listed as open")
        out = self.ex("take", "C1").stdout
        self.assertIn("explore verify P", out)
        self.assertIn("--route single", out)
        self.assertIn("serving-kernels", out)
        mem = self.memory()
        pid = mem["offers_taken"]["C1"]
        p = mem["points"][pid]
        self.assertEqual((p["layer"], p.get("from_catalog"), p.get("catalog")), ("kernel", "offer", "C1"))
        self.assertIn("flash-decoding", p["basis"])
        r = self.ex("take", "C1", check=False)
        self.assertNotEqual(r.returncode, 0)
        name = "Split-KV decode attention and its split count"
        r = self.ex("take", name, check=False)
        self.assertNotEqual(r.returncode, 0, "a technique was taken without a gain or a basis")
        with self.an_open_offer():
            r = self.ex("take", name, "--gain", "3-8", "--basis", "M1: decode attention 40% of the step", check=False)
        self.assertNotEqual(r.returncode, 0, "the main agent made a technique a design while the outer loop designs")
        self.assertIn("the outer loop designs and you choose", r.stdout + r.stderr)
        self.assertFalse(any(q.get("from_catalog") == "technique" for q in self.memory()["points"].values()))

    def test_4_with_no_offer_the_agent_asks_and_never_designs_its_own(self):
        # neither an empty catalog, an ask long unanswered nor a missing outer loop lets the agent's own design in
        idea = ("add", "a design of my own", "--layer", "cache", "--gain", "2-5", "--basis", "M1: thrash 10%", "--next", "n")
        r = self.ex(*idea, check=False)
        self.assertNotEqual(r.returncode, 0, "the agent's own design went in with the catalog empty")
        self.assertIn("explore ask", r.stdout + r.stderr)
        self.assertIn("keeps a designer on every open ask", r.stdout + r.stderr)
        r = self.ex("take", "Split-KV decode attention and its split count", "--gain", "3-8", "--basis", "M1: decode 40%", check=False)
        self.assertNotEqual(r.returncode, 0, "a technique was made a design with the catalog empty")
        out = self.ex("ask", "warm wait is 30% of request time", "--from", "M1", "--signal", "map.warm_wait").stdout
        self.assertIn("a designer stays on it until an offer answers it", out)
        aid = [a for a in self.memory()["asks"] if a["status"] == "open"][-1]["id"]
        old = time.time() - 7200
        path = self.work / "explore" / "memory.json"
        mem = json.loads(path.read_text())
        next(a for a in mem["asks"] if a["id"] == aid)["t"] = old
        path.write_text(json.dumps(mem))
        r = self.ex(*idea, check=False)
        self.assertNotEqual(r.returncode, 0, "an ask unanswered for two hours let the agent's own design in")
        saved = self.state.read_text()
        try:
            self.state.write_text(json.dumps({"mode": "trigger", "open": False, "until": time.time() + 3600}))
            r = self.ex(*idea, check=False)
            self.assertNotEqual(r.returncode, 0, "with the outer loop down the agent's own design went in")
            out = self.ex("ask", "decode is 60%", "--from", "M1", "--signal", "map.decode").stdout
            self.assertIn("asked", out, "with the outer loop down the ask was not filed")
        finally:
            self.state.write_text(saved)
        self.assertFalse([q for q in self.memory()["points"].values() if q.get("from_catalog") == "own"])
        for a in [a for a in self.memory()["asks"] if a["status"] == "open"]:
            self.ex("ask", "--close", a["id"], "--why", "the test's own")

    def test_5b_taking_an_offer_asks_for_no_finding_of_the_agent_s_own(self):
        # taking an offer needs no skill finding of the agent's own: the sources the offer filed are its basis
        with self.an_open_offer(oid="C8", title="Paged prefix attention at depth on the warm path"):
            out = self.ex("take", "C8", AGENT_CONFIG=json.dumps({"profiled_workflow": True})).stdout
        self.assertIn("explore verify P", out)
        r = self.ex("add", "own design without a finding", "--layer", "engine", "--gain", "3-6", "--basis", "M1: x", "--next", "n",
                    AGENT_CONFIG=json.dumps({"profiled_workflow": True}), S800_DESIGN_SOURCE="advise", check=False)
        self.assertIn("cite a sourced finding", r.stdout + r.stderr, "the agent's own design still rests on a finding")

    def test_4b_an_ask_the_agent_s_own_design_settles_is_closed_and_starts_no_designer(self):
        # an ask the agent's own design answers is closed, so no second designer starts for it
        # (an own design is the advise mode's)
        self.ex("ask", "verify scratch is half the pool", "--from", "M1", "--signal", "map.decode")
        aid = [a for a in self.memory()["asks"] if a["status"] == "open"][-1]["id"]
        out = self.ex("add", "a fix for the verify scratch", "--layer", "speculative", "--gain", "5-20", "--basis", "M1: scratch 50%",
                      "--next", "n", S800_DESIGN_SOURCE="advise").stdout
        self.assertIn("Open asks: ", out, "an own design with an open ask does not say how to close it")
        self.assertIn(f"{aid} verify scratch", out)
        pid = [k for k, q in self.memory()["points"].items() if q["title"] == "a fix for the verify scratch"][0]
        self.assertIn(f"{aid} answered by {pid}", self.ex("ask", "--close", aid, "--by", pid).stdout)
        self.assertNotIn(aid, [a["id"] for a in self.memory()["asks"] if a["status"] == "open"])
        self.ex("ask", "another loss", "--from", "M1", "--signal", "map.decode")
        bid = [a for a in self.memory()["asks"] if a["status"] == "open"][-1]["id"]
        self.ex("add", "settles the other", "--layer", "scheduler", "--gain", "3-6", "--basis", "M1: queue 20%", "--next", "n", "--answers", bid,
                S800_DESIGN_SOURCE="advise")
        ask = next(a for a in self.memory()["asks"] if a["id"] == bid)
        self.assertEqual(ask["status"], "answered")
        r = self.ex("ask", "--close", bid, "--why", "x", check=False)
        self.assertNotEqual(r.returncode, 0, "a closed ask was closed again")
        for a in [a for a in self.memory()["asks"] if a["status"] == "open"]:
            self.ex("ask", "--close", a["id"], "--why", "the test's own")

    def test_5_advise_accepts_the_agent_s_design_and_shows_the_catalog(self):
        out = self.ex("add", "an advised design", "--layer", "engine", "--gain", "6-12", "--basis", "b", "--next", "n",
                      S800_DESIGN_SOURCE="advise").stdout
        self.assertIn("Your own design", out)
        self.assertIn("catalog", out)
        r = self.ex(*self.OFFER, S800_DESIGN_SOURCE="advise", check=False)
        self.assertNotEqual(r.returncode, 0, "the main agent offered a design in the advise mode")
        r = self.ex("add", "anything", "--layer", "engine", "--gain", "6-12", "--basis", "b", "--next", "n", S800_DESIGN_SOURCE="any")
        self.assertNotIn("Your own design", r.stdout)

    def test_9_before_any_run_the_designer_offers_from_the_boot_log(self):
        # before any run the designer offers from the boot log, as its brief and its reminders say; a refusal of
        # `--from none` says how to offer before the first run instead of asking for a run's profile
        boot = ("offer", "Checkpoint MTP head drafts three tokens", "--field", "speculative", "--signal", "map.decode", "--from", "boot",
                "--share", "0.6", "--basis", "boot log: decode graphs for bs 1-12, no draft head loaded", "--source",
                "https://huggingface.co/nvidia/example", "--gain", "10-30", "--route", "traffic", "--metric", "income", "--target", ">=10",
                "--mechanism", "a checkpoint draft head verifies three tokens a step", "--next", "launch with the head on, one window",
                "--by", "designer")
        path = self.work / "explore" / "memory.json"
        saved = json.loads(path.read_text())["measurements"]
        mem = json.loads(path.read_text())
        mem["measurements"] = []
        path.write_text(json.dumps(mem))
        try:
            r = self.ex(*tuple("none" if x == "boot" else x for x in boot), outer=True, check=False)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("`--from boot`", r.stdout + r.stderr, "the refusal did not say how to offer before the first run")
            out = self.ex(*boot, outer=True).stdout
            self.assertIn("staged", out)
            offer = self.memory()["offers"][-1]
            self.assertEqual(offer["from"], "boot")
        finally:
            mem = json.loads(path.read_text())
            mem["measurements"] = saved
            path.write_text(json.dumps(mem))
        r = self.ex(*boot[:1], "A second boot offer", *boot[2:], outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "a boot offer was taken after a run was on record")
        self.assertIn("A run is on record now", r.stdout + r.stderr)
        spec = importlib.util.spec_from_file_location("check", HERE / "adapter" / ".hermit" / "check.py")
        check = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(check)
        installed = {k: v for k, v in offer.items() if k != "status"}
        self.assertEqual([x for x in check.offers_problems(json.dumps({"offers": [installed]})) if "from" in x], [],
                         "Hermit's check would not install a boot offer")
        self.commit()
        took = self.ex("take", offer["id"]).stdout
        self.assertIn("explore verify P", took)

    def test_3_the_adapter_check_reads_offers(self):
        spec = importlib.util.spec_from_file_location("check", HERE / "adapter" / ".hermit" / "check.py")
        check = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(check)
        good = {"offers": [{"id": "C1", "title": "t", "field": "kernel", "skill": "serving-kernels", "signal": "map.decode", "from": "M1",
                            "basis": "b", "sources": ["u"], "gain": [4, 12], "route": "single", "metric": "m", "target": ">=5", "mechanism": "m",
                            "next": "n"}]}
        self.assertEqual(check.offers_problems(json.dumps(good)), [])
        self.assertEqual(check.offers_problems((HERE / "adapter" / "skills" / "serving-plan" / "offers.json").read_text()), [])
        bad = {"offers": [{**good["offers"][0], "field": "config", "route": "agentx", "sources": []}, good["offers"][0]]}
        problems = " | ".join(check.offers_problems(json.dumps(bad)))
        for words in ("two offers have the id C1", "field 'config'", "route is single", "no `sources`"):
            self.assertIn(words, problems)


class OuterLoop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        (self.out / "copy" / "skills" / "serving-plan").mkdir(parents=True)
        shutil.copy(HERE / "adapter" / "skills" / "serving-plan" / "offers.json", self.out / "copy" / "skills" / "serving-plan" / "offers.json")

    def tearDown(self):
        self.tmp.cleanup()

    def offer(self, i):
        return {"id": f"C{i}", "title": f"offer {i}", "field": "scheduler", "skill": "serving-scheduler", "signal": "map.warm_wait", "from": "M1",
                "basis": "b", "sources": ["u"], "gain": [3, 9], "route": "traffic", "metric": "income", "target": ">=3", "mechanism": "m",
                "next": "n", "t": time.time(), "status": "staged", "answers": "A1"}

    def test_staged_offers_are_those_the_adapter_does_not_hold(self):
        memory = {"offers": [self.offer(1), self.offer(2)]}
        self.assertEqual([o["id"] for o in pipeline.offers_staged(memory, self.out)], ["C1", "C2"])
        held = json.loads((self.out / "copy" / pipeline.OFFERS_FILE).read_text())
        held["offers"].append({**self.offer(1), "status": "offered"})
        (self.out / "laid" / "skills" / "serving-plan").mkdir(parents=True)
        (self.out / "laid" / pipeline.OFFERS_FILE).write_text(json.dumps(held))
        self.assertEqual([o["id"] for o in pipeline.offers_staged(memory, self.out)], ["C2"])
        self.assertNotIn("status", pipeline.offers_staged(memory, self.out)[0])

    def test_the_evolver_commits_offers_and_refuses_dropping_one(self):
        try:
            sys.path.insert(0, str(HERE / "hermit"))
            from first_principles.evolver import FirstPrinciplesEvolver
        except ImportError as e:
            self.skipTest(f"Hermit is not importable here ({e}); run with PYTHONPATH=$HERMIT_PATH")
        import search_policy
        adapter = self.out / "adapter"
        shutil.copytree(HERE / "adapter", adapter, ignore=shutil.ignore_patterns(".hermit"))
        traj = self.out / "lm" / "current" / "trajectories" / "b001"
        traj.mkdir(parents=True)
        (traj / "search.json").write_text((adapter / search_policy.FILE).read_text())
        data = json.loads((adapter / pipeline.OFFERS_FILE).read_text())
        data["offers"] = [{**self.offer(1), "status": "offered"}]
        (traj / "offers.json").write_text(json.dumps(data))
        hist = self.out / "hist"
        hist.mkdir()
        ctx = types.SimpleNamespace(workspace=types.SimpleNamespace(learning_material=self.out / "lm", adapter=adapter), params={"history": str(hist)})
        result = FirstPrinciplesEvolver.step(FirstPrinciplesEvolver.__new__(FirstPrinciplesEvolver), ctx)
        self.assertEqual(getattr(result, "status", None) or result[0], "done", result)
        self.assertEqual([o["id"] for o in json.loads((adapter / pipeline.OFFERS_FILE).read_text())["offers"]], ["C1"])
        event = json.loads((hist / "updates.jsonl").read_text().splitlines()[-1])
        self.assertEqual(event.get("offers"), ["C1"])
        self.assertIn("offered 1 design", event["reason"])
        data["offers"] = [{**self.offer(2), "status": "offered"}]           # C1 dropped
        (traj / "offers.json").write_text(json.dumps(data))
        result = FirstPrinciplesEvolver.step(FirstPrinciplesEvolver.__new__(FirstPrinciplesEvolver), ctx)
        self.assertEqual(getattr(result, "status", None) or result[0], "failed", result)


class GainFocus(unittest.TestCase):
    """The loops work the largest expected gain on the key bottleneck first: a 0-1% design is neither offered nor taken
    first while larger ones are open. A fresh engagement, as TwoLoops sets one up."""
    setUpClass = TwoLoops.__dict__["setUpClass"]
    tearDownClass = TwoLoops.__dict__["tearDownClass"]
    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory
    commit = TwoLoops.commit

    def offer(self, gain):
        return tuple(gain if x == "4-12" else x for x in TwoLoops.OFFER)

    def test_1_an_offer_under_the_least_gain_is_refused(self):
        r = self.ex(*self.offer("0-1"), outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "a 0-1% offer was staged")
        self.assertIn("least gain an offer needs", r.stdout + r.stderr)

    def test_2_an_offer_taken_for_another_runs_loss_is_priced_for_it(self):
        self.ex(*self.offer("4-12"), outer=True)
        self.commit()
        mem = self.memory()
        mem["measurements"].append({"id": "M3", "t": time.time(), "kind": "config", "point": "P2", "income": 14.0, "gate": 1, "seed": 1,
                                    "window_s": 240, "load": "c=16", "screen": True})
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))
        # a take for another run's loss goes ahead with a price the agent gives, marked as its own, instead of being
        # refused for lacking one (a refusal costs several calls per take)
        out = self.ex("take", "C1", "--why", "M3 shows the KV pool at its limit", "--gain", "8-30",
                      "--basis", "M3: 57% of input recomputed at c=16; 11 GB of snapshots returned to the pool").stdout
        self.assertIn("register the check that measures that", out)
        self.assertNotIn("as offered", out)
        pid = self.memory()["offers_taken"]["C1"]
        self.assertEqual(self.memory()["points"][pid]["gain"], [8.0, 30.0])

    def test_3_a_small_design_waits_while_a_larger_one_is_open(self):
        mixed = ("offer", "Mixed prefill and decode in one forward", "--field", "scheduler", "--signal", "log.queue", "--from", "M1",
                 "--share", "0.15", "--basis", "M1: prefill interference 15% of request time", "--source", "https://arxiv.org/abs/2308.16369",
                 "--gain", "5-12", "--route", "traffic", "--metric", "income", "--target", ">=5", "--mechanism",
                 "decode rows ride in each prefill chunk, so no stream stalls behind a whole chunk", "--next", "one chunk with its decode rows",
                 "--by", "designer")
        self.ex(*mixed, outer=True)
        self.commit()
        r = self.ex("take", "C2", "--why", "M3 shows the interference at c=16", "--gain", "0-2",
                    "--basis", "M3: prefill interference 3% of request time", check=False)
        self.assertNotEqual(r.returncode, 0, "a 0-2% design was taken while an 8-30% one was open")
        self.assertIn("Take the largest first", r.stdout + r.stderr)
        self.assertIn(self.memory()["offers_taken"]["C1"], r.stdout + r.stderr, "the refusal did not name the larger design")
        self.ex("take", "C2", "--why", "M3 shows the interference at c=16", "--gain", "3-12",
                "--basis", "M3: prefill interference 15% of request time")

    def test_4_the_line_and_the_next_step_put_the_largest_expected_gain_first(self):
        import json as _json
        line = _json.loads(self.ex("line", "--json").stdout)
        big = self.memory()["offers_taken"]["C1"]
        self.assertEqual(line["unbuilt"][0]["id"], big, line["unbuilt"])
        beyond = ("--beyond", f"{big}: the split count chosen per context length, which {big} leaves fixed")
        self.ex(*self.offer("5-9"), *beyond, outer=True)
        self.ex(*self.offer("6-40"), *beyond, outer=True)
        self.commit()
        probe = ("import importlib.machinery, importlib.util, sys\n"
                 "loader = importlib.machinery.SourceFileLoader('explore_t', sys.argv[1])\n"
                 "x = importlib.util.module_from_spec(importlib.util.spec_from_loader('explore_t', loader)); loader.exec_module(x)\n"
                 "left = sorted([o for o in x.offers() if o['id'] not in (x.load().get('offers_taken') or {})], key=lambda o: -x.expected_gain(o))\n"
                 "print(left[0]['id'], x.larger_open(x.load(), 2.0)[0][0])")
        r = subprocess.run([PY, "-c", probe, str(self.explore)], env=self.env, capture_output=True, text=True, timeout=60)
        top_offer, top_open = r.stdout.split()
        self.assertEqual(top_offer, "C4", r.stdout + r.stderr)      # 6-40 before 5-9
        self.assertEqual(top_open, "C4")


class OuterDesigns(unittest.TestCase):
    """The outer loop gives designs and the inner loop chooses among them. The outer loop designs from the skills, the
    field's research and the profile results, with more time to reason about each design; the inner loop works out the
    technical details and keeps the ones that work. An offer that only repeats a design on record is refused."""
    setUpClass = TwoLoops.__dict__["setUpClass"]
    tearDownClass = TwoLoops.__dict__["tearDownClass"]
    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory
    commit = TwoLoops.commit

    an_open_offer = TwoLoops.an_open_offer

    def test_1_a_technique_or_a_carried_design_is_the_outer_loops_to_design_from(self):
        with self.an_open_offer():
            r = self.ex("take", "Mixed prefill and decode in one forward", "--gain", "5-15", "--basis", "M1: prefill interference 15%",
                        check=False)
        self.assertNotEqual(r.returncode, 0, "the main agent made a technique a design itself")
        self.assertIn("the outer loop designs and you choose", r.stdout + r.stderr)
        self.assertIn("explore ask", r.stdout + r.stderr)
        with self.an_open_offer():
            catalog = self.ex("catalog", "--signal", "map.decode").stdout
        self.assertNotIn('`explore take "NAME"', catalog)
        self.assertIn("references the outer loop's designer looks up", catalog)

    def test_2_an_offer_that_repeats_the_record_is_refused_unless_it_goes_past_it(self):
        self.ex(*TwoLoops.OFFER, "--technique", "Split-KV decode attention and its split count", outer=True)
        self.commit()
        pid = self.ex("take", "C1").stdout.split()[0]
        self.assertEqual(self.memory()["points"][pid].get("technique"), "Split-KV decode attention and its split count")
        other = tuple("Decode attention with work split across the KV length" if x == "Split-KV decode at the served batch" else
                      "longer contexts give each request more blocks" if x == "more CTAs fill the SMs at small batch" else x
                      for x in TwoLoops.OFFER)
        r = self.ex(*other, "--technique", "Split-KV decode attention and its split count", outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "an offer of a technique already in the record was staged")
        self.assertIn(f"this offer is {pid} again (the same technique", r.stdout + r.stderr)
        r = self.ex(*TwoLoops.OFFER, outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "the same offer in the same words was staged twice")
        out = self.ex(*other, "--technique", "Split-KV decode attention and its split count",
                      "--beyond", f"{pid}: the split count per context length, which {pid} fixes at one", outer=True).stdout
        self.assertIn("staged", out)

    def test_3_the_outer_loop_reads_the_open_offers_on_the_binding_loss(self):
        mem = self.memory()
        mem["measurements"][0]["map"] = {"share": {"decode": 0.75, "cold_prefill": 0.1, "warm_wait": 0.1, "thrash": 0.05}}
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))
        self.commit()
        r = self.ex(*TwoLoops.OFFER[:1], "Host overhead between speculative rounds", *TwoLoops.OFFER[2:4], "--signal", "step.busy",
                    *[x if x != "more CTAs fill the SMs at small batch" else "one copy and one launch less per round" for x in TwoLoops.OFFER[6:]],
                    "--loss", "map.decode", outer=True)
        self.assertIn("staged", r.stdout)
        self.commit()
        got = json.loads(self.ex("offers", "--json").stdout)
        self.assertIn("step.busy", [o["signal"] for o in got["live"]], "an offer that names its loss was not counted on it")
        # as Hermit commits it: the commit keeps the loss, and an offer installed without it still has the staged one
        staged = [o for o in self.memory()["offers"] if o.get("signal") == "step.busy"]
        self.assertEqual(pipeline.offers_staged({"offers": staged}, self.work / "no-out")[0].get("loss"), "map.decode")
        path = self.skills / "serving-plan" / "offers.json"
        data = json.loads(path.read_text())
        data["offers"] = [{k: v for k, v in o.items() if k not in ("loss", "technique", "beyond")} for o in data["offers"]]
        path.write_text(json.dumps(data))
        got = json.loads(self.ex("offers", "--json").stdout)
        self.assertEqual([o["loss"] for o in got["live"] if o["signal"] == "step.busy"], ["map.decode"], "the staged loss was lost")
        self.assertEqual(got["binding"]["signal"], "map.decode")
        self.assertEqual(got["binding"]["from"], mem["measurements"][0]["id"])
        self.assertTrue(all(o["loss"] == "map.decode" for o in got["live"]), got["live"])
        taken = set(self.memory().get("offers_taken") or {})
        self.assertFalse(taken & {o["id"] for o in got["live"]}, "a taken offer was counted as open")
        saved = builder.explore
        try:
            builder.explore = lambda params, *a, **k: (0, "warning: noise\n" + json.dumps(got))
            live, binding = builder.live_offers({})
            self.assertEqual(binding["signal"], "map.decode")
            self.assertEqual(len(live), len(got["live"]))
        finally:
            builder.explore = saved

    def test_5b_each_filed_run_names_the_open_choices_beside_the_agents_own_step(self):
        # a filed run's notice names the open offers beside the agent's own recorded step: with a single "Next step:" line
        # the agent's own step (e.g. "run the behaviour tests") wins every time, and the offers and prepared patches go
        # unseen and mostly untaken
        code = ("import importlib.machinery, importlib.util, sys; "
                "loader = importlib.machinery.SourceFileLoader('explore_mod', sys.argv[1]); "
                "spec = importlib.util.spec_from_loader('explore_mod', loader); m = importlib.util.module_from_spec(spec); "
                "loader.exec_module(m); print(m.choices_line(m.load()))")
        with self.an_open_offer("C9"):
            r = subprocess.run([PY, "-c", code, str(self.explore)], env=self.env, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-800:])
        self.assertTrue(r.stdout.startswith("Open offers: "), r.stdout)
        self.assertIn("C9 [kernel] 3-8%", r.stdout)
        self.assertIn("`explore take C<k>`", r.stdout)
        source = self.explore.read_text()
        self.assertIn('lines.append("Your own next step on record: " + own)', source)
        self.assertIn('lines.append("Next step: " + step)', source)

    def test_5_the_offers_stay_in_sight_until_taken(self):
        # the harness keeps showing the agent the offers it has not taken: offers filed after its last `explore catalog`
        # would otherwise go unseen while the build line stands empty
        title = "Admission that holds a returning session's slot through its tool gap"
        self.ex("offer", title, "--field", "scheduler", "--signal", "log.queue", "--from", "M1", "--share", "0.2", "--basis",
                "M1: sessions requeue after each tool call", "--source", "https://arxiv.org/abs/2308.16369", "--gain", "5-12", "--route",
                "traffic", "--metric", "income", "--target", ">=5", "--mechanism", "a slot reserved per session keeps its decode lane",
                "--next", "one reserved slot per lane", "--by", "designer", "--loss", "map.decode", outer=True)
        self.commit()
        oid = next(o["id"] for o in json.loads((self.skills / "serving-plan" / "offers.json").read_text())["offers"] if o["title"] == title)
        mem = self.memory()
        for m in mem["measurements"]:                 # what a filed run carries, for `explore next`'s stack
            m.setdefault("serve", "s-" + m["id"]); m.setdefault("engine", "e1"); m.setdefault("launch", "l-" + m["id"])
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))
        for cmd in ("next", "line"):
            out = self.ex(cmd).stdout
            self.assertIn("The outer loop's offers you have not taken", out, f"`explore {cmd}` did not show the open offers")
            self.assertIn(oid, out)
        catalog = [x for x in self.ex("next").stdout.splitlines() if x.startswith("Catalog:")]
        self.assertTrue(catalog and oid in catalog[0] and "yours to take" in catalog[0], catalog)
        first = self.ex("now", "integrating the host tier", "--next", "its paired run").stdout
        self.assertIn("New from the outer loop's designer", first)
        self.assertIn(title[:40], first)
        again = self.ex("now", "the paired run is going", "--next", "read it").stdout
        self.assertNotIn(title[:40] + " (5-12%; check", again, "a new offer was announced twice")
        # it keeps showing, in one line while unchanged
        self.assertTrue(f"Offers still open, as last shown: {oid}" in again or "The outer loop's offers you have not taken" in again,
                        "the reminder stopped after the announcement: " + again)
        news = json.loads((self.work / "explore" / "news-pending.json").read_text())
        self.assertTrue(any("offers you have not taken" in str(n.get("text")) for n in news), "the hook could not relay the reminder")
        idle = json.loads(self.ex("idle", "--json").stdout)["task"]
        self.assertIn("explore take", idle)
        mem = self.memory()
        mem.setdefault("offers_taken", {})[oid] = "P99"
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))
        self.assertNotIn(oid + " [", self.ex("line").stdout, "a taken offer is still shown as open")

    def test_6_an_offer_prepared_before_its_take_hands_its_patch_to_the_design(self):
        # offers are prepared before they are taken, so that a take finds a patch: the agent tends to take only the offer
        # whose patch is written, while the others wait and the build line stands empty
        engine = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, engine, True)
        for cmd in (["init", "-q"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "engine"]):
            subprocess.run(["git", "-C", str(engine), *cmd], check=True, capture_output=True)
        eng = {"TASK_ENGINE": str(engine), "SE_WORKTREES": str(self.work / "wt")}
        title = "Decode batches widened by holding admission one step for a returning session"
        self.ex("offer", title, "--field", "scheduler", "--signal", "log.queue", "--from", "M1", "--share", "0.3", "--basis",
                "M1: lanes idle 30% between turns", "--source", "https://arxiv.org/abs/2401.09670", "--gain", "20-40", "--route",
                "traffic", "--metric", "income", "--target", ">=5", "--mechanism", "the batch fills from returning sessions first",
                "--next", "one held step", "--by", "designer", "--loss", "map.decode", outer=True)
        self.commit()
        oid = next(o["id"] for o in json.loads((self.skills / "serving-plan" / "offers.json").read_text())["offers"] if o["title"] == title)
        made = json.loads(self.ex("prepare", oid, "--by", "sglang-engineer", "--why", "the line is idle", outer=True, **eng).stdout.splitlines()[-1])
        brief = Path(made["brief"]).read_text()
        self.assertIn("PREPARE:", brief)
        self.assertNotIn(f"--design {oid}", brief, "a brief for an offer files records under a design that does not exist")
        self.assertEqual(self.memory()["prepared"][oid]["status"], "building")
        self.assertIn(", being prepared", self.ex("line").stdout)
        patch = Path(made["patch"])
        patch.parent.mkdir(parents=True, exist_ok=True)
        time.sleep(1.1)
        patch.write_text("diff --git a/x b/x\n")
        self.assertIn(", its patch is ready", self.ex("line").stdout)
        # once a builder delivers an offer's patch, its catalog entry stops quoting the time to write it, or the agent
        # declines a ready patch as too long to write. A delivered patch is news once, and the entry the agent decides
        # from says it is ready and where
        said = self.ex("now", "measuring the stack").stdout
        self.assertIn(f"Built for you: {oid}", said, said)
        self.assertIn(str(patch), said)
        self.assertNotIn("Built for you", self.ex("now", "measuring the stack again").stdout, "a delivered patch is told once")
        entry = self.ex("catalog", oid).stdout
        self.assertIn(f"NOTE: its patch is ready: {patch}", entry, entry)
        self.assertIn("not as writing it", entry)
        self.assertIn(f"Prepared and ready to integrate: {oid}", self.ex("line").stdout)
        took = self.ex("take", oid, "--why", "the batch is the loss now", **eng)
        pid = took.stdout.split()[took.stdout.split().index("added") - 1] if "added" in took.stdout else None
        self.assertIn(f"{oid} was prepared by sglang-engineer before you took it: its patch is ready", took.stdout, took.stdout + took.stderr)
        b = self.memory()["builders"][pid]
        self.assertEqual((b["prepared_from"], b["patch"]), (oid, str(patch)))
        refused = self.ex("prepare", oid, outer=True, check=False, **eng)
        self.assertNotEqual(refused.returncode, 0, "a taken offer was prepared again")

    def test_4_a_design_that_declared_no_loss_is_not_one_that_acts_on_none(self):
        import search_policy as sp
        now = time.time()
        good = [{"id": "M3", "t": now - 60, "map": {"share": {"decode": 0.6, "cold_prefill": 0.2, "warm_wait": 0.1, "thrash": 0.1}}}]
        mem = {"points": {"P3": {"layer": "architecture", "status": "open", "title": "verify without a state copy"}}, "active": "P3"}
        self.assertIsNone(sp.profile_focus(mem, {"action": "continue"}, good, [], now))
        mem["points"]["P3"] = {"layer": "cache", "status": "open", "title": "a host tier"}
        self.assertEqual(sp.profile_focus(mem, {"action": "continue"}, good, [], now)["signal"], "map.decode")
        mem["points"]["P3"] = {"layer": "kernel", "status": "open", "title": "verify attention", "loss": "map.decode"}
        self.assertIsNone(sp.profile_focus(mem, {"action": "continue"}, good, [], now), "a design on the largest loss was turned away")
        self.assertEqual(sp.acts_on(mem["points"]["P3"]), "map.decode")



def boot_log(path, tokens, ssm_gb, free_gb, cap=20, states=192, frac=0.9, running=10, state_use=0.21):
    """A server log as SGLang writes one at boot, with one decode line: what config_sprint.parse reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([
        f"[2026-11-21 23:55:00] server_args=ServerArgs(model_path='m', 'mem_fraction_static': {frac}, 'max_mamba_cache_size': {states}, "
        f"'max_running_requests': {cap})",
        f"[2026-11-21 23:55:22] Mamba Cache is allocated. max_mamba_cache_size: {states}, conv_state size: 0.53GB, ssm_state size: {ssm_gb}GB "
        "intermediate_ssm_state_cache size: 0.00GB",
        f"[2026-11-21 23:55:23] KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: {tokens}, K size: 24.36 GB, V size: 24.36 GB",
        f"[2026-11-21 23:55:54] max_total_num_tokens={tokens}, chunked_prefill_size=8192, max_prefill_tokens=8192, max_running_requests={cap}, "
        f"context_len=262144, available_gpu_mem={free_gb} GB",
        f"[2026-11-21 23:57:00] Decode batch, #running-req: {running}, #token: 90000, token usage: 0.78, mamba usage: {state_use}, #queue-req: 0",
    ]) + "\n")


class LoadStep(unittest.TestCase):
    """The configuration follows the engine. A design switched on at launch, its paired run filed as a config run, opens
    a load step of its own instead of using up the one an earlier design opened; the step moves the load in bounded
    steps, not in one jump, and re-picks the memory levers when a design moved the pools (a KV pool grown by 56%)."""
    setUpClass = TwoLoops.__dict__["setUpClass"]
    tearDownClass = TwoLoops.__dict__["tearDownClass"]
    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory

    def run_row(self, mid, point, kind, income, load, t, tokens, ssm_gb, free_gb, **extra):
        d = self.work / "runs" / mid
        boot_log(d / "server.log", tokens, ssm_gb, free_gb, **{k: extra.pop(k) for k in list(extra) if k in ("cap", "states", "state_use", "running")})
        return {"id": mid, "t": t, "kind": kind, "point": point, "income": income, "gate": 1, "seed": 1, "window_s": 900, "load": load,
                "engine": "e1" if kind != "engine" and point in ("P1", "P2") else "e2", "serve": f"s-{mid}", "launch": f"l-{mid}",
                "path": str(d / "result.json"), "changed": ["--mem-fraction-static 0.90", "--max-mamba-cache-size 192",
                                                            "--max-running-requests 20", "SGLANG_FOLD=1"], **extra}

    def write(self, mem):
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))

    def test_1_a_design_switched_on_at_launch_opens_the_step_and_its_own_run_does_not_use_it(self):
        mem = self.memory()
        now = time.time()
        plain = {k: v for k, v in mem["points"]["P1"].items() if k != "first"}
        mem["points"].update({
            "P3": {**plain, "title": "verify without a state copy", "layer": "architecture", "status": "completed"},
            "P4": {**plain, "title": "exact fp8 prefill attention", "layer": "kernel", "status": "completed"},
            "P5": {**plain, "title": "verify-width attention", "layer": "kernel", "status": "open"}})
        mem["measurements"] = [
            self.run_row("M1", "P1", "first", 20.0, 4, now - 4 * 3600, 1023681, 51.5, 13.2),
            self.run_row("M2", "P2", "config", 21.0, 8, now - 3 * 3600, 1023681, 51.5, 13.2),
            self.run_row("M3", "P3", "engine", 40.0, 8, now - 2 * 3600, 1596130, 27.9, 8.2),
            self.run_row("M4", "P4", "config", 54.0, 8, now - 3600, 1596130, 27.9, 8.2, decode_p10_tps=43.0)]
        self.write(mem)
        plan = json.loads(self.ex("loadstep", "--json").stdout)
        self.assertEqual(plan["anchor"], "M4", "a design switched on at launch did not open the load step")
        self.assertEqual(plan["ref"], "M2", "the levers were not compared with where they were last chosen")
        self.assertEqual((plan["load"], plan["step"]), (8, 2))
        self.assertTrue(any(v.startswith("c=6 ") for v in plan["variants"]) and any(v.startswith("c=10 ") for v in plan["variants"]))
        self.assertTrue(any("KV pool 1.02M -> 1.60M" in x for x in plan["moved"]), plan["moved"])
        levers = dict((f, v) for f, v in plan["levers"] if f != "--mem-fraction-static")
        self.assertEqual(levers.get("--max-mamba-cache-size"), 144, "21% of the state slots in use: they give memory to the KV pool")
        self.assertIn(("--mem-fraction-static", 0.87), [tuple(x) for x in plan["levers"]])
        self.assertNotIn("--max-running-requests", levers, "the cap is far above the load and never reached")
        self.assertIn("one screened sweep", self.ex("next").stdout)
        # a later design's paired run at the anchor's load is that design's test, not the step; the step's runs close it
        mem["measurements"].append(self.run_row("M5", "P5", "config", 52.0, 8, now - 1800, 1596130, 27.9, 8.2))
        self.write(mem)
        self.assertEqual(json.loads(self.ex("loadstep", "--json").stdout)["anchor"], "M4")
        mem["measurements"].append(self.run_row("M6", "P2", "config", 55.0, 10, now - 1200, 1596130, 27.9, 8.2))
        self.write(mem)
        self.assertEqual(self.ex("loadstep", "--json").stdout.strip(), "null", "the step was offered again after its run")
        r = self.ex("loadstep")
        self.assertIn("has run (M6)", r.stdout)

    def test_2_a_full_state_pool_or_a_cap_reached_moves_the_slots_and_the_cap(self):
        mem = self.memory()
        now = time.time()
        mem["measurements"] = mem["measurements"][:4] + [
            self.run_row("M7", "P5", "config", 62.0, 8, now - 100, 1596130, 27.9, 8.2, cap=8, running=8, state_use=0.95)]
        self.write(mem)
        plan = json.loads(self.ex("loadstep", "--json").stdout)
        self.assertEqual(plan["anchor"], "M7")
        levers = dict((f, v) for f, v in plan["levers"] if f != "--mem-fraction-static")
        self.assertEqual(levers.get("--max-mamba-cache-size"), 256)
        self.assertEqual(levers.get("--max-running-requests"), 10)
        self.assertTrue(any("at the cap (8)" in x for x in plan["moved"]))


    def test_3_without_a_kept_design_the_step_goes_around_the_best_run(self):
        """With no design above config kept (an engine patch's run with no earlier run at its window to compare against),
        the load step goes around the best run instead of saying no step is open; otherwise the load stays where the
        sprint left it (c=8 where c=10 grades 12% higher). The load is the agent's, apart from the config sprint,
        bounded per stack."""
        mem = self.memory()
        now = time.time()
        plain = {k: v for k, v in mem["points"]["P1"].items() if k != "first"}
        mem["points"].update({"P3": {**plain, "title": "prefill snapshot before the prompt end", "layer": "architecture",
                                     "status": "completed"}})
        mem["measurements"] = [
            self.run_row("M1", "P1", "first", 12.5, 4, now - 3 * 3600, 1023681, 51.5, 13.2),
            self.run_row("M2", "P2", "config", 26.1, 8, now - 2 * 3600, 1023681, 51.5, 13.2),
            self.run_row("M3", "P3", "engine", 29.7, 8, now - 3600, 1596130, 27.9, 8.2, window_s=600)]
        self.write(mem)
        plan = json.loads(self.ex("loadstep", "--json").stdout)
        self.assertIsNotNone(plan, "no kept design, and so no load step either")
        self.assertEqual((plan["anchor"], plan["kept"], plan["load"]), ("M3", False, 8))
        self.assertTrue(any(v.startswith("c=10 ") for v in plan["variants"]), plan["variants"])
        self.assertIn("around the best run (M3", self.ex("loadstep").stdout)
        # the step's winner, a new best on the same engine, leaves one more full run on that engine, and no more
        mem["measurements"].append(self.run_row("M4", "P2", "config", 31.0, 10, now - 1800, 1596130, 27.9, 8.2, engine="e2", window_s=600))
        self.write(mem)
        self.assertEqual(json.loads(self.ex("loadstep", "--json").stdout)["anchor"], "M4")
        mem["measurements"].append(self.run_row("M5", "P2", "config", 30.0, 12, now - 900, 1596130, 27.9, 8.2, engine="e2", window_s=600))
        self.write(mem)
        self.assertEqual(self.ex("loadstep", "--json").stdout.strip(), "null", "a third full load run on one engine")
        self.assertIn("has run (M3, M5)", self.ex("loadstep").stdout)

class StepAndBatch(unittest.TestCase):
    """Not only request-level work: when the agent judges request-level work has reached its
    roofline, the gain is in the scheduler and batching, and the agent decides when. It is shown both numbers."""

    def module(self):
        loader = importlib.machinery.SourceFileLoader("explore_sb", str(HERE / "skills" / "serving-plan" / "explore"))
        x = importlib.util.module_from_spec(importlib.util.spec_from_loader("explore_sb", loader))
        loader.exec_module(x)
        return x

    def test_the_step_against_its_floor_beside_the_batch(self):
        x = self.module()
        rows = [{"batch": 2, "samples": 32, "step_ms": 24.77, "floor_ms": 11.45}, {"batch": 4, "samples": 47, "step_ms": 31.03, "floor_ms": 13.69},
                {"batch": 6, "samples": 24, "step_ms": 38.65, "floor_ms": 16.1}]
        m = {"load": 8, "map": {"lanes_idle": 0.4}, "hw": {"decode_by_batch": rows}}
        line = x.step_and_batch(m)
        self.assertIn("B=4, 47 of 103 steps", line)
        self.assertIn("31.0 ms against a 13.7 ms floor (2.3x room)", line)
        self.assertIn("of 8 lanes (lanes idle 40%)", line)
        self.assertIn("which comes next is yours", line)
        near = [{**r, "step_ms": r["floor_ms"] * 1.2} for r in rows]
        self.assertIn("near its floor", x.step_and_batch({**m, "hw": {"decode_by_batch": near}}))
        self.assertEqual(x.step_and_batch({"load": 8}), "")

class SchedulerLosses(unittest.TestCase):
    """The map carries the losses a scheduler or batching design acts on (decode stalled by prefill, and the queue), so
    the agent can notice when they need optimizing; without them no such design is built."""

    def module(self):
        loader = importlib.machinery.SourceFileLoader("explore_sched", str(HERE / "skills" / "serving-plan" / "explore"))
        x = importlib.util.module_from_spec(importlib.util.spec_from_loader("explore_sched", loader))
        loader.exec_module(x)
        return x

    def test_decode_stalled_by_prefill_and_the_queue_come_out_of_decode_and_the_first_token(self):
        x = self.module()
        by_batch = [{"batch": 4, "step_ms": 25.0}, {"batch": 8, "step_ms": 30.0}]
        # 100 s of counters: 10 decode lines at B=8 (400 steps x 30 ms = 12 s of decode), 40 prefill batches of 1000 tokens
        # with 6 requests decoding each, a queue of 2 for the first 50 s; the GPU busy 92 s, so prefill is 80 s, 2 ms a token
        rows = []
        for s in range(100):
            log = []
            if s % 10 == 0:
                log.append({"k": "d", "running_req": 8, "queue_req": 2 if s < 50 else 0})
            if s % 5 == 0 and len([r for r in rows for l in r["log"] if l["k"] == "p"]) < 40:
                log.append({"k": "p", "new_token": 1000, "running_req": 6, "queue_req": 2 if s < 50 else 0})
            rows.append({"t": s, "log": log})
        prefills = sum(1 for r in rows for l in r["log"] if l["k"] == "p")
        stall, queue = x.schedule_losses(rows, by_batch, 92.0)
        self.assertAlmostEqual(stall, (92.0 - 12.0) / (prefills * 1000) * 1000 * 6 * prefills, places=3)
        self.assertAlmostEqual(queue, 2 * 50, places=3)
        m = {"load": 12, "map": {"seconds": {"decode": 700.0, "warm_wait": 100.0, "cold_prefill": 50.0, "thrash": 0.0, "primer": 50.0},
                                 "share": {}, "halved": {}},
             "hw": {"seconds": 100, "phases": {"idle": {"seconds": 8}}, "decode_by_batch": by_batch}}
        self.assertTrue(x.schedule_split(m, rows))
        secs, share = m["map"]["seconds"], m["map"]["share"]
        self.assertAlmostEqual(secs["stall"], 480.0, places=0)
        self.assertAlmostEqual(secs["decode"], 220.0, places=0)
        self.assertAlmostEqual(secs["queue"], 100.0, places=0)
        self.assertAlmostEqual(secs["warm_wait"] + secs["cold_prefill"] + secs["primer"], 100.0, places=0)
        self.assertAlmostEqual(sum(share.values()), 1.0, places=3)
        self.assertEqual(max(share, key=share.get), "stall", "the scheduler's loss did not become the largest")
        self.assertFalse(x.schedule_split(m, rows), "a map was split twice")
        # the binding loss can be the scheduler's now
        import search_policy
        self.assertIn("map.stall", search_policy.PROFILE_SIGNALS)
        self.assertIn("map.queue", search_policy.PROFILE_SIGNALS)
        # a map filed before the split still reads
        old = {"id": "M3", "income": 50.0, "load": 8, "seed": 1, "map": {"share": {"decode": 0.7, "warm_wait": 0.3},
                                                                         "halved": {"decode": 0.5, "warm_wait": 0.2}, "lanes_idle": 0.1,
                                                                         "uncached_tokens": 1, "thrash_tokens": 0}}
        self.assertIn("decode 70%", " ".join(x.map_brief(old)))
        with mock.patch.object(x, "line_for", return_value="M3"):
            self.assertTrue(any("decode" in line for line in x.map_lines(old, hw=False)))

    def test_data_parallel_ranks_are_engines_of_their_own(self):
        """A DP2 server logs both ranks' batches into one log. Read as one engine, the two ranks' decode steps added up to
        more than the busy seconds, prefill came out free and the stall zero; each rank is an engine with its own GPU."""
        x = self.module()
        by_batch = [{"batch": 8, "step_ms": 30.0}]
        # one rank: 100 s, 60 decode lines at B=8 (2400 steps x 30 ms = 72 s), 20 prefills of 1000 tokens with 6 decoding,
        # a queue of 2 the whole time; the GPU busy 92 s, so prefill is 20 s, 1 ms a token
        def rank(tag):
            rows = []
            for s in range(100):
                log = [{"k": "d", "running_req": 8, "queue_req": 2, **tag}] if s % 5 < 3 else []
                if s % 5 == 0:
                    log.append({"k": "p", "new_token": 1000, "running_req": 6, "queue_req": 2, **tag})
                rows.append({"t": s, "log": log})
            return rows
        one = x.schedule_losses(rank({}), by_batch, 92.0)
        self.assertAlmostEqual(one[0], 20.0 / 20000 * 1000 * 6 * 20, places=3)
        self.assertAlmostEqual(one[1], 200.0, places=3)
        both = lambda a, b: [{"t": r["t"], "log": r["log"] + q["log"]} for r, q in zip(a, b)]  # noqa: E731
        # untagged lines, two ranks named by the launch: twice one rank's stall and queue, not a stall of zero
        stall, queue = x.schedule_losses(both(rank({}), rank({})), by_batch, 92.0, ranks=2)
        self.assertAlmostEqual(stall, 2 * one[0], places=3)
        self.assertAlmostEqual(queue, 2 * one[1], places=3)
        self.assertEqual(x.schedule_losses(both(rank({}), rank({})), by_batch, 92.0)[0], 0.0)   # the old reading
        # lines that name their rank are taken by it, whatever the launch says
        stall, queue = x.schedule_losses(both(rank({"dp": 0}), rank({"dp": 1})), by_batch, 92.0)
        self.assertAlmostEqual(stall, 2 * one[0], places=3)
        self.assertAlmostEqual(queue, 2 * one[1], places=3)
        # schedule_split reads the rank count and the log interval from the server's command line
        run = lambda: {"load": 16, "launch": "a1b2c3", "map": {"seconds": {"decode": 7000.0, "warm_wait": 1000.0, "cold_prefill": 500.0,  # noqa: E731
                                                                            "thrash": 0.0, "primer": 500.0}, "share": {}, "halved": {}},
                       "hw": {"seconds": 100, "phases": {"idle": {"seconds": 8}}, "decode_by_batch": by_batch}}
        m = run()
        self.assertTrue(x.schedule_split(m, both(rank({}), rank({})), "python3 -m sglang.launch_server --tp-size 1 --dp-size 2"))
        self.assertAlmostEqual(m["map"]["split"]["stall"], 2 * one[0], places=0)
        m2 = run()
        self.assertTrue(x.schedule_split(m2, rank({}), "python3 -m sglang.launch_server --decode-log-interval 20"))
        self.assertAlmostEqual(m2["map"]["split"]["stall"], (92.0 - 36.0) / 20000 * 1000 * 6 * 20, places=0)


class Designer(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        self.env = os.environ.get("S800_DESIGN_SOURCE")
        os.environ["S800_DESIGN_SOURCE"] = "catalog"
        self.saved = {k: getattr(builder, k) for k in ("line", "start_designer", "start", "promote", "offered")}
        self.calls = []
        builder.line = lambda params: {"waiting": [], "unbuilt": [], "rework": [], "building": [], "slots_free": 2}
        builder.start = lambda *a, **k: (None, builder.EMPTY)
        builder.promote = lambda params, out: self.fail("a candidate was turned into a design in the two-loop engagement")
        builder.offered = lambda params, out: None

        def designer(params, out, until, sources="", ask=None, why="", scout_report="", loss="", asks=(), to_finish=None, to_end=None):
            ids = [a["id"] for a in ([ask] if ask else []) + list(asks or [])]
            ids = list(dict.fromkeys(ids))
            row = {"design": f"designer-{len(self.calls) + 1}", "by": "designer", "role": "designer", "pid": 0, "t": time.time(),
                   "status": "ended", "ask": ids[0] if ids else None, "asks": ids or None, "why": why}
            builder.save(out, builder.started(out) + [{k: v for k, v in row.items() if v is not None}])
            self.calls.append({"ask": ids[0] if ids else None, "asks": ids, "why": why, "scout_report": scout_report, "sources": sources})
            return row, None
        builder.start_designer = designer

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(builder, k, v)
        if self.env is None:
            os.environ.pop("S800_DESIGN_SOURCE", None)
        else:
            os.environ["S800_DESIGN_SOURCE"] = self.env
        self.tmp.cleanup()

    def test_designers_that_offered_nothing_do_not_stop_the_outer_loop(self):
        # designer sessions that offered nothing, or no new profile, must not leave the outer loop idle for hours
        builder.save(self.out, [{"design": f"designer-{i}", "role": "designer", "status": "ended", "t": time.time() - 600 * i, "minutes": 45.0}
                                for i in (1, 2, 3)])
        builder.keep({}, self.out, 0, "w", time.time() + 600, stock=True)
        self.assertEqual(len(self.calls), 1, "a low catalog did not restart the designer after empty sessions")
        self.assertTrue(builder.session_failed({"type": "result", "is_error": True, "result": "payment is past due"}))
        self.assertFalse(builder.session_failed({"type": "result", "is_error": False, "result": "C4 staged"}))

    def test_an_ask_keeps_a_designer_until_answered_and_a_stall_starts_it_too(self):
        ask = {"id": "A1", "text": "decode is 80%", "signal": "map.decode", "from": "M1"}
        with mock.patch.object(builder, "alive", lambda r: True):
            builder.keep({}, self.out, 0, "w", time.time() + 600, asks=[ask])
            rows = builder.started(self.out)
            rows[-1]["status"] = "building"
            builder.save(self.out, rows)
            builder.keep({}, self.out, 0, "w", time.time() + 600, asks=[ask])
        self.assertEqual([c["ask"] for c in self.calls], ["A1"], "the same ask started a second designer while one works on it")
        rows = builder.started(self.out)
        rows[-1]["status"] = "ended"
        builder.save(self.out, rows)
        builder.keep({}, self.out, 0, "w", time.time() + 600, asks=[ask])
        self.assertEqual([c["ask"] for c in self.calls], ["A1", "A1"], "an ask its designer left unanswered was not taken again")
        builder.keep({}, self.out, 0, "w", time.time() + 600, stalled=True)
        self.assertEqual(len(self.calls), 3)
        self.assertTrue(self.calls[2]["why"].startswith("a stall"), self.calls[2])

    def test_an_ask_starts_its_designer_beside_one_refilling_the_catalog(self):
        # asks must not wait behind the low-catalog designer: otherwise the first answer can arrive ~15 minutes late,
        # and later ones hours late
        with mock.patch.object(builder, "alive", lambda r: True):
            builder.keep({}, self.out, 0, "w", time.time() + 600, stock=True)
            rows = builder.started(self.out)
            rows[-1]["status"] = "building"
            builder.save(self.out, rows)
            builder.keep({}, self.out, 0, "w", time.time() + 600, stock=True)
            self.assertEqual(len(self.calls), 1, "a second designer for a low catalog")
            builder.keep({}, self.out, 0, "w", time.time() + 600, asks=[{"id": "A1", "text": "t", "signal": "map.decode", "from": "M1"}])
        self.assertEqual([c["ask"] for c in self.calls], [None, "A1"], "an ask waited for the designer refilling the catalog")

    def test_open_asks_go_to_one_designer_and_it_needs_no_scout_of_its_own(self):
        # one designer takes all open asks, with the latest scout report: a scout and a designer per ask cost ~$13 each
        scouts = []
        saved = builder.start_scout
        builder.start_scout = lambda params, out, until: (scouts.append(1) or None, "no scout here")
        try:
            builder.save(self.out, [{"design": "scout-1", "role": "scout", "status": "ended", "t": time.time() - 900, "report": "the field: X"},
                                    {"design": "designer-0", "role": "designer", "status": "ended", "t": time.time() - 800, "minutes": 40.0}])
            asks = [{"id": f"A{i}", "text": f"loss {i}", "signal": "map.decode", "from": "M1"} for i in (1, 2, 3)]
            builder.keep({"scout": True}, self.out, 0, "w", time.time() + 600, asks=asks)
            rows = builder.started(self.out)
            rows[-1]["status"] = "building"            # it works on them: the asks are its while it does
            builder.save(self.out, rows)
            with mock.patch.object(builder, "alive", lambda r: True):
                builder.keep({"scout": True}, self.out, 0, "w", time.time() + 600, asks=asks)
        finally:
            builder.start_scout = saved
        self.assertEqual([c["asks"] for c in self.calls], [["A1", "A2", "A3"]], "the open asks did not go to one designer, once")
        self.assertEqual(scouts, [], "a scout was started for a designer answering asks")
        self.assertIn("the field: X", self.calls[0]["sources"], "the ask designer did not get the latest scout report")

    def test_a_low_catalog_starts_the_designer(self):
        builder.keep({}, self.out, 0, "w", time.time() + 600, stock=True)
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0]["why"].startswith("the catalog is low"), self.calls[0])

    def test_the_first_profile_starts_the_designer_at_once_with_the_scout_beside_it(self):
        # The designer starts once the first profile or benchmark results exist. With the scout on,
        # the first designer does not wait for a search: both start on the first profile; later designers still get the
        # scout's report first.
        saved_scout = builder.start_scout
        scouts = []

        def scout(params, out, until):
            name = f"scout-{len(scouts) + 1}"
            row = {"design": name, "by": "prior-art", "role": "scout", "pid": 0, "t": time.time(), "status": "building",
                   "report_file": str(builder.report_file(out, name))}
            builder.save(out, builder.started(out) + [row])
            scouts.append(row)
            return row, None
        builder.start_scout = scout
        try:
            made, _ = builder.keep({"scout": True}, self.out, 0, "w", time.time() + 600, stock=True, most=3)
            self.assertEqual(len(self.calls), 1, "the designer waited for a search on the first profile")
            self.assertTrue(self.calls[0]["why"].startswith("the catalog is low"), self.calls[0])
            self.assertEqual(len(scouts), 1, "no search ran beside the first designer")
            self.assertEqual([r["role"] for r in made], ["designer", "scout"])
            # the first designer is told to wait for the scout's report before its first offer
            self.assertEqual(self.calls[0]["scout_report"], str(builder.report_file(self.out, "scout-1")))
            # a later low catalog, with a designer on record: the search runs beside the designer again, not before it
            # (a scout first would put about fifteen minutes between a new profile and its designer)
            for r in builder.started(self.out):
                r["status"] = "ended"
            builder.save(self.out, [dict(r, t=r["t"] - 7200) if r["role"] == "scout" else r for r in builder.started(self.out)])
            builder.keep({"scout": True}, self.out, 0, "w", time.time() + 600, stock=True, most=3)
            self.assertEqual((len(self.calls), len(scouts)), (2, 2), "a later designer did not start with a search beside it")
            self.assertEqual(self.calls[1]["scout_report"], str(builder.report_file(self.out, "scout-2")))
            # one place left: the designer takes it, the search waits
            other = Path(self.tmp.name) / "one"
            other.mkdir()
            made, _ = builder.keep({"scout": True}, other, 0, "w", time.time() + 600, stock=True, most=1)
            self.assertEqual([r["role"] for r in made], ["designer"])
        finally:
            builder.start_scout = saved_scout

    def test_a_scouts_report_is_on_file_when_it_ends_and_codex_minutes_are_priced(self):
        # The designer waits on the report file: reap writes it from the scout's last message when the scout did not.
        log = self.out / "builders" / "scout-1.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("\n".join(json.dumps(x) for x in (
            {"type": "thread.started", "thread_id": "t"},
            {"type": "item.completed", "item": {"type": "agent_message", "text": "1. https://arxiv.org/abs/2403.02310 stall-free chunking"}},
            {"type": "turn.completed", "usage": {"input_tokens": 5}})))
        row = {"design": "scout-1", "by": "prior-art", "role": "scout", "pid": 999999999, "t": time.time() - 600, "until": 0,
               "status": "building", "out": str(log), "report_file": str(builder.report_file(self.out, "scout-1"))}
        builder.save(self.out, [row])
        saved = builder.explore
        builder.explore = lambda *a, **k: None
        try:
            ended = builder.reap({"workspace": str(self.out)}, self.out)
        finally:
            builder.explore = saved
        self.assertEqual([r["design"] for r in ended], ["scout-1"])
        self.assertIn("arxiv.org", Path(row["report_file"]).read_text())
        # Codex reports no cost: the session is priced by its minutes at the simulator's rate; the bound counts what was reported
        r = ended[0]
        self.assertEqual(r["cost_usd"], 0.0)
        self.assertEqual(r["usd_by"], "minutes")
        self.assertAlmostEqual(r["usd"], round(r["minutes"] * builder.USD_PER_MIN, 2))
        self.assertAlmostEqual(builder.USD_PER_MIN, json.loads((HERE / "hermit" / "priors.json").read_text())["cost"]["usd_per_min"])
        self.assertEqual(builder.priced({"cost_usd": 3.5, "minutes": 10}), (3.5, "reported"))

    def test_a_plateau_with_no_offer_left_is_a_stall(self):
        now = time.time()
        ms = [{"t": now - 3 * 3600 + i * 600, "gate": 1, "income": inc} for i, inc in enumerate((20.0, 24.0, 24.1, 23.9, 24.0, 24.05))]
        memory = {"measurements": ms, "offers_taken": {"C1": "P4"}}
        self.assertTrue(builder.stalled(memory, [{"id": "C1"}], now))
        self.assertFalse(builder.stalled(memory, [{"id": "C1"}, {"id": "C2"}], now), "an offer is left to take")
        ms[-1] = {"t": now - 600, "gate": 1, "income": 26.0}
        self.assertFalse(builder.stalled({"measurements": ms}, [], now), "a new best came ten minutes ago")


class ProposalPool(unittest.TestCase):
    """The offers are a pool, not a tree, evicted as a cache evicts: the proposals of less potential gain leave the pool
    first. The main agent works from at most `proposal_pool`
    offers, the highest expected gain on what binds now first; the rest are evicted from its reminders and the build
    line, stay in the record, can still be taken, and come back when their loss binds again."""
    setUpClass = TwoLoops.__dict__["setUpClass"]
    tearDownClass = TwoLoops.__dict__["tearDownClass"]
    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory

    def install_offers(self, rows):
        path = self.skills / "serving-plan" / "offers.json"
        data = json.loads(path.read_text())
        data["offers"] = [{"id": oid, "title": f"{title} ({oid})", "field": "kernel", "signal": loss, "loss": loss, "from": "M1",
                           "share": share, "gain": [lo, hi], "basis": "M1", "sources": ["https://example.org/x"], "route": "single",
                           "metric": "ms", "target": ">=3", "mechanism": f"{title} mechanism {oid}", "next": "x", "t": time.time() + i,
                           "status": "offered"} for i, (oid, title, loss, share, lo, hi) in enumerate(rows)]
        path.write_text(json.dumps(data, indent=1))
        mem = self.memory()                     # staged in the record first, as the designer files them
        mem["offers"] = [{k: v for k, v in o.items() if k != "status"} for o in data["offers"]]
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))

    def profile(self, shares, mid="M1", income=20.0):
        mem = self.memory()
        have = next((m for m in mem["measurements"] if m["id"] == mid), None)
        if have is None:
            have = {**mem["measurements"][0], "id": mid, "t": time.time(), "income": income, "kind": "config"}
            mem["measurements"].append(have)
        have["map"] = {"share": shares}
        for m in mem["measurements"]:           # what a filed run carries, for the views that read the stack
            m.setdefault("serve", f"serve.sh {m['id']}"), m.setdefault("engine", "stock"), m.setdefault("launch", f"launch {m['id']}")
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))

    def test_the_pool_keeps_the_best_evicts_the_rest_and_lets_one_back(self):
        names = ["Split decode attention", "Fused verify scorer", "Paged prefix reuse", "Graph capture for prefill", "Pinned host tier",
                 "Expert tile retune", "Chunked prefill lane", "Draft vocabulary trim"]
        rows = [(f"C{i + 1}", names[i], loss, share, lo, hi) for i, (loss, share, lo, hi) in enumerate(
            [("map.decode", 0.5, 10, 30), ("map.decode", 0.5, 8, 20), ("map.thrash", 0.2, 6, 18), ("map.cold_prefill", 0.2, 5, 15),
             ("map.thrash", 0.2, 4, 12), ("map.decode", 0.5, 3, 9), ("map.cold_prefill", 0.2, 2, 6), ("map.decode", 0.5, 1, 5)])]
        self.install_offers(rows)
        self.profile({"decode": 0.5, "thrash": 0.2, "cold_prefill": 0.2, "warm_wait": 0.1})
        live = [o["id"] for o in json.loads(self.ex("offers", "--json").stdout)["live"]]
        self.assertEqual(sorted(live, key=lambda k: int(k[1:])), ["C1", "C2", "C3", "C4", "C5", "C6"], "the pool did not keep the six best")
        said = self.ex("next").stdout
        self.assertIn("2 more evicted from the pool of 6", said)
        self.assertNotIn("C7 [", said, "an evicted offer is still in the reminder")
        cat = self.ex("catalog").stdout
        self.assertIn("Evicted from the pool of 6: C7, C8", cat)
        self.assertIn("C8 [kernel", self.ex("catalog", "--all").stdout + "", "catalog --all does not list the evicted")
        self.assertIn("Evicted from your offer pool", self.ex("catalog", "C8").stdout)
        # a kept step shrinks the thrash loss and doubles cold prefill: C3 and C5 fall below C7, which comes back
        self.profile({"decode": 0.5, "thrash": 0.02, "cold_prefill": 0.4, "warm_wait": 0.08}, mid="M2", income=24.0)
        live = [o["id"] for o in json.loads(self.ex("offers", "--json").stdout)["live"]]
        self.assertIn("C7", live, "an offer whose loss grew did not come back")
        self.assertNotIn("C3", live, "an offer whose loss a step shrank stayed in the pool")
        self.ex("now", "reading the new profile")              # a boundary keeps the evictions for the outer loop
        self.assertIn("C3", self.memory().get("evicted") or {})
        self.assertNotIn("C7", self.memory().get("evicted") or {}, "an offer back in the pool is still marked evicted")
        page = builder.held_page({"workspace": str(self.work)})
        self.assertIn("C3 [offer, evicted from the agent's pool", page)
        out = self.ex("take", "C3").stdout
        self.assertTrue(out.split()[0].startswith("P"), f"an evicted offer could not be taken: {out[:200]}")


class BuilderStopsAsItself(unittest.TestCase):
    """Two builders of one type (P6's and P7's, both sglang-engineer) are told apart by their own first prompt (the
    brief, patch and worktree), not by their type, which would send a delivered builder that stops back as the other's.
    A stopping builder that cannot be told apart is not sent back."""
    setUpClass = TwoLoops.__dict__["setUpClass"]
    tearDownClass = TwoLoops.__dict__["tearDownClass"]
    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory

    def builds(self, p7_status):
        mem = self.memory()
        now = time.time()
        mem["builders"] = {pid: {"by": "sglang-engineer", "worktree": f"/workspace/wt/{pid}", "brief": f"/workspace/explore/briefs/{pid}.md",
                                 "patch": str(self.work / f"{pid}.patch"), "t": now - 60, "started": now - 55, "status": st}
                           for pid, st in (("P6", "building"), ("P7", p7_status))}
        (self.work / "explore" / "memory.json").write_text(json.dumps(mem))

    def attempts(self, hint):
        r = subprocess.run([PY, str(self.explore), "attempts", "--by", "sglang-engineer", "--hint-stdin"], env=self.env, input=hint,
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr[-600:])
        return json.loads(r.stdout or "{}").get("design")

    def test_a_builder_is_told_apart_by_its_brief(self):
        p7 = ("Then read /workspace/explore/briefs/P7.md and do what it says; file your report when /workspace/patches/wip/P7.patch is "
              "delivered.")
        self.builds("delivered")                                # P7 delivered, P6 still building
        self.assertIsNone(self.attempts(p7), "P7's builder, delivered, was taken for P6's")
        self.assertIsNone(self.attempts(p7 + " Context: P6's lane needs the same flag."), "a delivered builder was taken for a design its prompt mentions")
        self.assertEqual(self.attempts("Then read /workspace/explore/briefs/P6.md and do what it says."), "P6")
        self.builds("building")                                 # both building: each by its own brief
        self.assertEqual(self.attempts(p7), "P7")
        self.assertEqual(self.attempts("work in /workspace/wt/P6 on the cold-prefill lane"), "P6")
        self.assertIsNone(self.attempts("I'm the P7 builder, not P6's"), "a message naming two designs picked one")
        self.assertIsNone(self.attempts(""), "two builders of one type were told apart by nothing")
        self.assertIsNone(self.attempts("a research question about the scheduler"), "a subagent that builds nothing was taken for a builder")

    def test_the_hook_reads_the_builder_first_prompt_from_its_transcript(self):
        hooks = load_hooks()
        session = self.work / "sess.jsonl"
        sub = self.work / "sess" / "subagents"
        sub.mkdir(parents=True, exist_ok=True)
        (sub / "agent-abc123.jsonl").write_text(json.dumps({"type": "user", "message": {"content": "read /workspace/explore/briefs/P7.md"}}) + "\n"
                                                + json.dumps({"type": "assistant", "message": {"content": "done"}}) + "\n")
        self.assertEqual(hooks.first_prompt({"agent_id": "abc123", "transcript_path": str(session)}), "read /workspace/explore/briefs/P7.md")
        self.assertEqual(hooks.first_prompt({"agent_transcript_path": str(sub / "agent-abc123.jsonl")}), "read /workspace/explore/briefs/P7.md")
        self.assertEqual(hooks.first_prompt({"agent_id": "none", "transcript_path": str(session)}), "")


class SessionEffort(unittest.TestCase):
    """Each outer-loop session runs at the effort its page's own `effort:` sets (readers and scouts at high), not at the
    engagement's effort (max)."""

    def test_the_page_decides_its_effort_and_a_reader_runs_at_high(self):
        out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, out, True)
        main = out / "main"
        (main / "agents").mkdir(parents=True)
        shutil.copy(HERE / "adapter" / "agents" / "prior-art.md", main / "agents" / "prior-art.md")
        shutil.copy(HERE / "adapter" / "agents" / "designer.md", main / "agents" / "designer.md")
        (out / "login.json").write_text("{}")                  # a stand-in: the session's home links its login, never the host's
        params = {"agent_home": str(main), "effort": "max", "workspace": str(out), "login": str(out / "login.json")}

        def effort(cmd):
            return cmd[cmd.index("--effort") + 1] if "--effort" in cmd else None
        self.assertEqual(effort(builder.role_session(params, out, "prior-art", 3, "scout-1", "p")[0]), "high", "the scout's page sets high")
        self.assertEqual(effort(builder.role_session(params, out, "designer", 3, "designer-1", "p")[0]), "max", "the designer runs at the engagement's")
        self.assertEqual(effort(builder.role_session(params, out, "designer", 3, "reader-1", "p", effort=builder.READER_EFFORT)[0]), "high")


class Preparer(unittest.TestCase):
    """The outer loop prepares the pool's top offer nobody took while its line is idle, one at a time, and files its end,
    so that a take finds a patch ready; it prepares only the top offer."""

    def test_the_idle_line_prepares_one_offer_and_its_end_is_filed(self):
        out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, out, True)
        ws = out / "ws"
        (ws / "explore").mkdir(parents=True)
        (ws / "explore" / "memory.json").write_text(json.dumps({"prepared": {}, "offers_taken": {"C1": "P3"}}))
        patch = ws / "patches" / "wip" / "C9.patch"
        calls = []

        def explore(params, *args, by=None, text=None, timeout=180):
            calls.append(args)
            if args[0] == "prepare" and "--done" not in args:
                return 0, "note\n" + json.dumps({"by": "sglang-engineer", "brief": str(out / "C9.md"), "patch": str(patch)})
            return 0, ""
        saved = (builder.explore, builder.line, builder.role_session)
        try:
            builder.explore = explore
            builder.line = lambda params: {"slots_free": 3, "offers": ["C1", "C9", "C4"], "top_offer": "C9", "unbuilt": [], "rework": [], "waiting": []}
            prompts = []
            builder.role_session = lambda params, out_, agent, usd, name, prompt, effort=None: (prompts.append(prompt) or ["sh", "-c", "sleep 30", prompt[:40]],
                                                                                   dict(os.environ))
            params = {"workspace": str(ws)}
            made, _ = builder.keep(params, out, 0, "why", time.time() + 3600, prepare=True)
            self.assertEqual([(r["design"], r["role"]) for r in made], [("C9", "preparer")], "the pool's top offer")
            # a preparer is time-boxed and reviews its own patch, instead of running to the builder's hour with reviewers
            self.assertLessEqual(made[0]["until"], time.time() + 60 * builder.PREPARE_MIN + 5, "a preparer kept the builder's hour")
            self.assertIn("start no reviewer", prompts[0])
            self.assertIn(("prepare", "C9", "--why", "prepared while the main agent measures, so that its take finds a patch"), calls)
            again, _ = builder.keep(params, out, 0, "why", time.time() + 600, prepare=True)
            self.assertEqual(again, [], "a second preparer started beside the first")
            os.killpg(int(made[0]["pid"]), 9)
            patch.parent.mkdir(parents=True)
            patch.write_text("diff\n")
            time.sleep(0.5)
            ended = builder.reap(params, out)
            self.assertEqual([(r["design"], r["status"]) for r in ended], [("C9", "delivered")])
            self.assertTrue(any(a[:2] == ("prepare", "C9") and "--done" in a for a in calls), "its end was not filed")
            # C9 is prepared and still the top: C4, below it, is not prepared; once C4 is the top, it is
            (ws / "explore" / "memory.json").write_text(json.dumps({"prepared": {"C9": {"status": "delivered"}}, "offers_taken": {"C1": "P3"}}))
            made, why = builder.start_preparer(params, out, time.time() + 3600)
            self.assertIsNone(made, "an offer below the top was prepared")
            self.assertEqual(why, "the pool's top offer is prepared or taken")
            builder.line = lambda params: {"slots_free": 3, "offers": ["C9", "C4"], "top_offer": "C4", "unbuilt": [], "rework": [], "waiting": []}
            made, _ = builder.start_preparer(params, out, time.time() + 3600)
            self.assertEqual(made["design"], "C4")
            os.killpg(int(made["pid"]), 9)
        finally:
            builder.explore, builder.line, builder.role_session = saved


class WaitsWhileOffersWait(unittest.TestCase):
    """A long wait is moved while offers wait and a place is free; re-issued, it is moved again only when the offers changed
    (were every re-issue moved, an agent could re-issue the same wait dozens of times in minutes)."""

    def test_a_reissued_wait_is_moved_again_only_for_new_offers(self):
        h = load_hooks()
        h._CLI.append((None, {"name": "claude-code"}))
        offers = ["C5", "C6"]

        def explore(*args, **kw):
            if args[0] == "line":
                return json.dumps({"slots_free": 2, "offers": list(offers), "unbuilt": [], "rework": [], "runs": 17}) if "--json" in args else "the line"
            if args[0] == "next":
                return "Next step: take C5\n\nOpen designs: ..."
            if args[0] == "policy":
                return json.dumps({"wait": 2, "idle": False})
            return ""
        wait = {"command": "wait-for file /workspace/runs/sweep-1.done --max 1500", "timeout": 1500000}
        st = {}
        with mock.patch.object(h, "explore", side_effect=explore), mock.patch.object(h, "left_s", return_value=7200):
            self.assertIsNotNone(h.wait_moved(st, "Bash", wait))
            self.assertIsNone(h.wait_moved(st, "Bash", wait), "a wait re-issued with the same offers open was moved again")
            offers.append("C11")
            self.assertIsNotNone(h.wait_moved(st, "Bash", wait), "a new offer did not move the re-issued wait")
            st["wait_moved"]["t"] -= 300
            self.assertIsNotNone(h.wait_moved(st, "Bash", wait), "the policy's own spacing no longer moves a wait")


class OuterBuildersKept(unittest.TestCase):
    """Before the finish phase the main agent may not stop a session of the outer loop."""

    def test_killing_the_outer_loops_preparer_is_refused_until_the_finish(self):
        logs = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, logs, True)
        proc = subprocess.Popen(["sh", "-c", "sleep 60", "prep C5"])
        self.addCleanup(proc.kill)
        (logs / "hermit").mkdir()
        (logs / "hermit" / "builders.json").write_text(json.dumps([
            {"design": "C5", "by": "sglang-engineer", "role": "preparer", "pid": proc.pid, "status": "building"},
            {"design": "P9", "by": "kda", "pid": 999999, "status": "delivered"}]))
        h = load_hooks()
        finish = [time.time() + 2400]
        line = lambda *a, **k: json.dumps({"finish_at": finish[0]}) if a[:2] == ("line", "--json") else ""
        with mock.patch.dict(os.environ, {"AGENT_LOGS": str(logs)}), mock.patch.object(h, "explore", side_effect=line):
            for cmd in (f"kill {proc.pid}", "pkill -f 'claude -p --agent sglang-engineer'",
                        "git -C /ref/sglang worktree remove --force /workspace/wt/C5", "rm -rf /workspace/wt/C5"):
                said = h.stops_outer_builder(cmd)
                self.assertIn("C5's session (sglang-engineer", said, cmd); self.assertIn("in 40 min", said)
            self.assertEqual(h.stops_outer_builder(f"kill {proc.pid + 100000}"), "", "another process was guarded")
            self.assertEqual(h.stops_outer_builder("rm -rf /workspace/wt/P9"), "", "an ended session's worktree was guarded")
            self.assertEqual(h.stops_outer_builder("ls /workspace/wt/C5"), "")
            # nor is the engagement declared finished before the finish phase; the harness's own checks pass
            for cmd in ('finish -m "shipped serve.sh v6"', "cd /workspace && finish --message done", "setup-check; finish"):
                self.assertIn("the finish phase begins at", h.finishes_early(cmd), cmd)
            for cmd in ("finish --check", "finish --set-aside", "cat scripts/final_cleanup.sh", "explore budget | grep finish"):
                self.assertEqual(h.finishes_early(cmd), "", cmd)
            finish[0] = time.time() - 5
            self.assertEqual(h.stops_outer_builder(f"kill {proc.pid}"), "", "in the finish phase the cleanup is the agent's")
            self.assertEqual(h.finishes_early('finish -m "done"'), "", "in the finish phase `finish` runs")
            # ... but only where it stands: one the harness would set aside (more than finish_floor_s left) is refused,
            # not taken and set aside (the finish phase is up to an hour, the floor 35 min of a 10 h run)
            with mock.patch.object(h, "deadline", return_value=time.time() + 3000), \
                    mock.patch.object(h, "finish_floor_s", return_value=2100.0):
                said = h.finishes_early('finish -m "done"')
                self.assertIn("`finish` stands only in the last 35m00s", said)
                self.assertNotIn("the finish phase begins", said)
            with mock.patch.object(h, "deadline", return_value=time.time() + 1800), \
                    mock.patch.object(h, "finish_floor_s", return_value=2100.0):
                self.assertEqual(h.finishes_early('finish -m "done"'), "", "inside the floor `finish` runs")


class DeadlineMoved(unittest.TestCase):
    """A run's deadline can be moved in place (`run.py resume RUN --extend-min N`), e.g. to give back agent time lost to a
    provider outage the clock did not stop for. The harness keeps its TASK_DEADLINE; the runner
    writes the deadline in force to $AGENT_LOGS/task-deadline, and the harness, the hooks, explore and the stream read it."""

    def test_the_harness_hooks_and_explore_read_the_moved_deadline(self):
        logs = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        work = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, logs, True)
        self.addCleanup(shutil.rmtree, work, True)
        now = int(time.time())
        env = {**os.environ, "AGENT_LOGS": str(logs), "TASK_DEADLINE": str(now + 3600), "TASK_WORKDIR": str(work),
               "SE_SCRATCH": str(work / "scratch"), "TASK_INSTRUCTION": str(work / "brief.md")}
        (work / "brief.md").write_text("brief\n")
        lib = (HERE.parent / "_lib" / "harness.sh").read_text()
        left = lib[lib.index("left() {"):lib.index("left_min()")]

        def harness_left():
            return int(subprocess.run(["bash", "-c", left + "\nleft"], env=env, capture_output=True, text=True, check=True).stdout)
        self.assertAlmostEqual(harness_left(), 3600, delta=5)
        (logs / "task-deadline").write_text(f"{now + 3600 + 1477}\n")
        self.assertAlmostEqual(harness_left(), 3600 + 1477, delta=5)

        spec = importlib.util.spec_from_file_location("hooks_deadline", HERE / "hooks.py")
        hooks = importlib.util.module_from_spec(spec)
        saved = dict(os.environ)
        try:
            os.environ.update(env)
            spec.loader.exec_module(hooks)
            self.assertAlmostEqual(hooks.left_s(), 3600 + 1477, delta=5)
        finally:
            os.environ.clear()
            os.environ.update(saved)

        explore = str(HERE / "skills" / "serving-plan" / "explore")
        subprocess.run([sys.executable, explore, "init"], env=env, capture_output=True, text=True, check=True)
        mem = json.loads((work / "explore" / "memory.json").read_text())
        self.assertEqual(int(mem["deadline"]), now + 3600 + 1477, "explore init kept TASK_DEADLINE over the moved deadline")
        (logs / "task-deadline").write_text(f"{now + 7200}\n")      # moved again after init: load() reads it
        got = subprocess.run([sys.executable, "-c", "import importlib.machinery, sys; sys.argv = ['explore']; "
                              f"m = importlib.machinery.SourceFileLoader('explore_dl', {explore!r}).load_module(); print(int(m.load()['deadline']))"],
                             env=env, capture_output=True, text=True)
        self.assertEqual(got.stdout.strip().splitlines()[-1] if got.stdout.strip() else got.stderr[-400:], str(now + 7200))


class Advise(unittest.TestCase):
    """design_source = "advise": the outer loop never holds the inner loop, since one that blocks the agent can leave it
    well below an agent working alone. A technique is taken beside an open offer (refused, it is built off the record,
    where nothing prompts measuring the patch), and an ask is filed only when an outer loop can answer it in time, with
    the agent told not to wait for it."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.skills = install(root / "inst")
        cls.explore = cls.skills / "serving-plan" / "explore"
        cls.work, cls.scratch = root / "work", root / "scratch"
        cls.work.mkdir(), cls.scratch.mkdir()
        (root / "brief.md").write_text("# Engagement brief: serve Qwen3.8-27B-FP8 on x\n")
        cls.env = {**os.environ, "TASK_WORKDIR": str(cls.work), "SE_SCRATCH": str(cls.scratch), "TASK_INSTRUCTION": str(root / "brief.md"),
                   "TASK_DEADLINE": "0", "TECHNIQUES_ROOT": str(cls.skills), "S800_DESIGN_SOURCE": "advise"}
        for k in ("S800_BUILDER", "EXPLORE_BY"):
            cls.env.pop(k, None)
        (cls.skills / "serving-plan" / "stream-trigger.json").write_text(json.dumps({"cmd": ["true"], "log": str(root / "trigger.log")}))
        cls.state = cls.skills / "serving-plan" / "stream.json"
        cls.state.write_text(json.dumps({"mode": "trigger", "open": True, "until": time.time() + 3600}))
        cls.ex("init")
        mem = json.loads((cls.work / "explore" / "memory.json").read_text())
        mem["measurements"].append({"id": "M1", "t": time.time(), "kind": "first", "point": "P1", "income": 20.0, "gate": 1, "seed": 1,
                                    "window_s": 900, "load": "c=4"})
        (cls.work / "explore" / "memory.json").write_text(json.dumps(mem))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory
    an_open_offer = TwoLoops.an_open_offer
    OFFER = TwoLoops.OFFER

    def test_1_a_technique_is_taken_beside_an_open_offer_and_cites_no_finding(self):
        name = "Split-KV decode attention and its split count"
        with self.an_open_offer():
            out = self.ex("take", name, "--gain", "3-8", "--basis", "M1: decode attention 40% of the step",
                          AGENT_CONFIG=json.dumps({"profiled_workflow": True})).stdout
        self.assertNotIn("Refused", out)
        self.assertTrue(any(q.get("from_catalog") == "technique" for q in self.memory()["points"].values()), out)

    def test_2_an_ask_is_filed_and_the_agent_is_told_not_to_wait(self):
        out = self.ex("ask", "decode is 80% of request time", "--from", "M1", "--signal", "map.decode").stdout
        self.assertIn("Do not wait for it", out)
        self.assertEqual(self.memory()["asks"][-1]["status"], "open")

    def test_3_an_ask_nothing_would_answer_is_refused(self):
        saved = self.state.read_text()
        before = len(self.memory().get("asks") or [])
        try:
            self.state.write_text(json.dumps({"mode": "trigger", "open": False, "until": time.time() + 3600}))
            r = self.ex("ask", "warm wait is 30%", "--from", "M1", "--signal", "map.warm_wait", check=False)
        finally:
            self.state.write_text(saved)
        self.assertNotEqual(r.returncode, 0, "an ask was filed with no outer loop to answer it")
        self.assertIn("No outer loop follows this engagement", r.stdout + r.stderr)
        self.assertEqual(len(self.memory().get("asks") or []), before)

    def test_4_an_ask_too_late_to_pay_is_refused(self):
        path = self.work / "explore" / "memory.json"
        saved = path.read_text()
        mem = json.loads(saved)
        mem["deadline"] = time.time() + 100 * 60          # before the finish phase (at most 60 min): an ask is taken
        path.write_text(json.dumps(mem))
        try:
            ok = self.ex("ask", "stall is 40%", "--from", "M1", "--signal", "map.stall", check=False)
            mem["deadline"] = time.time() + 20 * 60       # inside the finish phase: no designer starts, so no ask is taken
            path.write_text(json.dumps(mem))
            r = self.ex("ask", "thrash is 20%", "--from", "M1", "--signal", "map.thrash", check=False)
        finally:
            path.write_text(saved)
        self.assertEqual(ok.returncode, 0, "an ask 100 minutes before the end was refused: " + ok.stdout + ok.stderr)
        self.assertNotEqual(r.returncode, 0, "an ask was filed when its offer could not be built and measured in time")
        self.assertIn("Too late for an offer", r.stdout + r.stderr)

    def test_5_with_no_outer_loop_a_designer_subagents_offer_is_open_as_filed(self):
        offers = self.skills / "serving-plan" / "offers.json"
        saved, state = offers.read_text(), self.state.read_text()
        try:
            self.state.write_text(json.dumps({"mode": "trigger", "open": False, "until": time.time() + 3600}))
            out = self.ex(*self.OFFER, S800_DESIGN_SOURCE="any").stdout
            self.assertIn("is in the catalog", out)
            cid = out.split()[0]
            self.assertIn(cid, [o["id"] for o in json.loads(offers.read_text())["offers"]])
            self.assertIn(f"{cid} [kernel", self.ex("catalog", "--signal", "map.decode", S800_DESIGN_SOURCE="any").stdout)
        finally:
            offers.write_text(saved)
            self.state.write_text(state)

    def test_6_the_line_tells_the_outer_loop_how_far_the_finish_phase_is(self):
        path = self.work / "explore" / "memory.json"
        saved = path.read_text()
        mem = json.loads(saved)
        mem["deadline"] = time.time() + 5 * 3600
        path.write_text(json.dumps(mem))
        try:
            state = json.loads(self.ex("line", "--json").stdout)
        finally:
            path.write_text(saved)
        self.assertTrue(0 < state["finish_in_min"] < 300, state.get("finish_in_min"))


class UnmeasuredSwitch(unittest.TestCase):
    """After the config sprint a run that turns on a launch switch no run has measured is a probe, not tuning; a number on
    a knob is tuning, swept before or not."""

    def test_a_named_value_never_launched_is_new_and_a_number_is_not(self):
        loader = importlib.machinery.SourceFileLoader("explore_us", str(HERE / "skills" / "serving-plan" / "explore"))
        x = importlib.util.module_from_spec(importlib.util.spec_from_loader("explore_us", loader))
        loader.exec_module(x)
        mem = {"measurements": [{"id": "M1", "attempt": "reference launch --mem-fraction-static 0.85 --schedule-policy fcfs"},
                                {"id": "M2", "changed": ["--max-running-requests 8", "SGLANG_STATE_POOL=192"]}]}
        self.assertEqual(x.unmeasured_switch(mem, "stock --attention-backend fa3 at c=4"), ["--attention-backend fa3"])
        self.assertEqual(x.unmeasured_switch(mem, "--schedule-policy lpm"), ["--schedule-policy lpm"])
        self.assertEqual(x.unmeasured_switch(mem, "--enable-mixed-chunk"), ["--enable-mixed-chunk"])
        self.assertEqual(x.unmeasured_switch(mem, "--mem-fraction-static 0.88 --max-running-requests 10"), [])
        self.assertEqual(x.unmeasured_switch(mem, "--chunked-prefill-size 4096"), [], "a number on a knob never swept is still tuning")
        self.assertEqual(x.unmeasured_switch(mem, "--schedule-policy fcfs SGLANG_STATE_POOL=256"), [])
        self.assertEqual(x.unmeasured_switch(mem, "c=6 on the kept engine"), [])


class DesignerAhead(unittest.TestCase):
    """The designer's sessions in the advise mode: none that could not pay before the finish phase, and a brief that
    sends it ahead of the main agent."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, self.out, True)
        self.env = os.environ.get("S800_DESIGN_SOURCE")
        os.environ["S800_DESIGN_SOURCE"] = "advise"
        self.saved = {k: getattr(builder, k) for k in ("line", "start", "offered", "explore", "role_session", "start_scout")}
        builder.line = lambda params: {"waiting": [], "unbuilt": [], "rework": [], "building": [], "slots_free": 2}
        builder.start = lambda *a, **k: (None, builder.EMPTY)
        builder.offered = lambda params, out: None
        builder.explore = lambda params, *args, by=None, text=None, timeout=180: (0, "")
        self.prompts = []
        builder.role_session = lambda params, out_, agent, usd, name, prompt, effort=None: (self.prompts.append(prompt) or ["sh", "-c", "sleep 20; true", name],
                                                                               dict(os.environ))
        builder.start_scout = lambda params, out, until: (None, "no scout here")

    def tearDown(self):
        for r in builder.started(self.out):
            try:
                os.killpg(int(r["pid"]), 9)
            except (OSError, KeyError, ValueError):
                pass
        for k, v in self.saved.items():
            setattr(builder, k, v)
        if self.env is None:
            os.environ.pop("S800_DESIGN_SOURCE", None)
        else:
            os.environ["S800_DESIGN_SOURCE"] = self.env

    def test_designers_start_until_the_finish_phase_begins_and_never_after(self):
        # designer sessions keep starting until the finish phase begins and none start after it; a session is not
        # refused because its offer could not be built before the finish phase
        ask = {"id": "A1", "text": "decode is 80%", "signal": "map.decode", "from": "M1"}
        made, why = builder.keep({}, self.out, 0, "w", time.time() + 600, asks=[ask], to_finish=-20, to_end=40)
        self.assertEqual(made, [], "a designer started inside the finish phase")
        self.assertIn("the finish phase has begun", why)
        self.assertEqual(self.prompts, [])
        self.assertFalse(builder.designing_open(None, builder.DESIGN_LAST_MIN - 1), "no finish phase known: the last 30 minutes start none")
        self.assertTrue(builder.designing_open(None, builder.DESIGN_LAST_MIN + 1))
        (self.out / "ws" / "explore").mkdir(parents=True)
        # two minutes before the finish phase: far too late for its offer to be built before it, and it starts all the same
        made, why = builder.keep({"workspace": str(self.out / "ws")}, self.out, 0, "w", time.time() + 600, asks=[ask],
                                 to_finish=2, to_end=62, build_ok=False)
        self.assertEqual([r["role"] for r in made], ["designer"], f"no designer two minutes before the finish phase: {why}")
        self.assertIn("takes no new offer", self.prompts[-1])
        self.assertIn("The time left is never a reason to file nothing", self.prompts[-1])
        self.assertEqual(builder.waste({"freeze_at": time.time() + 600}, {"role": "designer"}, {}), "",
                         "a designer was stopped ahead of the freeze")

    def test_a_reader_reads_each_new_run_beside_the_designer_and_not_too_late(self):
        # reading runs is a short session of its own beside the designer: a designer that reads every run spends an hour
        # (~$30) on it, and the readings, more than its offers, change the agent's runs
        ws = self.out / "ws"
        (ws / "explore").mkdir(parents=True)
        os.environ["S800_DESIGN_SOURCE"] = "catalog"
        now = time.time()
        mem = {"measurements": [{"id": "M1", "gate": 1, "t": now - 600, "t_end": now - 60}, {"id": "M2", "gate": 1, "screen": True, "t": now - 30}]}
        self.assertTrue(builder.fresh_run(mem, self.out), "a counted run nobody read")
        made, why = builder.keep({"workspace": str(ws)}, self.out, 0, "w", now + 3000, read=True, stock=True, to_finish=150.0)
        self.assertEqual(sorted(r["role"] for r in made), ["designer", "reader"], why)
        reader = next(r for r in made if r["role"] == "reader")
        self.assertLessEqual(reader["until"], time.time() + 60 * builder.READER_MIN + 5, "the reader kept a designer's time")
        self.assertTrue(any("This visit is the reading alone" in x for x in self.prompts))
        self.assertTrue(any("File no offer" in x for x in self.prompts))
        self.assertFalse(builder.fresh_run(mem, self.out), "the run just read is new again")
        designer = next(r for r in made if r["role"] == "designer")
        self.assertLessEqual(designer["until"], time.time() + 60 * builder.DESIGNER_MIN + 5, "a designer kept the old hour")
        again, _ = builder.keep({"workspace": str(ws)}, self.out, 0, "w", now + 3000, read=True, to_finish=150.0)
        self.assertEqual(again, [], "a second reader started beside the first")
        other = self.out / "late"
        other.mkdir()
        made, _ = builder.keep({"workspace": str(ws)}, other, 0, "w", now + 3000, read=True, to_finish=builder.READING_NEEDS_MIN - 1)
        self.assertEqual(made, [], "a reader started with no time left for the run it asks for")
        ask = {"id": "A1", "text": "decode is 80%", "signal": "map.decode", "from": "M1"}
        made, _ = builder.keep({"workspace": str(ws)}, other, 0, "w", now + 3000, asks=[ask], to_finish=-10.0, to_end=builder.DESIGN_LAST_MIN - 5)
        self.assertEqual(made, [], "an ask that cannot be answered in time started a session")

    def test_the_first_designer_starts_at_the_engines_first_boot(self):
        # waiting for the first profile delays the first offer by most of an hour, while the boot log already supports a
        # design within minutes
        ws = self.out / "ws"
        (ws / "explore" / "servers").mkdir(parents=True)
        os.environ["S800_DESIGN_SOURCE"] = "catalog"
        self.assertFalse(builder.booted({"began": time.time() - 60}, ws / "explore", self.out), "no server has booted yet")
        # the record holds a server's log only once a run is filed: the engagement's age starts it too
        self.assertTrue(builder.booted({"began": time.time() - 60 * builder.BOOT_MIN - 5}, ws / "explore", self.out))
        (ws / "explore" / "servers" / "boot.log").write_text("x" * 5000)
        self.assertTrue(builder.booted({"began": time.time() - 60}, ws / "explore", self.out))
        made, why = builder.keep({"workspace": str(ws)}, self.out, 0, "w", time.time() + 3000, stock=True, boot=True, to_finish=200.0)
        self.assertEqual([r["role"] for r in made], ["designer"], why)
        self.assertIn("No run is measured yet", self.prompts[-1])
        self.assertIn("boot log", self.prompts[-1])
        self.assertFalse(builder.booted({}, ws / "explore", self.out), "a second boot designer would start")

    def test_on_a_new_profile_the_scout_searches_beside_the_designer_not_before_it(self):
        ws = self.out / "ws"
        (ws / "explore").mkdir(parents=True)
        builder.save(self.out, [{"design": "designer-1", "role": "designer", "status": "ended", "t": time.time() - 3000, "minutes": 30.0, "offered": 1}])
        scouts = []

        def scout(params, out, until):
            row = {"design": "scout-2", "by": "prior-art", "role": "scout", "pid": 0, "t": time.time(), "status": "ended",
                   "report_file": str(self.out / "scout-2.md")}
            scouts.append(row)
            return row, None
        builder.start_scout = scout
        made, why = builder.keep({"workspace": str(ws), "scout": True}, self.out, 0, "w", time.time() + 2400, stock=True, to_finish=150.0)
        self.assertEqual(sorted(r["role"] for r in made), ["designer", "scout"], why)
        self.assertIn("scout-2.md", self.prompts[0], "the designer was not told where the scout's report will be")

    def test_the_brief_sends_it_ahead_of_the_agent_and_gives_the_time_left(self):
        ws = self.out / "ws"
        (ws / "explore").mkdir(parents=True)
        (ws / "explore" / "memory.json").write_text(json.dumps({"points": {"P3": {"layer": "cache", "status": "open", "title": "state replay"}}}))
        builder.keep({"workspace": str(ws)}, self.out, 0, "w", time.time() + 2400, stock=True, to_finish=140.0)
        self.assertEqual(len(self.prompts), 1)
        said = self.prompts[0]
        self.assertIn("The main agent does not wait for you", said)
        self.assertIn("Designs are your work; the readings are the reader's", said)
        self.assertNotIn("It does not design: it builds only what you offer", said)
        self.assertIn("finish phase begins in about 140", said)
        self.assertIn("UTC (`date -u`)", said)
        self.assertIn("what you have not filed by then is lost", said)
        self.assertIn("P3 [cache, open] state replay", said)
        self.assertIn("what to design past", said)
        os.environ["S800_DESIGN_SOURCE"] = "catalog"
        builder.save(self.out, [])
        builder.keep({"workspace": str(ws)}, self.out, 0, "w", time.time() + 2400, stock=True, to_finish=140.0)
        self.assertIn("It does not design: it builds only what you offer", self.prompts[1])
        # no design of the agent's own in the catalog mode, the first offer due early, and no long wait for the scout
        self.assertNotIn("design of its own", self.prompts[1])
        self.assertIn(f"the first within about {builder.FIRST_OFFER_MIN:.0f} minutes", self.prompts[1])
        self.assertNotIn("before you file your first offer, wait for its report", self.prompts[1])
        builder.save(self.out, [])
        (self.out / builder.WAITS).write_text(json.dumps({"t": time.time(), "waiting": True, "blocked": True, "since": time.time() - 300,
                                                          "why": "its ask A2 (\"decode\") has waited 5 min"}))
        builder.keep({"workspace": str(ws)}, self.out, 0, "w", time.time() + 2400, stock=True, to_finish=140.0)
        self.assertIn("The main agent waits on the outer loop now", self.prompts[2])
        self.assertIn("its ask A2", self.prompts[2])


class AgentWaits(unittest.TestCase):
    """The outer loop is told when the main agent waits on it, or is about to, and its designer is reminded to answer:
    a slow outer loop is made to decide faster instead of the agent falling back to designs of its own."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, self.out, True)
        env = mock.patch.dict(os.environ, {"S800_DESIGN_SOURCE": "catalog"})
        env.start()
        self.addCleanup(env.stop)
        spec = importlib.util.spec_from_file_location(f"designer_hook_{time.time_ns()}", HERE / "hermit" / "designer_hook.py")
        self.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.hook)

    def test_1_the_wait_is_read_from_the_asks_the_offers_and_what_is_left_to_test(self):
        decode = {"signal": "map.decode", "share": 0.6, "from": "M3"}
        w = builder.agent_waits(self.out, [], [], decode, {"queue": ["P4"]}, now=1000.0)
        self.assertTrue(w["waiting"] and not w["blocked"], w)
        self.assertIn("only P4 left to test", w["why"])
        w = builder.agent_waits(self.out, [], [], decode, {"queue": []}, now=1300.0)
        self.assertTrue(w["blocked"])
        self.assertEqual(w["since"], 1000.0, "the wait's start was not kept while it lasted")
        w = builder.agent_waits(self.out, [], [{"id": "C2", "loss": "map.decode"}], decode, {"queue": []}, now=1400.0)
        self.assertFalse(w["waiting"], "an open offer on the binding loss was read as a wait")
        self.assertIsNone(w["since"])
        w = builder.agent_waits(self.out, [], [{"id": "C3", "loss": "map.queue"}], decode, {"queue": ["P4", "P5"]}, now=1500.0)
        self.assertFalse(w["waiting"], "two designs left to test were read as a wait")
        w = builder.agent_waits(self.out, [{"id": "A1", "text": "decode 60%", "t": 900.0}], [{"id": "C2", "loss": "map.decode"}], decode,
                                {"queue": ["P4", "P5"]}, now=1500.0)
        self.assertTrue(w["blocked"] and "A1" in w["why"] and "10 min" in w["why"], w)
        self.assertEqual(builder.agent_waits(self.out, [], [], decode, None, now=1600.0)["waiting"], False, "an unread line was a wait")
        with mock.patch.dict(os.environ, {"S800_DESIGN_SOURCE": "advise"}):
            self.assertEqual(builder.agent_waits(self.out, [], [], decode, {"queue": []}), {})
        self.assertEqual(json.loads((self.out / builder.WAITS).read_text())["t"], 1600.0)

    def hook_env(self, t0):
        ws = self.out / "ws"
        (ws / "explore").mkdir(parents=True, exist_ok=True)
        (ws / "explore" / "memory.json").write_text(json.dumps({"offers": [{"id": "C1", "t": t0 - 3000}]}))
        return {"S800_AGENT_WAITS": str(self.out / builder.WAITS), "S800_DESIGNER_T0": str(t0), "TASK_WORKDIR": str(ws),
                "S800_DESIGNER_STATE": str(self.out / "designer-2-reminders.json")}

    def test_2_the_designer_is_reminded_while_the_agent_waits_and_not_after_an_offer(self):
        now = time.time()
        (self.out / builder.WAITS).write_text(json.dumps({"t": now, "waiting": True, "blocked": False, "since": now - 1000,
                                                          "why": "no offer it can take acts on the binding loss, and it has only P4 left to test"}))
        with mock.patch.dict(os.environ, self.hook_env(now - 400)):
            said = self.hook.reminder(now)
            self.assertIn("the main agent is about to wait on the outer loop (17 min so far)", said)
            self.assertIn("`--from boot`", said, "before the first run the reminder did not say how to offer")
            self.assertIn("File the best offer you have worked through now", said)
            self.assertEqual(self.hook.reminder(now + 60), "", "reminded again within five minutes")
            self.assertTrue(self.hook.reminder(now + 301).startswith("Reminder 2: "))
            mem = self.out / "ws" / "explore" / "memory.json"
            mem.write_text(json.dumps({"measurements": [{"id": "M1", "gate": 1}], "offers": []}))
            self.assertNotIn("--from boot", self.hook.reminder(now + 610), "a boot offer was suggested after a run was measured")
            mem.write_text(json.dumps({"offers": [{"id": "C2", "t": now + 400}]}))
            self.assertEqual(self.hook.reminder(now + 700), "", "reminded after an offer was filed")
        # a designer that started before the wait began is told at once; one that started inside it, five minutes on
        (self.out / "designer-2-reminders.json").unlink()
        (self.out / builder.WAITS).write_text(json.dumps({"t": now, "waiting": True, "blocked": True, "since": now - 30, "why": "x"}))
        with mock.patch.dict(os.environ, self.hook_env(now - 900)):
            self.assertIn("the main agent waits on the outer loop", self.hook.reminder(now + 600))
        (self.out / "designer-2-reminders.json").unlink()
        with mock.patch.dict(os.environ, self.hook_env(now)):
            self.assertEqual(self.hook.reminder(now + 60), "", "a designer just told by its brief was reminded at once")
        (self.out / builder.WAITS).write_text(json.dumps({"t": now - 3600, "waiting": True, "since": now - 4000, "why": "x"}))
        with mock.patch.dict(os.environ, self.hook_env(now - 900)):
            self.assertEqual(self.hook.reminder(now), "", "a wait the stream read an hour ago was acted on")

    def test_3_the_hook_speaks_claude_codes_protocol_and_is_given_only_to_designers(self):
        now = time.time()
        (self.out / builder.WAITS).write_text(json.dumps({"t": now, "waiting": True, "blocked": True, "since": now - 600, "why": "its ask A1"}))
        env = {**os.environ, **self.hook_env(now - 900)}
        r = subprocess.run([sys.executable, str(HERE / "hermit" / "designer_hook.py")], input='{"tool_name": "Bash"}', env=env,
                           capture_output=True, text=True, timeout=30)
        said = json.loads(r.stdout)["hookSpecificOutput"]
        self.assertEqual(said["hookEventName"], "PostToolUse")
        self.assertIn("its ask A1", said["additionalContext"])
        r = subprocess.run([sys.executable, str(HERE / "hermit" / "designer_hook.py")], input="{}", env={**env, "S800_AGENT_WAITS": "/nonexistent"},
                           capture_output=True, text=True, timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, ""), "a missing wait file was not silent")
        params = {"backend": "claude", "workspace": str(self.out), "logs": str(self.out / "logs")}
        cmd, env = builder.role_session(params, self.out, "designer", 10, "designer-3", "p")
        self.assertIn("--settings", cmd)
        settings = json.loads(Path(cmd[cmd.index("--settings") + 1]).read_text())
        self.assertIn("designer_hook.py", settings["hooks"]["PostToolUse"][0]["hooks"][0]["command"])
        self.assertEqual((env["S800_DESIGNER_HOOKED"], env["S800_AGENT_WAITS"]), ("1", str(self.out / builder.WAITS)))
        for name, role in (("reader-1", "designer"), ("P4", "kda")):
            cmd, env = builder.role_session(params, self.out, role, 10, name, "p")
            self.assertNotIn("--settings", cmd, name)
            self.assertNotIn("S800_AGENT_WAITS", env, name)


class PageMode(unittest.TestCase):
    """The always-on page says what this engagement's loops are (page_mode.py). An engagement without an outer loop is
    not told one designs and researches for it, or it files asks nothing answers."""

    def test_each_mode_gets_its_wording_and_no_marker(self):
        sys.path.insert(0, str(HERE))
        import page_mode
        page = (HERE / "CLAUDE.md").read_text()
        got = {m: page_mode.render(page, m) for m in ("catalog", "advise", "single")}
        for m, text in got.items():
            self.assertNotIn("<!-- when:", text, m)
            self.assertNotIn("<!-- end -->", text, m)
            self.assertIn("## The loop, and the design manager that records it", text, m)
            self.assertIn("5. **Implement it with the field's skill**", text, m)
        self.assertIn("the outer loop designs, you choose", got["catalog"])
        self.assertIn("You do not create designs above config", got["catalog"])
        self.assertIn("Never wait for it", got["advise"])
        self.assertNotIn("You do not create designs above config", got["advise"])
        self.assertIn("`designer` is the outer loop's, not yours", got["advise"])
        self.assertIn("One loop, and the designs are yours", got["single"])
        for gone in ("outer loop", "explore ask", "explore take C<k>` makes your choice"):
            self.assertNotIn(gone, got["single"].split("## The loop, and the design manager")[1].split("| phase |")[0], gone)
        self.assertEqual(page_mode.mode_of("advise", False), "single")
        self.assertEqual(page_mode.mode_of("catalog", True), "catalog")
        self.assertEqual(page_mode.mode_of("any", True), "advise")


class Readings(unittest.TestCase):
    """The outer loop's reading of the engagement (the trace, the benchmark and profile results so far) reaches the main
    agent. Its designers can find, well before the agent does, that a planned check would wrongly reject a design or
    which pool is full; filed only as facts nobody shows the agent, such findings are lost."""

    @classmethod
    def setUpClass(cls):
        Advise.setUpClass.__func__(cls)
        cls.env["S800_DESIGN_SOURCE"] = "catalog"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory
    READ = ("reading", "P3's check is planned at c=5, where the state pool it frees is not the limit: the boot log puts its effect at c=8",
            "--from", "M1", "--do", "explore work P3 --try 'the same engine at c=8' --why 'R1: measured where the pool binds'", "--by", "designer")

    def test_1_only_the_outer_loop_files_one_and_it_names_its_run_and_its_action(self):
        r = self.ex(*self.READ, check=False)
        self.assertNotEqual(r.returncode, 0, "the main agent filed a reading")
        self.assertIn("a reading is the outer loop's", r.stdout + r.stderr)
        r = self.ex("reading", "something", "--from", "M9", "--do", "x", outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "a reading named a run that is not filed")
        r = self.ex("reading", "something", "--from", "M1", outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "a reading without the run or command that acts on it")
        self.assertIn("R1 filed", self.ex(*self.READ, outer=True).stdout)
        r = self.ex(*self.READ, outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "the same reading was filed twice")

    def test_2_the_agent_is_told_once_whole_and_it_stays_in_sight_until_answered(self):
        out = self.ex("now", "measuring the baseline", "--next", "the sprint").stdout
        self.assertIn("New from the outer loop, which read your runs", out)
        self.assertIn("R1 (from M1): P3's check is planned at c=5", out)
        self.assertIn("explore work P3 --try", out)
        again = self.ex("now", "still measuring", "--next", "the sprint").stdout
        self.assertNotIn("New from the outer loop, which read", again, "a reading was announced twice")
        self.assertIn("not answered yet (1): R1", again)          # in sight until answered: one line while unchanged
        self.assertIn("not answered yet (1): R1", self.ex("line").stdout)
        self.assertIn("not answered yet (1): R1", self.ex("idle").stdout)

    def test_3_its_answer_closes_it_and_the_outer_loop_reads_the_answer(self):
        r = self.ex("heed", "R1", "--why", "x", outer=True, check=False)
        self.assertNotEqual(r.returncode, 0, "the designer answered its own reading")
        self.assertIn("R1 followed", self.ex("heed", "R1", "--why", "planned M2 at c=8 on the same engine").stdout)
        self.assertNotIn("R1", self.ex("line").stdout)
        listing = self.ex("readings", outer=True).stdout
        self.assertIn("heeded: planned M2 at c=8", listing)
        self.ex("reading", "the c=8 screen is 240 s, mostly session starts: it does not show a knee", "--from", "M1", "--do", "a full window at c=8",
                outer=True)
        self.assertIn("R2 not followed", self.ex("heed", "R2", "--why", "the full window was run already", "--no").stdout)
        self.assertEqual([(r["id"], r["status"]) for r in self.memory()["readings"]], [("R1", "heeded"), ("R2", "declined")])
        self.ex("reading", "a third finding about the queue at admission", "--from", "M1", "--do", "y", outer=True)
        self.assertIn("R3 withdrawn", self.ex("reading", "--close", "R3", "--why", "M2 answered it", outer=True).stdout)

    def test_4_the_run_a_reading_asks_for_is_not_tuning_after_the_sprint(self):
        loader = importlib.machinery.SourceFileLoader("explore_rd", str(HERE / "skills" / "serving-plan" / "explore"))
        x = importlib.util.module_from_spec(importlib.util.spec_from_loader("explore_rd", loader))
        loader.exec_module(x)
        x.sprint_over, x.load_step_open, x.next_step, x.engine_now = (lambda mem: (True, "90 min")), (lambda mem: False), (lambda mem: "n"), (lambda mem: "e")
        mem = {"measurements": [{"id": "M1", "attempt": "--max-mamba-cache-size 192"}],
               "readings": [{"id": "R1", "status": "open", "text": "t", "do": "d"}, {"id": "R2", "status": "declined"}]}
        p = {"layer": "config", "title": "state slots"}
        self.assertIn("the config sprint is over", x.workflow_hold(mem, "P2", p, attempt="--max-mamba-cache-size 256"))
        self.assertEqual(x.workflow_hold(mem, "P2", p, attempt="--max-mamba-cache-size 256", reason_given="R1: the slots are full at c=8"), "")
        self.assertEqual(x.workflow_hold(mem, "P2", p, attempt="R1: --max-mamba-cache-size 256"), "")
        self.assertIn("the config sprint is over", x.workflow_hold(mem, "P2", p, attempt="x", reason_given="R2: declined"), "a declined reading opened a run")
        self.assertIn("the config sprint is over", x.workflow_hold(mem, "P2", p, attempt="x", reason_given="R7: no such reading"))


class NeverOnTheCriticalPath(unittest.TestCase):
    """The outer loop never holds the inner loop: it stays off the critical path, runs asynchronously and ahead of the
    inner loop. That is the outer loop's to keep (a designer on every open ask), not a way for the agent's own design
    in: with no offer that fits, the agent asks, and the load and the launch settings are its own meanwhile."""

    @classmethod
    def setUpClass(cls):
        Advise.setUpClass.__func__(cls)
        cls.env["S800_DESIGN_SOURCE"] = "catalog"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    ex = TwoLoops.__dict__["ex"]
    memory = TwoLoops.memory
    an_open_offer = TwoLoops.an_open_offer

    def test_1_with_no_offer_open_the_catalog_says_ask(self):
        out = self.ex("catalog", "--signal", "map.decode").stdout
        self.assertNotIn("makes it a design now", out)
        self.assertIn("explore ask", out)
        self.assertIn("They are a reference the outer loop's designer looks up", out)

    def test_2_an_open_offer_for_another_loss_does_not_let_the_agent_design(self):
        path = self.work / "explore" / "memory.json"
        saved = path.read_text()
        mem = json.loads(saved)
        mem["measurements"].append({"id": "M2", "t": time.time(), "kind": "config", "point": "P1", "income": 30.0, "gate": 1, "seed": 1,
                                    "window_s": 900, "load": "c=6", "map": {"share": {"stall": 0.5, "decode": 0.3, "queue": 0.2}}})
        path.write_text(json.dumps(mem))
        try:
            with self.an_open_offer():           # C9 acts on decode; stall binds
                r = self.ex("take", "Split-KV decode attention and its split count", "--gain", "3-8", "--basis", "M2: x", check=False)
        finally:
            path.write_text(saved)
        self.assertNotEqual(r.returncode, 0, "an open offer for another loss let the agent take a technique itself")
        self.assertIn("explore ask", r.stdout + r.stderr)


class DirectionSearchOncePerLoss(unittest.TestCase):
    """A direction review's search of the field runs once per loss, not again for each review of the same loss."""

    def test_a_loss_already_searched_is_not_searched_again(self):
        out = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
        self.addCleanup(shutil.rmtree, out, True)
        saved = builder.session
        calls = []
        builder.session = lambda params, out_, name, agent, prompt, usd: (calls.append(name) or (types.SimpleNamespace(pid=0), str(out_ / f"{name}.json")))
        try:
            pol = {"since": 1.0, "signal": "map.decode", "anchor": "M7", "share": 0.41}
            row, why = builder.start_direction_scout({}, out, time.time() + 600, pol, "decode")
            self.assertIsNotNone(row, why)
            builder.save(out, [dict(r, status="ended") for r in builder.started(out)])
            row, why = builder.start_direction_scout({}, out, time.time() + 600, {**pol, "since": 2.0, "anchor": "M9"}, "decode")
            self.assertIsNone(row)
            self.assertIn("was searched for an earlier direction review", why)
            row, why = builder.start_direction_scout({}, out, time.time() + 600, {**pol, "since": 3.0, "signal": "map.stall"}, "stall")
            self.assertIsNotNone(row, why)
        finally:
            builder.session = saved
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main(verbosity=1)
