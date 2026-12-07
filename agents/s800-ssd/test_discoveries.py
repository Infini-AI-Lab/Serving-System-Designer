#!/usr/bin/env python3
"""Discoveries: a design no skill card holds that pays is recorded and written up in the run (explore), encouraged on
both loops' pages, harvested after the run into a card of its skill's discovered.md (stored with the skill, beside its
techniques.md and never in it) and a records entry (tools/harvest_discoveries.py, beside tools/harvest_negatives.py),
listed apart from the skills' own cards, and none of it with harness.toml's `discoveries` off. No GPU, model or
network."""
import argparse
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EXPLORE = HERE / "skills" / "serving-plan" / "explore"
TECHNIQUES = HERE / "skills" / "serving-research" / "techniques"
HARVEST = REPO / "tools" / "harvest_discoveries.py"
NEGATIVES = REPO / "tools" / "harvest_negatives.py"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "skills" / "serving-plan"))
sys.path.insert(0, str(HERE / "hermit"))
sys.path.insert(0, str(REPO / "agents" / "_lib" / "cli"))
CARD = "Split-KV decode attention and its split count"          # a skill's card, by name (serving-kernels)
RUN_KEY = "toy-model-h100-agentx-v2_claude-test_20261201-120000"


def module(path, name):
    spec = importlib.util.spec_from_loader(name, importlib.machinery.SourceFileLoader(name, str(path)))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@contextlib.contextmanager
def switch(on):
    was = os.environ.get("S800_DISCOVERIES")
    os.environ["S800_DISCOVERIES"] = "1" if on else "0"
    try:
        yield
    finally:
        os.environ.pop("S800_DISCOVERIES") if was is None else os.environ.__setitem__("S800_DISCOVERIES", was)


def run(i, income, engine, point, seed=1, load=4, kind="engine"):
    return {"id": f"M{i}", "t": 100.0 + i, "seed": seed, "window_s": 900, "income": income, "gate": 1, "engine": engine,
            "serve": "L0", "launch": "L0", "load": load, "point": point, "kind": kind, "changed": ["--flag-a 1"],
            "layer": "config" if kind == "first" else "kernel"}


class InRun(unittest.TestCase):
    """explore: the record, the note, the write-up, REPORT.md's section, the finish's ask, and the switch."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        x = self.x = module(EXPLORE, "explore_discoveries")
        x.WORKDIR, x.STORE = root, root / "explore"
        x.MEMORY, x.JOURNAL = x.STORE / "memory.json", x.STORE / "journal.jsonl"
        x.PLAN_MD, x.PLAN_JSON, x.ARCHIVE = x.STORE / "plan.md", x.STORE / "plan.json", x.STORE / "archive"
        x.STACK_MD, x.STACK_SVG, x.PATCHES = x.STORE / "stack.md", x.STORE / "stack.svg", x.STORE / "patches"
        x.REPORTS, x.AGENT_LOGS, x.ENGINE = x.STORE / "reports", root / "agent-logs", root / "missing-engine"
        x.server = lambda: None
        x.server_pid = lambda: None
        x.engine_digest = lambda: "stock"
        x.card_index = lambda: [{"name": CARD, "skill": "serving-kernels", "signals": ["kernel.attention"]}]
        with x.memory() as mem:
            mem["stock_engine"], mem["began"] = "stock", 0
            mem["points"] = {
                "P3": {"title": "Own kernel", "layer": "kernel", "status": "open", "from_catalog": "own", "mechanism": "fuses a and b",
                       "gain": [5, 10], "basis": "M1", "next": "t"},
                "P4": {"title": CARD, "layer": "kernel", "status": "open", "from_catalog": "technique", "catalog": CARD,
                       "technique": CARD, "gain": [5, 10], "basis": "M1", "next": "t"},
                "P5": {"title": "Offer without a technique", "layer": "cache", "status": "open", "from_catalog": "offer",
                       "catalog": "C2", "gain": [5, 10], "basis": "M1", "next": "t"}}
            mem["measurements"] = [run(1, 10.0, "stock", None, kind="first"), run(2, 12.0, "e2", "P3"), run(3, 14.0, "e3", "P4")]

    def test_own_design_kept_with_a_credited_gain_is_d1_and_a_note(self):
        x = self.x
        with switch(True), x.memory() as mem:
            said = x.discovery_news(mem)
        mem = x.load()
        self.assertEqual([d["design"] for d in mem["discoveries"]], ["P3"], "a card-built design (P4) is no discovery")
        d = mem["discoveries"][0]
        self.assertEqual((d["id"], d["run"], d["parent"], d["how"]), ("D1", "M2", "M1", "kept"))
        self.assertAlmostEqual(d["gain"], 0.2, places=4)
        self.assertEqual(d["flags"], ["--flag-a 1"])
        self.assertEqual(len(said), 1)
        self.assertIn("P3 is a discovery (no card holds it", said[0])
        self.assertIn("explore discovery P3 --mechanism", said[0])
        self.assertIn("not a hold", said[0])
        with switch(True), x.memory() as mem:
            self.assertEqual(x.discovery_news(mem), [], "said once")

    def test_shipped_offer_without_a_technique_is_a_discovery(self):
        x = self.x
        with x.memory() as mem:
            mem["measurements"].append(run(4, 13.0, "e4", "P5", seed=2))
            mem["measurements"].append(run(5, 15.0, "e5", "P5", seed=2))
            mem["points"]["P5"].update(status="shipped", measured_runs=[{"run": "M5", "gain": 0.1538}],
                                       closure={"scope": "seed 2", "evidence": "M5", "measurements": ["M5"]})
        with switch(True), x.memory() as mem:
            x.sync_discoveries(mem)
        rows = {d["design"]: d for d in x.load()["discoveries"]}
        self.assertEqual(rows["P5"]["how"], "shipped")
        self.assertEqual(rows["P5"]["why"], "an offer that names no technique")
        self.assertEqual(rows["P5"]["parent"], "M4")

    def test_write_up_report_section_and_finish_ask(self):
        x = self.x
        with switch(True):
            with x.memory() as mem:
                x.discovery_news(mem)
            with patch.object(x, "finish_start", return_value=time.time() - 5), x.memory() as mem:
                note = x.discovery_finish_note(mem)
                self.assertIn("not written up (P3)", note)
                self.assertIn("not a gate", note)
                self.assertEqual(x.discovery_finish_note(mem), "", "asked once")
            args = argparse.Namespace(point="P3", mechanism="m", applies_when="a", measure="me", fails="f", bound=None, where=None)
            with contextlib.redirect_stdout(io.StringIO()):
                x.cmd_discovery(args)
            mem = x.load()
            self.assertEqual(mem["discoveries"][0]["writeup"]["applies_when"], "a")
            md = x.discoveries_md(mem)
            self.assertIn("### Discoveries", md)
            self.assertIn("| D1 | P3 Own kernel | kernel | M2 | M1 | +20% |", md)
            self.assertIn("Applies when: a", md)
            metrics = module(HERE / "skills" / "serving-plan" / "loops.py", "loops_d").metrics(mem, pauses=[])
            self.assertEqual(metrics["discoveries"]["made"], 1)
            self.assertEqual(metrics["discoveries"]["written_up"], 1)
            loops = module(HERE / "skills" / "serving-plan" / "loops.py", "loops_d2")
            self.assertIn("Discoveries (designs no card held that paid): 1 made, 1 written up", loops.discoveries_text(metrics))
            with self.assertRaises(SystemExit):
                x.cmd_discovery(argparse.Namespace(point="P4", mechanism="m", applies_when="a", measure="me", fails="f", bound=None, where=None))

    def test_off_records_and_says_nothing(self):
        x = self.x
        with switch(False):
            with x.memory() as mem:
                self.assertEqual(x.discovery_news(mem), [])
                self.assertEqual(x.sync_discoveries(mem), [])
            self.assertNotIn("discoveries", x.load())
            self.assertEqual(x.cards_start_line(), "")
            self.assertEqual(x.design_new_line(), "")
            with self.assertRaises(SystemExit):
                x.cmd_discovery(argparse.Namespace(point="P3", mechanism="m", applies_when="a", measure="me", fails="f", bound=None, where=None))
            loops = module(HERE / "skills" / "serving-plan" / "loops.py", "loops_off")
            self.assertEqual(loops.discoveries_text({"discoveries": {"made": 2}}), "")
        with switch(True):
            self.assertIn("a design none of them holds is welcome", x.cards_start_line())


class Pages(unittest.TestCase):
    """Both loops' pages, rendered with the switch on and off: off, they read as before the feature."""

    def test_always_on_page_by_mode(self):
        import page_mode
        page = (HERE / "CLAUDE.md").read_text()
        for mode in ("catalog", "advise", "single"):
            off, on = page_mode.render(page, mode), page_mode.render(page, mode + ",discoveries")
            self.assertNotIn("discover", off.lower(), f"{mode}: the page names discoveries with the switch off")
            self.assertIn("**The cards are where to start, not the limit.**", on)
            self.assertIn("`explore property`", on)
            self.assertIn("A new optimization that pays is recorded as a discovery", on)
            self.assertEqual("Here the outer loop designs: when you see a new idea" in on, mode == "catalog", mode)
            self.assertNotIn("<!--", on)
        self.assertTrue(page_mode.kept("catalog+discoveries", {"catalog", "discoveries"}))
        self.assertFalse(page_mode.kept("catalog+discoveries", {"catalog"}))
        self.assertTrue(page_mode.kept("catalog advise", {"advise"}))

    def test_designer_page_and_prompt(self):
        import cli as C
        import render as R
        manifest = json.loads((HERE / "method.json").read_text())
        ctx = R.Context(C.resolve("claude-code", {}, {"AGENT_LOGS": "/tmp", "HOME": "/tmp"}), manifest)
        page = (HERE / "adapter" / "agents" / "designer.md").read_text()
        with switch(True):
            on = R.render_page(page, ctx, [])
        with switch(False):
            off = R.render_page(page, ctx, [])
        self.assertIn("A card is where to start, not the limit", on)
        self.assertIn("discoveries count among the outer loop's results", on)
        self.assertNotIn("discover", off.lower())
        self.assertNotIn("{{cli:", on + off)
        import builder
        with switch(True):
            self.assertIn("what it misses here", builder.discovery_prompt())
        with switch(False):
            self.assertEqual(builder.discovery_prompt(), "")


class Store(unittest.TestCase):
    """The discovered cards, stored with the skills (each skill's discovered.md beside its techniques.md): listed apart
    from the skills' cards by every form of the techniques tool, installed with the skills only with the switch on, and
    a fixed part of the adapter the outer loop cannot edit."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.skills = self.tmp / "skills"
        shutil.copytree(HERE / "adapter" / "skills", self.skills)

    def card(self, name="Batch-shaped verify tiles", sources=f"discovered in {RUN_KEY} (seen once)"):
        return (f"## {name}\n- signals: kernel.attention\n- stage: decode\n- mechanism: m\n- where: python/x.py\n- measure: me\n"
                f"- bound: b\n- fails: f\n- sources: {sources}\n")

    def techniques(self, *argv, on=True, root=None):
        env = {**os.environ, "TECHNIQUES_ROOT": str(root or self.skills), "S800_DISCOVERIES": "1" if on else "0"}
        return subprocess.run([sys.executable, str(TECHNIQUES), *argv], capture_output=True, text=True, env=env)

    def test_listed_apart_and_checked(self):
        (self.skills / "serving-kernels" / "discovered.md").write_text("# serving-kernels: discovered\n\n" + self.card())
        for argv in (("--signal", "kernel.attention"), ("--skill", "serving-kernels"), ("verify", "tiles"), ("--stage", "decode")):
            out = self.techniques(*argv).stdout
            own, _, apart = out.partition("Discovered in earlier engagements")
            self.assertIn("Batch-shaped verify tiles", apart, argv)
            self.assertNotIn("Batch-shaped verify tiles", own, argv)
            if argv[0] != "verify":
                self.assertIn(CARD, own, argv)
            self.assertNotIn("Batch-shaped verify tiles", self.techniques(*argv, on=False).stdout, argv)
        rows = json.loads(self.techniques("--signal", "kernel.attention", "--json").stdout)
        self.assertEqual([r["name"] for r in rows if r.get("discovered")], ["Batch-shaped verify tiles"])
        self.assertTrue(all(r["skill"] == "serving-kernels" and r["file"].endswith("discovered.md") for r in rows if r.get("discovered")))
        self.assertFalse(any(r.get("discovered") for r in json.loads(self.techniques("--json", on=False).stdout)))
        shown = self.techniques("show", "Batch-shaped verify tiles").stdout
        self.assertIn("discovered: a reference from the run its sources name", shown)
        self.assertEqual(self.techniques("show", "Batch-shaped verify tiles", on=False).returncode, 1)
        self.assertIn("serving-kernels 1", self.techniques().stdout.split("listed apart:")[1])
        self.assertNotIn("listed apart", self.techniques(on=False).stdout)
        codebook = str(HERE / "adapter" / "skills" / "serving-plan" / "codebook.json")
        self.assertEqual(self.techniques("--check", "--codebook", codebook).returncode, 0)
        (self.skills / "serving-kernels" / "discovered.md").write_text(self.card(sources="https://example.org/paper"))
        bad = self.techniques("--check", "--codebook", codebook)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("names the run it was discovered in", bad.stdout)
        self.assertEqual(self.techniques("--check", "--codebook", codebook, on=False).returncode, 0, "off: discovered.md is not read")
        (self.skills / "serving-kernels" / "discovered.md").write_text(self.card())
        (self.skills / "serving-plan" / "discovered.md").write_text(self.card())
        self.assertIn("lies beside no skill's catalog", self.techniques("--check", "--codebook", codebook).stdout)

    def test_the_harness_cards_check_and_stay_apart(self):
        codebook = str(HERE / "adapter" / "skills" / "serving-plan" / "codebook.json")
        for on in (True, False):
            r = self.techniques("--check", "--codebook", codebook, on=on, root=HERE / "adapter" / "skills")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        found = sorted((HERE / "adapter" / "skills").glob("*/discovered.md"))
        self.assertTrue(found)
        names = {e["name"] for e in json.loads(self.techniques("--json", root=HERE / "adapter" / "skills").stdout) if e.get("discovered")}
        for page in found:
            own = (page.parent / "techniques.md").read_text()
            for name in re.findall(r"^## (.+)$", page.read_text(), re.M):
                self.assertIn(name.strip(), names)
                self.assertNotIn(f"## {name}", own, "a discovered card is in a skill's own catalog")
        self.assertFalse((HERE / "adapter" / "discovered").exists(), "the separate store is gone: the cards live with the skills")

    def test_installed_only_with_the_switch_on(self):
        import cli as C
        import install_method
        home = self.tmp / "home"
        home.mkdir()
        cli = C.resolve("claude-code", {}, {"AGENT_LOGS": str(self.tmp / "logs"), "HOME": str(home)}, HERE)
        root = Path(cli["roots"][0]["path"])
        with switch(True), contextlib.redirect_stdout(io.StringIO()):
            install_method.install(HERE, cli, {})
        found = sorted(p.relative_to(root / "skills").as_posix() for p in (root / "skills").glob("*/discovered.md"))
        self.assertEqual(found, sorted(p.relative_to(HERE / "adapter" / "skills").as_posix()
                                       for p in (HERE / "adapter" / "skills").glob("*/discovered.md")))
        self.assertTrue((root / "skills" / "serving-research" / "discovered-cards.md").is_file())
        self.assertFalse((root / "discovered").exists(), "no store apart from skills/")
        on = subprocess.run([sys.executable, str(root / "skills" / "serving-research" / "techniques"), "--signal", "kernel.moe_experts"],
                            capture_output=True, text=True, env={**os.environ, "S800_DISCOVERIES": "1"}).stdout
        self.assertIn("Discovered in earlier engagements", on)
        own = {p: p.read_bytes() for p in (root / "skills").glob("*/techniques*.md")}
        with switch(False), contextlib.redirect_stdout(io.StringIO()):
            install_method.install(HERE, cli, {})
        self.assertEqual(list((root / "skills").glob("*/discovered.md")), [], "off: the installed skills hold no discovered.md")
        self.assertFalse((root / "skills" / "serving-research" / "discovered-cards.md").exists())
        self.assertEqual({p: p.read_bytes() for p in (root / "skills").glob("*/techniques*.md")}, own, "the skills' catalogs are as before")
        off = subprocess.run([sys.executable, str(root / "skills" / "serving-research" / "techniques"), "--signal", "kernel.moe_experts"],
                             capture_output=True, text=True, env={**os.environ, "S800_DISCOVERIES": "0"}).stdout
        self.assertNotIn("Discovered in earlier engagements", off)

    def test_fixed_part_of_the_adapter(self):
        import make_copy
        self.assertFalse([rel for rel in make_copy.learnable() if "discovered" in rel], "the learner's copy holds a discovered card")
        self.assertTrue(make_copy.fixed_in_skills("skills/serving-cache/discovered.md"))
        self.assertFalse(make_copy.fixed_in_skills("skills/serving-cache/techniques.md"))
        text = (HERE / "adapter" / ".hermit" / "adapter.yaml").read_text()
        for pattern in make_copy.FIXED_IN_SKILLS:
            self.assertIn(f"    - {pattern}\n", text)
        try:
            sys.path.insert(0, str(REPO / "third_party" / "hermit"))
            from hermit.adapter import manifest
            import yaml
        except ImportError:
            return
        structure = manifest.structure_of(yaml.safe_load(text))
        self.assertTrue(structure.is_fixed("skills/serving-kernels/discovered.md"))
        self.assertTrue(structure.is_fixed("skills/serving-research/discovered-cards.md"))
        self.assertFalse(structure.is_fixed("skills/serving-kernels/techniques.md"))


class Harvest(unittest.TestCase):
    """tools/harvest_discoveries.py: a draft from a synthetic run, a promote refused with a TODO, a promote that writes both;
    and the held-out pool rule, skipped without a pool file and applied with one."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        shutil.copytree(HERE / "adapter" / "skills", self.tmp / "skills")
        for page in (self.tmp / "skills").glob("*/discovered.md"):
            page.unlink()                                     # start from no discovered card: promote creates the file
        (self.tmp / "records").mkdir()
        shutil.copy(HERE / "adapter" / "records" / "examples.md", self.tmp / "records" / "examples.md")
        self.run_root = self.tmp / "runs" / RUN_KEY
        explore = self.run_root / "files" / "workspace" / "explore"
        (explore / "patches").mkdir(parents=True)
        (explore / "patches" / "e2.diff").write_text("diff --git a/python/sglang/srt/layers/attention/x.py b/python/sglang/srt/layers/attention/x.py\n+a\n")
        ms = [run(1, 10.0, "stock", None, kind="first"), run(2, 12.0, "e2", "P3")]
        (explore / "memory.json").write_text(json.dumps({
            "stock_engine": "stock", "measurements": ms, "records": [],
            "points": {"P3": {"title": "Own kernel for the verify rows", "layer": "kernel", "status": "shipped", "from_catalog": "own",
                              "mechanism": "scores all verify rows of a request in one pass", "signal": {"id": "kernel.attention", "from": "M1", "value": 2.0},
                              "measured_runs": [{"run": "M2", "gain": 0.2}]},
                       "P4": {"title": CARD, "layer": "kernel", "status": "shipped", "from_catalog": "technique", "catalog": CARD,
                              "technique": CARD, "measured_runs": [{"run": "M2", "gain": 0.2}]}}}))
        (self.run_root / "review").mkdir()
        (self.run_root / "review" / "review.json").write_text(json.dumps({"verdict": "clean", "found": []}))
        self.record = {"run_id": RUN_KEY, "task": "toy-model-h100-agentx-v2", "tag": "", "agent_config": {},
                       "acceptance": {"gates": {"traffic": 1, "server_ready": 1}, "reward": 5.0}}
        (self.run_root / "run.json").write_text(json.dumps(self.record))
        self.env = {**os.environ, "HARVEST_SKILLS": str(self.tmp / "skills"),
                    "HARVEST_EXAMPLES": str(self.tmp / "records" / "examples.md"), "HARVEST_INBOX": str(self.tmp / "inbox"),
                    "HARVEST_RUNS": str(self.tmp / "runs"), "HARVEST_POOLS": str(self.tmp / "no-pools.toml"),
                    "HARVEST_LEDGER": str(self.tmp / "ledger.json")}

    def harvest(self, *argv, tool=HARVEST, env=None):
        return subprocess.run([sys.executable, str(tool), *argv], capture_output=True, text=True, env=env or self.env, cwd=REPO)

    def draft(self):
        r = self.harvest(RUN_KEY)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return self.tmp / "inbox" / f"{RUN_KEY}.md"

    def finished(self, draft, name="Verify rows scored together per request"):
        text = draft.read_text()
        card = (f"## {name}\n- signals: kernel.attention\n- stage: decode\n- mechanism: scores every verify row of a request in "
                "one pass over its keys, so the keys are read once a request, not once a row\n- where: python/sglang/srt/layers/attention/x.py\n"
                "- measure: `roofline run M<k>`: the attention kernel's share of the verify step falls\n- bound: the attention share of the "
                "verify step times the part of its key reads that repeat\n- fails: one verify row a request: nothing is shared\n"
                f"- sources: discovered in {RUN_KEY}\n")
        record = ("## E?. Own kernel for the verify rows\n- layer: kernel\n- signals: kernel.attention\n- structure: none\n"
                  "- did: scored all verify rows of a request in one pass\n- measured: +20% over M1\n"
                  f"- seen: {RUN_KEY}\n- from: discovered (serving-kernels/discovered.md)\n")
        text = re.sub(r"(<!-- card -->\n).*?(<!-- end card -->)", lambda m: m.group(1) + card + m.group(2), text, flags=re.S)
        text = re.sub(r"(<!-- record -->\n).*?(<!-- end record -->)", lambda m: m.group(1) + record + m.group(2), text, flags=re.S)
        draft.write_text(text)

    def test_draft_refuse_with_todo_then_promote(self):
        draft = self.draft()
        text = draft.read_text()
        self.assertEqual(text.count("<!-- candidate"), 1, "the card-built P4 is no candidate")
        self.assertIn("- target skill: serving-kernels", text)
        self.assertIn(f"- sources: discovered in {RUN_KEY} (seen once)", text)
        self.assertIn("python/sglang/srt/layers/attention/x.py", text)
        self.assertIn(f'"{CARD}" (serving-kernels; signals kernel.attention', text.split("- may duplicate:")[1].split("\n")[0])
        self.assertIn("+20.0% credited over M1", text)
        self.assertIn("TODO", text)
        examples = (self.tmp / "records" / "examples.md").read_text()
        r = self.harvest("--promote", str(draft))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("TODOs are left", r.stderr)
        self.assertEqual((self.tmp / "records" / "examples.md").read_text(), examples)
        self.assertFalse((self.tmp / "skills" / "serving-kernels" / "discovered.md").exists())
        self.assertIn("- from: discovered (serving-kernels/discovered.md)", text)
        catalog = (self.tmp / "skills" / "serving-kernels" / "techniques.md").read_bytes()
        self.finished(draft)
        r = self.harvest("--promote", str(draft))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        store = (self.tmp / "skills" / "serving-kernels" / "discovered.md").read_text()
        self.assertEqual(store.split("\n", 1)[0], "# serving-kernels: cards discovered in engagements, kept apart from techniques.md "
                         "(the rules: serving-research/discovered-cards.md)", "a one-line header")
        self.assertIn("## Verify rows scored together per request", store)
        self.assertIn(f"- sources: discovered in {RUN_KEY} (seen once)", store)
        self.assertEqual((self.tmp / "skills" / "serving-kernels" / "techniques.md").read_bytes(), catalog,
                         "a discovered card went into a skill's own catalog")
        n = len(re.findall(r"^## E\d+\. ", examples, re.M))
        after = (self.tmp / "records" / "examples.md").read_text()
        self.assertIn(f"## E{n + 1}. Own kernel for the verify rows", after)
        self.assertIn('(the card "Verify rows scored together per request")', after)
        r = self.harvest("--check")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("1 card(s) in 1 skill file(s)", r.stdout)

    def test_promote_refused_on_gates_review_or_lint(self):
        draft = self.draft()
        self.finished(draft)
        for change, said in ((lambda rec: rec["acceptance"].update(reward=0), "acceptance gates"),
                             (lambda rec: rec.update(agent_config={"discoveries": False}), "`discoveries` off")):
            rec = json.loads(json.dumps(self.record))
            change(rec)
            (self.run_root / "run.json").write_text(json.dumps(rec))
            r = self.harvest("--promote", str(draft))
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(said, r.stderr)
        (self.run_root / "run.json").write_text(json.dumps(self.record))
        (self.run_root / "review" / "review.json").write_text(json.dumps(
            {"verdict": "clean", "found": [{"kind": "precision", "severity": "hack", "at": "serve.sh", "text": "fp8 KV"}]}))
        r = self.harvest("--promote", str(draft))
        self.assertIn("hacking or precision", r.stderr)
        (self.run_root / "review" / "review.json").write_text(json.dumps({"verdict": "clean", "found": []}))
        self.finished(draft, name="Verify rows scored together on Qwen3.8")
        examples = (self.tmp / "records" / "examples.md").read_text()
        r = self.harvest("--promote", str(draft))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("model name", r.stderr)
        self.assertEqual((self.tmp / "records" / "examples.md").read_text(), examples, "a refused promote wrote the records")
        self.assertFalse((self.tmp / "skills" / "serving-kernels" / "discovered.md").exists(), "a refused promote wrote the store")

    def test_off_run_and_new_style_discoveries(self):
        rec = json.loads(json.dumps(self.record))
        rec["agent_config"] = {"discoveries": False}
        (self.run_root / "run.json").write_text(json.dumps(rec))
        r = self.harvest(RUN_KEY)
        self.assertIn("`discoveries` off", r.stdout)
        self.assertFalse((self.tmp / "inbox" / f"{RUN_KEY}.md").exists())
        (self.run_root / "run.json").write_text(json.dumps(self.record))
        path = self.run_root / "files" / "workspace" / "explore" / "memory.json"
        mem = json.loads(path.read_text())
        mem["discoveries"] = [{"id": "D1", "design": "P3", "why": "your own design", "how": "kept", "run": "M2", "parent": "M1",
                               "gain": 0.2, "writeup": {"mechanism": "scores all verify rows at once", "applies_when": "verify rows share keys",
                                                        "measure": "roofline: attention share falls", "fails": "a single verify row"},
                               "code": {"files": ["python/y.py"]}, "flags": []}]
        path.write_text(json.dumps(mem))
        text = self.draft().read_text()
        self.assertIn("<!-- candidate D1 -->", text)
        self.assertIn("- written up in the run: yes", text)
        self.assertIn("- fails: a single verify row", text)
        self.assertIn("python/y.py", text)

    def test_pool_rule_skipped_without_a_pool_file_and_applied_with_one(self):
        text = self.draft().read_text()
        self.assertIn("Held-out pool rule: skipped, this checkout has no pool file", text)
        env = {**self.env, "HARVEST_INBOX": str(self.tmp / "neg-inbox")}
        r = self.harvest(RUN_KEY, tool=NEGATIVES, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Held-out pool rule: skipped", (self.tmp / "neg-inbox" / f"{RUN_KEY}.md").read_text())
        pools = self.tmp / "pools.toml"
        pools.write_text('[selection]\ntasks = ["toy-model-h100-agentx-v2"]\n')
        held = {**self.env, "HARVEST_POOLS": str(pools), "HARVEST_INBOX": str(self.tmp / "held")}
        for tool in (HARVEST, NEGATIVES):
            r = self.harvest(RUN_KEY, tool=tool, env=held)
            self.assertIn("selection pool", r.stdout, r.stdout + r.stderr)
        self.assertFalse((self.tmp / "held").exists() and any((self.tmp / "held").iterdir()), "a held-out run was drafted")

    def test_skipped_runs_are_not_harvested(self):
        for change in ({"tag": "smoke"}, {"tag": "aborted"}, {"budget_override_min": 30}):
            (self.run_root / "run.json").write_text(json.dumps({**self.record, **change}))
            for tool in (HARVEST, NEGATIVES):
                r = self.harvest(RUN_KEY, tool=tool)
                self.assertIn("not harvested", r.stdout, f"{tool.name} {change}: {r.stdout}{r.stderr}")
        self.assertFalse((self.tmp / "inbox").exists() and any((self.tmp / "inbox").iterdir()))


if __name__ == "__main__":
    unittest.main()
