#!/usr/bin/env python3
"""Smoke-test the paper arm through Hermit's real Trainer and Explore's CLI, without a GPU or model."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ARM = Path(__file__).resolve().parent
S800 = ARM                          # a full agent: its own code, not s800's
sys.path.insert(0, str(S800 / "skills/serving-plan"))
import search_policy


def priors_with(root, gain_big, gain_small, name):
    """The record's priors with a direction section whose windows are given: what the step prices `focus` on."""
    data = json.loads((S800 / "hermit/priors.json").read_text())
    data["direction"] = {**(data.get("direction") or {}), "fires": 0.9, "follow": 1.0, "read_min": 10.0,
                         "to_largest": [gain_big] * 11, "smaller": [gain_small] * 11, "n": [200, 200],
                         "gains_to_largest": [gain_big] * 200, "gains_smaller": [gain_small] * 200}
    path = root / name
    path.write_text(json.dumps(data))
    return str(path)


def smoke(root):
    live, work, out = root / "live", root / "workspace", root / "hermit"
    shutil.copytree(ARM / "adapter", live)
    pol = live / "skills/serving-plan/policy.toml"
    pol.write_text(pol.read_text().replace("focus = false", "focus = true ", 1))      # as a priced step left it
    tools = live / "skills/serving-plan"
    for name in ("explore", "search_policy.py", "memory_trace.py"):
        shutil.copy2(S800 / "skills/serving-plan" / name, tools)
    ledger = work / "explore"
    ledger.mkdir(parents=True)
    command = [sys.executable, str(tools / "explore")]
    env = {**os.environ, "TASK_WORKDIR": str(work), "AGENT_LOGS": str(root / "logs"), "ENGSIM_PRIORS": priors_with(root, 0.3, 0.0, "pays.json")}
    subprocess.run([*command, "designs", "--json"], cwd=work, env=env, capture_output=True, check=True)
    now = time.time()
    points = {f"P{n}": {"title": f"test {n}", "layer": "kernel" if n < 3 else "scheduler", "status": "open",
                        "basis": "profile", "gain": [3, 6], "next": "paired test"} for n in range(1, 4)}
    memory = {"began": now - 4800, "deadline": now + 24000, "points": points, "records": [], "builders": {},
              "measurements": [{"id": "M1", "gate": 1, "income": 10.0, "seed": 1, "load": 4, "window_s": 900,
                                "kind": "first", "t": now - 4200, "completed": 100, "failed": 0}],
              "verification_history": [{"design": f"P{n}", "skill": "serving-kernels", "t": now - 1000 + n,
                                       "passed": False, "source": f"P{n}.log"} for n in (1, 2)]}
    (ledger / "memory.json").write_text(json.dumps(memory))
    stream = [sys.executable, str(S800 / "hermit/stream.py"), "--method", "first-principles",
              "--profile-focus", "True", "--model", "smoke",
              "--explore", str(ledger), "--out", str(out), "--live", str(live), "--workspace", str(work),
              "--deadline", str(int(memory["deadline"])), "--freeze-min", "1", "--cap-min", "1"]
    subprocess.run([*stream, "--arm"], cwd=work, env=env, check=True, timeout=60)
    subprocess.run([*stream, "--once"], cwd=work, env={**env, "CLAUDE_CODE_OAUTH_TOKEN": "a-lent-token", "AGENT_API_KEY": "a-key"},
                   check=True, timeout=90)
    # `sandbox.env` / `sandbox.evolver.env` filters credentials so Hermit's Evolver inherits no secret tokens.
    box = json.loads((out / "stream.yaml").read_text())["sandbox"]
    shown = box["evolver"]["env"] if "evolver" in box else box["env"]
    assert isinstance(shown, list) and not {"CLAUDE_CODE_OAUTH_TOKEN", "AGENT_API_KEY", "ANTHROPIC_API_KEY"} & set(shown), shown
    assert "TASK_WORKDIR" in shown, shown
    active = search_policy.read(live / search_policy.FILE)
    assert active["action"] == "redirect", active
    output = subprocess.run([*command, "search"], cwd=work, env=env, text=True, capture_output=True, check=True)
    assert "advises turning from serving-kernels" in output.stdout, output.stdout
    advised = subprocess.run([*command, "work", "P1", "--try", "repeat the same change"], cwd=work, env=env,
                             text=True, capture_output=True)
    # Direction priority acts as non-blocking advice rather than refusing builder windows or traffic runs.
    assert advised.returncode == 0 and "advises turning from serving-kernels" in advised.stderr, advised.stdout + advised.stderr
    assert search_policy.permitted(active, "P3", points["P3"])
    memory["verification_history"].append({"design": "P3", "skill": "serving-scheduler", "t": time.time(), "passed": True})
    (ledger / "memory.json").write_text(json.dumps(memory))
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=90)
    assert search_policy.read(live / search_policy.FILE)["action"] == "continue"
    assert "search.json" in (out / "installed.jsonl").read_text()
    memory["builders"]["P1"] = {"delivered": now - search_policy.VERIFY_AGE_S - 1}
    next_action = search_policy.choose(memory, search_policy.NORMAL, time.time())
    assert next_action["action"] == "verify" and next_action["design"] == "P1"
    (ledger / "memory.json").write_text(json.dumps(memory))
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=90)
    advised = subprocess.run([*command, "work", "P3", "--try", "open a new experiment"], cwd=work, env=env,
                             text=True, capture_output=True)
    assert advised.returncode == 0 and "advises running P1's paired check next" in advised.stderr, advised.stdout + advised.stderr
    assert "explore search --from F<k>" in advised.stderr, advised.stderr
    # Evidence that decides it without a window releases the reservation, and the next step does not renew it.
    fact = subprocess.run([*command, "fact", "P1's own pre-check is a NO-GO: 0% of prefill tokens at the usage it gates", "--from", "M1"],
                          cwd=work, env=env, text=True, capture_output=True, check=True).stdout.split()[0]
    released = subprocess.run([*command, "search", "--from", fact, "--why", "its pre-check is a NO-GO"], cwd=work, env=env,
                              text=True, capture_output=True)
    assert released.returncode == 0 and "Search priority cleared" in released.stdout, released.stdout + released.stderr
    kept = json.loads((ledger / "memory.json").read_text())
    assert "P1" in kept.get("verify_released", {}), kept.get("verify_released")
    assert search_policy.choose(kept, search_policy.read(live / search_policy.FILE), time.time())["action"] != "verify"
    subprocess.run([*command, "work", "P3", "--try", "open a new experiment"], cwd=work, env=env, text=True, capture_output=True, check=True)
    del memory["builders"]["P1"]
    memory["active"] = "P1"
    memory["verification_history"] = []
    assert search_policy.choose(memory, search_policy.NORMAL, now)["reason"] == "45 minutes without a measured result"

    # A fresh traffic profile takes precedence over an older delivered patch.
    points["P1"]["signal"] = {"id": "map.thrash", "value": 0.01, "from": "M2"}
    points["P2"]["signal"] = {"id": "kernel.attention", "value": 0.4, "stage": "decode", "from": "M2"}
    points["P3"]["signal"] = {"id": "map.decode", "value": 0.74, "from": "M2"}
    memory["loops"] = [{"id": "L1", "signal": "map.decode", "ranked": ["P3", "P2"]}]
    traffic = {**memory["measurements"][0], "id": "M2", "t": time.time(),
               "map": {"share": {"decode": 0.74, "warm_wait": 0.2, "thrash": 0.01}}}
    memory["measurements"] += [traffic, {**traffic, "id": "M3", "t": traffic["t"] + 1, "profiled": True,
                                         "map": {"share": {"cold_prefill": 0.9}}}]
    memory["builders"]["P1"] = {"delivered": now - search_policy.VERIFY_AGE_S - 1}
    assert search_policy.choose(memory, search_policy.NORMAL, time.time())["action"] == "verify"
    (ledger / "memory.json").write_text(json.dumps(memory))
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=90)
    focused = search_policy.read(live / search_policy.FILE)
    assert (focused["action"], focused["anchor"], focused["signal"], focused["share"]) == ("focus", "M2", "map.decode", 0.74)
    for pid in ("P2", "P3"):
        assert search_policy.permitted(focused, pid, points[pid])
    assert search_policy.permitted(focused, "P4", {"layer": "config"})
    assert not search_policy.permitted(focused, "P2", {**points["P2"], "signal": {**points["P2"]["signal"], "stage": "prefill"}})
    advice = subprocess.run([*command, "verify"], cwd=work, env=env, text=True, capture_output=True, check=True)
    assert "Next paired check: P3" in advice.stdout, advice.stdout
    advised = subprocess.run([*command, "work", "P1", "--try", "test queued patch"], cwd=work, env=env,
                             text=True, capture_output=True)
    assert advised.returncode == 0 and "advises map.decode" in advised.stderr, advised.stdout + advised.stderr
    allowed = subprocess.run([*command, "gpu", "--design", "P1", "--", "true"], cwd=work, env=env,
                             text=True, capture_output=True)
    assert allowed.returncode == 0, allowed.stdout + allowed.stderr      # a builder's GPU window is never refused for it

    memory["verification_history"].append({"design": "P1", "skill": "serving-kernels", "t": focused["since"] + 1,
                                           "passed": True})
    assert search_policy.active(focused, memory, focused["since"] + 2) == focused
    moved = {**traffic, "id": "M4", "t": focused["since"] + 2, "map": {"share": {"thrash": 0.62}}}
    next_focus = search_policy.choose({**memory, "measurements": [*memory["measurements"], moved]}, focused,
                                      focused["since"] + 3, use_profile=True)
    # The profile moved to the loss the waiting patch acts on: the review is withdrawn, and nothing is turned.
    assert next_focus["action"] == "continue", next_focus
    # ... and to a loss the next experiment does not act on: the review follows the profile, whichever loss it is.
    queued = {**memory, "measurements": [*memory["measurements"], {**moved, "map": {"share": {"warm_wait": 0.62, "decode": 0.2}}}]}
    next_focus = search_policy.choose(queued, focused, focused["since"] + 3, use_profile=True)
    assert (next_focus["action"], next_focus["signal"], next_focus["anchor"], next_focus["ahead"]) == ("focus", "map.warm_wait", "M4", "P1")
    # An experiment that already acts on the largest loss is left alone, however large the loss is.
    on_it = {**memory, "builders": {}, "active": "P3"}
    assert search_policy.choose(on_it, search_policy.NORMAL, time.time(), use_profile=True)["action"] == "continue"
    page = (live / search_policy.DIRECTION_FILE).read_text()
    assert "Direction review at M2" in page and "map.decode" in page and "P1" in page and "ceiling" in page, page[:400]
    assert search_policy.choose(memory, focused, focused["until"], use_profile=True)["action"] == "continue"

    memory["verification_history"].append({"design": "P3", "skill": "serving-scheduler", "t": focused["since"] + 1,
                                           "passed": False})
    assert search_policy.active(focused, memory, focused["since"] + 2)["action"] == "continue"
    (ledger / "memory.json").write_text(json.dumps(memory))
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=90)
    resumed = search_policy.read(live / search_policy.FILE)
    assert (resumed["action"], resumed["design"]) == ("verify", "P1"), resumed
    print("PASS: Hermit installed a redirect and a profile priority, and Explore enforced both until fresh evidence")


def harness_move(root, pays):
    """A step moves the harness's own policy: `focus` is priced on engsim from the record's windows and this engagement's
    own, committed by Hermit as policy.toml, and only then does a direction review hold the search."""
    live, work, out = root / "live", root / "workspace", root / "hermit"
    shutil.copytree(ARM / "adapter", live)
    tools = live / "skills/serving-plan"
    for name in ("explore", "search_policy.py", "memory_trace.py"):
        shutil.copy2(S800 / "skills/serving-plan" / name, tools)
    ledger = work / "explore"
    ledger.mkdir(parents=True)
    command = [sys.executable, str(tools / "explore")]
    env = {**os.environ, "TASK_WORKDIR": str(work), "AGENT_LOGS": str(root / "logs"),
           "ENGSIM_PRIORS": priors_with(root, 0.3 if pays else 0.03, 0.0 if pays else 0.03, "priors.json")}
    subprocess.run([*command, "designs", "--json"], cwd=work, env=env, capture_output=True, check=True)
    now = time.time()
    points = {"P1": {"title": "evict by reuse distance", "layer": "cache", "status": "open", "basis": "profile", "gain": [3, 6],
                     "next": "paired test", "signal": {"id": "map.thrash", "value": 0.03, "from": "M1"}},
              "P2": {"title": "deeper draft tree", "layer": "speculative", "status": "open", "basis": "profile", "gain": [5, 15],
                     "next": "paired test", "signal": {"id": "map.decode", "value": 0.8, "from": "M1"}}}
    share = {"decode": 0.8, "thrash": 0.03, "warm_wait": 0.1}
    memory = {"began": now - 7200, "deadline": now + 21600, "points": points, "records": [], "builders": {}, "active": "P1",
              "loops": [{"id": "L1", "signal": "map.thrash", "ranked": ["P1", "P2"]}],
              "measurements": [{"id": "M1", "gate": 1, "income": 10.0, "seed": 1, "load": 4, "window_s": 900, "kind": "first",
                                "t": now - 3600, "completed": 100, "failed": 0, "map": {"share": share}}]}
    (ledger / "memory.json").write_text(json.dumps(memory))
    stream = [sys.executable, str(S800 / "hermit/stream.py"), "--method", "first-principles", "--profile-focus", "True", "--model", "smoke",
              "--explore", str(ledger), "--out", str(out), "--live", str(live), "--workspace", str(work),
              "--deadline", str(int(memory["deadline"])), "--freeze-min", "1", "--cap-min", "1"]
    subprocess.run([*stream, "--arm"], cwd=work, env=env, check=True, timeout=60)
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=180)
    prices = [json.loads(l) for l in (out / "harness_prices.jsonl").read_text().splitlines()]
    assert prices and prices[-1]["anchor"] == "M1", prices
    focus_price = next(r for r in prices[-1]["ranked"] if r["knob"] == "focus")
    policy = (live / "skills/serving-plan/policy.toml").read_text()
    active = search_policy.read(live / search_policy.FILE)
    if pays:
        # the record says acting on the largest loss pays: the step turns direction reviews on, and the review advises the search
        assert prices[-1]["move"] and prices[-1]["move"]["to"].get("focus") is True and focus_price["end"] > 0, prices[-1]
        assert "focus = true" in policy, policy
        assert "policy.toml" in (out / "installed.jsonl").read_text()
        assert (active["action"], active["signal"]) == ("focus", "map.decode"), active
        advised = subprocess.run([*command, "work", "P1", "--try", "evict by reuse distance"], cwd=work, env=env, text=True, capture_output=True)
        assert advised.returncode == 0 and "advises map.decode" in advised.stderr, advised.stdout + advised.stderr
        shown = subprocess.run([*command, "policy"], cwd=work, env=env, text=True, capture_output=True, check=True).stdout
        assert "direction reviews are on" in shown, shown
        print(f"PASS: priced at {focus_price['end']:+.1%}, the step turned the harness's direction reviews on (policy.toml via Hermit), "
              "and explore pointed the search at the largest loss")
    else:
        # the record shows no difference: focus is priced, not taken, and no review is made however large the loss is
        assert not ((prices[-1]["move"] or {}).get("to") or {}).get("focus"), prices[-1]
        assert "focus = false" in policy, policy
        assert active.get("action") != "focus", active          # (a redirect may still write its own review page)
        refused = subprocess.run([*command, "work", "P1", "--try", "evict by reuse distance"], cwd=work, env=env, text=True, capture_output=True)
        assert "advises map.decode" not in refused.stderr, refused.stderr
        print(f"PASS: priced at {focus_price['end']:+.1%}, direction reviews stayed off and no review advised the search")
    # `explore work` starts the stream in the background (its trigger): let that run end before the folder goes
    for _ in range(240):
        if not (out / "stream.pid").exists() and not (out / "stream.lock").exists() or not any(
                "stream.py" in c for c in subprocess.run(["ps", "-eo", "cmd"], text=True, capture_output=True).stdout.splitlines() if str(out) in c):
            break
        time.sleep(0.5)


def settle(out):
    """`explore` starts the stream in the background after each call (its trigger): let that run end before the folder goes."""
    for _ in range(240):
        if not (out / "stream.pid").exists() and not (out / "stream.lock").exists() or not any(
                "stream.py" in c for c in subprocess.run(["ps", "-eo", "cmd"], text=True, capture_output=True).stdout.splitlines() if str(out) in c):
            break
        time.sleep(0.5)


def offers_reach_the_agent(root):
    """The outer loop's designer offers a design; one triggered step of the stream (Hermit's Trainer, the first-principles
    evolver) commits it into the adapter's offers.json and installs it where the agent reads it; the main agent, which may
    not create a design above config, takes it from the catalog. `--build false`: no session is started here."""
    live, work, out = root / "live", root / "workspace", root / "hermit"
    shutil.copytree(ARM / "adapter", live)
    tools = live / "skills/serving-plan"
    for name in ("explore", "search_policy.py", "memory_trace.py"):
        shutil.copy2(S800 / "skills/serving-plan" / name, tools)
    ledger = work / "explore"
    ledger.mkdir(parents=True)
    command = [sys.executable, str(tools / "explore")]
    env = {**os.environ, "TASK_WORKDIR": str(work), "AGENT_LOGS": str(root / "logs"), "S800_DESIGN_SOURCE": "catalog"}
    for k in ("S800_BUILDER", "EXPLORE_BY"):
        env.pop(k, None)
    outer = {**env, "S800_BUILDER": "designer-1", "EXPLORE_BY": "designer"}
    subprocess.run([*command, "designs", "--json"], cwd=work, env=env, capture_output=True, check=True)
    now = time.time()
    memory = {"began": now - 7200, "deadline": now + 21600, "points": {}, "records": [], "builders": {},
              "measurements": [{"id": "M1", "gate": 1, "income": 10.0, "seed": 1, "load": 4, "window_s": 900, "kind": "first",
                                "t": now - 3600, "completed": 100, "failed": 0, "map": {"share": {"decode": 0.8, "warm_wait": 0.1}}}]}
    (ledger / "memory.json").write_text(json.dumps(memory))
    stream = [sys.executable, str(S800 / "hermit/stream.py"), "--method", "first-principles", "--profile-focus", "False", "--model", "smoke",
              "--explore", str(ledger), "--out", str(out), "--live", str(live), "--workspace", str(work), "--build", "false",
              "--deadline", str(int(memory["deadline"])), "--freeze-min", "1", "--cap-min", "1"]
    # Arm the stream first (`explore ask` is refused when no outer loop is active).
    subprocess.run([*stream, "--arm"], cwd=work, env=env, check=True, timeout=60)
    subprocess.run([*command, "ask", "decode is 80% of request time", "--from", "M1", "--signal", "map.decode"], cwd=work, env=env, check=True,
                   capture_output=True)
    subprocess.run([*command, "offer", "Decode attention split by batch", "--field", "kernel", "--signal", "map.decode", "--from", "M1",
                    "--share", "0.8", "--basis", "M1: decode 80%", "--source", "https://pytorch.org/blog/flash-decoding/", "--gain", "4-12",
                    "--route", "single", "--metric", "decode ms/token", "--target", ">=5", "--mechanism", "fill the SMs at small batch",
                    "--next", "num_splits by batch", "--answers", "A1", "--by", "designer"], cwd=work, env=outer, check=True, capture_output=True)
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=180)
    offered = json.loads((live / "skills/serving-plan/offers.json").read_text())["offers"]
    assert [o["id"] for o in offered] == ["C1"] and offered[0]["answers"] == "A1", offered
    # Staged offers are committed directly on trigger (`stream.commit_offers`) without consuming stream update attempts.
    assert [o["id"] for o in json.loads((out / "laid" / "skills/serving-plan/offers.json").read_text())["offers"]] == ["C1"]
    steps = out / "hermit" / "stream" / "steps.jsonl"
    assert not steps.is_file() or not any("offered" in line for line in steps.read_text().splitlines()), "the offer took a stream step"
    subprocess.run([*stream, "--once"], cwd=work, env=env, check=True, timeout=180)
    again = json.loads((live / "skills/serving-plan/offers.json").read_text())["offers"]
    assert [o["id"] for o in again] == ["C1"], "a second trigger committed the same offer again"
    listing = subprocess.run([*command, "catalog", "--signal", "map.decode"], cwd=work, env=env, text=True, capture_output=True, check=True).stdout
    assert "C1 [kernel, serving-kernels] Decode attention split by batch" in listing and "Open asks" not in listing, listing
    took = subprocess.run([*command, "take", "C1"], cwd=work, env=env, text=True, capture_output=True, check=True).stdout
    assert "--route single" in took, took
    # In `catalog` mode, once existing offers are taken, agent-authored non-config designs remain refused and prompt `explore ask`.
    own = subprocess.run([*command, "add", "a scheduler of my own", "--layer", "scheduler", "--gain", "3-6", "--basis", "b",
                          "--next", "n"], cwd=work, env=env, text=True, capture_output=True)
    assert own.returncode != 0 and "explore ask" in own.stdout + own.stderr, own.stdout + own.stderr
    settle(out)
    print("PASS: the outer loop's designer offered a design, Hermit committed it into the design manager's catalog, and the "
          "main agent, which may not create one, took it")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        smoke(Path(temp))
    for pays in (True, False):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            harness_move(Path(temp), pays)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        offers_reach_the_agent(Path(temp))
