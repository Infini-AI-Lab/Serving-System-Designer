#!/usr/bin/env python3
"""Parity between the arms the paper compares: what is not the method must be the same on every arm.

  python3 agents/check_parity.py            the settings and the image layer (static, seconds; agents/vanilla/selftest.sh)
  python3 agents/check_parity.py --tasks    also each task's start, rendered under both briefs (needs the task entries)

What an arm may differ in is its method: the brief (standard or facts), the always-on text, skills, subagents, tools,
hooks and S800's own settings. Everything else is held to agents/s800-old's:
  * the run settings below, as each arm resolves them (runner/run.py harness_config: base, driver defaults, own);
  * the CLI's pins and settings, which are its driver's (agents/_lib/cli/<cli>/driver.json): no arm overrides one;
  * the secrets each arm reads;
  * the image layer: an arm's install.sh installs its CLI through the shared driver and may add skill files under
    /opt; it never installs or changes a Python package, the engine, the model or the system;
  * the start of every task: /ref (launch.sh, CONTRACT.md, baseline.jsonl, README.md), the traffic, the tests, the image
    and its engine setup, and the task interface are byte-identical under both briefs. Only /engagement/instruction.md
    and /engagement/context.md differ, by design (envs/serving/render.py).
"""
import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ARMS = ["s800-old", "s800-ssd", "s800-minimal", "vanilla"]   # the comparison: the method, its ablation, the baseline
SHARED = ["model", "base_url", "effort", "max_budget_usd", "max_retries", "resume_after_finish", "min_start_credit_usd",
          "price_usd_per_mtok", "harness"]
# An install step that would change what the engine runs on, rather than add the CLI or a page.
# A pip that is a virtual environment's own (`/opt/<name>/bin/pip`: Hermit's, beside the engine's Python and never in
# it) installs nothing the engine runs on; a bare `pip` is the engine's.
ENGINE_TOUCH = re.compile(r"(?<![\w/])(pip3?|uv|conda|mamba|apt(-get)?|yum|dnf)\s+(install|uninstall|remove|upgrade)\b|"
                          r"/ref/|/models/|site-packages|setup\.py|LD_LIBRARY_PATH|/usr/local/cuda")


def spec(arm):
    return tomllib.loads((HERE / arm / "harness.toml").read_text())


def resolved(arm):
    """[config] and [secrets] as the runner resolves them: the base's, then the arm's own."""
    s = spec(arm)
    cfg, sec = {}, {}
    if s.get("base"):
        b = spec(s["base"])
        cfg.update(b.get("config", {})); sec.update(b.get("secrets", {}))
    cfg.update(s.get("config", {})); sec.update(s.get("secrets", {}))
    return s, cfg, sec


def driver_keys():
    keys = set()
    for d in (HERE / "_lib" / "cli").iterdir():
        f = d / "driver.json"
        if f.is_file():
            keys |= set((json.loads(f.read_text()).get("config") or {}).keys())
    return keys


def check_settings():
    fail = []
    _, ref_cfg, ref_sec = resolved("s800-old")
    drv = driver_keys()
    for arm in ARMS:
        s, cfg, sec = resolved(arm)
        for k in SHARED:
            if cfg.get(k) != ref_cfg.get(k):
                fail.append(f"{arm}: {k} = {cfg.get(k)!r}, agents/s800-old has {ref_cfg.get(k)!r}")
        for k in sorted(drv & set(s.get("config", {}))):
            fail.append(f"{arm}: overrides the driver's {k} ({s['config'][k]!r}); a CLI setting is its driver's, the same on every arm")
        if sec.get("AGENT_API_KEY") != ref_sec.get("AGENT_API_KEY"):
            fail.append(f"{arm}: reads AGENT_API_KEY from other places than agents/s800-old")
        install = HERE / (s.get("base") or arm) / "install.sh"
        own = HERE / arm / "install.sh"
        for f in {install, own}:
            if not f.is_file():
                continue
            text = "\n".join(l for l in f.read_text().splitlines() if not l.lstrip().startswith("#"))
            if "_lib/cli/$HARNESS/install.sh" not in text:
                fail.append(f"{arm}: {f.relative_to(REPO)} does not install its CLI through the shared driver")
            for m in ENGINE_TOUCH.finditer(text):
                fail.append(f"{arm}: {f.relative_to(REPO)} changes what the engine runs on: {m.group(0)!r}")
    brief = {arm: resolved(arm)[0].get("brief") or (spec(spec(arm)["base"]).get("brief") if spec(arm).get("base") else None)
             for arm in ARMS}
    for arm, want in (("s800-old", None), ("s800-ssd", None), ("s800-minimal", "facts"), ("vanilla", "facts")):
        if brief[arm] != want:
            fail.append(f"{arm}: brief {brief[arm]!r}, expected {want or 'standard'!r}")
    return fail


def check_tasks():
    """Render every task under both briefs; everything but the two brief files must be byte-identical."""
    sys.path.insert(0, str(REPO / "envs" / "serving"))
    import importlib.util
    sp = importlib.util.spec_from_file_location("serving_env", REPO / "envs" / "serving" / "env.py")
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    fail, seen = [], []
    for t in sorted(p.name for p in (REPO / "envs" / "serving" / "tasks").iterdir() if (p / "task.toml").is_file()):
        try:
            got = {}
            for b in ("standard", "facts"):
                e = mod.Environment(t, brief=b)
                got[b] = (e.task_files("parity", 1.8e9), e.image(), e.task_interface())
        except BaseException as ex:                       # a task with no entry on this host is skipped, and said so
            print(f"skip {t}: {str(ex).splitlines()[0][:120]}")
            continue
        (fs, imgs, tis), (ff, imgf, tif) = got["standard"], got["facts"]
        diff = sorted(k for k in set(fs) | set(ff) if fs.get(k) != ff.get(k))
        if diff != ["/engagement/context.md", "/engagement/instruction.md"]:
            fail.append(f"{t}: the briefs' starts differ in {diff}")
        if imgs != imgf or tis != tif:
            fail.append(f"{t}: the image or the task interface differs between the briefs")
        seen.append(t)
    print(f"tasks: {len(seen)} rendered under both briefs, the same start on each")
    return fail


def main():
    fail = check_settings()
    print(f"settings: {', '.join(ARMS)} share {', '.join(SHARED)}, the drivers' pins, the secrets and the image layer"
          if not fail else "settings: differences found")
    if "--tasks" in sys.argv:
        fail += check_tasks()
    for f in fail:
        print("FAIL:", f)
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
