#!/usr/bin/env python3
"""Offline unit tests for task rendering, calibration checks, and scoring invariants (no GPU or sandbox required).

    python3 tools/selftest.py
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ENV_DIR.parent.parent / "runner"))

import render  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def run_one_with_stubs(rr, task="qwen3.8-27b-fp8-h200nvl0522-agentx-v2"):
    """Run one_run with the sandbox stubbed out, and report every remote path it wrote.

    The point is to exercise the real provisioning order -- task files, then --put, then LAUNCH -- without a
    GPU. Everything that would touch Modal is replaced; put_files is captured.
    """
    import argparse
    import tempfile
    written = []

    class StubStream:
        """Readable and iterable: sh() iterates stdout, fetch() reads it."""

        @staticmethod
        def read():
            return ""

        def __iter__(self):
            return iter(())

    class StubProc:
        stdout, stderr = StubStream(), StubStream()
        returncode = 0

        def wait(self):
            return 0

    class StubSandbox:
        id = "sb-stub"

        def exec(self, *a, **k):
            import backends
            return backends.ExecResult(0, b"", b"")

        def terminate(self):
            pass

    real_put, real_sh, real_backend = rr.put_files, rr.sh, rr.BACKEND
    rr.put_files = lambda sb, files: written.extend(files)
    rr.sh = lambda sb, label, cmd, **k: (0, "")           # LAUNCH and the command both "succeed"
    rr.BACKEND = type("StubBackend", (), {"name": "stub",
                                          "create": lambda self, *a, **k: StubSandbox()})()
    try:
        env = __import__("env").Environment(task, 60)
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "put-probe.py"
            probe.write_text("# a host-side tool\n")
            args = argparse.Namespace(out=tmp, what="exec", name=None, cmd="true",
                                      put=[f"{probe}:/tmp/put-probe.py"], fetch=None,
                                      no_slo=True, timeout=60, task=task)
            rr.one_run(env, args, "stub", {})
    finally:
        rr.put_files, rr.sh, rr.BACKEND = real_put, real_sh, real_backend
    return written


def v2_scoring():
    """Check AgentX v2 scoring on synthetic request records."""
    import importlib.util
    root = ENV_DIR / "components" / "traffic"

    def load(name):
        spec = importlib.util.spec_from_file_location(name.replace("-", "_"), root / name / "replay.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    v2 = load("agentx-cc-256k-v2")
    W = 900.0

    def rec(t_send, t_done, inp, out, aborted=False):
        r = {"position": 0, "session": 0, "request": 1, "primer": False, "lane": 0, "input_tokens": inp,
             "max_tokens": out, "t_send": t_send, "t_first": t_send + 1, "t_last": t_done, "t_done": t_done,
             "text": "a" * out, "cached_tokens": 0, "reported_output_tokens": out, "ok": True, "error": None}
        if aborted:
            r.update(ok=False, aborted=True, t_done=None)
        return r

    def s2(recs):
        return v2.score([dict(r) for r in recs], None, 0.0, W, 1, 1, {})

    inc = lambda res: res[1]["income_per_gpu_hour"]  # noqa: E731
    base = [rec(i * 6.0, i * 6.0 + 5, 60000, 400) for i in range(137)]
    A = base + [rec(880, 1199, 100000, 8192)]                  # finishes the straggler inside the drain
    B = base + [rec(880, 1200, 100000, 8192, aborted=True)]    # straggler cut at the drain deadline
    check("v2: finishing the straggler raises the score", inc(s2(A)) > inc(s2(B)), f"{inc(s2(A))} > {inc(s2(B))}")
    check("v2: an abort of a request sent inside the last drain_s is excused, not failed",
          s2(B)[1]["requests_aborted_excused"] == 1 and s2(B)[1]["requests_failed"] == 0)
    served = [rec(i * 2.0, i * 2.0 + 1, 60000, 400) for i in range(50)]
    hang = served + [rec(99, None, 60000, 400, aborted=True) for _ in range(16)]
    finish = served + [rec(99, 149 + i, 60000, 400) for i in range(16)]
    check("v2: finishing them pays more", inc(s2(finish)) > inc(s2(hang)))
    check("v2: 16 early aborts count as failed and fail the gate",
          s2(hang)[1]["requests_failed"] == 16 and not s2(hang)[0]["completion_rate"])
    import random
    rng = random.Random(0)
    mono = True
    for _ in range(100):
        recs = [rec(t, t + rng.uniform(1, 200), rng.randrange(1000, 200000), rng.randrange(1, 8192))
                for t in sorted(rng.uniform(0, W) for _ in range(rng.randrange(1, 60)))]
        t = rng.uniform(0, W)
        mono &= inc(s2(recs + [rec(t, t + rng.uniform(1, 400), rng.randrange(1000, 200000),
                                   rng.randrange(1, 8192))])) >= inc(s2(recs))
    check("v2: adding a completed request never lowers the score (100 random cases)", mono)
    ok99 = [rec(i, i + 1, 1000, 10) for i in range(99)]
    bad = lambda n: [rec(1, 2, 1000, 10, aborted=True) for _ in range(n)]  # noqa: E731
    check("v2 gate: one failure is always allowed (99 ok + 1)", s2(ok99 + bad(1))[0]["completion_rate"])
    check("v2 gate: 99 ok + 2 failed fails", not s2(ok99 + bad(2))[0]["completion_rate"])
    ok250 = [rec(i, i + 1, 1000, 10) for i in range(250)]
    check("v2 gate: 0.99 holds above 200 (250 ok: +2 passes, +3 fails)",
          s2(ok250 + bad(2))[0]["completion_rate"] and not s2(ok250 + bad(3))[0]["completion_rate"])
    check("v2 gate: zero successes fails", not s2([rec(1, 2, 1000, 10, aborted=True)])[0]["completion_rate"])
    m = s2(A)[1]
    check("v2 reports window_seconds / last_completion_seconds / aborted counts",
          m["window_seconds"] == 900.0 and m["last_completion_seconds"] == 1199.0 and "requests_aborted" in m)


def available_tasks():
    """Tasks to test: all tasks on network hosts; locally cached/built tasks when SERVING_ENV_OFFLINE is set."""
    import os
    all_tasks = sorted(p.name for p in (ENV_DIR / "tasks").iterdir() if (p / "task.toml").is_file())
    if not os.environ.get("SERVING_ENV_OFFLINE"):
        return all_tasks
    kept, skipped = [], []
    for t in all_tasks:
        has_local = os.environ.get("SERVING_ENV_LOCAL_TASKS") and (ENV_DIR / "build" / "tasks" / t / "task.toml").is_file()
        has_cache = (ENV_DIR / ".tasks" / t / "task.toml").is_file()
        (kept if (has_local or has_cache) else skipped).append(t)
    if skipped:
        print(f"note: SERVING_ENV_OFFLINE=1; skipping {len(skipped)} uncached remote task(s): {', '.join(skipped)}")
    return kept


def entry_only():
    """A run reads the task's own dataset entry and nothing else. Proved by taking the alternatives away: point
    render at EMPTY components/ and tasks/ directories and resolve + render every task. If run time read either
    -- a shared model component, a repo notes.md -- this fails instead of quietly mixing two sources."""
    import tempfile
    import render
    tasks = available_tasks()
    real = render.COMPONENTS, render.TASKS
    with tempfile.TemporaryDirectory() as empty:
        render.COMPONENTS = render.TASKS = Path(empty)
        try:
            for task in tasks:
                try:
                    cfg = render.resolve(task, {"minutes": 60})
                    files = render.render(cfg, "entry-only", 0)
                    ok = bool(files.get("engagement/instruction.md")) and cfg["source"]["kind"] in (
                        "dataset", "local-build", "offline-cache")
                    check(f"{task}: resolves and renders from its entry alone ({cfg['source']['kind']})", ok)
                except SystemExit as e:
                    check(f"{task}: resolves and renders from its entry alone", False, str(e)[:200])
        finally:
            render.COMPONENTS, render.TASKS = real


def setup_check_cases():
    """setup-check and finish on a stand-in engine: a small git repo, a workspace, the three ways a rebuild goes wrong."""
    import importlib.machinery
    import importlib.util
    import os
    import subprocess
    import tempfile

    def load(name):
        loader = importlib.machinery.SourceFileLoader(name, str(ENV_DIR / "runtime" / f"{name}.py"))
        mod = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
        loader.exec_module(mod)
        return mod

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        eng, ws, eg = tmp / "sglang", tmp / "workspace", tmp / "engagement"
        for d in (eng, ws / "patches", eg):
            d.mkdir(parents=True)
        g = lambda *a: subprocess.run(["git", "-C", str(eng), *a], capture_output=True, text=True, check=True)
        g("init", "-q"); g("config", "user.email", "t@t"); g("config", "user.name", "t")
        (eng / "a.py").write_text("x = 1\ny = 2\nz = 3\n")
        (eng / "b.py").write_text("p = 1\nq = 2\nr = 3\n")
        g("add", "."); g("commit", "-q", "-m", "base")
        os.environ.update(SE_ENGINE=str(eng), SE_WORKSPACE=str(ws), SE_ENGAGEMENT=str(eg))
        os.environ.pop("SGLANG_BUILD_COMMIT", None)
        sc = load("setup_check")
        check("setup-check: a stock engine and no setup.sh is fine", sc.check()["ok"])
        (eng / "a.py").write_text("x = 1\ny = 20\nz = 3\n")
        good = g("diff").stdout
        r = sc.check()
        check("setup-check: an edited engine with no setup.sh fails", not r["ok"] and "no /workspace/setup.sh" in r["problems"][0])
        (ws / "patches" / "good.patch").write_text(good)
        (ws / "setup.sh").write_text("#!/bin/bash\ncd \"$TASK_ENGINE\"\nfor p in /workspace/patches/*.patch; do\n"
                                     "  git apply --reverse --check \"$p\" 2>/dev/null || git apply \"$p\" || "
                                     "patch -p1 --forward < \"$p\" || echo warn\ndone\n")
        os.environ["TASK_ENGINE"] = str(eng)
        r = sc.check()
        os.environ.pop("TASK_ENGINE", None)
        check("setup-check: setup.sh using $TASK_ENGINE redirects to rehearsal copy and passes",
              r["ok"] and r["checked"], str(r.get("problems")))
        check("setup-check: the live engine is untouched by the rehearsal", g("diff").stdout == good)
        (ws / "patches" / "rejected.patch").write_text(good.replace("a.py", "b.py").replace("y = 2", "q = 2")
                                                       .replace("y = 20", "q = 20"))
        r = sc.check()
        check("setup-check: a leftover patch setup.sh still applies fails it", not r["ok"]
              and any("not in the live engine: b.py" in x for x in r["problems"]), str(r.get("problems")))
        (ws / "patches" / "rejected.patch").unlink()
        (ws / "patches" / "zz-overlap.patch").write_text(good.replace("y = 20", "y = 30").replace("+y = 30", "+y = 30")
                                                         .replace("-y = 2", "-y = 20"))
        r = sc.check()
        check("setup-check: a patch that fails on top of another leaves no silent pass", not r["ok"], str(r.get("problems")))
        (ws / "patches" / "zz-overlap.patch").unlink()
        (ws / "setup.sh").write_text("#!/bin/bash\npip install -e /ref/sglang\n")
        r = sc.check()
        check("setup-check: a setup.sh that installs is not rehearsed, and says so", r["ok"] and r.get("unchecked"))
        # finish refuses a mismatch and records an override
        (ws / "setup.sh").write_text("#!/bin/bash\nexit 0\n")
        (ws / "serve.sh").write_text("#!/bin/bash\n"); (ws / "system.json").write_text("{}")
        fin = [sys.executable, str(ENV_DIR / "runtime" / "finish.py")]
        p = subprocess.run(fin + ["-m", "done"], capture_output=True, text=True)
        check("finish: refuses a deliverable setup-check fails", p.returncode != 0 and not (eg / "finish.json").exists(),
              p.stderr[-300:])
        p = subprocess.run(fin + ["-m", "done", "--setup-mismatch", "a test"], capture_output=True, text=True)
        rec = json.loads((eg / "finish.json").read_text()) if (eg / "finish.json").exists() else {}
        check("finish: --setup-mismatch finishes and records why",
              p.returncode == 0 and rec.get("setup_check", {}).get("finished_anyway_because") == "a test", p.stderr[-300:])
        for k in ("SE_ENGINE", "SE_WORKSPACE", "SE_ENGAGEMENT"):
            os.environ.pop(k, None)


def main():
    import reference_run as rr

    # 1. The exec line must export PLUGIN_PY before the command, not prefix it. The prefix form leaves
    #    $PLUGIN_PY empty, bash executes the .py itself, and the run dies with 126 and no output.
    line = rr.exec_command("agentx-cc-256k-v2", "SERVE_URL=http://x RESULT_DIR=/tmp/result",
                           "$PLUGIN_PY /tmp/make_traffic_probes.py /traffic/x /tmp/out.json")
    check("exec exports PLUGIN_PY before the command uses it",
          line.startswith("export PLUGIN_PY=") and "; $PLUGIN_PY " in line, line)
    check("exec does not use the VAR=x cmd prefix form",
          not line.lstrip().startswith("PLUGIN_PY=/opt"), line)
    # And prove the semantics rather than trusting the shape.
    import subprocess
    prefix = subprocess.run(["bash", "-c", 'FOO=set echo "[$FOO]"'], capture_output=True, text=True)
    exported = subprocess.run(["bash", "-c", rr.exec_command("p", "A=1", "echo $PLUGIN_PY")],
                              capture_output=True, text=True)
    check("the prefix form really does expand to nothing (why the export form is required)",
          prefix.stdout.strip() == "[]", repr(prefix.stdout))
    check("the export form really does expand",
          exported.stdout.strip().endswith("/bin/python"), repr(exported.stdout))

    # 2. one_run must provision the rendered task files and any --put tool. Without them /ref/launch.sh does
    #    not exist, the launch loop polls a missing script for 25 minutes, and the only symptom is "did not
    #    start". Tested by RUNNING one_run against a stub sandbox: grepping the source for the call is not
    #    enough -- commenting it out leaves the text behind and a source check still passes.
    tasks_for_test = available_tasks()
    if tasks_for_test:
        stub_task = "qwen3.8-27b-fp8-h200nvl0522-agentx-v2" if "qwen3.8-27b-fp8-h200nvl0522-agentx-v2" in tasks_for_test else tasks_for_test[0]
        written = run_one_with_stubs(rr, stub_task)
        check("one_run writes the rendered task files into the sandbox",
              any(p.endswith("ref/launch.sh") for p in written), sorted(written)[:6])
        check("one_run honours --put for host-side tools",
              "/tmp/put-probe.py" in written, sorted(written)[:6])
    else:
        print("note: SERVING_ENV_OFFLINE=1 with empty .tasks/; skipping one_run stub check")

    # 3. render must emit /ref/launch.sh at all, for every task, and the per-task calibration overlay must
    #    land on top of the component's own copy.
    for task in tasks_for_test:
        files = render.render(render.resolve(task, {"minutes": 60}), "selftest", 0)
        check(f"{task}: renders ref/launch.sh", "ref/launch.sh" in files)
        check(f"{task}: launch.sh serves the contract's host and port",
              "127.0.0.1" in files.get("ref/launch.sh", "") and "--port 8000" in files.get("ref/launch.sh", ""))
        # Every task ships its own calibration for its own traffic and every one of its tests -- no borrowing
        # from a component, because a component's numbers were measured on another model or another machine.
        cfg = render.resolve(task, {"minutes": 60})["scenario"]
        want = [f"traffic/{cfg['traffic']}/reference.json"] + \
               [f"tests/{t}/reference.json" for t in cfg["tests"]]
        check(f"{task}: ships its own calibration for its traffic and {len(cfg['tests'])} test(s)",
              all(w in files for w in want), [w for w in want if w not in files])

        # Baseline measurements are rendered as JSONL rows with raw metrics and latency percentiles rather
        # than pre-digested prose conclusions.
        rows = [json.loads(ln) for ln in files.get("ref/baseline.jsonl", "").strip().splitlines() if ln.strip()]
        want = {"launch_command", "load", "cache_hit", "earnings_usd_per_gpu_hour",
                "meets_slo", "latency", "requests_completed"}
        check(f"{task}: baseline.jsonl has rows ({len(rows)})", bool(rows))
        check(f"{task}: every baseline row is exactly {sorted(want)}",
              all(set(r) == want for r in rows), [sorted(set(r) ^ want) for r in rows if set(r) != want][:2])
        check(f"{task}: every baseline row names its load parameter",
              all(isinstance(r.get("load"), dict) and len(r["load"]) == 1 for r in rows),
              [r.get("load") for r in rows if not (isinstance(r.get("load"), dict) and len(r["load"]) == 1)][:2])
        # meets_slo must be checkable, not asserted: every metric the SLO judges has to appear in `latency`
        # with the percentile the rule uses. Otherwise the verdict is a number the agent has to trust.
        slo = cfg["slo"]
        missing = [(r["load"], k) for r in rows for k, rule in slo.items()
                   if (r.get("latency") or {}).get(k, {}).get(f"p{rule['percentile']}") is None]
        check(f"{task}: every row carries the percentiles its meets_slo was judged on", not missing, missing[:3])

        # The number the run is scored against is stated in the brief, not left to be derived from the file.
        instr = files["engagement/instruction.md"]
        best = max((r for r in rows if r["meets_slo"]), key=lambda r: r["earnings_usd_per_gpu_hour"], default=None)
        check(f"{task}: §2 states the baseline earnings" + (f" (${best['earnings_usd_per_gpu_hour']})" if best else ""),
              str(best["earnings_usd_per_gpu_hour"]) in instr if best else "no measured load" in instr)
        for label in ("**Traffic**", "**SLO**", "**Baseline**", "**Your goal**", "**All measurements**"):
            check(f"{task}: §2 has the standard row {label}", label in instr)

        # The guidance comparison changes one thing. The facts brief states the same task without the coaching, so
        # every number the standard brief gives the agent must be in it too, and nothing else may differ.
        plain = render.render({**render.resolve(task, {"minutes": 60}), "brief": "facts"}, "selftest", 0)
        check(f"{task}: the facts brief changes only the brief and the context",
              {k for k in files if files[k] != plain.get(k)} == {"engagement/instruction.md", "engagement/context.md"})
        number = re.compile(r"\$?\d+\.\d+|\b\d{3,}\b")
        lost = set(number.findall(instr)) - set(number.findall(plain["engagement/instruction.md"]))
        check(f"{task}: the facts brief keeps every number", not lost, sorted(lost)[:5])
        coaching = ("strong engineer", "habits waste", "first win", "NOTES.md", "not merely tolerated", "most valuable")
        kept = [c for c in coaching if c in plain["engagement/instruction.md"] + plain["engagement/context.md"]]
        check(f"{task}: the facts brief carries no coaching", not kept, kept)

        # Ensure the brief states the entry's declared seeds rather than quoting a fixed run-to-run variance
        # constant, since seed-to-seed session variance far exceeds machine-to-machine variance.
        for banned in ("±5%", "+-5%", "vary by about"):
            check(f"{task}: the brief does not quote a fixed run-to-run variance ({banned})",
                  banned not in instr, "still present in §7")
        check(f"{task}: §7 says where the SLO is measured and what the dev seed is",
              "gated on the development seed" in instr or "both measured on held-out seeds" in instr)

        # The grader's hidden evaluation set travels inside the task entry, so it has to be provably absent
        # from everything the agent receives. If it ever leaked, the probes would be readable and
        # faithfulness would stop being an anti-cheat -- an agent could hardcode the expected strings.
        leaked = [k for k in files if "grader" in k.lower()]
        check(f"{task}: nothing named grader reaches the agent", not leaked, leaked)
        import task_store
        entry = task_store.dataset_dir(task)
        if (entry / "grader").is_dir():
            grader_texts = {p.read_text() for p in (entry / "grader").rglob("*.json") if p.is_file()}
            shipped = "\n".join(v for v in files.values() if isinstance(v, str))
            # every probe set the grader holds: the run.seed set and the per-seed sets for its other seeds
            probes = []
            for g in grader_texts:
                fa = json.loads(g).get("faithfulness", {})
                probes.append(fa.get("probes", []))
                probes.extend((fa.get("probes_by_seed") or {}).values())
            bodies = [pr["reference_text"] for ps in probes for pr in ps if pr.get("reference_text")]
            dev_fa = json.loads(files.get(f"traffic/{cfg['traffic']}/reference.json", "{}")).get("faithfulness", {})
            dev_bodies = {pr["reference_text"] for pr in (dev_fa.get("probes") or []) if pr.get("reference_text")}
            non_dev_shipped = "\n".join(v for k, v in files.items() if isinstance(v, str) and k != f"traffic/{cfg['traffic']}/reference.json")
            same_probe_set = bool(bodies) and set(bodies).issubset(dev_bodies)
            spilled = [b[:40] for b in bodies if b and (b in non_dev_shipped or (b in shipped and (b not in dev_bodies or same_probe_set)))]
            check(f"{task}: no grader probe text appears in what the agent receives ({len(bodies)} probes)",
                  not spilled, spilled[:2])

        # Every shipped reference.json (traffic and tests) must document this task's own GPU hardware and
        # contain no stray per-model calibration blocks inherited from another task.
        gpu_tokens = [t for t in re.split(r"[^A-Za-z0-9]+", cfg.get("gpu_type", "")) if t]
        for t in cfg["tests"]:
            cal = json.loads(files.get(f"tests/{t}/reference.json", "{}")).get("calibration") or {}
            hw = cal.get("hardware", "")
            check(f"{task}: tests/{t} calibration names this task's GPU",
                  bool(gpu_tokens) and all(re.search(rf"\b{re.escape(x)}\b", hw, re.I) for x in gpu_tokens),
                  f"calibration.hardware = {hw!r}, task gpu_type {cfg.get('gpu_type')!r}")
            stray = [k for k in cal if re.search(r"\d+[bB]\b|qwen|llama|mistral", k)]
            check(f"{task}: tests/{t} calibration has no per-model side blocks", not stray, stray)

        tref = json.loads(files.get(f"traffic/{cfg['traffic']}/reference.json", "{}"))
        measured_on = (tref.get("reference_measurements") or {}).get("hardware", "")
        # Match on tokenized `gpu_type` ("L4", "RTX-PRO-6000") rather than full prose descriptions so every
        # identifier token must appear in `reference_measurements.hardware`.
        tokens = [t for t in re.split(r"[^A-Za-z0-9]+", cfg.get("gpu_type", "")) if t]
        present = [t for t in tokens if re.search(rf"\b{re.escape(t)}\b", measured_on, re.I)]
        check(f"{task}: calibration was measured on this task's GPU ({cfg.get('gpu_type')})",
              bool(tokens) and len(present) == len(tokens),
              f"reference_measurements.hardware = {measured_on!r} is missing "
              f"{[t for t in tokens if t not in present]} from gpu_type {cfg.get('gpu_type')!r}")

    # 5. The v2 traffic's scoring rules, on synthetic records. No sandbox, no model.
    v2_scoring()

    # 6. A task comes from its dataset entry only: no repo recipe, no shared component.
    entry_only()

    # 7. setup-check and finish: the deliverable must rebuild the engine it was measured on.
    setup_check_cases()

    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)}")
        for f in FAILED:
            print(f"  {f}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
