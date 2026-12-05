#!/usr/bin/env python3
"""Stage (ii) of an engagement: the reference. The customer's command, on the latest SGLang, graded exactly as the
agent's system will be graded later -- at the load they specified and at 1.5x, 2x and 4x of it.

    python ui/reference.py --eid 20260928-101500

One sandbox per load, ONE AT A TIME: the engagement never uses more GPUs than the customer specified, and each
sandbox holds all of them. The specified load goes first (its sandbox also runs the tests), then x1.5, x2, x4:
  1. the acceptance pipeline itself, run on the reference server (`/ref/launch.sh`) instead of `/workspace/serve.sh`,
     with `/workspace/system.json` declaring that load: the traffic on every held-out grader seed. At the specified
     load only, every test too, as the reference: each test's `gate_rules.reference_runs` runs with REFERENCE_RUN=1,
     then its own calibrate.py derives the gates the optimized system will be held to (the test repos carry rules,
     not numbers: nothing in them is specific to a model). A test with fixed gates just runs.
  2. the same traffic on every development seed, with the pristine plugin and only the seed changed.

The customer then chooses the operating point -- one of these loads -- together with the SLO (the console's step
after this one), and that choice is what the entry's brief and the reward's comparison use. Every load's
measurements are kept for it: in the entry (the traffic's by_<knob> ladder), in reference_rungs.json (every seed at
every load), and as rows in state.json. Progress goes to stdout, which the console streams.
"""
import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path[:0] = [str(REPO / "envs" / "serving"), str(REPO / "envs" / "serving" / "tools"), str(REPO / "runner"),
                str(REPO), str(HERE)]

import engagement as E  # noqa: E402

SWEEP = (1.0, 1.5, 2.0, 4.0)       # multiples of the load the customer specified

PIPELINE = """
import json, sys
sys.path.insert(0, '/grader/runtime')
import pipeline
g = pipeline.run('/engagement/reference/grader', plugin_root='/grader', ref=True, mode='acceptance', parts=PARTS,
                 calibrate=True, progress=lambda p: print('PHASE grader: ' + p, flush=True))
d = pipeline.run('/engagement/reference/dev', plugin_root='/grader', parts=('traffic',), ref=True,
                 mode='acceptance', seeds=DEV_SEEDS, role='dev',
                 progress=lambda p: print('PHASE dev: ' + p, flush=True))
print('PIPELINE DONE', flush=True)
"""

LOCK = threading.Lock()


def log(msg):
    print(f"[reference {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def update_stage(eid, **kv):
    with LOCK:
        st = E.load_state(eid)
        st["stages"]["reference"].update(kv)
        E.save_state(st)


class Plan:
    """The reference's 0-100% bar. Every step it will take, in order, with a weight in minutes: the traffic's own
    window per seed, and priors for what is not known before it is measured (a server start, one test run). The
    pipeline's PHASE lines move the cursor; inside a step the bar moves with elapsed time, stopping short of the
    step's end, so it never runs ahead of what has happened."""
    START_MIN, TEST_MIN, SANDBOX_MIN, IMAGE_MIN = 3.0, 3.0, 0.5, 2.0

    def __init__(self, loads, base, traffic, tests, grader_seeds, dev_seeds, run_min, first_sandbox_min=None):
        self.steps = [(None, "image", self.IMAGE_MIN)]
        for i, x in enumerate(loads):
            sbw = first_sandbox_min if (i == 0 and first_sandbox_min) else self.SANDBOX_MIN
            st = [(x, "sandbox", sbw), (x, "grader: starting the server", self.START_MIN)]
            st += [(x, f"grader: traffic {traffic} grader-{s}", run_min) for s in grader_seeds]
            if x == base:
                for name, n in tests:
                    st += [(x, f"grader: test {name} (reference run {i}/{n})", self.TEST_MIN) for i in range(1, n + 1)]
            st += [(x, "dev: starting the server", self.START_MIN)]
            st += [(x, f"dev: traffic {traffic} dev-{s}", run_min) for s in dev_seeds]
            self.steps += st
        self.total = sum(w for _, _, w in self.steps)
        self.cur, self.t, self.best = 0, time.time(), 0.0

    def at(self, load, key):
        for i in range(self.cur, len(self.steps)):
            if self.steps[i][0] == load and self.steps[i][1] == key:
                self.cur, self.t = i, time.time()
                return

    def finish(self, load):
        """A load is over (done or failed): the cursor moves past all of its steps."""
        last = max((i for i, (x, _, _) in enumerate(self.steps) if x == load), default=self.cur)
        self.cur, self.t = max(self.cur, last + 1), time.time()          # may be len(steps): everything done

    def percent(self):
        done = sum(w for _, _, w in self.steps[:self.cur])
        inside = 0.0
        if self.cur < len(self.steps):
            w = self.steps[self.cur][2]
            inside = min(0.95, (time.time() - self.t) / 60 / w) * w if w else 0
        # never backwards: a step that ends early hands the next one a fresh clock, which must not undo what showed
        self.best = max(self.best, round(min(99.0, 100.0 * (done + inside) / self.total), 1))
        return self.best


def rung(metrics):
    from seed_calibrate import as_rung
    r = as_rung(metrics)
    for k in ("window_seconds", "last_completion_seconds", "requests_aborted", "requests_aborted_excused",
              "trajectories_started"):
        if k in metrics:
            r[k] = metrics[k]
    return r


def sweep_loads(norm):
    """The specified load and 1.5x, 2x, 4x of it: rounded for an integer knob, clamped to the traffic's range."""
    tr, w = norm["traffic"], norm["workload"]
    spec = tr["parameters"][tr["knob"]]
    out = []
    for m in SWEEP:
        x = w["load"] * m
        if spec.get("type") == "int":
            x = int(math.floor(x + 0.5))
        x = max(spec.get("min", x), min(spec.get("max", x), x))
        if x not in out:
            out.append(x)
    return out


def runs_of(result):
    return result.get("traffic_runs") or ([result["traffic"]] if result.get("traffic") else [])


LIVE = set()                        # sandboxes this process holds
STOPPING = False                    # set by Stop: no further load may start


def _terminate(signum, _frame):
    """Stop (the console's button) sends SIGTERM. Without a handler the process died outright and its sandboxes
    kept their GPUs until their own timeout. Release them, then unwind."""
    global STOPPING
    STOPPING = True
    for sb in list(LIVE):
        try:
            sb.terminate()
            log(f"sandbox {sb.id} released (stopped)")
        except Exception:  # noqa: BLE001
            pass
    try:                                # creates still in flight have no handle yet: release them by token
        from backends import daytona_backend
        daytona_backend.release_pending()
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, _terminate)
    ap = argparse.ArgumentParser()
    ap.add_argument("--eid", required=True)
    a = ap.parse_args()
    eid = a.eid
    norm = E.load_state(eid)["config"]
    task = E.task_name(eid)

    import backends as B
    import env as env_module
    from run import put_files

    env = env_module.Environment(task)
    sc = env.cfg["scenario"]
    backend = B.get_backend(None, env.backend)
    tr, w = norm["traffic"], norm["workload"]
    knob = tr["knob"]
    loads = sweep_loads(norm)
    base = loads[0]
    tests = []
    for t in norm["tests"]:
        try:
            gr = json.loads((E.entry_dir(eid) / "tests" / t["name"] / "reference.json").read_text()).get("gate_rules") or {}
        except (OSError, ValueError):
            gr = {}
        tests.append((t["name"], int(gr.get("reference_runs") or 1)))
    run_min = ((w.get("duration_s") or 600) + (tr.get("run") or {}).get("drain_s", 300)) / 60
    # On Daytona the image is built inside the first sandbox's creation (~20 min for a new SGLang base), not before.
    plan = Plan(loads, base, tr["name"], tests, w["grader_seeds"], w.get("dev_seeds") or [], run_min,
                first_sandbox_min=15.0 if backend.name == "daytona" else None)
    update_stage(eid, status="running", started=time.time(), step="building the machine", loads=loads, progress=0.0)
    log(f"reference for {sc['model_name']} on {sc['gpu_desc']} ({backend.name}), SGLang {norm['engine']['version']}")
    log(f"command: {env.cfg['reference_command']}")
    log(f"{knob} sweep {', '.join(f'{x:g}' for x in loads)} (the specified {base:g}, then x1.5, x2, x4): traffic on "
        f"grader seeds {w['grader_seeds']} and dev seeds {w['dev_seeds']} at each; tests "
        f"{', '.join(t['name'] for t in norm['tests'])} at {base:g}")

    # The bar moves while nothing else reports: the image build, a sandbox waiting for its GPU.
    ticking = threading.Event()

    def tick():
        while not ticking.wait(10):
            try:
                update_stage(eid, progress=plan.percent())
            except Exception:  # noqa: BLE001
                pass
    threading.Thread(target=tick, daemon=True).start()

    t0 = time.time()
    backend.build(env.image())
    log(f"image ready ({time.time() - t0:.0f}s)")
    plan.cur, plan.t = 1, time.time()
    acc = env.acceptance()
    timeout = acc["timeout_s"] + 3 * 3600
    task_files = env.task_files(f"ref-{eid}", time.time())

    # Never more GPUs than the customer specified: every sandbox takes all sc["gpus"] of them, so one at a time.
    log(f"{len(loads)} loads, one sandbox at a time on {sc['gpus']} x {sc['gpu_type']} (the GPUs specified)")
    state = {x: "queued" for x in loads}

    def show():
        update_stage(eid, step=" · ".join(f"{knob} {x:g}: {s}" for x, s in state.items()), progress=plan.percent())

    def one(load):
        tag = f"[{knob} {load:g}]"
        parts = ("traffic", "tests") if load == base else ("traffic",)
        sb = None
        deadline = time.time() + 6 * 3600
        while sb is None:                       # wait when all matching GPUs are busy with another load or workload
            try:
                sb = backend.create(env.image(), resources=B.Resources(**env.sandbox), timeout_s=timeout,
                                    entrypoint="sleep infinity", run_id=f"ref-{eid}-{load:g}", purpose="reference")
            except B.NoFreeGPU as e:
                if time.time() > deadline:
                    raise
                state[load] = "waiting for a GPU"
                show()
                log(f"{tag} no GPU yet ({str(e)[:120]}); retrying in 60 s")
                time.sleep(60)
        LIVE.add(sb)
        log(f"{tag} sandbox {sb.id} on "
            f"{', '.join(g['name'] for g in (sb.meta or {}).get('gpus', [])) or backend.name}")
        try:
            # On Modal the first call into a new sandbox waits for it to be scheduled on a GPU (minutes, at times);
            # say so, or the page shows nothing but "queued" for that long.
            plan.at(load, "sandbox")
            state[load] = "waiting for the sandbox (GPU scheduling, file upload)"
            show()
            t_up = time.time()
            put_files(sb, task_files)
            put_files(sb, {**acc["upload"], **acc.get("overrides", {})})
            put_files(sb, {"/workspace/system.json": json.dumps({"traffic": {tr["name"]: {knob: load}}}),
                           "/tmp/reference_pipeline.py": PIPELINE.replace(
                               "import pipeline", f"import pipeline\nDEV_SEEDS = {list(w['dev_seeds'])!r}\n"
                                                  f"PARTS = {parts!r}")})
            log(f"{tag} sandbox ready and files uploaded ({time.time() - t_up:.0f}s)")
            sb.exec("setsid nohup python3 /tmp/reference_pipeline.py > /tmp/reference.log 2>&1 < /dev/null & "
                    "echo $! > /tmp/reference.pid")
            seen, last_phase, last_tail, early = 0, None, None, None
            while True:
                time.sleep(10)
                out = sb.exec("cat /tmp/reference.log 2>/dev/null", timeout=60).text
                lines = out.splitlines()
                for line in lines[seen:]:
                    if line.startswith("PHASE "):
                        phase = line[6:]
                        if phase != last_phase:
                            log(f"{tag} {phase}")
                            plan.at(load, phase)
                            state[load] = phase
                            show()
                            last_phase = phase
                    elif line.strip() and "PIPELINE DONE" not in line:
                        log(f"{tag} {line[:300]}")
                seen = len(lines)
                show()                          # the bar moves inside a step too
                if "PIPELINE DONE" in out:
                    break
                if sb.exec("kill -0 $(cat /tmp/reference.pid) 2>/dev/null", timeout=60).returncode != 0:
                    log(f"{tag} the reference pipeline exited early")
                    early = "the reference pipeline exited early: " + " | ".join(lines[-3:])[-300:]
                    break
                tail = sb.exec("ls -t /engagement/reference/*/*.log 2>/dev/null | head -1 | xargs -r tail -1",
                               timeout=60).text.strip()
                if tail and tail != last_tail:
                    log(f"{tag}   {tail.splitlines()[-1][:220]}")
                    last_tail = tail

            def fetch(path):
                try:
                    return json.loads(sb.exec(f"cat {path} 2>/dev/null", timeout=120).text or "null") or {}
                except ValueError:
                    return {}
            g = fetch("/engagement/reference/grader/result.json")
            d = fetch("/engagement/reference/dev/result.json")
            if not g and early:
                g = {"error": early}
            state[load] = "done"
            plan.finish(load)
            show()
            return g, d
        finally:
            # The SIGTERM handler may already have released this sandbox; swallow duplicate-release errors so they do
            # not mask an in-flight SystemExit and cause the outer sweep loop to start the next load after a Stop.
            try:
                sb.terminate()
            except Exception as e:  # noqa: BLE001
                log(f"{tag} release: {type(e).__name__}: {str(e)[:120]}")
            LIVE.discard(sb)
            log(f"{tag} sandbox released")

    results = {}
    for x in loads:                             # sequential, in the main thread: a stop unwinds through one()'s finally
        if STOPPING:
            raise SystemExit(143)
        try:
            results[x] = one(x)
        except Exception as e:  # noqa: BLE001
            if STOPPING:
                raise SystemExit(143) from e
            log(f"[{knob} {x:g}] failed: {type(e).__name__}: {e}"[:400])
            state[x] = "failed"
            plan.finish(x)
            results[x] = ({"error": str(e)[:300]}, {})

    ticking.set()
    result = summarize(norm, loads, results)
    write_measurements(eid, norm, sc, loads, results)
    ok = result.get("server_ready") and result.get("tests_pass") and result.get("traffic_pass")
    update_stage(eid, status="ok" if ok else "fail", ended=time.time(), step="done", result=result, loads=loads,
                 progress=100.0 if ok else plan.percent())
    for line in result.get("lines", []):
        log(line)
    log("reference complete" if ok else "reference FAILED: " + result.get("why", ""))
    return 0 if ok else 1


def summarize(norm, loads, results):
    knob, base = norm["traffic"]["knob"], loads[0]
    g0 = results.get(base, ({}, {}))[0]
    out = {"loads": [], "rows": [], "tests": {}, "lines": [], "knob": knob,
           "server_ready": bool((g0.get("gates") or {}).get("server_ready")), "server_ready_s": g0.get("server_ready_s")}
    for x in loads:
        g, d = results.get(x, ({}, {}))
        rows = E.seed_rows(runs_of(d), "dev", {}) + E.seed_rows(runs_of(g), "grader", {})
        for r in rows:
            r["load"] = x
        out["rows"] += rows
        grader = [r["income_per_gpu_hour"] for r in rows if r["role"] == "grader" and r["income_per_gpu_hour"] is not None]
        out["loads"].append({"load": x, "specified": x == base,
                             "income_mean": round(sum(grader) / len(grader), 4) if grader else None,
                             "traffic_pass": bool(runs_of(g)) and all(r.get("gate") for r in runs_of(g)),
                             "error": g.get("error")})
    first = out["loads"][0]
    out["income_mean"] = first["income_mean"]
    out["traffic_pass"] = first["traffic_pass"]              # the specified load must work; higher ones are information
    for name, t in (g0.get("tests") or {}).items():
        out["tests"][name] = {"gate": t.get("gate"), "summary": t.get("summary"), "metrics": t.get("metrics"),
                              "gates": (t.get("calibration") or {}).get("gates"),
                              "method": (t.get("calibration") or {}).get("method"),
                              "runs": len(t.get("reference_runs") or []) or 1}
    out["tests_pass"] = bool(out["tests"]) and all(t["gate"] for t in out["tests"].values())
    out["timing"] = timing(loads, results, knob)
    out["load"] = f"{knob} {base:g}"
    if not out["server_ready"]:
        out["why"] = ("the reference did not run: " if "exited early" in str(g0.get("error", "")) else
                      "the reference server did not start: ") + str(g0.get("error", ""))[:300]
    elif not out["traffic_pass"]:
        out["why"] = f"the reference fails the traffic's own gate at the specified {knob} {base:g} (completion)"
    elif not out["tests_pass"]:
        bad = [n for n, t in out["tests"].items() if not t["gate"]]
        out["why"] = (f"the reference fails test(s) {', '.join(bad)}: a test the stock server fails (or whose derived "
                      f"gates its own runs do not meet) cannot be passed")
    out["lines"] = [f"server ready in {out['server_ready_s']}s" if out["server_ready_s"] else "server did not start"]
    for l in out["loads"]:
        out["lines"].append(f"{knob} {l['load']:g}: grader mean ${l['income_mean']}/GPU-h, traffic gate "
                            f"{'pass' if l['traffic_pass'] else 'FAIL'}")
    for n, t in out["tests"].items():
        out["lines"].append(f"test {n}: gate {t['gate']} -- {t['summary']}")
    return out


def timing(loads, results, knob):
    """What an acceptance of this system costs in wall time, as the reference measured it: a server start (every
    start the reference made -- the fastest is the closest to an uncontended one; the sweep starts several at
    once), each traffic run per seed per load, and one run of each test. engagement.accept_estimate reads it."""
    ready, per_load, tests = [], {}, {}
    for x in loads:
        g, d = results.get(x, ({}, {}))
        for r in (g, d):
            if isinstance(r.get("server_ready_s"), (int, float)):
                ready.append(r["server_ready_s"])
        per_load[f"{x:g}"] = {role: [r["seconds"] for r in runs_of(res) if isinstance(r.get("seconds"), (int, float))]
                              for role, res in (("grader", g), ("dev", d))}
    g0 = results.get(loads[0], ({}, {}))[0]
    for name, t in (g0.get("tests") or {}).items():
        secs = [r["seconds"] for r in (t.get("reference_runs") or [t]) if isinstance(r.get("seconds"), (int, float))]
        if secs:
            tests[name] = round(sum(secs) / len(secs), 1)
    return {"server_ready_s": ready, "traffic_s": per_load, "test_s": tests}


def write_measurements(eid, norm, sc, loads, results):
    """Every load's measurements into the engagement's own entry. The ladder (by_<knob>, one rung per load, on the
    traffic's own dev seed) is written now; the per-seed block (by_seed) and the default load follow the operating
    point the customer chooses (engagement.apply_operating_point), from reference_rungs.json."""
    entry = E.entry_dir(eid)
    tr, knob, base = norm["traffic"], norm["traffic"]["knob"], loads[0]
    engine = f"SGLang {norm['engine']['version']}, the customer's command"
    head = {"engine": engine, "hardware": sc["gpu_desc"],
            "window": f"duration_s {norm['workload'].get('duration_s')}, fresh server per load; the acceptance pipeline"}
    rungs, own = {}, str(tr["run"].get("seed"))
    for x in loads:
        g, d = results.get(x, ({}, {}))
        rungs[f"{x:g}"] = {"dev": {str(r.get("seed")): rung(r["metrics"]) for r in runs_of(d) if r.get("metrics")},
                           "grader": {str(r.get("seed")): rung(r["metrics"]) for r in runs_of(g) if r.get("metrics")}}
    (E.eng_dir(eid) / "reference_rungs.json").write_text(json.dumps(rungs, indent=2) + "\n")

    def ladder(role):
        out = {}
        for x, rr in rungs.items():
            pool = rr[role]
            pick = (pool.get(own) if role == "dev" else None) or (next(iter(pool.values())) if pool else None)
            if pick:
                out[x] = pick
        return out
    for rel, role in ((Path("traffic") / tr["name"] / "reference.json", "dev"),
                      (Path("grader") / "traffic" / tr["name"] / "reference.json", "grader")):
        p = entry / rel
        ref = json.loads(p.read_text())
        ready = [r["server_ready_s"] for pair in results.values() for r in pair
                 if isinstance(r, dict) and isinstance(r.get("server_ready_s"), (int, float))]
        if ready:                               # the fastest start: the sweep starts several servers at once
            head["server_ready_s"] = min(ready)
        ref["reference_measurements"] = {**head, f"by_{knob}": ladder(role),
                                         "by_seed": rungs.get(f"{base:g}", {}).get(role, {}), "by_seed_load": f"{base:g}"}
        p.write_text(json.dumps(ref, indent=2) + "\n")
    g0 = results.get(base, ({}, {}))[0]
    for name, t in (g0.get("tests") or {}).items():
        tp = entry / "tests" / name / "reference.json"
        tref = json.loads(tp.read_text())
        src = f"the engagement's reference ({knob} {base:g}, after the traffic, same server)"
        c = t.get("calibration")
        if c:                                   # derived gates: they are what the optimized system is held to
            tref["gates"] = c["gates"]
            for key, val in (c.get("update") or {}).items():
                if isinstance(val, dict) and isinstance(tref.get(key), dict):
                    tref[key] = {**tref[key], **val}
                else:
                    tref[key] = val
            tref["calibration"] = {"engine": engine, "hardware": sc["gpu_desc"], "source": src,
                                   "runs": c.get("runs") or [], "method": c.get("method", ""),
                                   "reference_passes": c.get("reference_passes")}
        else:
            tref["calibration"] = {"engine": engine, "hardware": sc["gpu_desc"], "source": src,
                                   "runs": [{"gate": t.get("gate"), **(t.get("metrics") or {})}],
                                   "method": "fixed gates, as the test repo ships them"}
        tp.write_text(json.dumps(tref, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
