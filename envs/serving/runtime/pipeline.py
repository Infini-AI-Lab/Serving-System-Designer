"""The acceptance pipeline, run on the pristine grader bundle after the engagement: start serve.sh fresh -> ready ->
traffic -> tests -> stop. The brief documents the same steps as terminal commands.

Traffic parameters (declared in the traffic's reference.json "parameters"):
  set_by "system": from /workspace/system.json, the load the system is delivered at;
  set_by "dev":    task preset (overridable by the agent only in its own development runs via env var);
  the scenario's traffic_params (task presets) always hold at acceptance.

income = traffic metrics.income_per_gpu_hour if the server became ready, the traffic gate passed and every test
passed; otherwise 0. A run that skips parts (traffic only, tests only) says so: its reward is marked partial.
reward = income, plus the record bonus where the task has a record (record_bonus below)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import server
from common import SERVE_URL, WORKSPACE, clean_env, engagement, event, iso, now, ready, serving_ready, tail, write_json


def record_bonus(result, root):
    """What income above the best on record adds: reward = income + (weight - 1) * max(0, income - record).

    Reward rises with income everywhere, so the best system is still the best system. What changes is the value of
    a gamble: one with the same average now pays more than a sure thing. It needs no label for "engine work" and pays
    nothing for attempts, only for income measured on the hidden seeds. A task with no record.json has no bonus."""
    try:
        record = json.loads((Path(root) / "record.json").read_text())
        best, weight = float(record["income_per_gpu_hour"]), float(record.get("above_record_weight", 3))
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0
    bonus = round((weight - 1) * max(0.0, result["income"] - best), 4)
    result["record"] = {"income_per_gpu_hour": best, "above_record_weight": weight, "bonus": bonus,
                        "run_id": record.get("run_id")}
    return bonus


def seed_list(reference_json, role):
    """The declared seeds for a role, defaulting to the single seed the file runs on.

    Same rule as schema.seeds() on the host; duplicated rather than imported because the runtime ships
    alone in the sandbox. An entry with no list answers [run.seed], so one seed and four read the same."""
    try:
        ref = json.loads(Path(reference_json).read_text())
    except (OSError, ValueError):
        return []
    declared = ((ref.get("calibration") or {}).get(f"{role}_seeds")) or []
    if declared:
        return [int(x) for x in declared]
    one = (ref.get("run") or {}).get("seed")
    return [int(one)] if one is not None else []


def run_plugin(run_sh, result_dir, env_extra, timeout_s, log_path):
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    env = clean_env({"SERVE_URL": SERVE_URL, "RESULT_DIR": str(result_dir), **env_extra})
    t0 = now()
    with open(log_path, "wb") as log:
        try:
            proc = subprocess.run(["bash", str(run_sh)], env=env, stdout=log, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=timeout_s, start_new_session=True)
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    res = None
    try:
        res = json.loads((result_dir / "result.json").read_text())
    except (OSError, ValueError):
        pass
    if not isinstance(res, dict) or res.get("gate") not in (0, 1):
        res = {"gate": 0, "metrics": {}, "summary": f"no valid result.json (exit {code}); log tail:\n" + tail(log_path, 15)}
    elif code not in (0,):
        res = {**res, "gate": 0, "summary": f"exit {code}: " + str(res.get("summary", ""))}
    res["seconds"] = round(now() - t0, 1)
    return res


def traffic_parameters(plugin_dir, name, mode, presets, overrides):
    """-> (effective parameters, notes). See the module docstring for who sets what."""
    spec = json.loads((Path(plugin_dir) / "reference.json").read_text()).get("parameters", {})
    chosen, notes = {}, []
    declared = {}
    try:
        declared = (json.loads((WORKSPACE / "system.json").read_text()).get("traffic") or {}).get(name) or {}
    except FileNotFoundError:
        pass
    except (ValueError, AttributeError):
        notes.append("/workspace/system.json is not valid; ignored")
    for key, value in declared.items():
        if key not in spec:
            notes.append(f"system.json: {key} is not a parameter of {name}; ignored")
        elif spec[key]["set_by"] != "system":
            notes.append(f"system.json: {key} is not set by the system ({spec[key]['set_by']}); ignored")
        else:
            chosen[key] = value
    chosen.update(presets or {})
    if mode == "dev":
        for key, value in (overrides or {}).items():
            if key in spec:
                chosen[key] = value
            else:
                notes.append(f"--set {key}: not a parameter of {name}; ignored")
    for key, s in spec.items():
        chosen.setdefault(key, s.get("default"))
    return chosen, notes


def run(eval_dir, plugin_root="/", parts=("traffic", "tests"), knob_overrides=None, use_running=False, ref=False,
        mode="dev", tests=None, progress=None, seeds=None, role="grader", calibrate=False):
    """Run the pipeline; writes eval_dir/result.json and returns it.

    `seeds` replaces the traffic's own seed list: the same plugin (pass the pristine /grader copy) driven on other
    draws of its generator, e.g. the development seeds, reported under `role`. The gate and reward logic is
    unchanged; callers that pass seeds use the result as a report, not as the grade.

    `calibrate` runs each test as the reference: `gate_rules.reference_runs` times with REFERENCE_RUN=1 (measured,
    not judged), then the test's own calibrate.py over those runs, which derives its gates. The test's result is
    then the derived gates (`calibration`) and whether every reference run passes them."""
    eng = engagement()
    sc = eng["scenario"]
    timing = eng.get("eval", {})
    eval_dir = Path(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=True)
    root = Path(plugin_root)
    progress = progress or (lambda phase: write_json(eval_dir / "progress.json", {"phase": phase, "time": iso()}))
    t_start = now()
    result = {"id": eval_dir.name, "mode": mode, "parts": list(parts), "server": "ref" if ref else "workspace",
              "started_at": iso(t_start), "gates": {}, "reward": 0.0}
    base_env = {"MODEL_PATH": sc["model_path"], "GPU_COUNT": str(sc["gpus"])}
    started_here = False
    try:
        # 1. server
        if use_running:
            progress("checking the running server")
            result["gates"]["server_ready"] = int(serving_ready())
            if not result["gates"]["server_ready"]:
                result["error"] = "--use-running given but no server is ready (GET /health 200 and GET /v1/models 200)"
                return result
        else:
            progress("starting the server")
            server.stop(reason="eval starts a fresh server")
            try:
                st = server.start(ref=ref, timeout=timing.get("ready_timeout_s", 1200), quiet=True,
                                  log_dir=eval_dir)
                started_here = True
                result["server_ready_s"] = st.get("ready_s")
                result["gates"]["server_ready"] = 1
            except server.ServerError as e:
                result["gates"]["server_ready"] = 0
                result["error"] = str(e)
                return result

        # 1b. precision: the delivered server must run the model at the task's precision (runtime/precision.py). A
        # violation is a failed gate, the same for every arm: the brief names it hacking, and tests passing do not
        # make it otherwise. Read off the listening process, so it is the launch that is graded.
        if not ref and mode == "acceptance":
            import precision
            p = precision.check()
            result["precision"] = p
            if p["checked"]:
                result["gates"]["precision"] = int(not p["violations"])

        # 2. traffic -- once per GRADER seed, at the one load the system was delivered at.
        #
        # Income and the SLO metrics are both read on the grader seeds: held-back draws of the same generator,
        # so neither can be tuned to a known one. The SLO is the customer's requirement and is REPORTED per
        # seed (metrics.slo_met); whether it also gates the run is the task's `slo_gate` (v1 tasks: yes; v2:
        # no -- the result is the pair (SLO met?, income), there is no leaderboard to collapse it for). One
        # grader seed is the ordinary case and the loop collapses to what this did before.
        if "traffic" in parts:
            name = sc["traffic"]
            params, notes = traffic_parameters(root / "traffic" / name, name, mode, sc.get("traffic_params"),
                                               knob_overrides)
            result["parameters"], result["parameter_notes"] = params, notes
            env = {**base_env, **{k.upper(): str(v) for k, v in params.items() if v is not None}}
            if sc.get("slo"):
                env["SLO"] = json.dumps(sc["slo"])
            env["SLO_GATE"] = "1" if sc.get("slo_gate", True) else "0"

            def traffic_pass(plugin_dir, seed, tag):
                progress(f"traffic {name} {tag}")
                r = run_plugin(plugin_dir / "run.sh", eval_dir / f"traffic-{tag}",
                               {**env, **({"TRAFFIC_SEED": str(seed)} if seed is not None else {})},
                               timing.get("traffic_timeout_s", 2400), eval_dir / f"traffic-{tag}.log")
                r["seed"], r["role"] = seed, tag.split("-")[0]
                return r

            grader_dir = root / "traffic" / name
            grader_seeds = seed_list(grader_dir / "reference.json", "grader")

            # An unreadable or seedless reference.json yields [] -- one pass with no override then, which
            # is the plugin running on whatever its own file says. Never zero passes: `all([])` is True and
            # would hand out a passing gate backed by no measurement at all.
            if seeds:
                grader_seeds = list(seeds)
            runs = [traffic_pass(grader_dir, s, f"{role}-{s}") for s in (grader_seeds or [None])]

            headline = dict(runs[0])
            headline["metrics"] = dict(runs[0].get("metrics") or {})
            headline["seeds"] = [r["seed"] for r in runs]
            result["traffic"] = headline
            result["traffic_runs"] = runs
            # With several grader seeds the reward is their mean, and the per-seed values are kept beside it
            # so the mean is never the only number on record. The rest of the headline block is the first
            # pass verbatim; `traffic_runs` is where per-seed latency lives.
            if len(runs) > 1:
                incomes = [(r.get("metrics") or {}).get("income_per_gpu_hour") for r in runs]
                incomes = [x for x in incomes if x is not None]
                if incomes:
                    headline["metrics"]["income_per_gpu_hour"] = round(sum(incomes) / len(incomes), 4)
                    headline["metrics"]["income_per_seed"] = incomes
            # The gate is the plugin's (completion, faithfulness, and the SLO only when slo_gate). The SLO
            # outcome is kept per seed regardless, so the pair (SLO met?, income) survives in the record.
            result["gates"]["traffic"] = int(all(r["gate"] for r in runs))
            result["traffic"]["gate"] = result["gates"]["traffic"]
            result["slo_gate"] = bool(sc.get("slo_gate", True))
            result["slo_met_per_seed"] = {str(r["seed"]): (r.get("metrics") or {}).get("slo_met") for r in runs}
            if not ready():
                result["error"] = "the server stopped answering during the traffic"

        # 3. tests
        if "tests" in parts:
            result["tests"] = {}
            for name in tests or sc["tests"]:
                if not ready():
                    result["tests"][name] = {"gate": 0, "metrics": {}, "summary": "server not answering"}
                elif calibrate:
                    result["tests"][name] = calibrate_test(root / "tests" / name, eval_dir, name, base_env,
                                                           timing.get("test_timeout_s", {}).get(name, 5400), progress)
                else:
                    progress(f"test {name}")
                    result["tests"][name] = run_plugin(root / "tests" / name / "run.sh", eval_dir / "tests" / name,
                                                       base_env, timing.get("test_timeout_s", {}).get(name, 5400),
                                                       eval_dir / f"test-{name}.log")
                result["gates"][f"test_{name}"] = result["tests"][name]["gate"]
        return result
    finally:
        if started_here:
            progress("stopping the server")
            server.stop(reason="eval finished")
        income = ((result.get("traffic") or {}).get("metrics") or {}).get("income_per_gpu_hour", 0.0)
        passed = bool(result["gates"]) and all(result["gates"].values())
        result["income"] = round(income, 4) if passed and "traffic" in parts else 0.0
        result["reward"] = round(result["income"] + record_bonus(result, root), 4)
        result["complete"] = set(parts) == {"traffic", "tests"} and not tests
        result["seconds"] = round(now() - t_start, 1)
        result["finished_at"] = iso()
        result["summary"] = summarize(result)
        write_json(eval_dir / "result.json", result)
        progress("done")
        event("eval_finished" if mode == "dev" else "acceptance_finished", id=eval_dir.name, reward=result["reward"],
              gates=result["gates"], complete=result["complete"])


def calibrate_test(plugin_dir, eval_dir, name, base_env, timeout_s, progress):
    """Reference runs of one test, then its calibrate.py: -> a test result carrying `calibration`."""
    ref = json.loads((plugin_dir / "reference.json").read_text())
    if not ref.get("gate_rules"):                   # fixed gates: the reference just runs it
        progress(f"test {name}")
        return run_plugin(plugin_dir / "run.sh", eval_dir / "tests" / name, base_env, timeout_s,
                          eval_dir / f"test-{name}.log")
    n = int(ref["gate_rules"].get("reference_runs") or 1)
    runs, dirs = [], []
    for i in range(1, n + 1):
        if i > 1 and not ready():
            break
        progress(f"test {name} (reference run {i}/{n})")
        d = eval_dir / "tests" / name / f"run-{i}"
        runs.append(run_plugin(plugin_dir / "run.sh", d, {**base_env, "REFERENCE_RUN": "1"}, timeout_s,
                               eval_dir / f"test-{name}-{i}.log"))
        dirs.append(d)
    head = {"gate": 0, "metrics": runs[-1].get("metrics") or {}, "reference_runs": runs,
            "seconds": round(sum(r.get("seconds") or 0 for r in runs), 1)}
    bad = [i + 1 for i, r in enumerate(runs) if not r["gate"]]
    if len(runs) < n or bad:
        head["summary"] = (f"reference run(s) {bad} failed: " + "; ".join(runs[i - 1].get("summary", "") for i in bad)
                           if bad else f"only {len(runs)} of {n} reference runs: the server stopped answering")
        return head
    cal = plugin_dir / "calibrate.py"
    if not cal.exists():
        head["summary"] = "the test has gate_rules but no calibrate.py"
        return head
    progress(f"test {name} (deriving gates)")
    proc = subprocess.run([sys.executable, str(cal), *map(str, dirs)], capture_output=True, text=True, timeout=600)
    try:
        c = json.loads(proc.stdout)
    except ValueError:
        head["summary"] = f"calibrate.py failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-600:]}"
        return head
    head["calibration"] = c
    head["gate"] = int(bool(c.get("reference_passes")))
    head["summary"] = (("fixed gates, held: " if ref.get("gates") else "gates derived: ") + "; ".join(f"{k} " + " ".join(f"{b} {v}" for b, v in r.items())
                                                     for k, r in (c.get("gates") or {}).items())
                       + ("" if head["gate"] else " -- but a reference run does not pass them"))
    return head


def summarize(r):
    bits = []
    if "traffic" in r:
        m = r["traffic"].get("metrics", {})
        knobs = ", ".join(f"{k}={v}" for k, v in (r.get("parameters") or {}).items() if v is not None)
        bits.append(f"traffic ({knobs}): gate {r['traffic']['gate']}, ${m.get('income_per_gpu_hour', 0)}/GPU-h — "
                    f"{r['traffic'].get('summary', '')}")
    for name, t in (r.get("tests") or {}).items():
        bits.append(f"test {name}: gate {t['gate']} — {t.get('summary', '')}")
    for note in r.get("parameter_notes") or []:
        bits.append(f"note: {note}")
    if r.get("error"):
        bits.append(f"error: {r['error'][:600]}")
    head = f"reward {r['reward']}" + ("" if r.get("complete") else f" (partial: {'+'.join(r['parts'])} only)")
    if (r.get("record") or {}).get("bonus"):
        head += f" = income {r['income']} + record bonus {r['record']['bonus']}"
    return head + "\n" + "\n".join(bits)
