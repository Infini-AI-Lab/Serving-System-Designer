#!/usr/bin/env python3
"""Measure a task on its hardware and assemble its entry: the v2 convention, end to end, resumable.

    python3 tools/calibrate_task.py --task T --gpus 5,6 [--seeds 1-8] [--rungs 1,2,4] [--load N] [--out DIR] [--only ladder|grader|probes|tests|assemble]

What it runs, in order, each job one reference_run.py sandbox on one GPU, skipped when its result.json already exists:

  ladder    the ladder seeds (--ladder-seeds, default all dev seeds) x every rung (--no-slo): by_concurrency is the mean
            over those seeds at each rung, and the calibration load is the rung with the best mean income (or --load)
  dev       every other dev seed at the calibration load: by_seed holds all of them
  grader    every grader seed at the calibration load: the hidden draws' stock income
  probes    tools/make_traffic_probes.py on the dev entry's seed and the grader's: faithfulness.probes, reported
  tests     each test with --calibrate: its gates derived on this reference, into calibration/tests/<name>/
  assemble  write the dev and grader reference.json under tasks/<task>/calibration/, then task_build + task_check

The dev and grader seed lists, run.seed and everything that is not a measurement come from the files already under
tasks/<task>/calibration/ (seeded from the Modal task of the same model, with its measurements stripped). Nothing is
pushed: the entry is built locally, and runs read it with SERVING_ENV_LOCAL_TASKS=1 / --allow-local-task.
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV = HERE.parent
REPO = ENV.parent.parent
sys.path.insert(0, str(HERE))
from seed_calibrate import as_rung  # noqa: E402

PY = sys.executable
HF_FILE = Path("~/.huggingface_token").expanduser()


def say(label, text):
    print(f"[{label} {time.strftime('%H:%M:%S')}] {text}", flush=True)


def seeds_arg(text):
    out = []
    for part in text.split(","):
        if "-" in part and not part.startswith("-"):
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


class Jobs:
    """A queue of reference runs over a fixed set of GPUs, one run a slot at a time. A slot is as many GPUs as the task's
    hardware has: one for a one-GPU task, a pair for a two-GPU task, so four GPUs run two of its jobs at once."""

    def __init__(self, task, gpus, out, timeout, per_job=1):
        gpus = list(gpus)
        if per_job < 1 or len(gpus) < per_job:
            sys.exit(f"the task needs {per_job} GPU(s) a run; --gpus names {len(gpus)}")
        self.task, self.out, self.timeout = task, out, timeout
        self.gpus = [",".join(str(g) for g in gpus[i:i + per_job]) for i in range(0, len(gpus) - per_job + 1, per_job)]
        self.free = list(self.gpus)
        self.lock = threading.Lock()
        self.env = {**os.environ, "SERVING_ENV_LOCAL_TASKS": "1", "SERVING_ENV_LOCAL_STATE": str(REPO / "runs" / "_state")}
        if HF_FILE.is_file() and not self.env.get("HF_TOKEN"):
            self.env["HF_TOKEN"] = HF_FILE.read_text().strip()        # through the environment, never on a command line

    def take(self):
        while True:
            with self.lock:
                if self.free:
                    return self.free.pop(0)
            time.sleep(5)

    def give(self, gpu):
        with self.lock:
            self.free.append(gpu)

    def run(self, label, args, done_at):
        if done_at.is_file():
            say(label, f"done already: {done_at}")
            return True
        gpu = self.take()
        log = self.out / f"{label}.log"
        say(label, f"GPU {gpu}; log {log}")
        try:
            with open(log, "ab") as out:
                code = subprocess.run([PY, str(HERE / "reference_run.py"), "--task", self.task, "--backend", "local", *args],
                                      cwd=REPO, env={**self.env, "SERVING_ENV_LOCAL_GPUS": str(gpu)}, stdout=out, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, timeout=self.timeout).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
        finally:
            self.give(gpu)
        ok = done_at.is_file()
        say(label, f"{'ok' if ok else 'FAILED'} (exit {code})" + ("" if ok else f"; see {log}"))
        return ok

    def all(self, jobs):
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.gpus)) as pool:
            return list(pool.map(lambda j: self.run(*j), jobs))


def result(path):
    try:
        return json.loads(path.read_text()).get("metrics") or {}
    except (OSError, ValueError):
        return {}


WINDOW_KEYS = ("window_seconds", "last_completion_seconds", "requests_aborted", "requests_aborted_excused", "trajectories_started")


def rung(m):
    """as_rung plus the window-denominator fields the v2 schema asks of every rung."""
    r = as_rung(m)
    for k in WINDOW_KEYS:
        if k in m and m[k] is not None:
            r[k] = m[k]
    return r


def mean_rung(metrics):
    """as_rung over the mean of several runs' metrics: by_concurrency is the mean over the dev seeds at one rung."""
    keys = {k for m in metrics for k, v in m.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    avg = {k: round(statistics.mean(m[k] for m in metrics if isinstance(m.get(k), (int, float))), 4) for k in keys}
    for k in ("requests_completed", "input_tokens", "output_tokens", "requests_failed", "requests_aborted", "requests_aborted_excused",
              "cached_tokens_reported", "trajectories_started"):
        if k in avg:
            avg[k] = round(avg[k])
    return rung(avg)


# Flags whose value SGLang reports under another name: NEXTN is run as EAGLE.
SAME_AS = {("speculative_algorithm", "NEXTN"): "EAGLE"}
# Short flags SGLang prints under their long names.
FLAG_NAME = {"tp": "tp_size", "ep": "ep_size", "dp": "dp_size", "pp": "pp_size"}
CONTRACT = {"model_path", "host", "port"}


def launched_args(server_log):
    """The server_args dict SGLang printed at start, or None."""
    import ast
    try:
        for line in open(server_log, errors="replace"):
            if "server_args={" in line:
                return ast.literal_eval(line[line.index("server_args=") + len("server_args="):].strip())
    except (OSError, ValueError, SyntaxError):
        return None
    return None


def reference_mismatch(command, args):
    """Return `[(flag, reference, server)]` where a server's printed startup arguments differ from the reference
    launch command, ensuring calibration runs match the exact reference command shipped with the task."""
    import shlex
    want, words = {}, [w for w in shlex.split(command) if w not in ("python3", "-m", "sglang.launch_server")]
    for i, w in enumerate(words):
        if w.startswith("--"):
            name, eq, inline = w[2:].partition("=")
            if eq:
                value = inline
            else:
                value = words[i + 1] if i + 1 < len(words) and not words[i + 1].startswith("--") else True
            want[name.replace("-", "_")] = value
    out = []
    for key, value in want.items():
        if key in CONTRACT:
            continue
        got = args.get(FLAG_NAME.get(key, key), "(absent)")
        value = SAME_AS.get((key, value), value)
        # `auto` is printed as what it resolved to (--reasoning-parser auto runs as qwen3): any value it chose matches.
        same = str(got).lower() == str(value).lower() or (value == "auto" and got not in ("(absent)", None, "None"))
        if not same:
            try:
                same = float(got) == float(value)
            except (TypeError, ValueError):
                pass
        if not same:
            out.append((key, value, got))
    if "speculative_algorithm" not in want and args.get("speculative_algorithm") not in (None, "None"):
        out.append(("speculative_algorithm", None, args.get("speculative_algorithm")))
    return out


def check_measured(command, roots):
    """Every measured server under ROOTS against the reference command; exits with the differences."""
    bad = {}
    for root in roots:
        for log in sorted(Path(root).rglob("server.log")):
            args = launched_args(log)
            if args is None:
                continue
            diff = reference_mismatch(command, args)
            if diff:
                bad[str(log)] = diff
    if bad:
        for log, diff in list(bad.items())[:5]:
            print(f"  {log}:\n    " + "\n    ".join(f"{k}: reference {v!r}, server {g!r}" for k, v, g in diff))
        sys.exit(f"{len(bad)} measured server(s) did not run the reference launch command: nothing assembled. "
                 "Rebuild the task (task_build.py) and measure again into a fresh --out.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--gpus", required=True, help="GPU indexes this may use, comma-separated; a multi-GPU task takes them in groups")
    ap.add_argument("--seeds", default="1-8", help="the dev seeds; each is measured at the calibration load")
    ap.add_argument("--ladder-seeds", help="the seeds measured at every rung (default: all dev seeds); two decide the load as well as eight")
    ap.add_argument("--rungs", default="1,2,4")
    ap.add_argument("--load", type=int, help="the calibration load; default: the rung with the best mean income")
    ap.add_argument("--out", help="where the runs go (default runs/_logs/cal-<task>)")
    ap.add_argument("--only", choices=["ladder", "dev", "grader", "probes", "tests", "assemble"])
    ap.add_argument("--timeout", type=int, default=3 * 3600)
    a = ap.parse_args()
    out = Path(a.out or REPO / "runs" / "_logs" / f"cal-{a.task}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    cal = ENV / "tasks" / a.task / "calibration"

    import tomllib
    tk = tomllib.loads((ENV / "tasks" / a.task / "task.toml").read_text())
    traffic, tests = tk["traffic"], tk["tests"]
    dev_f = cal / "traffic" / traffic / "reference.json"
    grader_f = cal / "grader" / "traffic" / traffic / "reference.json"
    dev, grader = json.loads(dev_f.read_text()), json.loads(grader_f.read_text())
    dev_seeds = seeds_arg(a.seeds)
    ladder_seeds = seeds_arg(a.ladder_seeds) if a.ladder_seeds else dev_seeds
    grader_seeds = [int(x) for x in (grader.get("calibration") or {}).get("grader_seeds") or [grader["run"]["seed"]]]
    rungs = [int(x) for x in a.rungs.split(",")]
    hardware = tomllib.loads((ENV / "components" / "hardware" / f"{tk['hardware']}.toml").read_text())
    per_job = int(hardware.get("gpus") or 1)
    jobs = Jobs(a.task, [int(g) for g in a.gpus.split(",")], out, a.timeout, per_job)
    say("gpus", f"{per_job} GPU(s) a run: slots {jobs.gpus}")
    phases = [a.only] if a.only else ["ladder", "dev", "grader", "probes", "tests", "assemble"]
    # Measure the reference the task hands out now: the local build the runs read is rebuilt from the task's files first.
    if set(phases) - {"assemble"}:
        # A new task fails the entry's checks until this tool has measured it (no test bands yet), but task_build writes
        # engine.json before it checks, and that is all a reference run reads: go on if it was written now.
        engine_json = ENV / "build" / "tasks" / a.task / "engine.json"
        before = engine_json.stat().st_mtime if engine_json.exists() else 0
        built = subprocess.run([PY, str(HERE / "task_build.py"), "--task", a.task], cwd=ENV, capture_output=True, text=True)
        if built.returncode:
            if not engine_json.exists() or engine_json.stat().st_mtime <= before:
                sys.exit("task_build failed before measuring:\n" + (built.stdout + built.stderr)[-2000:])
            problems = [l.strip() for l in built.stdout.splitlines() if l.startswith("   ")]
            say("build", f"entry not valid yet ({len(problems)} problem(s), measured below): " + "; ".join(problems))
    command = json.loads((ENV / "build" / "tasks" / a.task / "engine.json").read_text())["reference_launch_command"]
    say("reference", command)

    if "ladder" in phases:
        say("ladder", f"{len(ladder_seeds)} ladder seed(s) x rungs {rungs}")
        jobs.all([(f"ladder-s{s}-c{c}", ["traffic", "--set", f"seed={s}", "--sweep", f"concurrency={c}", "--no-slo",
                                        "--out", str(out / "ladder" / f"seed-{s}")], out / "ladder" / f"seed-{s}" / f"concurrency-{c}" / "result.json")
                  for c in rungs for s in ladder_seeds])
    table = {(s, c): result(out / "ladder" / f"seed-{s}" / f"concurrency-{c}" / "result.json") for s in dev_seeds for c in rungs}
    means = {c: statistics.mean(table[(s, c)]["income_per_gpu_hour"] for s in ladder_seeds if table[(s, c)].get("income_per_gpu_hour"))
             for c in rungs if any(table[(s, c)].get("income_per_gpu_hour") for s in ladder_seeds)}
    load = a.load or (max(means, key=means.get) if means else None)
    say("ladder", "mean income by rung: " + ", ".join(f"c={c} ${v:.2f}" for c, v in sorted(means.items())) + f"; calibration load {load}")

    if "dev" in phases and load:
        rest = [s for s in dev_seeds if not table[(s, load)]]
        say("dev", f"{len(rest)} dev seed(s) at the calibration load c={load}")
        jobs.all([(f"ladder-s{s}-c{load}", ["traffic", "--set", f"seed={s}", "--sweep", f"concurrency={load}", "--no-slo",
                                           "--out", str(out / "ladder" / f"seed-{s}")], out / "ladder" / f"seed-{s}" / f"concurrency-{load}" / "result.json")
                  for s in rest])
        table = {(s, c): result(out / "ladder" / f"seed-{s}" / f"concurrency-{c}" / "result.json") for s in dev_seeds for c in rungs}

    if "grader" in phases and load:
        jobs.all([(f"grader-s{s}-c{load}", ["traffic", "--set", f"seed={s}", "--sweep", f"concurrency={load}", "--no-slo",
                                            "--out", str(out / "grader" / f"seed-{s}")], out / "grader" / f"seed-{s}" / f"concurrency-{load}" / "result.json")
                  for s in grader_seeds])

    probe_seeds = {"dev": int(dev["run"]["seed"]), "grader": int(grader["run"]["seed"])}
    if "probes" in phases:
        for role, seed in probe_seeds.items():
            jobs.run(f"probes-{role}-s{seed}", ["exec", "--put", str(HERE / "make_traffic_probes.py"),
                     "--cmd", f"$PLUGIN_PY /tmp/make_traffic_probes.py /traffic/{traffic} /tmp/probes.json --seed {seed}",
                     "--fetch", "/tmp/probes.json", "--out", str(out / "probes" / role)], out / "probes" / role / "run" / "probes.json")

    if "tests" in phases:
        jobs.all([(f"test-{name}", ["test", "--name", name, "--calibrate", "--out", str(out / "tests" / name)],
                   out / "tests" / name / "run" / "reference.json") for name in tests])

    if "assemble" in phases:
        if not load:
            sys.exit("no ladder results: nothing to assemble")
        check_measured(command, [out / "ladder", out / "grader"])
        hw_cfg = tomllib.load(open(ENV / "components" / "hardware" / f"{tk['hardware']}.toml", "rb"))
        hw_desc = hw_cfg.get("gpu_desc") or hw_cfg.get("gpu_type") or ""
        hw = (f"local {hw_desc}, {per_job} GPU" + ("s" if per_job > 1 else "")) if hw_cfg.get("backend") == "local" and hw_desc else dev["reference_measurements"]["hardware"]
        for role, doc, seeds, path in (("dev", dev, dev_seeds, dev_f), ("grader", grader, grader_seeds, grader_f)):
            rm = doc["reference_measurements"]
            rm["hardware"] = hw
            if role == "dev":
                rm["by_concurrency"] = {str(c): mean_rung([table[(s, c)] for s in ladder_seeds if table[(s, c)]]) for c in rungs
                                        if any(table[(s, c)] for s in ladder_seeds)}
                rm["by_seed"] = {str(s): rung(table[(s, load)]) for s in dev_seeds if table[(s, load)]}
                doc["calibration"]["dev_seeds"] = dev_seeds
                doc["calibration"]["default_load"] = (
                    f"{load}: the stock server's best rung (mean over dev seeds {ladder_seeds}: "
                    + ", ".join(f"${means[c]:.2f}/GPU-h at c={c}" for c in sorted(means)) + "), and the load it was measured at on "
                    "every dev and grader seed (reference_measurements.by_seed); the SLO is the customer's and is reported per graded seed, not gated")
            else:
                g = {s: result(out / "grader" / f"seed-{s}" / f"concurrency-{load}" / "result.json") for s in grader_seeds}
                g = {s: m for s, m in g.items() if m}
                rm["by_concurrency"] = {str(load): mean_rung(list(g.values()))} if g else {}
                rm["by_seed"] = {str(s): rung(m) for s, m in g.items()}
                doc["calibration"]["default_load"] = f"{load}: the dev entry's calibration load, measured here on every grader seed"
            rm["by_seed_load"] = load
            probes = out / "probes" / role / "run" / "probes.json"
            if probes.is_file():
                p = json.loads(probes.read_text())
                doc["faithfulness"]["probes"] = p["faithfulness"]["probes"]
                doc["calibration"]["probes"] = (f"tools/make_traffic_probes.py against the pristine reference server on this GPU "
                                               f"(seed {probe_seeds[role]}): {len(p['faithfulness']['probes'])} probes; reported, not gated")
            else:
                doc["faithfulness"]["probes"] = []
                doc["calibration"]["probes"] = "none recorded on this GPU; this traffic has no faithfulness gate"
            path.write_text(json.dumps(doc, indent=2) + "\n")
            say("assemble", f"wrote {path.relative_to(ENV)}")
        for name in tests:
            src = out / "tests" / name / "run" / "reference.json"
            if src.is_file():
                dst = cal / "tests" / name / "reference.json"
                dst.parent.mkdir(parents=True, exist_ok=True)
                d = json.loads(src.read_text())
                d["calibration"]["hardware"] = hw
                d["calibration"].pop("reference_passes", None)    # reference_run writes it; the schema allows engine, hardware, method, runs
                dst.write_text(json.dumps(d, indent=2) + "\n")
                say("assemble", f"wrote {dst.relative_to(ENV)}")
            else:
                say("assemble", f"no calibration for test {name} yet")
        built = subprocess.run([PY, str(HERE / "task_build.py"), "--task", a.task], cwd=ENV, capture_output=True, text=True)
        print("\n".join(line for line in (built.stdout + built.stderr).splitlines() if "FAIL" in line or "valid" in line))


if __name__ == "__main__":
    main()
