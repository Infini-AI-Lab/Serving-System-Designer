#!/usr/bin/env python3
"""Maintainer tool: run plugins against the pristine reference server on the task's hardware, in a sandbox
(--backend modal, the default, or local: a container on this host -- see backends/).

This is how components are calibrated: the numbers in a traffic's `reference_measurements`, a test's gates, and the
faithfulness probes all come from runs like these. One sandbox per invocation; several invocations run in parallel.

  # sweep a traffic parameter against stock SGLang (one sandbox per value, in parallel)
  python tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 traffic --sweep concurrency=1,2,4,8 --out /tmp/cal

  # sweep the SEED instead: the same entry measured on several draws of the same generator
  python tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 traffic --sweep seed=1,2,3,4 --set concurrency=1

  # a single run with fixed parameters, or a test
  python tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 traffic --set duration_s=120 --set concurrency=2
  python tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 test --name math500

  # derive a test's gates on this task's reference (its gate_rules + calibrate.py); writes a reference.json with the
  # gates applied, for tasks/<task>/calibration/tests/<name>/
  python tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 test --name math500 --calibrate --out /tmp/cal

  # anything else against the reference server (probe generators, one-off measurements)
  python tools/reference_run.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2 exec \\
      --cmd 'nvidia-smi --query-gpu=name,memory.total --format=csv'

Results are written to --out/<label>/ (result.json, details.json, the server log, anything --fetch names).
"""
import argparse
import concurrent.futures
import json
import os
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(ENV_DIR.parent.parent / "runner"))
sys.path.insert(0, str(ENV_DIR.parent.parent))

# This is a maintainer tool whose whole job is producing the measurements a dataset entry needs, so it
# reads the local build when the dataset has no entry yet. Set before env/task_store are imported.
os.environ.setdefault("SERVING_ENV_LOCAL_TASKS", "1")

import shlex  # noqa: E402

import backends as B  # noqa: E402   where the sandbox runs; the repo root is on sys.path above
import env as env_module  # noqa: E402
from run import put_files  # noqa: E402   the runner's sandbox file transfer; runner/ is on sys.path above

# Ready means GET /health 200 and GET /v1/models 200, the contract's rule: SGLang answers /v1/models while it is
# still Starting, and a measurement begun then spends its first seconds queued behind the first forward pass.
LAUNCH = ("nohup bash /ref/launch.sh > /tmp/server.log 2>&1 & t=0; "
          "until curl -sf http://127.0.0.1:8000/health > /dev/null && "
          "curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do sleep 2; t=$((t+2)); "
          "pgrep -f launch_server > /dev/null || { tail -40 /tmp/server.log; exit 1; }; "
          "[ $t -gt 1500 ] && exit 1; done; echo READY after ${t}s")


def log(label, msg):
    print(f"[{label} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(sb, label, cmd, timeout=3600, quiet=False):
    r = sb.exec(cmd, timeout=timeout,
                stream=None if quiet else (lambda line: print(f"  [{label}] {line}", end="", flush=True)))
    err = r.stderr.decode(errors="replace")
    if r.returncode != 0 and err.strip():
        print(f"  [{label}] stderr: {err[-2000:]}", flush=True)
    return r.returncode, r.text


def fetch(sb, remote, dest):
    data = sb.exec(f"cat {shlex.quote(remote)}", timeout=600).stdout
    if data:
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(data)
    return bool(data)


def plugin_env(sc):
    """The environment every plugin is promised: where the server is, the model, the GPU count, where to write."""
    return (f"SERVE_URL=http://127.0.0.1:8000 MODEL_PATH={sc['model_path']} "
            f"GPU_COUNT={sc['gpus']} RESULT_DIR=/tmp/result")


def exec_command(plugin, base, cmd):
    """The shell line for `exec`, built so $PLUGIN_PY is usable IN cmd.

    Use `export VAR=...; cmd` rather than the `VAR=... cmd` prefix form, because the shell expands `$PLUGIN_PY`
    in `cmd` before prefix assignments take effect. Kept pure so `selftest.py` can verify command construction
    offline.
    """
    return f"export PLUGIN_PY=/opt/serving-env/venvs/{plugin}/bin/python; export {base}; {cmd}"


# A traffic parameter reaches the plugin as its upper-cased name. `seed` is the exception: it is not a
# [parameters] key, it lives in reference.json "run", and the plugins read TRAFFIC_SEED to override it.
# Mapping it here is what makes `--sweep seed=1,2,3` measure one entry on three seeds.
ENV_NAME = {"seed": "TRAFFIC_SEED"}


BACKEND = None
LIVE = set()          # sandboxes this process holds: the SIGTERM handler releases them (one_run runs in threads)


def one_run(env, args, label, params):
    """One sandbox: reference server up, then the requested command."""
    out_dir = Path(args.out) / label
    out_dir.mkdir(parents=True, exist_ok=True)
    sc = env.cfg["scenario"]
    sb = BACKEND.create(env.image(), resources=B.Resources(**env.sandbox), timeout_s=args.timeout,
                        entrypoint="sleep infinity", run_id=f"ref-{label}", purpose="reference")
    LIVE.add(sb)
    log(label, f"sandbox {sb.id} ({BACKEND.name}); waiting for the GPU")
    try:
        log(label, sh(sb, label, "nvidia-smi -L", timeout=7200, quiet=True)[1].strip())
        # The task files -- /ref/launch.sh among them -- are rendered per run, not baked into the image, so
        # they have to be written here exactly as runner/run.py writes them before starting an agent.
        # Without this the launch loop polls for a script that cannot exist and holds a GPU until its
        # timeout expires, 25 minutes later, having measured nothing.
        put_files(sb, env.task_files(f"ref-{label}", time.time()))
        for spec in args.put or []:
            local, _, remote = spec.partition(":")
            put_files(sb, {remote or f"/tmp/{Path(local).name}": Path(local).read_text()})
        if sh(sb, label, LAUNCH, timeout=1800)[0] != 0:
            fetch(sb, "/tmp/server.log", out_dir / "server.log")
            return label, {"error": "the reference server did not start"}
        base = plugin_env(sc)
        if args.what == "exec":
            plugin = args.name or sc["traffic"]
            code, out = sh(sb, label, exec_command(plugin, base, args.cmd), timeout=args.timeout)
            result = {"exit_code": code, "output": out[-4000:]}
        elif args.what == "test" and args.calibrate:
            result = calibrate_test(sb, label, base, args, out_dir)
        else:
            kind, name = ("traffic", sc["traffic"]) if args.what == "traffic" else ("tests", args.name)
            envs = " ".join(f"{ENV_NAME.get(k, k.upper())}={v}" for k, v in params.items())
            slo = json.dumps(sc["slo"]) if args.what == "traffic" and sc.get("slo") and not args.no_slo else ""
            code, _ = sh(sb, label, f"{base} {envs} " + (f"SLO='{slo}' " if slo else "") +
                         f"bash /{kind}/{name}/run.sh", timeout=args.timeout)
            fetch(sb, "/tmp/result/result.json", out_dir / "result.json")
            fetch(sb, "/tmp/result/details.json", out_dir / "details.json")
            try:
                result = json.loads((out_dir / "result.json").read_text())
            except (OSError, ValueError):
                result = {"error": f"no result.json (exit {code})"}
        for remote in args.fetch or []:
            fetch(sb, remote, out_dir / Path(remote).name)
        fetch(sb, "/tmp/server.log", out_dir / "server.log")
        (out_dir / "params.json").write_text(json.dumps({"task": args.task, "what": args.what, "name": args.name,
                                                         "params": params}, indent=2) + "\n")
        return label, result
    finally:
        try:                            # Stop may have released it already; a failed second release must not
            sb.terminate()              # replace the SystemExit unwinding through here
        except Exception as e:  # noqa: BLE001
            log(label, f"release: {type(e).__name__}: {str(e)[:120]}")
        LIVE.discard(sb)
        log(label, "sandbox terminated")


def calibrate_test(sb, label, base, args, out_dir):
    """The test as the reference: gate_rules.reference_runs runs with REFERENCE_RUN=1 on one server, then the
    test's own calibrate.py over them. Writes run-<i>/ and calibration.json, plus reference.json -- the test's
    file with the derived gates applied -- ready for tasks/<task>/calibration/tests/<name>/."""
    plugin = f"/tests/{args.name}"
    ref = json.loads(sb.exec(f"cat {plugin}/reference.json", timeout=60).text)
    n = int((ref.get("gate_rules") or {}).get("reference_runs") or 0)
    if not n:
        return {"error": f"{args.name} has no gate_rules: its gates are fixed; run it without --calibrate"}
    dirs = []
    for i in range(1, n + 1):
        log(label, f"reference run {i}/{n}")
        d = f"/tmp/result-{i}"
        sh(sb, label, f"export {base}; RESULT_DIR={d} REFERENCE_RUN=1 bash {plugin}/run.sh", timeout=args.timeout)
        for f in ("result.json", "details.json"):
            fetch(sb, f"{d}/{f}", out_dir / f"run-{i}" / f)
        dirs.append(d)
    code, out = sh(sb, label, f"python3 {plugin}/calibrate.py {' '.join(dirs)}", timeout=600, quiet=True)
    try:
        c = json.loads(out)
    except ValueError:
        return {"error": f"calibrate.py failed (exit {code}): {out[-800:]}"}
    (out_dir / "calibration.json").write_text(json.dumps(c, indent=2) + "\n")
    ref["gates"] = c["gates"]
    for key, val in (c.get("update") or {}).items():
        ref[key] = {**ref[key], **val} if isinstance(val, dict) and isinstance(ref.get(key), dict) else val
    ref["calibration"] = {"engine": "the task's reference engine and command", "hardware": "the task's hardware",
                          "runs": c.get("runs") or [], "method": c.get("method", ""),
                          "reference_passes": c.get("reference_passes")}
    (out_dir / "reference.json").write_text(json.dumps(ref, indent=2) + "\n")
    return {"gate": int(bool(c.get("reference_passes"))), "summary": "derived gates " + json.dumps(c["gates"])
            + ("" if c.get("reference_passes") else " -- a reference run does NOT pass them")}


def _terminate(signum, _frame):
    # The sweep's sandboxes live in worker threads, whose `finally` a signal in the main thread never reaches:
    # a stopped run on Daytona left its GPU sandbox running. Release every one here, first.
    for sb in list(LIVE):
        try:
            sb.terminate()
            log("stop", f"sandbox {sb.id} released")
        except Exception:  # noqa: BLE001
            pass
    # Without this, SIGTERM killed the process outright: no `finally` ran, and every sandbox it had started kept
    # its GPU until its own timeout. Raising here unwinds each one_run through its `finally: sb.terminate()`.
    try:                                # creates still in flight have no handle yet: release them by token
        from backends import daytona_backend
        daytona_backend.release_pending()
    except Exception:  # noqa: BLE001
        pass
    raise SystemExit(128 + signum)


def main():
    signal.signal(signal.SIGTERM, _terminate)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("what", choices=["traffic", "test", "exec"])
    ap.add_argument("--name", help="test name, or the venv to use for `exec` (default: the task's traffic)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="traffic parameter")
    ap.add_argument("--sweep", metavar="KEY=V1,V2,...", help="one sandbox per value, in parallel")
    ap.add_argument("--cmd", help="for `exec`: the command to run ($PLUGIN_PY is the plugin's venv python)")
    ap.add_argument("--fetch", action="append", help="extra sandbox files to copy into the output directory")
    ap.add_argument("--put", action="append", metavar="LOCAL[:REMOTE]",
                    help="copy a host file into the sandbox before running; the calibration tools live here, "
                         "not in the image, so `exec` needs this to run one (default remote: /tmp/<basename>)")
    ap.add_argument("--calibrate", action="store_true",
                    help="for `test`: run it as the reference (gate_rules.reference_runs x REFERENCE_RUN=1) and "
                         "derive its gates with its calibrate.py")
    ap.add_argument("--no-slo", action="store_true", help="do not pass the task's SLO (report metrics without gating)")
    ap.add_argument("--out", default="calibration")
    ap.add_argument("--timeout", type=int, default=3 * 3600)
    ap.add_argument("--backend", choices=B.names(), default=None,
                    help=f"where the sandboxes run (default: $SERVING_ENV_BACKEND, else the task's hardware, else {B.DEFAULT})")
    args = ap.parse_args()
    if args.what == "test" and not args.name:
        ap.error("--name is required for `test`")
    if args.what == "exec" and not args.cmd:
        ap.error("--cmd is required for `exec`")

    env = env_module.Environment(args.task)
    global BACKEND
    BACKEND = B.get_backend(args.backend, env.backend)
    # Start from the task's own presets, not the plugin's defaults. task.toml fixes the values the CUSTOMER
    # buys -- for the 9B, duration_s = 600 -- while reference.json carries the plugin's development default,
    # 1200. Without this a sweep measures a window acceptance never uses, and the thresholds derived from it
    # would be calibrated against a run twice as long as the graded one. --set still wins, so an explicit
    # override is still possible; the presets only fill what the caller did not name.
    presets = {}
    if args.what == "traffic":
        presets = {k: v for k, v in (env.cfg["scenario"].get("traffic_params") or {}).items()}
        if presets:
            log("presets", "from task.toml: " + ", ".join(f"{k}={v}" for k, v in sorted(presets.items())))
    fixed = dict(presets)
    for item in args.set:
        key, _, value = item.partition("=")
        fixed[key] = value
    runs = [("run", fixed)]
    if args.sweep:
        key, _, values = args.sweep.partition("=")
        runs = [(f"{key}-{v}", {**fixed, key: v}) for v in values.split(",")]

    BACKEND.build(env.image())          # once, before the parallel sandboxes: they share the image
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(runs)) as pool:
        futures = [pool.submit(one_run, env, args, label, params) for label, params in runs]
        for future in concurrent.futures.as_completed(futures):
            label, result = future.result()
            log(label, result.get("summary") or json.dumps(result)[:300])
    print(f"\nresults in {Path(args.out).resolve()}/")


if __name__ == "__main__":
    main()
