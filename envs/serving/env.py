"""The serving environment as an Environment (see runner/ARCHITECTURE.md): the task machine, the per-run task files,
the task interface values, and acceptance. Nothing here knows which agent will work on the task.

This file plus render.py, templates/ and runtime/ are the reusable template. A task (tasks/<name>/task.toml) composes
components/: one model, one hardware, one traffic (it defines the score) and one or more tests (they gate behaviour)."""
from pathlib import Path

import render
import task_store

HERE = Path(__file__).resolve().parent
VENVS = "/opt/serving-env/venvs"


class Environment:
    name = "serving"

    def __init__(self, task, minutes=None, brief=None, **_):
        self.task = task
        self.cfg = render.resolve(task, {"minutes": minutes})       # from the task's own dataset entry, only
        self.cfg["brief"] = brief or "standard"                     # which brief; acceptance never reads it
        self.source = self.cfg["source"]      # which entry: {"kind": "dataset", "repo", "revision"} -- see task_store
        sc, hw = self.cfg["scenario"], self.cfg["hardware"]
        # What the task machine needs, in the execution backends' terms (backends.Resources). The GPU is the
        # task's: every reference number was measured on it, and a backend that cannot provide it says so.
        self.sandbox = {"gpu_type": hw["gpu_type"], "gpus": hw["gpus"], "cpu": hw["cpus"],
                        "memory_mb": hw["memory_mb"]}
        self.backend = sc.get("backend", "modal")    # the default place to run it: where its GPU is
        self.budget_s = int(self.cfg["hours"] * 3600)
        self.plugins = [("traffic", sc["traffic"])] + [("tests", t) for t in sc["tests"]]
        self.artifacts = ["/engagement", "/workspace"]

    # ------------------------------------------------------------------ the machine
    def image(self):
        """What the task machine must contain, as plain data -- {"base": ..., "steps": [...]} in the execution
        backends' ImageSpec vocabulary (run / copy / env). The environment describes the machine; the backend
        (backends/: Modal, local Docker, ...) decides how to build it, so nothing here imports either."""
        sc, model = self.cfg["scenario"], self.cfg["model"]
        steps = []
        run = lambda *cmds: steps.extend({"run": c} for c in cmds)                          # noqa: E731
        copy = lambda src, dst, ignore=(): steps.append({"copy": str(src), "to": dst, "ignore": list(ignore)})  # noqa: E731

        steps.append({"model": model["hf_repo"], "revision": model["revision"], "to": model["path"]})
        run("pip install -q uv")
        if any(kind == "tests" and name in ("code-execution", "serving-test-code-execution")
               for kind, name in self.plugins):
            # Only this plugin executes generated programs. Its jail uses Docker's
            # existing SYS_CHROOT capability, drops root, then installs a syscall allowlist.
            run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y "
                "--no-install-recommends libseccomp2 python3 "
                "&& rm -rf /var/lib/apt/lists/*")
        # A speculative-decoding reference needs its draft weights too. Baked into the image rather than
        # fetched at server start: the sandbox is firewalled, and a download on every launch would be paid
        # for by every measurement the agent takes, not just the first.
        if model.get("draft_hf_repo"):
            steps.append({"model": model["draft_hf_repo"], "revision": model["draft_revision"],
                          "to": model["draft_path"]})
        for kind, name in self.plugins:           # one venv per plugin, from its pinned requirements
            req = task_store.dataset_dir(self.task) / kind / name / "requirements.txt"
            if req.exists():
                copy(req, f"/opt/serving-env/requirements/{name}.txt")
                run(f"uv venv -q --python 3.12 {VENVS}/{name}",
                    f"uv pip install -q --index-strategy unsafe-best-match --python {VENVS}/{name}/bin/python "
                    f"-r /opt/serving-env/requirements/{name}.txt")
        run(f"mkdir -p /workspace /engagement /ref && ln -sfn {sc['engine_source']} /ref/sglang")
        run(*sc.get("engine_setup", ()))    # what a pinned image needs before it is the engine the brief describes
        # Copy from the task's dataset entry rather than components/, ensuring code, data, and calibration match
        # this specific model and GPU.
        entry = task_store.dataset_dir(self.task)
        for kind, name in self.plugins:           # development copies (dev seed); acceptance brings its own
            copy(entry / kind / name, f"/{kind}/{name}", ignore=["__pycache__", "*.pyc"])
        copy(HERE / "runtime" / "finish.py", "/usr/local/bin/finish")                        # the one tool
        run("chmod +x /usr/local/bin/finish")
        copy(HERE / "runtime" / "precision.py", "/usr/local/bin/precision-check")         # what the grader checks
        run("chmod +x /usr/local/bin/precision-check")
        copy(HERE / "runtime" / "setup_check.py", "/usr/local/bin/setup-check")         # finish runs it too
        run("chmod +x /usr/local/bin/setup-check")
        return {"base": sc["base_image"], "steps": steps}

    # ------------------------------------------------------------------ a run
    def task_files(self, run_id, start):
        return {"/" + rel: content for rel, content in render.render(self.cfg, run_id, start).items()}

    def task_interface(self):
        return {
            "TASK_INSTRUCTION": "/engagement/instruction.md",
            "TASK_CONTEXT": "/engagement/context.md",
            # The interface the deliverable must implement. Separate from TASK_INSTRUCTION because it has a
            # different lifetime: the brief is read once at the start, while this is consulted every time
            # serve.sh is written or changed -- which is hours later, after the brief has been compacted
            # away. A harness that keeps an always-on layer can pin it there without knowing what serving is.
            "TASK_CONTRACT": "/ref/CONTRACT.md",
            "TASK_WORKDIR": "/workspace",
            "TASK_ENGINE": "/ref/sglang",               # the engine's source, a git checkout
            "TASK_FINISH_CMD": "finish -m",             # the one command the environment adds
            "TASK_DONE_CMD": "finish --check",
            "TASK_SET_ASIDE_FINISH_CMD": "finish --set-aside",   # a finish with budget left is resumed (agents/_lib)
            "TASK_ORACLE": "/engagement/oracle.sh",     # the reference deliverable, for agents/oracle
        }

    def acceptance(self):
        entry = task_store.dataset_dir(self.task)
        upload = {f"/grader/{kind}/{name}": entry / kind / name for kind, name in self.plugins}
        upload["/grader/runtime"] = HERE / "runtime"
        record = task_store.record_path(self.task)
        if record:
            upload["/grader/record.json"] = record
        # Grader-only overrides replace the development reference.json with the hidden evaluation seed, its
        # recorded probes, and this task's exact pricing. They always come from this task's own entry, never a
        # shared traffic directory.
        overrides = {}
        for kind, name in self.plugins:
            src = entry / "grader" / kind / name
            if src.exists():
                for f in src.rglob("*"):
                    if f.is_file():
                        overrides[f"/grader/{kind}/{name}/{f.relative_to(src)}"] = f
        est = self.cfg["eval"]
        timeout = est.get("ready_timeout_s", 1200) + est.get("traffic_timeout_s", 2400) + sum(
            est.get("test_timeout_s", {}).get(t, 5400) for t in self.cfg["scenario"]["tests"]) + 600
        command = ["python3", "/grader/runtime/accept.py"]
        dev = self.cfg.get("report_dev_seeds") or []
        if dev:                                   # an engagement asks for its dev seeds measured too (report only)
            command += ["--report-dev-seeds", ",".join(str(int(s)) for s in dev)]
            timeout += len(dev) * est.get("traffic_timeout_s", 2400)
        return {"upload": upload, "overrides": overrides, "command": command,
                "result": "/engagement/acceptance/result.json", "progress": "/engagement/acceptance/progress.json",
                "outputs": "/engagement/acceptance", "timeout_s": timeout}

    def summarize_acceptance(self, result):
        """Record both seeds' numbers beside the reward, so it cannot be read against the wrong one.

        The two seeds do different jobs and neither substitutes for the other:

          dev seed      what the AGENT can run. The SLO is set from it, because a limit the agent cannot
                        reproduce is a limit it cannot engineer against.
          grader seed   what DECIDES. Income is compared here, because that is the run that is scored.

        They are not interchangeable workloads. On this task seed 1 puts 5.88M input tokens through the
        600 s window and seed 20260915 puts 2.80M, so income differs by a factor the server has no say in:
        the reference earns $13.2183 on one and $7.5932 on the other. A reward of $9.0878 read against the
        dev figure looks like a 31% regression and against the grader figure is a 20% improvement. Recording
        one number without the other is how that mistake gets made, so record both."""
        import json as _json
        traffic = self.cfg["scenario"]["traffic"]
        out = {}
        try:
            entry = task_store.dataset_dir(self.task)
            dev = _json.loads((entry / "traffic" / traffic / "reference.json").read_text())
            grader_path = entry / "grader" / "traffic" / traffic / "reference.json"
            grader = _json.loads(grader_path.read_text()) if grader_path.is_file() else {}
        except Exception:  # noqa: BLE001
            return out

        def rungs(d):
            rm = d.get("reference_measurements") or {}
            return rm.get("by_concurrency") or rm.get("by_request_rate") or {}

        def at(d, load):
            if load is None:
                return None
            return (rungs(d) or {}).get(str(load)) or (rungs(d) or {}).get(str(float(load)))

        # Resolve the active load knob from the traffic metrics (`concurrency` for closed-loop session replay,
        # `request_rate` for open-loop Poisson arrivals).
        tm = (result.get("traffic") or {}).get("metrics") or {}
        load = next((tm[k] for k in ("concurrency", "request_rate") if tm.get(k) is not None), None)
        earned = ((result.get("traffic") or {}).get("metrics") or {}).get("income_per_gpu_hour")
        ref_dev, ref_grader = at(dev, load), at(grader, load)
        out["reference"] = {
            "load": load,
            "dev_seed": {"seed": (dev.get("run") or {}).get("seed"),
                         "income_per_gpu_hour": (ref_dev or {}).get("income_per_gpu_hour"),
                         "ttft_s": (ref_dev or {}).get("ttft_s"),
                         "stream_tokens_per_s": (ref_dev or {}).get("stream_tokens_per_s"),
                         "role": "the SLO is set from this; the agent can reproduce it"},
            "grader_seed": {"seed": (grader.get("run") or {}).get("seed"),
                            "income_per_gpu_hour": (ref_grader or {}).get("income_per_gpu_hour"),
                            "ttft_s": (ref_grader or {}).get("ttft_s"),
                            "stream_tokens_per_s": (ref_grader or {}).get("stream_tokens_per_s"),
                            "role": "income is compared against this; it is the run that was graded"},
        }
        ref = (ref_grader or {}).get("income_per_gpu_hour")
        if earned is not None and ref:
            out["reference"]["income_vs_grader_seed"] = round(earned / ref, 4)

        # What the DELIVERED config did on every grader seed, measured by us: income AND the SLO outcome,
        # side by side. The SLO is the customer's requirement; whether it also gated the run is `slo_gate`.
        # A run's result is this pair per seed, not the reward alone -- there is no leaderboard to collapse
        # it for. Every row here is a run this harness performed; an agent's own report is not one.
        runs = result.get("traffic_runs") or []
        if runs:
            def row(r):
                m = r.get("metrics") or {}
                return {"seed": r.get("seed"), "gate": r.get("gate"),
                        "income_per_gpu_hour": m.get("income_per_gpu_hour"),
                        "slo_met": m.get("slo_met"),
                        "ttft_p90_s": m.get("ttft_p90_s"), "stream_tps_p10": m.get("stream_tps_p10"),
                        "tpot_p90_s": m.get("tpot_p90_s"),
                        "requests_completed": m.get("requests_completed"),
                        "requests_failed": m.get("requests_failed"),
                        "requests_aborted": m.get("requests_aborted")}
            rows = [row(r) for r in runs]
            out["delivered"] = {
                "load": load,
                "slo_gate": result.get("slo_gate", True),
                "grader_seeds": rows,
                "slo_met_on_every_seed": all(r["slo_met"] for r in rows) if all(r["slo_met"] is not None for r in rows) else None,
                "income_mean": round(sum(r["income_per_gpu_hour"] for r in rows if r["income_per_gpu_hour"] is not None)
                                     / max(1, sum(1 for r in rows if r["income_per_gpu_hour"] is not None)), 4),
                "note": "measured by this harness on the delivered configuration, one row per grader seed; "
                        "the result is (SLO met?, income) per seed" + ("" if result.get("slo_gate", True) else
                        " -- the SLO is reported, not gated, on this task"),
            }
        return out

    def acceptance_inputs(self, files_dir):
        """For acceptance in a fresh sandbox: which collected artifacts (under files_dir, laid out like the sandbox)
        must be put back first. Here: the snapshot `finish` took (if any) and the final workspace."""
        files_dir = Path(files_dir)
        # accept.py restores `/engagement/final` over `/workspace` when present, so upload the live `/workspace`
        # only when no `finish` snapshot exists, avoiding redundant multi-gigabyte worktree transfers.
        remotes = ["/engagement/final", "/engagement/finish.json"]
        if not (files_dir / "engagement" / "final" / "workspace").is_dir():
            remotes.append("/workspace")
        return {remote: files_dir / remote.lstrip("/") for remote in remotes if (files_dir / remote.lstrip("/")).exists()}
