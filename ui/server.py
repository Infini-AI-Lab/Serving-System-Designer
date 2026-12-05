#!/usr/bin/env python3
"""The console: one customer engagement at a time -- validate, reference, optimize. See ui/README.md.

    .venv/bin/python ui/server.py [--port 8777]

Runs on 127.0.0.1 only. It starts GPU work, and it holds the customer's Hugging Face token and model API key in
this process's memory for as long as the engagement needs them: never on disk, never in a log, never sent back to
the page. A restarted server has forgotten them, and the page asks again.
"""
import argparse
import json
import mimetypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import engagement as E  # noqa: E402
import transcript_reader as T  # noqa: E402
import design_board as DB  # noqa: E402

PYTHON = str(REPO / ".venv" / "bin" / "python") if (REPO / ".venv" / "bin" / "python").exists() else sys.executable
RUN_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
STAGES = ("validate", "reference", "optimize")          # the stages that own a process
# What the page shows: acceptance is the 4th stage. It is the same runner process as optimize (it starts by itself
# when the agent stops, and grades what it delivered), so it has no process or state of its own: its state is
# derived from the run record (phase acceptance / done), and it gets its own page, bar and log.
VIEW_STAGES = STAGES + ("acceptance",)
AGENT_DONE = ("agent_done", "acceptance", "done")         # run phases after the agent stopped

SECRETS = {}          # eid -> {"hf_token", "api_key"}: memory only
PROCS = {}            # (eid, stage) -> Popen | Thread
LOCK = threading.Lock()


# ------------------------------------------------------------------------------------------------------- state

def current():
    eid = E.current_eid()
    if eid is None:
        eid = E.new_eid()
        E.save_state(E.fresh_state(eid))
        E.set_current(eid)
    return eid


def stage_log(eid, stage):
    return E.eng_dir(eid) / f"{'optimize' if stage == 'acceptance' else stage}.log"


def acceptance_view(st):
    """The 4th stage, from the optimize run's record: pending until the agent stops, running while the runner
    grades, then done (with the reward) -- or interrupted/stopped/failed with the run."""
    o = st["stages"]["optimize"]
    rec = T.run_record(o.get("run_id", "")) if o.get("run_id") else {}
    phase = rec.get("phase")
    acc = rec.get("acceptance") or {}
    view = {"status": "pending", "running": False, "run_id": o.get("run_id")}
    if phase in ("agent_done", "acceptance"):
        alive = o.get("status") == "running"
        view.update(status="running" if alive else (o.get("status") or "interrupted"), running=alive,
                    started=rec.get("agent_stopped_at"))
    elif phase == "done":
        view.update(status="done", started=rec.get("agent_stopped_at"), ended=o.get("ended") or rec.get("ended_at"),
                    reward=acc.get("reward"), gates=acc.get("gates"))
    elif rec.get("agent_stopped_at") and o.get("status") in ("fail", "stopped", "interrupted"):
        view.update(status=o["status"], started=rec.get("agent_stopped_at"))
    return view, phase


def pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def running(eid, stage):
    p = PROCS.get((eid, stage))
    if p is not None:
        return p.is_alive() if isinstance(p, threading.Thread) else p.poll() is None
    # Started by an earlier server process: the stage's own process outlives the console, so ask it directly.
    st = E.load_state(eid) or {}
    cur = (st.get("stages") or {}).get(stage) or {}
    return cur.get("status") == "running" and pid_alive(cur.get("pid"))


def reconcile(eid):
    """A stage recorded as running whose process is gone -- the console restarted while it ran, or it was killed --
    gets its real outcome: an optimize run from its run.json, anything else is marked interrupted."""
    with LOCK:
        st = E.load_state(eid)
        if not st:
            return
        changed = False
        for s in STAGES:
            cur = st["stages"][s]
            if cur.get("status") != "running" or running(eid, s):
                continue
            if s == "optimize":
                rec = T.run_record(cur.get("run_id", ""))
                acc = rec.get("acceptance") or {}
                cur.update(status="done" if rec.get("phase") == "done" else "interrupted", reward=acc.get("reward"),
                           ended=rec.get("ended_at") or time.time())
            else:
                cur.update(status="interrupted", ended=time.time())
            changed = True
        if changed:
            E.save_state(st)


def public_state(eid):
    reconcile(eid)
    st = E.load_state(eid) or E.fresh_state(eid)
    for s in STAGES:
        st["stages"][s]["running"] = running(eid, s)
    acc, phase = acceptance_view(st)
    st["stages"]["acceptance"] = acc
    o = st["stages"]["optimize"]
    o["waiting_gpu"] = phase == "waiting_gpu"
    if o.get("run_id") and o.get("status") in ("fail", "stopped", "interrupted"):
        o["never_ran"] = not T.run_record(o["run_id"]).get("started_at")
    if phase in AGENT_DONE:                 # the agent's stage is over; the same process now runs acceptance
        o["running"] = False
        o["agent_finished"] = True
        if o.get("status") == "running":
            o["status"] = "done"
    sec = SECRETS.get(eid, {})
    st["secrets"] = {"hf_token": bool(sec.get("hf_token")), "api_key": bool(sec.get("api_key")),
                     "modal_token": bool(sec.get("modal_token_id") and sec.get("modal_token_secret")),
                     "daytona_key": bool(sec.get("daytona_api_key"))}
    return st


def reset_after(st, stage):
    """Changing an earlier stage invalidates every later one -- its state and its log, which would otherwise be
    streamed under a stage that now says pending."""
    for s in STAGES[STAGES.index(stage) + 1:]:
        st["stages"][s] = {"status": "pending"}
        stage_log(st["eid"], s).unlink(missing_ok=True)


# ------------------------------------------------------------------------------------------------------- stages

def start_validate(body):
    eid = current()
    if any(running(eid, s) for s in STAGES):
        raise ValueError("a stage is still running: stop it first, or start a new engagement")
    config = body.get("config") or {}
    given = body.get("secrets") or {}
    sec = SECRETS.setdefault(eid, {})
    for k in ("hf_token", "api_key", "modal_token_id", "modal_token_secret", "daytona_api_key"):   # blank keeps
        if (given.get(k) or "").strip():
            sec[k] = given[k].strip()
    st = E.load_state(eid) or E.fresh_state(eid)
    st["input"] = config                              # the form as submitted (no secrets), to refill the page
    previous = st.get("config")                       # what the entry (and any reference) was built from
    st["stages"]["validate"] = {"status": "running", "started": time.time(), "checks": []}
    E.save_state(st)
    log = stage_log(eid, "validate")
    log.write_text("")

    def work():
        def emit(c):
            mark = {"ok": "✓", "warn": "!", "fail": "✗"}[c["status"]]
            with open(log, "a") as f:
                f.write(f"[validate {time.strftime('%H:%M:%S')}] {mark} {c['label']}: {c['detail']}\n")
            with LOCK:
                s = E.load_state(eid)
                s["stages"]["validate"]["checks"].append(c)
                E.save_state(s)
        try:
            norm, checks, ok = E.validate(eid, config, dict(sec), emit)
            # The agent and its budget are not part of what the reference measured. When nothing else changed, the
            # entry keeps its measurements (only `hours` is rewritten) and the reference stands.
            same = ok and previous and E.entry_inputs(previous) == E.entry_inputs(norm)
            measured = (E.load_state(eid)["stages"]["reference"].get("status") or "pending") != "pending"
            if ok and previous and not same and measured:
                # A reference has been measured against the current entry. Never rebuild it under the reference:
                # that silently discards hours of measurements (and the gates derived from them).
                ok = False
                c = {"id": "locked", "label": "Configuration", "status": "fail",
                     "detail": "differs from what the reference measured (" + ", ".join(E.changed_inputs(previous, norm))
                               + "): start a new engagement to change it. Nothing was changed.", "t": time.time()}
                emit(c)
            if same:
                E.set_hours(eid, norm["hours"])
                note = "only the agent or the budget changed: the entry and the reference are kept"
            elif ok:
                E.build_entry(eid, norm)
                note = f"entry written: {E.entry_dir(eid)}"
            if ok:
                with open(log, "a") as f:
                    f.write(f"[validate {time.strftime('%H:%M:%S')}] {note}\n")
            with LOCK:
                s = E.load_state(eid)
                # A failed validation changes nothing downstream: the last valid config, its entry and any reference
                # stand until a validation passes -- but nothing can start until one does.
                s["config"] = norm if ok else previous
                s["stages"]["validate"].update(status="ok" if ok else "fail", ended=time.time())
                if ok and not same:
                    reset_after(s, "validate")
                E.save_state(s)
        except Exception as e:  # noqa: BLE001
            with open(log, "a") as f:
                f.write(f"[validate] ✗ internal error: {type(e).__name__}: {e}\n")
            with LOCK:
                s = E.load_state(eid)
                s["stages"]["validate"].update(status="fail", ended=time.time(), error=str(e)[:400])
                E.save_state(s)

    t = threading.Thread(target=work, daemon=True)
    PROCS[(eid, "validate")] = t
    t.start()
    return {"eid": eid}


def spawn(eid, stage, cmd, provider=None, extra_env=None):
    log = stage_log(eid, stage)
    env = {**E.subprocess_env(eid, SECRETS.get(eid, {}), provider), **(extra_env or {})}
    with open(log, "wb") as out:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT, env=env,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    PROCS[(eid, stage)] = p
    with LOCK:
        st = E.load_state(eid)
        st["stages"][stage]["pid"] = p.pid
        E.save_state(st)
    threading.Thread(target=watch, args=(eid, stage, p), daemon=True).start()
    return p


def watch(eid, stage, p):
    """When a stage's process exits, make sure its state says so, whatever the process managed to write."""
    code = p.wait()
    with LOCK:
        s = E.load_state(eid)
        cur = s["stages"][stage]
        if stage == "optimize":
            rec = T.run_record(cur.get("run_id", ""))
            acc = rec.get("acceptance") or {}
            cur.update(status="done" if rec.get("phase") == "done" else ("stopped" if cur.get("stopping") else
                                                                          "fail"),
                       ended=time.time(), exit=code, reward=acc.get("reward"))
        elif cur.get("status") == "running":
            cur.update(status="stopped" if cur.get("stopping") else "fail", ended=time.time(), exit=code)
        E.save_state(s)


def set_secrets(body):
    """Hand the console its secrets again (they live in memory only, so a console restart forgets them) without
    validating: re-validation is for changed inputs, not for keys. Blank fields keep what is held."""
    eid = current()
    sec = SECRETS.setdefault(eid, {})
    for k in ("hf_token", "api_key", "modal_token_id", "modal_token_secret", "daytona_api_key"):
        v = ((body.get("secrets") or {}).get(k) or "").strip()
        if v:
            sec[k] = v
    return public_state(eid)["secrets"]


def need_modal_token(eid, st):
    """The cloud backend's credential, which lives in memory only: a restarted console must be given it again."""
    backend = ((st.get("config") or {}).get("hardware") or {}).get("backend")
    sec = SECRETS.get(eid, {})
    if backend == "modal" and not (sec.get("modal_token_id") and sec.get("modal_token_secret")):
        raise ValueError("this server does not hold your Modal token (it restarted?): re-enter it")
    if backend == "daytona" and not sec.get("daytona_api_key"):
        raise ValueError("this server does not hold your Daytona API key (it restarted?): re-enter it")


def start_reference(_body):
    eid = current()
    st = E.load_state(eid)
    if st["stages"]["validate"].get("status") != "ok":
        raise ValueError("validate the configuration first")
    if any(running(eid, s) for s in STAGES):
        raise ValueError("a stage is still running")
    # Frozen like the configuration: a passed reference is the bar the agent is measured against, and once the
    # agent has started it is part of the record. A failed or stopped reference can be measured again before that.
    if st["stages"]["reference"].get("status") == "ok":
        raise ValueError("the reference is measured and frozen: start a new engagement to measure another")
    if st["stages"]["optimize"].get("status", "pending") != "pending":
        raise ValueError("the agent has been measured against this reference: it is frozen")
    need_modal_token(eid, st)
    st["stages"]["reference"] = {"status": "running", "started": time.time(), "step": "starting"}
    reset_after(st, "reference")
    E.save_state(st)
    spawn(eid, "reference", [PYTHON, "ui/reference.py", "--eid", eid])
    return {"eid": eid}


def start_optimize(_body):
    eid = current()
    st = E.load_state(eid)
    if st["stages"]["validate"].get("status") != "ok":
        raise ValueError("the configuration does not validate: fix it and validate again")
    if st["stages"]["reference"].get("status") != "ok":
        raise ValueError("measure the reference first")
    if not st["stages"]["reference"].get("slo") or st["stages"]["reference"].get("load") is None:
        raise ValueError("choose the load and the SLO first: the agent is told them, and it is judged against them")
    if any(running(eid, s) for s in STAGES):
        raise ValueError("a stage is still running")
    o = st["stages"]["optimize"]
    if o.get("status", "pending") != "pending":
        rec = T.run_record(o.get("run_id", "")) if o.get("run_id") else {}
        never_ran = o.get("status") in ("fail", "stopped", "interrupted") and not rec.get("started_at")
        if not never_ran:      # frozen once the agent has run; a start that never reached the agent may be retried
            raise ValueError("this engagement's agent has run (optimize is frozen): start a new engagement to run another")
    need_modal_token(eid, st)
    if not SECRETS.get(eid, {}).get("api_key"):
        raise ValueError("this server does not hold the model API key (it restarted?): re-enter it")
    a = st["config"]["agent"]
    agent_name = a.get("name") or "s800-ssd"
    run_id = f"{E.task_name(eid)}-{agent_name}-{time.strftime('%H%M%S')}"
    cmd = [PYTHON, "runner/run.py", "--env", "serving", "--task", E.task_name(eid), "--agent", agent_name,
           "--accept", "full", "--run-id", run_id,
           "--set", f"model={a['model']}", "--set", f"base_url={a['base_url']}", "--set", f"effort={a['effort']}"]
    st["stages"]["optimize"] = {"status": "running", "started": time.time(), "run_id": run_id,
                                "budget_s": int(st["config"]["hours"] * 3600)}
    E.save_state(st)
    hw = st["config"].get("hardware") or {}
    # Spot reaches only the agent's phase: the runner asks for it as purpose "agent" and grades on-demand.
    spawn(eid, "optimize", cmd, provider=a["provider"],
          extra_env={"DAYTONA_SPOT": "1"} if hw.get("backend") == "daytona" and hw.get("spot") else None)
    return {"eid": eid, "run_id": run_id}


def stop_stage(body):
    eid = current()
    stage = body.get("stage")
    if stage not in VIEW_STAGES:
        raise ValueError("bad stage")
    stage = "optimize" if stage == "acceptance" else stage      # one process runs both
    p = PROCS.get((eid, stage))
    if p is None or isinstance(p, threading.Thread) or p.poll() is not None:
        return {"stopped": False, "detail": "not running"}
    with LOCK:
        s = E.load_state(eid)
        s["stages"][stage]["stopping"] = True
        E.save_state(s)
    os.killpg(os.getpgid(p.pid), signal.SIGTERM)   # the runner and reference.py release their sandboxes on SIGTERM
    return {"stopped": True}


def new_engagement(_body):
    eid = E.current_eid()
    if eid and any(running(eid, s) for s in STAGES):
        raise ValueError("a stage is still running: stop it first")
    eid = E.new_eid()
    E.save_state(E.fresh_state(eid))
    E.set_current(eid)
    return public_state(eid)


def optimize_progress():
    """Two bars, one per stage. optimize: the agent's share of its budget, 0-100% (100% once it stops).
    acceptance: elapsed against the measured estimate in the entry (estimate_min.acceptance), capped at 99% until
    the run is done; 100% is a finished run with its reward. `percent` is the stage the run is in."""
    eid = current()
    st = E.load_state(eid)
    o = st["stages"]["optimize"]
    rec = T.run_record(o.get("run_id", "")) if o.get("run_id") else {}
    budget = rec.get("budget_s") or o.get("budget_s") or 1
    phase = rec.get("phase") or ("starting" if o.get("status") == "running" else o.get("status"))
    now = time.time()
    started = rec.get("started_at") if isinstance(rec.get("started_at"), (int, float)) else None
    stopped = rec.get("agent_stopped_at")
    agent_s = ((stopped or now) - started) if started else 0
    try:
        import tomllib
        est = tomllib.loads((E.entry_dir(eid) / "task.toml").read_text())["eval"]["estimate_min"]
        accept_est = 60 * float(est.get("acceptance") or est.get("traffic+tests") or 0) or None
    except (OSError, KeyError, ValueError):
        accept_est = None
    agent_pct = 100.0 if phase in AGENT_DONE else 100.0 * max(0.0, min(1.0, agent_s / budget))
    accept_s = 0
    if phase == "done":
        accept_pct = 100.0
        accept_s = (o.get("ended") or rec.get("ended_at") or now) - (stopped or now)
    elif phase in ("agent_done", "acceptance"):
        accept_s = now - (stopped or now)
        accept_pct = min(99.0, 100.0 * accept_s / accept_est) if accept_est else 50.0
    else:
        accept_pct = 0.0
    acc = rec.get("acceptance") or {}
    pct = accept_pct if phase in AGENT_DONE else agent_pct
    waiting = {"waiting_for": rec.get("waiting_for"), "waiting_s": int(now - rec["waiting_since"])} \
        if phase == "waiting_gpu" and rec.get("waiting_since") else {}
    return {**waiting, "phase": phase, "percent": round(pct, 1), "agent_percent": round(agent_pct, 1),
            "acceptance_percent": round(accept_pct, 1), "elapsed_s": int(agent_s), "budget_s": budget,
            "acceptance_s": int(accept_s), "acceptance_est_s": int(accept_est) if accept_est else None,
            "reward": acc.get("reward"), "run_id": o.get("run_id"), "status": o.get("status"),
            "resumes": len(rec.get("resumes") or []), "summary": (acc.get("summary") or "")[:3000]}


def slo_info():
    """The operating-point step: the loads the reference swept (with what each earned), the SLO metrics the traffic
    reports, a suggestion per load, and the current choice."""
    eid = current()
    st = E.load_state(eid)
    ref = st["stages"]["reference"]
    metrics = ((st.get("config") or {}).get("traffic") or {}).get("slo_metrics") or {}
    result = ref.get("result") or {}
    rows = result.get("rows") or []
    loads = result.get("loads") or []
    ok = ref.get("status") == "ok"
    return {"knob": result.get("knob"), "loads": loads, "metrics": metrics, "margin": E.SUGGEST_MARGIN,
            "suggestion": {f"{l['load']:g}": E.suggest_slo([r for r in rows if r.get("load") == l["load"]], metrics)
                           for l in loads} if ok else {},
            "current": {"load": ref.get("load"), "slo": ref.get("slo") or {}},
            "editable": ok and st["stages"]["optimize"].get("status") == "pending"}


def set_slo(body):
    """Stage 2's last step: the operating point (one of the swept loads) and the SLO, chosen together after seeing
    what the reference did at each load. Written into the entry, which the agent's brief and acceptance read; the
    optimize stage cannot start without them."""
    eid = current()
    st = E.load_state(eid)
    ref = st["stages"]["reference"]
    if ref.get("status") != "ok":
        raise ValueError("measure the reference first: the load and the SLO are chosen from what it measured")
    if st["stages"]["optimize"].get("status") != "pending":
        raise ValueError("the agent has already been told the SLO; start a new engagement to change it")
    swept = [l["load"] for l in (ref.get("result") or {}).get("loads") or []]
    try:
        load = float(body.get("load"))
    except (TypeError, ValueError):
        raise ValueError("choose one of the swept loads")
    load = next((x for x in swept if abs(x - load) < 1e-9), None)
    if load is None:
        raise ValueError(f"choose one of the swept loads: {', '.join(f'{x:g}' for x in swept)}")
    metrics = (st["config"]["traffic"] or {}).get("slo_metrics") or {}
    slo = E.normalize_slo(body.get("slo") or {}, metrics)
    E.apply_operating_point(eid, st["config"], load, slo)
    with LOCK:
        s = E.load_state(eid)
        s["stages"]["reference"].update(slo=slo, load=load)
        E.save_state(s)
    return public_state(eid)


def seed_table():
    """Per seed -- the dev seeds first, then the held-out grader seeds -- what the reference and the optimized system
    achieved: income, each SLO metric beside its limit, and whether the SLO held. The reference rows come from the
    reference stage; the optimized rows from the run's acceptance (grader seeds: the grade; dev seeds: a report
    measured after grading, with the same pristine traffic plugin)."""
    eid = current()
    st = E.load_state(eid)
    cfg = st.get("config") or {}
    w = cfg.get("workload") or {}
    slo = st["stages"]["reference"].get("slo") or {}
    chosen = st["stages"]["reference"].get("load")
    # The reference was measured before the SLO existed: its stored rows are judged against the current one here.
    all_ref = E.rejudge((st["stages"]["reference"].get("result") or {}).get("rows"), slo)
    # The optimized system is compared with the reference at the operating point the customer chose.
    ref = {(r["role"], str(r["seed"])): r for r in all_ref if chosen is None or r.get("load") == chosen}
    opt = {}
    run_id = st["stages"]["optimize"].get("run_id")
    if run_id:
        acc = T.RUNS / run_id / "files" / "engagement" / "acceptance" / "result.json"
        try:
            a = json.loads(acc.read_text())
        except (OSError, ValueError):
            a = {}
        for r in E.seed_rows(a.get("dev_seed_runs") or [], "dev", slo) + \
                E.seed_rows(a.get("traffic_runs") or [], "grader", slo):
            opt[(r["role"], str(r["seed"]))] = r
    order = [("dev", str(s)) for s in (w.get("dev_seeds") or [])] + \
            [("grader", str(s)) for s in (w.get("grader_seeds") or [])]
    for k in list(ref) + list(opt):                    # anything measured but not (any longer) configured
        if k not in order:
            order.append(k)
    rows = [{"role": role, "seed": seed, "reference": ref.get((role, seed)), "optimized": opt.get((role, seed))}
            for role, seed in order]
    return {"slo": slo, "knob": (cfg.get("traffic") or {}).get("knob"), "rows": rows, "chosen_load": chosen,
            "reference_rows": all_ref}


_GPU_CACHE = {"t": 0.0, "board": []}


def gpu_board():
    """The GPU panel: this host's GPUs and who holds each, cached for 3 s (every open page polls it)."""
    if time.time() - _GPU_CACHE["t"] > 3:
        try:
            if str(REPO) not in sys.path:
                sys.path.insert(0, str(REPO))
            from backends import local_docker as L
            _GPU_CACHE["board"] = L.gpu_board()
        except Exception as e:  # noqa: BLE001
            _GPU_CACHE["board"] = []
            _GPU_CACHE["error"] = f"{type(e).__name__}: {e}"[:200]
        _GPU_CACHE["t"] = time.time()
    return {"gpus": _GPU_CACHE["board"], "time": _GPU_CACHE["t"], "error": _GPU_CACHE.get("error")}


def acceptance_result():
    """The 4th stage's page: what acceptance graded -- reward, gates, the traffic's summary and every test, with the
    gates each was held to (derived at the reference)."""
    eid = current()
    run_id = E.load_state(eid)["stages"]["optimize"].get("run_id")
    if not run_id:
        return {}
    try:
        a = json.loads((T.RUNS / run_id / "files" / "engagement" / "acceptance" / "result.json").read_text())
    except (OSError, ValueError):
        return {"run_id": run_id}
    tests = {}
    for name, t in (a.get("tests") or {}).items():
        try:
            gates = json.loads((E.entry_dir(eid) / "tests" / name / "reference.json").read_text()).get("gates")
        except (OSError, ValueError):
            gates = None
        tests[name] = {"gate": t.get("gate"), "summary": t.get("summary"), "seconds": t.get("seconds"),
                       "gates": gates}
    tr = a.get("traffic") or {}
    return {"run_id": run_id, "reward": a.get("reward"), "gates": a.get("gates"), "parameters": a.get("parameters"),
            "traffic": {"gate": tr.get("gate"), "summary": tr.get("summary")}, "tests": tests,
            "server_ready_s": a.get("server_ready_s"), "seconds": a.get("seconds"), "complete": a.get("complete")}


def agent_events(since):
    eid = current()
    run_id = E.load_state(eid)["stages"]["optimize"].get("run_id")
    if not run_id:
        return {"events": [], "next": 0}
    tr = T.transcript(run_id)
    ev = tr["events"]
    return {"events": ev[since:since + 400], "next": min(len(ev), since + 400), "counts": tr["counts"]}


def meta():
    return {"providers": {k: {"label": v["label"], "default_model": v["default_model"], "base_url": v["base_url"]}
                          for k, v in E.PROVIDERS.items()},
            "efforts": E.EFFORTS, "modal_gpus": E.MODAL_GPUS, "daytona_gpus": E.DAYTONA_GPUS, "local": E.local_inventory(),
            "catalog": json.loads((HERE / "catalog.json").read_text()),
            }


# ------------------------------------------------------------------------------------------------------ the server

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, default=str).encode())

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)
        if path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/transcript":
            return self._send(200, (HERE / "transcript.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._json(public_state(current()))
        if path == "/api/meta":
            return self._json(meta())
        if path == "/api/progress":
            return self._json(optimize_progress())
        if path == "/api/seeds":
            return self._json(seed_table())
        if path == "/api/gpus":
            return self._json(gpu_board())
        if path == "/api/acceptance":
            return self._json(acceptance_result())
        if path == "/api/slo":
            return self._json(slo_info())
        if path == "/api/design":
            run_id = (q.get("run") or [""])[0] or E.load_state(current())["stages"]["optimize"].get("run_id") or ""
            if not run_id or not RUN_ID.match(run_id):
                return self._json({"available": False, "why": "no optimize run yet"})
            try:
                until = float((q.get("until") or [""])[0])
            except ValueError:
                until = None
            return self._json(DB.board(T.run_dir(run_id), until))
        if path == "/api/runs":
            return self._json({"runs": T.list_runs()})
        if path == "/api/agent":
            try:
                since = max(0, int((q.get("since") or ["0"])[0]))
            except ValueError:
                since = 0
            return self._json(agent_events(since))
        if path == "/api/events":
            stage = (q.get("stage") or [""])[0]
            if stage not in VIEW_STAGES:
                return self._json({"error": "bad stage"}, 400)
            return self.stream(current(), stage)
        # the transcript inspector (/transcript?run=<id>) reads these
        m = re.match(r"^/api/runs/([^/]+)/transcript$", path)
        if m and RUN_ID.match(m.group(1)):
            return self._json(T.transcript(m.group(1)))
        m = re.match(r"^/api/runs/([^/]+)/block$", path)
        if m and RUN_ID.match(m.group(1)):
            try:
                line, block = int((q.get("line") or ["-1"])[0]), int((q.get("block") or ["-1"])[0])
            except ValueError:
                return self._json({"text": ""}, 400)
            return self._json(T.transcript_block(m.group(1), (q.get("agent") or ["main"])[0], line,
                                                 None if block < 0 else block))
        m = re.match(r"^/api/runs/([^/]+)$", path)
        if m and RUN_ID.match(m.group(1)):
            return self._json(T.run_record(m.group(1)))
        if path.startswith("/static/"):
            target = (HERE / path[len("/static/"):]).resolve()
            if target.is_file() and str(target).startswith(str(HERE)):
                return self._send(200, target.read_bytes(), mimetypes.guess_type(str(target))[0] or "text/plain")
        return self._json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        except ValueError:
            return self._json({"error": "bad json"}, 400)
        routes = {"/api/new": new_engagement, "/api/validate": start_validate, "/api/reference": start_reference,
                  "/api/optimize": start_optimize, "/api/stop": stop_stage, "/api/slo": set_slo,
                  "/api/secrets": set_secrets}
        fn = routes.get(path)
        if fn is None:
            return self._json({"error": "not found"}, 404)
        try:
            return self._json(fn(body))
        except ValueError as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def stream(self, eid, stage):
        """Server-sent events: the stage's log from the start, then each new line, until the stage ends."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def emit(event, data):
            self.wfile.write(f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n".encode())
            self.wfile.flush()

        path, idle = stage_log(eid, stage), 0.0
        # acceptance shares the runner's log with optimize: each page shows its own part of it, split at the
        # runner's first "acceptance:" line (the agent's page ends there, the acceptance page starts there).
        marker = re.compile(r"\] acceptance: ")
        split = {"seen": False}
        proc = "optimize" if stage == "acceptance" else stage

        def wanted(line):
            if not split["seen"] and marker.search(line):
                split["seen"] = True
            if stage == "acceptance":
                return split["seen"]
            return stage != "optimize" or not split["seen"]
        try:
            for _ in range(40):
                if path.is_file():
                    break
                time.sleep(0.25)
            if not path.is_file():
                return emit("done", {"detail": "no output yet"})
            with open(path, "r", errors="replace") as f:
                backlog = [x for x in f.readlines() if wanted(x)]
                if len(backlog) > 2000:
                    emit("line", {"line": f"— {len(backlog) - 2000} earlier lines not shown —"})
                    backlog = backlog[-2000:]
                for line in backlog:
                    emit("line", {"line": line.rstrip("\n")})
                while True:
                    line = f.readline()
                    if line:
                        idle = 0.0
                        if wanted(line):
                            emit("line", {"line": line.rstrip("\n")})
                        continue
                    if not running(eid, proc) and idle > 1.5:
                        return emit("done", {"state": public_state(eid)["stages"][stage]})
                    time.sleep(0.5)
                    idle += 0.5
                    if idle % 15 < 0.5:
                        emit("ping", {})
        except (BrokenPipeError, ConnectionResetError):
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8777)
    ap.add_argument("--host", default="127.0.0.1", help="leave this alone unless you add authentication")
    args = ap.parse_args()
    if args.host != "127.0.0.1":
        print("warning: this server starts GPU work and holds API keys in memory, and has no authentication.",
              file=sys.stderr)
    # The console opens on an empty engagement. The last one stays on disk, unseen -- unless something of it is
    # still running, which the page must keep showing (and letting you stop).
    eid = E.current_eid()
    if eid is None or not any(running(eid, s) for s in STAGES):
        eid = E.new_eid()
        E.save_state(E.fresh_state(eid))
        E.set_current(eid)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"console on http://{args.host}:{args.port}  (engagements under {E.ROOT})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping; a reference or optimize run keeps going -- it is a separate process")


if __name__ == "__main__":
    main()
