#!/usr/bin/env python3
"""Outer-loop quick-check queue manager and verdict evaluator.

    bench.py status                     show worker status, queue state, and checked offers
    bench.py try C3                     refused: the outer loop never uses the GPU directly
    bench.py tick --out DIR             enqueue baselines/candidates and record completed check verdicts

The outer loop never accesses the GPU directly. Instead, `bench.py` enqueues baseline jobs when offer preparation
starts and candidate jobs as soon as a preparer delivers a patch; the main agent executes queued jobs on its own GPU
via `explore check` (with `bench_worker.py`) before its next traffic run.

Job types:
    baseline    the engine commit from which the offer's worktree was branched, launched with the agent's `serve.sh`
                on the worker port: runs `quick-check save` (single AgentX requests priced into income per GPU-hour)
                and parity probes. Offers cut from the same engine commit and launch share one baseline.
    candidate   the same engine with the offer's patch applied, compared request-by-request and on parity probes
                against its baseline.

Verdicts:
  - Single-request checks (`--route single`): `won` (median per-request income ratio >= 1 + WIN with 90% bootstrap CI
    above 1), `flat`, or `lost`.
  - Load-dependent checks (`--route load`, e.g., admission, batching, scheduling, prefill/decode interleaving, cache
    contention): evaluated over short paired traffic windows (`quick-check save --load`) at the seed and load of the
    newest full run; `won` at >= 1 + WIN_LOAD with SLOs held, `lost` at <= 1 - WIN_LOAD or when a baseline-held SLO
    breaks, `flat` otherwise.
  - Full-window-only designs (`--route traffic`): `runs` when healthy and parity-clean.
  - `failed` when the server fails to start/serve or parity differs (`DIFFERS`); failed patches are retried once by a
    preparer with the error log. Offers that lose, stay flat on single requests, or fail are withdrawn from the catalog.

Queue priority (`price`) ranks jobs by a field-level Beta posterior win rate multiplied by the designer's estimated gain.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BENCH = Path(os.environ.get("S800_BENCH_DIR", "/bench"))
ALIVE_S = 180               # a worker whose last sign is older than this is gone
WIN = 0.03                  # the least paired gain on single requests that makes an offer a winner
WIN_LOAD = 0.05             # the least income gain in one paired short window under load: noisier than paired requests
FULL_WINDOW_S = 600         # a run with a shorter window is a screen, not the parent a window under load stands for
RETRIES = 1                 # times a candidate that failed to run goes back to its preparer
PRIOR_WIN = (1.0, 2.0)      # Beta prior on "an offer wins its check": one in three, the record's share of first runs of a design that paid
AGENT_PORT_ARG = re.compile(r"--port(?:=|\s+)8000\b")
PORT = int(os.environ.get("S800_BENCH_PORT", "18000"))
SINGLE_ROUTES = ("single", "", None)
ENGAGEMENT = os.environ.get("S800_ENGAGEMENT") or "/engagement/engagement.json"      # the task's facts: its model path


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def on():
    """Whether this engagement has a bench at all (the runner mounts the shared directory)."""
    return (BENCH / "queue").is_dir()


def worker():
    w = read(BENCH / "worker.json", {}) or {}
    return w if isinstance(w, dict) else {}


def alive(now=None):
    w = worker()
    return bool(w) and w.get("stage") != "stopped" and (now or time.time()) - float(w.get("t") or 0) < ALIVE_S


@contextlib.contextmanager
def state_of(out):
    """The bench's own record (out/bench/state.json), under a lock: the stream's tick and a preparer's `try` both write it."""
    home = Path(out) / "bench"
    home.mkdir(parents=True, exist_ok=True)
    with open(home / "state.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(home / "state.json", {}) or {}
        state.setdefault("offers", {})
        state.setdefault("jobs", {})
        yield state
        write(home / "state.json", state)


# ---------------------------------------------------------------------------------------------- what a job carries
def git(tree, *args, env=None, stdin=None):
    return subprocess.run(["git", "-C", str(tree), *args], capture_output=True, input=stdin, timeout=600, env={**os.environ, **(env or {})})


def head_of(tree):
    r = git(tree, "rev-parse", "HEAD")
    return r.stdout.decode().strip() if r.returncode == 0 else ""


def diff_working(tree, head):
    """A worktree as it stands now, new files included, as a diff against `head`. A scratch index: the builder's own index
    and working files are not touched."""
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR") or None) as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        for args in (("read-tree", "HEAD"), ("add", "-A")):
            r = git(tree, *args, env=env)
            if r.returncode:
                raise RuntimeError(f"git {' '.join(args)} in {tree}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        r = git(tree, "diff", "--cached", "--binary", head, env=env)
        if r.returncode:
            raise RuntimeError(f"git diff --cached {head[:10]} in {tree}: {r.stderr.decode('utf-8', 'replace')[-300:]}")
        return r.stdout


QUICK_START = "--cuda-graph-backend-prefill disabled"   # skip prefill CUDA graph capture on both baseline and candidate to keep check startup fast


def quick_start_ok(out=None):
    """Whether the engine takes QUICK_START (its launch_server --help lists it), asked once per engagement."""
    cache = Path(out or os.environ.get("AGENT_LOGS", "/agent-logs") + "/hermit") / "bench" / "quick_start.json"
    known = read(cache)
    if isinstance(known, dict) and "ok" in known:
        return bool(known["ok"])
    try:
        r = subprocess.run([sys.executable, "-m", "sglang.launch_server", "--help"], capture_output=True, text=True, timeout=180, cwd="/tmp")
        ok = QUICK_START.split()[0] in r.stdout and "disabled" in r.stdout
    except (OSError, subprocess.SubprocessError):
        ok = False
    with contextlib.suppress(OSError):
        cache.parent.mkdir(parents=True, exist_ok=True)
        write(cache, {"ok": ok, "t": time.time()})
    return ok


def launch_of(text, out=None):
    """The agent's launch on the worker's port, the prefill graphs off when the engine can (QUICK_START), or None when the
    port cannot be moved (no `--port 8000` in it)."""
    if not AGENT_PORT_ARG.search(text):
        return None
    extra = ""
    if "cuda-graph-backend-prefill" not in text and "--disable-cuda-graph" not in text and quick_start_ok(out):
        extra = " " + QUICK_START
    return AGENT_PORT_ARG.sub(f"--port {PORT}{extra}", text, count=1)


def model_path():
    return ((read(ENGAGEMENT, {}) or {}).get("scenario") or {}).get("model_path")


def submit(job):
    """A job into the queue, whole: written beside it, then renamed in. Returns its id."""
    jid = job["id"]
    for where_ in ("queue", "run", "done"):
        if (BENCH / where_ / jid).is_dir():
            return jid                      # the same job is there already (a baseline two offers share)
    tmp = BENCH / "tmp" / f"{jid}.{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    write(tmp / "job.json", job)
    os.replace(tmp, BENCH / "queue" / jid)
    return jid


def result_of(jid):
    return read(BENCH / "done" / jid / "result.json")


def where(jid):
    return next((w for w in ("done", "run", "queue") if (BENCH / w / jid).is_dir()), None)


def load_parent(memory):
    """The window under load an offer registered `--route load` is checked in: the seed, load and full window of the
    agent's newest full counted run, or None before there is one."""
    for m in reversed((memory or {}).get("measurements") or []):
        if m.get("gate") == 1 and not m.get("screen") and m.get("load") and float(m.get("window_s") or 0) >= FULL_WINDOW_S:
            return {"run": m.get("id"), "seed": m.get("seed"), "load": int(m["load"]), "income": m.get("income"),
                    "slo_met": m.get("slo_met"), "window_s": m.get("window_s")}
    return None


def snapshot(out, oid, row, params, memory):
    """The agent's launch as it stands when an offer's worktree is made, and the baseline's job: the engine that worktree
    was cut from. Returns the offer's bench row. An offer registered `--route load` is checked under load (`under`)."""
    home = Path(out) / "bench" / "snap" / f"{oid}-{int(float(row.get('t') or 0))}"
    home.mkdir(parents=True, exist_ok=True)
    serve = Path(params.get("workspace") or "/workspace") / "serve.sh"
    text = serve.read_text(errors="replace") if serve.is_file() else ""
    launch = launch_of(text, out) if text else None
    if not launch:
        return {"t": row.get("t"), "status": "done", "filed": False,
                "result": {"verdict": "unmeasured", "why": "the agent's serve.sh " + ("does not name --port 8000" if text else "does not exist yet"),
                           "t": time.time()}}
    (home / "serve.sh").write_text(launch)
    wt = Path(row["worktree"])
    commit = head_of(wt)
    if not commit:
        raise RuntimeError(f"{wt} has no commit")
    # by the commit's tree, not the commit: each worktree commits the live engine anew (explore make_worktree), and offers cut
    # from the same engine share one baseline
    tree = git(wt, "rev-parse", "HEAD^{tree}").stdout.decode().strip() or commit
    under = load_parent(memory) if str(row.get("route") or "") == "load" else None
    key = hashlib.sha256((tree + launch + (json.dumps(under, sort_keys=True) if under else "")).encode()).hexdigest()[:12]
    base = submit({"id": f"base-{key}", "label": f"the engine {oid} was cut from", "kind": "baseline", "commit": commit, "worktree": str(wt),
                   "launch": str(home / "serve.sh"), "model_path": model_path(), "order": 0, "t": time.time(),
                   **({"under": under} if under else {})})
    return {"t": row.get("t"), "status": "preparing", "snap": str(home), "base": base, "commit": commit, "tries": 0,
            **({"under": under} if under else {})}


def candidate(out, oid, row, st, params, memory, kind="candidate", working=False):
    """The offer's job: the baseline's engine with the offer's patch (for a preparer's `try`, its worktree as it stands), the
    same launch unless the preparer left one of its own (<patch>.serve.sh, moved to the worker's port)."""
    home = Path(st["snap"])
    wt = Path(row["worktree"])
    data = diff_working(wt, st["commit"]) if working else Path(row["patch"]).read_bytes()
    patch = home / f"{kind}-{hashlib.sha256(data).hexdigest()[:12]}.diff"
    patch.write_bytes(data)
    launch = home / "serve.sh"
    own = Path(row["patch"]).with_suffix(".serve.sh")
    if own.is_file():
        moved = launch_of(own.read_text(errors="replace"), out)
        if moved:
            launch = home / f"{kind}.serve.sh"
            launch.write_text(moved)
    key = hashlib.sha256((st["commit"] + patch.name + launch.read_text()).encode()).hexdigest()[:12]
    return submit({"id": f"{oid}-{kind[:4]}-{key}", "label": f"{oid}: {str(row.get('title') or '')[:80]}".rstrip(": "), "kind": kind,
                   "commit": st["commit"], "worktree": str(wt), "patch": str(patch) if data.strip() else "", "launch": str(launch),
                   "model_path": model_path(), "against": st["base"], "order": -1000 if kind == "try" else 0, "t": time.time(),
                   "own_launch": launch.name != "serve.sh", **({"under": st["under"]} if st.get("under") else {})})


def paired(base_id, cand_id, seed=7, n=400):
    """(median ratio of income per request, candidate/baseline, over the requests both served; its 90% bootstrap interval;
    pairs) from the two quick checks' samples."""
    import random
    import statistics

    def per(jid):
        saved = read(BENCH / "qc" / "quick" / f"{jid}.json", {}) or {}
        by = {}
        for x in saved.get("samples") or []:
            with contextlib.suppress(KeyError, TypeError, ValueError, ZeroDivisionError):
                by.setdefault(x.get("key", x.get("probe")), []).append(float(x["revenue_usd"]) / (float(x["e2e_ms"]) / 1000.0))
        return {k: statistics.median(v) for k, v in by.items() if v}
    b, c = per(base_id), per(cand_id)
    ratios = [c[k] / b[k] for k in b if k in c and b[k] > 0]
    if not ratios:
        return None, (None, None), 0
    rng = random.Random(seed)
    boots = sorted(statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(n))
    return statistics.median(ratios), (boots[int(0.05 * n)], boots[int(0.95 * n) - 1]), len(ratios)


def verdict_of(base, cand, st, route=None):
    """What a pair of quick checks says: won | flat | lost | runs | failed | unmeasured."""
    out = {"t": time.time(), "check": "quick"}
    if cand.get("status") != "ok" and cand.get("stage") == "patch":
        return {**out, "verdict": "failed", "stage": "patch", "why": str(cand.get("error") or "")[:400]}
    if not base or base.get("status") != "ok":
        return {**out, "verdict": "unmeasured", "why": f"its baseline did not run ({(base or {}).get('stage')}: {(base or {}).get('error')})"[:400]}
    out["baseline"] = round(float(base.get("reward") or 0.0), 3)
    if cand.get("status") != "ok" and cand.get("stage") == "window":
        # the short window did not stand for the traffic (quick-check's own test): the design is not at fault, nor is it measured
        return {**out, "verdict": "unmeasured", "why": str(cand.get("error") or "")[:400]}
    if cand.get("status") != "ok":
        return {**out, "verdict": "failed", "stage": cand.get("stage"), "why": str(cand.get("error") or "")[:400], "log": cand.get("log") or ""}
    out.update(candidate=round(float(cand.get("reward") or 0.0), 3), parity=cand.get("parity"), requests=cand.get("requests"))
    if cand.get("parity") == "DIFFERS":
        return {**out, "verdict": "failed", "stage": "parity", "why": "its outputs differ from the engine it was cut from (parity DIFFERS)"}
    if st.get("under") or cand.get("under"):
        return {**out, **load_verdict(base, cand)}
    ratio, (lo, hi), n = paired(base["id"], cand["id"])
    if ratio is None:
        return {**out, "verdict": "unmeasured", "why": "the two checks share no request"}
    out.update(gain=round(ratio - 1, 4), interval=[round(lo - 1, 4), round(hi - 1, 4)], pairs=n)
    if route not in SINGLE_ROUTES:
        return {**out, "verdict": "runs"}
    return {**out, "verdict": "won" if ratio >= 1 + WIN and lo > 1 else "lost" if ratio <= 1 - WIN and hi < 1 else "flat"}


def load_verdict(base, cand):
    """Two short windows under load, one each, at the same seed and load: their income ratio, and the SLO each held."""
    b, c = float(base.get("reward") or 0.0), float(cand.get("reward") or 0.0)
    ub, uc = base.get("under") or {}, cand.get("under") or {}
    out = {"check": "load", "under": {k: uc.get(k, ub.get(k)) for k in ("run", "seed", "load", "window_s")},
           "slo": {"baseline": ub.get("slo_met"), "candidate": uc.get("slo_met")},
           "tails": {"baseline": {k: ub.get(k) for k in ("ttft_p90_s", "decode_p10_tps")},
                     "candidate": {k: uc.get(k) for k in ("ttft_p90_s", "decode_p10_tps")}}}
    if b <= 0:
        return {**out, "verdict": "unmeasured", "why": "the baseline's window earned nothing"}
    ratio = c / b
    out["gain"] = round(ratio - 1, 4)
    broke = bool(ub.get("slo_met")) and uc.get("slo_met") is False
    held = uc.get("slo_met") is not False or ub.get("slo_met") is False
    return {**out, "verdict": "lost" if broke or ratio <= 1 - WIN_LOAD else "won" if ratio >= 1 + WIN_LOAD and held else "flat"}


def price(state, offers):
    """The queue's order, priced: P(an offer of this field wins its window) x the gain its designer estimated. The chance
    is a Beta posterior over PRIOR_WIN from this engagement's own bench verdicts, by field. Lower runs first; a baseline
    takes its best candidate's order (it is needed for that pair), a preparer's `try` goes ahead of both."""
    by_field = {}
    for oid, st in state["offers"].items():
        v, field = (st.get("result") or {}).get("verdict"), (offers.get(oid) or {}).get("field") or "?"
        if v in ("won", "lost", "flat", "failed"):
            w, n = by_field.get(field, (0, 0))
            by_field[field] = (w + (v == "won"), n + 1)
    orders = {}
    for oid, st in state["offers"].items():
        o = offers.get(oid) or {}
        g = o.get("gain") if isinstance(o.get("gain"), list) and len(o["gain"]) == 2 else [0, 0]
        w, n = by_field.get(o.get("field") or "?", (0, 0))
        p = (PRIOR_WIN[0] + w) / (sum(PRIOR_WIN) + n)
        value = p * (float(g[0]) + float(g[1])) / 2
        st["priced"] = {"p_win": round(p, 3), "value": round(value, 2)}
        for jid in (st.get("cand"), st.get("base")):
            if jid:
                orders[jid] = min(orders.get(jid, 0.0), -value)
    for jid, order in orders.items():
        d = BENCH / "queue" / jid
        if d.is_dir():
            with contextlib.suppress(OSError):
                (d / "order").write_text(f"{order:.4f}\n")
    return orders


def tick(params, out, explore=None):
    """One pass, at every trigger of the stream. Returns what happened, as lines for its log. `explore(*args)` files a
    result with the design manager (builder.explore); None in a test."""
    if not on():
        return []
    said = []
    memory = read(Path(params.get("workspace") or "/workspace") / "explore" / "memory.json", {}) or {}
    prepared = memory.get("prepared") or {}
    installed = {o["id"]: o for o in read(Path(params.get("offers_file") or ""), {}).get("offers", []) if isinstance(o, dict) and o.get("id")} \
        if params.get("offers_file") else {}
    offers = {**{o["id"]: o for o in memory.get("offers") or [] if isinstance(o, dict) and o.get("id")}, **installed}
    with state_of(out) as state:
        for oid, row in prepared.items():
            if not isinstance(row, dict) or not row.get("worktree") or not Path(row["worktree"]).is_dir():
                continue
            st = state["offers"].get(oid)
            if st is None or float(st.get("t") or 0) != float(row.get("t") or 0):
                tries = int((st or {}).get("tries") or 0)
                try:
                    st = snapshot(out, oid, {**row, "title": (offers.get(oid) or {}).get("title"), "route": (offers.get(oid) or {}).get("route")},
                                  params, memory)
                except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                    st = {"t": row.get("t"), "status": "done", "filed": False,
                          "result": {"verdict": "unmeasured", "why": f"its baseline could not be cut ({type(e).__name__}: {e})"[:300], "t": time.time()}}
                st["tries"] = tries
                state["offers"][oid] = st
                said.append(f"bench: {oid}'s baseline is {st.get('base')}" if st.get("base")
                            else f"bench: {oid} has no baseline ({(st.get('result') or {}).get('why')})")
            if st.get("status") == "preparing" and row.get("status") == "delivered" and Path(row.get("patch") or "/nonexistent").is_file():
                try:
                    st["cand"] = candidate(out, oid, {**row, "title": (offers.get(oid) or {}).get("title")}, st, params, memory)
                    st["status"] = "measuring"
                    said.append(f"bench: {oid}'s patch is queued as {st['cand']}")
                except (OSError, RuntimeError, subprocess.SubprocessError) as e:
                    st.update(status="done", result={"verdict": "failed", "stage": "bundle", "why": f"{type(e).__name__}: {e}", "t": time.time()})
            elif st.get("status") == "preparing" and row.get("status") == "ended":
                st.update(status="done", result={"verdict": "failed", "stage": "prepare", "why": "its preparer delivered no patch", "t": time.time()})
                st["filed"] = False
            if st.get("status") == "measuring":
                cand, base = result_of(st["cand"]), result_of(st["base"])
                if cand and (base or not where(st["base"])):          # both ended; a baseline that is nowhere counts as not run
                    st.update(status="done", result=verdict_of(base, cand, st, (offers.get(oid) or {}).get("route")), filed=False)
            if st.get("status") == "done" and st.get("filed") is False:
                r = st["result"]
                if r["verdict"] == "failed" and int(st.get("tries") or 0) < RETRIES and r.get("stage") != "prepare":
                    st["retry"] = True          # builder.start_preparer takes it up again, with the log
                if explore is not None:
                    path = Path(out) / "bench" / f"{oid}.result.json"
                    write(path, {**r, "retry": bool(st.get("retry"))})
                    code, text = explore("measured", oid, "--file", str(path))
                    st["filed"] = code == 0
                    if code != 0:
                        said.append(f"bench: {oid}'s result could not be filed ({' '.join(str(text).split())[-200:]})")
                else:
                    st["filed"] = True
                said.append(f"bench: {oid} {line_of(r)}")
        price(state, offers)
    return said


def line_of(r):
    if r.get("check") == "load" and r.get("verdict") in ("won", "flat", "lost"):
        u, slo = r.get("under") or {}, r.get("slo") or {}
        return (f"{r['verdict']}: ${r['candidate']:.2f} against ${r['baseline']:.2f} per GPU-hour under load ({u.get('window_s') or ''} s "
                f"windows of the task's traffic at seed {u.get('seed')}, c={u.get('load')}, as {u.get('run')}), {r['gain']:+.1%}; SLO "
                f"{'held' if slo.get('candidate') else 'missed' if slo.get('candidate') is False else '?'} (baseline "
                f"{'held' if slo.get('baseline') else 'missed' if slo.get('baseline') is False else '?'}), parity {r.get('parity') or '?'}; "
                "one paired screen: a full-window run decides")
    if r.get("verdict") in ("won", "flat", "lost", "runs"):
        lo, hi = (r.get("interval") or [None, None])
        return (f"{r['verdict']}: ${r['candidate']:.2f} against ${r['baseline']:.2f} per GPU-hour on the task's requests one at a time, "
                f"{r['gain']:+.1%} per request" + (f" (90% {lo:+.1%} to {hi:+.1%}, {r.get('pairs')} requests)" if lo is not None else "")
                + f", parity {r.get('parity') or '?'}" + (": a design only a full window shows, which single requests cannot price; it serves" if r["verdict"] == "runs" else ""))
    return f"{r.get('verdict')}" + (f" at {r['stage']}" if r.get("stage") else "") + f": {r.get('why')}"


def retries(out):
    """The offers whose candidate failed to run and may go back to a preparer once more: {offer: what failed}."""
    state = read(Path(out) / "bench" / "state.json", {}) or {}
    return {oid: st["result"] for oid, st in (state.get("offers") or {}).items() if st.get("retry") and st.get("status") == "done"}


def retried(out, oid):
    with state_of(out) as state:
        st = state["offers"].get(oid) or {}
        st["retry"] = False
        st["tries"] = int(st.get("tries") or 0) + 1


def page(out):
    """What the bench has measured so far, for the designer: an offer that lost or did not run is not offered again as it
    was, and one that won says what pays on this engine."""
    state = read(Path(out) / "bench" / "state.json", {}) or {}
    rows = [f"- {oid}: {line_of(st['result'])}" for oid, st in sorted((state.get("offers") or {}).items()) if st.get("result")]
    waiting = [oid for oid, st in sorted((state.get("offers") or {}).items()) if not st.get("result") and st.get("base")]
    if not rows and not waiting:
        return ""
    return ("Checked on the agent's GPU via `explore check` (the quick check: the task's own requests one at a "
            "time, or a short window under load for a design registered `--route load`; the offer's patch against the engine it was cut "
            "from, with the agent's launch; and the parity probes):\n" + "\n".join(rows) + (f"\nBeing prepared or measured: {', '.join(waiting)}." if waiting else ""))


# ---------------------------------------------------------------------------------------------- commands
def cmd_status(a):
    w = worker()
    print(f"bench: {'on' if on() else 'not in this engagement'}; worker " + (f"{w.get('stage')}" + (f" on {w['job']}" if w.get("job") else "")
                                                                               + (f" ({w['waiting_for']})" if w.get("waiting_for") else "")
                                                                               + f", last seen {time.time() - float(w.get('t') or 0):.0f} s ago"
                                                                               if w else "never seen"))
    for name in ("queue", "run", "done"):
        d = BENCH / name
        ids = sorted(x.name for x in d.iterdir()) if d.is_dir() else []
        print(f"  {name}: {', '.join(ids) or '-'}")
    state = read(Path(a.out) / "bench" / "state.json", {}) or {}
    for oid, st in sorted((state.get("offers") or {}).items()):
        print(f"  {oid}: {st.get('status')}" + (f"; {line_of(st['result'])}" if st.get("result") else "") + (f"; priced {st['priced']}" if st.get("priced") else ""))


def cmd_try(a):
    """Reject direct GPU check execution from outer-loop preparers; delivered patches are checked by the main agent."""
    sys.exit("bench try: the outer loop does not use the GPU. Check what you can without it (a CPU parity check, the project's "
             "tests for the touched code), then deliver the patch: the outer loop asks the main agent to run its quick check at "
             "once, before its next run.")


def cmd_tick(a):
    for said in tick({"workspace": a.workspace, "engine": a.engine}, a.out):
        print(said)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(os.environ.get("AGENT_LOGS", "/agent-logs")) / "hermit"))
    ap.add_argument("--workspace", default=os.environ.get("TASK_WORKDIR", "/workspace"))
    ap.add_argument("--engine", default=os.environ.get("TASK_ENGINE", "/ref/sglang"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status").set_defaults(func=cmd_status)
    s = sub.add_parser("try")
    s.add_argument("offer")
    s.add_argument("--timeout", type=int, default=900)
    s.set_defaults(func=cmd_try)
    sub.add_parser("tick").set_defaults(func=cmd_tick)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
