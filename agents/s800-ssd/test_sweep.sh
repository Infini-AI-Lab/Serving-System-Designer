#!/bin/bash
# `sweep` end to end against a stub server and a stub traffic tool: no model, no GPU. Each variant gets a fresh server
# with its own flags and environment, a planned run filed under the design, and the agent's own focus is left alone; a
# variant whose server does not start is skipped; the sweep stops when the live engine changes under it; --stop ends it.
#   bash agents/s800-ssd/test_sweep.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=python3
ROOT="$(mktemp -d)"; trap 'kill $(cat "$ROOT"/scratch*/server.pid 2> /dev/null) 2> /dev/null; rm -rf "$ROOT"' EXIT
export PATH="$HERE/skills/serving-plan:$HERE/skills/serving-measurement:$PATH"
PORT=$("$PY" -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
mkdir -p "$ROOT/traffic/fake"
echo "the brief" > "$ROOT/brief"

# The stub server: answers /health and /v1/models, records what it was started with, and dies at once on --bad.
cat > "$ROOT/fake_sglang_server.py" <<'PY'
import http.server, json, os, sys
if "--bad" in sys.argv:
    sys.exit("RuntimeError: a bad flag")
json.dump({"argv": sys.argv[2:], "foo": os.environ.get("FOO")}, open(sys.argv[1], "w"))
if os.environ.get("FAKE_STARTS"):
    open(os.environ["FAKE_STARTS"], "a").write(" ".join(sys.argv[2:]) + "\n")
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):                 # SGLang's /flush_cache, only where a test asks for it
        if self.path == "/flush_cache" and os.environ.get("FAKE_FLUSHES"):
            open(os.environ["FAKE_FLUSHES"], "a").write("flush\n")
            self.send_response(200); self.end_headers(); self.wfile.write(b"Cache flushed.")
        else:
            self.send_response(404); self.end_headers()
http.server.HTTPServer(("127.0.0.1", int(os.environ["SE_PORT"])), H).serve_forever()
PY
# The stub traffic tool: asks the planner as the real one does, then scores load and flags.
cat > "$ROOT/traffic/fake/run.sh" <<'SH'
#!/bin/bash
explore gate; [ $? -ne 3 ] || exit 3
echo "${DURATION_S:-full}" >> "$(dirname "$RESULT_DIR")/durations.txt"
# HOLD_UNTIL: the run does not finish until this file exists (a test holds a variant open with it)
[ -z "${HOLD_UNTIL:-}" ] || for _ in $(seq 1 300); do [ -e "$HOLD_UNTIL" ] && break; sleep 0.1; done
python3 - <<'PY'
import json, os
served = json.load(open(os.environ["SERVED"]))
income = 10.0 * float(os.environ["CONCURRENCY"]) + (5 if "--fast" in served["argv"] else 0) + (1 if served["foo"] else 0)
json.dump({"gate": 1, "metrics": {"income_per_gpu_hour": income, "duration_s": 900, "window_seconds": 900,
                                  "seed": int(os.environ.get("TRAFFIC_SEED", 7)), "concurrency": int(os.environ["CONCURRENCY"]),
                                  "requests_completed": 9, "requests_failed": 0, "input_tokens": 1000, "cached_tokens_reported": 500,
                                  "ttft_p90_s": 1.5, "stream_tps_p10": 50, "slo_met": True}},
          open(os.path.join(os.environ["RESULT_DIR"], "result.json"), "w"))
json.dump({"records": [{"position": 0, "session": 0, "request": 1, "primer": False, "lane": 0, "input_tokens": 1000,
                        "cached_tokens": 0, "t_send": 0.0, "t_first": 4.0, "t_last": 10.0, "ok": True}]},
          open(os.path.join(os.environ["RESULT_DIR"], "details.json"), "w"))
PY
[ -z "${TOUCH_ENGINE:-}" ] || echo "x = 2" > "$TOUCH_ENGINE"
SH

setup() {      # $1: a name; makes a workspace, a scratch and a design manager of its own
  W="$ROOT/work-$1"; S="$ROOT/scratch-$1"; mkdir -p "$W" "$S"
  export TASK_WORKDIR="$W" SE_SCRATCH="$S" SE_PORT="$PORT" TASK_INSTRUCTION="$ROOT/brief" TASK_DEADLINE=0 \
         SWEEP_TRAFFIC_ROOT="$ROOT/traffic" MODEL_PATH=/models/fake SERVED="$W/served.json" SWEEP_STOP_WAIT_S=10 \
         SWEEP_READY_MAX_S=40 TASK_ENGINE="$ROOT/engine-$1"
  echo "exec python3 $ROOT/fake_sglang_server.py $W/served.json \${SERVE_EXTRA_ARGS:-}" > "$W/serve.sh"
  explore init > /dev/null
}
finished() { for _ in $(seq 1 240); do ls "$W"/runs/sweep-*.done > /dev/null 2>&1 && return 0; sleep 0.5; done; return 1; }
runs() { "$PY" -c "
import json, sys
m = json.load(open('$W/explore/memory.json'))
print(' '.join(f\"{x['point']}:c{x['load']}:{x['income']:g}\" for x in m['measurements']), '|', m.get('active'), '|', (m.get('now') or {}).get('text'))"; }

setup a
K=$(explore add "A kernel design" --layer kernel --gain 2-5 --basis b --next n); K=${K%% *}
explore work "$K" --why "my own focus" > /dev/null; explore now "reading the decode path" > /dev/null
code=0; out=$(sweep --design P2 --why "test" "FOO=1 --fast" 2>&1) || code=$?
[ "$code" != 0 ] && grep -q "names no load" <<< "$out" || { echo "FAIL: a variant without a load was taken: $out"; exit 1; }
sed -i 's/ \${SERVE_EXTRA_ARGS:-}//' "$W/serve.sh"
code=0; out=$(sweep --design P2 --why "test" "c=2 --fast" 2>&1) || code=$?
[ "$code" != 0 ] && grep -q 'SERVE_EXTRA_ARGS:-}' <<< "$out" || { echo "FAIL: flags with no place in serve.sh were taken: $out"; exit 1; }
echo "exec python3 $ROOT/fake_sglang_server.py $W/served.json \${SERVE_EXTRA_ARGS:-}" > "$W/serve.sh"
out=$(sweep --design P2 --why "the split, then the load" --seed 3 --no-screen "c=2" "c=4 --fast" "c=4 --bad" "c=4 FOO=1 --fast" 2>&1) \
  || { echo "FAIL: the sweep did not start: $out"; exit 1; }
grep -q "sweep started: 4 variant" <<< "$out" || { echo "FAIL: the start line: $out"; exit 1; }
code=0; sweep --design P2 --why again "c=1" > /dev/null 2>&1 || code=$?
[ "$code" != 0 ] || { echo "FAIL: a second sweep started beside the first"; cat "$W"/runs/sweep-*.log; cat "$W"/runs/sweep-state.json 2>/dev/null | head -c 1500; exit 1; }
finished || { echo "FAIL: the sweep did not end"; cat "$W"/runs/sweep-*.log; exit 1; }
explore ingest > /dev/null
got=$(runs)
[ "$got" = "P2:c2:20 P2:c4:45 P2:c4:46 | $K | reading the decode path" ] || {
  echo "FAIL: the runs were not filed under the design with the agent's focus kept: $got"; cat "$W"/runs/sweep-*.log; exit 1; }
out=$(sweep --status)
grep -q "c=4 --bad: did not start" <<< "$out" && grep -q 'c=4 FOO=1 --fast: \$46.0/GPU-h, gate pass, SLO met' <<< "$out" || {
  echo "FAIL: the status does not show the failed start and the results: $out"; exit 1; }
grep -q "Best: c=4 FOO=1 --fast" "$W"/runs/sweep-*.log || { echo "FAIL: the sweep did not name its best"; exit 1; }
[ -s "$W/runs/servers/failed-$(ls "$W/runs/servers" | grep -o 'sw3_[a-z0-9_]*' | head -1).log" ] || { echo "FAIL: the failed server's log was not kept"; exit 1; }
"$PY" -c "
import json; s = json.load(open('$W/served.json')); assert s == {'argv': ['--fast'], 'foo': '1'}, s"  || { echo "FAIL: the last variant's server is not the one left"; exit 1; }
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "FAIL: the last variant's server was not left running"; exit 1; }
[ "$(grep -c '"queued": true' "$W/explore/journal.jsonl")" = 3 ] || { echo "FAIL: the sweep's plans were not journalled as queued"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
echo "ok: sweep runs each variant on a fresh server with its flags and environment, files it, skips a server that does not start, and leaves the agent's focus alone"

# The live engine changes during the first variant: the rest are not run.
setup b
mkdir -p "$TASK_ENGINE" && git -C "$TASK_ENGINE" init -q && echo "x = 1" > "$TASK_ENGINE/x.py" && git -C "$TASK_ENGINE" add -A \
  && git -C "$TASK_ENGINE" -c user.name=t -c user.email=t@t commit -q -m base
TOUCH_ENGINE="$TASK_ENGINE/x.py" sweep --design P2 --why "test" "c=2" "c=4" > /dev/null || { echo "FAIL: the second sweep did not start"; exit 1; }
finished || { echo "FAIL: the second sweep did not end"; exit 1; }
out=$(sweep --status)
grep -q "c=4: not run (the live engine changed)" <<< "$out" && grep -q 'c=2: \$20.0/GPU-h' <<< "$out" || {
  echo "FAIL: a variant ran on an engine that changed under the sweep: $out"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1

# --stop ends it after the run in flight.
setup c
sed -i 's/^python3 - <<.PY.$/sleep 3; &/' "$ROOT/traffic/fake/run.sh"
sweep --design P2 --why "test" "c=2" "c=4" "c=6" > /dev/null
sleep 1.5; sweep --stop | grep -q "ends after the run in flight" || { echo "FAIL: --stop did not answer"; exit 1; }
finished || { echo "FAIL: the stopped sweep did not end"; exit 1; }
out=$(sweep --status)
grep -q "c=6: not run (the sweep was stopped)" <<< "$out" && grep -q 'c=2: \$20.0/GPU-h' <<< "$out" || { echo "FAIL: --stop: $out"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
# A builder's benchmark that waits for the GPU takes the gap between two variants; --stop --now ends the run in flight.
setup d
HOLD_UNTIL="$W/bench.queued" sweep --design P2 --why "test" "c=2" "c=4" > /dev/null
for _ in $(seq 1 30); do [ -f "$W/served.json" ] && break; sleep 0.2; done
SE_WINDOW_IDLE_S=0 explore gpu --wait --by kda --minutes 1 -- bash -c "sleep 1; touch $W/bench.done" > /dev/null 2>&1 &
# c=2's run is held open until the benchmark is queued, so the gap after it is the one the benchmark must get
for _ in $(seq 1 150); do [ "$(explore gpu --requests 2> /dev/null)" != "[]" ] && break; sleep 0.2; done
touch "$W/bench.queued"
finished || { echo "FAIL: the sweep with a waiting benchmark did not end"; cat "$W"/runs/sweep-*.log; exit 1; }
[ -f "$W/bench.done" ] && grep -q "kda is waiting for a GPU window" "$W"/runs/sweep-*.log && grep -q 'c=4: \$40.0/GPU-h' <<< "$(sweep --status)" || {
  echo "FAIL: a waiting benchmark did not get the gap between two variants"; cat "$W"/runs/sweep-*.log; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
setup e
sed -i 's/^sleep 3; python3 - <<.PY.$/sleep 30; python3 - <<'"'PY'"'/' "$ROOT/traffic/fake/run.sh"
sweep --design P2 --why "test" "c=2" "c=4" > /dev/null
sleep 3; sweep --stop --now > /dev/null
finished || { echo "FAIL: --stop --now did not end the sweep"; exit 1; }
grep -q "c=2: stopped (the sweep was stopped during this run)" <<< "$(sweep --status)" || { echo "FAIL: --stop --now: $(sweep --status)"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null
# Queued outer-loop quick checks run automatically between two sweep variants via `explore check` while the server is down.
setup q
sed -i 's/^sleep 30; python3 - <<.PY.$/python3 - <<'"'PY'"'/' "$ROOT/traffic/fake/run.sh"
B="$ROOT/bench-q"; mkdir -p "$B/queue/C3-cand-1" "$B/done"
echo '{"kind": "candidate", "label": "C3: a toy design", "t": 1}' > "$B/queue/C3-cand-1/job.json"
cat > "$ROOT/fake_worker.py" << 'PY'
import json, os, sys
bench, ids = sys.argv[2], sys.argv[4:]
for jid in ids:
    os.makedirs(f"{bench}/done", exist_ok=True)
    os.rename(f"{bench}/queue/{jid}", f"{bench}/done/{jid}")
    json.dump({"status": "ok", "reward": 11.0, "requests": 5, "parity": "exact"}, open(f"{bench}/done/{jid}/result.json", "w"))
open(f"{bench}/ran", "w").write(" ".join(ids))
PY
S800_BENCH_DIR="$B" S800_BENCH_WORKER="$ROOT/fake_worker.py" sweep --design P2 --why "test" "c=2" "c=4" > /dev/null
finished || { echo "FAIL: the sweep with an asked check did not end"; cat "$W"/runs/sweep-*.log; exit 1; }
[ "$(cat "$B/ran" 2> /dev/null)" = "C3-cand-1" ] && grep -q "the outer loop's quick check is asked" "$W"/runs/sweep-*.log \
  && grep -q 'c=4: \$40.0/GPU-h' <<< "$(sweep --status)" || { echo "FAIL: the asked check did not run between two variants"; cat "$W"/runs/sweep-*.log; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
echo "ok: sweep stops when the live engine changes under it and on --stop, and a waiting benchmark and an asked quick check get the gap between two variants"

# A variant with the same launch as the server up (only the load differs) reuses it after a cache flush; a changed flag
# restarts; the warm run says so in its record; --fresh restarts every variant. A server without /flush_cache restarts.
setup warm1
export FAKE_STARTS="$W/starts.txt" FAKE_FLUSHES="$W/flushes.txt"
sweep --design P2 --why "the load, then a flag" --no-screen "c=2" "c=4" "c=4 --fast" > /dev/null || { echo "FAIL: the warm sweep did not start"; exit 1; }
finished || { echo "FAIL: the warm sweep did not end"; cat "$W"/runs/sweep-*.log; exit 1; }
[ "$(wc -l < "$W/starts.txt")" = 2 ] && [ "$(wc -l < "$W/flushes.txt")" = 1 ] || {
  echo "FAIL: same-launch variants were not served by one server ($(cat "$W/starts.txt" | tr '\n' ';') flushes $(cat "$W/flushes.txt" 2>/dev/null | wc -l))"
  cat "$W"/runs/sweep-*.log; exit 1; }
out=$(sweep --status)
grep -q 'c=4: \$40.0/GPU-h.*warm reuse' <<< "$out" && ! grep -q 'c=2: .*warm reuse' <<< "$out" && ! grep -q 'c=4 --fast: .*warm reuse' <<< "$out" || {
  echo "FAIL: the status does not mark only the reused run as warm: $out"; exit 1; }
"$PY" -c "
import json, glob
rec = [json.load(open(p)) for p in glob.glob('$W/runs/sw2_*/server_start.json')]
assert rec and rec[0]['start'] == 'warm' and rec[0]['cache_flushed'] and rec[0]['reused_after'].startswith('sw1_'), rec
assert not glob.glob('$W/runs/sw1_*/server_start.json') and not glob.glob('$W/runs/sw3_*/server_start.json')
" || { echo "FAIL: the warm run's record does not say how its server started"; exit 1; }
grep -q 'warm: the server of sw1_' "$W/explore/journal.jsonl" || { echo "FAIL: the planned attempt does not say it was a warm reuse"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
setup warm2
export FAKE_STARTS="$W/starts.txt" FAKE_FLUSHES="$W/flushes.txt"
sweep --design P2 --why "repeat on fresh servers" --no-screen --fresh "c=2" "c=4" > /dev/null && finished || { echo "FAIL: the --fresh sweep"; exit 1; }
[ "$(wc -l < "$W/starts.txt")" = 2 ] && [ ! -s "$W/flushes.txt" ] || { echo "FAIL: --fresh reused a server"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
setup warm3
export FAKE_STARTS="$W/starts.txt"; unset FAKE_FLUSHES
sweep --design P2 --why "no flush endpoint" --no-screen "c=2" "c=4" > /dev/null && finished || { echo "FAIL: the sweep without a flush endpoint"; exit 1; }
[ "$(wc -l < "$W/starts.txt")" = 2 ] && grep -q 'c=4: \$40.0/GPU-h' <<< "$(sweep --status)" || { echo "FAIL: a server that cannot flush was reused"; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
unset FAKE_STARTS
echo "ok: a variant with the same launch reuses the running server after a cache flush and says so; a changed flag, --fresh or no flush endpoint restarts"
# run.sh points every compile and JIT cache at one fixed directory outside /workspace, in the layout SGLang itself uses,
# so a second start of an engine (and a benchmark beside it) finds what the first compiled; a value already set wins.
block=$(sed -n '/^# compile caches: begin$/,/^# compile caches: end$/p' "$HERE/run.sh")
[ -n "$block" ] || { echo "FAIL: run.sh has no compile-cache block"; exit 1; }
got=$(env -i HOME="$ROOT/home" PATH="$PATH" TRITON_CACHE_DIR=/kept bash -c "$block"'
for v in SGLANG_CACHE_DIR SGLANG_JIT_CACHE_DIR SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
         TILELANG_CACHE_DIR CUDA_CACHE_PATH FLASHINFER_WORKSPACE_BASE; do echo "$v=${!v}"; done; bash -c "echo child=\$SGLANG_CACHE_DIR"')
C="$ROOT/home/.cache/s800-compile/sglang"
want="SGLANG_CACHE_DIR=$C SGLANG_JIT_CACHE_DIR=$C/jit SGLANG_DG_CACHE_DIR=$C/deep_gemm DG_JIT_CACHE_DIR=$C/deep_gemm TRITON_CACHE_DIR=/kept TORCHINDUCTOR_CACHE_DIR=$C/inductor TILELANG_CACHE_DIR=$C/tilelang CUDA_CACHE_PATH=$C/nv FLASHINFER_WORKSPACE_BASE=$C child=$C"
[ "$(tr '\n' ' ' <<< "$got" | sed 's/ $//')" = "$want" ] && [ -d "$C" ] || { echo "FAIL: the compile caches: $got"; exit 1; }
case "$C" in */workspace*) echo "FAIL: the compile caches are under the deliverable"; exit 1;; esac
REFS="${SGLANG_REFS:-$HOME/.cache/ssd-refs/sglang-v0.5.22}/python/sglang"
if [ -d "$REFS" ]; then           # each name is one the engine (or the library it sets it for) reads
  for v in SGLANG_CACHE_DIR SGLANG_JIT_CACHE_DIR SGLANG_DG_CACHE_DIR DG_JIT_CACHE_DIR TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR \
           TILELANG_CACHE_DIR CUDA_CACHE_PATH FLASHINFER_WORKSPACE_BASE; do
    grep -rqw "$v" "$REFS/srt" || { echo "FAIL: $v is not a name the engine's source knows"; exit 1; }
  done
fi
echo "ok: run.sh points every compile and JIT cache at one fixed directory outside the deliverable, in the engine's own layout"
# Three variants or more are screened: each on a short window (a screen), then the best of them on the full window.
setup f
sed -i 's/^sleep 30; python3 - <<.PY.$/python3 - <<'"'PY'"'/' "$ROOT/traffic/fake/run.sh"
sweep --design P2 --why "the sprint, screened" "c=2" "c=4" "c=3 --fast" > /dev/null || { echo "FAIL: the screened sweep did not start"; exit 1; }
finished || { echo "FAIL: the screened sweep did not end"; cat "$W"/runs/sweep-*.log; exit 1; }
[ "$(tr '\n' ' ' < "$W/runs/durations.txt")" = "240 240 240 full " ] || { echo "FAIL: the screens and the full run: $(cat "$W/runs/durations.txt")"; exit 1; }
grep -q "screens done: c=4 earned most" "$W"/runs/sweep-*.log && grep -q "Best: .*-full\]. Its server is still up" "$W"/runs/sweep-*.log \
  || { echo "FAIL: the best screen, run whole, is not the sweep's best"; cat "$W"/runs/sweep-*.log; exit 1; }
kill -- -"$(cat "$S/server.pid")" 2> /dev/null; sleep 1
echo "ok: a sprint of three variants or more is screened on short windows and its best runs the full window"
# --race: a run's income as it goes is read from the server's log, and a variant clearly behind the best earlier run at the
# same point of the window is stopped. The reading and the rule, on written logs.
"$PY" - "$HERE" "$ROOT" <<'PYR' || { echo "FAIL: the race's reading of a server log or its rule"; exit 1; }
import importlib.machinery, importlib.util, sys, time
loader = importlib.machinery.SourceFileLoader("sweep_race", sys.argv[1] + "/skills/serving-measurement/sweep")
sweep = importlib.util.module_from_spec(importlib.util.spec_from_loader("sweep_race", loader)); loader.exec_module(sweep)
prices = {"input": 1.0, "cached_input": 0.1, "output": 10.0}
def log(rate, upto):
    """A server that prefills `rate` new tokens every ten seconds and decodes at `rate / 10` tokens a second."""
    base, out = 1794960000, ["[2026-11-17 00:00:00] Prefill batch, #new-seq: 1, #new-token: 12, #cached-token: 0, probe"]
    stamp = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(base + t))
    for t in range(0, upto + 1, 10):
        out.append(f"[{stamp(t)}] Prefill batch, #new-seq: 1, #new-token: {rate}, #cached-token: {rate * 4}, full token usage: 0.1")
        out.append(f"[{stamp(t + 5)}] Decode batch, #running-req: 4, #token: 100, gen throughput (token/s): {rate / 10:.1f}, #queue-req: 0")
    return "\n".join(out)
def need(ok, what):
    if not ok: sys.exit(f"FAIL: {what}")
old = sweep.income_curve(log(4000, 900), prices, 900)
need(old and abs(old[-1][0] - 895) <= 10 and old[0][1] > 0, f"the log's income curve does not start at the first real prefill and run the window: {old[:2]} {old[-1:]}")
whole = sweep.earned_by(old, 900)
per_10s = (4000 * 1.0 + 16000 * 0.1 + 400 * 10 * 10.0) / 1e6
need(abs(whole - per_10s * 90) / whole < 0.03, f"the curve's dollars are not the priced tokens of the log: {whole} against {per_10s * 90}")
level = sweep.race_verdict(sweep.income_curve(log(4000, 400), prices, 900), old, 900)
behind_early = sweep.race_verdict(sweep.income_curve(log(2800, 300), prices, 900), old, 900)
behind = sweep.race_verdict(sweep.income_curve(log(2800, 400), prices, 900), old, 900)
slightly = sweep.race_verdict(sweep.income_curve(log(3760, 400), prices, 900), old, 900)
late = sweep.race_verdict(sweep.income_curve(log(3760, 560), prices, 900), old, 900)
need(not level[0] and not behind_early[0] and behind[0] and abs(behind[2] - 0.30) < 0.03 and not slightly[0] and late[0],
     f"the rule does not stop a run 30% behind at 40% of the window, or stops one too early, or one 6% behind before 60%: {level} {behind_early} {behind} {slightly} {late}")
need(sweep.race_verdict([], old, 900) == (False, 0.0, 0.0), "a run with no log yet was judged")
# The run raced against is the best on the seed and window at any load: one engine run in four is at a load no earlier run had.
import json, tempfile
from pathlib import Path
root = Path(tempfile.mkdtemp(dir=sys.argv[2]))
for name, c, income, gate, win in (("a", 12, 47.8, 1, 900), ("b", 16, 41.0, 1, 900), ("c", 20, 60.0, 0, 900), ("d", 12, 70.0, 1, 600)):
    (root / name).mkdir()
    (root / name / "result.json").write_text(json.dumps({"gate": gate, "metrics": {"concurrency": c, "duration_s": win, "seed": 1, "income_per_gpu_hour": income}}))
    (root / name / "server.log").write_text(f"log of {name}")
sweep.RUNS = root
need(sweep.incumbent(16, 1, 900, "new")[:2] == ("a", 47.8) and sweep.incumbent(16, 1, 900, "new")[3] == 12 and sweep.incumbent(16, 2, 900, "new") is None
     and sweep.incumbent(12, 1, 900, "a")[0] == "b", "the race is not run against the best earlier run on the seed and window")
# Ensure a refused or failed variant run ignores stale `result.json` files left in the same directory by an earlier run.
import time as _t
need(sweep.summary({"name": "a"}, since=_t.time() + 5) is None and (sweep.summary({"name": "a"}, since=0) or {}).get("income") == 47.8,
     "a result.json older than the run was read as the run's own")
print("ok: a run in flight is read from the server's log and stopped only when it is behind the earlier run by the margin of its point in the window")
PYR
echo PASS
