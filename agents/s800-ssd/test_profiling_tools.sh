#!/bin/bash
# Offline tests of the profiling tools: profile-traffic against a fake SGLang server (records what /start_profile was
# sent, writes a fake trace where it was asked to: 0.5.22's step spans, or an older engine's Python frames), with
# roofline stubbed on PATH; roofline step and its log reader on fixtures (test_roofline_traces.sh); and kbench's
# template. No GPU, no real server. Usage: bash agents/s800-ssd/test_profiling_tools.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PT="$HERE/skills/serving-measurement/profile-traffic"
KB="$HERE/skills/serving-kernels/kbench"
T="$(mktemp -d "${TMPDIR:-/tmp}/test_profiling_tools.XXXXXX")"
SERVER_PID=""
cleanup() { [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT
fail() { echo "FAIL: $*"; exit 1; }
PY="$(command -v python3)"

for tool in "$PT" "$KB"; do
  [ -x "$tool" ] || fail "$(basename "$tool") is not executable"
  "$tool" --help > /dev/null || fail "$(basename "$tool") --help"
done

# ---- the stub roofline: records its arguments and prints a summary shaped like `roofline step`
mkdir -p "$T/bin"
cat > "$T/bin/roofline" <<EOF
#!/bin/bash
echo "\$*" >> "$T/roofline.calls"
echo "Step time, from the engine's own step[...] spans (GPU side, one target-model forward to the next): decode median 30.00 ms."
echo
printf '%-8s%-9s%5s%7s%7s%9s\n' stage forward bs toks count "step ms"
for i in 1 2 3 4 5 6; do echo "decode  VERIFY    \$i      -     20    30.00"; done
echo "step ms runs from a target forward to the next one (draft forwards ride inside it)."
echo
echo "20 steps, 30.00 ms each; GPU busy 90.0%, gap 3.00 ms/step; 900 kernel launches/step"
echo
printf '%8s%7s%7s%9s  %-24s%s\n' ms/step %busy calls us/call family kernel
for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do echo "   1.000  3.0%    1.0    100.0  GEMM (BF16, cuBLAS)     kernel_\$i"; done
echo
echo "By family (kernel registry: KERNELS in roofline):"
printf '%8s%7s  %-30s%-30s%s\n' ms/step %busy family owner "biggest kernel"
for i in 1 2 3 4 5 6 7 8 9; do echo "    1.00   3.0%  family_\$i                      serving-kernels               kernel_1"; done
echo "Unknown to the registry: 1 kernels, 0.1% of busy time. The biggest:"
echo "     0.010 ms/step  mystery_kernel"
echo "A kernel at its roofline at this shape can still go: fewer launches, fewer bytes per step, or a different step."
EOF
chmod +x "$T/bin/roofline"
export PATH="$T/bin:$PATH"

# ---- the fake server
cat > "$T/fake_server.py" <<'PY'
import gzip, json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port, log, running, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]

def py(name, ts, dur):
    return {"ph": "X", "cat": "python_function", "name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 1}

def launch(ts, corr):
    return {"ph": "X", "cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": ts, "dur": 5, "pid": 1, "tid": 1, "args": {"correlation": corr}}

def kernel(name, ts, dur, corr):
    return {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": 7, "args": {"correlation": corr}}

def spans_trace():
    """SGLang 0.5.22: no Python frames (with_stack off), the engine's step spans on the GPU timeline instead. Three VERIFY
    iterations (each with its DRAFT forward and a glue kernel after it) around one EXTEND with its draft extend."""
    ev, corr, ext = [], 0, 100
    def kern(name, ts, dur):
        nonlocal corr
        corr += 1
        ev.append(launch(ts - 50, corr))
        ev.append(kernel(name, ts, dur, corr))
    def span(name, ts, dur):
        nonlocal ext
        ext += 1
        for tid in (13, 21):                 # one copy per stream, one External id
            ev.append({"ph": "X", "cat": "gpu_user_annotation", "name": name, "ts": ts, "dur": dur, "pid": 0, "tid": tid,
                       "args": {"External id": ext}})
    for kind, t0 in [("d", 0), ("d", 1000), ("p", 2000), ("d", 5000)]:
        if kind == "d":
            span("step[VERIFY bs=4]", t0 + 100, 500); kern("verify_attn", t0 + 100, 200); kern("verify_gemm", t0 + 350, 200)
            span("step[DRAFT bs=4]", t0 + 650, 100); kern("draft_gemm", t0 + 650, 100)
            kern("glue_after_verify", t0 + 800, 50)
        else:
            span("step[EXTEND bs=1 toks=8192]", t0 + 100, 2000); kern("prefill_attn", t0 + 100, 1500); kern("prefill_gemm", t0 + 1650, 400)
            span("step[DRAFT bs=1 toks=8192]", t0 + 2150, 300); kern("draft_extend_gemm", t0 + 2150, 300)
    corr += 1
    ev.append(launch(9000, corr))                        # a kernel after the last span ends: belongs to no stage
    ev.append(kernel("stray", 9100, 50, corr))
    return {"traceEvents": ev}

def trace():
    """An older engine (frames, with_stack on): three decode steps (graph replays) around one prefill step."""
    ev, corr = [], 0
    for step, (kind, t0) in enumerate([("d", 0), ("d", 1000), ("p", 2000), ("d", 5000)]):
        name = ("sglang/srt/model_executor/cuda_graph_runner.py(812): replay" if kind == "d"
                else "sglang/srt/model_executor/model_runner.py(2101): forward_extend")
        ev.append(py(name, t0, 400))
        for k in range(2 if kind == "d" else 3):
            corr += 1
            ev.append(launch(t0 + 10 + k * 20, corr))
            ev.append(kernel(("decode_gemm" if kind == "d" else "prefill_attn") + str(k), t0 + 100 + k * 150, 100, corr))
    corr += 1
    ev.append(launch(9000, corr))                        # a launch outside every step: belongs to no stage
    ev.append(kernel("stray", 9100, 50, corr))
    return {"traceEvents": ev}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, text, ctype="text/plain"):
        body = text.encode()
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/metrics":
            return self.reply(200, '# HELP sglang:num_running_reqs x\nsglang:num_running_reqs{tp_rank="0"} %s\n' % running)
        self.reply(404, "no")
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
        with open(log, "a") as f:
            f.write(json.dumps({"path": self.path, "body": json.loads(body) if body else None}) + "\n")
        if self.path == "/start_profile":
            req = json.loads(body)
            out = req["output_dir"]
            os.makedirs(out, exist_ok=True)
            names = (["1.5-TP-0-EXTEND.trace.json.gz", "1.5-TP-0-DECODE.trace.json.gz"] if req.get("profile_by_stage")
                     else ["1.5-TP-0.trace.json.gz"])
            for n in names:
                with gzip.open(os.path.join(out, n), "wt") as f:
                    json.dump(spans_trace() if mode == "spans" else trace(), f)
            return self.reply(200, "Start profiling.\n")
        self.reply(200, "ok\n")

HTTPServer(("127.0.0.1", port), H).serve_forever()
PY

free_port() { "$PY" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()'; }
start_server() {   # running-requests [trace mode: spans (0.5.22, the default) or frames (older)]
  [ -n "$SERVER_PID" ] && { kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
  PORT=$(free_port); : > "$T/requests.log"
  "$PY" "$T/fake_server.py" "$PORT" "$T/requests.log" "$1" "${2:-spans}" & SERVER_PID=$!
  for _ in $(seq 50); do "$PY" -c "import socket; socket.create_connection(('127.0.0.1',$PORT),1)" 2>/dev/null && return; sleep 0.1; done
  fail "the fake server did not start"
}

# 1. Nothing listens: a clear refusal, no request, no roofline.
PORT=$(free_port)
out=$("$PT" --windows 1 --port "$PORT" --out "$T/p0" 2>&1); code=$?
[ $code -ne 0 ] || fail "profile-traffic ran with no server"
grep -q "no server listens on 127.0.0.1:$PORT" <<< "$out" || fail "no-server refusal unclear: $out"
[ ! -f "$T/roofline.calls" ] || fail "roofline ran with no server"
echo "ok: profile-traffic refuses when no server listens"

# 2. A server with no running request: refused, and /start_profile never sent.
start_server 0
out=$("$PT" --windows 1 --port "$PORT" --out "$T/p1" --wait-traffic 0 2>&1); code=$?
[ $code -ne 0 ] || fail "profile-traffic profiled an idle server"
grep -q "no running request" <<< "$out" || fail "idle refusal unclear: $out"
grep -q start_profile "$T/requests.log" && fail "an idle server was sent /start_profile"
echo "ok: profile-traffic refuses an idle server (no running request in /metrics)"

# 3. Live traffic on 0.5.22: the request fields (with_stack off by default), the split by the engine's step spans,
#    roofline step on each stage, short output.
start_server 12 spans
out=$("$PT" --windows 1 --port "$PORT" --out "$T/p2" --steps 7 2>&1); code=$?
[ $code -eq 0 ] || fail "profile-traffic failed on a live fake server: $out"
"$PY" - "$T/requests.log" "$T/p2" <<'PY' || fail "the /start_profile request"
import json, sys
reqs = [json.loads(l) for l in open(sys.argv[1])]
paths = [r["path"] for r in reqs]
assert paths == ["/start_profile"], f"expected one /start_profile and nothing else (no stop, no shutdown): {paths}"
b = reqs[0]["body"]
assert b["output_dir"] == sys.argv[2], b
assert b["num_steps"] == 7, b
assert set(b["activities"]) == {"CPU", "GPU"}, b
assert b["profile_by_stage"] is False and b["with_stack"] is False and b["record_shapes"] is True, b
PY
grep -qx "step $T/p2/decode.trace.json.gz" "$T/roofline.calls" || fail "roofline step not run on the decode trace: $(cat "$T/roofline.calls")"
grep -qx "step $T/p2/prefill.trace.json.gz" "$T/roofline.calls" || fail "roofline step not run on the prefill trace"
"$PY" - "$T/p2" <<'PY' || fail "the split by step spans"
import gzip, json, sys
def load(n): return json.load(gzip.open(f"{sys.argv[1]}/{n}.trace.json.gz", "rt"))
d, p = load("decode"), load("prefill")
dk = [e["name"] for e in d["traceEvents"] if e.get("cat") == "kernel"]
pk = [e["name"] for e in p["traceEvents"] if e.get("cat") == "kernel"]
# The glue after the last forward ends belongs to no stage, like the stray kernel: nothing after it says what it was.
assert sorted(dk) == sorted(["verify_attn", "verify_gemm", "draft_gemm"] * 3 + ["glue_after_verify"] * 2), dk
assert sorted(pk) == ["draft_extend_gemm", "prefill_attn", "prefill_gemm"], pk          # the draft extend (toks=) is prefill
dm, pm = d["profile_traffic"], p["profile_traffic"]
assert dm["split"] == "step spans" and dm["steps"] == 3 and pm["steps"] == 1, (dm, pm)
assert dm["shapes"] == {"VERIFY bs=4": 3, "DRAFT bs=4": 3} and pm["shapes"] == {"EXTEND bs=1 toks=8192": 1, "DRAFT bs=1 toks=8192": 1}, (dm, pm)
spans = [e["name"] for e in d["traceEvents"] if e.get("cat") == "gpu_user_annotation"]
assert sorted(spans) == sorted(["step[VERIFY bs=4]", "step[DRAFT bs=4]"] * 3), spans             # one per forward, names kept
marks = [e for e in d["traceEvents"] if e.get("cat") == "user_annotation"]
assert len(marks) == 3, marks
assert all(e["name"] == "cudaGraphLaunch" for e in d["traceEvents"] if e.get("cat") == "cuda_runtime"), "graph launches kept"
# The prefill iteration (2100 to the next forward at 5100) is cut out of the decode timeline.
last = max(e["ts"] for e in d["traceEvents"] if e.get("cat") == "kernel")
assert last == 5650 - 3000, last
PY
lines=$(wc -l <<< "$out")
[ "$lines" -le 60 ] || fail "profile-traffic printed $lines lines (at most 60): $out"
grep -q "kernel_6" <<< "$out" && ! grep -q "kernel_7" <<< "$out" || fail "the summary is not cut to the top kernels"
grep -q "family_6" <<< "$out" && ! grep -q "family_7" <<< "$out" || fail "the family table is not cut to 6 rows"
grep -q "decode  VERIFY    4" <<< "$out" && ! grep -q "decode  VERIFY    5" <<< "$out" || fail "the shape table is not cut to 4 rows"
grep -q "mystery_kernel" <<< "$out" || fail "unknown kernels are not shown by name"
grep -q "To kda" <<< "$out" || fail "no line on what to send kda"
kill -0 "$SERVER_PID" || fail "the server is gone after profiling"
echo "ok: profile-traffic sends the window without stacks, splits decode from prefill by step spans, reads both ($lines lines)"

# 3a. The default samples the run: several windows, each its own /start_profile into its own directory.
: > "$T/requests.log"
out=$("$PT" --port "$PORT" --out "$T/pw" --steps 7 --windows 2 --every 0 2>&1) || fail "two profile windows: $out"
"$PY" - "$T/requests.log" "$T/pw" <<'PY' || fail "the profile windows"
import json, sys
reqs = [json.loads(l) for l in open(sys.argv[1])]
dirs = [r["body"]["output_dir"] for r in reqs if r["path"] == "/start_profile"]
assert dirs == [f"{sys.argv[2]}/w1", f"{sys.argv[2]}/w2"], dirs
PY
grep -q "== window 2 of 2" <<< "$out" || fail "the windows are not announced: $out"
echo "ok: profile-traffic takes several windows over a run, each in its own directory"

# 3b. An older engine (no step spans): --with-stack asks for frames, and the frame fallback splits by them.
start_server 12 frames
: > "$T/roofline.calls"
out=$("$PT" --windows 1 --port "$PORT" --out "$T/p2f" --steps 7 --with-stack 2>&1) || fail "the frame fallback: $out"
grep -q '"with_stack": true' "$T/requests.log" || fail "--with-stack did not ask for stacks"
"$PY" - "$T/p2f" <<'PY' || fail "the split by frames"
import gzip, json, sys
def load(n): return json.load(gzip.open(f"{sys.argv[1]}/{n}.trace.json.gz", "rt"))
d, p = load("decode"), load("prefill")
dk = [e["name"] for e in d["traceEvents"] if e.get("cat") == "kernel"]
pk = [e["name"] for e in p["traceEvents"] if e.get("cat") == "kernel"]
assert sorted(dk) == sorted(["decode_gemm0", "decode_gemm1"] * 3), dk
assert sorted(pk) == ["prefill_attn0", "prefill_attn1", "prefill_attn2"], pk
assert d["profile_traffic"]["split"] == "frames" and d["profile_traffic"]["steps"] == 3 and p["profile_traffic"]["steps"] == 1
marks = [e for e in d["traceEvents"] if e.get("cat") == "user_annotation"]
assert len(marks) == 3, marks
# The prefill step (GPU 2100-2500) is cut out of the decode timeline: the last decode step moves left by its length.
last = max(e["ts"] for e in d["traceEvents"] if e.get("cat") == "kernel")
assert last == 5250 - 400, last
PY
echo "ok: on an engine without step spans, --with-stack and the frame regexes still split decode from prefill"

# 3c. The fallback regexes know 0.5.22's runner names; a trace with neither spans nor frames is read whole, and the
#     message names --with-stack.
"$PY" - "$PT" "$T" <<'PY' || fail "the frame fallback"
import argparse, contextlib, importlib.machinery as m, importlib.util as u, io, re, sys
from pathlib import Path
s = u.spec_from_loader("pt", m.SourceFileLoader("pt", sys.argv[1])); pt = u.module_from_spec(s); s.loader.exec_module(pt)
args = argparse.Namespace(decode_match=pt.DECODE, prefill_match=pt.PREFILL, with_stack=False)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    got = pt.split_trace([{"ph": "X", "cat": "kernel", "name": "k", "ts": 0, "dur": 1}], Path("w.trace.json.gz"), Path(sys.argv[2]), {"decode"}, args)
assert got == {"window": Path("w.trace.json.gz")} and "--with-stack" in buf.getvalue(), (got, buf.getvalue())
dec, pre = re.compile(pt.DECODE), re.compile(pt.PREFILL)
assert dec.search("sglang/srt/model_executor/runner/decode_cuda_graph_runner.py(1598): execute")
assert dec.search("sglang/srt/model_executor/runner/eager_runner.py(240): _execute_decode")
assert pre.search("sglang/srt/model_executor/runner/eager_runner.py(269): _execute_extend")
assert pre.search("sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py(2246): execute")
assert not pre.search("sglang/srt/model_executor/runner/decode_cuda_graph_runner.py(1598): execute")
PY
"$PT" --help | grep -q "carry no frames" || fail "--help does not say graph-replayed kernels carry no frames"
echo "ok: the frame fallback knows 0.5.22's runner names, and --help says graph-replayed kernels carry no frames"

# 4. --by-stage: SGLang's own split; roofline reads its EXTEND and DECODE files. --stage decode reads only DECODE.
: > "$T/roofline.calls"; : > "$T/requests.log"
out=$("$PT" --windows 1 --port "$PORT" --out "$T/p3" --by-stage --stage decode 2>&1) || fail "--by-stage: $out"
grep -q '"profile_by_stage": true' "$T/requests.log" || fail "--by-stage did not ask for profile_by_stage"
grep -q -- "-DECODE.trace.json.gz" "$T/roofline.calls" || fail "--by-stage did not read the DECODE trace"
grep -q -- "-EXTEND" "$T/roofline.calls" && fail "--stage decode read the prefill trace"
echo "ok: --by-stage asks SGLang to split, and --stage picks the file"

# 5. --no-step skips roofline; --field and --drop change the request.
: > "$T/roofline.calls"; : > "$T/requests.log"
out=$("$PT" --windows 1 --port "$PORT" --out "$T/p4" --no-step --field profile_prefix=live --field num_steps=3 --drop record_shapes 2>&1) \
  || fail "--no-step: $out"
[ -s "$T/roofline.calls" ] && fail "--no-step still ran roofline"
"$PY" - "$T/requests.log" <<'PY' || fail "--field/--drop"
import json, sys
b = json.loads(open(sys.argv[1]).readline())["body"]
assert b["profile_prefix"] == "live" and b["num_steps"] == 3 and "record_shapes" not in b, b
PY
grep -q "decode: $T/p4/decode.trace.json.gz" <<< "$out" || fail "--no-step does not print the trace paths: $out"
echo "ok: --no-step captures only; --field and --drop edit the request"

# ---- kbench
export KBENCH_DIR="$T/bench"
"$KB" new gate_topk --op "router top-k at decode batch" > /dev/null || fail "kbench new"
B="$KBENCH_DIR/gate_topk.py"
[ -f "$B" ] || fail "kbench new wrote no file"
"$PY" -m py_compile "$B" || fail "the generated benchmark does not compile"
"$KB" new gate_topk --op "again" > /dev/null 2>&1 && fail "kbench new overwrote an existing benchmark without --force"
echo '{"text_config": {"hidden_size": 2048}, "model_type": "x"}' > "$T/config.json"
out=$(CUDA_VISIBLE_DEVICES="" "$PY" "$B" --dry --config "$T/config.json") || fail "--dry: $out"
grep -q '"name": "decode bs=1", "tokens": 1, "hidden": 2048' <<< "$out" || fail "--dry does not read the served config: $out"
grep -q "variants baseline, candidate" <<< "$out" || fail "--dry does not list the variants"
echo "ok: kbench new writes a benchmark that compiles and runs --dry from the served config"

# The stub explore records how kbench run queues the benchmark.
cat > "$T/bin/explore" <<EOF
#!/bin/bash
printf '%s\n' "\$@" > "$T/explore.args"
EOF
chmod +x "$T/bin/explore"
EXPLORE_BY=kda "$KB" run --design P3 gate_topk -- --iters 50 > /dev/null || fail "kbench run"
want="gpu --wait --by kda --minutes 10 --design P3 -- python3 $B --check --bench --iters 50"
[ "$(tr '\n' ' ' < "$T/explore.args" | sed 's/ $//')" = "$want" ] || fail "kbench run queued: $(tr '\n' ' ' < "$T/explore.args")"
echo "ok: kbench run queues --check --bench through explore gpu --wait"

# --check: an unfilled template fails, a correct candidate passes, a wrong one fails non-zero. On CPU, when torch is here.
if "$PY" -c "import torch" 2>/dev/null; then
  CUDA_VISIBLE_DEVICES="" "$PY" "$B" --check --device cpu > /dev/null 2>&1 && fail "--check passed an unfilled template"
  "$PY" - "$B" <<'PY' || fail "--check on CPU"
import contextlib, importlib.util, io, sys, torch
spec = importlib.util.spec_from_file_location("bench", sys.argv[1]); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.make_inputs = lambda s, device, dtype: (torch.randn(s["tokens"], 64, device=device, dtype=dtype),)
m.reference = lambda x: torch.softmax(x.float(), -1)
m.VARIANTS["baseline"] = lambda x: torch.softmax(x, -1)
m.VARIANTS["candidate"] = lambda x: torch.softmax(x.float(), -1).to(x.dtype)
with contextlib.redirect_stdout(io.StringIO()):
    assert m.main(["--check", "--device", "cpu", "--shape", "decode"]) == 0, "a correct candidate failed parity"
m.VARIANTS["candidate"] = lambda x: (torch.softmax(x.float(), -1) * 1.1).to(x.dtype)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    assert m.main(["--check", "--device", "cpu", "--shape", "decode"]) == 1, "a wrong candidate passed parity"
assert "FAIL" in buf.getvalue() and "max abs" in buf.getvalue(), buf.getvalue()
PY
  echo "ok: --check reports max abs/rel error at the dtype's tolerance and fails non-zero on a miss (CPU)"
else
  echo "skip: torch is not importable here, so --check was not exercised"
fi
bash "$HERE/test_roofline_traces.sh" || fail "test_roofline_traces.sh"
echo "ok: all profiling-tool tests passed"
