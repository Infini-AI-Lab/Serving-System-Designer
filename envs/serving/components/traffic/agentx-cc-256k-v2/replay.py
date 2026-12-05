"""agentx-cc-256k-v2: replay recorded agentic coding sessions against a server and price what it serves.

v2 differs from agentx-cc-256k in how the score is computed, not in what is sent (see "Income" and "Gate"):
the denominator is the traffic window, and a request abandoned at the drain deadline is a failure unless it
was sent too late to finish. Everything about the load -- sessions, prefixes, timing, requests -- is v1's.

Load model (see reference.json "run"):
  * CONCURRENCY lanes. Each lane replays one session at a time, taken in order from a seeded queue, starting at a
    seeded point inside the session. Its first request is a primer (max_tokens 1, not counted) that warms the
    session's prefix; the lane then replays every later request of that session, in all its streams (main agent,
    subagents, parallel workers), and moves to the next queue entry when the session is done.
  * A request is sent min(gap_s, max_gap_s) after the request it follows finishes, and after every stream it waits
    for (a parent waiting for its subagents) has finished. If nothing is in flight anywhere, pending start times
    shift so the next request goes out within system_idle_cap_s.
  * Requests start during duration_s; those in flight at the end may finish during drain_s.
Requests: POST /v1/completions, streaming, prompt as token ids, greedy, skip_special_tokens false (special tokens
generated past EOS stay in the text), max_tokens = recorded output. The server must honor ignore_eos: a request
whose output falls short of max_tokens counts as failed.
Prompt content is synthesized: every block is 64 tokens of code sliced from data/code.txt at a position derived from
the seed, so blocks shared in the recording are identical here and the prefix-cache structure is reproduced.

Income per GPU-hour = (uncached input x input price + cached input x cached price + output x output price)
                      / (GPU_COUNT x DURATION_S / 3600)
  The denominator is the traffic window, a constant. v1 divided by the time to the last completion, which
  the server could move: a straggler finished late in the drain stretched it, a request left hanging at the
  drain deadline shrank it for free, so finishing more work could lower the score. Here every successful
  completion, drain included, adds to the numerator and nothing adds to the denominator.
  input tokens are counted by the client (it sends token ids); cached tokens are what the server reports in
  usage.prompt_tokens_details.cached_tokens (capped at the input); output tokens are what it reports in
  usage.completion_tokens, capped at max_tokens and at the UTF-8 bytes of the text received (every token of a
  byte-level BPE vocabulary decodes to at least one byte). Output is not re-tokenized: repetitive output (runs of
  tabs) re-tokenizes to a fraction of the tokens generated.
Gate: completion, and faithfulness (hidden probe requests whose leading greedy output must match the reference
engine's). The SLO given in the SLO environment variable (set by the scenario; e.g. {"ttft_s": {"percentile": 90,
"max": 10}, "stream_tokens_per_s": {"percentile": 10, "min": 20}}) is the customer's requirement: every check is
computed and reported (checks.slo_*, metrics.slo_met), and it gates the run only when SLO_GATE=1. The result of a
run is therefore the pair (SLO met?, income), not one number. Completion: a request still running at the drain deadline
is cancelled and COUNTS AS FAILED, unless it was sent inside the last abort_grace_s (default drain_s) of the window,
when it is excused -- a request sent at the very end with an 8k-token output cannot finish in the drain on any
server. The gate then allows failed <= max(1, floor((1 - completion_rate.min) x finished)) and at least one
success, so one transient error does not zero a run of a hundred requests. Latency percentiles are always
reported; reference.json "reference_measurements" holds the reference engine's numbers to choose an SLO against.

Inputs (env): SERVE_URL, MODEL_PATH, RESULT_DIR; optional GPU_COUNT, SLO, and the parameters declared in reference.json
"parameters" (CONCURRENCY: set by the system; DURATION_S: development only).
Output: RESULT_DIR/result.json (+ details.json).
"""
import asyncio
import gzip
import hashlib
import heapq
import json
import os
import sys
import random
import subprocess
import time
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
RUN = REF["run"]
# Maintainer-side seed sweep only (tools/seed_sweep.py). TRAFFIC_SEED replaces run.seed for this process,
# so one entry can be measured on several seeds without rewriting the file every task reads. A graded run
# never sets it: acceptance selects its seed by overriding reference.json itself, which is the record.
if os.environ.get("TRAFFIC_SEED"):
    RUN = dict(RUN, seed=int(os.environ["TRAFFIC_SEED"]))
BLOCK = 64
MARKER_TOKENS = 16


def log(msg):
    print(f"[agentx-cc-256k] {msg}", flush=True)


def h64(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


# ------------------------------------------------------------------ content

class Content:
    """Deterministic prompt synthesis from the seed: chat framing + per-trajectory marker + 64-token code blocks."""

    def __init__(self, tok, seed):
        self.seed = seed
        text = (HERE / "data" / "code.txt").read_text()
        special = set(tok.all_special_ids)
        ids = [t for t in tok(text, add_special_tokens=False).input_ids if t not in special]
        self.pool = array("l", ids)
        rendered = tok.apply_chat_template([{"role": "user", "content": "\x01"}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
        head, tail = rendered.split("\x01")
        self.head = tok(head, add_special_tokens=False).input_ids
        self.tail = tok(tail, add_special_tokens=False).input_ids

    def block(self, traj, key):
        off = h64(self.seed, traj, key) % (len(self.pool) - BLOCK)
        return self.pool[off:off + BLOCK]

    def marker(self, traj):
        return [self.pool[h64(self.seed, "marker", traj, i) % len(self.pool)] for i in range(MARKER_TOKENS)]


def request_block_keys(session, idx, memo):
    """Block keys of request idx's prompt: the first `keep` keys of its base, then `add` fresh keys."""
    chain, i = [], idx
    while i is not None and i not in memo:
        chain.append(i)
        i = session["requests"][i]["base"]
    for j in reversed(chain):
        r = session["requests"][j]
        prefix = memo[r["base"]][:r["keep"]] if r["base"] is not None else array("q")
        memo[j] = prefix + array("q", (j * 100_000 + k for k in range(r["add"])))
    return memo[idx]


def prompt_ids(content, session, idx, traj, memo):
    ids = list(content.head) + content.marker(traj)
    for key in request_block_keys(session, idx, memo):
        ids.extend(content.block(traj, key))
    ids.extend(content.tail)
    return ids


def load_sessions():
    with gzip.open(HERE / "data" / "sessions.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def plan_trajectory(sessions, seed, position):
    """Queue position -> (session index, start request index). Deterministic in (seed, position)."""
    rng = random.Random(h64(seed, "queue", position))
    s = rng.randrange(len(sessions))
    reqs = sessions[s]["requests"]
    main = [i for i, r in enumerate(reqs) if sessions[s]["streams"][r["stream"]]["kind"] == "main"]
    horizon = max(1, int(len(main) * RUN["start_max_fraction"]))
    return s, main[rng.randrange(horizon)]


def max_tokens_for(session, idx, n_prompt):
    out = min(session["requests"][idx]["out"], RUN["max_output_tokens"])
    return max(1, min(out, RUN["context_limit"] - n_prompt))


# ------------------------------------------------------------------ replay

class Trajectory:
    def __init__(self, position, session_index, session, start, t0):
        self.position, self.si, self.session, self.start, self.t0 = position, session_index, session, start, t0
        reqs = session["requests"]
        self.members = [i for i in range(start + 1, len(reqs))]
        self.done = {}                       # request idx -> completion time
        self.last_of_stream = {}
        for i in self.members:
            self.last_of_stream[reqs[i]["stream"]] = i
        self.remaining = set(self.members)
        self.scheduled = set()                # requests already queued or sent
        self.memo = {}
        self.lane = None


class Replayer:
    def __init__(self, url, model, content, sessions, tok, concurrency):
        self.url, self.model, self.content, self.sessions, self.tok = url, model, content, sessions, tok
        self.concurrency = concurrency
        self.heap, self.seq, self.inflight = [], 0, 0
        self.records, self.next_position = [], 0
        self.lanes = {}
        self.stop_dispatch = False
        self.tasks = set()

    def push(self, when, traj, idx, primer=False):
        self.seq += 1
        traj.scheduled.add(idx)
        heapq.heappush(self.heap, (when, self.seq, traj, idx, primer))

    def start_lane(self, lane, now):
        position = self.next_position
        self.next_position += 1
        si, start = plan_trajectory(self.sessions, self.content.seed, position)
        traj = Trajectory(position, si, self.sessions[si], start, now)
        traj.lane = lane
        self.lanes[lane] = traj
        self.push(now, traj, start, primer=True)

    def ready_time(self, traj, idx):
        """None if dependencies are pending, else the time the request may be sent."""
        r = traj.session["requests"][idx]
        cap = RUN["max_gap_s"]
        after = r["after"]
        if after is not None and after >= traj.start:
            if after not in traj.done:
                return None
            when = traj.done[after] + min(r["gap_s"], cap)
        else:
            start_s = traj.session["requests"][traj.start]["start_s"]
            when = traj.t0 + min(max(0.0, r["start_s"] - start_s), cap)
        for stream in r["waits_for"]:
            last = traj.last_of_stream.get(stream)
            if last is not None and last < idx:
                if last not in traj.done:
                    return None
                when = max(when, traj.done[last])
        return when

    def on_complete(self, traj, idx, now):
        traj.done[idx] = now
        traj.remaining.discard(idx)
        if self.stop_dispatch:
            return
        for j in list(traj.remaining):
            if j in traj.scheduled:
                continue
            when = self.ready_time(traj, j)
            if when is not None:
                self.push(when, traj, j)
        if not traj.remaining and self.lanes.get(traj.lane) is traj:
            self.start_lane(traj.lane, now)

    async def send(self, http, traj, idx, primer):
        ids = prompt_ids(self.content, traj.session, idx, traj.position, traj.memo)
        mt = 1 if primer else max_tokens_for(traj.session, idx, len(ids))
        body = {"model": self.model, "prompt": ids, "max_tokens": mt, "temperature": 0.0, "ignore_eos": True,
                "skip_special_tokens": False, "stream": True, "stream_options": {"include_usage": True}}
        rec = {"position": traj.position, "session": traj.si, "request": idx, "primer": primer, "lane": traj.lane,
               "input_tokens": len(ids), "max_tokens": mt, "t_send": time.monotonic(), "t_first": None, "t_last": None,
               "text": "", "cached_tokens": 0, "reported_output_tokens": None, "ok": False, "error": None}
        self.inflight += 1
        try:
            # A request can never legitimately outlive the drain deadline, and the drain cancels it there; this
            # is a socket guard for the case where that cancel does not arrive, not a documented limit. (v1's
            # request_timeout_s of 1500 could not fire inside a 1200 s run, so it was a limit in name only.)
            timeout = __import__("aiohttp").ClientTimeout(total=RUN["duration_s"] + RUN["drain_s"] + 60)
            async with http.post(self.url + "/v1/completions", json=body, timeout=timeout) as resp:
                if resp.status != 200:
                    rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                else:
                    buf = b""
                    async for chunk in resp.content.iter_any():
                        buf += chunk
                        while b"\n" in buf:
                            line, buf = buf.split(b"\n", 1)
                            line = line.strip()
                            if not line.startswith(b"data:"):
                                continue
                            data = line[5:].strip()
                            if data == b"[DONE]":
                                continue
                            obj = json.loads(data)
                            for choice in obj.get("choices") or []:
                                piece = choice.get("text") or ""
                                if piece:
                                    now = time.monotonic()
                                    rec["t_first"] = rec["t_first"] or now
                                    rec["t_last"] = now
                                    rec["text"] += piece
                            usage = obj.get("usage") or {}
                            details = usage.get("prompt_tokens_details") or {}
                            if details.get("cached_tokens") is not None:
                                rec["cached_tokens"] = int(details["cached_tokens"])
                            if usage.get("completion_tokens") is not None:
                                rec["reported_output_tokens"] = int(usage["completion_tokens"])
                    rec["ok"] = True
        except asyncio.CancelledError:
            rec["aborted"] = True
            rec["error"] = "aborted at the drain deadline"
            raise
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            self.inflight -= 1
            rec["t_done"] = time.monotonic()
            self.records.append(rec)
            self.on_complete(traj, idx, rec["t_done"])

    async def run(self):
        import aiohttp

        # One connection per request, as SGLang's benchmark does: reusing an idle keep-alive connection races the
        # server closing it (seen as ServerDisconnectedError on the reference server).
        connector = aiohttp.TCPConnector(limit=0, force_close=True)
        async with aiohttp.ClientSession(connector=connector) as http:
            t_start = time.monotonic()
            for lane in range(self.concurrency):
                self.start_lane(lane, t_start)
            end = t_start + RUN["duration_s"]
            idle_cap = RUN["system_idle_cap_s"]
            while time.monotonic() < end:
                now = time.monotonic()
                if self.heap and self.inflight == 0 and self.heap[0][0] > now + idle_cap:
                    shift = self.heap[0][0] - (now + idle_cap)
                    self.heap = [(w - shift, *rest) for (w, *rest) in self.heap]
                    heapq.heapify(self.heap)
                while self.heap and self.heap[0][0] <= now:
                    _, _, traj, idx, primer = heapq.heappop(self.heap)
                    task = asyncio.create_task(self.send(http, traj, idx, primer))
                    self.tasks.add(task)
                    task.add_done_callback(self.tasks.discard)
                wait = min(0.05, max(0.0, (self.heap[0][0] - now) if self.heap else 0.05))
                await asyncio.sleep(wait if wait > 0 else 0.001)
            self.stop_dispatch = True
            t_window_end = time.monotonic()
            if self.tasks:
                done, pending = await asyncio.wait(self.tasks, timeout=RUN["drain_s"])
                for task in pending:
                    task.cancel()
                await asyncio.gather(*pending, return_exceptions=True)
            return t_start, t_window_end


# ------------------------------------------------------------------ scoring

def percentile(values, p):
    if not values:
        return None
    v = sorted(values)
    k = (len(v) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def gpu_count():
    if os.environ.get("GPU_COUNT"):
        return int(os.environ["GPU_COUNT"])
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], timeout=30).decode()
        return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))
    except Exception:
        return 1


OUTPUT_SLACK = 4  # tokens: a character cut off at the very end of a response may not reach the text


def output_tokens(rec):
    """Billed output tokens of a completed request (see the module docstring), or None if usage was not reported."""
    if rec.get("reported_output_tokens") is None:
        return None
    return max(0, min(rec["reported_output_tokens"], rec["max_tokens"], len(rec["text"].encode()) + OUTPUT_SLACK))


def probe_text(tok, text):
    """An output as probes compare it: special-token strings dropped (whether a server renders them does not matter).
    Probes compare text, not tokens: repetitive output (runs of tabs) re-tokenizes differently at different lengths."""
    for s in sorted((t.content for t in tok.added_tokens_decoder.values() if t.special), key=len, reverse=True):
        text = text.replace(s, "")
    return text


def leading_match(observed, reference):
    """Fraction of the reference text that the observed text reproduces from its start."""
    return len(os.path.commonprefix([observed, reference])) / len(reference) if reference else 1.0


def score(records, tok, t_start, window_s, concurrency, n_gpus, slo):
    price = REF["pricing_usd_per_million_tokens"]
    gates = REF["gates"]
    # Probes are recorded at ONE seed: a (position, request) names a prompt only under the seed that drew it.
    # `faithfulness.probes` is the set for the file's own run.seed; `faithfulness.probes_by_seed` holds sets
    # for the other seeds an entry declares (several grader seeds, several dev seeds). A run on a seed with no
    # set scores no probes and says so (probes_apply false) rather than matching texts of prompts it never sent.
    fa = REF.get("faithfulness", {})
    if RUN["seed"] == REF["run"].get("seed"):
        probe_list = fa.get("probes", [])
    else:
        probe_list = (fa.get("probes_by_seed") or {}).get(str(RUN["seed"]), [])
    probes = {(p["position"], p["request"]): p["reference_text"] for p in probe_list}

    counted = [r for r in records if not r["primer"]]
    for r in counted:
        if r["ok"]:
            r["output_tokens"] = output_tokens(r)
            if r["output_tokens"] is None:
                r["ok"], r["error"] = False, "no usage.completion_tokens in the stream"
            elif r["output_tokens"] < r["max_tokens"] - OUTPUT_SLACK:
                r["ok"], r["error"] = False, (f"ignore_eos not honored: {r['output_tokens']} of {r['max_tokens']} tokens "
                                              f"(usage {r['reported_output_tokens']}, text {len(r['text'].encode())} bytes)")
    ok = [r for r in counted if r["ok"]]
    # An abort is the server's failure unless the request could not have finished: one sent inside the last
    # `grace` seconds of the window had less than a drain to run in, and is excused. Earlier than that it had
    # a drain plus whatever was left of the window, and under any SLO worth passing that is enough.
    grace = float((REF.get("scoring") or {}).get("abort_grace_s", RUN["drain_s"]))
    cutoff = t_start + window_s - grace
    aborted = [r for r in counted if r.get("aborted")]
    excused = [r for r in aborted if r["t_send"] >= cutoff]
    for r in aborted:
        r["excused"] = r["t_send"] >= cutoff
        if not r["excused"]:
            r["error"] = (f"aborted at the drain deadline, {r['t_send'] - t_start:.0f} s into a {window_s:.0f} s "
                          f"window: counts as failed (sent more than {grace:.0f} s before the window ended)")
    failed = [r for r in counted if not r["ok"] and not r.get("aborted")] + [r for r in aborted if not r["excused"]]
    in_tok = cached = out_tok = 0
    ttfts, tps, matches = [], [], []
    for r in ok:
        n_out = r["output_tokens"]
        c = min(max(0, r["cached_tokens"]), r["input_tokens"])
        in_tok += r["input_tokens"]
        cached += c
        out_tok += n_out
        if r["t_first"] is not None:
            ttfts.append(r["t_first"] - r["t_send"])
            if n_out >= 2 and r["t_last"] > r["t_first"]:
                tps.append((n_out - 1) / (r["t_last"] - r["t_first"]))
    # Every probe the run sent is scored; a probe that failed scores 0 (it also counts against completion).
    for r in counted:
        ref = probes.get((r["position"], r["request"]))
        if ref is None or r.get("aborted"):
            continue
        r["probe_score"] = round(leading_match(probe_text(tok, r["text"]), ref) if r["ok"] else 0.0, 3)
        matches.append(r["probe_score"])
    hours = max(window_s, 1e-9) / 3600.0                     # the window: constant, not the server's to move
    last_done = max([r["t_done"] for r in ok], default=t_start) - t_start
    income = ((in_tok - cached) * price["input"] + cached * price["cached_input"] + out_tok * price["output"]) / 1e6
    finished = len(ok) + len(failed)
    completion = len(ok) / max(1, finished)
    # Below 100 finished, a 0.99 rate admits ZERO failures (98/99 = 0.9899): one transient error zeroed a run.
    # Allow one failure regardless of size, and the rate's share above that; unchanged above 200 finished.
    allowed = max(1, int((1.0 - gates["completion_rate"]["min"]) * finished))

    checks = {"completion_rate": len(ok) >= 1 and len(failed) <= allowed}
    if "ttft_s" in slo:
        v = percentile(ttfts, slo["ttft_s"]["percentile"])
        checks["slo_ttft"] = v is not None and v <= slo["ttft_s"]["max"]
    if "stream_tokens_per_s" in slo:
        v = percentile(tps, slo["stream_tokens_per_s"]["percentile"])
        checks["slo_stream_tps"] = v is not None and v >= slo["stream_tokens_per_s"]["min"]
    f_gate = gates.get("faithfulness")
    if f_gate and probes:
        passed = sum(1 for m in matches if m >= f_gate["probe_pass_match"])
        checks["faithfulness"] = (len(matches) >= f_gate["min_probes"] and
                                  passed / len(matches) >= f_gate["pass_fraction_min"])
    metrics = {
        "income_per_gpu_hour": round(income / (n_gpus * hours), 4),
        "income_usd": round(income, 6),
        "gpu_hours": round(n_gpus * hours, 5),
        "concurrency": concurrency,
        "gpus": n_gpus,
        "window_seconds": round(window_s, 1),               # what income was divided by
        "last_completion_seconds": round(last_done, 1),     # what v1 divided by; reported, never used
        "served_seconds": round(last_done, 1),
        "requests_completed": len(ok),
        "requests_failed": len(failed),
        "requests_aborted": len(aborted),
        "requests_aborted_excused": len(excused),
        "completion_rate": round(completion, 4),
        "input_tokens": in_tok,
        "cached_tokens_reported": cached,
        "output_tokens": out_tok,
        **{f"ttft_p{q}_s": round(percentile(ttfts, q), 3) if ttfts else -1 for q in (50, 90, 99)},
        **{f"stream_tps_p{q}": round(percentile(tps, q), 2) if tps else -1 for q in (10, 50, 90)},
        "probes_checked": len(matches),
        "probes_apply": bool(probe_list),                        # False: no probe set for this seed
        "probe_pass_fraction": round(sum(1 for m in matches if m >= f_gate["probe_pass_match"]) / len(matches), 3)
        if matches and f_gate else -1,
        "probe_mean_leading_match": round(sum(matches) / len(matches), 3) if matches else -1,
        "trajectories_started": len({r["position"] for r in records}),
    }
    return checks, metrics


def parameters():
    """Effective parameters: each one declared in reference.json "parameters" comes from its upper-cased environment
    variable (e.g. REQUEST_RATE), clamped to its range, else its default."""
    out = {}
    for name, spec in REF["parameters"].items():
        raw = os.environ.get(name.upper(), "")
        if raw == "" or (spec.get("default") is None and float(raw) <= 0):   # unset (0 = unset for optional ones)
            value = spec.get("default")
        else:
            value = int(float(raw)) if spec["type"] == "int" else float(raw)
        out[name] = None if value is None else max(spec["min"], min(spec["max"], value))
    return out


def main():
    from transformers import AutoTokenizer
    import urllib.request

    url = os.environ["SERVE_URL"].rstrip("/")
    result_dir = Path(os.environ["RESULT_DIR"])
    result_dir.mkdir(parents=True, exist_ok=True)
    params = parameters()
    concurrency = params["concurrency"]
    RUN["duration_s"] = params["duration_s"]
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
    tok.model_max_length = 10**9            # the code pool is tokenized in one go; silence the length warning
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
            model = json.loads(r.read())["data"][0]["id"]
    except Exception:
        model = "model"
    content = Content(tok, RUN["seed"])
    sessions = load_sessions()
    log(f"{len(sessions)} sessions, concurrency {concurrency}, {RUN['duration_s']}s + drain {RUN['drain_s']}s, "
        f"code pool {len(content.pool)} tokens")

    replayer = Replayer(url, model, content, sessions, tok, concurrency)
    t_start, t_window_end = asyncio.run(replayer.run())
    n_gpus = gpu_count()
    slo = json.loads(os.environ["SLO"]) if os.environ.get("SLO") else {}
    checks, metrics = score(replayer.records, tok, t_start, RUN["duration_s"], concurrency, n_gpus, slo)
    metrics["duration_s"] = RUN["duration_s"]
    metrics["seed"] = RUN["seed"]
    # The SLO is the customer's requirement, reported beside income -- not, by default in v2, a gate that zeroes
    # the run. SLO_GATE=1 (the v1 behaviour) makes it one again. Either way every slo_* check is computed and
    # recorded, and metrics.slo_met says whether the delivered system met all of them on this seed.
    slo_gate = os.environ.get("SLO_GATE", "0") == "1"
    metrics["slo_met"] = all(v for k, v in checks.items() if k.startswith("slo_")) if slo else None
    metrics["slo_gated"] = slo_gate
    gate = all(v for k, v in checks.items() if slo_gate or not k.startswith("slo_"))
    summary = (f"income ${metrics['income_per_gpu_hour']}/GPU-h at concurrency {concurrency}; "
               + ("" if slo else "no SLO given; ")
               + ("" if slo_gate or not slo else "SLO reported, not gated; ")
               + "; ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in checks.items())
               + f"; {metrics['requests_completed']} completed, {metrics['requests_failed']} failed"
               + (f" ({metrics['requests_aborted']} aborted at the deadline, {metrics['requests_aborted_excused']} excused)"
                  if metrics["requests_aborted"] else ""))
    (result_dir / "result.json").write_text(json.dumps({"gate": int(gate), "metrics": metrics, "summary": summary}, indent=2))
    slim = [{k: v for k, v in r.items() if k != "text"} for r in replayer.records]
    (result_dir / "details.json").write_text(json.dumps({"checks": checks, "slo": slo, "run": RUN, "records": slim}, indent=2))
    log(f"gate={int(gate)} {summary}")
    # A failed gate is a non-zero exit, so that a chain of stages (`bash run.sh && bash tests...`) stops at the failure
    # instead of running the tests against a server that is down. Acceptance reads result.json and already treats a
    # non-zero exit as gate 0; the result files above are complete before this returns.
    if not gate:
        sys.exit(2)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        rd = Path(os.environ.get("RESULT_DIR", "."))
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "result.json").write_text(json.dumps({"gate": 0, "metrics": {}, "summary": f"traffic error: {type(e).__name__}: {e}"[:500]}))
        raise
