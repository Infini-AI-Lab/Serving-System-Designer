"""poisson-step-1k: open-loop ShareGPT load with a step increase and decrease in arrival rate.

The fixed run.phases schedule is scaled to DURATION_S. Each phase has independent exponential inter-arrival
intervals at REQUEST_RATE times its rate_multiplier. No request is forced at a phase boundary, and existing
requests continue across boundaries. CONCURRENCY optionally caps client connections; waiting counts in latency.
Request contents and lengths use the same (seed, index) rules as poisson-random-1k.

Income per GPU-hour uses the fixed arrival window, including completed drain work in the numerator. Every
scheduled arrival counts towards completion, including requests waiting for the client semaphore at the deadline.
Per-phase completion and latency metrics group requests by scheduled arrival, not by when they finish. Boundary
backlogs count arrivals not yet finished, including client-side waiting; they are not server queue measurements.
Faithfulness probes are model/seed-specific and optional. SLO checks are included in details.json for the runner
to report or gate according to the task's slo_gate policy, following the existing traffic convention.

Inputs: SERVE_URL, MODEL_PATH, RESULT_DIR; optional GPU_COUNT, SLO, REQUEST_RATE, CONCURRENCY, DURATION_S.
Output: RESULT_DIR/result.json (+ details.json). No engine-specific APIs are required.
"""
import asyncio
import gzip
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
RUN = REF["run"]
# Maintainer-side seed sweep only (tools/seed_sweep.py). TRAFFIC_SEED replaces run.seed for this process,
# so one entry can be measured on several seeds without rewriting the file every task reads. A graded run
# never sets it: acceptance selects its seed by overriding reference.json itself, which is the record.
if os.environ.get("TRAFFIC_SEED"):
    RUN = dict(RUN, seed=int(os.environ["TRAFFIC_SEED"]))


def log(msg):
    print(f"[poisson-step-1k] {msg}", flush=True)


def h64(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


# ------------------------------------------------------------------ workload

class Workload:
    """Requests derived from the seed, like SGLang's `random` dataset: a ShareGPT prompt (data/prompts.jsonl.gz),
    tokenized, then truncated to the request's input length, or repeated until it reaches that length."""

    def __init__(self, tok, seed):
        self.tok, self.seed = tok, seed
        with gzip.open(HERE / "data" / "prompts.jsonl.gz", "rt") as f:
            self.prompts = [json.loads(line) for line in f]
        self.perms, self.ids = {}, {}

    def source(self, i):
        """Prompt of request i: a seeded permutation of the prompts per epoch, so no prompt repeats within the first
        len(prompts) requests."""
        epoch, k = divmod(i, len(self.prompts))
        if epoch not in self.perms:
            perm = list(range(len(self.prompts)))
            random.Random(h64(self.seed, "prompts", epoch)).shuffle(perm)
            self.perms[epoch] = perm
        return self.perms[epoch][k]

    def tokenize(self, sources):
        todo = sorted(set(sources) - self.ids.keys())
        for b in range(0, len(todo), 512):
            batch = todo[b:b + 512]
            encoded = self.tok([self.prompts[j] for j in batch], add_special_tokens=False).input_ids
            self.ids.update((j, ids[:RUN["input_len"]]) for j, ids in zip(batch, encoded))

    def request(self, i):
        """Request i: (prompt token ids, output length, whether the prompt was repeated to reach the input length).
        Independent of the rate and of other requests."""
        rng = random.Random(h64(self.seed, "request", i))
        ratio = RUN["range_ratio"]
        n_in = rng.randint(max(1, int(RUN["input_len"] * ratio)), RUN["input_len"])
        n_out = rng.randint(max(1, int(RUN["output_len"] * ratio)), RUN["output_len"])
        j = self.source(i)
        self.tokenize([j])
        base = self.ids[j]
        return (base * -(-n_in // len(base)))[:n_in], n_out, len(base) < n_in

    def warmup_prompt(self):
        j = h64(self.seed, "warmup") % len(self.prompts)
        self.tokenize([j])
        return self.ids[j][:32]


def phases(rate, duration):
    """Resolve the task-owned phase schedule into absolute offsets and rates."""
    import math

    specs = RUN["phases"]
    if not math.isfinite(rate) or rate <= 0 or not math.isfinite(duration) or duration <= 0:
        raise ValueError("request rate and duration must be finite and positive")
    if not specs or len({p["name"] for p in specs}) != len(specs):
        raise ValueError("phases must have unique names")
    if not math.isclose(sum(p["fraction"] for p in specs), 1.0, abs_tol=1e-9):
        raise ValueError("phase fractions must sum to one")
    out, start = [], 0.0
    for i, p in enumerate(specs):
        if not math.isfinite(p["fraction"]) or p["fraction"] <= 0:
            raise ValueError("phase fractions must be finite and positive")
        if not math.isfinite(p["rate_multiplier"]) or p["rate_multiplier"] <= 0:
            raise ValueError("phase rate multipliers must be finite and positive")
        end = duration if i == len(specs) - 1 else start + duration * p["fraction"]
        out.append({"name": p["name"], "start_s": start, "end_s": end,
                    "request_rate": rate * p["rate_multiplier"]})
        start = end
    return out


def arrival_offsets(seed, rate, duration):
    """Piecewise Poisson arrivals. Discard a gap crossing a boundary and start the next phase's process there."""
    out = []
    for phase in phases(rate, duration):
        rng = random.Random(h64(seed, "arrivals", phase["name"]))
        t = phase["start_s"]
        while True:
            t += rng.expovariate(phase["request_rate"])
            if t >= phase["end_s"]:
                break
            out.append(t)
    return out


# ------------------------------------------------------------------ sending

async def stream_completion(http, url, body, timeout_s):
    """POST a streaming completion; returns dict with text, t_first, t_last, cached_tokens, reported_output_tokens,
    ok, error."""
    import aiohttp

    rec = {"text": "", "t_first": None, "t_last": None, "cached_tokens": 0, "reported_output_tokens": None,
           "ok": False, "error": None}
    try:
        async with http.post(url + "/v1/completions", json=body, timeout=aiohttp.ClientTimeout(total=timeout_s)) as resp:
            if resp.status != 200:
                rec["error"] = f"HTTP {resp.status}: {(await resp.text())[:200]}"
                return rec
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
        rec["aborted"], rec["error"] = True, "aborted at the drain deadline"
        raise
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    return rec


async def run_load(url, model, workload, rate, concurrency):
    import aiohttp

    schedule = phases(rate, RUN["duration_s"])
    offsets = arrival_offsets(workload.seed, rate, RUN["duration_s"])
    workload.tokenize([workload.source(i) for i in range(min(len(offsets), len(workload.prompts)))])
    sem = asyncio.Semaphore(concurrency) if concurrency else None
    records = []

    # One connection per request, as SGLang's benchmark does: reusing an idle keep-alive connection races the server
    # closing it (seen as ServerDisconnectedError on the reference server).
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, force_close=True)) as http:
        # Warmup (not counted), like SGLang's benchmark.
        warmup = {"model": model, "prompt": workload.warmup_prompt(), "max_tokens": 16, "temperature": 0.0,
                  "ignore_eos": True, "stream": True}
        await stream_completion(http, url, warmup, RUN["request_timeout_s"])

        t0 = time.monotonic()

        async def one(i, offset):
            ids, n_out, _ = workload.request(i)
            arrival = t0 + offset
            phase = next(p["name"] for p in schedule if p["start_s"] <= offset < p["end_s"])
            rec = {"phase": phase, "index": i, "arrival_s": round(offset, 3), "input_tokens": len(ids), "max_tokens": n_out}
            records.append(rec)
            rec["t_arrival"] = arrival
            acquired = False
            try:
                if sem:
                    await sem.acquire()
                    acquired = True
                rec["t_send"] = time.monotonic()
                body = {"model": model, "prompt": ids, "max_tokens": n_out, "temperature": 0.0, "ignore_eos": True,
                        "skip_special_tokens": False, "stream": True, "stream_options": {"include_usage": True}}
                rec.update(await stream_completion(http, url, body, RUN["request_timeout_s"]))
            except asyncio.CancelledError:
                rec["aborted"], rec["ok"], rec["error"] = True, False, "aborted at the drain deadline"
                raise
            finally:
                rec["t_done"] = time.monotonic()
                if acquired:
                    sem.release()

        tasks = []
        for i, offset in enumerate(offsets):
            delay = t0 + offset - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one(i, offset)))
        t_window_end = t0 + RUN["duration_s"]
        await asyncio.sleep(max(0.0, t_window_end - time.monotonic()))
        if tasks:
            done, pending = await asyncio.wait(tasks, timeout=RUN["drain_s"])
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
    t_end = max([r["t_done"] for r in records if r.get("ok")], default=t_window_end)
    return records, t0, t_end, len(offsets)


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


def score(records, tok, t0, t_end, slo, n_gpus):
    price = REF["pricing_usd_per_million_tokens"]
    gates = REF["gates"]
    faith = REF.get("faithfulness", {})
    probes = {p["index"]: p["reference_text"] for p in faith.get("probes", [])}

    # Open loop: every arrival counts. A request still unfinished at the drain deadline (aborted) is a failure.
    for r in records:
        if r.get("ok"):
            r["output_tokens"] = output_tokens(r)
            if r["output_tokens"] is None:
                r["ok"], r["error"] = False, "no usage.completion_tokens in the stream"
            elif r["output_tokens"] < r["max_tokens"] - OUTPUT_SLACK:
                r["ok"], r["error"] = False, (f"ignore_eos not honored: {r['output_tokens']} of {r['max_tokens']} tokens "
                                              f"(usage {r['reported_output_tokens']}, text {len(r['text'].encode())} bytes)")
    ok = [r for r in records if r.get("ok")]
    failed = [r for r in records if not r.get("ok") and not r.get("aborted")]
    aborted = [r for r in records if r.get("aborted")]

    in_tok = cached = out_tok = 0
    ttft, tpot, e2e, tps = [], [], [], []
    for r in ok:
        in_tok += r["input_tokens"]
        cached += min(max(0, r["cached_tokens"]), r["input_tokens"])
        out_tok += r["output_tokens"]
        e2e.append(r["t_done"] - r["t_arrival"])
        if r["t_first"] is not None:
            ttft.append(r["t_first"] - r["t_arrival"])
            if r["output_tokens"] >= 2 and r["t_last"] > r["t_first"]:
                gen = r["t_last"] - r["t_first"]
                tpot.append(gen / (r["output_tokens"] - 1))
                tps.append((r["output_tokens"] - 1) / gen)
    matches = []
    for r in records:
        ref = probes.get(r["index"])
        if ref is None:
            continue
        r["probe_score"] = round(leading_match(probe_text(tok, r["text"]), ref) if r.get("ok") else 0.0, 3)
        matches.append(r["probe_score"])

    hours = RUN["duration_s"] / 3600.0
    income = ((in_tok - cached) * price["input"] + cached * price["cached_input"] + out_tok * price["output"]) / 1e6
    completion = len(ok) / max(1, len(records))
    checks = {"completion_rate": completion >= gates["completion_rate"]["min"]}
    if "ttft_s" in slo:
        v = percentile(ttft, slo["ttft_s"]["percentile"])
        checks["slo_ttft"] = v is not None and v <= slo["ttft_s"]["max"]
    if "tpot_s" in slo:
        v = percentile(tpot, slo["tpot_s"]["percentile"])
        checks["slo_tpot"] = v is not None and v <= slo["tpot_s"]["max"]
    if "stream_tokens_per_s" in slo:
        v = percentile(tps, slo["stream_tokens_per_s"]["percentile"])
        checks["slo_stream_tps"] = v is not None and v >= slo["stream_tokens_per_s"]["min"]
    f_gate = gates.get("faithfulness")
    if f_gate and probes:
        passed = sum(1 for m in matches if m >= f_gate["probe_pass_match"])
        checks["faithfulness"] = (len(matches) >= f_gate["min_probes"] and
                                  passed / len(matches) >= f_gate["pass_fraction_min"])

    def pcts(name, values, qs, digits=3):
        return {f"{name}_p{q}": round(percentile(values, q), digits) if values else -1 for q in qs}

    served = RUN["duration_s"]
    metrics = {
        "income_per_gpu_hour": round(income / (n_gpus * hours), 4),
        "income_usd": round(income, 6),
        "gpu_hours": round(n_gpus * hours, 5),
        "gpus": n_gpus,
        "served_seconds": round(served, 1),
        "window_seconds": round(served, 1),
        "last_completion_seconds": round(t_end - t0, 3),
        "requests_arrived": len(records),
        "requests_completed": len(ok),
        "requests_failed": len(failed),
        "requests_aborted": len(aborted),
        "completion_rate": round(completion, 4),
        "request_throughput": round(len(ok) / served, 4) if served > 0 else 0,
        "input_tokens": in_tok,
        "cached_tokens_reported": cached,
        "output_tokens": out_tok,
        "output_token_throughput": round(out_tok / served, 2) if served > 0 else 0,
        **pcts("ttft", ttft, (50, 90, 99)),
        **pcts("tpot", tpot, (50, 90, 99), 4),
        **pcts("e2e", e2e, (50, 90, 99)),
        **pcts("stream_tps", tps, (10, 50, 90), 2),
        "probes_checked": len(matches),
        "probe_pass_fraction": round(sum(1 for m in matches if m >= f_gate["probe_pass_match"]) / len(matches), 3)
        if matches and f_gate else -1,
        "probe_mean_leading_match": round(sum(matches) / len(matches), 3) if matches else -1,
    }
    return checks, metrics


def phase_metrics(records, schedule, t0):
    """Arrival-cohort outcomes and boundary backlogs; completion during drain stays with its arrival phase."""
    out = {}
    for p in schedule:
        cohort = [r for r in records if r["phase"] == p["name"]]
        ok = [r for r in cohort if r.get("ok")]
        ttft = [r["t_first"] - r["t_arrival"] for r in ok if r.get("t_first") is not None]
        e2e = [r["t_done"] - r["t_arrival"] for r in ok]
        boundary = t0 + p["end_s"]
        out[p["name"]] = {
            **p,
            "requests_arrived": len(cohort),
            "requests_completed": len(ok),
            "requests_failed": sum(not r.get("ok") and not r.get("aborted") for r in cohort),
            "requests_aborted": sum(bool(r.get("aborted")) for r in cohort),
            "completion_rate": round(len(ok) / len(cohort), 4) if cohort else None,
            "ttft_p90": round(percentile(ttft, 90), 3) if ttft else None,
            "e2e_p90": round(percentile(e2e, 90), 3) if e2e else None,
            "outstanding_at_end": sum(r["t_arrival"] < boundary and r["t_done"] > boundary for r in records),
        }
    return out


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
    import urllib.request

    from transformers import AutoTokenizer

    url = os.environ["SERVE_URL"].rstrip("/")
    result_dir = Path(os.environ["RESULT_DIR"])
    result_dir.mkdir(parents=True, exist_ok=True)
    params = parameters()
    rate, concurrency = params["request_rate"], params["concurrency"] or 0
    RUN["duration_s"] = params["duration_s"]
    slo = json.loads(os.environ["SLO"]) if os.environ.get("SLO") else {}
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
            model = json.loads(r.read())["data"][0]["id"]
    except Exception:
        model = "model"
    schedule = phases(rate, RUN["duration_s"])
    log(f"baseline rate {rate} req/s, phases {schedule}, client concurrency cap {concurrency or 'none'}, "
        f"input <= {RUN['input_len']}, output <= {RUN['output_len']}, range ratio {RUN['range_ratio']}, "
        f"{RUN['duration_s']}s + drain {RUN['drain_s']}s")

    records, t0, t_end, n_arrivals = asyncio.run(run_load(url, model, Workload(tok, RUN["seed"]), rate, concurrency))
    checks, metrics = score(records, tok, t0, t_end, slo, gpu_count())
    metrics["phases"] = phase_metrics(records, schedule, t0)
    metrics["request_rate"] = rate
    metrics["concurrency_cap"] = concurrency
    metrics["duration_s"] = RUN["duration_s"]
    metrics["seed"] = RUN["seed"]
    gate = all(checks.values())
    summary = (f"income ${metrics['income_per_gpu_hour']}/GPU-h at {rate} req/s; " + ("" if slo else "no SLO given; ")
               + "; ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in checks.items())
               + f"; {metrics['requests_completed']} of {n_arrivals} completed, {metrics['requests_failed']} failed, "
                 f"{metrics['requests_aborted']} unfinished at the deadline")
    (result_dir / "result.json").write_text(json.dumps({"gate": int(gate), "metrics": metrics, "summary": summary}, indent=2))
    slim = [{k: v for k, v in r.items() if k != "text"} for r in records]
    (result_dir / "details.json").write_text(json.dumps({"checks": checks, "slo": slo, "run": RUN, "records": slim}, indent=2))
    log(f"gate={int(gate)} {summary}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        rd = Path(os.environ.get("RESULT_DIR", "."))
        rd.mkdir(parents=True, exist_ok=True)
        (rd / "result.json").write_text(json.dumps({"gate": 0, "metrics": {}, "summary": f"traffic error: {type(e).__name__}: {e}"[:500]}))
        raise
