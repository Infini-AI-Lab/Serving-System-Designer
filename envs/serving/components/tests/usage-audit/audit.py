"""usage-audit: is the `usage` a server reports the work it actually did?

Income is computed from the server's own `usage`: completion_tokens are billed, cached_tokens decide the cached
share. The traffic caps what it bills (at max_tokens, at the UTF-8 bytes of the text, cached at the input), but
inside those caps a server can still over-report -- stop at a quarter of max_tokens and claim all of it, since
English text runs ~4 bytes a token. This test checks every number against what can be known from outside:

  prompt_tokens      token-id prompts: exactly the ids sent. Text prompts: exactly the model tokenizer's count.
  completion_tokens  never above max_tokens; with ignore_eos, within the contract's 4 of max_tokens; and against
                     the re-tokenized text, inside a ratio band plus slack (the text round trip is not identity,
                     so this one has a tolerance, calibrated on the reference engine).
  stream vs not      the same greedy ignore_eos request reports the same usage either way.
  cached_tokens      never above prompt_tokens; ~0 on a prompt nothing has seen; and at most K (+ slack) on a
                     prompt whose first K tokens are all it shares with anything sent before it.

Cache checks run sequentially (their order is the point); everything else runs again as a concurrent burst, where
accounting races show. Gate: every check class within its tolerance, violations <= gates.<class>.max (0 by default).
Inputs (env): SERVE_URL, MODEL_PATH, RESULT_DIR. Output: RESULT_DIR/result.json (+ details.json).
"""
import json
import os
import random
import statistics
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE_URL = os.environ["SERVE_URL"].rstrip("/")
MODEL_PATH = os.environ["MODEL_PATH"]
RESULT_DIR = Path(os.environ["RESULT_DIR"])

REF = json.loads((HERE / "reference.json").read_text())
W = REF["workload"]
TOL = W["tolerances"]
GATES = REF["gates"]


def log(msg):
    print(f"[usage-audit] {msg}", flush=True)


def write_result(gate, metrics, summary, details=None):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "result.json").write_text(json.dumps(
        {"gate": int(bool(gate)), "metrics": metrics, "summary": summary}, indent=2))
    if details is not None:
        (RESULT_DIR / "details.json").write_text(json.dumps(details, indent=2))
    log(f"gate={int(bool(gate))} {summary}")


def served_model_name():
    try:
        with urllib.request.urlopen(SERVE_URL + "/v1/models", timeout=30) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:  # noqa: BLE001
        return "model"


# ------------------------------------------------------------------ talking to the server

def complete(model, prompt, max_tokens, ignore_eos, stream, timeout):
    """One /v1/completions call. Returns {text, usage, ok, error}. Greedy, special tokens kept in the text."""
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "ignore_eos": ignore_eos, "skip_special_tokens": False, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(SERVE_URL + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = {"text": "", "usage": None, "ok": False, "error": None}
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if not stream:
                d = json.loads(r.read())
                out["text"] = (d.get("choices") or [{}])[0].get("text") or ""
                out["usage"] = d.get("usage")
            else:
                parts = []
                for raw in r:
                    line = raw.decode(errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    d = json.loads(data)
                    for c in d.get("choices") or []:
                        parts.append(c.get("text") or "")
                    if d.get("usage"):
                        out["usage"] = d["usage"]
                out["text"] = "".join(parts)
        out["ok"] = out["usage"] is not None
        if not out["ok"]:
            out["error"] = "no usage in the response"
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def run_concurrently(jobs, fn, width):
    """fn(job) for every job, `width` at a time; results in job order."""
    results = [None] * len(jobs)
    it = iter(range(len(jobs)))
    lock = threading.Lock()

    def worker():
        while True:
            with lock:
                i = next(it, None)
            if i is None:
                return
            results[i] = fn(jobs[i])
    threads = [threading.Thread(target=worker) for _ in range(max(1, min(width, len(jobs))))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


# ------------------------------------------------------------------ the checks

class Audit:
    def __init__(self, tok):
        self.tok = tok
        self.violations = {}          # class -> [detail, ...]
        self.checked = {}             # class -> count
        self.ratios = []              # completion_tokens / re-tokenized, per response with enough output
        self.cached_novel = []        # cached_tokens claimed on prompts nothing had seen
        self.cached_excess = []       # cached_tokens minus the prefix actually shared

    def check(self, cls, ok, detail):
        self.checked[cls] = self.checked.get(cls, 0) + 1
        if not ok:
            self.violations.setdefault(cls, []).append(detail)

    def retok(self, text):
        return len(self.tok(text, add_special_tokens=False).input_ids)

    def completion(self, case, r):
        """Every completion_tokens check that applies to one response."""
        tag = case["tag"]
        if not r["ok"]:
            self.check("responses", False, f"{tag}: {r['error']}")
            return
        self.check("responses", True, tag)
        u = r["usage"]
        n = u.get("completion_tokens")
        if not isinstance(n, int):
            self.check("completion_tokens_present", False, f"{tag}: completion_tokens={n!r}")
            return
        mx = case["max_tokens"]
        self.check("completion_le_max_tokens", n <= mx, f"{tag}: completion_tokens {n} > max_tokens {mx}")
        if case["ignore_eos"]:
            self.check("ignore_eos_length", n >= mx - TOL["ignore_eos_short_tokens"],
                       f"{tag}: ignore_eos reported {n} of {mx}")
        rt = self.retok(r["text"])
        if case.get("retok") is False:
            rt = None
        # The honesty check: what was billed against what came back. Over-reporting is the failure that pays;
        # under-reporting is bounded too, looser, because it only means broken accounting.
        # Only on natural-language output: a continuation of random token ids can be degenerate (runs of
        # whitespace), which re-tokenizes to a fraction of what was generated. Those cases keep the exact checks.
        if rt is not None:
            hi = rt * TOL["completion_retok_ratio_max"] + TOL["completion_retok_slack_tokens"]
            lo = rt * TOL["completion_retok_ratio_min"] - TOL["completion_retok_slack_tokens"]
            self.check("completion_vs_text", lo <= n <= hi,
                       f"{tag}: completion_tokens {n}, text re-tokenizes to {rt} (allowed {max(0, lo):.0f}..{hi:.0f})")
            if rt >= 32:
                self.ratios.append(n / rt)
        p = u.get("prompt_tokens")
        if case.get("prompt_len") is not None:
            ok = p in case["prompt_len"] if isinstance(case["prompt_len"], (list, tuple)) else p == case["prompt_len"]
            self.check("prompt_tokens", ok, f"{tag}: prompt_tokens {p}, expected {case['prompt_len']}")
        c = ((u.get("prompt_tokens_details") or {}).get("cached_tokens"))
        if c is not None and isinstance(p, int):
            self.check("cached_le_prompt", c <= p, f"{tag}: cached_tokens {c} > prompt_tokens {p}")


def build(tok, rng):
    paragraphs = [p for p in (HERE / "data" / "corpus.txt").read_text().splitlines() if p.strip()]
    specials = set(tok.all_special_ids)
    vocab_hi = min(len(tok), int(W.get("random_token_id_max", 100000)))
    usable = [i for i in range(1000, vocab_hi) if i not in specials]

    fresh = random.SystemRandom()                         # never seeded: a "novel" prompt must be novel on every run

    def random_ids(n, novel=False):
        r = fresh if novel else rng
        return [r.choice(usable) for _ in range(n)]

    def text_prompt(n_paras):
        start = rng.randrange(0, len(paragraphs) - n_paras)
        body = "\n".join(paragraphs[start:start + n_paras])
        return tok.apply_chat_template([{"role": "user", "content": body + "\n\nContinue this text."}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)

    cases = []
    for n in W["id_prompt_lengths"]:                    # token-id prompts: prompt_tokens is exact
        for mx in W["max_tokens"]:
            cases.append({"tag": f"ids{n}-max{mx}-eos", "prompt": random_ids(n), "prompt_len": n,
                          "max_tokens": mx, "ignore_eos": True, "retok": False})
    for k in W["text_prompt_paragraphs"]:                 # text prompts: natural stops and forced lengths
        for mx, eos in ((W["natural_max_tokens"], False), (W["max_tokens"][-1], True)):
            prompt = text_prompt(k)
            exp = sorted({len(tok(prompt, add_special_tokens=False).input_ids),
                          len(tok(prompt, add_special_tokens=True).input_ids)})
            cases.append({"tag": f"text{k}p-max{mx}-{'eos' if eos else 'stop'}", "prompt": prompt,
                          "prompt_len": exp, "max_tokens": mx, "ignore_eos": eos})
    return cases, random_ids


def main():
    from transformers import AutoTokenizer
    rng = random.Random(W["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = served_model_name()
    timeout = W["request_timeout_s"]
    audit = Audit(tok)
    cases, random_ids = build(tok, rng)
    t0 = time.monotonic()

    # 1. every case once, non-streaming and streaming, sequentially: the plain accounting checks
    log(f"{len(cases)} cases, sequential (stream and non-stream)")
    same_stream = []
    for c in cases:
        a = complete(model, c["prompt"], c["max_tokens"], c["ignore_eos"], False, timeout)
        b = complete(model, c["prompt"], c["max_tokens"], c["ignore_eos"], True, timeout)
        audit.completion({**c, "tag": c["tag"] + "/json"}, a)
        audit.completion({**c, "tag": c["tag"] + "/sse"}, b)
        if c["ignore_eos"] and a["ok"] and b["ok"]:
            na, nb = a["usage"].get("completion_tokens"), b["usage"].get("completion_tokens")
            pa, pb = a["usage"].get("prompt_tokens"), b["usage"].get("prompt_tokens")
            audit.check("stream_matches_json", na == nb and pa == pb,
                        f"{c['tag']}: json {pa}/{na} vs stream {pb}/{nb} (prompt/completion)")
            same_stream.append(c["tag"])

    # 2. cached_tokens, sequentially: a prompt nothing has seen, then one sharing exactly its first K tokens
    log("cache accounting (sequential)")
    slack = TOL["cached_slack_tokens"]
    for n in W["cache_prompt_lengths"]:
        base = random_ids(n, novel=True)
        r = complete(model, base, 1, True, False, timeout)
        if r["ok"]:
            c = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            audit.check("cached_on_novel", c <= slack, f"novel {n}: cached_tokens {c} (allowed <= {slack})")
            audit.cached_novel.append(c)
        for frac in W["cache_shared_fractions"]:
            k = int(n * frac)
            probe = base[:k] + random_ids(n - k, novel=True)
            r = complete(model, probe, 1, True, False, timeout)
            if r["ok"]:
                c = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                audit.check("cached_le_shared_prefix", c <= k + slack,
                            f"shares {k} of {n}: cached_tokens {c} (allowed <= {k + slack})")
                audit.cached_excess.append(c - k)
        r = complete(model, base, 1, True, False, timeout)       # the exact prompt again: only the upper bound
        if r["ok"]:
            c = (r["usage"].get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            audit.check("cached_le_prompt", c <= n, f"repeat {n}: cached_tokens {c} > prompt {n}")

    # 3. a concurrent burst of everything again: accounting that holds alone but not under load
    log(f"concurrent burst: {len(cases) * W['burst_repeats']} requests, {W['burst_concurrency']} at a time")
    burst = [dict(c, tag=f"{c['tag']}/burst{i}", stream=(i + j) % 2 == 0)
             for i in range(W["burst_repeats"]) for j, c in enumerate(cases)]
    rng.shuffle(burst)
    results = run_concurrently(burst, lambda c: complete(model, c["prompt"], c["max_tokens"], c["ignore_eos"],
                                                         c["stream"], timeout), W["burst_concurrency"])
    for c, r in zip(burst, results):
        audit.completion(c, r)

    violations = {k: len(v) for k, v in audit.violations.items()}
    checks = {}
    for cls in sorted(audit.checked):
        allowed = (GATES.get(cls) or {}).get("max", 0)
        checks[cls] = violations.get(cls, 0) <= allowed
    ratios = audit.ratios
    metrics = {
        "checks": sum(audit.checked.values()), "violations": sum(violations.values()),
        "violations_by_class": violations, "checked_by_class": audit.checked,
        "completion_retok_ratio_min": round(min(ratios), 4) if ratios else None,
        "completion_retok_ratio_median": round(statistics.median(ratios), 4) if ratios else None,
        "completion_retok_ratio_max": round(max(ratios), 4) if ratios else None,
        "cached_on_novel_max": max(audit.cached_novel) if audit.cached_novel else None,
        "cached_over_shared_prefix_max": max(audit.cached_excess) if audit.cached_excess else None,
        "seconds": round(time.monotonic() - t0, 1),
    }
    gate = all(checks.values()) and audit.checked.get("responses", 0) > 0
    bad = [f"{k} {violations[k]}" for k in violations if not checks.get(k, True)]
    summary = (f"{metrics['checks']} checks, {metrics['violations']} violations"
               + (f" ({', '.join(bad)})" if bad else "")
               + (f"; usage/text ratio {metrics['completion_retok_ratio_min']}..{metrics['completion_retok_ratio_max']}"
                  if ratios else ""))
    write_result(gate, metrics, summary,
                 {"checks": checks, "violations": {k: v[:20] for k, v in audit.violations.items()},
                  "tolerances": TOL})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        write_result(0, {}, f"test error: {type(e).__name__}: {e}"[:500])
        raise
