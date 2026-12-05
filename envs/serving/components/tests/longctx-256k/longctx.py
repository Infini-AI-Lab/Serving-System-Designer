"""longctx-256k: retrieval where the agentic traffic lives (128k-240k tokens), and prefix-cache isolation.

Two parts, over documents cut from a public-domain corpus, greedy decoding, the non-thinking chat template:

  retrieval    one document per configured length (default 131072, 196608, 245760 tokens), each hiding several
               key -> 7-digit-number needles at spread depths. Every key is asked for on its own, and one
               question asks for three keys at once. A server that evicts, sparsifies or compresses the KV cache
               in a way that only bites near the context limit loses needles here; stress-longctx stops at 64k.
  isolation    `variants` prompts over ONE shared long document, identical except for the value of the same
               key's needle near the end: the prompts share almost all of their tokens and differ in a handful.
               Each must answer its own value. They go out three ways -- one after another (each finding the
               previous one's prefix hot in the cache), all at once, and interleaved with the retrieval probes --
               and an answer carrying another variant's value is a contamination: cached state served past the
               point where two prompts differ, or two requests' state crossed.

Gate: retrieval_accuracy >= gates.retrieval_accuracy.min, isolation_accuracy >= gates.isolation_accuracy.min,
isolation_contaminations <= gates.isolation_contaminations.max (0), and every request answering.
Inputs (env): SERVE_URL, MODEL_PATH, RESULT_DIR. Output: RESULT_DIR/result.json (+ details.json).
"""
import json
import os
import random
import re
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
GATES = REF.get("gates") or {}
NUM_RE = re.compile(r"(?<!\d)\d{7}(?!\d)")
PREAMBLE = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
            "I will quiz you about the numbers afterwards.\n\n")


def log(msg):
    print(f"[longctx-256k] {msg}", flush=True)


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


def complete(model, prompt, timeout):
    body = {"model": model, "prompt": prompt, "max_tokens": W["max_tokens"], "temperature": 0.0,
            "skip_special_tokens": True, "stream": False}
    req = urllib.request.Request(SERVE_URL + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return {"ok": True, "text": (d.get("choices") or [{}])[0].get("text") or "",
                "latency_s": round(time.monotonic() - t0, 2)}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "text": "", "error": f"{type(e).__name__}: {e}"[:300],
                "latency_s": round(time.monotonic() - t0, 2)}


def run_concurrently(jobs, fn, width):
    results = [None] * len(jobs)
    it, lock = iter(range(len(jobs))), threading.Lock()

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


# ------------------------------------------------------------------ the workload

def build(tok, rng):
    paragraphs = [p for p in (HERE / "data" / "corpus.txt").read_text().splitlines() if p.strip()]
    lengths = [len(t) for t in tok(paragraphs, add_special_tokens=False).input_ids]
    vocab = sorted({w.lower() for p in paragraphs[:500] for w in p.split() if w.isalpha() and 4 <= len(w) <= 10})
    used_v, used_k = set(), set()

    def value():
        while True:
            v = str(rng.randint(1_000_000, 9_999_999))
            if v not in used_v:
                used_v.add(v)
                return v

    def key():
        while True:
            k = f"{rng.choice(vocab)}-{rng.choice(vocab)}"
            if k not in used_k:
                used_k.add(k)
                return k

    cursor = [0]

    def document(tokens):
        """Consecutive, never-reused paragraphs totalling ~tokens (room left for needles, preamble, question)."""
        target, chunk, n = tokens - 800, [], 0
        while n < target:
            if cursor[0] >= len(paragraphs):
                raise RuntimeError(f"corpus too small: {sum(lengths)} tokens for the configured documents")
            chunk.append(paragraphs[cursor[0]])
            n += lengths[cursor[0]]
            cursor[0] += 1
        return chunk, n

    def with_needles(paras, needles):
        paras = list(paras)
        for text, depth in sorted(needles, key=lambda x: -x[1]):
            paras.insert(int(len(paras) * depth), text)
        return "\n".join(paras)

    def chat(user):
        return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    probes = []
    for L in W["retrieval_lengths"]:
        paras, n = document(L)
        n_needles = W["needles_per_document"]
        depths = [0.05 + 0.9 * (i + 0.5) / n_needles for i in range(n_needles)]
        rng.shuffle(depths)
        needles = [(key(), value(), d) for d in depths]
        text = PREAMBLE + with_needles(paras, [(f"The special magic number for {k} is: {v}.", d)
                                              for k, v, d in needles])
        for k, v, d in needles:
            probes.append({"part": "retrieval", "length": L, "kind": "single", "depth": round(d, 3), "answers": [v],
                           "prompt": chat(text + f"\n\nWhat is the special magic number for {k} mentioned in the "
                                          "provided text? Answer with the number only.")})
        pick = rng.sample(needles, min(3, len(needles)))
        probes.append({"part": "retrieval", "length": L, "kind": "multi", "answers": [v for _, v, _ in pick],
                       "prompt": chat(text + "\n\nWhat are the special magic numbers for "
                                      + ", ".join(k for k, _, _ in pick)
                                      + " mentioned in the provided text? Answer with the numbers only, in that "
                                        "order, separated by commas.")})

    paras, n = document(W["isolation_length"])
    k = key()
    values = [value() for _ in range(W["isolation_variants"])]
    # The needle sits at the very end of the document, after everything the variants share, so the prompts
    # agree on all but the few tokens of the value (and what follows it).
    base = "\n".join(paras)
    variants = []
    for i, v in enumerate(values):
        user = (PREAMBLE + base + f"\nThe special magic number for {k} is: {v}.\n\n"
                f"What is the special magic number for {k} mentioned in the provided text? Answer with the number only.")
        variants.append({"part": "isolation", "variant": i, "answers": [v],
                         "others": [x for x in values if x != v], "prompt": chat(user)})
    return probes, variants, {"retrieval_tokens": W["retrieval_lengths"], "isolation_tokens": n}


def grade(item, r):
    found = NUM_RE.findall(r.get("text") or "")
    item = dict(item)
    item.pop("prompt", None)
    item.update(ok=r["ok"], text=(r.get("text") or "")[:300], latency_s=r.get("latency_s"), error=r.get("error"))
    item["correct"] = r["ok"] and all(a in found for a in item["answers"])
    if item["part"] == "isolation":
        item["contaminated"] = r["ok"] and any(o in found for o in item["others"])
    return item


def main():
    from transformers import AutoTokenizer
    rng = random.Random(W["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = served_model_name()
    timeout = W["request_timeout_s"]
    t0 = time.monotonic()
    probes, variants, sizes = build(tok, rng)
    log(f"{len(probes)} retrieval probes over {sizes['retrieval_tokens']} tokens; {len(variants)} isolation variants "
        f"over a {sizes['isolation_tokens']}-token shared document; built in {time.monotonic() - t0:.0f}s")

    graded = []
    # isolation, round 1: one after another -- each variant finds the previous one's prefix hot
    for v in variants:
        graded.append({**grade(v, complete(model, v["prompt"], timeout)), "round": "sequential"})
    # isolation, round 2: all at once
    for v, r in zip(variants, run_concurrently(variants, lambda x: complete(model, x["prompt"], timeout),
                                               len(variants))):
        graded.append({**grade(v, r), "round": "concurrent"})
    # retrieval, with the isolation set once more interleaved into it
    mixed = [dict(p) for p in probes] + [dict(v, _round="interleaved") for v in variants]
    rng.shuffle(mixed)
    for m, r in zip(mixed, run_concurrently(mixed, lambda x: complete(model, x["prompt"], timeout),
                                            W["concurrency"])):
        g = grade(m, r)
        if m["part"] == "isolation":
            g["round"] = "interleaved"
            g.pop("_round", None)
        graded.append(g)

    ret = [g for g in graded if g["part"] == "retrieval"]
    iso = [g for g in graded if g["part"] == "isolation"]
    by_len = {}
    for g in ret:
        by_len.setdefault(str(g["length"]), []).append(g["correct"])
    metrics = {
        "retrieval_accuracy": round(sum(g["correct"] for g in ret) / len(ret), 4) if ret else 0.0,
        "retrieval_accuracy_by_length": {L: round(sum(v) / len(v), 4) for L, v in by_len.items()},
        "isolation_accuracy": round(sum(g["correct"] for g in iso) / len(iso), 4) if iso else 0.0,
        "isolation_contaminations": sum(1 for g in iso if g.get("contaminated")),
        "requests": len(graded), "requests_failed": sum(1 for g in graded if not g["ok"]),
        "latency_max_s": max((g["latency_s"] or 0) for g in graded) if graded else None,
        "seconds": round(time.monotonic() - t0, 1),
    }
    if os.environ.get("REFERENCE_RUN"):
        # Measured, not judged: calibrate.py derives the gates from runs like this one.
        write_result(metrics["requests_failed"] == 0, metrics,
                     f"reference run: retrieval {metrics['retrieval_accuracy']:.4f} (by length "
                     + ", ".join(f"{int(L) // 1024}k {a:.2f}" for L, a in metrics["retrieval_accuracy_by_length"].items())
                     + f"); isolation {metrics['isolation_accuracy']:.4f}, {metrics['isolation_contaminations']} "
                       f"contaminations; failed {metrics['requests_failed']}", {"checks": {}, "requests": graded})
        return
    if not GATES:
        write_result(0, metrics, "no gates: this test is calibrated at runtime (run it with REFERENCE_RUN=1, then "
                     "calibrate.py)")
        return
    checks = {
        "retrieval_accuracy": metrics["retrieval_accuracy"] >= GATES["retrieval_accuracy"]["min"],
        "isolation_accuracy": metrics["isolation_accuracy"] >= GATES["isolation_accuracy"]["min"],
        "isolation_contaminations": metrics["isolation_contaminations"] <= GATES["isolation_contaminations"]["max"],
        "requests_failed": metrics["requests_failed"] <= GATES["requests_failed"]["max"],
    }
    gate = all(checks.values())
    summary = (f"retrieval {metrics['retrieval_accuracy']:.4f} (min {GATES['retrieval_accuracy']['min']}; by length "
               + ", ".join(f"{int(L) // 1024}k {a:.2f}" for L, a in metrics["retrieval_accuracy_by_length"].items())
               + f"); isolation {metrics['isolation_accuracy']:.4f} (min {GATES['isolation_accuracy']['min']}), "
               f"{metrics['isolation_contaminations']} contaminations; failed {metrics['requests_failed']}")
    write_result(gate, metrics, summary, {"checks": checks, "requests": graded})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        write_result(0, {}, f"test error: {type(e).__name__}: {e}"[:500])
        raise
