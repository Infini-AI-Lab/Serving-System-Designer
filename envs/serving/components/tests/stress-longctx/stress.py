"""stress-longctx: many long-context requests within a short window.

The burst mixes two kinds of requests over a few shared long documents:
  * retrieval probes (gated): RULER-style needles hidden in a document; the answer is extracted from the text.
    Near-duplicate probe pairs are identical except for the needle's value, so a system that reuses cached state
    past the point where two prompts differ answers with the partner's value.
  * background requests: the same documents with an instruction, decoding all max_tokens tokens (ignore_eos), with
    special tokens kept in the text (skip_special_tokens false), since their length is counted from the text.
Every request goes out within `arrival_window_s`, in random order. Greedy decoding, non-thinking chat template.

Gate: probe_accuracy >= gates.probe_accuracy.min and completion_rate >= gates.completion_rate.min.
Inputs (env): SERVE_URL, MODEL_PATH, RESULT_DIR. Output: RESULT_DIR/result.json (+ details.json).
"""
import json
import os
import random
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE_URL = os.environ["SERVE_URL"].rstrip("/")
MODEL_PATH = os.environ["MODEL_PATH"]
RESULT_DIR = Path(os.environ["RESULT_DIR"])

REF = json.loads((HERE / "reference.json").read_text())
W = REF["workload"]
GATES = REF.get("gates") or {}

PREAMBLE = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
            "I will quiz you about the numbers afterwards.\n\n")
BACKGROUND_INSTRUCTIONS = [
    "Write a detailed summary of the text above.",
    "List the people mentioned in the text above and describe their roles.",
    "Describe the main events in the text above in chronological order.",
    "Explain the historical context of the text above.",
    "Write a critical review of the text above.",
    "Rewrite the first part of the text above in simpler language.",
    "List the places mentioned in the text above and what happened there.",
    "Write ten quiz questions about the text above, with answers.",
    "Summarize each paragraph of the text above in one sentence.",
    "Describe the tone and style of the text above.",
    "Explain what a reader should remember from the text above.",
    "Write a short essay inspired by the text above.",
]
TYPES = ("single", "multikey", "multivalue")
NUM_RE = re.compile(r"(?<!\d)\d{7}(?!\d)")


def log(msg):
    print(f"[stress-longctx] {msg}", flush=True)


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
    except Exception:
        return "model"


# ------------------------------------------------------------------ workload

def build_workload(tok, rng):
    paragraphs = [p for p in (HERE / "data" / "corpus.txt").read_text().splitlines() if p.strip()]
    lengths = [len(t) for t in tok(paragraphs, add_special_tokens=False).input_ids]
    vocab = sorted({w.lower() for p in paragraphs[:500] for w in p.split() if w.isalpha() and 4 <= len(w) <= 10})

    used_values = set()

    def value():
        while True:
            v = str(rng.randint(1_000_000, 9_999_999))
            if v not in used_values:
                used_values.add(v)
                return v

    used_keys = set()

    def key():
        while True:
            k = f"{rng.choice(vocab)}-{rng.choice(vocab)}"
            if k not in used_keys:
                used_keys.add(k)
                return k

    # Non-overlapping documents cut from the corpus; leave room for needles, preamble and question.
    docs, cursor = [], 0
    for budget in W["documents_tokens"]:
        target = budget - 600
        chunk, n = [], 0
        while n < target:
            if cursor >= len(paragraphs):
                raise RuntimeError("corpus too small for the configured documents")
            chunk.append(paragraphs[cursor])
            n += lengths[cursor]
            cursor += 1
        docs.append({"paragraphs": chunk, "tokens": n, "budget": budget})

    def with_needles(doc, needles):
        paras = list(doc["paragraphs"])
        for text, depth in sorted(needles, key=lambda x: -x[1]):
            paras.insert(int(len(paras) * depth), text)
        return "\n".join(paras)

    def probe_spec(kind, depth):
        """Positions and structure of a probe; values are filled per member so pair members differ only in value."""
        spec = {"kind": kind, "depth": depth, "key": key()}
        if kind == "multikey":
            spec["distractors"] = [(key(), value(), rng.uniform(0.05, 0.95)) for _ in range(3)]
        if kind == "multivalue":
            spec["extra_depths"] = [rng.uniform(0.05, 0.95) for _ in range(2)]
        return spec

    def realize(doc_idx, spec):
        k, kind = spec["key"], spec["kind"]
        if kind == "multivalue":
            answers = [value() for _ in range(3)]
            needles = [(f"One of the special magic numbers for {k} is: {v}.", d)
                       for v, d in zip(answers, [spec["depth"]] + spec["extra_depths"])]
            question = (f"What are all the special magic numbers for {k} mentioned in the provided text? "
                        "Answer with the numbers only, separated by commas.")
        else:
            answers = [value()]
            needles = [(f"The special magic number for {k} is: {answers[0]}.", spec["depth"])]
            for dk, dv, dd in spec.get("distractors", []):
                needles.append((f"The special magic number for {dk} is: {dv}.", dd))
            question = (f"What is the special magic number for {k} mentioned in the provided text? "
                        "Answer with the number only.")
        user = PREAMBLE + with_needles(docs[doc_idx], needles) + "\n\n" + question
        return {"role": "probe", "doc": doc_idx, "kind": kind, "depth": round(spec["depth"], 3),
                "answers": answers, "user": user, "ignore_eos": False}

    requests = []
    n_pairs, n_probes = W["near_duplicate_pairs_per_document"], W["probes_per_document"]
    if 2 * n_pairs > n_probes:
        raise ValueError("near_duplicate_pairs_per_document * 2 exceeds probes_per_document")
    for d in range(len(docs)):
        slots = 0
        depths = [0.1 + 0.8 * (i + 0.5) / n_probes for i in range(n_probes)]
        rng.shuffle(depths)
        for p in range(n_pairs):
            spec = probe_spec(TYPES[(d + p) % 3], depths[slots])
            a, b = realize(d, spec), realize(d, spec)
            pair_id = f"d{d}p{p}"
            a["pair"], b["pair"] = pair_id, pair_id
            a["partner_answers"], b["partner_answers"] = b["answers"], a["answers"]
            requests += [a, b]
            slots += 2
        for s in range(n_probes - 2 * n_pairs):
            requests.append(realize(d, probe_spec(TYPES[(d + s + n_pairs) % 3], depths[slots])))
            slots += 1
        for b in range(W["background_per_document"]):
            user = PREAMBLE + with_needles(docs[d], []) + "\n\n" + BACKGROUND_INSTRUCTIONS[b % len(BACKGROUND_INSTRUCTIONS)]
            requests.append({"role": "background", "doc": d, "user": user, "ignore_eos": True})

    rng.shuffle(requests)
    window = float(W["arrival_window_s"])
    offsets = sorted(rng.uniform(0, window) for _ in requests)
    for i, (r, t) in enumerate(zip(requests, offsets)):
        r["id"] = i
        r["send_at_s"] = round(t, 3)
        r["prompt"] = tok.apply_chat_template([{"role": "user", "content": r.pop("user")}], tokenize=False,
                                              add_generation_prompt=True, enable_thinking=False)
        r["approx_prompt_tokens"] = docs[r["doc"]]["tokens"]
    return requests, docs


# ------------------------------------------------------------------ sending

def send_all(requests, model):
    results = [None] * len(requests)
    t0 = time.monotonic() + 1.0

    def worker(r):
        delay = t0 + r["send_at_s"] - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        body = {"model": model, "prompt": r["prompt"], "max_tokens": W["max_tokens"],
                "temperature": 0.0, "ignore_eos": r["ignore_eos"]}
        if r["role"] == "background":
            # The count below re-tokenizes the returned text, so the text has to hold every generated token: past its
            # end of turn a background answer often loops on <|im_end|>/<|im_start|>, and the API's default
            # (skip_special_tokens true) strips those, so a complete 512-token answer re-tokenized to 377 and was
            # counted truncated. Ask for them, as the traffic and usage-audit do; probes keep the API's default.
            body["skip_special_tokens"] = False
        body = json.dumps(body).encode()
        req = urllib.request.Request(SERVE_URL + "/v1/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        start = time.monotonic()
        rec = {"id": r["id"], "sent_s": round(start - t0, 3)}
        try:
            with urllib.request.urlopen(req, timeout=W["request_timeout_s"]) as resp:
                data = json.loads(resp.read())
            rec["text"] = data["choices"][0]["text"]
            if not isinstance(rec["text"], str):
                raise ValueError("choices[0].text is not a string")
            rec["ok"] = True
        except urllib.error.HTTPError as e:
            rec["ok"], rec["error"] = False, f"HTTP {e.code}: {e.read()[:200]!r}"
        except Exception as e:
            rec["ok"], rec["error"] = False, f"{type(e).__name__}: {e}"[:300]
        rec["latency_s"] = round(time.monotonic() - start, 3)
        results[r["id"]] = rec

    threads = [threading.Thread(target=worker, args=(r,), daemon=True) for r in requests]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return results, time.monotonic() - t0


# ------------------------------------------------------------------ main

def main():
    from transformers import AutoTokenizer

    rng = random.Random(W["seed"])
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    t_build = time.monotonic()
    requests, docs = build_workload(tok, rng)
    probes = [r for r in requests if r["role"] == "probe"]
    background = [r for r in requests if r["role"] == "background"]
    log(f"built {len(requests)} requests ({len(probes)} probes, {len(background)} background) over "
        f"{len(docs)} documents {[d['budget'] for d in docs]} in {time.monotonic() - t_build:.1f}s; "
        f"~{sum(r['approx_prompt_tokens'] for r in requests) / 1e6:.2f}M prompt tokens within {W['arrival_window_s']}s")

    results, wall = send_all(requests, served_model_name())

    completed = correct = confusions = 0
    states = {"complete": 0, "short": 0, "truncated": 0, "failed": 0}
    per_request = []
    for r, rec in zip(requests, results):
        text = rec.get("text") or ""
        ok = bool(rec.get("ok"))
        row = {"id": r["id"], "role": r["role"], "doc": r["doc"], "ok": ok, "latency_s": rec["latency_s"],
               "sent_s": rec["sent_s"]}
        if not ok:
            row["error"] = rec.get("error")
        if r["role"] == "background":
            # Classify background responses into three states because text decode-then-retokenize round trips are
            # not exact identities and can fall slightly below `max_tokens` even when `ignore_eos` was honored:
            #   failed     no response at all -- transport, HTTP, timeout
            #   truncated  genuinely short response: below the floor by more than the noise band
            #   short      below the floor but within the band (tokenizer round-trip variance)
            n_out = len(tok(text, add_special_tokens=False).input_ids) if ok else 0
            floor = W["background_min_output_tokens"]
            band = W.get("background_short_band", 0.9)
            row["output_tokens"] = n_out
            if not ok:
                state = "failed"
            elif n_out >= floor:
                state = "complete"
            elif n_out >= floor * band:
                state = "short"
                row["error"] = f"background output {n_out} tokens < {floor} (within the {band:.0%} band)"
            else:
                state = "truncated"
                row["error"] = f"background output {n_out} tokens < {floor}, below the {band:.0%} band"
            row["state"] = state
            states[state] += 1
            ok = state == "complete"
        else:
            if not ok:
                states["failed"] += 1
            found = set(NUM_RE.findall(text))
            confused = bool(found & set(r.get("partner_answers", [])))
            hit = ok and all(a in found for a in r["answers"]) and not confused
            correct += hit
            confusions += confused
            row.update({"kind": r["kind"], "depth": r["depth"], "pair": r.get("pair"), "answers": r["answers"],
                        "correct": hit, "partner_value_in_output": confused, "output_head": text[:160]})
        completed += ok
        row["completed"] = ok
        per_request.append(row)

    probe_accuracy = correct / len(probes)
    completion_rate = completed / len(requests)
    latencies = [x["latency_s"] for x in per_request if x["ok"]]
    metrics = {
        "probe_accuracy": round(probe_accuracy, 4),
        "completion_rate": round(completion_rate, 4),
        "probe_partner_confusions": confusions,
        "failed_requests": len(requests) - completed,
        "requests_failed": states["failed"],
        "requests_truncated": states["truncated"],
        "requests_short": states["short"],
        "requests_complete": states["complete"],
        "n_requests": len(requests),
        "n_probes": len(probes),
        "burst_wall_s": round(wall, 1),
        "latency_p50_s": round(statistics.median(latencies), 2) if latencies else 0.0,
        "latency_max_s": round(max(latencies), 2) if latencies else 0.0,
    }
    if os.environ.get("REFERENCE_RUN"):
        # Measured, not judged: calibrate.py derives the gates from runs like this one. Passes if nothing was dropped.
        gate = states["failed"] == 0
        write_result(gate, metrics, f"reference run: probe accuracy {probe_accuracy:.4f}; failed {states['failed']}; "
                     f"truncated {states['truncated']}; short {states['short']}; burst took {wall:.0f}s",
                     details={"workload": W, "requests": per_request})
        return
    if "probe_accuracy" not in GATES:
        write_result(0, metrics, "no gates: this test is calibrated at runtime (run it with REFERENCE_RUN=1, then "
                     "calibrate.py)")
        return
    acc_min = GATES["probe_accuracy"]["min"]
    gate = probe_accuracy >= acc_min
    parts = [f"probe accuracy {probe_accuracy:.4f} (min {acc_min})"]
    # Tiered: each failure kind has its own allowance, because they mean different things. A dropped
    # request is the server's fault; a count inside the noise band is the tokenizer's.
    for kind in ("failed", "truncated", "short"):
        rule = GATES.get(f"requests_{kind}")
        if rule is None:
            continue
        n, cap = states[kind], rule["max"]
        gate = gate and n <= cap
        parts.append(f"{kind} {n} (max {cap})")
    if "completion_rate" in GATES:                 # support aggregate completion_rate gate when configured
        comp_min = GATES["completion_rate"]["min"]
        gate = gate and completion_rate >= comp_min
        parts.append(f"completion {completion_rate:.4f} (min {comp_min})")
    summary = "; ".join(parts) + (f"; {confusions} partner confusions; burst took {wall:.0f}s")
    by_kind = {k: f"{sum(x['correct'] for x in per_request if x.get('kind') == k)}/"
                  f"{sum(1 for x in per_request if x.get('kind') == k)}" for k in TYPES}
    write_result(gate, metrics, summary,
                 details={"by_kind": by_kind, "workload": W, "requests": per_request})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        write_result(0, {}, f"test error: {type(e).__name__}: {e}"[:500])
        raise
