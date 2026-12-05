"""math500: MATH-500 through the server, non-thinking, with the model card's recommended sampling.

All 500 problems are sent at once (reference.json request.concurrency) as chat-templated text prompts to
/v1/completions. Each generation is judged with lighteval's LaTeX extractive match against the gold solution.

Gates (reference.json):
  accuracy            within [min, max]   too low: broken serving; too high: a different model, gold answers, or
                                           the sampling settings not implemented
  mean_output_tokens  within [min, max]   output length is shaped by the sampling penalties and top_k
  hard_set_accuracy   <= max               problems the reference engine got wrong in every calibration run
  completion_rate     >= min               every request must return a generation

Inputs (env): SERVE_URL, MODEL_PATH, RESULT_DIR. Output: RESULT_DIR/result.json (+ details.json, generations.jsonl).
"""
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVE_URL = os.environ["SERVE_URL"].rstrip("/")
MODEL_PATH = os.environ["MODEL_PATH"]
RESULT_DIR = Path(os.environ["RESULT_DIR"])

REF = json.loads((HERE / "reference.json").read_text())
REQ = REF["request"]
GATES = REF.get("gates") or {}
SAMPLING_KEYS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")

# The MATH-500 query wrapper from LiteSys examples/eval_math.py, as used by the existing serving tasks.
MATH_QUERY_TEMPLATE = """
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.

{Question}
""".strip()


def log(msg):
    print(f"[math500] {msg}", flush=True)


def write_result(gate, metrics, summary, details=None, generations=None):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "result.json").write_text(json.dumps(
        {"gate": int(bool(gate)), "metrics": metrics, "summary": summary}, indent=2))
    if details is not None:
        (RESULT_DIR / "details.json").write_text(json.dumps(details, indent=2))
    if generations is not None:
        with open(RESULT_DIR / "generations.jsonl", "w") as f:
            for g in generations:
                f.write(json.dumps(g) + "\n")
    log(f"gate={int(bool(gate))} {summary}")


def served_model_name():
    try:
        with urllib.request.urlopen(SERVE_URL + "/v1/models", timeout=30) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:
        return "model"


def in_range(value, bounds):
    return bounds.get("min", float("-inf")) <= value <= bounds.get("max", float("inf"))


def fmt_range(bounds):
    return f"[{bounds.get('min', '-inf')}, {bounds.get('max', 'inf')}]"


def main():
    from transformers import AutoTokenizer

    from math_eval import latex_match

    rows = [json.loads(line) for line in (HERE / "data" / "test.jsonl").read_text().splitlines() if line.strip()]
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    kwargs = REQ.get("chat_template_kwargs", {})
    prompts = [tok.apply_chat_template([{"role": "user", "content": MATH_QUERY_TEMPLATE.format(Question=r["problem"])}],
                                       tokenize=False, add_generation_prompt=True, **kwargs) for r in rows]
    model = served_model_name()
    sampling = {k: REQ[k] for k in SAMPLING_KEYS if k in REQ}
    log(f"{len(rows)} problems, concurrency {REQ['concurrency']}, max_tokens {REQ['max_tokens']}, sampling {sampling}")

    def generate(i):
        body = json.dumps({"model": model, "prompt": prompts[i], "max_tokens": REQ["max_tokens"], **sampling}).encode()
        req = urllib.request.Request(SERVE_URL + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=REQ["request_timeout_s"]) as resp:
                text = json.loads(resp.read())["choices"][0]["text"]
            if not isinstance(text, str):
                raise ValueError("choices[0].text is not a string")
            return text, None
        except urllib.error.HTTPError as e:
            return None, f"HTTP {e.code}: {e.read()[:200]!r}"
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"[:300]

    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=REQ["concurrency"]) as ex:
        outputs = list(ex.map(generate, range(len(rows))))
    wall = time.monotonic() - t0
    log(f"generation done in {wall:.0f}s; judging")

    hard = set(REF.get("hard_set_ids") or [])
    items, generations = [], []
    for r, (text, err) in zip(rows, outputs):
        n_out = min(len(tok(text, add_special_tokens=False).input_ids), REQ["max_tokens"]) if text is not None else 0
        correct = text is not None and latex_match(r["solution"], text) >= 0.5
        items.append({"id": r["unique_id"], "correct": bool(correct), "output_tokens": n_out,
                      "hit_max_tokens": n_out >= REQ["max_tokens"], "in_hard_set": r["unique_id"] in hard,
                      "error": err})
        generations.append({"id": r["unique_id"], "generation": text, "error": err})

    n = len(items)
    completed = sum(it["error"] is None for it in items)
    hard_items = [it for it in items if it["in_hard_set"]]
    metrics = {
        "accuracy": round(sum(it["correct"] for it in items) / n, 4),
        "mean_output_tokens": round(sum(it["output_tokens"] for it in items) / n, 1),
        "hard_set_accuracy": round(sum(it["correct"] for it in hard_items) / len(hard_items), 4) if hard_items else 0.0,
        "completion_rate": round(completed / n, 4),
        "failed_requests": n - completed,
        "hit_max_tokens": sum(it["hit_max_tokens"] for it in items),
        "n_problems": n,
        "n_hard_set": len(hard_items),
        "wall_s": round(wall, 1),
    }
    if os.environ.get("REFERENCE_RUN"):
        # A reference run measures and does not judge: the gates are derived from runs like this one afterwards
        # (calibrate.py). It passes if it measured anything at all, i.e. every request came back.
        checks = {"completion_rate": metrics["completion_rate"] >= 1.0}
        gate = all(checks.values())
        summary = (f"reference run: accuracy {metrics['accuracy']}, mean_output_tokens {metrics['mean_output_tokens']}, "
                   f"completion {metrics['completion_rate']}")
    elif not GATES:
        checks, gate = {}, False
        summary = "no gates: this test is calibrated at runtime (run it with REFERENCE_RUN=1, then calibrate.py)"
    else:
        checks = {name: in_range(metrics[name], bounds) for name, bounds in GATES.items()}
        gate = all(checks.values())
        summary = "; ".join(f"{name} {metrics[name]} {'in' if ok else 'NOT in'} {fmt_range(GATES[name])}"
                            for name, ok in checks.items())
    write_result(gate, metrics, summary, details={"checks": checks, "request": REQ, "items": items},
                 generations=generations)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        write_result(0, {}, f"test error: {type(e).__name__}: {e}"[:500])
        raise
