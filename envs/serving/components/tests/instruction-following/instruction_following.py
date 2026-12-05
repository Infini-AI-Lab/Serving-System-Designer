"""IFEval through /v1/completions, scored with the upstream strict evaluator."""

import json
import os
import random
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


def log(msg):
    print(f"[instruction-following] {msg}", flush=True)


def write_result(gate, metrics, summary):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (RESULT_DIR / "result.json").write_text(json.dumps(
        {"gate": int(bool(gate)), "metrics": metrics, "summary": summary}, indent=2))
    log(f"gate={int(bool(gate))} {summary}")


def served_model_name():
    with urllib.request.urlopen(SERVE_URL + "/v1/models", timeout=30) as resp:
        return json.load(resp)["data"][0]["id"]


def generate(model, prompt):
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": REQ["max_tokens"],
                       "temperature": REQ["temperature"], "ignore_eos": False,
                       "skip_special_tokens": True, "stream": False}).encode()
    req = urllib.request.Request(SERVE_URL + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=REQ["request_timeout_s"]) as resp:
            text = json.load(resp)["choices"][0]["text"]
        if not isinstance(text, str):
            raise ValueError("choices[0].text is not a string")
        return text, None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read(200)!r}"
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"[:300]


def main():
    import nltk
    from langdetect import DetectorFactory
    from transformers import AutoTokenizer

    from instruction_following_eval import evaluation_lib

    nltk.data.path.insert(0, str(HERE / "data" / "nltk"))
    DetectorFactory.seed = 0
    random.seed(0)

    rows = evaluation_lib.read_prompt_list(HERE / "data" / "input_data.jsonl")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    prompts = [tok.apply_chat_template([{"role": "user", "content": row.prompt}],
                                       tokenize=False, add_generation_prompt=True,
                                       **REQ["chat_template_kwargs"]) for row in rows]
    model = served_model_name()
    log(f"{len(rows)} prompts, concurrency {REQ['concurrency']}, max_tokens {REQ['max_tokens']}")
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=REQ["concurrency"]) as pool:
        outputs = list(pool.map(lambda prompt: generate(model, prompt), prompts))

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    items = []
    with (RESULT_DIR / "generations.jsonl").open("w") as f:
        for row, (text, error) in zip(rows, outputs):
            score = evaluation_lib.test_instruction_following_strict(row, {row.prompt: text or ""})
            items.append({"id": row.key, "correct": score.follow_all_instructions,
                          "instructions": [{"id": name, "correct": correct} for name, correct in
                                           zip(row.instruction_id_list, score.follow_instruction_list)],
                          "error": error})
            f.write(json.dumps({"id": row.key, "generation": text, "error": error}) + "\n")

    instructions = [rule for item in items for rule in item["instructions"]]
    failed = sum(item["error"] is not None for item in items)
    metrics = {
        "prompt_accuracy": sum(item["correct"] for item in items) / len(items),
        "instruction_accuracy": sum(rule["correct"] for rule in instructions) / len(instructions),
        "completion_rate": (len(items) - failed) / len(items),
        "failed_requests": failed,
        "questions": len(items),
        "instructions": len(instructions),
        "wall_s": round(time.monotonic() - start, 1),
    }
    if os.environ.get("REFERENCE_RUN"):
        checks = {"completion_rate": failed == 0}
        summary = f"reference run: prompt accuracy {metrics['prompt_accuracy']:.4f}, failed requests {failed}"
    elif not GATES:
        checks = {"calibrated": False}
        summary = "no gates: run with REFERENCE_RUN=1, then calibrate.py"
    else:
        checks = {name: bounds.get("min", float("-inf")) <= metrics[name] <= bounds.get("max", float("inf"))
                  for name, bounds in GATES.items()}
        summary = "; ".join(f"{name} {metrics[name]:.4f} ({'pass' if ok else 'fail'})"
                            for name, ok in checks.items())
    (RESULT_DIR / "details.json").write_text(json.dumps({"checks": checks, "request": REQ, "items": items}, indent=2))
    write_result(all(checks.values()), metrics, summary)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        write_result(0, {}, f"test error: {type(e).__name__}: {e}"[:500])
        raise
