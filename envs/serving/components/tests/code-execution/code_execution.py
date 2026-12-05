"""code-execution: functional Python correctness through /v1/completions.

The trusted parent owns the oracle. Candidate processes receive inputs only; their
JSON outputs are data, never code or a verdict. See README.md for scope and limits.
"""
import ast
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
import urllib.request

from sandbox import execute, preflight

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
W = REF["workload"]


def signature(manifest):
    implementation = {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
                      for name in ("code_execution.py", "sandbox.py", "worker.py")}
    return hashlib.sha256(json.dumps({"dataset": manifest["sha256"], "workload": W,
                                     "implementation": implementation}, sort_keys=True).encode()).hexdigest()


def load():
    manifest = json.loads((HERE / "data/manifest.json").read_text())
    path = HERE / "data/HumanEvalPlus-Mini.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("dataset checksum mismatch")
    with gzip.open(path, "rt") as stream:
        tasks = [json.loads(line) for line in stream if line.strip()]
    if len(tasks) != manifest["tasks"] or len({t["task_id"] for t in tasks}) != len(tasks):
        raise ValueError("incomplete or duplicate task set")
    if sum(len(t["base_input"]) + len(t["plus_input"]) for t in tasks) != manifest["cases"]:
        raise ValueError("input count mismatch")
    return tasks, manifest


def extract(text, entry_point):
    # Do not repair syntax or splice a reference body into the model's answer.
    # Reasoning preceding </think> is not part of the submitted program.
    text = text.rsplit("</think>", 1)[-1].strip()
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    code = "\n\n".join(blocks) if blocks else text
    tree = ast.parse(code)
    if not any(isinstance(n, ast.FunctionDef) and n.name == entry_point for n in tree.body):
        raise ValueError("missing top-level entry point")
    return code


def decode(value):
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict) and set(value) == {"type", "hex"} and value["type"] == "int":
        if isinstance(value["hex"], str) and re.fullmatch(r"-?[0-9a-f]+", value["hex"]):
            return int(value["hex"], 16)
        raise ValueError("invalid integer encoding")
    if isinstance(value, dict) and set(value) == {"type", "items"} and isinstance(value["items"], list):
        kind, items = value["type"], value["items"]
        if kind == "list":
            return [decode(v) for v in items]
        if kind == "tuple":
            return tuple(decode(v) for v in items)
        if kind == "dict":
            return {decode(k): decode(v) for k, v in items}
    raise ValueError("invalid encoded return value")


def equal(actual, expected, atol):
    if actual == expected:
        return True
    floats = isinstance(expected, float) or (
        isinstance(expected, (list, tuple)) and bool(expected) and all(isinstance(v, float) for v in expected))
    tolerance = atol or (1e-6 if floats else 0)
    if not tolerance or type(actual) is not type(expected):
        return False
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(close(a, e, tolerance) for a, e in zip(actual, expected))
    return close(actual, expected, tolerance)


def close(actual, expected, atol):
    return (isinstance(actual, (int, float)) and isinstance(expected, (int, float))
            and math.isfinite(actual) and math.isfinite(expected)
            and abs(actual - expected) <= atol + 1e-7 * abs(expected))


def judge(task, actual, expected):
    inputs = task["base_input"] + task["plus_input"]
    if len(actual) != len(inputs) or len(expected) != len(inputs):
        return False
    try:
        for args, out, answer in zip(inputs, actual, expected):
            out, answer = decode(out), decode(answer)
            if task["entry_point"] == "find_zero":
                # A polynomial may have multiple correct roots (EvalPlus special oracle).
                if type(out) not in (int, float) or not math.isfinite(out):
                    return False
                residual = sum(c * math.pow(out, i) for i, c in enumerate(args[0]))
                if not math.isfinite(residual) or abs(residual) > task["atol"]:
                    return False
            elif not equal(out, answer, task["atol"]):
                return False
        return True
    except (ValueError, TypeError, OverflowError, RecursionError):
        return False


def complete(url, model, prompt):
    body = {"model": model, "prompt": prompt, "max_tokens": W["max_tokens"], "temperature": 0.0,
            "skip_special_tokens": True, "stream": False}
    request = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=W["request_timeout_s"]) as response:
            raw = response.read(1048577)
            if len(raw) > 1048576:
                raise ValueError("completion response exceeds 1 MiB")
            choice = json.loads(raw)["choices"][0]
        text = choice["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty or invalid completion")
        return {"ok": True, "text": text, "finish_reason": choice.get("finish_reason")}
    except Exception as error:
        return {"ok": False, "text": "", "error": f"{type(error).__name__}: {error}"[:300]}


def write_result(directory, gate, metrics, summary, details=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "result.json").write_text(json.dumps(
        {"gate": int(bool(gate)), "metrics": metrics, "summary": summary}, indent=2) + "\n")
    if details is not None:
        (directory / "details.json").write_text(json.dumps(details, indent=2) + "\n")
    print(f"[code-execution] gate={int(bool(gate))} {summary}", flush=True)


def main():
    from transformers import AutoTokenizer

    directory = Path(os.environ["RESULT_DIR"])
    url = os.environ["SERVE_URL"].rstrip("/")
    started = time.monotonic()
    tasks, manifest = load()
    reference = bool(os.environ.get("REFERENCE_RUN"))
    fingerprint = signature(manifest)
    if not reference and REF.get("gate_rules", {}).get("signature") != fingerprint:
        raise ValueError("missing or stale calibration: data, workload and evaluator must match reference runs")
    preflight(W)
    # Canonical programs run in separate jails too. Infrastructure/canonical failures
    # invalidate the run instead of silently lowering the calibrated accuracy gate.
    expected = []
    for task in tasks:
        inputs = task["base_input"] + task["plus_input"]
        values, error = execute(task["prompt"] + task["canonical_solution"], task["entry_point"], inputs, W)
        if error or not judge(task, values, values):
            raise RuntimeError(f"canonical execution failed for {task['task_id']}: {error}")
        expected.append(values)
    tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
    with urllib.request.urlopen(url + "/v1/models", timeout=30) as response:
        model = json.load(response)["data"][0]["id"]
    prompts = []
    for task in tasks:
        message = ("Implement the following Python function. Return the complete Python module, including "
                   "the function signature and any required standard-library imports, in a single Python "
                   "code block. Do not include explanations or tests.\n\n" + task["prompt"])
        prompts.append(tok.apply_chat_template([{"role": "user", "content": message}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False))
    print(f"[code-execution] {len(tasks)} problems, {W['concurrency']} requests at a time", flush=True)
    with ThreadPoolExecutor(max_workers=W["concurrency"]) as pool:
        generations = list(pool.map(lambda prompt: complete(url, model, prompt), prompts))
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "generations.jsonl").open("w") as stream:
        for task, result in zip(tasks, generations):
            stream.write(json.dumps({"id": task["task_id"], **result}) + "\n")
    rows = []
    for task, result, answers in zip(tasks, generations, expected):
        row = {"id": task["task_id"], "ok": result["ok"], "parsed": False, "correct": False}
        if result["ok"]:
            try:
                code = extract(result["text"], task["entry_point"])
                row["parsed"] = True
            except (SyntaxError, ValueError) as error:
                row["error"] = str(error)[:300]
            else:
                values, error = execute(code, task["entry_point"], task["base_input"] + task["plus_input"], W)
                row["correct"] = error is None and judge(task, values, answers)
                if error:
                    row["error"] = error
        else:
            row["error"] = result["error"]
        rows.append(row)
    preflight(W)  # An infrastructure failure must not masquerade as model quality loss.
    n = len(rows)
    hard = set(REF.get("hard_set_ids", []))
    if hard - {r["id"] for r in rows}:
        raise ValueError("calibrated hard set does not match dataset")
    # Bind calibration to data and settings; changing either requires recalibration.
    metrics = {"accuracy": sum(r["correct"] for r in rows) / n,
               "parse_rate": sum(r["parsed"] for r in rows) / n,
               "completion_rate": sum(r["ok"] for r in rows) / n,
               "hard_set_accuracy": sum(r["correct"] for r in rows if r["id"] in hard) / len(hard) if hard else 0.0,
               "questions": n, "cases": manifest["cases"], "signature": fingerprint,
               "seconds": round(time.monotonic() - started, 1)}
    gates = REF.get("gates") or {}
    checks = {key: ("min" not in bounds or metrics[key] >= bounds["min"])
                   and ("max" not in bounds or metrics[key] <= bounds["max"]) for key, bounds in gates.items()}
    gate = metrics["completion_rate"] == 1.0 if reference else bool(checks) and all(checks.values())
    summary = f"accuracy {metrics['accuracy']:.4f}, completion {metrics['completion_rate']:.4f}"
    if reference:
        summary = "reference run: " + summary
    elif not gates:
        summary = "no gates: run reference calibration first; " + summary
    write_result(directory, gate, metrics, summary, {"checks": checks, "items": rows})


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        write_result(Path(os.environ["RESULT_DIR"]), 0, {}, f"{type(error).__name__}: {error}")
        raise
