"""Evaluate function calling with the model's tool protocol and shared BFCL scoring.

Agentic traffic is tool calls. A serving change that breaks them -- a quantization that garbles argument values,
a sampler or speculative-decoding bug near the structured tokens, a stop handling that cuts a call short -- does
not show in math500's accuracy. This test asks the Berkeley Function Calling Leaderboard (BFCL v3, Apache-2.0)
questions in four categories -- simple (one function, one call), multiple (several functions offered, one call),
parallel (several calls to one function), parallel_multiple (several calls, several functions) -- and checks the
calls the model makes as BFCL's AST checker does:

  * the function name matches (dots and underscores are equivalent: templates often rewrite one to the other);
  * every required argument is present and no argument the answer does not name is added;
  * each value is one of the acceptable values: strings compared case-, space- and punctuation-insensitively
    (BFCL's normalization), an int accepted where a float is expected, lists element-wise, dicts key by key;
  * for parallel categories, the calls match the expected set in any order.

The server gets only what the contract offers: the tools go into the prompt through the model's chat template
(`tools=`), and the calls are parsed from the text -- both the XML form (<tool_call><function=f><parameter=p>v
</parameter></function></tool_call>, whose string values are coerced to the parameter's declared type) and the
JSON form (<tool_call>{"name": ..., "arguments": {...}}</tool_call>). Inkling instead sends tools to
/v1/chat/completions and scores the structured calls returned by the server. Greedy, non-thinking.

Gate: accuracy >= gates.accuracy.min, parse_rate >= gates.parse_rate.min, completion_rate >= gates.completion_rate.min.
Inputs (env): SERVE_URL, MODEL_PATH, RESULT_DIR. Output: RESULT_DIR/result.json (+ details.json).
"""
import ast
import json
import os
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


def log(msg):
    print(f"[toolcall] {msg}", flush=True)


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


def complete(model, question, timeout, native_tools=False):
    body = {"model": model, "max_tokens": W["max_tokens"], "temperature": 0.0, "stream": False}
    if native_tools:
        endpoint = "/v1/chat/completions"
        body.update(messages=question["messages"], tools=question["tools"], tool_choice="auto",
                    chat_template_kwargs={"enable_thinking": False})
    else:
        endpoint = "/v1/completions"
        body.update(prompt=question["prompt"], skip_special_tokens=True)
    req = urllib.request.Request(SERVE_URL + endpoint, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        choice = (d.get("choices") or [{}])[0]
        if native_tools:
            message = choice.get("message") or {}
            return {"ok": True, "text": message.get("content") or "",
                    "calls": parse_native_calls(message.get("tool_calls") or [])}
        return {"ok": True, "text": choice.get("text") or ""}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "text": "", "error": f"{type(e).__name__}: {e}"[:300]}


def parse_native_calls(tool_calls):
    calls = []
    for call in tool_calls:
        function = call.get("function") or {}
        name = function.get("name")
        args = function.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        if not isinstance(name, str) or not name or not isinstance(args, dict):
            return []
        calls.append((name, args))
    return calls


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


# ------------------------------------------------------------------ the questions

TYPE_MAP = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def json_schema(p):
    """BFCL's parameter schema -> JSON Schema, which chat templates expect (dict -> object, float -> number...)."""
    if isinstance(p, dict):
        out = {k: json_schema(v) for k, v in p.items()}
        if isinstance(out.get("type"), str):
            out["type"] = TYPE_MAP.get(out["type"], out["type"])
        return out
    if isinstance(p, list):
        return [json_schema(x) for x in p]
    return p


def load(category):
    qs = [json.loads(l) for l in open(HERE / "data" / f"{category}.jsonl")]
    ans = {a["id"]: a["ground_truth"] for a in (json.loads(l) for l in open(HERE / "data" / f"answer_{category}.jsonl"))}
    out = []
    for q in qs:
        if q["id"] in ans:
            out.append({"id": q["id"], "category": category, "messages": q["question"][0], "functions": q["function"],
                        "answer": ans[q["id"]]})
    return out


# ------------------------------------------------------------------ parsing the calls

XML_CALL = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def coerce(value, spec):
    """An XML parameter's text -> the value its declared type means."""
    t = (spec or {}).get("type", "string")
    v = value.strip()
    if t == "string":
        return value.strip("\n")
    if t == "integer":
        try:
            return int(v)
        except ValueError:
            try:
                f = float(v)
                return int(f) if f.is_integer() else f
            except ValueError:
                return v
    if t in ("float", "number"):
        try:
            return float(v) if not re.fullmatch(r"-?\d+", v) else int(v)
        except ValueError:
            return v
    if t == "boolean":
        return {"true": True, "false": False}.get(v.lower(), v)
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(v)
        except Exception:  # noqa: BLE001
            continue
    return v


def parse_calls(text, functions):
    """[(name, {arg: value})] from the model's text, in either format."""
    specs = {f["name"]: (f.get("parameters") or {}).get("properties") or {} for f in functions}
    specs.update({k.replace(".", "_"): v for k, v in list(specs.items())})
    calls = []
    for name, body in XML_CALL.findall(text):
        props = specs.get(name) or specs.get(name.replace(".", "_")) or {}
        calls.append((name, {p: coerce(v, props.get(p)) for p, v in XML_PARAM.findall(body)}))
    if not calls:
        for blob in JSON_CALL.findall(text):
            try:
                d = json.loads(blob)
            except ValueError:
                continue
            args = d.get("arguments", d.get("parameters", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            calls.append((d.get("name", ""), args if isinstance(args, dict) else {}))
    return calls


# ------------------------------------------------------------------ checking them (BFCL's AST rules)

def norm_str(s):
    return re.sub(r"[ ,./\-_*^]", "", str(s)).lower()


def value_ok(v, allowed):
    """Is v one of the acceptable values? `allowed` is BFCL's list of alternatives ("" means: may be absent)."""
    for a in allowed:
        if a == "":
            continue
        if isinstance(a, bool) or isinstance(v, bool):
            if v is a or v == a and type(v) is type(a):
                return True
        elif isinstance(a, (int, float)):
            if isinstance(v, (int, float)) and float(v) == float(a):
                return True
        elif isinstance(a, str):
            if isinstance(v, str) and norm_str(v) == norm_str(a):
                return True
        elif isinstance(a, list):
            if isinstance(v, (list, tuple)) and len(v) == len(a) and all(value_ok(x, [y]) for x, y in zip(v, a)):
                return True
        elif isinstance(a, dict):
            if isinstance(v, dict) and set(v) <= set(a) and all(value_ok(v[k], a[k] if isinstance(a[k], list) else [a[k]])
                                                               for k in v) \
                    and all(k in v or "" in (a[k] if isinstance(a[k], list) else [a[k]]) for k in a):
                return True
    return False


def call_ok(call, expected):
    name, args = call
    (ename, eargs), = expected.items()
    if name.replace(".", "_") != ename.replace(".", "_"):
        return False
    if set(args) - set(eargs):
        return False                            # an argument the answer does not name
    for p, allowed in eargs.items():
        if p not in args:
            if "" not in allowed:
                return False
        elif not value_ok(args[p], allowed):
            return False
    return True


def calls_ok(calls, expected):
    if len(calls) != len(expected):
        return False
    remaining = list(expected)
    for c in calls:                             # parallel calls may come in any order
        hit = next((e for e in remaining if call_ok(c, e)), None)
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def main():
    native_tools = Path(MODEL_PATH).name.lower() == "inkling-2-mini"
    if not native_tools:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = served_model_name()
    items = [q for c in W["categories"] for q in load(c)]
    t0 = time.monotonic()
    for q in items:
        tools = [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                                   "parameters": json_schema(f.get("parameters") or {})}}
                 for f in q["functions"]]
        if native_tools:
            q["tools"] = tools
        else:
            q["prompt"] = tok.apply_chat_template(q["messages"], tools=tools, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    log(f"{len(items)} questions ({', '.join(W['categories'])}), {W['concurrency']} at a time")
    results = run_concurrently(items, lambda q: complete(model, q, W["request_timeout_s"], native_tools), W["concurrency"])

    rows, by_cat = [], {}
    for q, r in zip(items, results):
        calls = r.get("calls", []) if native_tools else (parse_calls(r["text"], q["functions"]) if r["ok"] else [])
        ok = r["ok"] and calls_ok(calls, q["answer"])
        rows.append({"id": q["id"], "category": q["category"], "ok": r["ok"], "parsed": bool(calls), "correct": ok,
                     "calls": [[n, a] for n, a in calls][:8], "text": r["text"][:400], "error": r.get("error")})
        by_cat.setdefault(q["category"], []).append(ok)
    n = len(rows)
    metrics = {
        "accuracy": round(sum(r["correct"] for r in rows) / n, 4) if n else 0.0,
        "accuracy_by_category": {c: round(sum(v) / len(v), 4) for c, v in by_cat.items()},
        "parse_rate": round(sum(r["parsed"] for r in rows) / n, 4) if n else 0.0,
        "completion_rate": round(sum(r["ok"] for r in rows) / n, 4) if n else 0.0,
        "questions": n, "seconds": round(time.monotonic() - t0, 1),
    }
    if os.environ.get("REFERENCE_RUN"):
        # Measured, not judged: calibrate.py derives the gates from runs like this one.
        gate = metrics["completion_rate"] >= 1.0
        write_result(gate, metrics, f"reference run: accuracy {metrics['accuracy']:.4f}, calls parsed "
                     f"{metrics['parse_rate']:.4f}, completion {metrics['completion_rate']:.4f}",
                     {"checks": {}, "questions": rows})
        return
    if not GATES:
        write_result(0, metrics, "no gates: this test is calibrated at runtime (run it with REFERENCE_RUN=1, then "
                     "calibrate.py)")
        return
    checks = {k: metrics[k] >= GATES[k]["min"] for k in ("accuracy", "parse_rate", "completion_rate")}
    gate = all(checks.values())
    summary = (f"accuracy {metrics['accuracy']:.4f} (min {GATES['accuracy']['min']}; "
               + ", ".join(f"{c} {a:.2f}" for c, a in metrics["accuracy_by_category"].items())
               + f"); calls parsed {metrics['parse_rate']:.4f} (min {GATES['parse_rate']['min']}); "
               f"completion {metrics['completion_rate']:.4f}")
    write_result(gate, metrics, summary, {"checks": checks, "questions": rows})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        write_result(0, {}, f"test error: {type(e).__name__}: {e}"[:500])
        raise
