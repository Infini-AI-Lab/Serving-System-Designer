#!/usr/bin/env python3
"""The task's own AgentX requests, sent one at a time and priced: what `quick-check` times and turns into the reward.

    quick_traffic.py --url http://127.0.0.1:8000 --traffic /traffic/<name> --out samples.json [--trajectories 6]
                     [--per-trajectory 3] [--max-out 256] [--repeat 2]

It imports the traffic's own replayer (`replay.py` beside its reference.json), so the requests are the ones a traffic
window sends: the same seeded trajectory queue (positions 0, 1, ...), each trajectory's start request as the primer
that warms its prefix (max_tokens 1, not timed, as the replay does), then the next main-stream requests of that
session with their synthesized prompt ids, greedy, end token ignored, output capped at --max-out tokens so the check
stays quick. Nothing runs beside them: one request at a time, the prefix cache flushed before each pass, so what is
compared is the time each request takes alone and the prefix reuse within its own trajectory, not the batching.

Per request: input tokens (sent as ids), cached tokens and output tokens as the server reports them, time to the first
token, the whole request's time, and its revenue at reference.json's prices. Run it with the traffic's Python (the
replay's venv: it needs the model's tokenizer from MODEL_PATH and nothing else of the replay's). Writes a JSON list.
"""
import argparse
import importlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def post_stream(url, body, timeout):
    """(seconds to the first piece of text, seconds to the end, cached tokens, output tokens) of one streamed completion."""
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first, cached, out = None, 0, None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                continue
            obj = json.loads(data)
            if (obj.get("choices") or []) and first is None:
                first = time.perf_counter() - t0
            usage = obj.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            if details.get("cached_tokens") is not None:
                cached = int(details["cached_tokens"])
            if usage.get("completion_tokens") is not None:
                out = int(usage["completion_tokens"])
    end = time.perf_counter() - t0
    return (first if first is not None else end), end, cached, out


def model_id(url):
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
            return json.loads(r.read())["data"][0]["id"]
    except Exception:  # noqa: BLE001  the replay's own fallback
        return "model"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--traffic", required=True, help="the traffic's directory (its replay.py and reference.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trajectories", type=int, default=6)
    ap.add_argument("--per-trajectory", type=int, default=3)
    ap.add_argument("--max-out", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=600)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.traffic).resolve()))
    replay = importlib.import_module("replay")
    tok = None
    if os.environ.get("MODEL_PATH"):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ["MODEL_PATH"])
        tok.model_max_length = 10 ** 9
    seed = replay.RUN["seed"]
    content = replay.Content(tok, seed)
    sessions = replay.load_sessions()
    prices = replay.REF.get("pricing_usd_per_million_tokens") or {}
    p_in, p_cached, p_out = (float(prices.get(k) or 0.0) for k in ("input", "cached_input", "output"))
    url, model = a.url.rstrip("/"), model_id(a.url.rstrip("/"))
    plan = []
    for position in range(a.trajectories):
        si, start = replay.plan_trajectory(sessions, seed, position)
        session = sessions[si]
        main = [i for i in range(start + 1, len(session["requests"]))
                if session["streams"][session["requests"][i]["stream"]]["kind"] == "main"][:a.per_trajectory]
        plan.append((position, si, start, main))
    samples = []
    for rep in range(a.repeat):
        try:
            urllib.request.urlopen(urllib.request.Request(url + "/flush_cache", data=b"{}", method="POST"), timeout=30).read()
        except Exception:  # noqa: BLE001  a server without it is timed as it is
            pass
        for position, si, start, main in plan:
            session, memo = sessions[si], {}
            primer = replay.prompt_ids(content, session, start, position, memo)
            post_stream(url, {"model": model, "prompt": primer, "max_tokens": 1, "temperature": 0.0, "ignore_eos": True,
                              "skip_special_tokens": False, "stream": True, "stream_options": {"include_usage": True}}, a.timeout)
            for i in main:
                ids = replay.prompt_ids(content, session, i, position, memo)
                mt = max(1, min(replay.max_tokens_for(session, i, len(ids)), a.max_out))
                first, end, cached, out = post_stream(url, {"model": model, "prompt": ids, "max_tokens": mt, "temperature": 0.0, "ignore_eos": True,
                                                            "skip_special_tokens": False, "stream": True,
                                                            "stream_options": {"include_usage": True}}, a.timeout)
                out = min(int(out if out is not None else mt), mt)
                cached = min(cached, len(ids))
                revenue = ((len(ids) - cached) * p_in + cached * p_cached + out * p_out) / 1e6
                samples.append({"key": f"{position}:{i}", "repeat": rep, "input": len(ids), "cached": cached, "output": out,
                                "ttft_ms": round(first * 1000, 3), "e2e_ms": round(end * 1000, 3),
                                "decode_ms_per_token": round(max(0.0, end - first) * 1000 / max(1, out - 1), 4), "revenue_usd": revenue})
    Path(a.out).write_text(json.dumps(samples) + "\n")
    print(f"{len(samples)} requests of {len(plan)} trajectories timed and priced into {a.out}")


if __name__ == "__main__":
    main()
