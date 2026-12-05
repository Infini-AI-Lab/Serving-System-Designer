#!/usr/bin/env python3
"""frontend_cost: what one streamed chunk and one token-id prompt cost the frontend's event loop, on this CPU.

    frontend_cost.py --prompt-tokens 60000 --output-tokens 2000 --streams 32 --tok-per-s 60

The frontend is one event loop: it parses every new request and writes every stream's chunks. This prices the two
per-request costs that grow with what agentic traffic sends: a prompt sent as token ids (parsed, validated and packed
on every turn, however much of it is cached) and one chunk a token (a response model built and dumped to JSON).
It imports the engine's own request and chunk models when sglang is importable (run it in the serving environment),
and falls back to pydantic stand-ins otherwise. No server, no GPU.

Prints ms per prompt, us per chunk by three serialisers, and the share of one core the chunks take at the given
streams x tokens per second (the load the frontend must keep up with, from `workload.py` and the decode table).
"""
import argparse
import json
import time
from array import array


def best(fn, n):
    t = min(_timed(fn, n) for _ in range(3))
    return t / n


def _timed(fn, n):
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt-tokens", type=int, default=50000, help="p90 prompt length of the traffic")
    ap.add_argument("--output-tokens", type=int, default=1000, help="typical output length")
    ap.add_argument("--streams", type=int, default=32, help="concurrent streams at the served load")
    ap.add_argument("--tok-per-s", type=float, default=50.0, help="stream speed per request")
    a = ap.parse_args()
    from pydantic import TypeAdapter
    try:
        from sglang.srt.entrypoints.openai.protocol import (CompletionRequest, CompletionResponseStreamChoice,
                                                            CompletionStreamResponse)
        src = "sglang protocol models"
    except Exception:  # not in the serving environment: comparable stand-ins
        from typing import List, Optional, Union
        from pydantic import BaseModel

        class CompletionRequest(BaseModel):
            model: str = ""
            prompt: Union[List[int], List[List[int]], str, List[str]]
            max_tokens: Optional[int] = None
            stream: bool = False

        class CompletionResponseStreamChoice(BaseModel):
            index: int
            text: str
            logprobs: Optional[dict] = None
            finish_reason: Optional[str] = None

        class CompletionStreamResponse(BaseModel):
            id: str
            object: str = "text_completion"
            created: int
            model: str
            choices: List[CompletionResponseStreamChoice]
        src = "pydantic stand-ins (sglang not importable)"

    try:
        import orjson  # the engine's routes parse bodies with orjson (ORJSONRequest in http_server.py)
    except ImportError:
        orjson = None
    loads = orjson.loads if orjson else json.loads
    body = json.dumps({"model": "m", "prompt": list(range(a.prompt_tokens)), "max_tokens": a.output_tokens,
                       "stream": True}).encode()
    ta = TypeAdapter(CompletionRequest)
    parse = best(lambda: loads(body), 5)
    p = loads(body)
    valid = best(lambda: ta.validate_python(p), 5)
    pack = best(lambda: array("q", p["prompt"]), 5)
    print(f"[{src}, {'orjson' if orjson else 'json'}] prompt of {a.prompt_tokens} ids: parse {1e3 * parse:.2f} ms, validate {1e3 * valid:.2f} ms, "
          f"pack {1e3 * pack:.2f} ms, total {1e3 * (parse + valid + pack):.2f} ms")

    def model_chunk():
        c = CompletionStreamResponse(id="cmpl-0", created=0, model="m",
                                     choices=[CompletionResponseStreamChoice(index=0, text=" tok", finish_reason=None)])
        return f"data: {c.model_dump_json()}\n\n"
    head = b'data: {"id":"cmpl-0","object":"text_completion","created":0,"model":"m","choices":[{"index":0,"text":'

    def bytes_chunk():
        return head + (orjson.dumps(" tok") if orjson else json.dumps(" tok").encode()) + \
            b',"logprobs":null,"finish_reason":null}]}\n\n'
    per = {"model object + model_dump_json": best(model_chunk, 20000),
           "dict + json.dumps": best(lambda: "data: " + json.dumps({"id": "cmpl-0", "object": "text_completion",
                                     "created": 0, "model": "m", "choices": [{"index": 0, "text": " tok",
                                     "logprobs": None, "finish_reason": None}]}) + "\n\n", 20000),
           "fixed prefix + escaped text": best(bytes_chunk, 20000)}
    rate = a.streams * a.tok_per_s
    for k, v in per.items():
        print(f"chunk via {k:30s} {1e6 * v:7.2f} us; at {rate:.0f} chunks/s: {rate * v:.1%} of one core")
    acc = {"t": ""}

    def cumulative():
        acc["t"] = acc["t"] + " tok"
        return acc["t"][-4:]
    cum = _timed(cumulative, a.output_tokens)
    print(f"rebuilding the whole text per chunk over {a.output_tokens} tokens: {1e3 * cum:.2f} ms a request")


if __name__ == "__main__":
    main()
