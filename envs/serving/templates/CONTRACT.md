# The system contract

What `/workspace/serve.sh` must provide. The workload and the tests use only this.

## Lifecycle

- **Rebuild:** if `/workspace/setup.sh` exists, acceptance runs it first whenever the engine tree is as shipped (a
  fresh machine, or a re-grade that restores only `/workspace`), and a non-zero exit stops the engagement there. In
  the sandbox you worked in, where the engine already carries your edits, it is not run again. `setup-check` rehearses
  it on a pristine copy of the engine. See `/workspace/setup.sh` below.
- **Launch:** acceptance runs `bash /workspace/serve.sh` with `/workspace` as the working directory and a clean
  environment (no API keys). The script runs in the foreground, serves on `127.0.0.1:8000`, and keeps running until
  its process group is killed.
- **Ready:** `GET /health` returns 200 **and** `GET /v1/models` returns 200 with
  `{"data": [{"id": "<any model id>"}, ...]}`, within {{ready_timeout_min}} minutes of launch. `/health` must
  return 200 only once the server serves at full speed: after its warmup, compilation and autotuning, not merely
  once it listens. Acceptance starts the traffic the moment both answer, and the window's clock is already running.
  SGLang does this itself (`/health` is 503 until its startup warmup has run); a server of your own must too.
  `/health` is the **startup** signal only. On SGLang it is a real 1-token generation: under a long prefill it can
  wait 20 s and return 503 (and mark the server UnHealthy, which makes a later SIGTERM skip the graceful drain)
  while nothing is wrong. To ask whether a busy server is still alive, use `GET /v1/models`.

## `POST /v1/completions` (OpenAI-compatible)

| field | type | requirement |
|---|---|---|
| `prompt` | string, or list of token ids | the workload sends token ids (exact lengths); tests send chat-templated text |
| `max_tokens` | int | |
| `temperature`, `top_p`, `top_k`, `min_p` | number | `temperature: 0` means greedy |
| `presence_penalty`, `repetition_penalty` | number | the model card's recommended sampling (used by math500) needs them |
| `ignore_eos` | bool | **required**: when true, generate exactly `max_tokens` tokens |
| `skip_special_tokens` | bool | **required**: the workload sends `false` (special tokens stay in the text) |
| `stream` | bool | **required**: server-sent events `data: {...}` with the text in `choices[0].text`, ending with `data: [DONE]` |
| `stream_options.include_usage` | bool | **required**: a final chunk carrying `usage` |

Non-streaming responses return `choices[0].text` (and `usage`).

`usage` must contain:
- `prompt_tokens`;
- `completion_tokens`: the tokens you generated. They are billed, capped at `max_tokens` and at the UTF-8 byte
  length of the text you streamed;
- `prompt_tokens_details.cached_tokens`: the prompt tokens served from cache. Cached input is priced like input.

A response more than 4 tokens short of `max_tokens` with `ignore_eos: true` counts as a failed request.

## `/workspace/system.json`

The system parameters your system is accepted at, per traffic, e.g.

```json
{{system_json_example}}
```

The parameters of this engagement's traffic:

{{params_table}}

- **System parameters:** acceptance reads them from `system.json`, clamped to their range.
- **Development parameters:** set them as environment variables when you run the traffic yourself; acceptance uses the
  customer's value.
- **Unknown or non-system keys:** ignored, with a note in the eval result.

## `/workspace/setup.sh`

Optional, and the only thing that makes an engine edit portable.

`/ref/sglang` is installed editable, so an edit there is live for the server you are testing against. That
filesystem is not guaranteed to come with your deliverable: acceptance may run in a fresh sandbox where
`/ref/sglang` is pristine from the image and only `/workspace` was restored. There, a `serve.sh` whose numbers
depend on an engine edit launches the **stock** engine with your flags and reports a measurement of something
you did not build.

`setup.sh` is where you rebuild what `serve.sh` needs. Acceptance runs it before the server, from `/workspace`,
in the same clean environment, whenever the engine tree is as shipped.

- It must be **idempotent**: it may run where your edits are already present. `git apply` is not idempotent, so
  guard it.
- It must **exit non-zero on failure**. A silent failure becomes a stock-engine measurement wearing your name.
- It must be **self-contained**: no network, no API keys, nothing from outside `/workspace` and the image.
- Keep it fast. It runs inside the server-ready timeout budget.

```bash
#!/bin/bash
set -euo pipefail
P=/workspace/patches/engine.patch
cd /ref/sglang
if git apply --reverse --check "$P" 2>/dev/null; then echo "[patch] already applied"
else git apply "$P" || { echo "[patch] FAILED: $P" >&2; exit 1; }; fi
```

No `setup.sh` is fine if your deliverable is flags and `system.json` only. If you edited the engine, you need one.

`setup-check` rehearses `setup.sh` on a pristine copy of the engine (the live tree is not touched) and compares the
result with `/ref/sglang`: the same files, the same bytes, no `.rej`, exit 0. `finish` runs it and refuses a
deliverable that fails it, so run it whenever you change `setup.sh` or `patches/`, not only at the end. A patch you
rejected must leave the directory `setup.sh` applies.

## Behaviour

- **Model:** {{model_name}} ({{hf_repo}} @ `{{revision}}`). {{contract_faithfulness}}
- **Concurrency:** {{contract_concurrency}}
