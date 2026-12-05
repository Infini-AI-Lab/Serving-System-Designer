# Techniques: the engine's host path

Reference cards for the loop, the interpreter, the frontend and the process layout: looked up when a measurement
matches one, not the space of designs (a design no card holds is as valid). Entries other catalogs hold
(overlap scheduling, host synchronisations, per-step metadata on the device, several decode steps per pass, worker and
cadence flags, sorting-free sampling, removing unused generality) are not repeated: `techniques --signal step.busy`
lists them with these. None changes what the model computes; each can change timing and batch composition, so each
ends on `parity-check`. Scripts are in `skills/serving-runtime/scripts/` (the `scripts/` folder beside this page).

## Sampling deferred behind result processing
- signals: map.decode, step.busy, kernel.sampling, step.schedule_cpu
- stage: decode
- mechanism: the forward call returns logits and the sampler is launched later, after the previous step's result has
  been processed, with the token copy on a stream of its own. Result processing of step n-1 then overlaps the forward
  of step n on plain decode as it already does for a constrained request.
- where: `delay_sample_func` in managers/tp_worker.py (taken for grammar rows, or for every non-prefill batch when
  `SGLANG_ENABLE_DELAY_SAMPLE=1`; off by default, never with a speculative worker), `launch_batch_sample_if_needed` in
  managers/scheduler.py, which also releases the closure and the logits.
- measure: `process_batch_result` seconds labelled `none` in the stage clock (script; needs the device timer), gap ms a
  step from `roofline step` with the switch on and off at the same load. The number that must move: gap ms a step.
- bound: the decode share times the exposed part of result processing per step over the cycle.
- fails: speculative workers sample inside verify and never take this path; with overlap off nothing hides; the
  closure holds batch x vocabulary logits until it runs, so a change that keeps it longer leaks device memory.
- sources: https://github.com/sgl-project/sglang/pull/32637;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/tp_worker.py

```bash
# stage seconds by forward_overlap, ms per decode pass, scheduler/frontend/detokenizer cores, GPU time in forwards
# (server launched with --enable-metrics and SGLANG_ENABLE_METRICS_DEVICE_TIMER=1)
python3 skills/serving-runtime/scripts/stage_clock.py --url http://localhost:$PORT --window 60
```

## Result processing in arrays, not per row
- signals: map.decode, step.schedule_cpu, thread.scheduler, step.busy, hw.cpu_thread
- stage: host
- mechanism: after each step the loop visits every row in Python: append the token, test length, end tokens and stop
  strings (which decode text on the loop's thread), update time stats, build the stream message. Run the tests for
  all rows at once on the copied token array and visit in Python only the rows that end, reach a stream boundary or
  carry an option (logprobs, stop strings, a grammar). Engines with a compiled core do this pass in native code.
- where: `process_batch_result_decode` in managers/scheduler_components/batch_result_processor.py,
  `update_finish_state` and `_check_token_based_finish` / `_check_str_based_finish` in managers/schedule_batch.py,
  scheduler_components/output_streamer.py. Native versions: DeepInfer csrc/engine (`process_output.hpp`,
  `prepare_sample.cpp`); vLLM V1 updates a persistent batch with array operations.
- measure: the share of loop samples inside `process_batch_result` (script); its stage seconds per decode pass at two
  loads give the per-row slope h1.
- bound: the decode share times the exposed part of the per-row pass over the cycle; zero while the pass is shorter
  than the forward it runs beside.
- fails: rows with per-request options need the general path; a finish the fast path misses sends tokens past the end
  (compare the run's usage counts with the parent's); the stream message must still carry every token in order.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/scheduler_components/batch_result_processor.py;
  https://github.com/deepseek-ai/DeepInfer/tree/main/csrc/engine; https://vllm.ai/blog/2025-01-27-v1-alpha-release

```bash
python3 skills/serving-runtime/scripts/gil_summary.py /workspace/profile/sched.txt --rate 100 --duration 30 \
  --match 'process_batch_result' --match '_check_\w+_finish' --match 'output_streamer'
```

## Prefix match kept for waiting requests
- signals: map.warm_wait, step.schedule_cpu, thread.scheduler, run.ttft_p90
- stage: host
- mechanism: every scheduling pass matches each waiting request against the prefix tree again (`calc_priority` does
  it under FCFS too when the tree supports a fast match), and each match first concatenates the prompt and output
  arrays, a copy as long as the context. The cost is queue length times context length per pass, on the loop's thread.
  Keep the match with the request and redo it only when the tree changed on its path (an insert or eviction counter),
  or refresh only the head of the queue that admission will reach.
- where: `calc_priority` and `_compute_prefix_matches` in managers/schedule_policy.py; `match_kv_cache` and
  `_req_radix_key` in mem_cache/common.py; the boot line `Using the Python TreeCore: <reason>` says the tree walk
  itself fell back from the Rust core (mem_cache/unified_cache/tree_core_registry.py).
- measure: inclusive samples in `calc_priority` and `match_kv_cache` (gil_summary.py --match); `get_next_batch_to_run`
  seconds per pass from the stage clock against queued requests times prompt tokens (`log.queue`, `workload.py`).
- bound: exposed seconds of `get_next_batch_to_run` per step over the cycle, times the decode share; plus the wait it
  adds to warm turns in the queue.
- fails: a kept match can name KV evicted since, so admission must check again at allocation; a match also touches
  recency and can start a host-tier load, which must still happen once; a short queue leaves nothing to save.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/schedule_policy.py;
  https://arxiv.org/abs/2312.07104

## Token-id prompt ingest: parse and validate once
- signals: map.warm_wait, run.ttft_p90, thread.tokenizer, hw.cpu_thread
- stage: host
- mechanism: a prompt sent as token ids is a JSON list as long as the prompt, resent whole on every turn however much
  of it is cached. The frontend parses it (orjson), validates it element by element against the request model's union
  type, copies it into a typed array and encodes it for the scheduler, all on the event loop that writes every
  stream. Parse straight into a typed array with the type and range check in the same pass, or move ingest off the loop.
- where: `ORJSONRequest` and the `/v1/completions` route in entrypoints/http_server.py, `prompt` of `CompletionRequest`
  in entrypoints/openai/protocol.py, `array("q", input_ids)` in managers/tokenizer_manager.py, the request struct
  `TokenizedGenerateReqInput` in managers/io_struct.py.
- measure: the script at the traffic's p90 prompt length (`workload.py`), against the first-token time of warm turns
  and against the decode step; `py-spy` on the frontend process under traffic.
- bound: for first tokens, ingest ms over a warm turn's first-token time, times the warm-wait share; for streams,
  ingest ms times arrivals per second is the part of each second the loop writes no chunk.
- fails: short prompts and text prompts (there tokenization is the cost); malformed bodies must still be refused with
  the same error; the first-token tail is usually queue and prefill, so price this against them first.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/entrypoints/http_server.py;
  https://arxiv.org/abs/2603.22774

```bash
# run in the serving environment so it times the engine's own request and chunk models
python3 skills/serving-runtime/scripts/frontend_cost.py --prompt-tokens "$P90_PROMPT_TOKENS" --streams 32 --tok-per-s 50
```

## Frontend loop kept off the token path
- signals: run.decode_p10, thread.tokenizer, hw.cpu_thread, run.ttft_p90
- stage: host
- mechanism: tokens leave the scheduler once a step and cross the detokenizer and the frontend's event loop, one
  thread shared with parsing and every other stream; each chunk wakes a waiting coroutine, builds a meta-info dict and
  a response model. Remove the shared loop (frontend worker processes, or the compiled server that runs the API,
  tokenizer and detokenizer as threads inside the scheduler process), or shrink the per-chunk work (delta-only
  outputs, notifications batched before the loop yields). Other engines split the same way: vLLM moved its API
  server to its own process, TGI puts a Rust router in front of a Python model server.
- where: `tokenizer_worker_num`, `detokenizer_worker_num`, `batch_notify_size`, `incremental_streaming_output`
  (arg_groups/fields/serving.py; workers in managers/multi_tokenizer_mixin.py); `_handle_batch_output` in
  managers/tokenizer_manager.py; `SGLANG_RUST_SERVER` (rust_server/server.py, crate rust/sglang-server).
- measure: client inter-token time against C / E from the decode table (serving-decode); `py-spy` on the frontend
  process; its cores in the stage clock. It applies when streams are slower on the client than the step gives while
  the GPU is not waiting.
- bound: the decode share times (client inter-token time minus C / E) over client inter-token time, after the stall
  behind prefill is taken out of that difference.
- fails: the compiled server refuses some request features and is built from source when no wheel carries it
  (`SGLANG_RUST_BUILD_MODE`): read its checks, since the behaviour tests send other shapes than the traffic; more
  workers on few cores take the scheduler's core; delta-only output must give the same concatenated text.
- sources: https://github.com/sgl-project/sglang/pull/32872; https://vllm.ai/blog/2024-09-05-perf-update;
  https://huggingface.co/docs/text-generation-inference/en/architecture

## Detokenizer with a stateful decode stream per request
- signals: thread.tokenizer, run.decode_p10, hw.cpu_thread
- stage: host
- mechanism: each step the detokenizer decodes, for every row, two id windows (the surrounding context and the new
  tokens) and keeps the difference; that is two tokenizer calls and list slicing per row per step in Python. A
  stateful decoder per request (the tokenizers library's `DecodeStream`, stepped with one id) does one native call per
  token and holds the byte state of an incomplete character itself.
- where: `_decode_batch_token_id_output` and `_grouped_batch_decode` in managers/detokenizer_manager.py; the switch
  `disable_tokenizer_batch_decode`; vLLM's `FastIncrementalDetokenizer` (vllm/v1/engine/detokenizer.py) is the pattern.
- measure: the detokenizer's cores (`sglang:process_cpu_seconds_total{component="detokenizer"}`, host_cpu.py) near
  one at the served batch, and `py-spy` frames in `_decode_batch_token_id_output`.
- bound: only while the detokenizer is the busiest thread: the stream lag it adds (client inter-token time minus the
  step) times the decode share; nothing while it runs under a core.
- fails: text must equal the parent's byte for byte, special tokens and spaces between them included (they are
  per-request options); a stream that hits an invalid prefix has to be rebuilt, as vLLM's `_protected_step` does.
- sources: https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/detokenizer.py;
  https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/managers/detokenizer_manager.py

## Threads that share the scheduler's interpreter lock
- signals: map.decode, thread.scheduler, step.schedule_cpu, hw.cpu_thread, step.busy
- stage: host
- mechanism: one thread of a process runs Python at a time, and a thread that wants the lock waits up to the switch
  interval (`sys.getswitchinterval()`, 5 ms by default) while another runs Python. Threads in the scheduler process
  (storage-tier prefetch and backup, the watchdog, metrics publishers) stretch every stage they cut into. Keep their
  Python short around calls that release the lock, wake them rarely, lower the switch interval in that process, or
  move them to a process. Copies between device and host-tier pools run on the loop's own thread (serving-cache).
- where: `_start_storage_threads` in managers/cache_controller.py; utils/watchdog.py;
  observability/forward_pass_metrics.py; the loop is `event_loop_overlap` in managers/scheduler.py.
- measure: lock-holding samples by thread (script); gap ms a step with the storage tier on and off at the same load.
- bound: the other threads' share of lock-holding samples times the exposed host time of a step.
- fails: copies and I/O already release the lock, and then the share is small; a shorter switch interval adds
  hand-offs to every thread; waking a backup thread less often lets a prefix be evicted before its copy exists.
- sources: https://github.com/benfred/py-spy; https://docs.python.org/3/glossary.html;
  https://docs.python.org/3/library/sys.html

```bash
P=$(pgrep -f '[s]glang::scheduler' | head -1)
py-spy record --pid $P --duration 30 --rate 100 --gil --threads --format raw -o /workspace/profile/gil.txt
python3 skills/serving-runtime/scripts/gil_summary.py /workspace/profile/gil.txt --rate 100 --duration 30
```

## Collector pauses kept out of the loop
- signals: run.decode_p10, step.schedule_cpu, thread.scheduler, run.ttft_p90
- stage: host
- mechanism: the cycle collector stops the thread that triggers it for a time that grows with the objects it tracks,
  and a serving process tracks millions (requests, token lists, tree nodes). Freezing the heap after warmup takes
  long-lived objects out of its reach; arrays in place of lists of objects lower how often it runs; a collect and
  refreeze placed in idle moments keeps full passes, and frozen heap growth, out of busy steps.
- where: `_freeze_gc_after_server_warmup` and `/freeze_gc` in entrypoints/http_server.py (the frontend forwards it to
  the scheduler, which forwards it to the detokenizer; `freeze_gc` in utils/common.py freezes without collecting
  first); `gc_threshold` is applied in entrypoints/engine.py, in the launch process only, since children are spawned;
  `maybe_sleep_on_idle` in managers/scheduler.py is where an idle refreeze would go. Upstream added it after this
  build (`--gc-freeze-on-idle-secs`, utils/gc_utils.py): a patch here.
- measure: the script over a log of a run launched with `SGLANG_LOG_GC=1` (scheduler) and
  `--gc-warning-threshold-secs` (frontend only); step time p99 against p50 in decode-only windows.
- bound: pause seconds over stream seconds; it acts on the slow tail of stream speed more than on the mean.
- fails: a freeze before the heap settles pins garbage, so collect first; objects made after the freeze are tracked
  again; with the collector off, cycles leak over a long run; logging every collection is itself loop work.
- sources: https://docs.python.org/3/library/gc.html; https://github.com/sgl-project/sglang/pull/50883

```bash
# a diagnostic relaunch on a repeat run, never a judged one; then read the server's log
SGLANG_LOG_GC=1 SERVE_EXTRA_ARGS="--gc-warning-threshold-secs 0.01" ./serve.sh
python3 skills/serving-runtime/scripts/gc_pauses.py "$SERVER_LOG" --min 0.005
```

## Cores, quota and thread pools for the serving processes
- signals: map.decode, hw.cpu_thread, step.busy, thread.scheduler, thread.tokenizer
- stage: host
- mechanism: the loop is one thread and runs at one core's speed. A CPU quota stops every thread of the container in
  bursts; pools sized to the machine's cores oversubscribe a small container; the frontend, the detokenizer and the
  traffic client can land on the scheduler's core; an idle loop polls at a full core. Give the scheduler thread a core
  of its own on the GPU's NUMA node, size the pools to the cores that remain, and read the throttle counters.
- where: `numa_node` and `sleep_on_idle` (arg_groups/fields/device.py), `SGLANG_AUTO_NUMA_BIND` and
  `numa_bind_to_node` (utils/numa_utils.py); `torch.set_num_threads(1)` in `load_model` (model_executor/model_runner.py);
  `TOKENIZERS_PARALLELISM` set in managers/tokenizer_manager.py; `_partition_cores` in rust_server/config.py.
- measure: the script around a full-window traffic run: cgroup throttled share, cores per thread, involuntary switches on the
  scheduler thread; `hw.cpu_thread` in `roofline run`; gap ms a step with and without the pinning at the same load.
- bound: for a quota, throttled seconds over wall seconds times the decode share; for contention, the gap difference.
- fails: with spare cores and no quota it is nothing; `nproc` and affinity do not show the quota (read cpu.max);
  pinning onto a core another tenant uses is worse than not pinning; acceptance may give a different CPU allowance.
- sources: https://arxiv.org/abs/2603.22774; https://arxiv.org/abs/2603.12465;
  https://docs.kernel.org/admin-guide/cgroup-v2.html

```bash
S=skills/serving-runtime/scripts
python3 $S/host_cpu.py snap > /workspace/profile/cpu0.json     # before the traffic run
python3 $S/host_cpu.py snap > /workspace/profile/cpu1.json     # after it
python3 $S/host_cpu.py diff /workspace/profile/cpu0.json /workspace/profile/cpu1.json
```

## Two engine processes on one device
- signals: map.decode, step.busy, hw.cpu_thread, hw.decode_step, log.kv_pool
- stage: host
- mechanism: when a step is bound by the host or by launch latency and not by bytes, one loop cannot fill the GPU.
  Two engine processes on the device, each with its own loop and half the lanes, interleave their kernels; a
  cache-aware router in front keeps a session on one process so its prefix stays cached there.
- where: the launch script (two servers on two ports with the memory fraction split, and the device's multi-process
  service so the two contexts run together instead of time-slicing); the router (`sgl-model-gateway`, policy `cache_aware`).
- measure: in `roofline run`, room far above 1 in the decode table with GPU busy under 1 at the served batch
  (`hw.decode_step`, `step.busy`); weights a small part of device memory (`machine`); pools not binding.
- bound: at most a doubling of the host-bound part: the decode share times (1 - busy); nothing at the byte floor.
- fails: the weights load twice and the KV and state pools halve, so thrash and state slots bind sooner; two
  processes each read every weight for half the rows, slower wherever the step is bandwidth bound; the router is one
  more hop, and the behaviour tests must pass through it.
- sources: https://lmsys.org/blog/2024-12-04-sglang-v0-4/; https://docs.sglang.io/docs/advanced_features/sgl_model_gateway;
  https://docs.nvidia.com/deploy/mps/index.html

## Grammar mask computed beside the forward
- signals: map.decode, step.busy, kernel.sampling, thread.scheduler
- stage: host
- mechanism: a request with a response format or a constrained tool schema needs a vocabulary mask each token,
  computed on the CPU from the grammar state after the previous token: serial host time per constrained row, and
  under speculation a synchronisation (`is_disable_overlap_for_batch` turns overlap off for that step). Advance the
  grammar and fill the mask while the forward runs, cache compiled grammars by schema, fill all rows in one call.
- where: constrained/ (`grammar_manager.py` and the backends), `update_regex_vocab_mask` in
  sampling/sampling_batch_info.py, `grammar_needs_sync` and `_advance_pending_grammar` in managers/scheduler.py.
- measure: first whether the traffic sends a constraint at all (grep the generator for a response format, schema,
  regex or tool choice); then `py-spy` frames in the grammar backend and the gap of steps with constrained rows.
- bound: the exposed mask time of a step over the cycle, times the decode share of constrained requests.
- fails: traffic without constraints never runs the path; a mask built from a stale state admits a token the grammar
  forbids, so the advance must see every committed token, all accepted tokens of a speculative step included.
- sources: https://arxiv.org/abs/2411.15100; https://docs.sglang.io/docs/advanced_features/structured_outputs

## Stream parsers that consume only the new text
- signals: run.decode_p10, thread.tokenizer, hw.cpu_thread
- stage: host
- mechanism: with server-side tool-call or reasoning parsing, every streamed chunk passes through a parser on the
  frontend's loop. One that rescans the accumulated text per chunk costs time quadratic in the answer's length; one
  that keeps its position and consumes only the new text is linear. Several tokens per chunk divide the calls.
- where: `parse_streaming_increment` in function_call/base_format_detector.py and the per-format detectors,
  `parse_stream_chunk` in function_call/function_call_parser.py, parser/reasoning_parser.py,
  entrypoints/openai/serving_chat.py.
- measure: whether the launch names a parser and the traffic uses the chat route with tools; then `py-spy` on the
  frontend: the share of samples in parser frames, and whether it grows with output length.
- bound: the frontend's lag part of stream time times the parser's share of the frontend's samples.
- fails: traffic on the completions route, or parsed by the client, never reaches it; changed chunk boundaries can
  change how a partial tag is emitted, so the concatenated text and the parsed calls must equal the parent's.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/function_call/base_format_detector.py;
  https://docs.sglang.io/docs/advanced_features/tool_parser
