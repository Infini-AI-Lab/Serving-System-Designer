---
name: serving-engagement
description: "Load before your first change (the harness asks once), and again when a change lands and you need the next move or a launch number: how to spend a multi-hour budget (time.md), the working contract and REPORT.md (method.md), the config sprint (every stock launch lever: the parallel layout on more than one GPU, memory fraction, state pool, running cap, chunk size, interleave flags, decode and prefill graph lists, backends, schedule and eviction policy, host tier, speculative depth, stream interval and workers, overlap, boot and warmup) and how to choose each value from a boot log and a filed run (`scripts/config_sprint.py`, techniques.md), which signal each lever moves, the tools on your PATH, and the three rules that decided past outcomes."
---

# Running a serving engagement

You have hours, a GPU, one model, one traffic distribution and one SLO. Income is not capped and there is no target to
reach; what you are spending is the clock. Income per GPU-hour is tokens served at a load that passes the gate, so every
change pays through one of three things: more load fits (throughput at load), each request finishes its first token
sooner (TTFT), or each token streams faster (per-token latency). The config layer sets numbers the engine already
exposes; the engine layer changes what the engine does. Both are measured the same way.

cost: about 6k tokens to read; `config_sprint.py` reads files, no GPU; time.md and method.md beside it are read once.
skip when: you have read it in this engagement and know your next design and the measurement that tests it.

**Read [time.md](time.md) now.** The **serving-plan** skill is already loaded: it is the only place for ideas, facts,
steps and designs, and for how to choose, test and close them; this skill does not restate it. The workflow in your
instructions (CLAUDE.md) says what each phase does, which subagent it starts and which skill it loads: load each one at
its phase, not all at the start. The next step itself is the one `explore next` names.

**How to judge a design comes from `designs.md`**, the design families beside serving-plan (`{{cli:skills_dir}}serving-plan/designs.md`):
it maps what a measurement shows to the designs that address it, by layer. Open it when a profile or `roofline run` is
filed, and when a run shows no gain. The config layer's catalog is `techniques.md` beside this page: every stock launch
lever, what it does in the engine's code, and how to choose its value from a measurement (`techniques --skill
serving-engagement`; `techniques --signal <id>` finds the entries of every skill that move a measured loss).

## The tools, on your PATH

Each lives with the skill that documents it: `explore` (the design manager, your only plan and record) in serving-plan; `roofline` (what
this machine sustains; `roofline run` reads a run against it), `profile-traffic` (a trace of a repeat run) and `sweep`
(launch variants measured back to back, unattended) in serving-measurement; `kbench` (one kernel at the served shapes) in
serving-kernels; `machine` (what the GPU, checkpoint and engine are) and `workload.py RESULT_DIR` (demand, in-flight
concurrency, which gate binds) in serving-fundamentals; `refs` and `prsearch` (the related projects' code and pull
requests) in serving-research. `precision-check` (the server runs at the task's precision) and `setup-check` (`setup.sh`
on a pristine engine) gate `finish`. This skill adds `skills/serving-engagement/scripts/config_sprint.py`.

## The record you owe

`explore` is your only record: what you do (`now`), might do (`idea`), establish (`fact`), see fail (`fail`) and choose
(`log`), and every traffic result. Keep no other plan or notes file. At the end, write `REPORT.md` from the design
manager; it is the deliverable's report, not a notebook. [method.md](method.md) has the contract and the shape that has
worked. Keep each note to one to three sentences (at most 85 words / 600 characters) with a measurement/finding ID or
source path; a hypothesis may say it is unmeasured. State why you chose, revised, completed or rejected a plan; do not
write an essay or repeat the underlying measurements. Batch related updates in one Bash call. `explore effort` reports
tool latency and command volume; the tool-time target is 1%, and a budget notice is a reminder to shorten notes and
return to engineering, not a request for another report.

## The three things that decide the outcome

**Spend the budget, and all of it.** The engagement runs to the deadline. Choose designs on their evidence: the
profile, the engine's code on the loss's path and `explore next`'s options. A paper estimate can be wrong either way, too high or several times too low
(records: `explore examples estimate --layer process`), so a price is not a verdict, and a kernel estimate or a literature verdict is not a test of a design. Search on one
paired seed (the same command, parent and change, on the same seed): a change that beats the best by more than the
repeat spread becomes the base, hedged once on the heaviest held-out dev seed, and the finish phase confirms what ships;
never skip a change because it looks small. A gain that holds across seeds is worth keeping, and several multiply. Never
drop a design because you think it cannot be finished in the time left: build the smallest part that does real work and
measure it. A limit measured on a configuration you have since improved is not a limit of the one you hold: measure it
again before you stop on it.

**A config sprint, then the engine.** Config (flags, memory split, host tier, stock backends and kernel configs, load)
pays first and most, and levels off within a few runs: run it at once as three unattended `sweep`s (below, "The
sprint's starting set"), screened (each variant on a short window, then the best whole), and be done within the
sprint (when it ends: your goal; what `explore` takes after it: your always-on page). From the first run on, your own attention is on the engine, where the decision that costs you
lives (`explore map`, `roofline run`): the scheduling and admission policy, the memory split, the batch-building loop,
the attention or decode path, the draft head. You are the lead engineer: build the design on the critical path yourself,
give independent ones to builders, and integrate one change at a time. A path that stopped paying is left for one that
has not been tried: the `reviewer` subagent reads the record after three runs of a change in a row with no gain
(repeats and other seeds not counted), and says so. A flag run tests no cache, scheduler or speculative design; only a run of a changed engine does. Every part of
the model stays at the precision the task gives it. **Expect the engagement to end in something built here, not in a
list of flag values.** What paid and failed in earlier engagements, with the measurement that shows when each applies, is in the records
(`explore examples --signal ID`, `explore negatives WORDS`), a reference for when your measurement matches an entry; how
whole engagements won and lost their hours is the records' [patterns.md](../../records/patterns.md): look a pattern up
when your record shows its measurement (the reviewer reads it against your record).

**Validate the way you are graded.** A load measured over two minutes, or a configuration whose behaviour tests
never ran, can get a reward of zero (records: `explore examples --signal run.ttft_p90`). A full-window run at the
load you declare, against a freshly started server, with the behaviour tests against that same configuration — or the
number is a guess. The load to declare is the highest that meets the SLO, not the saturated point above it where
throughput looks steady because every request is late. Run the tests right after a traffic run, as acceptance does:
a server that has just been loaded can fail tests an idle one passes. Capture greedy reference outputs before the
first change to numerics, caching or speculation, and diff after each.

## The config layer: what a launch number does

The engine resolves every launch number at boot, and most defaults are guesses from device memory, not from the traffic
(`arg_groups/memory_hook.py:handle_gpu_memory_settings`). What each one controls:

- **Memory.** Device memory = weights + KV pool + state pool (hybrid models) + draft pools + graph buffers + activations.
  The pools get what is free after the weights minus (free before loading) x (1 - `mem_fraction_static`)
  (`kv_cache_configurator.py:_profile_available_bytes`). A hybrid model splits the pool by `mamba_full_memory_ratio`;
  each running request holds state slots, so the state pool can cap concurrency while KV sits free.
- **Admission.** A request is admitted when its prompt fits and every running request's remaining output is reserved:
  in full (up to `SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION`) for a fixed-length request, scaled by a decaying ratio and
  `schedule_conservativeness` otherwise. `max_running_requests` caps the batch; unset under EAGLE-family speculation it
  becomes 48 (`_handle_eagle_family`), and the decode graph list follows the cap.
- **The step.** Each forward is a prefill chunk (`chunked_prefill_size` tokens at most), a decode or verify batch (a
  replayed graph per batch size from `cuda_graph_bs_decode`), or both when `enable_mixed_chunk` mixes them. A chunk
  co-batched with decode makes every decoding row wait for it; a batch between captured sizes pads to the next one.
- **The loop.** The overlap scheduler runs host work for step n-1 while step n computes; some boot rules turn it off
  (serving-runtime's page has the list). Tokenizer, detokenizer and HTTP run in other processes; `stream_interval`
  sets how many tokens each message carries.
- **The boot.** Weight load, kernel autotune, graph capture and warmup run at every start, inside the clock and once per
  sweep variant; `Engine startup timings (s):` and the boot lines time them.

## The sprint's starting set

The levers to screen first on a hybrid model (attention layers with recurrent-state layers: GDN or Mamba) served by
SGLang, with the values worth a screen each. Every one is a stock flag of the served engine (`launch_server --help`);
on a model without recurrent layers the three state levers do not apply. More is allowed: a lever this page lists above
(the host tier, the decode graph list, mixed chunks, the stream interval, speculative depth) goes in when the profile
points at it, and `scripts/config_sprint.py` reads the boot log for the values that fit this GPU. On a machine with
more than one GPU the layout comes first: how the GPUs split the model and the traffic sets the pool, the step and the
schedulers every other lever is screened on (techniques.md, "Parallel layout across GPUs").

| lever | screen | what it moves |
|---|---|---|
| `--attention-backend` | flashinfer, fa3 | the attention kernels of prefill and decode |
| `--mem-fraction-static` | 0.75, 0.80, 0.85, 0.90, 0.93 | how much device memory the pools get: KV and state slots against activations |
| `--chunked-prefill-size` | 8192, 16384, 32768 | how long a prefill chunk stalls the decoding rows beside it |
| `--schedule-policy` | fcfs, lpm | admission order; lpm admits the longest cached prefix first |
| `--max-running-requests` | 12, 24, 48 | the running cap, and the decode graph sizes that follow it |
| `--mamba-radix-cache-strategy` | no_buffer, extra_buffer | whether recurrent-state checkpoints are kept for prefix reuse |
| `--max-mamba-cache-size` | 96, 160, 256 | state slots: the concurrency the state pool allows |
| `--mamba-full-memory-ratio` | 0.2, 0.4, 0.6 | mamba-state / full-KV pool ratio (default 0.9); lower gives long-context KV more room |
| `--disable-prefill-cuda-graph` | off, on | graph replay of prefill against eager prefill |
| the load (`c=N`) | 1 to 16 | the load the traffic tool offers: the highest that meets the SLO is the load you declare |
| the parallel layout (more than one GPU) | tensor-parallel over all GPUs; one replica per GPU (`--dp-size`, or servers behind a prefix-affine router); pipeline or expert parallel where the model's shape suits it | the link cost per step against the pool per replica and the number of schedulers |

**Three screened sweeps, about fifteen screens, inside the sprint** (a fourth, the layout, first on more than one GPU). One lever at a time from the best so far: a
`sweep` of three variants or more screens each on a short window and runs the best whole, and the next sweep starts
from it.
0. Layout, on more than one GPU only: the layouts the three measurements keep (the GPU links from `roofline`, the pool
   one replica gets after the whole weights, the scheduler balance across replicas), each a variant; the memory sweep
   then runs on the layout that won, since a layout moves every pool.
1. Memory: `--mem-fraction-static`, then `--mamba-full-memory-ratio` and `--max-mamba-cache-size` (where the state pool
   or the KV pool binds: the boot log and `explore map` say which).
2. Admission and load: `--max-running-requests` with the load (`c=N` changes no launch, so it costs no boot),
   `--schedule-policy`, `--mamba-radix-cache-strategy`.
3. The step: `--chunked-prefill-size`, `--attention-backend`, `--disable-prefill-cuda-graph`.

A value that breaks the boot, the precision check or the SLO is out; one that ties the best is not kept. Then the
sprint ends where `explore` says, and the engine is the work.

**The load step: the configuration follows the engine.** After each design that sets a new best (built in the engine or
switched on at launch), `explore loadstep` names one screened sweep around it: the run as it is, the load ±25%, and the
launch levers the engine changes moved since they were last screened, read from the two runs' boot logs: the memory
fraction and the state slots when the KV pool, the state cache or the free memory moved (the slots follow their measured
use), and the running cap when the running requests reach it. Each variant screens on a short window and only the winner
runs whole, so the step costs one full-window run. A paired check already registered against the new best runs first.

**A step that changes capacity moves the load, whether or not it won at the old one.** A larger KV or state pool, a
host tier, memory freed by a smaller graph set, or another parallel layout changes how many sessions fit before the pool
evicts what returning turns need. At the load it was measured at, such a step can tie, because the pool was not what
bound there; where it pays is the load it makes room for. So after a capacity change, read its run at its load before
the next design: pool pressure (`log.kv_pool` p95, `log.state_pool`, the host tier's share of hits), tokens re-prefilled
after a cached prefix (`map.thrash_tokens`), and queueing (`log.queue`, `run.ttft_p90`). A pool with headroom and no queue
says the load sits below the new knee: step it up (`explore loadstep`, the load +25%) and read the same numbers again.
A full pool with a growing queue says it is past it. Re-find the load once per capacity change, and declare the load
the measured knee supports, not the one chosen before the change.

## From a measured signal to the lever

| what the measurement shows | where it shows | lever (techniques.md entry) | the number that must move |
|---|---|---|---|
| GPU memory unused at the run's peak; `log.kv_pool` near 1 or `cache.capacity_loss` large | `nvidia-smi` through a full-window run; `roofline run` | Static memory fraction and the pool budget | pool tokens on the boot line; `map.thrash_tokens` |
| `mamba usage` near 1, KV far below, queue at the cap; boot line `capped to N by the mamba state cache` | decode lines | Recurrent-state pool and its cache strategy | `log.state_pool`, `map.warm_wait` |
| batch at the cap with `#queue-req` > 0, pools free | decode lines; `workload.py` in-flight | Running-request cap and admission reserve | `log.queue`, income at the same load |
| `KV cache pool is full. Retract requests` | server log | the same entry, the other way; or more pool | `log.retractions` to 0 |
| income still rising with load, tails flat | the load ladder | Offered load from the knee of the SLO curve | income at the highest passing load |
| prefill batches fill the chunk; `run.decode_p10` low while long prompts arrive | prefill lines; `explore map` | Chunked prefill size; Prefill and decode interleave flags | `run.decode_p10` against `run.ttft_p90` |
| `cuda graph: False` on decode lines, or batches between captured sizes | decode lines, capture line | Decode CUDA graph batch list | `log.graph_share`, `step.decode_ms` |
| short warm extends launch-bound; prefill graph disabled at boot | boot line, `step.small_kernels` | Prefill and extend graphs | warm prefill step time |
| one kernel family dominates a stage | `profile-traffic`, `kbench` | Attention, linear-attention, MoE and sampling backends | that kernel's ms per step |
| cached requests wait behind cold ones | `map.warm_wait` vs `map.cold_prefill` | Scheduling-policy flags | `map.warm_wait` |
| hit-rate loss is policy, not capacity | `roofline run` cache split | Radix cache, page size and eviction policy flags | `cache.policy_loss` |
| capacity loss large, reload cheaper than recompute | `roofline run`, `machine` | Host cache tier flags | `cache.capacity_loss` |
| accept length vs step time off its best depth | decode lines, one launch per depth | Speculative decoding launch parameters | E/T at the served batch |
| tokenizer or detokenizer the busiest thread | `roofline run` (`hw.cpu_thread`), `py-spy` | Tokenizer, detokenizer and stream interval | `step.busy`, `thread.tokenizer` |
| GPU idle between decode steps, scheduler near a core | `step.busy`, boot `overlap` lines | Overlap scheduling and the receive interval | `step.busy` |
| boots that take a large share of each sweep variant | boot timestamps | Boot, autotune and warmup settings | seconds to ready |
| more than one GPU: all-reduce a large share of the step, or the pool per replica short of the working set, or replicas unbalanced | `roofline` GPU links, `nvidia-smi topo -m`, boot log per replica, each replica's decode lines | Parallel layout across GPUs | income at the same load, `run.decode_p10`, `run.cache_hit` |

`python3 skills/serving-engagement/scripts/config_sprint.py --log SERVER_LOG --result RESULT_DIR [--mem-csv mem.csv]
[--prefill-tok-s R]` prints each row's measurement from one boot log and one filed run, the engine's rule for the
default, and candidate values; its `read` section names which rows apply. A candidate value is one `sweep` variant, never a
setting shipped untested.

## What a start costs, and what shortens it

Every server start is paid in the engagement's clock and on the GPU: each sweep variant, each load step, each relaunch
after a patch. Measure where a cold start spends its time before shortening it, from the server log alone:
`Engine startup timings (s):` splits it into `load_weight`, the KV allocation, `cuda_graph={...}` per captured kind
(prefill, decode, verify, draft) and the scheduler's whole start; `Load weight begin`/`end`, the autotune lines and each
`Capture ... graph end. elapsed=` time the phases inside it, and `fired up and ready` ends it (`config_sprint.py` prints
the phases). Compare the first start of a launch with the second: the seconds that shrank were compiles a cache
kept; the seconds that did not are weights, allocation and capture itself.

The levers below shorten a start without changing what is served; each has the measurement that shows it worked.
- **Do not restart for a run of the same launch.** A load step, another seed or a repeat on the same engine, serve.sh,
  environment and flags runs on the server already up, its prefix cache flushed first: `sweep` does this by itself
  (the run's record says "warm", and `server_start.json` in its run directory), and restarts for any changed flag or
  engine, for the first run of a launch and for a sprint's full-window record run. Measured by: the warm run's income and
  tails against a fresh run of the same launch on the same seed, once; a gap beyond the run-to-run spread means
  something outlived the flush (a warm cache tier, a learned estimate), and those runs go fresh (`sweep --fresh`).
- **Keep the compiles.** Triton, Inductor, FlashInfer and SGLang JIT kernels, DeepGEMM and the autotune results are
  cached on disk; the harness points them all at one directory (`SGLANG_CACHE_DIR` and the variables beside it in the
  environment), so a second start loads what the first compiled. Measured by: the compile and autotune phases of the
  second start's boot log against the first's; the same seconds both times mean the cache is not kept (a path the
  container drops, a recorded GPU or library version that differs, a changed kernel source, which rebuilds by design).
- **Capture only the batch sizes the load reaches.** Capture time grows with every graph size in the list
  (`--cuda-graph-bs-decode`, `--cuda-graph-max-bs-decode`, and their prefill counterparts). Measured by: the running
  requests per decode line at the declared load (`config_sprint.py`'s `running_p50_p90_max`, and its candidate list)
  against the captured list, and the capture seconds per kind on the boot line; after the change, the share of decode
  lines with `cuda graph: False` and the padded rows per step must not rise, or the start was bought with step time.
- **Weights are bounded by the read.** `load_weight` against the checkpoint size over `roofline`'s measured checkpoint
  read rate says whether the disk or the host's page cache served it; a second start that is not faster was read from
  disk again. Nothing here changes a weight: a different checkpoint format or precision is not a start lever.

## Pricing a lever before its run

Each bound below takes numbers from your own run; use it to order the sprint's variants, not to skip one.

- **Memory.** Room = total - measured peak. Extra pool tokens = (room - margin) x KV tokens per GB (pool tokens / pool
  GB, both on the boot lines). Example: 8 GB of room, a 2 GB margin and 250k tokens per GB give about 1.5 million more
  tokens; if the working set already fits (`log.kv_pool` p95 well under 1, `cache.capacity_loss` near zero) they earn
  nothing, and if `cache.capacity_loss` is 6 hit-rate points the gain is at most those points x prompt tokens x the cost
  of a prefilled token.
- **Cap.** The most a higher cap adds is the queued share of request time at the cap. A cap above the offered
  in-flight peak never binds: if the run's records show at most 30 requests in flight, a cap of 24 can bind and one of
  40 cannot.
- **Chunk.** A prefill chunk run between decode steps (or mixed into one) holds every decoding row for about chunk /
  prefill rate: 8192 tokens at 20k tokens/s is 0.41 s. A stream of 500 tokens at 30 ms a step takes 15 s; each chunk
  it waits through adds 0.41 s, so k chunks cut its speed to 15 / (15 + 0.41 k) of what it was. Compare with the stream SLO's percentile; halving the chunk halves the stall and doubles the
  steps a long prompt takes (TTFT).
- **Graphs.** Padding costs (step time at the captured size - step time at the true size) x the share of padded steps;
  an eager step costs its launch overhead, measured by `roofline step`. Zero when `log.graph_share` is near 100% and
  the batches sit on captured sizes.
- **Boot.** Boot minutes x variants left. A ten-minute boot over six sweep variants is an hour of GPU; a cache that
  survives restarts (autotune, compiled kernels) is paid once.
- **Load.** Income scales with served tokens until the knee; past it, measured income at the higher load is the only
  number, since the tails, not the mean, decide the gate.

## How other engines expose the same levers

| lever | vLLM | TensorRT-LLM | TGI | LMDeploy | llama.cpp server |
|---|---|---|---|---|---|
| memory for the pool | `--gpu-memory-utilization` | `KvCacheConfig.free_gpu_memory_fraction` | `--max-batch-total-tokens` (fit to remaining memory) | `cache_max_entry_count` | `-c` context |
| running cap | `--max-num-seqs` | `max_batch_size` (sweep it) | derived from the token budget | `max_batch_size` | `-np` slots |
| tokens per step | `--max-num-batched-tokens` (small favours inter-token latency, large TTFT) | `max_num_tokens` with context chunking | `--max-batch-prefill-tokens` | `max_prefill_token_num` | `-b` / `-ub` |
| graph sizes | `--cudagraph-capture-sizes` | — | `--cuda-graphs` list | — | — |
| overlap of host and GPU | `--async-scheduling` | overlap scheduler, `disable_overlap_scheduler` | — | — | — |
| stream batching | `--stream-interval` | — | — | — | — |

The shared lesson: every engine ships these as guesses and its own tuning guide says to sweep them against the workload
(TensorRT-LLM sweeps max batch size and max tokens together; vLLM documents the chunk trade between inter-token latency
and TTFT). None removes the need to read the engine for the gains above config. Sources:
https://docs.vllm.ai/en/latest/configuration/engine_args/, https://docs.vllm.ai/en/latest/configuration/optimization/,
https://nvidia.github.io/TensorRT-LLM/performance/performance-tuning-guide/tuning-max-batch-size-and-max-num-tokens.html,
https://nvidia.github.io/TensorRT-LLM/torch/features/overlap_scheduler.html,
https://nvidia.github.io/TensorRT-LLM/latest/llm-api/reference/KvCacheConfig.html,
https://huggingface.co/docs/text-generation-inference/en/basic_tutorials/launcher,
https://lmdeploy.readthedocs.io/en/latest/api/pipeline.html, https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md,
https://docs.sglang.io/advanced_features/hyperparameter_tuning.html. Papers behind the levers: chunked prefill and the
stall-free budget (Sarathi-Serve, https://arxiv.org/abs/2403.02310), paged KV memory (https://arxiv.org/abs/2309.06180),
goodput under TTFT and per-token SLOs (DistServe, https://arxiv.org/abs/2401.09670), tail-optimized eviction
(https://arxiv.org/abs/2510.15152).

## What to verify for a config change

- **The value took.** The boot log's `server_args=` line and the resolved lines (`max_total_num_tokens=...`, the capture
  line, `capped to`, `overlap`) show what the engine used: hooks rewrite fields, and a field the build never reads
  changes nothing (grep `/ref/sglang` for the field before planning on it).
- **A full-window run, a fresh server, the committed load.** Memory peaks and queue build late; a screen passes what a
  full-window run kills.
- **Parity.** Mixed chunks, a different backend, a graph list or a speculative depth change kernel shapes: diff greedy
  outputs against the reference captured before the first change (`parity-check`).
- **Precision.** `precision-check` on the launch: no lower dtype, KV cache dtype or state dtype, whatever a boot warning
  suggests.
- **Behaviour tests** on the configuration you keep, right after a traffic run (CLAUDE.md, method.md).

## Failure modes seen in this layer

- A load committed from a screen; a load past the knee read as steady (every request equally late).
- A memory fraction that fit at boot and ran out of memory an hour into the traffic run, under the largest chunk.
- A flag the build declares but never reads (the records' failures.md W15); a value a boot hook overrode, unread in `server_args=`.
- A running cap raised on a hybrid model whose state slots clipped it at boot.
- A config sprint that became the engagement (the records' patterns.md L9), and a flag-sized design built as a patch (L3).
- A backend that booted and silently fell back; a graph list that stopped below the cap and sent the largest batches eager.

## Retrieve more

```bash
techniques --skill serving-engagement                 # this catalog, one line an entry
techniques --signal log.state_pool                    # every skill's entries for one measured loss
techniques show "Running-request cap and admission reserve"
python3 -m sglang.launch_server --help | grep -iE "memory|chunk|running|graph|backend|policy|stream|overlap"
grep -n "def handle_gpu_memory_settings\|def reserve_for_graph_mb" /ref/sglang/python/sglang/srt/arg_groups/memory_hook.py
grep -n "def resolve_max_num_reqs\|def _profile_available_bytes" /ref/sglang/python/sglang/srt/mem_cache/kv_cache_configurator.py
grep -n "def generate_decode_cuda_graph_batch_sizes\|def generate_prefill_cuda_graph_batch_sizes" /ref/sglang/python/sglang/srt/arg_groups/cuda_graph_hook.py
grep -n "def _get_running_request_total_token_offset\|WAITING_QUEUE_PREFIX_MATCH_MAX =" /ref/sglang/python/sglang/srt/managers/schedule_policy.py
grep -n "def _mamba_radix_cache_resolution\|def _pipeline_parallel_overlap_disable" /ref/sglang/python/sglang/srt/arg_groups/overrides.py
grep -rn "disable_overlap_schedule=True\|\"disable_overlap_schedule\": True" /ref/sglang/python/sglang/srt/arg_groups
refs grep "max_num_batched_tokens|cudagraph_capture_sizes|gpu_memory_utilization" --repos vllm
refs grep "mem_fraction_static|chunked_prefill_size" --repos deepinfer,sglang
```

Verified against SGLang v0.5.22 (`/ref/sglang`) on 2026-11-20: the fields, functions, log strings and environment
variables named on this page and in techniques.md.
