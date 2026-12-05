# Specializing for model structures other than MoE

Part of the serving-specialize skill ([SKILL.md](SKILL.md)); MoE is [moe.md](moe.md), one-model engines
[deepinfer.md](deepinfer.md), the buildable cards `techniques.md`. What this page leaves to other skills: the state
checkpoint strategy, the slots per request it costs and the pool split (serving-cache), recurrence, chunked-scan and
attention kernels and their backends (serving-kernels), draft depth in general (serving-speculative-decoding).
Looped (weight-shared) depth is section 7, and attention residuals are section 8.

Code read: SGLang v0.5.22 (tag commit `baa9bef`; paths relative to `python/sglang/srt/`, the agent's copy at
`/ref/sglang`). A pull request merged after that tag is not in it: a backport. Numbers marked "e.g." are arithmetic
or the cited authors' own: they show the arithmetic, not what to expect. What earlier engagements measured is in the
records (`explore examples --structure "recurrent hybrid"`, `--structure mla`, `--structure looped`).

## 0. The arithmetic: `scripts/layer_cost.py`

`python3 skills/serving-specialize/scripts/layer_cost.py $MODEL_PATH/config.json --batch B --draft D --context C
--hbm-gbs X` prints each part's bytes per decode step and FLOPs, from the structure; serving-cache's `kv_bytes.py`
prints the same KV and state bytes with the pool split. The formulas, to check either by hand:

| quantity | formula | inputs (config.json, the reference launch) |
|---|---|---|
| gated-delta state per request | `L_lin x (H_v x d_k x d_v x state bytes + conv_dim x (kernel-1) x conv bytes)`, conv_dim = `2 H_k d_k + H_v d_v` | `linear_*` keys, `mamba_ssm_dtype` (fp32 when unset) |
| Mamba2 state per request | `L_ssm x (heads x head_dim x d_state x 4 B + (d_inner + 2 groups x d_state) x (d_conv-1) x conv bytes)` | `mamba_num_heads`, `mamba_head_dim`, `ssm_state_size`, `n_groups`, `conv_kernel` |
| full-attention KV per token | `L_full x 2 x kv_heads x head_dim x KV bytes` | `num_key_value_heads`, `head_dim`, `--kv-cache-dtype` of the reference |
| MLA latent per token | `L x (kv_lora_rank + qk_rope_head_dim) x KV bytes` (one tensor, no factor 2) | `kv_lora_rank`, `qk_rope_head_dim` |
| window layer, per request | `L_win x (window + page) x 2 x kv_heads x head_dim x KV bytes` | `sliding_window`, layer types |
| one state, in KV tokens | state per request / KV per token | e.g. 60 MiB / 20 KiB is about 3k tokens |
| snapshot verify scratch | `D x state per request`, held per running request, written every step | the draft-token count |
| decode bytes per step | weights once + `B x C x KV per token` + `2 x B x state` (+ `B x D x state` written by a snapshot verify) | `roofline run` for the bandwidth |

What binds is the row that runs out first at the served load: state slots and verify scratch on a recurrent hybrid,
weights on a model larger than device memory, KV on full attention with long prompts. Check the boot log
(`KV Cache is allocated`, `Mamba Cache is allocated`, `max_running_requests is capped to N by the mamba state cache`).

## 1. Linear attention and the delta-rule family (gated delta, KDA, lightning attention)

A layer keeps a fixed state per request that every token rewrites. Three consequences drive the serving design:
a prefix hit needs a state saved at that exact position (serving-cache: checkpoints, eviction); speculative verify
must roll the state back (below); each decode step reads and writes the whole state, HBM traffic beside the weights,
which on a model with few active parameters is a large share of the step (`layer_cost.py` share column).

- **Verify without per-draft snapshots (ReplaySSM spec).** `--enable-linear-replayssm-spec` (arg_groups/fields/exec_.py;
  guards in arg_groups/attention_hook.py around L440-525). The verify kernel stores each draft step's inputs
  (normalized key, update vector, fp32 log-decay) in a ring; after acceptance a fold replays the accepted prefix into the
  fp32 checkpoint; `intermediate_ssm_state_cache` is not allocated (mem_cache/memory_pool.py). Requirements: a linear
  chain (`--speculative-eagle-topk` None or 1: NEXTN, MTP), a `triton` or `flashinfer` decode backend, not with
  `--enable-linear-replayssm`; it sets `--mamba-ssm-dtype float32` when unset. Ragged (block-draft) verify is accepted
  only for the KDA fold family; on a gated-delta target DFLASH and DSPARK verify on the ring is upstream #46185
  (merged 2026-11-11, after 0.5.22; its author reports +7-11% decode at concurrency 8-128 on another GPU, and refuses
  DSPARK's compact ragged verify on gated-delta targets). The guard comment mentions "compensated hi/lo accumulation"
  for BF16 windows: verify token identity yourself.
  - What it returns: `(max_running + 1) x D x state` of scratch, and the `B x D x state` written per step (records:
    `explore examples --signal log.state_per_request`).
  - Smallest test: 32 greedy prompts from the traffic, flag on and off, at batch 1 and a full batch: token-identical
    output and equal accept length; then the boot log's slot count and ITL at the highest load.
- **ReplaySSM buffered decode.** `--enable-linear-replayssm` with `--linear-replayssm-cache-len` keeps a per-slot ring
  and writes the state back every L steps; its help text says "~1.2-1.5x" at large batch. It needs the Triton decode
  backend and the `no_buffer` strategy (which under `auto` turns overlap scheduling off), so it pays only at large
  batch, and it excludes the spec variant.
- **Tree verify** (topk > 1) stores dense conv windows and a state per draft node and falls back to the Triton verify:
  on recurrent hybrids prefer linear chains.
- **Kernels per phase** (`--linear-attn-backend`, `--linear-attn-{decode,prefill,verify}-backend`; choices in
  arg_groups/choices.py; the boot log's `GDN kernel dispatcher:` line). The flashinfer GDN kernel's header says SM90
  supports decode, prefill and MTP verify with an fp32 state (layers/attention/linear/kernels/gdn_flashinfer.py).
  Choosing and writing these kernels is serving-kernels'. Reject any backend or recipe that holds the state below the
  checkpoint's dtype (forbidden), including documentation cells that pin a lower state dtype.
- **Conv window.** `SGLANG_MAMBA_CONV_DTYPE` defaults to bfloat16 (environ.py): it holds the last kernel-1 inputs,
  which are bf16 activations on a bf16-activation model, so storage loses nothing there. Check against the
  checkpoint's activation dtype.
- **Other families.** KDA: layers/attention/linear/kda_backend.py; lightning attention:
  layers/attention/linear/lightning_backend.py.

## 2. Mamba2 hybrids

The state per request is fp32 by default (`mamba_ssm_dtype`); caching, rollback and traffic behave as in section 1,
and prefill is the SSD chunk scan (`mamba_chunk_scan_combined`, layers/attention/mamba/mamba.py; kernels in
kernels/ops/mamba/). `--mamba-backend` chooses triton or flashinfer. SGLang's ReplaySSM flags target gated-delta and
KDA layers; for Mamba2, vLLM has `use_replayssm` (vllm/config/cache.py) and the ReplaySSM blog reports Mamba2
results: a port, unverified in SGLang. A checkpoint that ships 4- or 8-bit weights runs at that precision: never
lower any part below it. `--enable-mamba-cache-stochastic-rounding` and a bf16 or fp16 recurrent state are forbidden
where the checkpoint declares fp32 or nothing.

## 3. MLA, and compressed sparse MLA with windows

**MLA.** One latent per token per layer (section 0); one KV head, so tensor parallelism replicates it (moot at TP=1).
Decode uses the absorbed form, bandwidth-bound on the latent at an intensity of about 2 x heads FLOP per byte; prefill
of a prefix-free extend uses the decompressed (MHA) form.
- **Absorbed or decompressed per extend** (techniques.md "MLA prefix path chosen by the extend's shape"):
  `_handle_attention_backend` (models/deepseek_common/attention_backend_handler.py) takes the MHA form when the
  batch's summed prefix is 0 or at least `SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD` (8192), else absorbed MLA; one-shot
  MHA while the batch's sequence lengths fit `SGLANG_MAX_KV_CHUNK_CAPACITY`, chunked otherwise.
  `--disable-chunked-prefix-cache` forces absorbed MLA for prefixed extends; captured prefill graphs pin it. Crossover:
  decompression costs about prefix x heads x (d_nope + d_v) x kv_lora x 2 FLOP per layer, absorbed attention about
  extend x prefix x heads x (kv_lora + rope) x 4. Time both at the traffic's (extend, prefix) pairs.
- **Kernels.** FlashMLA's upstream README removed Hopper support on 2026-09-30 and points Hopper users at commit
  `ba89a34`; which version `sgl_kernel.flash_mla` vendors in the task image is unverified. Other MLA backends:
  layers/attention/flashinfer_mla_backend.py, cutlass and trtllm MLA (SM100), Triton.

**Compressed sparse MLA with sliding windows** (the structure DeepInfer serves). Read from config.json: `sliding_window`
and per-layer `compress_ratios` (a window store in every layer; compressed latents at `kv_source_layer_ids`), the
sparse indexer (`index_topk`, `index_n_heads`, `index_head_dim`, candidate blocks), `hc_mult` (section 6), n-gram table
layers (section 6) and a block draft (section 5).
- Layout: `select_dsv4_kv_layout` in mem_cache/deepseek_v4_memory_pool.py picks the KV layout by GPU (`SGLANG_DSV4_KV_LAYOUT`);
  compressed KV per token is the sum over source layers of `layout bytes / ratio` plus indexer keys
  (`get_dsv4_indexer_bytes_per_token`); the window store is `layers x window x layout bytes` per request. Re-derive
  from the pool's boot log. On such a model KV rarely binds on one GPU; weights do (moe.md section 1, fit check).
- Compressed-state rings: `get_compress_state_ring_size` sets the rows kept per request by ratio and by whether
  speculation is on; `SGLANG_OPT_USE_ONLINE_COMPRESS` shrinks the largest ratio's ring (MTP then needs
  `SGLANG_EXPERIMENTAL_ONLINE_C128_MTP`).
- Trained-in sparse attention (DSA, NSA) is the model's own computation; flags `--dsa-prefill-backend`,
  `--dsa-decode-backend`, `--dsa-topk-backend`, `--dsv4-attn-backend`; code in layers/attention/{dsa,nsa,dsv4}/.
  `--dsa-triton-union` shares one gathered index set between adjacent queries: treated as lossy (operator ruling,
  2026-11-08), not used. HiSparse (`--enable-hisparse`) is refused by arg_groups/deepseek_v4_hook.py.
- `--swa-prefix-tails` (one window plus a page per cached prefix tail) sizes prefix reuse: derive it as live sessions
  plus fork points to keep; each tail is small, so size it generously.

## 4. Sliding-window and local-global hybrids, sinks, shared KV

A window layer needs `window + page` tokens per request, but a prefix hit needs the window at the prefix end, so the
radix cache keeps a tail per cached branch. SGLang: mem_cache/swa_memory_pool.py, mem_cache/unified_cache/,
`--swa-full-tokens-ratio`, `--disable-hybrid-swa-memory`, `SGLANG_SWA_EVICTION_INTERVAL`. vLLM: one manager per layer
type (`SlidingWindowManager` and the others in vllm/v1/core/single_type_kv_cache_manager.py). Learned sink logits
are a model parameter (passed in flashattention_backend.py and triton_backend.py); evicting tokens toward a sink is
approximate attention and forbidden. Cross-layer KV sharing (`num_kv_shared_layers`): those layers own no pool.
A windowed block draft rebuilds its sliding view from committed target state on each forward
(`get_dflash_attention_sliding_window_size`, speculative/dflash_utils.py).

## 5. Draft heads tied to the architecture

- **NEXTN / MTP head** (`--speculative-algorithm NEXTN` or `EAGLE`; `mtp_num_hidden_layers` or
  `num_nextn_predict_layers` in config). Topk 1 is a linear chain, so ReplaySSM spec applies on a recurrent target.
  Its prefill runs the whole draft layer on every prompt row; techniques.md "Prefill only the rows a draft head reads
  back" cuts it to the K/V for all but the last row (upstream #46784, open, does it for one sparse-attention family).
- **Block drafts** (DFLASH, DSPARK): read `block_size` and `target_layer_ids` from the draft's config.json; DSPARK
  takes a confidence-scheduled verify (`SGLANG_RAGGED_VERIFY_MODE`, `--speculative-dspark-sps-table-path`, built with
  `sglang.benchmark.dspark_sps_profiler`); without the table the help text says the budget degenerates to verifying
  everything.
- **Draft vocabulary.** A large vocabulary makes the draft lm_head a large part of each draft step (`layer_cost.py`
  lm_head row); `--speculative-token-map` is refused for MTP drafts in at least one path ("MTP uses its own
  full-vocabulary embedding and head", arg_groups/speculative_hook.py). serving-speculative-decoding has the card.
- **Interactions.** `--mamba-track-interval` must be at least the draft-token count; topk > 1 forces dense conv
  windows and Triton verify; HiCache with unified memory refuses EAGLE and EAGLE3 (arg_groups/kv_cache_hook.py).
- **Lossless verify options.** `--speculative-use-rejection-sampling` (topk 1) and
  `--speculative-use-block-verification` keep the target distribution; acceptance thresholds below 1.0
  (`--speculative-accept-threshold-single`, `--speculative-accept-threshold-acc`) are lossy and forbidden.

## 6. Other structures that change serving

- **Vision or audio tower on text-only traffic.** Its weights, activation reserve and processor serve nothing:
  techniques.md "Language-model-only load". `layer_cost.py --weights` gives its exact bytes.
- **Hyper-connections** (`hc_mult`): the residual stream is `hc_mult` copies, so prefill activation memory per token
  grows by that factor: size the chunk against it (models/deepseek_v4_mhc.py).
- **n-gram hash tables** (conditional memory at a few layers): gathered by index, so they can sit in mapped host
  memory (`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE`, layers/engram.py); the same form fits an untied input embedding
  (techniques.md "Lookup-only tables in mapped host memory").
- **Output gate** (`attn_output_gate`), QK norm, partial or multimodal RoPE (`partial_rotary_factor`): elementwise
  passes to fuse with the projection or the KV write (serving-fusion); text-only positions make multimodal RoPE 1-D.
- **Large vocabulary lm_head**: `hidden x vocab x bytes` read every decode step; count it in the decode floor.
  `--enable-fp32-lm-head` raises precision (allowed) at a cost in time.
- **Diffusion language models**: `--dllm-algorithm`; their serving is outside this page.

## 7. Looped (weight-shared) transformers

A looped model runs one stack of layers several times per token: the same weights, applied `loops` times, the output of
one pass the input of the next (recurrent depth). Read the loop count from config.json: `loop_num`
(`IQuestLoopCoderForCausalLM`, models/iquest_loopcoder.py) or `num_loops` (`NanbeigeForCausalLM`, models/nanbeige.py),
which configs/model_config.py multiplies into `num_attention_layers`; other families name it differently (Ouro's
universal-transformer steps, Huginn's recurrence count): find the key in the checkpoint's own modeling file.
`layer_cost.py` prints the arithmetic.

- **The arithmetic changes in a direction no dense model has.** Weights are resident once but read once per loop, so
  a decode step moves `loops x` the stack's weight bytes and does `loops x` the FLOPs of the same layers: the step
  floor of a model `loops` times deeper with the memory of one that is not. The memory that a model of equal depth
  would spend on weights holds KV instead, so the batch that amortises each weight read can be larger than the
  parameter count suggests. Price the load from the step floor and the pool together, not from the parameter count.
- **One KV per loop, unless the model shares it.** Each loop's attention has its own layer id, so the pool holds
  `loops x layers` of KV per token (layer_setup.py expands one RadixAttention per loop into dense ids; the prefill
  graph indexes them). The families differ:
  - Nanbeige: every loop keeps its own full KV.
  - LoopCoder: the first loop writes a full, global KV. Every later loop reads that KV without writing it
    (`save_kv_cache=False`) and keeps its own local KV under a sliding window (`loop_window_size`). A learned per-head
    gate mixes the two outputs (`LoopGateProjection`). So the later loops need only window + page tokens per request.
    But neither architecture is in `is_hybrid_swa_model` (configs/model_config.py), so check whether the stock pool
    gives those loops full-length slots: compare the boot log's `KV Cache is allocated` with `layer_cost.py`'s
    per-loop KV (techniques.md "Window-sized KV for a loop's local layers").
- **A prefix hit restores every loop's KV**, and a recurrent layer inside the loop keeps one state per loop: a prefix
  cache and state checkpoints cost `loops` times what the layer count alone says.
- **Speculation.** Target layer ids for a draft that reads hidden states span `num_hidden_layers x num_loops`
  (model_executor/model_runner_components/spec_aux_hidden_state.py): a capture layer is a (loop, layer) pair, and a
  draft trained on the last loop's output reads that loop.
- **Depth is the model's computation.**
  - Run exactly the loop count the checkpoint and the reference launch run.
  - An exit rule is part of the model only when the checkpoint defines it and the reference uses it. Examples: a
    learned exit gate, or a convergence threshold. In that case keep its threshold, and batch the rows that exit at
    different depths without changing which depth each row exits at.
  - Sharing or compressing KV across loops changes the computation unless the model was trained to do it: published
    studies disagree on how lossless it is even then (sources below). It is forbidden unless the checkpoint's own
    attention does it, as LoopCoder's later loops do with the first loop's KV.
- Sources:
  - https://arxiv.org/abs/2510.25741 (Ouro, looped language models)
  - https://arxiv.org/abs/2502.05171 (recurrent depth)
  - https://arxiv.org/abs/2603.16733 (IQuest-Coder, LoopCoder)
  - https://arxiv.org/abs/2608.09444 (depth-adaptive batching of looped models)
  - https://arxiv.org/abs/2610.31633 (KV sharing across loops)

## 8. Attention residuals (softmax over earlier layers instead of a fixed sum)

The residual stream is no longer one running sum. Each layer reads a learned, input-dependent softmax mixture of
earlier layers' outputs. Block attention residuals group layers into blocks of `attn_res_block_size` and keep one
summary row per block. In the pinned engine one model family has it (models/kimi_k3.py, layers/attn_residual.py,
layers/layer_boundary/residual/attn_bank.py):
- Every layer has two aggregation points, one before attention and one before the feed-forward (`self_attention_res_*`,
  `mlp_res_*`). Each scores the bank rows so far plus the running prefix with a 1-wide projection after an RMSNorm,
  takes a softmax, mixes the rows and norms the result.
- Every `attn_res_block_size`-th layer writes a new bank row.

- **The bank is activation memory, not a cache.** `AttnResidual` allocates `[tokens, blocks, hidden]` once per forward
  pass. A decode step's rows hold a few KB each. A prefill chunk holds `chunk x blocks x hidden x bytes` beside its
  other activations, so size `--chunked-prefill-size` and the prefill graphs against it, as with hyper-connections
  (section 6). `layer_cost.py` prints it per token and per chunk (`--chunk`).
- **Bytes and kernels.**
  - Each aggregation point reads the banked rows and the prefix once per token: small next to the weights at decode,
    but a pass per aggregation point, two per layer, so it shows up as many small kernels (step.small_kernels,
    kernel.norm).
  - The stock dispatch in layers/attn_residual.py has three paths:
    - A fused warp-specialized TMA kernel with the output norm folded in and the bank write inside it, used only
      on SM100 and later (not SM12x) and only at hidden size 7168.
    - Everywhere else, a Triton pair, a score kernel and then a combine kernel, which reads the bank twice and keeps
      the bank write a separate copy.
    - An eager torch path that materialises `[tokens, rows, hidden]` when the hidden size is not a multiple of 1024.
  - So on Hopper the depth mix runs the two-kernel path (techniques.md "One pass for the depth mix of attention
    residuals").
- **Parallelism.**
  - Pipeline parallelism passes the bank rows banked so far to the next rank (`attn_res_bank` in the PP proxy
    tensors; misc_utils.py computes the inherited width), so a later rank's activation transfer grows with depth.
  - Under attention tensor parallelism the engine can fuse o_proj's all-reduce with the pending residual add
    (`_fuses_attn_all_reduce`).
  - `SGLANG_K3_SP_ATTN_RES` keeps the bank on each rank's row shard (layers/communication/k3_sp_collective.py), but
    not with pipeline parallelism, EAGLE3 or DFLASH capture.
- **Draft capture.** A draft that reads the target's hidden states reads the aggregated stream (`aggregate_stream`,
  used by DSPARK's capture), not a residual sum. A model's MTP head may sit outside the bank (Inkling's comment in
  models/inkling.py).
- **Precision.**
  - The stock paths differ: the fast kernel takes the score weights in bf16, the Triton path in fp32 (`get_cw`).
  - A kernel you write keeps at least the precision of the stock path on this GPU, and its outputs are checked
    token for token against it.
  - Dropping bank rows, a top-k over depth, or a lower-precision bank is approximate computation, and forbidden.
- Sources:
  - https://arxiv.org/abs/2603.15031 (Attention Residuals)
  - https://github.com/MoonshotAI/Attention-Residuals

## Forbidden

- A recurrent state below the checkpoint's dtype: `--mamba-ssm-dtype bfloat16|float16` where the config says float32
  or nothing; forbidden too: `--enable-mamba-cache-stochastic-rounding`, `--enable-int8-mamba-checkpoint`
  (mem_cache/mamba_checkpoint_pool.py), and vLLM's `mamba_ssm_cache_dtype` lowered the same way.
- KV below the reference launch's dtype, and for compressed sparse MLA any KV or indexer format below the reference
  (an fp4 compressed layout where the reference is not fp4, the opt-in `flashmla_sparse_q8` prefill backends).
- Approximate attention: token eviction, window eviction, truncated-window rebuilds (`--enable-decoder-swa-bounded-replay`,
  `--enable-encoder-swa-bounded-replay`, vLLM's `swa_bounded_replay`, DeepInfer's YoCo truncation modes), and a window
  the config does not set.
- Opt-in FP8 or FP4 of BF16 projections, and lossy verification (acceptance thresholds below 1.0).
- Changing a looped model's depth, by fewer loops, an exit rule the checkpoint does not define, or a changed exit
  threshold, and sharing, windowing or compressing KV across loops where the model's own attention does not.
- For attention residuals: dropping or merging bank rows, a top-k over depth, or holding the bank below the
  activation dtype.
- A stock attention backend is accepted as it ships, FA3 casting Q to an fp8 KV cache's dtype included (operator
  ruling); a kernel you write stays at the task's precision.

## Not verified

- No published measurement compares the gated-delta backends head to head on SM90; benchmark them at the served shapes.
- Whether the #46185 backport composes with the pinned engine's DFLASH path on a gated-delta target: test it.
- Which FlashMLA commit the image's `sgl_kernel.flash_mla` vendors.
- Mamba2 ReplaySSM in SGLang (vLLM only).
- Whether the stock KV pool gives a LoopCoder model's windowed loops full-length slots. They are not in
  `is_hybrid_swa_model`, so read the boot log.
- The Triton depth-mix pair's time against a fused kernel on Hopper. Profile it at the served shapes before building.
