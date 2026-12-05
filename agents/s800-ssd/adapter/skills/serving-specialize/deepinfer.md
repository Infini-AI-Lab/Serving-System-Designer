# DeepInfer: what a one-model engine specializes, and what ports

DeepInfer (`refs get deepinfer`; github.com/deepseek-ai/DeepInfer, Apache-2.0) is DeepSeek's production engine for one
model family: compressed sparse MLA with sliding windows, MoE with FP4 routed experts and FP8 linears, hyper-connection
residuals, n-gram hash tables and a block draft with a confidence head. Its scheduler is C++ (`csrc/engine/`). Every
cache layout, kernel and scheduling rule is written for that layer mix: it is the clearest example of decisions a
general engine hedges and a specialized one makes on purpose. The release covers offline inference; the README says
the KV-cache system and prefill/decode disaggregation are not included. It targets SM100 (CUDA 13) and Ascend: its
fused kernels do not run on SM90, so on SM90 its ideas port as SGLang patches. Where a checkpoint ships FP8 linears
with FP4 experts, those are the task's precision: nothing goes below them.

Paths below are relative to the repository root, model code under `deepinfer/model_executor/models` (shortened to
`mtp/` and `v4_modules/`); `refs show deepinfer PATH:A-B` reads them.

## Ideas that port, each a design

- **Persist state on a fixed grain, with a ring that still holds the window there.** States are persisted only at
  multiples of 128 tokens (`KVSTORE_GRAIN`, deepinfer/worker/cache_engine.py); the sliding-window ring keeps extra
  tokens past the window (`get_kvstore_swa_block_size`, `DEEPINFER_PREFILL_STORE_EXTRA_STATE`) so the last multiple
  below a prompt's end is still storable and the next turn hits there. For a recurrent hybrid the analogue is a state
  saved at the grain point nearest the next turn's divergence (serving-cache's checkpoint card).
- **Rollback by ring index instead of snapshots.** The window ring holds window + `DEEPINFER_MAX_BACKTRACKING_TOKENS`
  slots and the compression ring its ratio plus the backtrack (`get_inference_swa_block_size`,
  `get_inference_compress_block_size`, cache_engine.py): a rejected draft is undone by moving an index. For a
  recurrent layer the conv window fits this directly; the state itself needs ReplaySSM (techniques.md).
- **Verify width from a measured step curve and the draft's confidence** (`MTPVarlen` in csrc/engine/mtp_varlen.hpp,
  `DEEPINFER_ENABLE_MTP_VARLEN`): a forward-time curve per graph size measured at boot (`profile_decode_perf` in
  deepinfer/worker/model_runner.py, cached in decode_perf_cache.py), corrected by a fitted context slope and running
  medians, and per-request acceptance estimates from the confidence head; it picks the total verify rows and each
  request's draft length that maximise expected tokens per ms. SGLang's DSPARK SPS table is the stock analogue
  (architectures.md section 5); for other drafts it is a patch to `ragged_verify.py`.
- **The draft's keys written inside the target's graph** (`update_main_cache` in
  mtp/dflash.py): rejected positions are overwritten by the next draft before any
  read, so no masking by the acceptance result is needed.
- **Cross-layer sharing** of KV, index keys and top-k across layer segments with candidate-block preselection
  (v4_modules/cross_layer.py, `SharedLayerTopology`): only where the checkpoint was
  trained with that sharing (its config says so); otherwise it is approximation.
- **One decode kernel over the window ring and the compressed cache** (`key_cache_extra` in
  deepinfer/model_executor/layers/attention_backend.py); **lazy hyper-connection post** (v4_modules/hc_lazy.py: each
  post folded into the next sub-layer); **n-gram tables in host memory** (techniques.md "Lookup-only tables").
- **Mega MoE** fusing dispatch, GEMMs and combine (`deep_gemm.fp8_fp4_mega_moe` or `bf16_mega_moe`, chosen by
  `fp8_mlp` in v4_modules/mlp.py): upstream DeepGEMM builds these for SM100 only. The same `fp8_mlp` switch is where
  to read whether the experts take FP8 or BF16 activations in the checkpoint's own inference (moe.md section 2).

## Never port

They lower precision or approximate: FP4 compressed KV (`use_fp4_sparse_kv`, its default in
deepinfer/hugging_face/config.py), FP4 indexer keys or queries, YoCo prefill truncation in either mode
(`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` `mask` or `compact`; default `off`, deepinfer/environ.py: both narrow the
consumer window), a forced sampler top-k (`force_topk`, deepinfer/model_executor/layers/tilelang_ops/sampler.py),
and FP8 attention or norm paths (`fp8_attn`) where the reference computes them in BF16.
