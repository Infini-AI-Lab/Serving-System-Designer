# DeepInfer: what a one-model engine specializes, and what to port

DeepInfer (`refs get deepinfer`, DeepSeek, Apache-2.0, open-sourced Oct 2026) serves one model family
(e.g. DeepSeek V4.1 Flash) and nothing else, with its own C++ scheduler (`csrc/engine/`). It is the clearest example of a
model-specific engine: every cache layout, kernel and scheduling rule is written for one model's layer mix, everything a
general engine hedges against done on purpose. Its ideas port to other structures too (GDN hybrids among them).

Its checkpoint is far larger than one GPU (e.g. about 510 GB, routed experts about 289 GB; the fit check is in moe.md),
so a task that serves it brings more GPUs or host-resident experts. It targets SM100 and Ascend: **its fused kernels do
not run on SM90**: every DeepGEMM "mega" kernel asserts `arch_major == 10`, and upstream FlashMLA dropped Hopper on
2026-09-30 (DeepInfer's own check, `deep_cluster/hardware/device.py:151`, only raises "unknown GPU type" for an MFU
estimate). On SM90, port the ideas as SGLang patches; the pinned SGLang already has a V4 path (`models/deepseek_v4*.py`,
DSA, FlashMLA, DSpark). Its released code leaves out the KV-cache system and load balancing.

The model, as DeepInfer reads it (`deepinfer/hugging_face/config.py`): each layer's `compress_ratios` entry makes it a
sliding-window (0) or a compressed (1, 2) attention layer; MLA with one KV head of dimension 512; layers from
`n_prefill_layer` on consume a shared compressed KV (YoCo, `models/v4_modules/yoco.py`); KV, index-K and top-k shared
across layer segments (`cross_layer.py`); a DSA-style sparse indexer (`index_attn.py`); mHC residuals (`hc*.py`); Engram
n-gram tables (`engram*.py`); a DFlash draft with a confidence head (`models/mtp/dflash.py`). **Where a checkpoint ships
FP8 linears (32x32 ue8m0 blocks) with MXFP4 routed experts**, those are the task's precision, not a cut: never lower anything below them.

## Ideas worth porting, each a design

- **State saved on 128-token boundaries, including during decode** (`worker/cache_engine.py`, `KVSTORE_GRAIN`): the next
  turn hits a state taken inside the previous turn's decode instead of re-prefilling its whole answer. The same idea
  applies to GDN and other recurrent hybrids, where a state cannot be rebuilt from a window.
- **Rollback by ring index instead of state snapshots**: the window ring keeps window + max-backtrack slots and a
  rejected draft is undone by resetting a count (`cache_engine.py:88`, `MAX_BACKTRACKING_TOKENS`,
  `csrc/engine/sequence.hpp`). For GDN it fits the conv state directly; the SSM state still needs per-step states.
- **Confidence-scheduled variable-length verify (DSpark)**: a measured step-time curve per graph size
  (`model_runner.py profile_decode_perf`) and the verify budget that maximises expected tokens per ms
  (`csrc/engine/mtp_varlen.hpp`). Vendor numbers: about 30% fewer verified tokens at the same accept length; -1.5% at 16
  sequences, +11% at 96: it pays at large batch, so compare with your lane count. SGLang has `deepseek_v4_dspark.py`: compare.
- **The draft's KV bounded to its window and written inside the target's CUDA graph** (`dflash.py update_main_cache`).
- **Cross-layer KV and top-k sharing with candidate-block preselection** (`models/v4_modules/cross_layer.py`); **one
  decode kernel over the window ring and the compressed cache** (FlashMLA `key_cache_extra`); **mega-MoE** fusing
  dispatch, GEMMs and combine (upstream DeepGEMM builds every mega kernel for SM100 only, and there is no separate fp8
  one; SM90 Mega MoE exists only in forks and FlashInfer: SGLang's `sgl-deep-gemm` FP8 (`mega_moe_sm90.py`), vLLM
  #64061, FlashInfer #6243 BF16, all built for EP); **mHC lazy post** (defer each hc_post into the next sub-layer);
  **Engram tables in host memory**, freeing HBM for KV over PCIe.
- Generic but notable: decode metadata built by one GPU kernel. The QA's quadratic prefill cost model and length tiers
  (<16K / 16-64K / 64-256K / >=256K) belong to its DP load balancer, which is not in the open release: no code to read.

**Never port, they lower precision or approximate:** FP4 compressed KV (DeepInfer's default, `use_fp4_sparse_kv`), FP4
indexer K/Q, YoCo prefill truncation in either mode (`mask` or `compact`; default `off`, `environ.py:194`; both
narrow the consumer window), the forced sampler top-k 4096, an FP8 draft KV.
