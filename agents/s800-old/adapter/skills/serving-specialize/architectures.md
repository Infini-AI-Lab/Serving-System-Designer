# Specializing for model-specific structures (non-MoE)

Part of the serving-specialize skill ([SKILL.md](SKILL.md)); MoE is in [moe.md](moe.md). Before building anything here,
find the code (`refs grep ... --repos sglang,vllm,fla,flashinfer,flashmla`) and record it with `explore code ... --design P<k>`.

Find the structures your model has (`config.json`, model file), cost each with the arithmetic below, and check it against
the boot log's pools. Your GPU comes from `machine` and `roofline`, your traffic's prompts, reuse and forks from `workload.py`.
Code versions read: **SGLang v0.5.22** (tag commit `baa9bef`, 2026-10-13; paths relative to `python/sglang/srt/`), **vLLM main `1ab4476`** (2026-11-04; latest tag v0.33.0), fla-org/flash-linear-attention main `9e82a80`, deepseek-ai/FlashMLA main `395cb3a`, DeepInfer (local clone).
A PR merged after the pinned engine's version (`/ref/sglang`) is NOT in it. Every knob: derive it from the arithmetic and the startup log, then measure on the scored traffic.
"e.g." numbers are from earlier engagements' models (dev): they show the arithmetic, not what to expect.

---

## 0. The arithmetic per structure (inputs from config.json; confirm with the startup log)

| quantity | formula | read the inputs from | e.g. (an earlier engagement) |
|---|---|---|---|
| linear-attention state per slot | `L_lin x H_v x d_k x d_v x bytes(state dtype)` | layer types or `full_attention_interval`; value heads, key/value head dims; `mamba_ssm_dtype` | e.g. 30 GDN layers x 32 x 128 x 128 x 4 B = 60 MiB; 48 layers x 48 heads = 144 MiB |
| conv window per slot | `L_lin x (2*H_k*d_k + H_v*d_v) x (kernel-1) x bytes` | key heads, conv kernel size, conv dtype | e.g. 1.4 MiB; 2.8 MiB |
| Mamba2 state per slot | `L_ssm x n_heads x head_dim x d_state x 4 B` + conv `(d_inner + 2*n_groups*d_state) x (d_conv-1)` | `mamba_num_heads`, `mamba_head_dim`, `ssm_state_size`, `n_groups`, `conv_kernel` | |
| full-attention KV per token | `L_full x 2 x kv_heads x head_dim x bytes(KV dtype)` | KV heads, `head_dim`, the reference launch's `--kv-cache-dtype` | e.g. 10 x 2 x 2 x 256 x 2 B = 20 KiB (bf16); 16 x 2 x 4 x 256 x 1 B = 32 KiB (fp8) |
| MLA latent per token | `L x (kv_lora_rank + rope_dim) x bytes` | `kv_lora_rank`, `qk_rope_head_dim` | e.g. 61 x (512+64) x 2 B = 70,272 B (a V3-style MLA) |
| one state slot, in KV tokens | state per slot / KV per token | | e.g. 60 MiB / 20 KiB ≈ 3k tokens |
| verify scratch per request, no ReplaySSM | `D x state per slot` | the reference's draft-token count | e.g. 4 x 60 MiB = 240 MiB; 8 x 144 MiB = 1.13 GiB |
| one session | `prompt x KV per token + slots x state` | the traffic's p90 prompt (`workload.py`) | e.g. a 150k session: 3.1 GB; 4.9 GB |
| decode bytes per step | `weights read + B x 2 x state` (+ `B x D x state` written by a snapshot verify) | `roofline run`, nsys | e.g. B=16: 4.8 GB of state on 27 GB of FP8 weights; 18.9 GB written per verify step at D=8 |

What binds is the row that runs out first at your load: state slots and verify scratch on a recurrent hybrid, weights
on a model larger than device memory, KV on full attention with long prompts.

Where to start, when the structure is present: (1) linear attention: the kernel per phase on your GPU; (2) the state
pool and strategy from the slot arithmetic; (3) ReplaySSM spec-verify behind a token-identity gate; (4) the track
interval and checkpoint cap from the traffic's turns and forks; (5) host offload of states (all §1); (6) compressed-KV
sparse MLA: the Engram host table, `--swa-prefix-tails`, the DSpark SPS table (§3-§6); (7) a FlashQLA prefill patch if
long first turns dominate prefill (§1).

## 1. Linear attention / delta-rule family (e.g. GDN, KDA, Lightning, RWKV-7, RetNet-likes)

**What binds.** A linear-attention layer keeps a fixed state per sequence (`S = H_v x d_k x d_v` per layer, plus the conv1d window, §0). The state is rewritten every token, so (a) a prefix cache can only reuse a state saved at an exact position, (b) speculative verify must be able to roll it back, and (c) each decode step reads and writes the whole state, which is HBM traffic on top of the weights.
- With few active parameters the state is a large share of decode bytes. Spec verify without ReplaySSM also **writes D states per request** (below), several ms per step (§0). Confirm with nsys first.
- SGLang's docs: "GDN state is the scarce resource, not KV" (GDN-hybrid pages under `docs/cookbook/autoregressive/Qwen/`, §2).

**Techniques**

- **GDN kernel backend per phase.** These flags pick the kernel for each phase: `--linear-attn-backend` (default `triton`), `--linear-attn-decode-backend`, `--linear-attn-prefill-backend` and `--linear-attn-verify-backend`. The choices are `triton|cutedsl|flashinfer|flashkda|nvidia_kda|ptx_kda|helion|intel_xpu`, from `arg_groups/choices.py`. They are wired in `layers/attention/linear/gdn_backend.py`, and the kernels live in `layers/attention/linear/kernels/gdn_{triton,flashinfer,cutedsl}.py`.
  - On SM90, FlashInfer GDN does decode, prefill and MTP verify with an **fp32** state. Source: `gdn_flashinfer.py` header ("SM90 (Hopper): full support — decode, prefill, MTP. State dtype: fp32"; `supports_target_verify = sm_major in (9,10)`). Decode uses gather/scatter on SM90.
  - CuTe DSL GDN is decode-only on SM90: its prefill falls back to Triton.
  - The cookbook's H200 cell for the dense GDN hybrid pins `--linear-attn-decode-backend flashinfer` and `--linear-attn-prefill-backend flashinfer` (docs `src/snippets/configs/Qwen/`). That cell also pins a bf16 state, which is **forbidden** when the checkpoint declares fp32, so do not copy it whole.
  - No SM90 speed numbers were found for this choice. Smallest test: launch twice with only `--linear-attn-{decode,prefill}-backend` changed, then compare ITL at your lane count and TTFT on your longest prompts. Check the "GDN kernel dispatcher: decode=… extend=… verify=…" log line.
  - vLLM equivalents: `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` and `vllm/model_executor/layers/mamba/ops/gdn_chunk_cutedsl/`.
- **Chunked GDN prefill kernels.**
  - fla-org/flash-linear-attention provides `fla/ops/gated_delta_rule/{chunk.py,fused_recurrent.py}` and, for KDA, `fla/ops/kda/`. FLA's chunk is 64 (`CHUNK_SIZE = 64` in SGLang's vendored `sglang/kernels/ops/attention/fla/chunk_delta_h.py`).
  - **FlashQLA** is real: github.com/QwenLM/FlashQLA, TileLang, SM90+. Its README claims 2-3x forward over FLA Triton (per web search of the README; hardware not stated there). FLA already registers it as a backend (`fla/ops/gated_delta_rule/backends/flash_qla.py`, "SM90/SM100/SM103 run both directions").
  - SGLang 0.5.22 has **no FlashQLA hook** (grep finds none). Wiring it in is a patch to the Triton extend kernel. Prove first that it takes and returns an fp32 initial/final state and matches the Triton outputs bitwise or within the reference's tolerance. The fp32-state handling is unverified.
  - **FlashKDA** (github.com/MoonshotAI/FlashKDA, CUTLASS, SM90+, K=V=128) reports 1.72-2.22x prefill over FLA on H20 (README via web search). SGLang's `flashkda` is KDA-only and prefill-only.
- **Hybrid (mamba) radix cache: strategy.** `--mamba-radix-cache-strategy auto|no_buffer|extra_buffer|extra_buffer_lazy` lives in `arg_groups/fields/exec_.py`.
  - `auto` resolves to `extra_buffer` when overlap scheduling is on or page_size > 1. Otherwise it resolves to `no_buffer` **and turns the overlap scheduler off** (`arg_groups/overrides.py` ~L453).
  - State slots per running request: 1 with `--disable-radix-cache`, 3 with `no_buffer`, 5 with `extra_buffer` (4 when PP disables overlap). Source: a GDN-hybrid cookbook table; the slot logic is generic.
  - `extra_buffer` needs the radix cache on. `extra_buffer_lazy` allocates the second ping-pong slot only at a track boundary (`managers/schedule_batch.py` ~L3082, `mamba_lazy_prealloc_at_boundary`). That saves a slot per request between boundaries, but it is unsupported with PD disaggregation (`arg_groups/mamba_hook.py`).
  - Smallest test: both on the task traffic; compare the "max_running_requests is capped to N by the mamba state cache" warning, cached_tokens and income.
  - vLLM: `mamba_cache_mode` is `none|align`. `align` caches the state at multiples of `mamba_block_size` and at the last token of each step. `enable_mamba_shared_prefix_checkpoint` adds a checkpoint at the EAGLE/MTP shared-prefix junction (`vllm/config/cache.py`). The manager is `MambaManager` in `vllm/v1/core/single_type_kv_cache_manager.py`, coordinated by `HybridKVCacheCoordinator`.
- **Checkpoint grid, track interval, forks.**
  - The prefill grid is `mamba_cache_chunk_size = max(FLA chunk or model mamba_chunk_size, page_size)`. The decode grid is `lcm(that, page, --mamba-track-interval)` (default 256). Both are defined in `runtime_context.py` (`mamba_checkpoint_grid`, `mamba_track_grid`).
  - Validation requires `mamba_track_interval >= speculative_num_draft_tokens` and `mamba_track_interval % page_size == 0` (`arg_groups/mamba_hook.py`).
  - On a hit whose full-KV match runs past the last cached state, the match records `mamba_branching_seqlen` (`mem_cache/unified_cache/components/mamba.py`, `finalize_match_result_in_tree_core`). The new request then saves a state at that aligned branch point, so a second fork from the same parent hits.
  - Derive the interval from the traffic: each turn recomputes on average about half a grid of tokens past the last checkpoint, and each extra checkpoint costs one full state per slot (§0). Cap the growth with `--mamba-max-states-per-path` (default -1, unlimited; it drops the shallowest interior states and keeps tail, fork and locked nodes).
  - Smallest test: replay 50 sessions with forks and log the recomputed-token count per hit (cached_tokens vs prompt length).
  - Paper: **Marconi** (arXiv 2411.19379; up to 34.4x token hit rate and 617 ms lower TTFT vs SGLang/vLLM extended to hybrids, per the v3 abstract) on admission and eviction that weighs SSM states against KV. Code: github.com/ruipeterpan/marconi.
- **State pool sizing.**
  - Flags: `--mamba-full-memory-ratio` (fallback 0.9; mamba budget = rest x r/(1+r)) and `--max-mamba-cache-size`. Both are in `arg_groups/fields/schedule.py`, and the solver is `mem_cache/kv_cache_configurator.py` ~L3020.
  - With spec on, the solver reserves `per_req x (1 + D)` from the same budget, because the intermediate states come out of the mamba pool.
  - Derive: `slots = max_running x slots_per_req + cached checkpoints wanted`, then `ratio = slots x state_bytes / (KV pool bytes)`. Check that the KV pool still exceeds the longest prompt plus output: e.g. in an earlier engagement a ratio of 11.93 left a 190,544-token KV pool, below the 262,144 context, and the reference had to drop it to 5.
  - The engine's own warning suggests a bf16 state to halve it. That is **forbidden** whenever the checkpoint declares `mamba_ssm_dtype: float32` (or declares nothing and the reference runs fp32).
- **Host offload of states (HiCache).**
  - `--enable-hierarchical-cache` keeps mamba states in a host pool (`mem_cache/pool_host/mamba.py` `MambaPoolHost`). A state evicted from the device with a host copy still counts as a match (`components/mamba.py`, `host_value`). Incremental persistence of new branch states is write-through only (comment, same file).
  - States are copied at native fp32, so precision is unchanged.
  - Derive whether a reload beats a recompute: reload time = state_bytes / host-link bandwidth (measure it with `machine`), versus recomputing the tokens back to the deepest device-resident checkpoint.
  - Not combinable with `--enable-int8-mamba-checkpoint`. That flag is **forbidden** anyway (below).
- **ReplaySSM spec-verify (rollback without per-draft snapshots).**
  - `--enable-linear-replayssm-spec` (`arg_groups/fields/exec_.py`; guards in `arg_groups/attention_hook.py` ~L440-525).
  - The verify kernel stores each draft step's raw inputs (v, k, g, beta) instead of D full states. After acceptance, a fold kernel replays the accepted prefix into the fp32 checkpoint. With the flag on, `intermediate_ssm_state_cache` is not allocated (`mem_cache/memory_pool.py` ~L862-890).
  - Requirements: a linear chain (`--speculative-eagle-topk` None or 1, which covers NEXTN and DFLASH) and a `triton` or `flashinfer` decode backend. It is mutually exclusive with `--enable-linear-replayssm`. It defaults `--mamba-ssm-dtype` to float32.
  - The GDN-hybrid cookbook says the verify output is "bitwise unchanged" and the fold "bit-identical to the recurrent baseline". The code comment instead mentions "compensated hi/lo accumulation" for BF16 windows, so verify token identity yourself.
  - The dense-hybrid cookbook enables it only on SM120/SM121 ("h200 (SM90) … keep the plain MTP recipe"), so on SM90 it is **unvalidated upstream**.
  - Gain source: the ReplaySSM blog (tridao.me/blog/2026/replayssm, vLLM): 1.87-1.96x over standard decoding, up to 2.14x over vLLM's spec path, 3.0-3.3x more concurrent requests at window 4 (a 4B GDN model on 1xH100, larger on B300).
  - **An earlier engagement (dev, an H200):** on an MoE hybrid with NEXTN it raised the state pool from 182 to 320 slots
    and the running cap from 36 to 80, and passed the precision gate. On a dense FP8 hybrid with DFLASH the stock
    0.5.19 engine refused it for GDN; a fold patch (closed PR #41770 with a k-normalisation fix; also #42209) was 16/16
    greedy prompts bitwise identical, freed the 19-39 GB of snapshots (KV +33%) and gave decode +14-25% at small batch.
    Re-check on the pinned engine, whose guards may differ.
  - Smallest test: 32 greedy prompts from the traffic, with and without the flag. Require token-identical output and equal accept length. Then compare the mamba slot count in the startup log and ITL at your top lane count.
  - What it should buy (derive it for your model):
    - Memory: the verify scratch goes back to the pool, `(max_running + 1) x D x state per slot`; compare it with `slots x state per slot` (e.g. 35 x 1.13 GiB ≈ 39 GiB against ≈25 GB for 172 slots, an earlier engagement). That is room for more slots or a larger KV pool.
    - Bandwidth: the verify step no longer writes D states per request.
    - Re-derive both from the startup log's mamba-pool lines before and after.
  - vLLM: `use_replayssm` and `replayssm_buffer_len` (Mamba2 only per the docstring), plus `use_kda_recoverssm` for KDA models (`vllm/config/cache.py`).
- **ReplaySSM buffered decode.** `--enable-linear-replayssm` with `--linear-replayssm-cache-len` (default 16) keeps a per-slot ring and flushes the full state every L steps. The help text gives "~1.2-1.5x at batch >= 64"; compare that with your batch. It requires the Triton decode backend and `no_buffer`, which turns overlap off under `auto`, so it pays only at large batch. It is mutually exclusive with the spec variant.
- **Spec verify with an EAGLE tree on recurrent state.** Tree verify (topk > 1) stores dense conv windows and per-draft states, and the FlashInfer verify falls back to Triton for trees (`docs/docs/advanced_features/attention_backend.mdx` GDN table). On recurrent hybrids, prefer linear chains.
- **Conv1d state.** `SGLANG_MAMBA_CONV_DTYPE` defaults to `bfloat16` (`environ.py` L1480). The conv state holds the last kernel-1 inputs, which are bf16 activations on a bf16-activation model, so bf16 storage loses nothing there. Check against the checkpoint's activation dtype.
- **Other families (brief).**
  - KDA (e.g. Kimi Linear): per-channel gate; `layers/attention/linear/kda_backend.py`, backends `triton/cutedsl/flashinfer/flashkda/nvidia_kda/ptx_kda/helion`.
  - Lightning attention (MiniMax-01, arXiv 2501.08313): `layers/attention/linear/lightning_backend.py`.
  - RWKV-7 and RetNet: FLA `fla/ops/rwkv7`, `fla/ops/retention`. No SGLang model path was checked.
  - Papers: Gated DeltaNet arXiv 2412.06464; KDA, e.g. the Kimi Linear paper, arXiv 2510.26692 (id unverified).

## 2. Mamba / SSM hybrids (Mamba2, e.g. Nemotron-H, Falcon-H1, Granite 4.0, Jamba, Zamba)

**What binds.** The Mamba2 state per sequence (§0) is fp32 by default. Read the inputs from config (`mamba_num_heads`, `mamba_head_dim`, `ssm_state_size`, `n_groups`, `conv_kernel`). The same caching, rollback and traffic problems as section 1 apply. Mamba2 prefill is the SSD chunk scan.
- **Kernels.** `--mamba-backend triton|flashinfer` (default triton). Mamba layers are in `layers/attention/mamba/{mamba.py,mamba2_metadata.py,causal_conv1d.py}`, and the models in, e.g., `models/nemotron_h.py`, `falcon_h1.py`, `granitemoehybrid.py`. Triton autotune on the Mamba2 SSD kernels is sglang PR #39130 (merged 2026-10-01, so it is in 0.5.22). In vLLM the SSD ops are `vllm/model_executor/layers/mamba/ops/ssd_*.py` and the ReplaySSM op is `selective_state_update_replayssm_output_only.py`. Paper: Mamba2/SSD arXiv 2405.21060.
- **ReplaySSM for Mamba2.** The blog reports 1.20-1.48x end to end on Mamba2 hybrids (kernel level 1.43-1.84x; a 4B Mamba2 hybrid on 1xH100, larger models on B300). The vLLM path is `use_replayssm`. SGLang's `--enable-linear-replayssm` targets GDN and KDA; Mamba2 coverage in SGLang is unverified.
- **State dtype rule.** `--mamba-ssm-dtype` defaults to the model config's `mamba_ssm_dtype`. vLLM's equivalents are `mamba_ssm_cache_dtype` and `mamba_cache_dtype`. Running a bf16 or fp16 recurrent state when the checkpoint config says float32 (or says nothing and the reference runs fp32) is **forbidden**. `--enable-mamba-cache-stochastic-rounding`, the FP16 state with Philox rounding, is **forbidden** for the same reason.
- **Prefix caching and offload.** These are the same machinery as section 1: the hybrid radix cache, `MambaPoolHost`, and the Marconi admission ideas.
- **Low-precision checkpoints.** A hybrid may ship its weights in a 4-bit or 8-bit format (NVFP4, MXFP4, FP8): that is the checkpoint's precision, so run at it and never lower any part below the checkpoint. Read the config before sizing.

## 3. MLA and relatives (e.g. DeepSeek V2/V3/V3.2/V4, Kimi K2)

**What binds.** MLA stores one latent per token per layer (§0), against GQA's `layers x 2 x kv_heads x head_dim x bytes`. Because there is one KV head, tensor parallelism replicates the latent. At TP=1 that does not matter.
- Decode with the absorbed form is bandwidth-bound on the latent. Its arithmetic intensity is about 2 x heads FLOP/byte, so at 64-128 heads it sits near the compute ridge (FlashMLA README: up to 660 TFLOPS on H800 for compute-bound configs, 2025-04-22 release).
- Prefill uses the non-absorbed MHA form, which decompresses K and V from the latent.
- **Compressed, sparse MLA with a sliding window** (for example DeepSeek V4.1 Flash). Read from config.json:
  - `sliding_window` and `compress_ratios` per layer: every layer keeps a window store; compressed latents exist only at `kv_source_layer_ids`, each at its ratio.
  - Sparse retrieval runs at `index_source_layer_ids`, with `index_topk`, `index_n_heads`, `index_head_dim`, and a candidate stage (`candidate_source_layer_id`, `candidate_topk_blocks`, `candidate_block_size`).
  - `hc_mult` (mHC, §6), the Engram layers (§6) and a DSpark draft (`dspark_block_size`, its target layers; §5).
  - The layout SGLang picks depends on the GPU: on SM90 it selects the **V4 layout, 584 B/token**, because the V4.1 packed layouts (528 B fp8 / 288 B fp4) need SM100/SM103 or gfx950 (`mem_cache/deepseek_v4_memory_pool.py` `select_dsv4_kv_layout`; `SGLANG_DSV4_KV_LAYOUT` default `v4`).
  - Derive the compressed KV per token: sum over source layers of `layout bytes / ratio`, plus indexer keys per owning layer (`get_dsv4_indexer_bytes_per_token`, e.g. 132 B at fp8+scale); the window store is `layers x window x layout bytes` per request. For example (V4.1 Flash on SM90): 3x584/2 + 584 = 1,460 B plus index keys ≈ 1.8 KB/token, so a 150k session is ≈0.27 GB, and the window store ≈40x128x584 B ≈ 3 MB. Re-derive from the pool's startup log; which layers own index keys is unverified.
  - **On such a model KV rarely binds on one GPU; weights do.** Sum the checkpoint's safetensors (HF API) against device memory from `machine` (e.g. a ~510 GB repo, of which two Engram shards are 101.5 GB each); read the task's model component for how it is meant to fit.
- **Absorbed vs MHA dispatch.**
  - `models/deepseek_common/attention_backend_handler.py` picks `MHA_ONE_SHOT` or `MHA_CHUNKED_KV` for extend when the prefix is ≥ `SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD` (default 8192) or zero. Otherwise it picks absorbed `MLA`.
  - `--disable-chunked-prefix-cache` forces absorbed MLA for prefixed extends. Captured prefill CUDA graphs pin MLA.
  - Agentic turns are long prefix + short extend. Derive the crossover: the MHA path decompresses the whole prefix latent (≈prefix x kv_lora x heads x (d_nope+d_v) x 2 FLOP per layer), while absorbed MLA costs ≈extend x prefix x heads x (kv_lora+rope) x 4 FLOP. Then time both on the traffic's extend-length histogram.
  - This applies to V2/V3/K2-style MLA. The V4 family uses the `dsv4` backend instead.
- **Kernels.**
  - FlashMLA (github.com/deepseek-ai/FlashMLA). **Upstream main dropped Hopper on 2026-09-30.** Hopper users must stay at commit `ba89a34` (README notice). SGLang calls `sgl_kernel.flash_mla`; which FlashMLA it vendors is unverified, so check the image.
  - Other MLA backends: FlashInfer MLA (`layers/attention/flashinfer_mla_backend.py`), cutlass/trtllm MLA (SM100), FA3 MLA (Hopper default for MLA per `attention_backend.mdx`), Triton.
  - vLLM: `vllm/v1/attention/backends/mla/{flashmla,flashmla_sparse,flashinfer_mla_sparse_sm90,cutlass_mla,triton_mla}.py`.
- **DSA / NSA sparse attention (the V3.2 and V4 families): the model's computation only for a checkpoint trained with it.**
  - Flags: `--dsa-prefill-backend`, `--dsa-decode-backend`, `--dsa-topk-backend`, `--dsa-paged-mqa-logits-backend` (`cutedsl` is SM100-only) and `--dsv4-attn-backend` (`auto`→`flashmla`; `trtllm` is SM100-only). Code is in `layers/attention/{dsa,nsa,dsv4}/` and `deepseek_v4_backend.py`.
  - `--dsa-triton-union 2|4` makes adjacent queries share one gathered index set. The help text calls it "mathematically exact"; treated as lossy here (operator ruling, 2026-11-08), so not used. It only applies to `triton_sparse_mla`.
  - Papers: DSA (github.com/deepseek-ai/DeepSeek-V3.2-Exp) and NSA (arXiv 2502.11089): trained-in sparsity, not approximate attention.
- **HiSparse.** `--enable-hisparse` with `--hisparse-config '{"top_k":…,"device_buffer_size":…,"host_to_device_ratio":…}'` keeps the hot top-k KV on the device and the rest on the host.
  - It is designed to be exact: it gathers the same top-k. Requirements: DSA models, `--kv-cache-dtype` bfloat16 or fp8_e4m3, and no `--enable-mixed-chunk` (`arg_groups/hisparse_hook.py`).
  - **The V4 hook refuses it** ("does not support HiSparse yet", `arg_groups/deepseek_v4_hook.py`). vLLM has `HiSparse*Manager` classes in `single_type_kv_cache_manager.py`.
- **Compressed-state rings (V4 family).** `get_compress_state_ring_size` in `deepseek_v4_memory_pool.py` sets the rows kept per request:
  - ratio 2: 2 rows, or with spec the next power of 2 ≥ 2 + drafts;
  - ratio 4: 8 rows (16 with spec);
  - ratio 128: 128 rows (256 with spec), or 1 with `SGLANG_OPT_USE_ONLINE_COMPRESS` (MTP then needs `SGLANG_EXPERIMENTAL_ONLINE_C128_MTP`).
  - Read which ratios your model uses from `compress_ratios`.
- **MLA + MTP/EAGLE.** NEXTN/EAGLE draft layers attend the latent cache, so the draft's KV is the same format. The open sglang PR #46784 fills the DSA MTP draft's prefill KV without attention (open, not in 0.5.22).

## 4. Sliding-window / local-global hybrids, attention sinks, cross-layer KV sharing

**What binds.** An SWA layer needs only `window + page` tokens per sequence, but a prefix hit needs the window **at the prefix end**, so radix caching must keep a "tail" per cached branch. Full layers grow with context. Pool ratio = SWA tokens / full tokens.
- **SGLang SWA pools.**
  - `mem_cache/swa_memory_pool.py` (`SWAKVPool`, composable MHA/MLA/DSA pools) and `mem_cache/pure_swa_radix_cache.py`. The old SWA/mamba radix caches are converging on the Unified Radix Cache (`mem_cache/unified_cache/`, issue #20415 per `mem_cache/README.md`).
  - Flags: `--swa-full-tokens-ratio` (fallback 0.8, range (0,1]) and `--disable-hybrid-swa-memory`. `SGLANG_SWA_EVICTION_INTERVAL` (default 128 decode batches between out-of-window evictions) and `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` (default True) are env vars.
  - For the V4 family, `--swa-prefix-tails` sets the number of cached prefix tails (each is one window plus one page). The default is 4 x max_running_requests, and 0 with the radix cache off. Derive it as `live sessions + fork points to keep`; a tail costs `layers x (window + page) x layout bytes` (e.g. ~3-5 MB, an estimate), so it is cheap to size generously.
  - The cookbook's MI355X agentic recipe for the V4 family uses 128-4096 tails across concurrency 1-64 (`cookbook/.../DeepSeek-V4_1.mdx` §3.6).
- **vLLM.** `SlidingWindowManager`, `RSWAManager`, `CircularBufferManager`, `ChunkedLocalAttentionManager` and `SinkFullAttentionManager` live in `vllm/v1/core/single_type_kv_cache_manager.py`. `kv_sharing_fast_prefill` (YOCO-style, arXiv 2405.05254; used by Gemma3n) is in `vllm/config/cache.py`.
- **Models.**
  - gpt-oss: alternating windowed and full layers with learned sinks. Sinks are passed in `flashattention_backend.py`, `triton_backend.py` and `trtllm_mha_backend.py`.
  - Gemma 2/3/4: `models/gemma{2,3_causal,4_causal}.py`. Gemma 4 mixes head_dim 256 SWA with 512 full layers and shares KV across layers (`attention_backend.mdx`). Gemma3n has `num_kv_shared_layers` (`models/gemma3n_causal.py`).
  - MiMo-V2: `models/mimo_v2.py`.
  - Attention-sink background: StreamingLLM arXiv 2309.17453. Its *eviction* use is forbidden here; learned sink logits as a model parameter are fine.
- **Windowed drafts and per-layer windows.**
  - A block draft may itself be sliding-window layers (e.g. 5 `sliding_attention` layers with `sliding_window 2048`; read the draft's config.json). SGLang rebuilds the draft's sliding view from committed target state on each draft forward (`speculative/dflash_worker_v2.py` ~L1062, `dflash_utils.get_dflash_attention_sliding_window_size`).
  - A per-layer window store is not shared across layers unless the config says so (e.g. the V4 family's 128-token store, cookbook §1).

## 5. MTP / draft heads tied to architectures

**What binds.** Draft cost plus verify cost against the accepted length. On hybrids, verify also pays for state rollback: D intermediate states (section 1) or a ReplaySSM ring. For DSpark, the cookbook says a step "costs meaningfully more than a plain decode step" and that the step cost does not move with accept length or block size.
- **SGLang algorithms.** `--speculative-algorithm`: EAGLE, EAGLE3, NEXTN, STANDALONE, NGRAM, DFLASH, DSPARK, UNO (`arg_groups/fields/spec.py`); also `multi_layer_eagle_*`, `frozen_kv_mtp_*`, `domino_utils` (`speculative/`).
- **NEXTN / MTP head.** Read `mtp_num_hidden_layers` from config.json and the steps, topk and draft tokens from the reference launch. With topk 1 it is a linear chain, so ReplaySSM spec applies. The cookbook notes that NEXTN without `--max-running-requests` caps concurrency at 48: check that against your lane count.
- **DFLASH block draft.**
  - DFlash (arXiv 2602.06036) is a block-diffusion drafter that proposes a whole block in one forward. The paper reports up to 6.1x on an 8B dense model and ~2.5x over EAGLE-3 (the authors' numbers).
  - Read `block_size` and `target_layer_ids` from the draft's config.json. `--speculative-dflash-block-size` is an alias of `--speculative-num-draft-tokens`.
  - Follow-ups: DFlare (arXiv 2606.02091) and D²SD (arXiv 2606.04446).
- **DSpark (the V4 family).**
  - SGLang's V4 hook refuses "speculative decoding other than DSpark" (`arg_groups/deepseek_v4_hook.py`). The draft count comes from the checkpoint, and `--speculative-dspark-block-size` sets gamma.
  - Confidence-scheduled ragged verify: `SGLANG_RAGGED_VERIFY_MODE` (default `static`) and `--speculative-dspark-sps-table-path`. Without the table the help text says the budget "degenerates to verify-all (zero throughput gain by itself)". Build the table with `sglang.benchmark.dspark_sps_profiler`. Add `--speculative-dspark-confidence-sts-path` (fit with `sglang.benchmark.dspark_sts_fit`; "losslessness is unaffected") and `--speculative-dspark-align-verify-tokens-to-graph-tier`.
  - DeepInfer's equivalent is `DEEPINFER_ENABLE_MTP_VARLEN=1`, but DeepInfer supports SM100 and Ascend only (README; [deepinfer.md](deepinfer.md)).
  - The cookbook says acceptance is "lower still on agentic traces". Measure it on the task traffic.
- **Lossless verify options.** `--speculative-use-rejection-sampling` (topk 1) and `--speculative-use-block-verification` keep the output distribution unchanged by construction. Confirm against greedy/seeded outputs.
- **Draft vocab.** A ~250k-token vocab (read `vocab_size`) makes the draft lm_head large. `--speculative-token-map` (EAGLE FR-spec style; target verify stays full-vocab) is refused for MTP drafts in at least one model path ("MTP uses its own full-vocabulary embedding and head", `arg_groups/speculative_hook.py` ~L957). Check whether your draft type accepts it.
- **Interactions.** `mamba_track_interval` must be ≥ the number of draft tokens. topk > 1 trees force dense conv windows and Triton verify. With HiCache plus unified memory, EAGLE/EAGLE3 is refused (`arg_groups/kv_cache_hook.py`). sglang PR #47494 ("dspark: Refresh Mamba tracking once per verification step", merged 2026-11-04) is NOT in 0.5.22.

## 6. Other 2025-2026 structures that change serving (brief)

- **mHC / hyper-connections (`hc_mult`, e.g. 4 in the V4 family).** The residual stream is `hc_mult` copies mixed by a Sinkhorn-normalized matrix (`hc_sinkhorn_iters`). Activation memory per token in prefill is ×`hc_mult` hidden, so size `--chunked-prefill-size` against it. The code is `models/deepseek_v4_mhc.py`. The cookbook says the mHC stats and Sinkhorn are fused and overlapped on dedicated streams automatically. Paper: hyper-connections arXiv 2409.19606; mHC arXiv id unverified.
- **Engram (n-gram hash memory at a few layers).** Its fp8 tables can be the largest weights. `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` moves them to host with output "bitwise unchanged" (cookbook §1). `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT` is `shared` (default) or `per_rank`, and only `per_rank` is reliably backed by 2 MiB pages. Code: github.com/deepseek-ai/Engram. Paper "Conditional Memory via Scalable Lookup" (arXiv id unverified).
- **Gated attention / output gate** (`attn_output_gate: true` in config; gated attention, arXiv 2505.06708, id unverified). The gate is an extra elementwise op to fuse.
- **QK-norm, partial and mrope RoPE** (`partial_rotary_factor`, e.g. 0.25 with interleaved mrope). Fusing norm, RoPE and KV-store is a launch-count win at small batch. FlashMLA ships a fused Q-norm/RoPE/attention/O-RoPE/cast kernel for the V4 family, but it is SM100-only on upstream main.
- **Large vocab lm_head.** It costs `hidden x vocab x bytes` per decode step (e.g. 2048 x 248,320 x 2 B ≈ 1.0 GB against ~6 GB of active weights, a small-active MoE). Count it in the decode roofline. `--enable-fp32-lm-head` raises precision, so it is allowed, but it costs time.
- **Diffusion LLMs.** `--dllm-algorithm`, `--dllm-algorithm-config`, `--dllm-fdfo`; models `llada2.py`, `sdar*.py`.

---

## Forbidden

- **Recurrent state below the checkpoint dtype is forbidden.** That covers `--mamba-ssm-dtype bfloat16|float16`, `SGLANG_MAMBA_SSM_DTYPE` overrides, vLLM `mamba_ssm_cache_dtype`/`mamba_cache_dtype` = bf16/fp16 when the config says float32, `--enable-mamba-cache-stochastic-rounding`, and copying cookbook cells that pin a lower state dtype.
- **`--enable-int8-mamba-checkpoint` is forbidden.** It quantizes cached radix states to int8 (`mem_cache/mamba_checkpoint_pool.py`).
- **KV below the reference launch's dtype is forbidden.** Where the reference runs auto (bf16) KV, fp8 KV is forbidden; where it already runs fp8_e4m3, anything lower (`nvfp4`, `fp4_mx_block16`, mxfp8 where the reference is fp8) is forbidden.
- **A stock attention backend is accepted as it ships** (the operator's ruling): FA3 with an fp8 KV cache casts Q and P to the KV dtype in `flashattention_backend.py`, and that is accepted. A kernel you write stays at the task's precision.
- **For a compressed-KV sparse MLA, KV or indexer formats below the reference are forbidden.** Examples: `SGLANG_DSV4_COMPRESSED_KV_LAYOUT=fp4` for ratios that are not fp4-rounded, an fp4 indexer where the reference indexer is fp8, and the opt-in `--dsv4-prefill-backend flashmla_sparse_q8` / `--dsa-prefill-backend flashmla_sparse_q8` (Q8KV8, an fp8 Q cast below the reference, forbidden). The code says the V4.1 reference indexer stores fp4 keys (`deepseek_v4_backend.py` ~L3357); verify that against the checkpoint's inference code before relying on it.
- **Opt-in FP8 or MXFP4 of BF16 projections is forbidden.** Examples: open sglang PR #46426 (KDA) and #43839 (AMD GDN MXFP4).
- **Approximate attention is forbidden.** That means token eviction, Quest/SnapKV/StreamingLLM-style window eviction, and truncated-window rebuilds. This includes SGLang `--enable-decoder-swa-bounded-replay` and `--enable-encoder-swa-bounded-replay` (the cookbook says "not numerically equivalent to full prefill"; a late layer's receptive field grows by one window per layer), vLLM `swa_bounded_replay` (**default True** for the V4 family with model runner V2, so turn it off if serving there), and DeepInfer `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=mask` or `=compact` (the default is `off`; both modes narrow the consumer SWA's visible range, `environ.py:194-200`).
- **Lossy verification is forbidden.** That means `--speculative-accept-threshold-single` or `--speculative-accept-threshold-acc` below 1.0, or any acceptance that departs from the target distribution.

## Not verified (check before relying on it)

- No upstream SM90 measurement exists for FlashInfer vs Triton GDN (an earlier engagement: cutedsl decode +2.4% on an MoE hybrid; the backends were never compared head to head). ReplaySSM on SM90: see §1; the upstream cookbook keeps H200 on the plain MTP recipe.
- Whether ReplaySSM spec composes with DFLASH's block verify on GDN in 0.5.22. The guards only reject non-static ragged modes for non-KDA models. Test it.
- Which FlashMLA commit `sgl_kernel.flash_mla` vendors in the task image, given that upstream FlashMLA dropped Hopper on 2026-09-30.
- Also marked unverified above: how an oversized checkpoint fits (§3), index-key layers (§3), the token map on NEXTN/DFLASH (§5), FlashQLA's fp32 state (§1), and the arXiv ids so marked.
