# serving-fusion: reference cards

These cards are a reference, looked up when a measurement matches one, not the space of designs: a design no card
holds is as valid. Each entry removes time between kernels of a decode, verify or short prefill step, or host time at the seam between
graph replays. Look entries up by the loss your profile names: `techniques --signal step.small_kernels`,
`techniques --skill serving-fusion`. Price the step first (SKILL.md): `fusion_price.py TRACE` splits a cycle into S
(small kernels), G (idle inside a replay), H (idle at a replay seam) and the fusable chains; `graph_padding.py
SERVER_LOG` prices the captured ladders. Both are in `skills/serving-fusion/scripts/` and need no GPU. The ceiling of
every entry here is the part of S + G + H it acts on, and it falls as batch and context grow.

Neighbours catalogued elsewhere, not repeated: overlap scheduling and the scheduler loop (serving-runtime's page; the
flag is serving-engagement's "Scheduler loop cadence"); the graph batch list as a flag (serving-engagement); making one
op single-pass, and the routing and combine kernels themselves (serving-kernels); the shared expert as a routed slot
(serving-specialize); several decode steps per host pass (serving-decode).

## Decode and verify graph ladders fitted to the batches the traffic reaches
- signals: log.graph_share, step.decode_ms, map.decode, step.small_kernels
- stage: decode
- mechanism: Each decode or verify step replays the smallest captured graph at or above its batch: the rows between the real batch and that bucket are computed and discarded, and a batch above the top bucket runs eagerly, one launch a kernel. Under speculation each padded request costs V verify rows (`V = steps + 1 = --speculative-num-draft-tokens`), and the draft-decode and draft-extend runners have ladders of their own. The stock ladder is generic (finer under speculation); the batches a closed-loop trace produces cluster at its load (c=N) and the running cap. Capturing those sizes removes the padding where step time grows with rows; where weights dominate the bytes, padding is nearly free. serving-engagement owns the flag; this entry is pricing it and, when a flag cannot express it, patching the generator.
- where: arg_groups/cuda_graph_hook.py (`generate_decode_cuda_graph_batch_sizes`), model_executor/runner/base_cuda_graph_runner.py (`_pad_to_bucket`), model_executor/runner/decode_cuda_graph_runner.py (`can_run_graph`), speculative/eagle_draft_cuda_graph_runner.py, eagle_draft_extend_cuda_graph_runner.py; `--cuda-graph-bs-decode`, `--cuda-graph-max-bs-decode`, `--disable-cuda-graph-padding`
- measure: `graph_padding.py SERVER_LOG --step-ms A,B --add 4`, with A, B the step-time fit of `decode_split.py curve`: the padded-row share, the logged steps with `cuda graph: False`, the sizes that remove most padding, and each runner's capture seconds and GB. Decode lines are one per `--decode-log-interval` steps (40 by default): launch a repeat run with 1 for a full count.
- bound: (padded rows a step) x B ms a row, as a share of the step, plus (eager share of steps) x (eager step - graph step).
- fails: the batch already sits on captured sizes; every size adds capture seconds and graph-pool memory, taken before the KV and state pools are sized; `--disable-cuda-graph-padding` captures every size from 1 to the top (the whole boot and memory cost) and runs eagerly only above it; a draft ladder that does not reach the target's top sends large batches' draft steps eager while the target replays.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/arg_groups/cuda_graph_hook.py ; https://docs.vllm.ai/en/latest/design/cuda_graphs.html ; https://nvidia.github.io/TensorRT-LLM/1.3.0rc29/features/torch_compile_and_piecewise_cuda_graph.html

```bash
python3 skills/serving-fusion/scripts/graph_padding.py "$SERVER_LOG" --add 4
grep -n "def generate_decode_cuda_graph_batch_sizes" -A32 /ref/sglang/python/sglang/srt/arg_groups/cuda_graph_hook.py
```

## Prefill and extend steps replayed in graphs
- signals: run.ttft_p90, step.prefill_ms, map.cold_prefill, log.graph_share
- stage: prefill
- mechanism: A prefill of a few hundred new tokens (a short turn appended to a cached context, the common shape in agentic traffic) launches as many kernels a layer as a decode step and is launch-bound the same way, so its TTFT falls only if those launches replay. 0.5.22 captures prefill by token-count bucket, with the breakable backend by default on CUDA: segments are captured graphs, and the functions wrapped with `eager_on_graph` (the attention and linear-attention layer calls) run eagerly between them, each break costing one graph launch and one Python call. Removing a layer type's break (a capturable attention plan; the linear-attention extend inside the graph, as upstream #45474 did) or the `full` prefill backend (fixed request slots, metadata rebuilt before the replay, padding the operator's choice) shortens the step.
- where: model_executor/runner/prefill_cuda_graph_runner.py (`can_run_graph`), runner_backend/breakable_cuda_graph_backend.py, runner_backend_utils/breakable_cuda_graph/; `eager_on_graph` in layers/radix_attention.py and layers/radix_linear_attention.py; `--cuda-graph-backend-prefill`, `--cuda-graph-max-bs-prefill`, `--cuda-graph-bs-prefill`, `--cuda-graph-max-seq-len-prefill`
- measure: `graph_padding.py SERVER_LOG`: the share of `Prefill batch` lines with `cuda graph: True`, padded tokens, batches above the top bucket; `fusion_price.py` on a trace of extend steps (H at each eager break). The number to move: TTFT of short-extend turns (`run.ttft_p90`).
- bound: (extend steps run eagerly or broken) x (their launch and break time from the trace), as a share of their TTFT; a long chunk is compute-bound and gains little. Author numbers: #45474's in-graph linear-attention extend took TTFT of 256-token prompts from 82.9 to 40.6 ms (their setup, TP4); SGLang's blog reports breakable capture 1.70x and full capture 1.93x over eager prefill on its own model.
- fails: padded tokens are real dense compute, so coarse buckets cost at the large end; work added to an eager region runs Python every replay (a fused op placed there made vLLM #56344's step 4% slower while its kernel was faster); captured shapes take graph memory; some setups auto-disable the prefill graph (the boot log says why).
- sources: https://www.lmsys.org/blog/2026-08-17-advanced-cuda-graph ; https://docs.sglang.io/advanced_features/breakable_cuda_graph.html ; https://github.com/sgl-project/sglang/pull/45474

```bash
grep -n "Capture .* prefill\|Disable .*prefill CUDA graph" "$SERVER_LOG" | head
grep -rn "eager_on_graph(" /ref/sglang/python/sglang/srt/layers | head      # what breaks the prefill graph
```

## torch.compile over the decode step
- signals: kernel.torch_glue, kernel.inductor_glue, step.small_kernels, step.decode_ms
- stage: decode
- mechanism: Inductor traces the forward and merges the elementwise and reduction ops between library calls (residual adds, casts, gates, activations, reshapes) into generated Triton kernels, which the decode graphs then capture. It acts on eager torch glue (`at::native` kernels in a trace); GEMM, attention, MoE and the engine's custom Triton kernels stay opaque calls. In 0.5.22 it applies to captured decode sizes up to `--torch-compile-max-bs` (32 by default); larger sizes replay uncompiled.
- where: `--enable-torch-compile`, `--torch-compile-max-bs`; model_executor/runner/base_cuda_graph_runner.py (the compiled sizes), decode_cuda_graph_runner.py (`enable_torch_compile`), runner_backend/tc_piecewise_cuda_graph_backend.py
- measure: `roofline step`: the `torch glue (eager)` family's ms a step is the most it can merge; boot to the first served request with the flag, against the start limit acceptance allows.
- bound: (torch glue ms a step) x (the part merged), at batches up to the compile limit.
- fails: boot: compile plus captures can take a large share of the start limit (time it); a recompile at an unseen shape mid-run; a generated kernel slower than the library one it replaced; a faster step that does not raise income because closed-loop lanes sit in their think gaps (price the channel to income first; records: `explore examples --layer fusion --signal run.income`); some weight loaders refuse it (startup_weight_load.py).
- sources: https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html ; https://vllm.ai/blog/2025-08-20-torch-compile ; https://pytorch.org/blog/accelerating-generative-ai-2/

## Programmatic dependent launch on the decode kernels
- signals: step.small_kernels, step.decode_ms, kernel.gdn_glue, kernel.attention_glue
- stage: decode
- mechanism: On compute capability 9.0 and later, a kernel launched with programmatic stream serialization starts its prologue (index math, weight prefetch) while its predecessor drains, and calls `cudaGridDependencySynchronize()` (Triton: `tl.extra.cuda.gdc_wait()`) before its first read of the predecessor's output; the predecessor may release it early with `gdc_launch_dependents()`. It works under graph capture and leaves outputs bitwise identical. In 0.5.22 many Triton kernels already launch this way behind `is_arch_support_pdl()` (fused MoE, causal conv, gated layernorm, the sigmoid-gated recurrence); the gain is in the kernels on your step that do not.
- where: kernels/ops/ (the `@triton.jit` kernels; pattern: `pdl_kwargs` in kernels/ops/mamba/causal_conv1d_triton.py), kernels/jit/utils/arch.py (`is_arch_support_pdl`); library kernels (cuBLAS, FlashInfer) have their own switches
- measure: `fusion_price.py TRACE`: G and the launches a cycle; then which of the step's top small kernels lack PDL (script).
- bound: at most G; about one launch gap a converted kernel (vLLM #64846's author measured about 0.45 us a kernel without PDL) x the converted launches a step. Author numbers on a GDN MoE hybrid (#64846, open): TPOT -3.2% at c=1, -1.1% at c=8, none at c=32.
- fails: a read of predecessor output before the wait returns stale data, silently and only sometimes: diff greedy outputs over long samples; an early trigger lets the next kernel's waiting CTAs take SM slots the current kernel needs; overlap is opportunistic, so nothing may depend on it for progress (the CUDA guide); no effect below SM90.
- sources: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html ; https://github.com/vllm-project/vllm/pull/64846

```bash
cd /ref/sglang/python/sglang/kernels/ops     # Triton kernel files without PDL; match against fusion_price's chains
comm -23 <(grep -rl "@triton.jit" . | sort) <(grep -rl "gdc_wait\|launch_pdl" . | sort) | grep -v "lora\|diffusion" | head -40
```

## Residual, norm and next-GEMM input quant in one pass
- signals: kernel.norm, kernel.fp8_quant, step.small_kernels, kernel.torch_glue
- stage: decode
- mechanism: At every layer boundary the residual add, the RMSNorm and, on a checkpoint whose GEMMs take FP8 activations, the per-token or per-group quant of the next GEMM's input are separate launches over the same row. One kernel reads the row once, adds, normalises, rounds to the bf16 value stock would produce, quantises and writes the FP8 values and scales in the layout the GEMM reads. serving-kernels owns making one op single-pass; this entry merges across ops. In 0.5.22 the fused add+norm+FP8 path (`_fused_rmsnorm_fp8_per_token_quant`) runs only on ROCm; on CUDA the quant is a launch of its own.
- where: layers/layer_boundary/residual/add_norm.py, layers/layernorm.py, layers/quantization/fp8_utils.py, kernels/ops/quantization/fp8_kernel.py (`per_token_group_quant_fp8`)
- measure: `fusion_price.py TRACE`: the chain `norm > FP8 activation quant` and its count a cycle; `roofline step` for the two families' ms a step.
- bound: the chain bound fusion_price prints x its occurrences, only where stock quantises. A closed upstream attempt (#44812): 2.33 to 1.68 us a call, its author's estimate 0.1 ms of an 81 ms step, a reviewer's A/B -0.3% to +0.5% inside a 0.9-1.3% boot-to-boot spread.
- fails: a BF16 checkpoint has no quant here, and stock already fuses add and norm; quantising the fp32 normed value instead of the bf16-rounded one changes rounding: an order change to record and diff, never a lower dtype; the GEMM's scale layout must match; one call a layer is microseconds a step.
- sources: https://github.com/sgl-project/sglang/pull/44812 ; https://vllm.ai/blog/2025-08-20-torch-compile ; https://github.com/ggml-org/llama.cpp/discussions/17621

## QK-norm, RoPE and KV-cache write in one kernel
- signals: kernel.attention_glue, kernel.kv_metadata, step.small_kernels
- stage: decode
- mechanism: Before attention a layer normalises q and k per head (models with QK-norm), rotates them, splits an output gate and stores k and v into the paged cache: three to five launches over a few KB a token. One kernel doing norm, rotation and the store (indexed by the step's cache locations) removes the launches and k's round trip through HBM. 0.5.22 has the parts: `fused_qk_gemma_rmsnorm_rope_gate` (Triton, PDL), `fused_qk_norm_rope` (sgl_kernel), and the rotary kernel's cache store (`create_fused_set_kv_buffer_arg`), which `enable_fused_set_kv_buffer` allows only for a bf16 KV pool on CUDA without SWA pools or context parallel. Which model file calls which decides what is left.
- where: `models/utils.py` under srt (`enable_fused_set_kv_buffer`, `create_fused_set_kv_buffer_arg`), layers/rotary_embedding/base.py, kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py; the model file's attention `forward` and its `save_kv_cache` argument
- measure: `fusion_price.py TRACE`: the chain `attention glue (rope/norm) > KV write / metadata` before each attention kernel, its count and bound; the greps below on your model file.
- bound: (rope, norm and store kernels a full-attention layer) - one fused kernel, x full-attention layers; a hybrid with few full-attention layers has little here.
- fails: the reference launch's KV dtype is one the fused store does not take (an FP8 cache needs its scale applied exactly as stock does); the backend still stores k itself unless the call passes `save_kv_cache=False`, so k is written twice; rotary variants (partial rotary, mrope, scaled rope) must match bit for bit.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/kernels/ops/attention/fused_qk_rmsnorm_rope_gate.py ; https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/layers/rotary_embedding/base.py

```bash
cd /ref/sglang/python/sglang/srt
grep -ln "enable_fused_set_kv_buffer" models/*.py           # model files whose rotary kernel stores K/V
grep -ln "fused_qk_gemma_rmsnorm_rope_gate\|fused_qk_norm_rope" models/*.py
```

## Gated activation and residual add in the GEMM epilogue
- signals: kernel.activation, kernel.gemm_bf16, step.small_kernels, kernel.fp8_quant
- stage: decode
- mechanism: A dense MLP at decode runs the gate-up GEMM, writes [rows, 2 x intermediate], runs SiLU-and-mul (and, with FP8 activations, a quant), then the down GEMM, whose output a separate add folds into the residual. Fused, the gate-up GEMM's epilogue applies SiLU(gate) x up (and the quant) before its one store, and the down GEMM's epilogue adds the residual. At small M the GEMMs are weight-bound, so the epilogue hides under the weight stream and the intermediate never reaches HBM. llama.cpp's fused gate/up GEMV is the same idea at one row.
- where: layers/activation.py (`SiluAndMul`), layers/linear.py (`MergedColumnParallelLinear`), the model file's MLP `forward`; kernels/ops/moe/dsv4.py (`silu_and_mul_contig_post_quant`: an activation+quant pair to start from); CUTLASS or Triton GEMM epilogues (serving-kernels has the small-M GEMM loop)
- measure: `fusion_price.py TRACE`: the `activation` kernels' time and count a layer and the chain they sit in; their bytes (2 x intermediate x rows x 2, written and read) against the GEMM's weight bytes.
- bound: (activation and residual-add kernel time) + (the intermediate's write and read at HBM bandwidth), a layer x layers; only while the new GEMM stays at its own byte floor.
- fails: stock GEMMs are cuBLAS calls that take no custom epilogue, so this is a new GEMM that must first match cuBLAS at small M; its accumulation order differs: compare at every captured row count and record an order change; MoE experts take the idea inside the grouped GEMM (serving-specialize).
- sources: https://github.com/ggml-org/llama.cpp/discussions/17621 ; https://github.com/NVIDIA/cutlass

## Linear-attention decode and verify region fused
- signals: kernel.gdn_glue, kernel.gdn_conv, kernel.gdn_recurrent, step.small_kernels, map.decode
- stage: decode
- mechanism: A linear-attention (GDN) layer's decode is projection split, conv update, gating terms, the recurrent update and a gated norm into the output projection; verify does it for V rows per request (`V = steps + 1 = --speculative-num-draft-tokens`) and writes per-token states or a replay window. 0.5.22 already fuses the split with the conv (`fused_qkvzba_causal_conv1d_update_contiguous`) and the gating with the recurrence (`fused_sigmoid_gating_recurrent.py`), with PDL on several. What is left: conv into the recurrence, the gated norm into the recurrence's epilogue, and at 1-4 requests splitting each value head over a 2-4 CTA cluster so the kernel fills the SMs (vLLM #65874, SM90+).
- where: layers/attention/linear/gdn_backend.py (`forward_decode`, `packed_decode`, `_replayssm_target_verify`), kernels/ops/attention/triton_gdn_fused_proj.py, fla/fused_sigmoid_gating_recurrent.py, fla/layernorm_gated.py, fla/gdn_replayssm_spec_decode.py; the boot log's `GDN kernel dispatcher:` line names the kernels chosen
- measure: `fusion_price.py TRACE`: chains with `GDN glue`, `GDN conv`, `GDN recurrent` and their bound; the narrow-launch share (fewer CTAs than SMs) at the served batch; layers of that type from the config.
- bound: (glue and conv kernels' time a layer) x (layers of that type) x (part removed); split-V acts on the recurrent kernel's time only where it is narrow. Author numbers (#65874): the fused verify kernel 26.2 to 14.3 us on an H100 at 1 request, +12.7% output tokens/s there, unchanged kernel time from 8 requests.
- fails: per-op fusion alone moved 0.45-0.76% end to end (#32645); verify must write the states the commit reads in stock's order, and rejected tokens leave the state as stock does; split-V off from 8 requests; state stays fp32.
- sources: https://github.com/vllm-project/vllm/pull/65874 ; https://github.com/sgl-project/sglang/pull/32645

```bash
grep -m3 "GDN kernel dispatcher" "$SERVER_LOG"
grep -n "fused_qkvzba_causal_conv1d_update_contiguous\|packed_decode" /ref/sglang/python/sglang/srt/layers/attention/linear/gdn_backend.py | head
```

## MoE front: the routing chain fused and the shared expert overlapped in the graph
- signals: kernel.moe_routing, step.small_kernels, kernel.moe_combine, map.decode
- stage: decode
- mechanism: Before the expert GEMMs a MoE layer runs the router GEMM, softmax or sigmoid with top-k and renorm, the token-to-expert alignment, a shared-expert gate and the shared expert's own GEMMs: a serial chain of short kernels. Two levers: one kernel for the routing chain (0.5.22 has `moe_fused_gate`, `sigmoid_gate_topk_renorm`, `moe_align_small_numel`; serving-kernels owns them), and the shared expert on a second stream forked and joined with events inside the captured graph, so it runs beside routing and the routed experts. Some MoE blocks in 0.5.22 already overlap in capture mode (`forward_normal_dual_stream` behind `get_is_capture_mode()` and an `alt_stream`): read yours first.
- where: the model file's MoE block (`alt_stream`, `forward_normal_dual_stream`), layers/moe/topk.py, kernels/ops/moe/shared_expert_gate.py, moe_finalize_fuse_shared.py
- measure: in a trace, the kernels from the router GEMM to the first expert GEMM a layer, and whether the shared expert's GEMMs run on a second stream beside them; `fusion_price.py` for the routing chain's bound.
- bound: overlap hides at most the shorter path a layer x MoE layers; both paths stream weights, so it gains only the idle launch and tail time, not bandwidth.
- fails: the block already overlaps; a second stream captured without a fork event and a join races or breaks the capture; breakable regions join side streams at each break; top-k ties and the renorm's order must match stock.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/layers/moe/topk.py ; https://github.com/ggml-org/llama.cpp/discussions/17621

```bash
cd /ref/sglang/python/sglang/srt/models
grep -ln "forward_normal_dual_stream" *.py               # MoE blocks that overlap the shared expert under capture
grep -n "get_is_capture_mode\|alt_stream.wait_stream" "$MODEL_FILE" | head
```

## Post-verify and draft work captured with the verify
- signals: step.draft, step.schedule_cpu, kernel.spec, map.decode, log.accept_len
- stage: decode
- mechanism: A speculative round in 0.5.22 replays the draft graph (EAGLE captures all draft steps in one graph; `SGLANG_ENABLE_SINGLE_CG_DRAFT` does it for the multi-layer draft-extend), the target verify graph and the draft-extend graph, with host work between them: verify sampling and acceptance, KV and recurrent-state commit, the next draft input. Capturing that work in graphs, staging the small inputs in one launch and moving state commits to a side stream takes the host out of the round. Upstream #45474 (merged 2026-10-27, after 0.5.22) did this for the EAGLE v2 worker behind off-by-default switches; backport the parts your worker runs. A CUDA WHILE conditional node (CUDA 12.4+) is the device-side early stop for a draft chain.
- where: speculative/eagle_worker_v2.py, eagle_worker_common.py, eagle_draft_extend_cuda_graph_runner.py, multi_layer_eagle_worker_v2.py, spec_utils.py; `prsearch show sglang 45474 --files --diff`
- measure: `fusion_price.py TRACE`: H a cycle at the served batch (the seam between verify and the next draft) and the eager kernels a cycle (sampling and commit outside any graph).
- bound: H a cycle minus what overlap already hides, as a share of the cycle, x map.decode; the draft's own kernels are not in it. Author numbers (#45474, their stack): +6.6% alone, +82.8% with a megakernel plugin that alone gave +8.4%: GPU savings show only once the host seam is gone.
- fails: the captured path must reproduce acceptance and the state commit exactly: test forced rejections and all-accept; a host value read inside a captured region freezes at capture and acceptance collapses silently; other workers (DFLASH, n-gram) are separate code; parts written for TP>1 or one attention backend do not apply.
- sources: https://github.com/sgl-project/sglang/pull/45474 ; https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/

## Host syncs and input staging at the replay seam
- signals: step.schedule_cpu, step.busy, hw.cpu_thread, thread.scheduler
- stage: host
- mechanism: Between two replays the host copies the step's inputs (positions, sequence lengths, cache locations, sampling parameters) into the graph's static buffers, one copy each, and any `.item()`, `.tolist()` or copy to pageable memory waits for the GPU to drain. One packed copy from a pinned staging buffer (upstream's `small_field_copy`, #45474: up to 16 fields in one launch), device-side arithmetic for values the next launch needs, and no syncs in the seam make the seam shorter than the GPU's own step, so overlap hides it. serving-runtime owns the loop and what overlap hides; this entry is the copies and syncs inside the seam.
- where: model_executor/runner/base_runner.py (`load_batch`), decode_cuda_graph_runner.py, model_executor/input_buffers.py, runner_utils/buffers.py; speculative/*_worker_v2.py
- measure: `fusion_price.py TRACE`: H and the eager memcpy and fill kernels a cycle; the trace's CPU rows between replays: `cudaStreamSynchronize`, `cudaMemcpyAsync` and `aten::item`, counted a cycle.
- bound: the seam's exposed time a cycle where the GPU idles through it; zero where overlap already hides the host behind the previous step.
- fails: a sync the host must branch on moves into the graph instead; a non_blocking copy from a pinned buffer reused before the copy lands changes the inputs; GPU-to-host copies need a sync before the value is read.
- sources: https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html ; https://github.com/sgl-project/sglang/pull/45474

```bash
cd /ref/sglang/python/sglang/srt     # host syncs on the decode and speculative paths
grep -rn "\.item()\|\.tolist()\|\.cpu()\|synchronize()" model_executor/runner speculative | grep -v "#.*item" | wc -l
```

## Attention metadata prepared in one graph launch
- signals: kernel.kv_metadata, step.schedule_cpu, step.small_kernels
- stage: host
- mechanism: Each replay, the attention backends rebuild their index arrays (page tables, kv indptr, cumulative lengths, split plans) outside the graph in `init_forward_metadata_out_graph`: dozens of small torch ops whose host dispatch is the cost at small batch. 0.5.22 can capture that prep once per replay key into a small graph (`SGLANG_ENABLE_METADATA_GLUE_GRAPH=1`, experimental, off by default), taken only on padding-free replays; the other route is one Triton kernel building the indices from the request pool (`create_flashinfer_kv_indices_triton`).
- where: model_executor/runner/metadata_glue_graph.py, decode_cuda_graph_runner.py, layers/attention/flashinfer_backend.py, triton_backend.py, flashattention_backend.py (`init_forward_metadata_*`), kernels/ops/kvcache/kv_indices.py
- measure: CPU time of `init_forward_metadata_out_graph` a replay in the trace's CPU rows; the `KV write / metadata` kernels a cycle; the padding-free share of replays (`graph_padding.py`: steps whose batch is a captured size).
- bound: that host time a cycle where it is exposed (part of H), x the padding-free share of replays.
- fails: a backend that computes plan values on the host each replay must not be glued: capture freezes them and acceptance collapses silently (the module's docstring; DFLASH-family verify is forced off); a capture failure disables it for the run; padded replays keep the eager prep.
- sources: https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/model_executor/runner/metadata_glue_graph.py ; https://arxiv.org/abs/2501.01005

## Persistent kernel per layer
- signals: step.decode_ms, step.small_kernels, step.busy, map.decode
- stage: decode
- mechanism: One launch for a layer's mixer and one for its feed-forward block: CTAs stay resident, hand off between stages through device-side counters, and prefetch the next stage's weights while they wait, so the layer has no launch, tail or pipeline-fill gap between its stages. The structure of AMD's K1/K2 split (SGLang #43558, closed for an out-of-tree port): K1 is the whole linear-attention mixer from the residual add to the gated norm, K2 the output projection, residual, norm and FFN, both bit-identical to stock below a row cap, stock above it.
- where: the model file's decoder layer `forward` behind your own switch; kernels in a builder's worktree; Mirage's static-megakernel headers as a readable delta-rule reference (https://github.com/mirage-project/mirage)
- measure: `fusion_price.py TRACE`: S + G inside one layer type (the chains between its big GEMMs) and the narrow-launch share; the largest `batch x V` rows (`V = steps + 1 = --speculative-num-draft-tokens`) the run commits, which sizes the row cap.
- bound: S + G of that layer type x its layers, minus what PDL or fusion already took; the byte floor is untouched. Author numbers (#43558, AMD, dense hybrid): TPOT -37.6% to -41.4% at c=1-4, none above the row cap; serving throughput +14-27% at c=4.
- fails: a grid larger than the CTAs resident at once spins forever; counters that count arrivals without identity; stages too small to fill the SMs; a row cap below the verify rows silently sends steps to stock; repacked weight copies take KV and state pool memory; most published persistent kernels target other architectures.
- sources: https://github.com/sgl-project/sglang/pull/43558 ; https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles ; https://arxiv.org/abs/2512.22219

## Whole-step megakernel
- signals: step.decode_ms, step.busy, step.small_kernels, step.schedule_cpu
- stage: decode
- mechanism: The whole decode step (all layers, sampling) is one persistent kernel driven by a task list in global memory: each SM pulls tasks (a GEMM tile, an attention split), dependencies are counters instead of kernel boundaries, and weight prefetch crosses layer boundaries. Data-dependent work (MoE routing, ragged batches) becomes queues that tasks claim at run time. It is the last stage, taken when a per-layer kernel shows the layer boundaries are what is left.
- where: no SM90 version for these model structures in the engine; templates: Cohere's published H100 BF16 MoE megakernel (batch 1-8, decode only), Mirage MPK, Hazy Research's megakernels; Event Tensor for dynamic shapes
- measure: T against the byte floor F (`roofline run`): with T/F near 1 nothing is left; otherwise T - F bounds it; batch and verify rows from `roofline run`.
- bound: T - F at the committed batch, as a share of map.decode; it falls with batch because bytes grow. Published: Cohere 1.58x vLLM at batch 1, 1.14-1.32x at batch 8, 62% of its bandwidth ceiling; vLLM RFC #60904 (AMD) 2.31x at batch 1, 1.51x at batch 8; MPK up to 1.7x lower latency.
- fails: gains fall with batch; prefill is not covered; a hybrid with recurrent state and speculative verify is weeks of work; Mirage's draft PR #746 for a GDN MoE hybrid still had a realized step 1.41-1.88x its own critical path, put on dispatch and packing.
- sources: https://cohere.com/blog/megakernels ; https://github.com/cohere-ai/cohere-megakernel ; https://arxiv.org/abs/2512.22219 ; https://arxiv.org/abs/2604.13327 ; https://github.com/vllm-project/vllm/issues/60904 ; https://github.com/mirage-project/mirage/pull/746
