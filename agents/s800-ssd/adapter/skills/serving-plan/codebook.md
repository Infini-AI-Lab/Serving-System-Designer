# Signal codebook (generated from codebook.json by codebook_page.py; edit the json)
Pick the signal of the loss you attack (top loss in `explore map`, `roofline run`, `roofline step`): its row gives the SGLang 0.5.22 code (python/sglang/), designs.md families, owner.
Declare it on the design: `explore add|edit ... --signal ID --signal-from M<k>`. Every run filed under the design reads it back beside income.
Rows with a field (run., map., cache., most hw.) are read from the filed run, the rest with the command in **bold** or [ ]; step., kernel. from its summary.json. Fields, confirms: the json.

| id | meaning | code | designs | owner |
|---|---|---|---|---|
| **run.** | **explore file: the traffic result** | | | |
| run.income | income per GPU-hour of the run | - | - | serving-measurement |
| run.cache_hit | cached prompt tokens over prompt tokens | unified_radix_cache:match_prefix | C1, C4, C6, S1 | serving-cache |
| run.ttft_p90 | the tail wait for a first token | scheduler:get_new_batch_prefill | S1, S2, S3, C1 | serving-scheduler |
| run.decode_p10 | the slow tail of streaming speed | scheduler:update_running_batch | S3, S4, SP1, K1, K6 | serving-kernels |
| **map.** | **explore map M<k>: shares of request time** | | | |
| map.decode | request time spent streaming | decode_cuda_graph_runner:execute | SP1, SP2, SP3, K1, K2, K4, K6, E1 | serving-kernels |
| map.cold_prefill | first turns and long new suffixes being prefilled | flashattention_backend:forward_extend | K3, K5, S3 | serving-kernels |
| map.thrash | previously cached turns prefilled again | unified_radix_cache:_evict | C1, C2, C4, C6, A2 | serving-cache |
| map.warm_wait | cached requests waiting | schedule_policy:calc_priority | S1, S2, C3 | serving-scheduler |
| map.stall | decoding requests waiting while the GPU runs other requests' prefill (the engine's batch log) | scheduler:get_next_batch_to_run | S2, S3, S4 | serving-scheduler |
| map.queue | requests waiting in the scheduler's queue for admission (the engine's batch log) | schedule_policy:add_one_req | S1, S2, C3 | serving-scheduler |
| map.thrash_tokens | tokens re-prefilled that the run had cached before | unified_radix_cache:_evict | C1, C2, C6 | serving-cache |
| map.uncached_tokens | prompt tokens prefilled | eager_runner:_execute_extend | K3, K5, S3 | serving-kernels |
| **cache.** | **roofline run: the cache model's lost hits** | | | |
| cache.capacity_loss | hit rate an infinite pool adds over perfect eviction | unified_radix_cache:init_hicache | C4, C6 | serving-cache |
| cache.policy_loss | hit rate perfect eviction would add over LRU | evict_policy | C1, C2, C4, S1 | serving-cache |
| cache.other_loss | hit rate the token pool does not explain | mamba:prepare_for_caching_req | C1, C2, C3, C6, A2 | serving-cache |
| **hw.** | **roofline run: counters, verdicts** | | | |
| hw.decode_hbm | decode HBM traffic in % of the counter's peak | fp8:apply | SP1, K4, A1 | kda |
| hw.decode_step | decode step ms by batch against its HBM floor | decode_cuda_graph_runner:execute | E1, E2, K1, K4 | serving-fusion |
| hw.prefill_hbm | prefill HBM traffic in % of peak | flashattention_backend:forward_extend | K3, K5 | kda |
| hw.prefill_tensor | tensor-unit use in prefill | flashattention_backend:forward_extend | K3, K5, S3 | serving-kernels |
| hw.prefill_share | share of the run's seconds the GPU spent in prefill | eager_runner:_execute_extend | K3, K5, S3, C1, C2 | serving-kernels |
| hw.cpu_thread | busiest server thread in decode, in cores | scheduler:event_loop_overlap | E2, A1, C5 | serving-specialize |
| hw.pcie | PCIe peak against the measured host-to-device rate | cache_controller:write | C4, C5 | serving-cache |
| **log.** | **roofline run M<k>: engine log fields** | | | |
| log.kv_pool | KV pool use at decode, p95 | kv_cache_configurator:_profile_available_bytes | C3, A2, SP5 | serving-cache |
| log.state_pool | recurrent-state slot use at decode, p95, with KV free | memory_pool:MambaPool | C3, A2 | serving-cache |
| log.state_per_request | state slots per running request | allocation_sizing:get_mamba_tracking_slots | C3 | serving-cache |
| log.queue | queued requests at decode, p90 | schedule_policy:add_one_req | S1, S2, C3 | serving-scheduler |
| log.stall | decode request-seconds spent behind other requests' prefill batches | scheduler:get_next_batch_to_run | S2, S3, S4 | serving-scheduler |
| log.pending_tokens | tokens waiting for prefill, p90 | schedule_policy:add_chunked_req | S2, S3, S4 | serving-scheduler |
| log.accept_len | accepted tokens per verify step | dflash_worker_v2:_accept_block | SP1, SP2, SP4 | serving-speculative-decoding |
| log.graph_share | decode lines run inside a CUDA graph | decode_cuda_graph_runner:can_run_graph | E1 | serving-specialize |
| log.retractions | requests retracted because decode ran out of memory | schedule_batch:retract_decode | C3, A2 | serving-cache |
| **step.** | **profile-traffic --stage decode (prefill_ms: --stage prefill), or roofline step <trace>** | | | |
| step.decode_ms | decode step time p50 from the engine's step spans | model_runner:forward | SP1, K1, K4, K6, E1 | serving-kernels |
| step.prefill_ms | prefill step time p50 | scheduler:init_chunked_prefill | S3, S4, K3, K5 | serving-scheduler |
| step.busy | GPU busy within the decode window | scheduler:event_loop_overlap | E2, A1 | serving-specialize |
| step.small_kernels | kernels under 20 us per step [`roofline step <trace>`] | layernorm:forward_cuda | K4, E1 | serving-fusion |
| step.draft | draft forward time against the verify forward, from the step spans [`roofline step <trace>`] | eagle_worker_v2:draft | SP3, SP5 | serving-speculative-decoding |
| step.schedule_cpu | CPU time per step in scheduling and result processing [`profile-traffic --with-stack`] | scheduler:get_next_batch_to_run | E2, S1, A1 | sglang-engineer |
| **kernel.** | **ms/step per roofline kernel family: profile-traffic --stage decode (gdn_prefill, inductor_glue: prefill)** | | | |
| kernel.ssm | `SSM (Mamba2)` | ssd_combined:mamba_chunk_scan_combined | K1, A1 | serving-kernels |
| kernel.gdn_prefill | `GDN prefill (chunk)` | chunk:chunk_gated_delta_rule | K1, C2 | serving-kernels |
| kernel.gdn_verify_state | `GDN verify state (ReplaySSM)` | gdn_replayssm_spec_decode:gdn_replayssm_spec_decode | C3, K1, K6 | serving-speculative-decoding |
| kernel.gdn_recurrent | `GDN recurrent` | fused_sigmoid_gating_recurrent:fused_sigmoid_gating_delta_rule_update | K1, K6 | serving-kernels |
| kernel.gdn_conv | `GDN conv` | causal_conv1d_triton:causal_conv1d_update | K1, K4 | serving-kernels |
| kernel.state_commit | `state commit (scatter)` | mamba_state_scatter_triton:fused_mamba_state_scatter_with_mask | E1, E2, C3 | serving-cache |
| kernel.gdn_glue | `GDN glue (proj/gating/norm)` | triton_gdn_fused_proj:fused_qkvzba_split_reshape_cat_contiguous | K4 | serving-fusion |
| kernel.spec | `speculative (draft/verify)` | eagle_utils:verify_tree_greedy_func | SP2, SP3 | serving-speculative-decoding |
| kernel.kv_metadata | `KV write / metadata` | metadata:normal_decode_set_metadata | E2, A1, K4 | serving-fusion |
| kernel.attention | `attention` | flashattention_backend:forward_decode | K3, K5, K6, SP2 | serving-kernels |
| kernel.attention_glue | `attention glue (rope/norm)` | fused_qk_rmsnorm_rope_gate:fused_qk_gemma_rmsnorm_rope_gate | K4 | serving-fusion |
| kernel.moe_routing | `MoE routing` | topk:fused_topk | K4, K2 | serving-kernels |
| kernel.moe_combine | `MoE combine / shared gate` | fused_moe_triton_kernels:moe_sum_reduce_triton | K2, K4 | serving-kernels |
| kernel.moe_experts | `MoE experts` | fused_moe_triton_kernels:fused_moe_kernel | K2 | serving-kernels |
| kernel.fp8_quant | `FP8 activation quant` | fp8_kernel:sglang_per_token_group_quant_fp8 | K4 | serving-fusion |
| kernel.gemm_fp8 | `GEMM (FP8)` | entrypoint:gemm_nt_f8f8bf16 | K4, A1 | deepgemm-engineer |
| kernel.gemm_bf16 | `GEMM (BF16, cuBLAS)` | unquant:apply | K4, A1 | serving-kernels |
| kernel.gemm_other | `GEMM (other)` | linear:LinearBase | K4 | serving-kernels |
| kernel.norm | `norm` | layernorm:forward_cuda | K4 | serving-fusion |
| kernel.activation | `activation` | activation:forward_cuda | K2, K4 | serving-fusion |
| kernel.sampling | `sampling` | sampler:forward | A1 | serving-specialize |
| kernel.communication | `communication` | custom_all_reduce:CustomAllreduce | A1 | serving-kernels |
| kernel.inductor_glue | `compiled glue (inductor)` | backend:SGLangBackend | E1, K4 | serving-fusion |
| kernel.torch_glue | `torch glue (eager)` | eager_runner:_execute_decode | A1, E2 | serving-specialize |
| **thread.** | **py-spy, or the busiest thread** | | | |
| thread.scheduler | where the scheduler thread's time goes [`py-spy dump --pid <scheduler>`] | scheduler:event_loop_overlap | E2, C5, A1 | sglang-engineer |
| thread.tokenizer | tokenizer or detokenizer as the busiest thread [`roofline run M<k>, then py-spy dump --pid <it>`] | tokenizer_manager:_handle_batch_output | A1 | serving-specialize |
| **ncu.** | **roofline kernel --ncu NAME -- <repro>** | | | |
| ncu.memory_bound | DRAM throughput far above SM throughput, long-scoreboard stalls | flashinfer_backend:forward_extend | K1, K3, K6 | kda |
| ncu.occupancy | achieved occupancy low, a small grid or a tail | flashinfer_backend:forward_extend | K6, K1, K2 | kda |
| ncu.tensor_pipe | tensor pipe low on a GEMM-like kernel | fused_moe_triton_kernels:fused_moe_kernel | K2, K3 | kda |
