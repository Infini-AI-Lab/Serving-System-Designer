#!/bin/bash
# Offline tests of `roofline step` and roofline's engine-log reader on synthetic fixtures with a known answer: SGLang
# 0.5.22's step[...] spans (step time, forwards by kind and batch), the kernel registry (families of the kernels the
# old regexes misread, unknown kernels by name), the fallback for traces without step spans, and the log fields (the
# target model's KV pool, cuda graph, pending tokens, accept rate, retractions). No GPU, no server.
# Usage: bash agents/s800-old/test_roofline_traces.sh
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL="$HERE/skills/serving-measurement/roofline"
T="$(mktemp -d "${TMPDIR:-/tmp}/test_roofline_traces.XXXXXX")"
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL: $*"; exit 1; }
PY="$(command -v python3)"

# ---- a 0.5.22-shaped decode window: 12 speculative iterations 10 ms apart, each a VERIFY forward (its GPU span copied on
# two streams under one External id, as the profiler writes it) and a DRAFT forward, between them every scheduler
# annotation the engine emits (the old reader diffed them all), and an eager kernel between forwards.
"$PY" - "$T" <<'PY' || fail "writing the fixture traces"
import gzip, json, sys
out = sys.argv[1]
ext = [1000]
def X(cat, name, ts, dur, pid=0, tid=7, **args):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": pid, "tid": tid, "args": args}
def kernels(t0, names):
    ev, t = [], t0
    for name, dur in names:
        ev.append(X("kernel", name, t, dur, correlation=ext[0]))
        ext[0] += 1
        t += dur + 5
    return ev, t
VERIFY = [("void flashinfer::BatchPrefillWithPagedKVCacheKernel<true, flashinfer::KernelTraits<(flashinfer::MaskMode)1, 64u>>", 3000),
          ("fused_moe_kernel", 2000), ("nvjet_sm90_tst_64x16_64x16_2x4_h_bz_splitK_TNT", 800),
          ("void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16>", 200),
          ("void count_and_sort_expert_tokens_kernel<int>(int const*, int*, int*, unsigned long, bool)", 100),
          ("void sglang::per_token_group_quant_flat_kernel<sglang::QuantTrait<__nv_bfloat16, __nv_fp8_e4m3, 128u>>", 100),
          ("my_mystery_kernel", 400)]
DRAFT = [("fused_moe_kernel", 500), ("void flashinfer::sampling::RadixTopKKernel_Unified<1024u>", 50)]
ev = []
for i in range(12):
    t0 = 1_000_000 + i * 10_000
    for k, (name, d) in enumerate([("scheduler.get_next_batch_to_run", 200), ("scheduler.run_batch", 300),
                                    ("scheduler.process_batch_result", 150), ("scheduler.recv_requests", 20)]):
        ev.append(X("user_annotation", name, t0 - 3000 + k * 400, d, pid=9, tid=9))
    e = ext[0]; ext[0] += 1
    ev.append(X("user_annotation", "step[VERIFY bs=4]", t0 - 1500, 300, pid=9, tid=9, **{"External id": e}))
    ks, t = kernels(t0, VERIFY)
    ev += ks
    ev.append(X("gpu_user_annotation", "step[VERIFY bs=4]", t0, t - t0, tid=13, **{"External id": e}))
    ev.append(X("gpu_user_annotation", "step[VERIFY bs=4]", t0 + 100, t - t0 - 300, tid=21, **{"External id": e}))
    e = ext[0]; ext[0] += 1
    ks, t2 = kernels(t + 100, DRAFT)
    ev += ks
    ev.append(X("gpu_user_annotation", "step[DRAFT bs=4]", t + 100, t2 - t - 100, tid=13, **{"External id": e}))
    ev.append(X("kernel", "_fused_mamba_state_scatter_with_mask_kernel", t2 + 200, 300, correlation=ext[0]))
    ext[0] += 1
with gzip.open(f"{out}/decode.json.gz", "wt") as f:
    json.dump({"traceEvents": ev}, f)
# A mixed window: two EXTEND iterations (with the draft model's extend, toks=) then three DECODE ones.
ev = []
kinds = ["EXTEND bs=1 toks=8192", "EXTEND bs=2 toks=4096", "DECODE bs=3", "DECODE bs=3", "DECODE bs=3"]
for i, (kind, t0) in enumerate(zip(kinds, [2_000_000, 2_050_000, 2_090_000, 2_098_000, 2_106_000])):
    ks, t = kernels(t0, [("void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<>>>", 5000 if "EXTEND" in kind else 2000)])
    ev += ks
    ev.append(X("gpu_user_annotation", f"step[{kind}]", t0, t - t0, tid=13, **{"External id": 50 + i}))
    if "EXTEND" in kind:
        ev.append(X("gpu_user_annotation", f"step[DRAFT {kind.split(' ', 1)[1]}]", t + 50, 500, tid=13, **{"External id": 80 + i}))
        ev += kernels(t + 60, [("fused_moe_kernel", 400)])[0]
with gzip.open(f"{out}/mixed.json.gz", "wt") as f:
    json.dump({"traceEvents": ev}, f)
# An older engine: no step spans, several scheduler annotations per 7 ms step.
ev = []
for i in range(10):
    t0 = 3_000_000 + i * 7_000
    for k, name in enumerate(["scheduler.get_next_batch_to_run", "scheduler.run_batch", "scheduler.process_batch_result"]):
        ev.append(X("user_annotation", name, t0 + k * 300, 100, pid=9, tid=9))
    ev += kernels(t0 + 1000, [("fused_moe_kernel", 5000)])[0]
with gzip.open(f"{out}/old.json.gz", "wt") as f:
    json.dump({"traceEvents": ev}, f)
PY

out=$("$PY" "$RL" step "$T/decode.json.gz") || fail "roofline step on the 0.5.22 decode fixture: $out"
grep -q "decode median 10.00 ms, p90 10.00 ms" <<< "$out" || fail "step time is not the 10 ms iteration: $out"
grep -qE "^decode +VERIFY +4 +- +12 +10.00" <<< "$out" || fail "no VERIFY bs=4 row with its 10 ms step: $out"
grep -qE "^decode +DRAFT +4 +- +12 +- " <<< "$out" || fail "no DRAFT bs=4 row: $out"
grep -q "^12 steps, " <<< "$out" || fail "steps are not the 12 target forwards: $out"
grep -q "Outside every step span: 0.30 ms/step" <<< "$out" || fail "the eager kernel between forwards is not reported: $out"
"$PY" - "$out" <<'PY' || fail "the kernel families"
import re, sys
out = sys.argv[1]
fam = {}
for line in out.splitlines():
    m = re.match(r"\s+[\d.]+\s+[\d.]+%\s+[\d.]+\s+[\d.]+\s+(.+?)\s{2,}(\S.*)$", line)
    if m:
        fam[m.group(2)[:30]] = m.group(1)
want = {"void flashinfer::BatchPrefillWi": "attention", "nvjet_sm90_tst_64x16_64x16_2x4": "GEMM (BF16, cuBLAS)",
        "void cublasLt::splitKreduce_ke": "GEMM (BF16, cuBLAS)", "void count_and_sort_expert_tok": "MoE routing",
        "void sglang::per_token_group_q": "FP8 activation quant", "fused_moe_kernel": "MoE experts", "my_mystery_kernel": "unknown"}
for k, v in want.items():
    got = next((f for n, f in fam.items() if n.startswith(k[:28])), None)
    assert got == v, (k, got, fam)
assert "other" not in out.split("By family")[1].split("Unknown to")[0], out
assert re.search(r"Unknown to the registry: 1 kernels, .*\n\s+[\d.]+ ms/step  my_mystery_kernel", out), out
PY
echo "ok: roofline step reads 0.5.22's step spans (10 ms step, not the scheduler-annotation gaps) and names the kernels' families"

out=$("$PY" "$RL" step "$T/mixed.json.gz") || fail "roofline step on the mixed fixture: $out"
grep -q "decode median 8.00 ms" <<< "$out" && grep -q "prefill median 45.00 ms" <<< "$out" || fail "decode and prefill steps are not timed apart: $out"
grep -qE "^prefill +EXTEND +1 +8192 +1 +50.00" <<< "$out" && grep -qE "^prefill +DRAFT +2 +4096 +1 +- " <<< "$out" \
  || fail "the EXTEND rows or the draft model's extend (toks=) are missing or misfiled: $out"
grep -qE "^decode +DECODE +3 +- +3 " <<< "$out" || fail "no DECODE bs=3 row: $out"
echo "ok: a mixed window times decode and prefill apart, by kind, batch and tokens; a draft extend with toks= is prefill"

out=$("$PY" "$RL" step "$T/old.json.gz") || fail "roofline step on the pre-0.5.22 fixture: $out"
grep -q "Step time: median 7.00 ms" <<< "$out" || fail "without step spans, the step is not one get_next_batch_to_run to the next: $out"
echo "ok: without step spans, the step runs from one scheduler.get_next_batch_to_run to the next"

# ---- the registry on the names that matter, straight from the module
"$PY" - "$RL" <<'PY' || fail "the kernel registry"
import importlib.machinery as m, importlib.util as u, sys
s = u.spec_from_loader("rl", m.SourceFileLoader("rl", sys.argv[1])); r = u.module_from_spec(s); s.loader.exec_module(r)
cases = {
    "void flashinfer::BatchPrefillWithPagedKVCacheKernel<true, flashinfer::KernelTraits<>>": "attention",
    "void flashinfer::PersistentVariableLengthMergeStatesKernel<8u, 32u>": "attention",
    "void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<>>>": "attention",
    "nvjet_sm90_tst_128x48_64x9_4x1_v_bz_splitK_TNT": "GEMM (BF16, cuBLAS)",
    "void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16>": "GEMM (BF16, cuBLAS)",
    "void deep_gemm::sm90_fp8_gemm_1d2d_impl<(cute::UMMA::Major)0, 0u>": "GEMM (FP8)",
    "void count_and_sort_expert_tokens_kernel<int>(int const*, int*)": "MoE routing",
    "void moe_align_block_size_kernel<int>(int const*)": "MoE routing",
    "_router_triton_kernel": "MoE routing",
    "fused_moe_kernel": "MoE experts",
    "_moe_sum_reduce_kernel": "MoE combine / shared gate",
    "void sglang::per_token_group_quant_flat_kernel<sglang::QuantTrait<>>": "FP8 activation quant",
    "fused_sigmoid_gating_delta_rule_update_kernel": "GDN recurrent",
    "kernel_cutlass_kernel_flashinfergdn_kernelsdelta_rule_dsldelta_rule_cp_sm90CPDeltaRulePrefillSm90_object": "GDN prefill (chunk)",
    "gdn_replayssm_spec_circular_kernel": "GDN verify state (ReplaySSM)",
    "_causal_conv1d_update_kernel": "GDN conv",
    "_layer_norm_fwd_1pass_kernel": "GDN glue (proj/gating/norm)",
    "_fused_mamba_state_scatter_with_mask_kernel": "state commit (scatter)",
    "kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object": "norm",
    "void sglang::act_and_mul_kernel<__nv_bfloat16>": "activation",
    "void flashinfer::sampling::RadixTopKKernel_Unified<1024u>": "sampling",
    "_draft_topk1_partial_argmax_kernel": "speculative (draft/verify)",
    "void sglang::store_kvcache_kernel<1024l>": "KV write / metadata",
    "create_flashinfer_kv_indices_triton": "KV write / metadata",
    "_fused_qk_rmsnorm_rope_gate_kernel": "attention glue (rope/norm)",
    "triton_poi_fused_add_arange_0": "compiled glue (inductor)",
    "void at::native::elementwise_kernel<128, 4>": "torch glue (eager)",
    "a_kernel_nobody_wrote_a_row_for": "unknown",
}
bad = {n: (r.family(n), want) for n, want in cases.items() if r.family(n) != want}
assert not bad, bad
assert all(len(row) == 4 and row[3].startswith("serving-") for row in r.KERNELS), "every registry row names its source and owner skill"
assert r.kernel_entry("fused_moe_kernel")[1] and r.kernel_entry("fused_moe_kernel")[2] == "serving-kernels"
PY
echo "ok: the kernel registry files flashinfer verify attention, cuBLAS split-K, MoE sort and FP8 quant where they belong"

# ---- the engine log: the target's KV pool (not the draft's, printed second), and the fields the old parser dropped
"$PY" - "$RL" <<'PY' || fail "the engine-log reader"
import importlib.machinery as m, importlib.util as u, sys
s = u.spec_from_loader("rl", m.SourceFileLoader("rl", sys.argv[1])); r = u.module_from_spec(s); s.loader.exec_module(r)
log = """[2026-11-06 09:11:41] server_args={'model_path': '/models/Qwen3.6-35B-A3B', 'speculative_algorithm': 'NEXTN'}
[2026-11-06 09:12:07] Mamba Cache is allocated. max_mamba_cache_size: 323, conv_state size: 0.44GB, ssm_state size: 18.98GB
[2026-11-06 09:12:07] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 1163789, K size: 11.10 GB, V size: 11.10 GB
[2026-11-06 09:12:07] Memory pool end. avail mem=27.70 GB
[2026-11-06 09:12:07] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 400000, K size: 0.38 GB, V size: 0.38 GB
[2026-11-06 09:12:40] max_total_num_tokens=1163789, chunked_prefill_size=8192, max_running_requests=48
[2026-11-06 09:12:46] Prefill batch, #new-seq: 1, #new-token: 8192, #cached-token: 0, full token usage: 0.01, mamba usage: 0.01, #running-req: 3, #queue-req: 2, #pending-token: 30000, cuda graph: False, input throughput (token/s): 12000.00
[2026-11-06 09:12:47] Decode batch, #running-req: 4, #full token: 9000, full token usage: 0.01, mamba num: 8, mamba usage: 0.02, accept len: 2.50, accept rate: 0.50, cuda graph: True, gen throughput (token/s): 400.00, #queue-req: 0
[2026-11-06 09:12:48] Decode batch, #running-req: 50, #full token: 90000, full token usage: 0.08, mamba num: 100, mamba usage: 0.30, accept len: 2.10, accept rate: 0.30, cuda graph: False, gen throughput (token/s): 900.00, #queue-req: 3
[2026-11-06 09:12:49] KV cache pool is full. Retract requests. #retracted_reqs: 2, #new_tokens_gained: 4096, #mamba_num_gained: 2, #new_token_ratio: 0.4000 -> 0.6000
[2026-11-06 09:12:50] Prefill batch, #new-seq: 1, #new-token: 2048, #cached-token: 6000, full token usage: 0.02, mamba usage: 0.02, #running-req: 4, #queue-req: 0, #pending-token: 10000, cuda graph: True, input throughput (token/s): 11000.00
"""
tail = r.LogTail()
rows = tail.scan(log)
assert (tail.kv_tokens, tail.draft_kv_tokens, tail.state_slots) == (1163789, 400000, 323), (tail.kv_tokens, tail.draft_kv_tokens, tail.state_slots)
assert [x["k"] for x in rows] == ["p", "d", "d", "r", "p"], rows
assert rows[1]["cuda_graph"] == 1.0 and rows[2]["cuda_graph"] == 0.0 and rows[0]["cuda_graph"] == 0.0, rows
assert rows[3]["retracted_reqs"] == 2, rows[3]
# A second server in the same appended log: its own pools, not the first one's.
tail.scan("[x] server_args={'model_path': '/m'}\n[x] SWA KV Cache is allocated. dtype: torch.bfloat16, #tokens: 99, K size: 0.01 GB\n"
          "[x] Full KV Cache is allocated. dtype: torch.bfloat16, #tokens: 777, K size: 1.00 GB, V size: 1.00 GB\n")
assert (tail.kv_tokens, tail.draft_kv_tokens) == (777, 0), (tail.kv_tokens, tail.draft_kv_tokens)
# The analysis carries them, and the cache model runs on the target's pool.
gpu = {"gr": 99, "sm": 90, "dram": 40, "util": 100}
counter_rows = [{"t": i, "gpu": [gpu], "log": [row] if i < len(rows) else [], "kv_tokens": 1163789, "draft_kv_tokens": 400000}
                for i, row in enumerate(rows + [None] * 4)]
for row in counter_rows:
    row["log"] = [x for x in row["log"] if x]
sessions = [{"requests": [{"base": None, "keep": 0, "add": 160}]} for _ in range(3)]
recs = [{"position": i % 3, "session": i % 3, "request": 0, "t_send": i, "t_last": i + .1, "t_first": i + .05,
         "input_tokens": 10240, "cached_tokens": 0} for i in range(6)]
a = r.analyse(counter_rows, recs, {}, {}, sessions)
sv = a["serving"]
assert sv["kv_pool_tokens"] == 1163789 and sv["draft_kv_pool_tokens"] == 400000, sv
assert a["cache"]["pool_tokens"] == 1163789, a["cache"]
assert sv["decode_graph_share"] == 0.5 and sv["prefill_graph_share"] == 0.5 and sv["decode_eager_batches"] == {50: 1}, sv
assert sv["pending_tokens_max"] == 30000 and sv["accept_rate_mean"] == 0.4, sv
assert sv["retractions"] == 1 and sv["retracted_reqs"] == 2, sv
text = "\n".join(r.report_lines({"id": "M1"}, a, r.verdicts(a, {}), {}))
for want in ("CUDA graph on 50% of decode lines", "decode without a graph at batch 50 (1x)", "tokens waiting for prefill",
             "draft accept rate 0.40", "1 retractions (2 requests)", "KV pool 1,163,789 tokens (draft model's own pool 400,000)"):
    assert want in text, (want, text)
PY
echo "ok: the cache model uses the target model's KV pool, and roofline run reports cuda graph, pending tokens, accept rate and retractions"
echo "ok: all roofline trace tests passed"
