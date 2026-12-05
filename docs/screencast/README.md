# Screencast

[`screencast.mp4`](screencast.mp4) — the **Serving System Designer: Dual-Loop Agent Harness for Specialized LLM Serving** screencast (`2 min 28 s`, `1920×1080`, `30 fps`, narrated H.264 + AAC stereo), with burned-in captions and companion [`screencast.srt`](screencast.srt). [`screencast-720p.mp4`](screencast-720p.mp4) is the same video at 1280×720 (under 10 MB), the copy played inline in the top-level README:

| Time | Chapter | What is shown |
| --- | --- | --- |
| `0:00` | — | **Opening Hook & Title**: `Qwen3.8-27B FP8` on `1× H200 NVL` from `$25.51/GPU-h` (default SGLang) to `$105.56/GPU-h` (`4.14×`) after 10 hours with SSD |
| `0:15` | `01 Problem` | **Deployment-Specific Bottlenecks**: Multiplicative speedup breakdown across all six frontier deployments (`Config & Load`, `Model-Specific`, `Custom Kernels`, `State / KV Cache`, `Speculative`) |
| `0:28` | `02 Challenge` | **Why Single-Loop Agents Fall into Config Tuning**: (1) One shared clock means every hour of design idles the GPU; (2) costly closed-loop replays + collapsing unscreened hit rates (`67% → 45% → 14% → 0%`); (3) zero-design, zero-breakage launch settings become the local retreat (`0/83` DeepSeek, `2/39` late Sonnet vs. `16/46` with SSD) |
| `0:53` | `03 Solution` | **Concurrent Dual-Loop Harness**: Animated overview: the GPU-owning inner loop (profile → bottleneck → choose → build → quick eval → keep), the asynchronous CPU outer loop (read record → diagnose → research → design → propose → prepare), and the shared design manager between them |
| `1:12` | `03 Solution` | **Paired Quick Check & Clean-Room Grading**: Fast paired screening (about 4 minutes vs. a 15-minute full replay) with output parity, followed by fresh-container rebuild and 5 capability gates on unseen seeds |
| `1:27` | `04 Demo` | **Live Operator Console Walkthrough**: `01 Configure` → `02 Reference` → `03 Live Design Board` (`+80%` MTP verify fix, `+34%` FP8 kernel, `+30%` host cache tier) → `04 Clean-Room Acceptance` |
| `2:04` | `05 Evaluation` | **Main Results & Core Ablation**: All six H200 NVL deployments (`1.80–4.14×` vs. reference, `1.34–3.70×` vs. 10h SMAC auto-tuning, `5/5` gates) and controlled 4h dual-loop ablation (`1.72×` from concurrent loops) |
| `2:23` | — | **Open Source**: Apache-2.0 (`github.com/Infini-AI-Lab/Serving-System-Designer`) |

Revenue, speedup, and ablation figures come from the clean-room graded engagements in [`evaluation_progress/main_results.csv`](../../evaluation_progress/main_results.csv) and [`evaluation_progress/ablations.csv`](../../evaluation_progress/ablations.csv); the single-loop hit rates, engine-edit counts, and per-design gains are reported in the paper.
