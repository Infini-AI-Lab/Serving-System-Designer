# code-execution

Checks whether the **served model** still generates functionally correct Python after
serving optimizations. It does not grade the optimization agent's implementation.
Uses the existing `/v1/models` and `/v1/completions` contract; no new server endpoint.

## Workload and oracle

All 164 problems from **HumanEval+ Mini v0.1.10**, with all 2,677 base and plus inputs
in that release. Mini is EvalPlus's compact input suite, not the full HumanEval+
input suite and not a subset of the 164 problems. The compressed original is vendored
unchanged; `data/manifest.json` records its URL, SHA-256, counts and oracle reference.
No dataset downloads are needed at test time.

Each prompt contains the problem's signature/docstring and asks for a complete
Python module. The model's own chat template renders it, with thinking disabled.
Generation is greedy, 4,096 tokens, 16 concurrent requests. One generation per problem;
there are no repair attempts, best-of sampling, or retries that replace incorrect answers.
Python fences and a preceding `</think>` section are handled; invalid code is incorrect.

Canonical solutions and candidates run separately. The trusted parent compares their
return values on every input. A problem passes only if every input passes. The oracle
follows EvalPlus v0.3.1's HumanEval rules: exact Python equality, float tolerance
(`1e-6` when the dataset specifies zero, relative tolerance `1e-7`), and a polynomial
residual check for `find_zero`, which can have multiple correct roots. The transport
preserves lists/tuples/dictionaries and accepts only finite JSON-serializable values.
Unlike the official in-process evaluator, arbitrary custom return objects are not
accepted. The advertised score is this plugin's functional accuracy, not an assertion
of bit-for-bit equivalence to the official EvalPlus runner.

## Execution boundary

Linux `libseccomp2` and `/usr/bin/python3` are required. Selecting this plugin installs
them in the task image. The trusted launcher runs as root with `SYS_CHROOT` (present
in the project's default root Docker container), then **drops to UID/GID 65534**, clears
supplementary groups, sets `NO_NEW_PRIVS` and installs a seccomp syscall allowlist
before compiling the candidate. It needs no privileged Docker mode, extra capability,
Docker socket, nested container, or relaxed Docker seccomp policy. If chroot, identity
dropping or seccomp cannot be established, it fails; there is **no unsafe fallback**.

Each execution has a fresh empty, root-owned, non-writable chroot. Standard-library
modules listed in `worker.py:MODULES` are preloaded; other filesystem-backed imports
and third-party packages are unavailable. This covers all bundled canonical solutions
but is not a general Python environment. The filter denies network socket creation,
process/thread creation, exec, privilege/resource-limit changes, namespace operations,
and signaling or tracing other processes. The child has no workspace, benchmark files,
answers, credentials, model weights or GPU. It receives only source, entry point and inputs.
The parent owns comparisons and result files, and never accepts a child's claimed
verdict or deserializes pickle. Wall time, CPU, memory, output size, process count and
file descriptors are bounded. The output cap is 128 MiB per problem: several official
Mini inputs produce multi-megabyte strings/lists. Large integers use a hexadecimal
transport to avoid Python's decimal digit limit. Exceptions, timeouts and malformed
output fail the problem.
Canonical execution failures invalidate the whole run instead of lowering its gates.

This boundary contains model-generated programs. It does not defend against a malicious
root optimization agent replacing the grader's Python interpreter, libseccomp or kernel.
As with existing plugins, acceptance must supply trusted grader files and runtime.

## Calibration and artifacts

Same layout and lifecycle as `math500` and `toolcall`:

```bash
SERVE_URL=http://127.0.0.1:8000 MODEL_PATH=/models/model \
  RESULT_DIR=/tmp/code-reference-1 REFERENCE_RUN=1 bash run.sh
# Repeat independently into code-reference-2 and code-reference-3.
python3 calibrate.py /tmp/code-reference-1 /tmp/code-reference-2 /tmp/code-reference-3
```

Use the existing `tools/reference_run.py ... test --name code-execution --calibrate`
workflow inside `envs/serving` to apply the returned `gates` and `update` to the entry's
`reference.json`. Both are required. Data, workload and evaluator fingerprints must
match the reference calibration; changed settings require recalibration.

Accuracy must be at least reference mean minus five standard deviations (floor 0.004);
all requests must complete. A zero/unstable baseline is rejected rather than producing
a vacuous gate. As in MATH-500, problems failed in every reference run form a hard set,
with a cap on its accuracy to flag obvious answer lookup. An empty hard set provides no
such protection. There is no code-length gate: correct programs can differ in length.

This is **public benchmark data**, visible in development as in the existing test
plugins. It does not claim hidden questions or protection from benchmark memorization.
The hard-set check is a diagnostic, can reject genuine improvements on those problems,
and is not proof against an adversarial serving implementation. Do not describe it as
a secret acceptance set. A future private task set requires separately sourced data
and a fresh reference calibration.

Writes `result.json` (`gate`, `metrics`, `summary`), `details.json` (per-problem checks),
and `generations.jsonl` (full responses). No gates are invented before reference runs.
This component is not added to any existing task recipe or published UI catalog.

## Sources and licenses

- [HumanEval+ release v0.1.10](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10):
  original dataset, Apache-2.0 (`data/LICENSE`).
- [HumanEval](https://github.com/openai/human-eval): original problems, MIT
  (`data/LICENSE-HumanEval`).
- [EvalPlus v0.3.1 evaluator](https://github.com/evalplus/evalplus/blob/v0.3.1/evalplus/eval/__init__.py):
  comparison rules consulted; local implementation separates candidate execution from
  comparison, uses a typed JSON transport, and explicitly bounds resources.
