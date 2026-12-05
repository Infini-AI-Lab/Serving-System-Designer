# instruction-following

Run all 541 IFEval prompts against the serving system and score the returned text
with the upstream strict evaluator. A prompt passes only if every instruction
passes. The result reports strict prompt accuracy, strict instruction accuracy
(weighted equally per instruction), and request completion rate.

## Run

Add `instruction-following` to the `tests` list of a task recipe and build the
task entry using the normal serving task tools. The plugin uses the model's chat
template and `POST /v1/completions` with greedy decoding. The scorer and its
sentence tokenizer data are bundled so grading does not need a network download.

`run.sh` takes `SERVE_URL`, `MODEL_PATH` and `RESULT_DIR`. It writes
`result.json`, `details.json` (including per-instruction checks), and
`generations.jsonl`.

## Calibrate

Run the task's reference server with the standard calibration tool:

```bash
python envs/serving/tools/reference_run.py --task TASK_ID test \
  --name instruction-following --calibrate --backend local --out OUTPUT_DIR
```

Calibration runs the test three times and saves the task-specific reference.
The prompt accuracy floor is the mean reference score minus five times the
sample standard deviation, with a standard deviation floor of 0.004. The
result is rounded down to three decimal places. Every request must complete.
Instruction accuracy is reported for diagnosis.

## Sources

- [IFEval](https://arxiv.org/abs/2311.07911) prompts and scorer are vendored from
  [Google Research at e6890f8](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval).
  The upstream license is included alongside the scorer.
- The English Punkt tables and their attribution README are from
  [NLTK Data at 4f15a3d](https://github.com/nltk/nltk_data/blob/4f15a3d89eefe9748ec1c05be495d91289197155/packages/tokenizers/punkt_tab.zip).
