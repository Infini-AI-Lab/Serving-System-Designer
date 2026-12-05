"""MATH-500 accuracy scorer — a faithful port of LiteSys examples/eval_math.py
(the judge="latex" branch).

eval_math.py (against an OLDER lighteval) built the metric as the FUNCTION
`multilingual_extractive_match_metric(...)` and scored via
`result = metric.compute(golds=[solution], predictions=[gen], formatted_doc=Doc(...))`
then `result["extractive_match"]`.

lighteval 0.13.x renamed that function to the CLASS `MultilingualExtractiveMatchMetric`
with the SAME construction kwargs, and its `compute(doc, model_response)` now takes a Doc
(gold via `doc.get_golds()`) + a `ModelResponse(text=[prediction])` and returns the score
as a FLOAT directly (1.0 correct / 0.0 wrong). We use that API with the IDENTICAL config
as eval_math.py (LatexExtractionConfig gold; Expr+Latex(boxed_match_priority=0) pred;
precision=5; fallback_mode="first_match"; aggregation=max), so the latex-equivalence
semantics (e.g. 1/2 == 0.5 == \dfrac{1}{2}) match. lighteval is pinned in requirements.txt so this behaviour
is reproducible.

The gold is the MATH-500 `solution` field (lighteval extracts the boxed/latex answer out
of it); the prediction is the model's raw generation. lighteval is imported lazily."""

_METRIC = None
_DOC = None
_RESP = None


def _metric():
    """Build the lighteval math500 metric once (matches eval_math.py judge='latex')."""
    global _METRIC, _DOC, _RESP
    if _METRIC is None:
        from lighteval.metrics.dynamic_metrics import (
            ExprExtractionConfig,
            LatexExtractionConfig,
            MultilingualExtractiveMatchMetric,
        )
        from lighteval.utils.language import Language
        from lighteval.tasks.requests import Doc
        from lighteval.models.model_output import ModelResponse
        _METRIC = MultilingualExtractiveMatchMetric(
            language=Language.ENGLISH,
            fallback_mode="first_match",
            precision=5,
            gold_extraction_target=(LatexExtractionConfig(),),
            pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0)),
            aggregation_function=max,
        )
        _DOC, _RESP = Doc, ModelResponse
    return _METRIC, _DOC, _RESP


def latex_match(gold_solution, prediction):
    """Return 1.0 if `prediction`'s answer matches `gold_solution` under lighteval's
    latex extractive match, else 0.0 (exactly eval_math.py's per-item score, /100).
    Any extraction/compute error scores 0.0 — same as eval_math.py's try/except."""
    metric, Doc, ModelResponse = _metric()
    try:
        doc = Doc(query="", choices=[gold_solution], gold_index=0)
        resp = ModelResponse(text=[prediction if prediction is not None else ""])
        return float(metric.compute(doc=doc, model_response=resp))
    except Exception:
        return 0.0


if __name__ == "__main__":
    # Tiny self-test (needs lighteval): a right and a wrong answer against a gold solution.
    gold = "The answer is $\\boxed{42}$."
    print("correct ->", latex_match(gold, "After simplification, \\boxed{42}."))   # expect 1.0
    print("wrong   ->", latex_match(gold, "I think it is \\boxed{41}."))            # expect 0.0
