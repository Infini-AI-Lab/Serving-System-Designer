#!/usr/bin/env python3
"""The shape of a task entry, declared once.

Every file in an entry is generated from a template and checked against this schema so new tasks fill explicit
required fields rather than inheriting stale values from another model or GPU.

FIELDS is the whole contract:

    required   must be present, or the entry is invalid
    optional   may be present; anything else is rejected, so a stray key cannot ride along unnoticed
    order      the order keys are written in, so two entries diff cleanly against each other

Derived values (`cache_hit`, `meets_slo`, and recomputed income) are omitted from stored schemas and computed
on demand from raw measurements so they cannot go stale when prices or SLO bounds change.
"""

# ---------------------------------------------------------------- traffic reference.json
TRAFFIC = {
    "required": ["description", "run", "parameters", "pricing_usd_per_million_tokens",
                 "gates", "faithfulness", "calibration", "reference_measurements", "slo_metrics"],
    "optional": ["source", "modelled_on", "prompts", "scoring"],
}

# How income is turned into $/GPU-hour. Absent means the original rule: divide by the time from the first
# request to the LAST COMPLETION. That denominator is the server's to move -- a straggler finished late in
# the drain stretches it, a request left hanging at the drain deadline shrinks it and costs nothing -- so
# finishing more work could lower the score, and stopping could raise it. The
# window rule divides by DURATION_S, a constant: completing a request can only add. The v1 traffics keep
# the old rule because every result recorded on them was priced by it; a traffic that declares "window" is a
# different product, and its references are measured, not re-priced from a v1 sibling.
SCORING = {
    "required": ["denominator"],
    "optional": ["abort_grace_s"],
}
SCORING_DENOMINATORS = ("last_completion", "window")

# `note` is allowed here and nowhere else: it states a rule of the engagement (cached input is priced like
# input, so there is nothing to gain from misreporting the split), not a reading of the measurements.
PRICING = {"required": ["input", "cached_input", "output"], "optional": ["note"]}

# One measured point. Raw measurement only: what the server did, not what it means.
#
# The required core is what scoring and the SLO need, and every traffic measures it. The rest is optional
# because traffics genuinely differ -- a workload with no shared prefixes has no cached_tokens_reported, and
# demanding one would mean writing a zero that was never measured. What the optional list buys is that it is
# a LIST: a key in neither column is rejected, so nothing rides along unnoticed.
RUNG = {
    "required": ["income_per_gpu_hour", "requests_completed", "input_tokens", "output_tokens",
                 "served_seconds", "ttft_s", "stream_tokens_per_s"],
    "optional": ["requests_failed", "requests_arrived", "requests_unfinished", "completion_rate",
                 "cached_tokens_reported", "cached_fraction", "output_token_throughput",
                 "tpot_s", "e2e_s", "gate_without_slo",
                 "probes_checked", "probe_pass_fraction", "probe_mean_leading_match",
                 # window-denominator traffics: the window the income was divided by, the last completion
                 # (so the last-completion figure stays recoverable), and the two abort counts
                 "window_seconds", "last_completion_seconds", "requests_aborted", "requests_aborted_excused",
                 "trajectories_started", "probes_apply"],
}

# by_concurrency / by_request_rate: the LADDER, measured on the seed the entry runs on. This is what the
# agent is shown (/ref/baseline.jsonl), so it answers "what does the stock server earn at each load".
#
# by_seed: the same stock config at ONE load -- calibration.default_load -- measured on each declared seed.
# This is what the SLO threshold is derived from, and it is a different question: not "how does load move
# the numbers" but "how much do the numbers move when only the draw changes". Keeping them apart matters
# because taking a worst case across the ladder instead of across seeds would put the 9B's ttft threshold
# near 423 s (its stock p90 at c=8) and no config could ever fail it.
REFERENCE_MEASUREMENTS = {
    "required": ["engine", "hardware", "window"],
    "optional": ["by_concurrency", "by_request_rate", "by_concurrency_dev_seed", "by_request_rate_dev_seed",
                 "by_seed", "by_seed_load", "server_ready_s"],
}

SLO_METRIC = {
    "required": ["label", "direction", "percentile", "default", "unit", "min", "max"],
    "optional": ["step"],
}

PARAMETER = {
    "required": ["set_by", "type", "default", "min", "max", "unit", "doc"],
    "optional": [],
}

# ---------------------------------------------------------------- test reference.json
TEST = {
    "required": ["description", "gates", "calibration"],
    "optional": ["workload", "request", "hard_set_ids", "gate_rules"],
}

# A test PLUGIN as published, before any task calibrates it: either fixed gates, or `gate_rules` + calibrate.py,
# which derive the gates from reference runs on the task's own model and hardware (the entry then carries both).
TEST_PLUGIN = {
    "required": ["description"],
    "optional": ["gates", "calibration", "workload", "request", "hard_set_ids", "gate_rules"],
}

TEST_CALIBRATION = {
    "required": ["engine", "hardware", "runs"],
    "optional": ["method"],
}

TRAFFIC_CALIBRATION = {
    "required": ["probes", "default_load"],
    "optional": ["seeds", "history", "dev_seeds", "grader_seeds",
                 "default_concurrency", "dev_seed", "eval_seed"],
}


# The two seed roles, each a list (a scalar `run.seed` defaults to a single-element list).
#
#   dev_seeds      ship with the entry; the agent can run them. The SLO is calibrated from these and gated
#                  on these, so the margin an agent measures is the margin it is judged on.
#   grader_seeds   live only in the grader entry. Income is scored on these. The SLO never touches them.
#
# They are declared in `calibration` rather than `run` because `run` is what the plugin executes -- it takes
# exactly one seed per process -- while these describe the set the entry was calibrated over. A dev entry
# must not carry grader_seeds: that is the leak the two-file split exists to prevent, and task_check rejects
# it.
def seeds(ref, role):
    """The declared seed list for a role, defaulting to the single seed the entry runs on.

    `role` is "dev" or "grader". An entry without explicit seed lists returns `[run.seed]`, so callers can
    handle single-seed and multi-seed entries uniformly."""
    if role not in ("dev", "grader"):
        raise ValueError(f"role must be 'dev' or 'grader', not {role!r}")
    declared = ((ref.get("calibration") or {}).get(f"{role}_seeds")) or []
    if declared:
        return [int(x) for x in declared]
    one = (ref.get("run") or {}).get("seed")
    return [int(one)] if one is not None else []

# ---------------------------------------------------------------- engine.json
ENGINE = {
    "required": ["image", "image_digest", "engine", "source_path_in_image",
                 "reference_launch_command", "model", "hardware"],
    "optional": ["draft_model", "engine_setup"],
}

ENGINE_MODEL = {"required": ["name", "hf_repo", "revision", "path"], "optional": []}
ENGINE_HARDWARE = {"required": ["gpu_type", "gpus", "gpu_desc", "cpus", "memory_mb"], "optional": ["backend"]}

# ---------------------------------------------------------------- entry layout
ENTRY_FILES = ["task.toml", "engine.json", "README.md"]          # plus traffic/<n>/ and tests/<n>/
PLUGIN_FILES = ["run.sh", "reference.json", "requirements.txt"]  # every traffic and test carries these


def problems(obj, spec, where):
    """Missing required keys and keys in neither list, as human sentences."""
    if not isinstance(obj, dict):
        return [f"{where} is {type(obj).__name__}, expected an object"]
    allowed = set(spec["required"]) | set(spec["optional"])
    out = [f"{where} is missing required key `{k}`" for k in spec["required"] if k not in obj]
    out += [f"{where} has unknown key `{k}` (allowed: {', '.join(sorted(allowed))})"
            for k in obj if k not in allowed]
    return out


def ordered(obj, spec):
    """The same object with keys in the declared order, so two entries diff cleanly."""
    order = [k for k in spec["required"] + spec["optional"] if k in obj]
    return {**{k: obj[k] for k in order}, **{k: v for k, v in obj.items() if k not in order}}
