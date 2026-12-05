#!/usr/bin/env python3
"""Decide whether a task entry is valid, before it costs a GPU.

Adding a task is adding a directory to the dataset, so this is the gate that stands between "someone added a
path" and "a twelve-hour run grades the wrong thing". It answers three questions:

  complete   the recipe, the engine pin, the traffic (code + data + calibration) and every test are present
  coherent   the calibration describes THIS task's model and GPU -- not the one it was copied from
  isolated   no metadata file mentions another task's model or hardware

Isolation checks derive foreign model and GPU identifiers dynamically from `components/` so calibration files
copied from another task cannot retain mismatched hardware or model references.

    python3 tools/task_check.py --task qwen3.8-27b-fp8-h200nvl0522-agentx-v2     # a built entry, or the dataset copy
    python3 tools/task_check.py --all
"""
import argparse
import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
sys.path.insert(0, str(ENV_DIR))

import schema  # noqa: E402
COMPONENTS = ENV_DIR / "components"
TASKS = ENV_DIR / "tasks"
BUILD = ENV_DIR / "build" / "tasks"

# Opaque payloads: WikiText and CPython sources contain "702B" and the like, which is prose, not provenance.
DATA_SUFFIXES = {".txt", ".bin", ".npy", ".parquet", ".arrow", ".gz", ".zst", ".jsonl"}


def metadata_files(root):
    """Files that describe the task, as opposed to files that are the workload's payload."""
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or "/data/" in str(p.relative_to(root)).replace("\\", "/"):
            continue
        if p.suffix in DATA_SUFFIXES and p.suffix != ".json":
            continue
        if p.suffix in {".json", ".toml", ".md", ".py", ".sh", ".txt"}:
            out.append(p)
    return out


def foreign_terms(task_toml):
    """Identifiers of every OTHER model and GPU the repo knows, as word-boundary patterns."""
    mine_model = task_toml.get("model", "")
    mine_hw = task_toml.get("hardware", "")
    terms = {}
    for p in sorted((COMPONENTS / "models").glob("*.toml")):
        if p.stem == mine_model:
            continue
        m = tomllib.load(open(p, "rb"))
        for t in {m.get("name", ""), p.stem, (m.get("hf_repo") or "").split("/")[-1]}:
            if t:
                terms[t] = f"model {p.stem}"
    for p in sorted((COMPONENTS / "hardware").glob("*.toml")):
        if p.stem == mine_hw:
            continue
        h = tomllib.load(open(p, "rb"))
        gpu = h.get("gpu_type", "")
        if gpu and gpu.lower() not in ("", "cpu"):
            terms[gpu] = f"hardware {p.stem}"
    return terms


def own_terms(task_toml):
    """This task's own identifiers. They are masked out before the foreign search, because another model's name
    can be a prefix of this one's: "Qwen3.8-27B" is inside "Qwen3.8-27B-FP8" and "H200" inside "H200 NVL"."""
    out = set()
    p = COMPONENTS / "models" / f"{task_toml.get('model', '')}.toml"
    if p.is_file():
        m = tomllib.load(open(p, "rb"))
        out |= {m.get("name", ""), p.stem, *(r.split("/")[-1] for r in (m.get("hf_repo"), m.get("draft_hf_repo")) if r)}
    p = COMPONENTS / "hardware" / f"{task_toml.get('hardware', '')}.toml"
    if p.is_file():
        out |= {p.stem, tomllib.load(open(p, "rb")).get("gpu_type", "")}
    return sorted((t for t in out if t), key=len, reverse=True)


def check_entry(root, task):
    root = Path(root)
    fails = []

    def check(ok, label, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'}: {label}" + (f" -- {detail}" if detail and not ok else ""))
        if not ok:
            fails.append(label)

    # --- complete
    check((root / "task.toml").is_file(), "task.toml present")
    check((root / "engine.json").is_file(), "engine.json present")
    if not (root / "task.toml").is_file():
        return False
    tk = tomllib.load(open(root / "task.toml", "rb"))
    traffic, tests = tk.get("traffic"), tk.get("tests") or []
    check(bool(traffic) and bool(tests), "task.toml names a traffic and at least one test",
          f"traffic={traffic} tests={tests}")
    for kind, names in (("traffic", [traffic]), ("tests", tests)):
        for n in names:
            d = root / kind / n
            check(d.is_dir(), f"{kind}/{n}/ present")
            for required in ("run.sh", "reference.json"):
                check((d / required).is_file(), f"{kind}/{n}/{required} present")
            check(any(d.glob("data/*")) or any(d.glob("*.py")), f"{kind}/{n} carries its code or data")

    if (root / "engine.json").is_file():
        eng = json.loads((root / "engine.json").read_text())
        check(bool(eng.get("image")), "engine.json pins an image")
        check(bool(eng.get("reference_launch_command")), "engine.json records the reference launch command")
        if not eng.get("image_digest"):
            print("note: engine.json has no image_digest (no docker/skopeo on the build host); "
                  "the tag alone is mutable")

    # --- coherent: the calibration must describe this task's own GPU
    hw_file = COMPONENTS / "hardware" / f"{tk.get('hardware')}.toml"
    gpu_tokens = []
    if hw_file.is_file():
        gpu_tokens = [t for t in re.split(r"[^A-Za-z0-9]+",
                                          tomllib.load(open(hw_file, "rb")).get("gpu_type", "")) if t]
    for kind, names in (("traffic", [traffic]), ("tests", tests)):
        for n in names:
            f = root / kind / n / "reference.json"
            if not f.is_file():
                continue
            d = json.loads(f.read_text())
            cal = d.get("calibration") or {}
            hw = (d.get("reference_measurements") or {}).get("hardware") or cal.get("hardware") or ""
            check(bool(gpu_tokens) and all(re.search(rf"\b{re.escape(t)}\b", hw, re.I) for t in gpu_tokens),
                  f"{kind}/{n} calibration names this task's GPU", f"hardware={hw!r}")
            stray = [k for k in cal if re.search(r"\d+[bB]\b|qwen|llama|mistral|deepseek", k, re.I)]
            check(not stray, f"{kind}/{n} calibration has no per-model side blocks", stray)

            # Reject prose `notes` fields inside `reference_measurements` and `calibration`: reference files
            # store raw measurements only, leaving performance interpretation to the agent.
            prose = [f"{k}.notes" for k, v in (("reference_measurements", d.get("reference_measurements")),
                                               ("calibration", cal))
                     if isinstance(v, dict) and "notes" in v]
            check(not prose, f"{kind}/{n} reference.json carries no prose `notes`", prose)

            # --- structural: every object matches its declared shape, with no key in neither column
            probs = []
            if kind == "traffic":
                probs += schema.problems(d, schema.TRAFFIC, "reference.json")
                probs += schema.problems(cal, schema.TRAFFIC_CALIBRATION, "calibration")
                probs += schema.problems(d.get("pricing_usd_per_million_tokens"), schema.PRICING, "pricing")
                rmo = d.get("reference_measurements") or {}
                probs += schema.problems(rmo, schema.REFERENCE_MEASUREMENTS, "reference_measurements")
                groups = [g for g in ("by_concurrency", "by_request_rate") if g in rmo]
                if len(groups) != 1:
                    probs.append(f"reference_measurements must have exactly one of by_concurrency / "
                                 f"by_request_rate, found {groups or 'neither'}")
                for g in groups:
                    for load, rung in (rmo.get(g) or {}).items():
                        probs += schema.problems(rung, schema.RUNG, f"{g}.{load}")
                for sd, rung in (rmo.get("by_seed") or {}).items():
                    probs += schema.problems(rung, schema.RUNG, f"by_seed.{sd}")
                # A traffic that divides by the window says so, and its measurements carry the window they
                # were divided by. Without the second check a v1 ladder pasted into a v2 entry would read as
                # measured: same fields, different denominator, silently ~20-45% low at every rung above 1.
                scoring = d.get("scoring")
                if scoring is not None:
                    probs += schema.problems(scoring, schema.SCORING, "scoring")
                    if scoring.get("denominator") not in schema.SCORING_DENOMINATORS:
                        probs.append(f"scoring.denominator must be one of {schema.SCORING_DENOMINATORS}, "
                                     f"not {scoring.get('denominator')!r}")
                    if scoring.get("denominator") == "window":
                        for g in groups:
                            for load, rung in (rmo.get(g) or {}).items():
                                if "window_seconds" not in rung:
                                    probs.append(f"{g}.{load}: a window-denominator traffic's rung must carry "
                                                 f"window_seconds (was this measured with the v2 plugin?)")
                for mname, m in (d.get("slo_metrics") or {}).items():
                    probs += schema.problems(m, schema.SLO_METRIC, f"slo_metrics.{mname}")
                for pname, prm in (d.get("parameters") or {}).items():
                    probs += schema.problems(prm, schema.PARAMETER, f"parameters.{pname}")
            else:
                probs += schema.problems(d, schema.TEST, "reference.json")
                probs += schema.problems(cal, schema.TEST_CALIBRATION, "calibration")
            check(not probs, f"{kind}/{n} reference.json matches the declared schema", probs[:5])

    # --- grader overrides: `replay.py` reads `reference.json` from its own directory to determine faithfulness
    # probes and token pricing, so each task's grader copy must match this task's GPU and prices on a distinct seed.
    for kind, names in (("traffic", [traffic]), ("tests", tests)):
        for n in names:
            gf = root / "grader" / kind / n / "reference.json"
            dev_f = root / kind / n / "reference.json"
            if kind == "tests" and not gf.exists():
                continue                      # tests have no hidden seed; the dev calibration is the grader's
            check(gf.is_file(), f"grader/{kind}/{n}/reference.json present (the hidden evaluation set)")
            if not gf.is_file() or not dev_f.is_file():
                continue
            g, dv = json.loads(gf.read_text()), json.loads(dev_f.read_text())
            ghw = (g.get("reference_measurements") or {}).get("hardware") or \
                  (g.get("calibration") or {}).get("hardware") or ""
            check(bool(gpu_tokens) and all(re.search(rf"\b{re.escape(t)}\b", ghw, re.I) for t in gpu_tokens),
                  f"grader/{kind}/{n} was measured on this task's GPU", f"hardware={ghw!r}")
            check(g.get("pricing_usd_per_million_tokens") == dv.get("pricing_usd_per_million_tokens"),
                  f"grader/{kind}/{n} prices match the agent's copy",
                  f"{g.get('pricing_usd_per_million_tokens')} vs {dv.get('pricing_usd_per_million_tokens')}")
            gseed = (g.get("run") or {}).get("seed")
            dseed = (dv.get("run") or {}).get("seed")
            check(gseed is not None and gseed != dseed,
                  f"grader/{kind}/{n} uses a different seed from the agent's copy",
                  f"grader seed {gseed}, dev seed {dseed}")
            if (g.get("gates") or {}).get("faithfulness"):     # probes nothing gates on are not required
                check(bool((g.get("faithfulness") or {}).get("probes")),
                      f"grader/{kind}/{n} carries probes recorded at that seed")
            # With several seeds in a role, each extra seed's probes live in faithfulness.probes_by_seed,
            # keyed by seed. A key that is not a declared seed is a set nothing will ever score; a declared
            # seed with no set scores no probes at grading, which is allowed only when faithfulness is off.
            for label, doc in ((f"grader/{kind}/{n}", g), (f"{kind}/{n}", dv)):
                role = "grader" if label.startswith("grader/") else "dev"
                declared = set(schema.seeds(doc, role))
                own = (doc.get("run") or {}).get("seed")
                by_seed = (doc.get("faithfulness") or {}).get("probes_by_seed") or {}
                stray = [k for k in by_seed if int(k) not in declared or int(k) == own]
                check(not stray, f"{label} probes_by_seed keys are declared {role} seeds other than run.seed",
                      f"stray keys {stray}; declared {sorted(declared)}, run.seed {own}")
                if (doc.get("gates") or {}).get("faithfulness"):
                    unprobed = [x for x in declared if x != own and str(x) not in by_seed]
                    check(not unprobed, f"{label} has a probe set for every declared {role} seed (faithfulness is on)",
                          f"no probes for {unprobed}")

            # Seed lists: the dev copy ships, so it may declare the seeds the agent can run and must not
            # name the ones it cannot. A grader_seeds key in the agent's copy is the whole two-file split
            # undone in one line, and it would not look wrong in review -- hence a machine check.
            dev_cal = dv.get("calibration") or {}
            check("grader_seeds" not in dev_cal,
                  f"{kind}/{n} (the agent's copy) does not name the grader seeds",
                  f"calibration.grader_seeds = {dev_cal.get('grader_seeds')!r}")
            dev_seeds = schema.seeds(dv, "dev")
            grader_seeds = schema.seeds(g, "grader")

            # When the SLO GATES (v1 tasks; task.toml slo_gate unset or true), the stock server has to clear it
            # on every dev seed it is measured on: otherwise the task ships a gate the configuration it hands
            # the agent already fails. When the SLO is reported rather than gated (slo_gate = false) a dev seed
            # the stock server runs cold on is information, not a trap, and is allowed. Only enforced once an
            # entry declares more than one dev seed or carries by_seed: a single-seed entry is the old shape.
            by_seed = ((dv.get("reference_measurements") or {}).get("by_seed") or {})
            if tk.get("slo_gate", True) and (len(dev_seeds) > 1 or by_seed):
                missing = [x for x in dev_seeds if str(x) not in by_seed]
                check(not missing, f"{kind}/{n} has a stock measurement for every dev seed",
                      f"missing: {missing}")
                slo = (tk.get("slo") or {})
                bad = []
                for x in dev_seeds:
                    r = by_seed.get(str(x))
                    if not r:
                        continue
                    for mname, rule in slo.items():
                        got = (r.get(mname) or {}).get(f"p{rule['percentile']}")
                        if got is None:
                            continue
                        if "max" in rule and got > rule["max"]:
                            bad.append(f"seed {x}: {mname} p{rule['percentile']} {got} > {rule['max']}")
                        if "min" in rule and got < rule["min"]:
                            bad.append(f"seed {x}: {mname} p{rule['percentile']} {got} < {rule['min']}")
                check(not bad, f"{kind}/{n} stock baseline clears the SLO on every dev seed",
                      "; ".join(bad))
            check(bool(dev_seeds) and bool(grader_seeds),
                  f"{kind}/{n} declares at least one seed in each role",
                  f"dev {dev_seeds}, grader {grader_seeds}")
            check(not (set(dev_seeds) & set(grader_seeds)),
                  f"{kind}/{n} dev and grader seeds do not overlap",
                  f"shared: {sorted(set(dev_seeds) & set(grader_seeds))}")
            check(dv.get("run", {}).get("seed") in dev_seeds,
                  f"{kind}/{n} runs on one of its own declared dev seeds",
                  f"run.seed {dv.get('run', {}).get('seed')} not in {dev_seeds}")

            # Grader measurements must be recorded at the grader seed rather than copied from the dev ladder,
            # so graded rewards are compared against the corresponding grader-seed baseline.
            def _rungs(d):
                rm = d.get("reference_measurements") or {}
                return rm.get("by_concurrency") or rm.get("by_request_rate") or {}
            gr, dr = _rungs(g), _rungs(dv)
            shared = sorted(set(gr) & set(dr))
            copied = [k for k in shared
                      if gr[k].get("income_per_gpu_hour") == dr[k].get("income_per_gpu_hour")]
            check(not (shared and len(copied) == len(shared)),
                  f"grader/{kind}/{n} measurements were taken at the grader seed, not copied from the dev ladder",
                  f"rungs {copied} have identical income in both files")

            # Verify that any seed or probe count quoted in `calibration.probes` matches `run.seed` and the
            # actual length of `faithfulness.probes` in both the dev and grader copies.
            ddesc = (dv.get("calibration") or {}).get("probes", "")
            dseeds_txt = [int(x) for x in re.findall(r"seed\s+(\d+)", ddesc)]
            dcounts = [int(m.group(1)) for m in re.finditer(r"(\d+)\s+probes", ddesc)
                       if not re.search(r"\d+\s+positions?\s*x\s*" + m.group(1), ddesc)]
            dn = len((dv.get("faithfulness") or {}).get("probes") or [])
            check(all(x == dseed for x in dseeds_txt) and all(c == dn for c in dcounts),
                  f"{kind}/{n} (the agent's copy) calibration text matches the file it is in",
                  f"text says seed {dseeds_txt} / {dcounts} probes; file has run.seed {dseed} / {dn} probes")
            desc = (g.get("calibration") or {}).get("probes", "")
            seeds = [int(x) for x in re.findall(r"seed\s+(\d+)", desc)]
            # Exclude per-position factors ("8 positions x 2 probes") when extracting total probe counts.
            counts = [int(m.group(1)) for m in re.finditer(r"(\d+)\s+probes", desc)
                      if not re.search(r"[x\u00d7]\s*$", desc[:m.start()])]
            nprobes = len((g.get("faithfulness") or {}).get("probes") or [])
            check(all(s == gseed for s in seeds) and all(c == nprobes for c in counts),
                  f"grader/{kind}/{n} calibration text matches the file it is in",
                  f"text says seed {seeds} / {counts} probes; file has seed {gseed} / {nprobes} probes")

    # --- isolated: no metadata file may mention another task's model or GPU
    terms = foreign_terms(tk)
    mine = own_terms(tk)
    hits = []
    for p in metadata_files(root):
        text = p.read_text(errors="replace")
        for t in mine:
            text = re.sub(re.escape(t), " ", text, flags=re.I)
        for term, owner in terms.items():
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.I):
                hits.append(f"{p.relative_to(root)}: {term!r} ({owner})")
    check(not hits, f"no metadata file mentions another task's model or GPU ({len(terms)} checked)", hits[:6])

    print(f"\n{task}: {'VALID' if not fails else f'INVALID — {len(fails)} problem(s)'}")
    for f in fails:
        print(f"   {f}")
    return not fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--task")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--from-dataset", action="store_true", help="check the pulled copy instead of build/")
    args = ap.parse_args()

    names = [p.name for p in sorted(TASKS.iterdir()) if (p / "task.toml").exists()] if args.all else [args.task]
    bad = []
    for name in names:
        if args.from_dataset:
            sys.path.insert(0, str(ENV_DIR))
            import task_store
            root = task_store.fetch(name)
        else:
            root = BUILD / name
            if not root.is_dir():
                sys.exit(f"{root} does not exist — build it first: python3 tools/task_build.py --task {name}")
        print(f"===== {name}  ({root})")
        if not check_entry(root, name):
            bad.append(name)
        print()
    if bad:
        sys.exit(f"invalid: {', '.join(bad)}")
    print(f"all {len(names)} task(s) valid")


if __name__ == "__main__":
    main()
