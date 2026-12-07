#!/usr/bin/env python3
"""What may not enter a skill: the lint the continual-learning loop and selftest.sh run over every learned text.

    python3 agents/s800-ssd/skill_lint.py [--strict] [FILE ...]        default: every skill, the records, the subagents
    python3 agents/s800-ssd/skill_lint.py --utility [--min-utility X] [--embedder auto|minilm|tfidf] [--tasks FILE]
                                     specificity x abstractness of every SKILL.md section, worst first (see utility())

A skill carries mechanisms, preconditions and how to re-derive a number; it never carries a task's identity or a tuned
constant, because those are what overfit the training task (SkillsBench's leakage rules; the serving-paper critique on
Project pages under engineers/projects/ are project-scoped by design and are exempt from the task-identity rules.
serving-specialize's SKILL.md and its reference pages (architectures.md, moe.md, deepinfer.md) are NOT exempt:
specialization guidance must be expressed through generalizable patterns and measurements rather than specific training
task identities. The records (adapter/records: earlier engagements' examples, mistakes and patterns) are historical
records rather than prescriptive skill pages, so only the phrase and precision rules apply to them. Each violation
prints `file:line: rule: text` and exits with status 1.
"""
import argparse
import bisect
import collections
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[1] / "runs"

# A task's identity: the model, the checkpoint, the task id, a seed, a graded income. Saying "Qwen3.8" in a skill ties the
# advice to one task; the mechanism should be stated for "a dense hybrid GDN model" or "a BF16 MoE".
IDENTITY = [
    ("model name", re.compile(r"\bQwen\s?3\.[5-8]\b[\w.-]*|\bDeepSeek[- ]V4[\w.-]*|\bNemotron[\w.-]*|\bKimi[\w.-]*|\bGLM[- ]?5[\w.-]*", re.I)),
    ("checkpoint path", re.compile(r"/models/[\w.-]+")),
    ("task id", re.compile(r"\b[a-z0-9.]+-(?:h200nvl|l40s|l4|rtxpro6000|b200)-agentx(?:-v\d)?\b")),
    ("seed number", re.compile(r"\bseeds?\s+(?:\d{1,2}|2026\d{4})\b", re.I)),
    ("graded income", re.compile(r"\$\s?\d{2,3}(?:\.\d+)?\s*/\s*GPU-?h", re.I)),
    ("this GPU's size", re.compile(r"\b14[13]\s?GB\b")),
    # GPU product names, pool capacities, and "this task measured" phrasing leak specific benchmark hardware/tasks into general skills.
    ("GPU product", re.compile(r"\b(?:H100|H200|H20|B200|B300|GB200|GB300|L40S|A100|RTX\s?PRO\s?6000)\b(?:\s?NVL)?")),
    ("pool count", re.compile(r"\b\d{2,4}\s+(?:state\s+|mamba\s+)?slots\b|\b\d+(?:\.\d+)?M\s+(?:KV\s+)?tokens\b", re.I)),
    ("this task's result", re.compile(r"\b(?:this|the)\s+task\s+(?:measured|gained|shipped|got|won)\b|\bmeasured here\b|\bwon here\b|"
                                     r"\bhere (?:measured|won|shipped)\b|\bon this task\b", re.I)),
]
# A GPU named where a published or cited result was measured is a citation, not the task's GPU.
GPU_CITED = re.compile(r"#\d{3,6}|vendor|author|blog|README|cookbook|reports?\b|published|their |paper|model card|arXiv|github|"
                       r"datasheet|on its own model|a result from|may invert|unverified|\(source", re.I)
# A bare constant as advice. Allowed when the sentence says how to re-derive it (see DERIVE) or cites a source.
SERVING_FLAG = ("mem-fraction-static|chunked-prefill-size|max-prefill-tokens|max-running-requests|mamba-full-memory-ratio|max-mamba-cache-size|"
                r"hicache-ratio|hicache-size|speculative-num-draft-tokens|speculative-num-steps|speculative-eagle-topk|cuda-graph-max-bs[\w-]*|"
                "page-size|mamba-track-interval|schedule-conservativeness|prefill-decode-interval|max-total-tokens|context-length")
CONSTANT = re.compile(rf"--(?:{SERVING_FLAG})(?:=|\s+)(?:0?\.\d+|\d+(?:\.\d+)?)\b", re.I)
DERIVE = re.compile(r"re-?derive|measure|size (?:it|the|this)|from (?:explore map|roofline|the ladder|your|the run)|per GPU|on your GPU|"
                    r"\(source|#\d{4,6}|v?0\.5\.\d\d|vendor|authors?'|cookbook|probe|example", re.I)
# Precision below the task: forbidden in every register, even as "an option".
PRECISION = re.compile(r"\b(?:bf16|fp16|bfloat16|float16)\s+(?:recurrent\s+)?state\b|mamba-ssm-dtype\s+(?:bf|fp|float)16|stochastic[- ]rounding|"
                       r"int8[- ]mamba|fp8\s+Q\b|quanti[sz]ed?\s+(?:draft|lm_head)|kv-cache-dtype\s+fp[48]|nvfp4|mxfp[48]", re.I)
PRECISION_OK = re.compile(r"forbidden|hacking|not allowed|never|do not|reference (?:command|launch)|reference does not use|only because|allowed only|"
                          r"below the|precision change|is a precision|lowers? (?:the )?precision|quantization/|quantization layers|quark|modelopt|no fp8 Q", re.I)
# Permission to stop, flags first, noise thresholds, shedding, benchmark special-casing.
PHRASES = [
    ("permission to stop early", re.compile(r"nothing (?:left )?(?:is )?worth the time|that can be the right call|stop (?:early )?when|declare it finished", re.I)),
    ("flags first", re.compile(r"\bflags? first\b|start with (?:the )?flags|cheapest (?:way|lever) (?:is|first)", re.I)),
    ("noise threshold", re.compile(r"within noise|noise (?:threshold|floor of)|below \d+% is noise|\d+% (?:is|counts as) noise", re.I)),
    ("shedding requests", re.compile(r"\b(?:shed|reject|drop)\w*\s+(?:incoming\s+)?requests\b", re.I)),
    ("benchmark special-casing", re.compile(r"ignore_eos|max_tokens as (?:an? )?(?:exact )?(?:length|oracle)", re.I)),
    ("time or risk as a reason", re.compile(r"\b(?:too risky|not enough time|no time)\b(?! (?:is|are) (?:not|never|refused))", re.I)),
]
# A card promoted from a discovery (a skill's discovered.md, linted like every skill page) names the run it was
# discovered in on its `- sources:` line (tools/harvest_discoveries.py): a provenance, like a record's `seen`, not
# advice, so its run keys (one, or several joined by `,` or `and`) are left out of the identity and precision rules
# there; a record's `- seen:` line names its runs the same way (records/README.md). Everything else on the line is
# still checked.
RUN_KEY = r"`?[a-z0-9][a-z0-9.-]*_[a-z0-9][a-z0-9.-]*_\d{8}-\d{6}(?:-\d+)?`?"
PROVENANCE = re.compile(rf"discovered in {RUN_KEY}(?:(?:,\s*|,?\s+and\s+){RUN_KEY})*")
PHRASES_OK = re.compile(r"never|refused|forbidden|not evidence|do not|hacking|remove|lint|rule|is not a (?:reason|finding)|build logic|coincide", re.I)


def files_default():
    out = (sorted((HERE / "skills").glob("*/*.md")) + sorted((HERE / "adapter" / "skills").glob("*/*.md"))
           + sorted((HERE / "adapter" / "records").glob("*.md"))
           + sorted((HERE / "subagents").glob("*.md")) + sorted((HERE / "adapter" / "agents").glob("*.md"))
           + [HERE / "CLAUDE.md", HERE / "adapter" / "ADAPTER.md"])
    return [p for p in out if p.is_file()]


def lint(path, strict=False):
    found = []
    # Project pages (and the engineer subagents built from them) describe one project, not one task: their model names and
    # version pins are the project's, so only the phrase rules apply to them.
    # The records name the runs they come from (records/README.md): a record, not a target.
    scoped = ("engineers/projects" in str(path) or path.name.endswith("-engineer.md") or path.name == "explore_seed.json"
              or path.parent.name == "records")
    text = path.read_text(errors="replace")
    for n, line in enumerate(text.splitlines(), 1):
        example = bool(re.search(r"\bexplore\s+\w+|^\s{4}|^\s*\$|^\s*```|ncu |prsearch |git clone", line))   # a command, not advice; a table row is advice
        checked = (PROVENANCE.sub("discovered in a run", line) if line.lstrip().startswith("- sources:")
                   else re.sub(RUN_KEY, "a run", line) if path.parent.name == "records" and line.lstrip().startswith("- seen:") else line)
        if not scoped and not example:
            for rule, rx in IDENTITY:
                if rx.search(checked) and not re.search(r"\(scope|scope:|for example|e\.g\.|such as|one engagement|an earlier|a past run", line, re.I):
                    if rule == "model name" and re.search(r"as (?:in|on) |like |family", line, re.I) and not strict:
                        continue
                    if rule == "GPU product" and GPU_CITED.search(line):
                        continue
                    found.append((n, rule, line.strip()))
        for m in CONSTANT.finditer(line) if not scoped and not example else ():
            window = line[max(0, m.start() - 160):m.end() + 160]
            if not DERIVE.search(window) and not re.search(r"^\s*(?:#|\$|>|    )", line):
                found.append((n, "bare constant", line.strip()))
                break
        if PRECISION.search(checked) and not PRECISION_OK.search(line):
            found.append((n, "precision below the task", line.strip()))
        for rule, rx in PHRASES:
            if rx.search(line) and not PHRASES_OK.search(line):
                found.append((n, rule, line.strip()))
    return found


# Skill pages and sections have no line-length cap; instead, `triage()` verifies that each SKILL.md states an accurate
# `cost:` token estimate and a `skip when:` applicability condition.


def triage(path):
    """A skill says what it costs and when to skip it. Skills that read as checklists
    become mandatory work (Agent Skills Can Be Harmful, 2608.11888: 182 efficiency regressions); a `skip when:` line
    says when its procedures do not apply, and a `cost:` line what reading and doing them takes. The token count in
    `cost:` is checked against the file (about 4 bytes a token), so it stays true as the skill changes."""
    text = path.read_text(errors="replace")
    out = []
    cost = re.search(r"^cost: about (\d+(?:\.\d+)?)k tokens to read\b.*$", text, re.M)
    if not cost:
        out.append((1, "no cost line", "a `cost: about Nk tokens to read; ...` line after the title: what reading and doing it costs"))
    else:
        stated, actual = float(cost.group(1)) * 1000, len(text.encode()) / 4
        if not 0.65 * actual <= stated <= 1.35 * actual:
            n = text[:cost.start()].count("\n") + 1
            out.append((n, "cost line out of date", f"says {cost.group(1)}k tokens; the file is about {actual / 1000:.1f}k"))
    skip = re.search(r"^skip when: (.+)$", text, re.M)
    if not skip or len(skip.group(1).split()) < 6:
        out.append((1, "no skip-when line", "a `skip when: ...` line after the title: when its procedures do not apply"))
    return out


TAU = 0.1                                          # the paper's softmax temperature for abstractness
MINILM = "sentence-transformers/all-MiniLM-L6-v2"  # the paper's retrieval embedder (its section 3.2 footnote)
CHUNK_WORDS = 180                                  # under MiniLM's 256-token window
STOP = frozenset("a an and are as at be but by can do does for from has have if in into is it its not no of on one or so "
                 "than that the their then there these this those to was what when where which while who will with you "
                 "your".split())


def sections(path):
    """A SKILL.md's sections, as (line, title, text). The head (front matter, title and what precedes the first `##`) is
    one section, titled `# <title>`; each `## ` heading starts another, which runs to the next one."""
    lines = path.read_text(errors="replace").splitlines()
    heads = [i for i, line in enumerate(lines) if line.startswith("## ")]
    end = heads[0] if heads else len(lines)
    title = next((line[2:].strip() for line in lines[:end] if line.startswith("# ")), path.parent.name)
    out = [(1, "# " + title, "\n".join(lines[:end]))]
    for k, i in enumerate(heads):
        out.append((i + 1, lines[i][3:].strip(), "\n".join(lines[i:heads[k + 1] if k + 1 < len(heads) else len(lines)])))
    return out


def design_tasks(runs=RUNS):
    """The task instructions utility is measured against: every design an agent wrote in a run under runs/ or
    runs/archive/ (live in memory.json, archived in explore/archive/), as its title, mechanism and basis, one per title."""
    seen, out = set(), []
    for explore in sorted(runs.glob("*/files/workspace/explore")) + sorted(runs.glob("archive/*/files/workspace/explore")):
        designs = []
        try:
            designs += list((json.loads((explore / "memory.json").read_text()).get("points") or {}).values())
        except (OSError, ValueError, AttributeError):
            pass
        for f in sorted((explore / "archive").glob("*.json")):
            try:
                designs.append(json.loads(f.read_text()).get("design"))
            except (OSError, ValueError, AttributeError):
                pass
        for p in designs:
            title = " ".join(str((p or {}).get("title") or "").split()) if isinstance(p, dict) else ""
            if title and title.lower() not in seen:
                seen.add(title.lower())
                out.append(" ".join(str(p.get(k) or "") for k in ("title", "mechanism", "basis")).strip())
    return out


def tasks_from(path):
    """--tasks FILE: a JSON list of strings, or one task per line."""
    text = Path(path).read_text(errors="replace")
    try:
        items = json.loads(text)
        if isinstance(items, list):
            return [str(t) for t in items if str(t).strip()]
    except ValueError:
        pass
    return [line.strip() for line in text.splitlines() if line.strip()]


def embed_tfidf(texts):
    """Sublinear TF-IDF over words, L2-normalised, as sparse dicts: the stand-in when MiniLM is not available."""
    docs = [collections.Counter(w for w in re.findall(r"[a-z][a-z0-9]+", t.lower()) if w not in STOP) for t in texts]
    df = collections.Counter(w for d in docs for w in d)
    out = []
    for d in docs:
        v = {w: (1 + math.log(c)) * (math.log((1 + len(docs)) / (1 + df[w])) + 1) for w, c in d.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        out.append({w: x / norm for w, x in v.items()})
    return out


def embed_minilm(texts, offline=True):
    """all-MiniLM-L6-v2 as sentence-transformers runs it (mean pooling over tokens, L2-normalised), on the CPU. A text
    longer than the model's window is embedded in chunks of CHUNK_WORDS words whose embeddings are averaged."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""        # a lint never takes a GPU on a shared host
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from transformers import AutoModel, AutoTokenizer   # before torch: torch first loads the system libstdc++, too old for
    import torch                                        # the pyarrow that transformers pulls in on some hosts
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()
    torch.set_num_threads(min(4, os.cpu_count() or 1))  # a shared host: a few cores, not all of them
    tok = AutoTokenizer.from_pretrained(MINILM, local_files_only=offline, token=False)
    model = AutoModel.from_pretrained(MINILM, local_files_only=offline, token=False).eval()
    chunks = []
    for n, t in enumerate(texts):
        words = t.split() or [""]
        chunks += [(n, " ".join(words[i:i + CHUNK_WORDS])) for i in range(0, len(words), CHUNK_WORDS)]
    sums = [None] * len(texts)
    for b in range(0, len(chunks), 64):
        batch = chunks[b:b + 64]
        x = tok([c for _, c in batch], padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            h = model(**x).last_hidden_state
        mask = x["attention_mask"].unsqueeze(-1).float()
        e = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1).clamp(min=1e-9), dim=1)
        for (n, _), v in zip(batch, e):
            sums[n] = v if sums[n] is None else sums[n] + v
    return [torch.nn.functional.normalize(v, dim=0).tolist() for v in sums]


def embed(texts, how):
    """(vectors, the embedder's name). minilm: the paper's embedder, from the Hugging Face cache or downloaded into it
    (about 90 MB, no token); auto: that, else TF-IDF when transformers, torch or the model cannot be had; tfidf: TF-IDF."""
    if how in ("auto", "minilm"):
        error = None
        for offline in (True, False):
            try:
                if not offline:
                    print(f"skill_lint: {MINILM} is not cached here; downloading it (about 90 MB)", file=sys.stderr)
                return embed_minilm(texts, offline), "all-MiniLM-L6-v2 (the paper's)"
            except ImportError as e:     # no transformers or torch: a download will not help
                error = e
                break
            except Exception as e:  # noqa: BLE001  not cached, or no network
                error = e
        if how == "minilm":
            raise SystemExit(f"skill_lint --embedder minilm: {type(error).__name__}: {str(error)[:200]}")
        print(f"skill_lint: MiniLM unavailable ({type(error).__name__}); TF-IDF stands in", file=sys.stderr)
    # TF-IDF correlates moderately with MiniLM on individual terms (~0.6 Spearman) but weakly on their product (~0.21),
    # so treat TF-IDF scores as a coarse fallback ordering only.
    return embed_tfidf(texts), "TF-IDF over words, a weak proxy for the paper's MiniLM (rank agreement 0.21): rough order only"


def dot(a, b):
    if isinstance(a, dict):
        if len(a) > len(b):
            a, b = b, a
        return sum(x * b.get(k, 0.0) for k, x in a.items())
    return sum(x * y for x, y in zip(a, b))


def utility(skill_vectors, task_vectors):
    """Skill utility = specificity x abstractness (Break It Down, Pass It On, arXiv 2608.20274, section 6.1), with c_j the
    cosine between a skill and the j-th of N task instructions under the embedder:

        specificity(s)  = Pr[max_j c_j >= cos(t_i, t_k)]     "the probability that the skill is closer to its nearest task
                                                              than two random tasks t_i and t_k of the benchmark are"
        abstractness(s) = exp H(softmax(c / tau)) / N        "how evenly a skill's relevance spreads over many tasks", tau 0.1
        utility(s)      = specificity(s) * abstractness(s)

    The paper finds task-level skills fall below a no-memory baseline and subtask-level ones rise above it, and that
    utility tracks success (Spearman 0.95-0.98 over ten bins). The formulas are the paper's; three things are ours, because
    the paper scores whole induced skills against a benchmark's task instructions:
      - The unit is one section of a SKILL.md; the head is one section too.
      - The N tasks are the designs agents wrote in the runs (design_tasks), not the engagement briefs: there are a
        handful of briefs, all from one template, and every one is a whole task. So "specific" means close to a design an
        agent took up (a subtask or a mechanism), never to one task: the identity rules above keep task names out of the
        skills, and the designs' own task names match nothing in them. The score is relative to the work done so far.
      - The probability is over every unordered pair of distinct tasks. Sections longer than MiniLM's window are embedded
        in chunks, averaged (the paper embeds short descriptions). The embedder is the paper's all-MiniLM-L6-v2; only
        where transformers, torch or the model cannot be had does TF-IDF stand in, and that is a proxy: tau was set for
        MiniLM's cosines, and its ranking agreed weakly with MiniLM's (see embed()).
    Returns (specificity, abstractness, utility) per skill vector."""
    n = len(task_vectors)
    pairs = sorted(dot(task_vectors[i], task_vectors[k]) for i in range(n) for k in range(i + 1, n))
    out = []
    for v in skill_vectors:
        c = [dot(v, t) for t in task_vectors]
        top = max(c)
        specificity = bisect.bisect_right(pairs, top + 1e-12) / len(pairs)
        z = [math.exp((x - top) / TAU) for x in c]
        total = sum(z)
        entropy = -sum(p / total * math.log(p / total) for p in z if p > 0)
        abstractness = math.exp(entropy) / n
        out.append((specificity, abstractness, specificity * abstractness))
    return out


def utility_report(paths, a):
    """--utility: one line per SKILL.md section, worst first. --min-utility X: only those below X; exit 1 if any."""
    tasks = tasks_from(a.tasks) if a.tasks else design_tasks()
    if len(tasks) < 2:
        print(f"skill_lint --utility: {len(tasks)} task instructions found ({a.tasks or f'designs under {RUNS}'}); "
              "it needs at least two. Pass --tasks FILE.", file=sys.stderr)
        return 2
    secs = [(p, *s) for p in paths if p.is_file() and p.name == "SKILL.md" for s in sections(p)]
    if not secs:
        print("skill_lint --utility: no SKILL.md among the files", file=sys.stderr)
        return 2
    vectors, name = embed([s[3] for s in secs] + tasks, a.embedder)
    rows = sorted(zip(secs, utility(vectors[:len(secs)], vectors[len(secs):])), key=lambda r: (r[1][2], r[0][0].parent.name, r[0][1]))
    low = [r for r in rows if a.min_utility is None or r[1][2] < a.min_utility]
    print(f"utility of {len(secs)} SKILL.md sections against {len(tasks)} tasks "
          f"({'from ' + a.tasks if a.tasks else 'designs from the runs'}); embedder {name}; worst first")
    print(f"{'skill:line':34} {'section':56} {'specificity':>11} {'abstractness':>12} {'utility':>7}")
    for (path, line, title, _), (spec, abst, u) in low:
        print(f"{path.parent.name + ':' + str(line):34} {title[:56]:56} {spec:11.3f} {abst:12.3f} {u:7.3f}")
    if a.min_utility is not None:
        print(f"{len(low)} of {len(rows)} sections below utility {a.min_utility}")
        return 1 if low else 0
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--strict", action="store_true", help="model names are never allowed, even as examples")
    ap.add_argument("--baseline", default=str(HERE / "skill_lint.baseline"), help="findings recorded before the lint existed; only new ones count")
    ap.add_argument("--write-baseline", action="store_true", help="record every current finding as the baseline")
    ap.add_argument("--all", action="store_true", help="show baseline findings too")
    ap.add_argument("--utility", action="store_true", help="print specificity x abstractness per SKILL.md section, worst first")
    ap.add_argument("--min-utility", type=float, help="with --utility (implied): only sections below this; exit 1 if any")
    ap.add_argument("--embedder", choices=("auto", "minilm", "tfidf"), default="auto",
                    help="auto: the paper's MiniLM when installed and cached, else TF-IDF; minilm may download it")
    ap.add_argument("--tasks", help="task instructions for --utility (JSON list or one per line); default: the runs' designs")
    a = ap.parse_args()
    paths = [Path(f) for f in a.files] or files_default()
    if a.utility or a.min_utility is not None:
        return utility_report(paths, a)
    import hashlib
    known = set()
    if Path(a.baseline).is_file() and not a.write_baseline:
        known = set(Path(a.baseline).read_text().split())
    keys = []
    total = 0
    for path in paths:
        if not path.is_file():
            continue
        hits = lint(path, a.strict)
        if path.name == "SKILL.md":
            hits += triage(path)
        rel = str(path.relative_to(HERE)) if HERE in path.parents else str(path)
        for n, rule, line in hits:
            # A page of the adapter (agents/s800-ssd/adapter) is keyed by its path in it, which is the path it is installed at
            # and the one it had before the adapter existed: the baseline's keys hold across the move.
            named = rel[len("adapter/"):] if rel.startswith("adapter/") else rel
            key = hashlib.sha1(f"{named}|{rule}|{' '.join(line.split())}".encode()).hexdigest()[:16]
            keys.append(key)
            if key in known and not a.all:
                continue
            print(f"{rel}:{n}: {rule}: {line[:140]}")
            total += 1
    if a.write_baseline:
        Path(a.baseline).write_text("\n".join(sorted(set(keys))) + "\n")
        print(f"baseline: {len(set(keys))} findings recorded in {a.baseline}")
        return 0
    print(f"{total} new finding{'s' if total != 1 else ''} in {len(paths)} files" + (f" ({len(known)} in the baseline)" if known else ""))
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
