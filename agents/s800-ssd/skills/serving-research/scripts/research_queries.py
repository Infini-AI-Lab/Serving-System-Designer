#!/usr/bin/env python3
"""research_queries.py: from a measured signal to the searches worth running, in the order the 15-minute recipe runs them.

    research_queries.py map.decode                   the catalog's entries for the signal, each with its searches
    research_queries.py kernel.gdn_recurrent --max 4 fewer entries
    research_queries.py log.state_pool --engine /ref/sglang --json

For each entry `techniques --signal ID` returns, it reads the `where` field (the engine's files, functions, flags and
variables the technique touches) and the `sources` field (pull requests), and prints:

  pinned    whether each name exists in the engine you serve (/ref/sglang), and the grep that locates it
  refs      a `refs grep` over the related projects, with the repositories picked from the entry's words
  prsearch  a `prsearch search` from the entry's name, and `prsearch show` for each PR it cites
  record    an `explore code` line to fill in once the code is read

A name the pinned engine lacks is the first thing to search upstream: it is either newer than the pin (a backport,
`pr_drift.py` checks one) or another project's. When the catalog has nothing for the signal, the queries come from the
codebook's `code` and `meaning` fields instead. Nothing here needs a GPU or the network; the commands it prints do.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE.parent / "techniques"
STOP = set("a an and the of to in on by for with from into its it is at as or not per one each than that this when "
           "which what where without over under kept keep only same own more less".split())
CODE = re.compile(r"`([^`]+)`")
PATH = re.compile(r"[\w./-]+\.(?:py|rs|cu|cuh|cpp|h|yaml|toml)\b")
FLAG = re.compile(r"(?<![\w-])--[a-z][a-z0-9-]+")
ENV = re.compile(r"\bSGLANG_[A-Z0-9_]+\b")
IDENT = re.compile(r"^[A-Za-z_][\w]*$")
PR_URL = re.compile(r"github\.com/([\w.-]+)/([\w.-]+)/pull/(\d+)")
PR_NUM = re.compile(r"#(\d{4,6})\b")
ALIAS = {"sgl-project/sglang": "sglang", "vllm-project/vllm": "vllm", "flashinfer-ai/flashinfer": "flashinfer",
         "fla-org/flash-linear-attention": "fla", "Dao-AILab/flash-attention": "flashattention",
         "deepseek-ai/DeepGEMM": "deepgemm", "LMCache/LMCache": "lmcache", "NVIDIA/TensorRT-LLM": "trtllm"}
REPO_WORDS = [("fla", r"gdn|mamba|ssm|recurrent|delta.?rule|linear.?attn|conv1d|chunk_gated"),
              ("flashinfer", r"flashinfer|sampling|top_k|top_p|decode attention|moe|paged"),
              ("flashattention", r"fa3|flash_attention|flashattention|pack_gqa"),
              ("deepgemm", r"deepgemm|deep_gemm|w8a8|fp8 gemm|grouped gemm"),
              ("lmcache", r"hicache|host tier|offload|l2 |storage backend")]


def engine_dir(arg):
    for c in (arg, os.environ.get("TASK_ENGINE"), "/ref/sglang"):
        if c and (Path(c) / "python/sglang").is_dir():
            return Path(c)
    return None


def codebook():
    roots = [Path(p) for p in os.environ.get("TECHNIQUES_ROOT", "").split(os.pathsep) if p]
    for c in [r / "serving-plan/codebook.json" for r in roots] + [HERE.parents[1] / "serving-plan/codebook.json",
                                                                  HERE.parents[2] / "adapter/skills/serving-plan/codebook.json"]:
        if c.is_file():
            return {s["id"]: s for s in json.loads(c.read_text())["signals"]}
    return {}


class Engine:
    def __init__(self, root):
        self.root, self.files, self.hits = root, [], {}
        if root:
            out = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True)
            self.files = out.stdout.splitlines() or [str(p.relative_to(root)) for p in root.rglob("*.py")]

    def path(self, frag):
        """The pinned files whose path ends with this fragment (`mem_cache/common.py`), or []."""
        frag = frag.lstrip("./")
        return [f for f in self.files if f == frag or f.endswith("/" + frag)][:3]

    def has(self, word, fixed=True):
        """How many pinned files mention the word (a whole word, or a literal for flags and variables)."""
        if not self.root:
            return None
        if word not in self.hits:
            cmd = ["git", "-C", str(self.root), "grep", "-l", "-I", "-F", "-e", word, "--", "python"]
            if IDENT.match(word):
                cmd.insert(5, "-w")
            r = subprocess.run(cmd, capture_output=True, text=True)
            self.hits[word] = len(r.stdout.splitlines())
        return self.hits[word]

    def flag(self, flag):
        return self.has(flag) or self.has(flag[2:].replace("-", "_"))


def names(text):
    """Flags, variables, paths and identifiers named in an entry's `where` field."""
    flags, envs, paths, idents, cmds = [], [], [], [], []
    for span in CODE.findall(text):
        if span.startswith("refs grep") or span.startswith("prsearch"):
            cmds.append(span)
            continue
        for part in re.split(r"[\s,()=\[\]{}]+", span):
            part = part.strip(".:;'\"")
            if not part or len(part) < 4:
                continue
            if part.startswith("--"):
                flags.append(part)
            elif part.startswith("SGLANG_"):
                envs.append(part)
            elif PATH.fullmatch(part):
                paths.append(part)
            else:
                for seg in re.split(r"[:.]", part):
                    if IDENT.match(seg) and len(seg) >= 5 and (("_" in seg) or re.search(r"[a-z][A-Z]", seg)):
                        idents.append(seg)
    plain = CODE.sub(lambda m: "" if m.group(1).startswith(("refs grep", "prsearch")) else m.group(0), text)
    flags += FLAG.findall(plain)
    envs += ENV.findall(plain)
    paths += PATH.findall(re.sub(r"https?://\S+", "", plain))
    dedup = lambda xs: list(dict.fromkeys(xs))
    return dedup(flags), dedup(envs), dedup(paths), dedup(idents), cmds


def repos_for(text):
    picked = ["sglang", "vllm", "deepinfer"]
    low = text.lower()
    picked += [r for r, pat in REPO_WORDS if re.search(pat, low)]
    return ",".join(dict.fromkeys(picked))


def prs(entry):
    out = [(ALIAS.get(f"{o}/{r}", f"{o}/{r}"), n) for o, r, n in PR_URL.findall(entry["sources"] + " " + entry["where"])]
    for m in PR_NUM.finditer(entry["where"]):
        before = entry["where"][max(0, m.start() - 60):m.start()].lower()
        out.append(("vllm" if "vllm" in before else "sglang", m.group(1)))
    return list(dict.fromkeys(out))


def words(name):
    ws = [w for w in re.findall(r"[a-z0-9][a-z0-9-]+", name.lower()) if w not in STOP]
    return " ".join(ws[:4])


def plan(entry, eng):
    text = entry["name"] + " " + entry["where"]
    flags, envs, paths, idents, cmds = names(entry["where"])
    rows = {"name": entry["name"], "skill": entry["skill"], "pinned": [], "refs": [], "prsearch": [], "absent": []}
    for f in flags[:6]:
        n = eng.flag(f)
        rows["pinned"].append(f"flag {f}: " + ("unchecked (no engine)" if n is None else "in this build" if n else "NOT in this build"))
        if n == 0:
            rows["absent"].append(f)
    for v in envs[:4]:
        n = eng.has(v)
        rows["pinned"].append(f"env {v}: " + ("unchecked" if n is None else f"{n} files" if n else "NOT in this build"))
        if n == 0:
            rows["absent"].append(v)
    for p in paths[:5]:
        found = eng.path(p) if eng.root else None
        rows["pinned"].append(f"file {p}: " + ("unchecked" if found is None else ", ".join(found) if found else "NOT in this build"))
    present = []
    for i in idents[:8]:
        n = eng.has(i)
        if n == 0:
            rows["absent"].append(i)
        else:
            present.append(i)
    if eng.root and present:
        pat = "|".join(re.escape(i) for i in present[:5])
        rows["pinned"].append(f'grep -rnwE "{pat}" {eng.root}/python/sglang --include=*.py | head -20')
    elif not eng.root and idents:
        rows["pinned"].append(f'grep -rnwE "{"|".join(idents[:5])}" /ref/sglang/python/sglang --include=*.py | head -20')
    rows["refs"] += cmds
    stems = [Path(p).stem for p in paths if "_" in Path(p).stem]
    look = (rows["absent"] or idents or stems)[:5]
    if look:
        rows["refs"].append(f'refs grep "{"|".join(re.escape(x) for x in look)}" --repos {repos_for(text)} --glob "*.py"')
    rows["prsearch"].append(f'prsearch search "{words(entry["name"])}" --repos sglang,vllm --state all --limit 10')
    if idents:
        rows["prsearch"].append(f'prsearch search "{idents[0]}" --repos sglang,vllm --limit 10')
    rows["prsearch"] += [f"prsearch show {r} {n} --files --comments" for r, n in prs(entry)[:4]]
    url = next(iter(re.findall(r"https?://[^\s;,]+", entry["sources"])), "<URL you read>")
    page = Path(entry["file"]).resolve()
    rows["record"] = (f'explore code "{entry["name"]}: <what the code does, what it would take on the pinned engine>" '
                      f'--from <repo:path:line>,{url},{page} --design P<k>')
    return rows


def from_codebook(sig, eng):
    """No catalog entry: the codebook's code locations and meaning become the searches."""
    rows = {"name": f"(no catalog entry) {sig['id']}: {sig.get('meaning', '')}", "skill": sig.get("owner", "-"),
            "pinned": [], "refs": [], "prsearch": [], "absent": []}
    funcs = []
    for c in sig.get("code") or []:
        path, _, func = c.partition(":")
        found = eng.path(path) if eng.root else None
        rows["pinned"].append(f"file {path}: " + ("unchecked" if found is None else ", ".join(found) or "NOT in this build"))
        funcs += [f for f in re.split(r"[.]", func) if f]
    if funcs:
        rows["refs"].append(f'refs grep "{"|".join(dict.fromkeys(funcs))}" --repos {repos_for(" ".join(funcs) + sig.get("meaning", ""))}')
    rows["prsearch"].append(f'prsearch search "{words(sig.get("meaning", sig["id"]))}" --repos sglang,vllm --state all')
    page = HERE.parent / "SKILL.md"
    rows["record"] = f'explore code "searched <what> in <where>: <found or none>" --from refs,<URL you read>,{page} --design P<k>'
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("signal")
    ap.add_argument("--engine", help="the pinned engine (default $TASK_ENGINE or /ref/sglang)")
    ap.add_argument("--max", type=int, default=8, help="entries to expand (default 8)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    book = codebook()
    if book and a.signal not in book and not any(k.startswith(a.signal + ".") for k in book):
        sys.exit(f"research_queries: `{a.signal}` is not a codebook signal (codebook.md beside serving-plan's SKILL.md lists them).")
    r = subprocess.run([sys.executable, str(TOOL), "--signal", a.signal, "--json"], capture_output=True, text=True)
    entries = json.loads(r.stdout or "[]") if r.returncode == 0 else []
    eng = Engine(engine_dir(a.engine))
    out = [plan(e, eng) for e in entries[:a.max]]
    if not out and a.signal in book:
        out = [from_codebook(book[a.signal], eng)]
    if a.json:
        return print(json.dumps(out, indent=1))
    sig = book.get(a.signal, {})
    print(f"{a.signal}: {sig.get('meaning', '')}  (owner {sig.get('owner', '-')}; confirm: {sig.get('confirm', '-')})")
    print(f"{len(entries)} catalog entries; engine: {eng.root or 'none found (presence unchecked)'}\n")
    for row in out:
        print(f"== {row['name']}  [{row['skill']}]")
        for key in ("pinned", "refs", "prsearch"):
            for line in row[key]:
                print(f"  {key:8s} {line}")
        if row["absent"]:
            print(f"  absent   {', '.join(row['absent'][:6])}: newer than the pin or another project's; search upstream first")
        print(f"  record   {row['record']}\n")
    print("Stop at 15 minutes, or sooner once one candidate has a code location and a `measure` line you can run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
