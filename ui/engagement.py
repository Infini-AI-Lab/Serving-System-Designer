"""One customer engagement, end to end: what they supplied, whether it is usable, and the task entry built from it.

The console runs ONE engagement at a time and shows nothing else. A customer brings:

    traffic    a Hugging Face repo holding a traffic plugin (run.sh + reference.json [+ requirements.txt, data])
    tests      one Hugging Face repo per test plugin (run.sh + reference.json [+ requirements.txt, data])
    model      a Hugging Face model repo (pinned to a revision here)
    command    the SGLang command they run today; the reference is that command on the latest SGLang release
    GPUs       local (this host, by nvidia-smi) or Modal, a type and a count
    prices     $/M input, cached input, output
    budget     hours the agent works
    agent      s800-ssd, with the model behind it: Anthropic, OpenRouter or Fireworks, and that provider's key

Secrets -- the Hugging Face token and the model API key -- are held by the server process only. They are passed
to the subprocesses that need them through the environment, and are never written to disk, to a log, to state.json
or back to the page.

The entry an engagement builds is its own: engagements/<eid>/entry/eng-<eid>/, made only from the customer's inputs
(no shared components, no other task), and read at run time through SERVING_ENV_ENGAGEMENT_DIR (task_store.py).
"""
import json
import os
import re
import shlex
import shutil
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ROOT = REPO / "engagements"
ENV_DIR = REPO / "envs" / "serving"

SGLANG_IMAGE = "lmsysorg/sglang"
SGLANG_SOURCE = "/sgl-workspace/sglang"
DEFAULT_GRADER_SEEDS = [20260915]
MAX_PLUGIN_BYTES = 2 * 1024 ** 3              # a plugin repo is code and data, not weights

# The model behind the agent harness. Every provider here speaks the Anthropic Messages API at <base_url>/v1/messages, which is
# what Claude Code (inside the harness) calls; the key reaches the harness under the variable the harness resolves for
# that base_url (agents/s800-old/harness.toml [secrets]): an env var always wins over the host's key files.
PROVIDERS = {
    "anthropic":  {"label": "Anthropic",  "base_url": "https://api.anthropic.com",
                   "key_env": "AGENT_API_KEY", "default_model": "claude-opus-5-5"},
    "openrouter": {"label": "OpenRouter", "base_url": "https://openrouter.ai/api",
                   "key_env": "OPENROUTER_API_KEY", "default_model": "z-ai/glm-5.3"},
    "fireworks":  {"label": "Fireworks",  "base_url": "https://api.fireworks.ai/inference",
                   "key_env": "FIREWORKS_API_KEY", "default_model": "accounts/fireworks/models/glm-5p3"},
}
EFFORTS = ("low", "medium", "high", "xhigh", "max")

# Modal's own GPU strings. Anything else is refused by Modal at sandbox creation, far too late to be useful.
MODAL_GPUS = ("T4", "L4", "A10G", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "B200", "RTX-PRO-6000")

# Daytona's GPU types (backends/daytona_backend.GPU_TYPES), NVIDIA only: the SGLang images here are CUDA builds.
DAYTONA_GPUS = ("RTX-4090", "RTX-5090", "RTX-PRO-6000", "H100", "H200", "B300")

STATUS_ORDER = {"ok": 0, "warn": 1, "fail": 2}
NAME = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
SHELL_META = re.compile(r"[;&|`$()<>\\\n]")


# ---------------------------------------------------------------------------------------------- engagement state

def new_eid():
    return time.strftime("%Y%m%d-%H%M%S")


def eng_dir(eid):
    if not NAME.match(eid or ""):
        raise ValueError("bad engagement id")
    return ROOT / eid


def task_name(eid):
    return f"eng-{eid}"


def entry_root(eid):
    return eng_dir(eid) / "entry"


def entry_dir(eid):
    return entry_root(eid) / task_name(eid)


def load_state(eid):
    try:
        return json.loads((eng_dir(eid) / "state.json").read_text())
    except (OSError, ValueError):
        return None


def save_state(state):
    d = eng_dir(state["eid"])
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    os.replace(tmp, d / "state.json")


def fresh_state(eid):
    return {"eid": eid, "task": task_name(eid), "created": time.time(), "config": None,
            "stages": {s: {"status": "pending"} for s in ("validate", "reference", "optimize")}}


def current_eid():
    p = ROOT / "current"
    try:
        eid = p.read_text().strip()
        return eid if load_state(eid) else None
    except OSError:
        return None


def set_current(eid):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "current").write_text(eid + "\n")


def subprocess_env(eid, secrets, provider=None):
    """The environment every subprocess of this engagement gets: its entry, and the secrets it needs."""
    env = {**os.environ, "SERVING_ENV_ENGAGEMENT_DIR": str(entry_root(eid))}
    if secrets.get("hf_token"):
        env["HF_TOKEN"] = secrets["hf_token"]
    # Daytona, likewise: the customer's key only, never the checkout's `.daytona` file.
    env = {k: v for k, v in env.items() if k != "DAYTONA_API_KEY"}
    env["DAYTONA_NO_KEY_FILE"] = "1"
    if secrets.get("daytona_api_key"):
        env["DAYTONA_API_KEY"] = secrets["daytona_api_key"]
    if secrets.get("modal_token_id") and secrets.get("modal_token_secret"):   # the customer's Modal account, only
        env = modal_env(env, secrets["modal_token_id"], secrets["modal_token_secret"])
    else:                                       # never this host's: a Modal stage without a token fails, not falls back
        env = {k: v for k, v in env.items() if not k.startswith("MODAL_")}
        env["MODAL_CONFIG_PATH"] = MODAL_NO_HOST_CONFIG
    if secrets.get("api_key") and provider in PROVIDERS:
        env[PROVIDERS[provider]["key_env"]] = secrets["api_key"]
        env["AGENT_API_KEY"] = secrets["api_key"]
    return env


# -------------------------------------------------------------------------------------------------- helpers

def _num(v, what, lo=None, hi=None, allow_none=False):
    if v in (None, ""):
        if allow_none:
            return None
        raise ValueError(f"{what} is required")
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {v!r}")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ValueError(f"{what} must be between {lo} and {hi}, got {x:g}")
    return x


def _repo_id(s, what):
    s = (s or "").strip().removeprefix("https://huggingface.co/").removeprefix("datasets/").strip("/")
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$", s):
        raise ValueError(f"{what}: {s!r} is not a Hugging Face repo id (org/name)")
    return s


def plugin_name(repo):
    return re.sub(r"[^A-Za-z0-9._-]", "-", repo.split("/")[-1])[:48]


def hf_api():
    from huggingface_hub import HfApi
    return HfApi()


def repo_info(repo, token, revision=None):
    """(repo_type, info) for a repo that may be a dataset or a model. Raises the Hub's error if neither."""
    api, last = hf_api(), None
    for rtype in ("dataset", "model"):
        try:
            return rtype, api.repo_info(repo, repo_type=rtype, revision=revision or None, token=token or None,
                                        files_metadata=True)
        except Exception as e:  # noqa: BLE001
            last = e
    raise last


def describe_hub_error(e, repo, token):
    s = str(e).splitlines()[0] if str(e) else type(e).__name__
    if any(x in s for x in ("401", "403", "404", "Repository Not Found")) or "gated" in s.lower():
        return (f"{repo}: not found, or not accessible ({s[:60]}). "
                + ("The token given cannot read it." if token else "If it is private or gated, give a Hugging "
                   "Face token with read access."))
    return f"{repo}: {s[:200]}"


def sglang_latest():
    """The latest SGLang release image, pinned: (tag, digest, version). `latest` names a moving target, so the
    digest is what the entry records; the version is the vX.Y.Z tag that shares that digest, when one does."""
    tok = json.loads(urllib.request.urlopen(
        f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{SGLANG_IMAGE}:pull",
        timeout=30).read())["token"]

    def digest(tag):
        req = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{SGLANG_IMAGE}/manifests/{tag}", method="HEAD",
            headers={"Authorization": f"Bearer {tok}",
                     "Accept": "application/vnd.oci.image.index.v1+json,"
                               "application/vnd.docker.distribution.manifest.list.v2+json"})
        return urllib.request.urlopen(req, timeout=30).headers.get("Docker-Content-Digest")

    latest = digest("latest")
    tags = json.loads(urllib.request.urlopen(
        f"https://hub.docker.com/v2/repositories/{SGLANG_IMAGE}/tags?page_size=100&name=v0.", timeout=30).read())
    names = sorted({t["name"] for t in tags.get("results", []) if re.match(r"^v\d+\.\d+\.\d+(-cu\d+)?$", t["name"])},
                   key=lambda n: [int(x) for x in re.findall(r"\d+", n.split("-")[0])], reverse=True)
    for n in names:
        try:
            if digest(n) == latest:
                version = n.split("-")[0]
                return n, latest, version
        except Exception:  # noqa: BLE001
            continue
    return "latest", latest, "latest"


# --------------------------------------------------------------------------------------------- the launch command

def parse_launch(command, model_path):
    """The customer's command -> (env, args, notes). Accepts `sglang serve ...`, `python -m sglang.launch_server ...`
    or bare flags, with optional leading VAR=value assignments. --model-path/--host/--port are the contract's
    (127.0.0.1:8000, the pinned weights) and are replaced; everything else is theirs, verbatim."""
    command = (command or "").strip()
    if not command:
        raise ValueError("the launch command is empty")
    # One command, however it was pasted: Windows line ends, a `\` continuation with spaces after it, or lines
    # that simply break without one -- all joined with a space. Shell syntax is still refused.
    command = re.sub(r"\\[ \t]*\r?\n", " ", command.replace("\r\n", "\n").replace("\r", "\n"))
    command = re.sub(r"\s*\n\s*", " ", command).strip()
    if SHELL_META.search(command):
        raise ValueError("the launch command must be one command: no ; & | ` $ ( ) < > or redirections")
    toks = shlex.split(command)
    env = {}
    while toks and re.match(r"^[A-Z_][A-Z0-9_]*=", toks[0]):
        k, _, v = toks.pop(0).partition("=")
        env[k] = v
    if toks[:1] == ["env"]:
        toks.pop(0)
        while toks and "=" in toks[0] and not toks[0].startswith("-"):
            k, _, v = toks.pop(0).partition("=")
            env[k] = v
    if toks[:2] == ["sglang", "serve"]:
        toks = toks[2:]
    elif len(toks) >= 3 and re.match(r"^python3?$", toks[0]) and toks[1] == "-m" and toks[2] in (
            "sglang.launch_server", "sglang.serve"):
        toks = toks[3:]
    elif toks and not toks[0].startswith("-"):
        raise ValueError(f"the launch command must start with `sglang serve` or `python -m sglang.launch_server`, "
                         f"not {toks[0]!r}")
    notes, args, i = [], [], 0
    replaced = {"--model-path": "the pinned model", "--model": "the pinned model", "--host": "127.0.0.1",
                "--port": "8000"}
    while i < len(toks):
        t = toks[i]
        key = t.split("=", 1)[0]
        if key in replaced:
            val = t.split("=", 1)[1] if "=" in t else (toks[i + 1] if i + 1 < len(toks) else "")
            notes.append(f"{key} {val} -> {replaced[key]} (fixed by the contract)")
            i += 1 if "=" in t else 2
            continue
        args.append(t)
        i += 1
    if "--enable-cache-report" not in args:
        args.insert(0, "--enable-cache-report")
        notes.append("--enable-cache-report added: cached input is read from usage.cached_tokens")
    # SGLang's default DeepGEMM warmup runs every GEMM shape at every M up to 2x the chunked-prefill size: 27 min
    # of a 27B FP8's start on an H200, cached kernels or not, and more than a short agent budget. Fast warmup covers
    # every decode M and a sample of prefill Ms (the rest load on first use). Not a precision setting: the same
    # kernels, loaded sooner or later. The customer's own value, if they set one, stands.
    if "SGLANG_JIT_DEEPGEMM_FAST_WARMUP" not in env:
        env["SGLANG_JIT_DEEPGEMM_FAST_WARMUP"] = "1"
        notes.append("SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1 added: the full DeepGEMM warmup can take most of half an "
                     "hour per start (set it to 0 in the command to keep it)")
    return env, args, notes


def flag_value(args, *names):
    for i, t in enumerate(args):
        for n in names:
            if t == n and i + 1 < len(args):
                return args[i + 1]
            if t.startswith(n + "="):
                return t.split("=", 1)[1]
    return None


# ------------------------------------------------------------------------------------------------ validation

def validate(eid, config, secrets, emit):
    """Check everything the customer supplied. `emit(check)` is called as each check finishes, so the page shows
    them arriving. Returns (normalized config, checks, ok). Nothing is launched on a GPU here."""
    checks = []

    def report(cid, label, status, detail="", data=None):
        c = {"id": cid, "label": label, "status": status, "detail": detail, "t": time.time()}
        if data is not None:
            c["data"] = data
        checks.append(c)
        emit(c)
        return c

    def guard(cid, label, fn):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 -- every failure is a finding, not a crash
            report(cid, label, "fail", str(e) if isinstance(e, ValueError) else f"{type(e).__name__}: {e}"[:400])
            return None

    token = (secrets.get("hf_token") or "").strip()
    norm = {"eid": eid}
    work = eng_dir(eid) / "src"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    # ---- Hugging Face identity (only if a token was given)
    if token:
        def whoami():
            who = hf_api().whoami(token=token)
            report("hf_token", "Hugging Face token", "ok", f"authenticated as {who.get('name')}")
        guard("hf_token", "Hugging Face token", whoami)
    else:
        report("hf_token", "Hugging Face token", "ok", "none given: only public repos are reachable")

    # ---- traffic
    def traffic():
        t = config.get("traffic") or {}
        repo = _repo_id(t.get("repo"), "traffic")
        try:
            rtype, info = repo_info(repo, token, t.get("revision"))
        except Exception as e:  # noqa: BLE001
            raise ValueError(describe_hub_error(e, repo, token))
        size = sum((s.size or 0) for s in (info.siblings or []))
        if size > MAX_PLUGIN_BYTES:
            raise ValueError(f"{repo} is {size / 1e9:.1f} GB; a traffic plugin should be code and data")
        from huggingface_hub import snapshot_download
        name = plugin_name(repo)
        dest = work / "traffic" / name
        snapshot_download(repo, repo_type=rtype, revision=info.sha, token=token or None, local_dir=str(dest))
        shutil.rmtree(dest / ".cache", ignore_errors=True)
        probs = plugin_problems(dest, "traffic")
        if probs:
            raise ValueError(f"{repo} is not a traffic plugin: " + "; ".join(probs[:4]))
        ref = json.loads((dest / "reference.json").read_text())
        knob = "request_rate" if "request_rate" in ref["parameters"] else "concurrency"
        norm["traffic"] = {"repo": repo, "repo_type": rtype, "revision": info.sha, "name": name, "knob": knob,
                           "slo_metrics": ref.get("slo_metrics", {}), "parameters": ref["parameters"],
                           "description": ref.get("description", ""), "run": ref.get("run", {}),
                           "scoring": ref.get("scoring") or {"denominator": "last_completion"},
                           "dev_seeds": (ref.get("calibration") or {}).get("dev_seeds") or [ref["run"].get("seed")]}
        gates, probes = ref.get("gates") or {}, (ref.get("faithfulness") or {}).get("probes") or []
        report("traffic", "Traffic", "ok",
               f"{repo}@{info.sha[:10]} ({rtype}, {size / 1e6:.1f} MB): load knob `{knob}`, SLO metrics "
               f"{', '.join(ref.get('slo_metrics', {})) or 'none'}, income denominator "
               f"{norm['traffic']['scoring']['denominator']}; "
               + (f"faithfulness gated on {len(probes)} probes" if (gates.get("faithfulness") and probes) else
                  "faithfulness off (no probes shipped; the gate applies only when a task supplies them)"))
    guard("traffic", "Traffic", traffic)

    # ---- tests
    tests = config.get("tests") or []
    norm["tests"] = []
    if not tests:
        report("tests", "Tests", "fail", "at least one test repo is required: tests are what keep a fast system "
                                          "honest")
    for i, t in enumerate(tests):
        cid, label = f"test_{i}", f"Test {i + 1}"

        def one_test(t=t, cid=cid, label=label):
            repo = _repo_id(t.get("repo"), label)
            try:
                rtype, info = repo_info(repo, token, t.get("revision"))
            except Exception as e:  # noqa: BLE001
                raise ValueError(describe_hub_error(e, repo, token))
            size = sum((s.size or 0) for s in (info.siblings or []))
            if size > MAX_PLUGIN_BYTES:                       # checked before the download: a model repo named here
                raise ValueError(f"{repo} is {size / 1e9:.1f} GB; a test plugin should be code and data")
            name = plugin_name(repo)
            taken = {x["name"] for x in norm["tests"]} | {(norm.get("traffic") or {}).get("name")}
            while name in taken:
                name += "-2"
            from huggingface_hub import snapshot_download
            dest = work / "tests" / name
            snapshot_download(repo, repo_type=rtype, revision=info.sha, token=token or None, local_dir=str(dest))
            shutil.rmtree(dest / ".cache", ignore_errors=True)
            probs = plugin_problems(dest, "test")
            if probs:
                raise ValueError(f"{repo} is not a test plugin: " + "; ".join(probs[:4]))
            ref = json.loads((dest / "reference.json").read_text())
            rules, gates = ref.get("gate_rules"), ref.get("gates") or {}
            norm["tests"].append({"repo": repo, "repo_type": rtype, "revision": info.sha, "name": name,
                                  "gates": gates, "derived": bool(rules) and not gates})
            n = (rules or {}).get("reference_runs", 1)
            report(cid, label, "ok", f"{repo}@{info.sha[:10]}: " + (
                f"fixed gates {', '.join(gates)}" + (f", confirmed at the reference" if rules else "") if gates
                else f"gates derived at the reference from {n} reference run{'s' if n > 1 else ''}"))
        guard(cid, label, one_test)

    # ---- model
    def model():
        m = config.get("model") or {}
        repo = _repo_id(m.get("repo"), "model")
        api = hf_api()
        try:
            info = api.model_info(repo, revision=m.get("revision") or None, token=token or None, files_metadata=True)
        except Exception as e:  # noqa: BLE001
            raise ValueError(describe_hub_error(e, repo, token))
        size = sum((s.size or 0) for s in (info.siblings or []))
        files = {s.rfilename for s in (info.siblings or [])}
        if "config.json" not in files:
            raise ValueError(f"{repo} has no config.json: not a model SGLang can load")
        if not any(f.endswith((".safetensors", ".bin")) for f in files):
            raise ValueError(f"{repo} has no weight files (.safetensors/.bin)")
        norm["model"] = {"repo": repo, "revision": info.sha, "name": repo.split("/")[-1],
                         "path": f"/models/{repo.split('/')[-1]}", "bytes": size}
        report("model", "Model", "ok", f"{repo}@{info.sha[:10]}: {size / 1e9:.1f} GB of weights"
               + (", gated (your token has access)" if getattr(info, "gated", False) else ""))
    guard("model", "Model", model)

    # ---- launch command
    def launch():
        path = (norm.get("model") or {}).get("path", "/models/model")
        env, args, notes = parse_launch(config.get("launch_command"), path)
        gpus = int(_num((config.get("hardware") or {}).get("gpus") or 1, "GPU count", 1, 8))
        tp = int(flag_value(args, "--tp", "--tp-size", "--tensor-parallel-size") or 1)
        dp = int(flag_value(args, "--dp", "--dp-size", "--data-parallel-size") or 1)
        pp = int(flag_value(args, "--pp", "--pp-size", "--pipeline-parallel-size") or 1)
        if tp * dp * pp > gpus:
            raise ValueError(f"the command uses tp {tp} x dp {dp} x pp {pp} = {tp * dp * pp} GPUs; the engagement "
                             f"has {gpus}")
        draft = None
        dpath = flag_value(args, "--speculative-draft-model-path")
        if dpath and not dpath.startswith("/") and re.match(r"^[\w.-]+/[\w.-]+$", dpath):
            try:
                dinfo = hf_api().model_info(dpath, token=token or None)
            except Exception as e:  # noqa: BLE001
                raise ValueError("draft model " + describe_hub_error(e, dpath, token))
            local = f"/models/{dpath.split('/')[-1]}"
            draft = {"hf_repo": dpath, "revision": dinfo.sha, "path": local}
            args = [a.replace(dpath, local) if a == dpath or a.endswith("=" + dpath) else a for a in args]
            notes.append(f"draft model {dpath}@{dinfo.sha[:10]} pinned and baked in at {local}")
        norm["launch"] = {"env": env, "args": args, "draft": draft, "original": config.get("launch_command")}
        cmd = " ".join(shlex.quote(a) for a in args)
        report("launch", "Launch command", "warn" if tp * dp * pp < gpus else "ok",
               f"sglang {cmd}" + (f"  [{'; '.join(notes)}]" if notes else "")
               + (f"  -- uses {tp * dp * pp} of {gpus} GPUs" if tp * dp * pp < gpus else ""))
    guard("launch", "Launch command", launch)

    # ---- engine: the latest SGLang release
    def engine():
        tag, digest, version = sglang_latest()
        norm["engine"] = {"image": f"{SGLANG_IMAGE}:{tag}", "digest": digest, "version": version}
        report("engine", "Engine", "ok", f"SGLang {version}: {SGLANG_IMAGE}:{tag} @ {digest[:19]}")
    guard("engine", "Engine", engine)

    # ---- GPUs
    def gpus():
        hw = config.get("hardware") or {}
        backend = hw.get("backend")
        n = int(_num(hw.get("gpus") or 1, "GPU count", 1, 8))              # blank: one GPU
        gtype = (hw.get("gpu_type") or "").strip()
        if backend == "local":
            import sys
            sys.path.insert(0, str(REPO))
            from backends import local_docker as L
            inv = L.local_gpus()
            match = [g for g in inv if L.gpu_matches(gtype, g["name"])]
            if not match:
                raise ValueError(f"this host has no {gtype!r} GPU (it has: "
                                 f"{', '.join(sorted({g['name'] for g in inv})) or 'none'})")
            if len(match) < n:
                raise ValueError(f"this host has {len(match)} x {gtype}; the engagement asks for {n}")
            claimed = L.claimed_gpus()
            free = [g for g in match if not g["busy"] and g["memory_used_mib"] < L.FREE_MEMORY_MIB
                    and g["uuid"] not in claimed]
            mem_gb = round(match[0].get("memory_total_mib", 0) / 1024) if match[0].get("memory_total_mib") else None
            cpu_host, mem_host = os.cpu_count() or 8, _host_mem_mb()
            norm["hardware"] = {"backend": "local", "gpu_type": gtype, "gpus": n,
                                "gpu_desc": f"{n} × {match[0]['name']}"
                                            + (f" ({mem_gb} GB{' each' if n > 1 else ''})" if mem_gb else ""),
                                "cpus": max(4, min(16 * n, cpu_host // 2)),
                                "memory_mb": int(max(16384, min(131072 * n, mem_host * 0.4)))}
            status = "ok" if len(free) >= n else "warn"
            report("gpus", "GPUs", status, f"local: {len(match)} x {match[0]['name']} on this host, {len(free)} free now"
                   + ("" if status == "ok" else f" -- the reference and the run wait for {n} to be free"))
        elif backend == "modal":
            if gtype not in MODAL_GPUS:
                raise ValueError(f"Modal has no GPU type {gtype!r}; one of {', '.join(MODAL_GPUS)}")
            tid, tsec = (secrets.get("modal_token_id") or "").strip(), (secrets.get("modal_token_secret") or "").strip()
            if not (tid and tsec):
                raise ValueError("Modal needs your token, ID and secret: runs bill to your Modal workspace (this host's "
                                 "own Modal login is never used)")
            st = modal_status(tid, tsec)
            if not st.get("authenticated"):
                raise ValueError("the Modal token given was refused: " + st.get("detail", ""))
            norm["hardware"] = {"backend": "modal", "gpu_type": gtype, "gpus": n,
                                "gpu_desc": f"{n} × NVIDIA {gtype}", "cpus": 8 * n, "memory_mb": 65536 * n}
            report("gpus", "GPUs", "ok", f"Modal workspace {st['workspace']} (your token): {n} x {gtype}")
        elif backend == "daytona":
            if gtype not in DAYTONA_GPUS:
                raise ValueError(f"Daytona has no GPU type {gtype!r}; one of {', '.join(DAYTONA_GPUS)}")
            key = (secrets.get("daytona_api_key") or "").strip()
            if not key:
                raise ValueError("Daytona needs your API key: sandboxes bill to your Daytona organization (this "
                                 "host's own key is never used)")
            import sys
            sys.path.insert(0, str(REPO))
            from backends import daytona_backend as D
            st = D.check_key(key)
            if not st["ok"]:
                raise ValueError("the Daytona API key was refused: " + st["detail"])
            mem = {"RTX-4090": 24, "RTX-5090": 32, "RTX-PRO-6000": 96, "H100": 80, "H200": 141, "B300": 288}[gtype]
            norm["hardware"] = {"backend": "daytona", "gpu_type": gtype, "gpus": n,
                                "gpu_desc": f"{n} × NVIDIA {gtype.replace('-', ' ')} ({mem} GB{' each' if n > 1 else ''})",
                                "cpus": 16 * n, "memory_mb": 196608 * n, "spot": bool(hw.get("spot"))}
            report("gpus", "GPUs", "ok", f"Daytona (your API key, {st['detail']}): {n} x {gtype}; the task image is "
                                         f"built on Daytona as a single layer on first use"
                                         + ("; the agent's phase on spot GPUs (evictions resume from a save every "
                                            "2 min; the reference and acceptance stay on-demand)"
                                            if hw.get("spot") else ""))
        else:
            raise ValueError("choose where the GPUs are: local, Modal or Daytona")
    guard("gpus", "GPUs", gpus)

    # ---- weights fit
    m, hw = norm.get("model"), norm.get("hardware")
    if m and hw:
        per_gpu = {"L4": 24, "A10G": 24, "T4": 16, "L40S": 48, "A100-40GB": 40, "A100-80GB": 80, "H100": 80,
                   "H200": 141, "H200 NVL": 141, "B200": 180, "RTX-PRO-6000": 96, "RTX-4090": 24, "RTX-5090": 32,
                   "B300": 288}.get(hw["gpu_type"])
        if per_gpu:
            total = per_gpu * hw["gpus"]
            gb = m["bytes"] / 1e9
            status = "fail" if gb > total * 0.95 else ("warn" if gb > total * 0.8 else "ok")
            report("fit", "Weights fit", status, f"{gb:.1f} GB of weights on {total} GB of GPU memory "
                   f"({gb / total:.0%})" + ("; little is left for the KV cache" if status == "warn" else ""))
        if hw["backend"] == "local":
            # Where the local backend keeps weights (SERVING_ENV_LOCAL_STATE/models), not an assumed path: the
            # check has to look at the disk the download will actually land on.
            import sys
            sys.path.insert(0, str(REPO))
            from backends import local_docker as L
            step = {"model": m["repo"], "revision": m["revision"]}
            target = L.model_dir(step)
            cached = (target / ".complete").is_file()
            probe = target
            while not probe.exists():
                probe = probe.parent
            free = shutil.disk_usage(probe).free / 1e9
            need = m["bytes"] / 1e9 + 20                  # the weights, plus room for images' writes and logs
            status = "ok" if cached or free > need else "fail"
            report("disk", "Disk", status, f"weights already cached at {target.parent.parent}" if cached else
                   f"{free:.0f} GB free at {probe} for {m['bytes'] / 1e9:.0f} GB of weights"
                   + ("" if status == "ok" else " plus 20 GB headroom: free space, or point SERVING_ENV_LOCAL_STATE "
                      "at a larger disk"))

    # ---- prices
    def prices():
        p = config.get("prices") or {}
        inp = _num(p.get("input"), "input price", 0, 1000)
        out = _num(p.get("output"), "output price", 0, 1000)
        cached = _num(p.get("cached_input"), "cached input price", 0, 1000, allow_none=True)
        cached = inp if cached is None else cached
        if inp + out <= 0:
            raise ValueError("input and output prices are both 0: income would always be 0")
        norm["prices"] = {"input": inp, "cached_input": cached, "output": out}
        report("prices", "Prices", "ok", f"${inp:g}/M input, ${cached:g}/M cached input, ${out:g}/M output")
    guard("prices", "Prices", prices)

    # ---- load, SLO, window, seeds: against what the traffic declares
    def workload():
        tr = norm.get("traffic")
        if not tr:
            raise ValueError("needs a valid traffic")
        knob, params = tr["knob"], tr["parameters"]
        p = params[knob]
        load = _num(config.get("load"), f"{knob}", p.get("min"), p.get("max"), allow_none=True)
        load = p.get("default", 1) if load is None else load
        if p.get("type") == "int":
            load = int(load)
        # The SLO is not an input here: it is set after the reference, from what the stock server measured
        # (set_slo below), and written into the entry before the agent starts.
        dur_spec = params.get("duration_s")
        duration = None
        if dur_spec:
            duration = _num(config.get("duration_s"), "window", dur_spec.get("min"), dur_spec.get("max"),
                            allow_none=True)
            duration = dur_spec.get("default") if duration is None else duration
        seeds = config.get("grader_seeds") or DEFAULT_GRADER_SEEDS
        seeds = [int(s) for s in (seeds if isinstance(seeds, list) else str(seeds).replace(",", " ").split())]
        clash = set(seeds) & {s for s in tr["dev_seeds"] if s is not None}
        if clash:
            raise ValueError(f"grader seeds {sorted(clash)} are the traffic's own dev seeds: held-out seeds must "
                             "not be ones the agent can run")
        # Development seeds measured for the report -- on the reference and, after grading, on the delivered
        # system -- so the SLO and income can be read per seed on the draws the agent could see as well.
        dev = config.get("dev_seeds") or [tr["run"].get("seed")]
        dev = [int(s) for s in (dev if isinstance(dev, list) else str(dev).replace(",", " ").split())]
        if set(dev) & set(seeds):
            raise ValueError(f"seeds {sorted(set(dev) & set(seeds))} are both dev and grader seeds")
        if len(dev) > 8:
            raise ValueError("at most 8 dev seeds: each is a full traffic run on the reference and on the result")
        norm["workload"] = {"load": load, "duration_s": duration, "grader_seeds": seeds, "dev_seeds": dev}
        report("workload", "Load and seeds", "ok",
               f"{knob} {load:g}" + (f"; window {duration:g} s" if duration else "") + f"; grader seeds {seeds}; "
               f"dev seeds {dev}. The SLO is set after the reference, from what it measures "
               f"({', '.join(tr['slo_metrics']) or 'no SLO metrics declared'}).")
    guard("workload", "Load and seeds", workload)

    # ---- time budget
    def budget():
        hours = _num(config.get("hours"), "time budget", 0.25, 24)
        w = norm.get("workload") or {}
        run_min = ((w.get("duration_s") or 600) + ((norm.get("traffic") or {}).get("run") or {}).get("drain_s", 300)) / 60
        norm["hours"] = hours
        accept_min = prior_estimate(run_min, len(w.get("grader_seeds") or [1]), len(w.get("dev_seeds") or []),
                                    len(norm.get("tests") or []))["acceptance"]
        status = "warn" if hours * 60 < 4 * run_min else "ok"
        report("budget", "Time budget", status,
               f"{hours:g} h for the agent, then acceptance (roughly {accept_min:.0f} min; the reference measures "
               f"the server start and every test, and the estimate is replaced by those measurements)"
               + (f"; a full traffic run is ~{run_min:.0f} min, so the agent can measure only a few times"
                  if status == "warn" else ""))
    guard("budget", "Time budget", budget)

    # ---- the agent and the model behind it
    def agent():
        a = config.get("agent") or {}
        agent_name = a.get("name") or "s800-ssd"
        if agent_name not in ("s800-ssd", "s800-old") or not (REPO / "agents" / agent_name / "harness.toml").is_file():
            raise ValueError("the agent must be s800-ssd (or s800-old)")
        prov = a.get("provider")
        if prov not in PROVIDERS:
            raise ValueError(f"provider must be one of {', '.join(PROVIDERS)}")
        model_id = (a.get("model") or PROVIDERS[prov]["default_model"]).strip()
        base = PROVIDERS[prov]["base_url"]
        effort = a.get("effort") or "max"
        if effort not in EFFORTS:
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}")
        key = (secrets.get("api_key") or "").strip()
        if not key:
            raise ValueError(f"an API key for {PROVIDERS[prov]['label']} is required")
        ok, detail = probe_model(base, model_id, key)
        if not ok:
            raise ValueError(detail)
        norm["agent"] = {"name": agent_name, "provider": prov, "model": model_id, "base_url": base, "effort": effort}
        report("agent", "Agent", "ok", f"{agent_name} on {PROVIDERS[prov]['label']} `{model_id}`: {detail}")
    guard("agent", "Agent", agent)

    worst = max((STATUS_ORDER[c["status"]] for c in checks), default=0)
    ok = worst < STATUS_ORDER["fail"] and all(k in norm for k in
                                              ("traffic", "model", "launch", "engine", "hardware", "prices",
                                               "workload", "hours", "agent")) and norm["tests"]
    return norm, checks, ok


def plugin_problems(d, kind):
    """What is wrong with a downloaded plugin, as sentences. Empty means it follows our format."""
    import sys
    sys.path.insert(0, str(ENV_DIR))
    import schema
    probs = []
    for f in ("run.sh", "reference.json"):
        if not (d / f).is_file():
            probs.append(f"no {f}")
    if probs:
        return probs
    # The image builds the plugin's venv at /opt/serving-env/venvs/<its directory name>. A run.sh that names a
    # different venv falls back to the system python and fails on its first import -- only at the reference.
    for venv in set(re.findall(r"/opt/serving-env/venvs/([A-Za-z0-9._-]+)/", (d / "run.sh").read_text())):
        if venv != d.name:
            probs.append(f"run.sh looks for its venv at /opt/serving-env/venvs/{venv}, but the image names it after "
                         f"the plugin's directory ({d.name}): use /opt/serving-env/venvs/$(basename \"$HERE\")")
    try:
        ref = json.loads((d / "reference.json").read_text())
    except ValueError as e:
        return [f"reference.json is not JSON ({e})"]
    if kind == "traffic":
        probs += [p for p in schema.problems(ref, schema.TRAFFIC, "reference.json")]
        params = ref.get("parameters") or {}
        system = [k for k, v in params.items() if isinstance(v, dict) and v.get("set_by") == "system"]
        if not system:
            probs.append("parameters declare no `set_by: system` load knob (concurrency or request_rate)")
        for mname, m in (ref.get("slo_metrics") or {}).items():
            probs += schema.problems(m, schema.SLO_METRIC, f"slo_metrics.{mname}")
        for pname, prm in params.items():
            probs += schema.problems(prm, schema.PARAMETER, f"parameters.{pname}")
        if not (ref.get("run") or {}).get("seed") and (ref.get("run") or {}).get("seed") != 0:
            probs.append("run.seed is missing: held-out grading needs a seeded generator")
    else:
        probs += schema.problems(ref, schema.TEST_PLUGIN, "reference.json")
        if ref.get("gate_rules"):
            if not (d / "calibrate.py").exists():
                probs.append("reference.json has gate_rules but the repo has no calibrate.py to derive the gates")
        elif not ref.get("gates"):
            probs.append("reference.json declares neither gates nor gate_rules (+ calibrate.py)")
    return probs


def probe_model(base_url, model, key):
    """One tiny Messages call, exactly as s800's own preflight makes it. (ok, detail)."""
    body = json.dumps({"model": model, "max_tokens": 16,
                       "messages": [{"role": "user", "content": "Reply with the word ok."}]}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/messages", data=body, method="POST", headers={
        "content-type": "application/json", "x-api-key": key, "authorization": "Bearer " + key,
        "anthropic-version": "2023-06-01"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.loads(r.read())
        text = "".join(b.get("text", "") for b in d.get("content", []) if isinstance(b, dict))
        return True, f"answered in {time.time() - t0:.1f}s ({text.strip()[:20]!r})"
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:300]
        return False, f"{base_url} refused model {model!r}: HTTP {e.code} {msg}"
    except Exception as e:  # noqa: BLE001
        return False, f"{base_url}: {type(e).__name__}: {e}"[:300]


MODAL_NO_HOST_CONFIG = str(HERE / ".modal-none.toml")    # never created: Modal finds no profile, so no host login


def modal_env(env, token_id, token_secret):
    """Modal as the customer and only the customer: their token in the environment (never written anywhere), and
    the host's ~/.modal.toml hidden, so a missing or wrong token can never fall back to this host's own login."""
    env = {k: v for k, v in env.items() if not k.startswith("MODAL_")}
    env.update(MODAL_TOKEN_ID=token_id, MODAL_TOKEN_SECRET=token_secret, MODAL_CONFIG_PATH=MODAL_NO_HOST_CONFIG)
    return env


def modal_status(token_id, token_secret):
    """Who the customer's token runs as. `modal token info` asks Modal's servers, so a revoked or mistyped token
    fails here. Returns workspace and user only -- never a token. There is no host fallback."""
    import subprocess
    import sys
    source = "customer"
    if not (token_id and token_secret):
        return {"authenticated": False, "source": source, "detail": "no Modal token given"}
    env = modal_env(os.environ, token_id, token_secret)
    try:
        p = subprocess.run([sys.executable, "-m", "modal", "token", "info"], capture_output=True, text=True,
                           timeout=60, cwd=REPO, env=env)
    except Exception as e:  # noqa: BLE001
        return {"authenticated": False, "source": source, "detail": f"{type(e).__name__}: {e}"[:200]}
    info = dict(re.findall(r"^(Workspace|User):\s*(.+?)\s*(?:\(|$)", p.stdout, re.M))
    if p.returncode == 0 and info.get("Workspace"):
        return {"authenticated": True, "source": source, "workspace": info["Workspace"], "user": info.get("User", "")}
    err = re.sub(r"[│╭╮╰╯─]", "", p.stderr or p.stdout).strip()
    return {"authenticated": False, "source": source, "detail": " ".join(err.split())[:200] or "not authenticated"}


def _host_mem_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 65536


def local_inventory():
    """This host's GPUs, grouped by name, for the page's GPU picker."""
    import sys
    sys.path.insert(0, str(REPO))
    try:
        from backends import local_docker as L
        inv, claimed = L.local_gpus(), L.claimed_gpus()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:200], "gpus": []}
    out = {}
    for g in inv:
        name = g["name"].replace("NVIDIA ", "")
        o = out.setdefault(name, {"name": name, "total": 0, "free": 0})
        o["total"] += 1
        if not g["busy"] and g["memory_used_mib"] < L.FREE_MEMORY_MIB and g["uuid"] not in claimed:
            o["free"] += 1
    return {"gpus": list(out.values())}


# ------------------------------------------------------------------------------------------- the entry itself

def build_entry(eid, norm):
    """Write the engagement's task entry from the validated inputs. Returns its directory."""
    src, dest = eng_dir(eid) / "src", entry_dir(eid)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    tr, w, hw, m, ln, en = (norm[k] for k in ("traffic", "workload", "hardware", "model", "launch", "engine"))
    knob = tr["knob"]

    # traffic: the customer's plugin, with their prices and their load, and nothing measured yet
    shutil.copytree(src / "traffic" / tr["name"], dest / "traffic" / tr["name"],
                    ignore=shutil.ignore_patterns(".git*", ".cache", "__pycache__"))
    tref_path = dest / "traffic" / tr["name"] / "reference.json"
    tref = json.loads(tref_path.read_text())
    tref["pricing_usd_per_million_tokens"] = {**norm["prices"], "note": "The customer's prices."}
    tref["parameters"][knob]["default"] = w["load"]
    if w.get("duration_s") and "duration_s" in tref["parameters"]:
        tref["parameters"]["duration_s"]["default"] = w["duration_s"]
    tref["reference_measurements"] = {"engine": "not measured", "hardware": "not measured", "window": "not measured",
                                      f"by_{knob}": {}}
    cal = dict(tref.get("calibration") or {})
    cal.pop("grader_seeds", None)
    cal["default_load"] = f"{w['load']:g}: the load the customer runs"
    cal.setdefault("probes", "as shipped by the customer's traffic repo")
    tref["calibration"] = cal
    tref_path.write_text(json.dumps(tref, indent=2) + "\n")

    # grader: the same file on the held-out seeds
    g = json.loads(tref_path.read_text())
    g["run"]["seed"] = w["grader_seeds"][0]
    g["calibration"] = {**{k: v for k, v in cal.items() if k != "dev_seeds"}, "grader_seeds": w["grader_seeds"]}
    (dest / "grader" / "traffic" / tr["name"]).mkdir(parents=True)
    (dest / "grader" / "traffic" / tr["name"] / "reference.json").write_text(json.dumps(g, indent=2) + "\n")

    for t in norm["tests"]:
        shutil.copytree(src / "tests" / t["name"], dest / "tests" / t["name"],
                        ignore=shutil.ignore_patterns(".git*", ".cache", "__pycache__"))

    # the reference command, as the entry records it
    env_prefix = ("env " + " ".join(f"{k}={v}" for k, v in sorted(ln["env"].items())) + " ") if ln["env"] else ""
    launch = (f"{env_prefix}python3 -m sglang.launch_server --model-path {m['path']} --host 127.0.0.1 --port 8000 "
              + " ".join(shlex.quote(a) for a in ln["args"])).strip()
    engine = {
        "image": en["image"], "image_digest": en["digest"], "engine": f"SGLang {en['version'].lstrip('v')}",
        "source_path_in_image": SGLANG_SOURCE, "reference_launch_command": launch,
        "model": {"name": m["name"], "hf_repo": m["repo"], "revision": m["revision"], "path": m["path"]},
        "hardware": {k: hw[k] for k in ("gpu_type", "gpus", "gpu_desc", "cpus", "memory_mb", "backend")},
    }
    if ln.get("draft"):
        engine["draft_model"] = ln["draft"]
    (dest / "engine.json").write_text(json.dumps(engine, indent=2) + "\n")

    run_min = ((w.get("duration_s") or 600) + (tr.get("run") or {}).get("drain_s", 300)) / 60
    n_seeds = len(w["grader_seeds"]) + len(w.get("dev_seeds") or [])
    lines = [f"# Customer engagement {eid}: {m['name']} on {hw['gpu_desc']} ({hw['backend']}).",
             "# Built by the console from the customer's own traffic, tests, model, command, GPUs and prices.",
             f'model = "{m["name"]}"', f'hardware = "{hw["gpu_desc"]}"', f'traffic = "{tr["name"]}"',
             "tests = [" + ", ".join(f'"{t["name"]}"' for t in norm["tests"]) + "]",
             f"hours = {norm['hours']:g}",
             "# dev seeds measured after grading, on the reference and the delivered system: a report, not the grade",
             "report_dev_seeds = [" + ", ".join(str(s) for s in w["dev_seeds"]) + "]",
             "# The SLO is the customer's requirement, reported per graded seed beside income; completion and the",
             "# tests gate.", "slo_gate = false", "", "[slo]",
             "# set after the reference (the console's SLO step), before the agent starts"]
    lines += ["", "[eval]", "ready_timeout_s = 2400", f"traffic_timeout_s = {int(run_min * 60 + 1200)}",
              "test_timeout_s = { " + ", ".join(f'"{t["name"]}" = 5400' for t in norm["tests"]) + " }",
              estimate_line(prior_estimate(run_min, len(w["grader_seeds"]), len(w.get("dev_seeds") or []),
                                           len(norm["tests"])))]
    if w.get("duration_s"):
        lines += ["", "[traffic_params]", f"duration_s = {w['duration_s']:g}"]
    (dest / "task.toml").write_text("\n".join(lines) + "\n")
    (dest / "README.md").write_text(
        f"# {task_name(eid)}\n\nA customer engagement composed in the console.\n\n"
        f"- traffic: `{tr['repo']}@{tr['revision'][:10]}`\n"
        + "".join(f"- test: `{t['repo']}@{t['revision'][:10]}`\n" for t in norm["tests"])
        + f"- model: `{m['repo']}@{m['revision'][:10]}`\n- engine: `{en['image']}@{en['digest'][:19]}`\n"
          f"- hardware: {hw['gpu_desc']} ({hw['backend']})\n")
    return dest


def entry_inputs(norm):
    """Configuration fields that determine the task entry and reference measurements (all fields except agent and
    budget). Compare the engine by image digest and version rather than mutable registry tags so alias tags pointing to
    the same digest do not invalidate an existing reference measurement."""
    out = {k: v for k, v in (norm or {}).items() if k not in ("agent", "hours", "eid")}
    if isinstance(out.get("engine"), dict):
        out["engine"] = {k: out["engine"].get(k) for k in ("digest", "version")}
    return out


def changed_inputs(previous, norm):
    a, b = entry_inputs(previous), entry_inputs(norm)
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def set_hours(eid, hours):
    p = entry_dir(eid) / "task.toml"
    p.write_text(re.sub(r"(?m)^hours = .*$", f"hours = {hours:g}", p.read_text()))


# ------------------------------------------------------------------------------------ results, per seed

def seed_rows(runs, role, slo):
    """One row per seed: income, every SLO metric beside its limit, whether each is met, and the counts."""
    return [seed_row(r, role, slo) for r in runs]


# The SLO metric -> the percentile key a traffic reports it under. Plugins differ (agentx: ttft_p90_s; poisson:
# ttft_p90), so each metric lists every spelling in use.
SLO_KEYS = {"ttft_s": ("ttft_p{p}_s", "ttft_p{p}"), "stream_tokens_per_s": ("stream_tps_p{p}",),
            "tpot_s": ("tpot_p{p}_s", "tpot_p{p}")}


RAW_KEYS = ("income_per_gpu_hour", "requests_completed", "requests_failed")


def seed_row(r, role, slo):
    """A seed's row, judged against `slo`. The raw percentiles are kept (`raw`), so a row measured before the SLO
    existed -- the reference is measured first and the SLO is set from it -- can be judged again later."""
    m = r.get("metrics") or r.get("raw") or {}
    raw = {k: v for k, v in m.items() if k in RAW_KEYS or k.startswith(("ttft_p", "stream_tps_p", "tpot_p"))}
    row = {"seed": r.get("seed"), "role": role, "gate": r.get("gate"), "raw": raw,
           "income_per_gpu_hour": m.get("income_per_gpu_hour"), "slo_met": None,
           "requests_completed": m.get("requests_completed"), "requests_failed": m.get("requests_failed"),
           "slo": {}}
    for name, rule in slo.items():
        keys = [k.format(p=rule["percentile"]) for k in SLO_KEYS.get(name, (name,))]
        v = next((m[k] for k in keys if m.get(k) is not None), None)
        bound = "max" if "max" in rule else "min"
        ok = None if v is None else (v <= rule["max"] if bound == "max" else v >= rule["min"])
        row["slo"][name] = {"value": v, "percentile": rule["percentile"], bound: rule[bound], "met": ok}
    if row["slo"]:
        row["slo_met"] = all(x["met"] for x in row["slo"].values())
    return row


def rejudge(rows, slo):
    """Stored rows judged against the current SLO (a row keeps the load it was measured at)."""
    out = []
    for r in rows or []:
        row = seed_row({"seed": r["seed"], "gate": r.get("gate"), "raw": r.get("raw") or {}}, r["role"], slo)
        if "load" in r:
            row["load"] = r["load"]
        out.append(row)
    return out


SUGGEST_MARGIN = 1.2


def suggest_slo(rows, slo_metrics):
    """Suggest initial SLO bounds at `1.2x` the worst seed of the reference at the chosen load across both dev and
    graded seeds, ensuring the stock server satisfies the suggested SLO on every evaluated seed. The console displays
    the reference's graded-seed metrics to the caller, while the agent receives only the resulting SLO threshold."""
    pool = list(rows)
    out = {}
    for name, spec in (slo_metrics or {}).items():
        p = int(spec["percentile"])
        keys = [k.format(p=p) for k in SLO_KEYS.get(name, (name,))]
        vals = [next((r["raw"][k] for k in keys if (r.get("raw") or {}).get(k) is not None), None) for r in pool]
        vals = [v for v in vals if isinstance(v, (int, float)) and v > 0]
        if not vals:
            continue
        if spec["direction"] == "max":
            worst, value = max(vals), max(vals) * SUGGEST_MARGIN
        else:
            worst, value = min(vals), min(vals) / SUGGEST_MARGIN
        step = float(spec.get("step") or 0) or None
        out[name] = {"percentile": p, "direction": spec["direction"], "value": round(value, 3), "worst": worst,
                     "label": spec.get("label", name), "unit": spec.get("unit", ""), "step": step}
    return out


def normalize_slo(given, slo_metrics):
    """{metric: number} from the page -> the task's [slo] shape, only for metrics the traffic declares."""
    slo = {}
    for name, v in (given or {}).items():
        if v in (None, ""):
            continue
        spec = (slo_metrics or {}).get(name)
        if spec is None:
            raise ValueError(f"the traffic does not report {name!r}")
        x = _num(v, spec.get("label", name), 0)
        if x <= 0:
            raise ValueError(f"{spec.get('label', name)} must be positive")
        slo[name] = {"percentile": int(spec["percentile"]), spec["direction"]: x}
    if not slo:
        raise ValueError("set at least one SLO limit")
    return slo


def write_slo(eid, slo):
    """Rewrite the entry's [slo] table: this is what the agent's brief and acceptance read."""
    p = entry_dir(eid) / "task.toml"
    text = p.read_text()
    start = text.index("[slo]")
    end = text.index("\n[", start + 1) if "\n[" in text[start + 1:] else len(text)
    body = ["[slo]", "# the customer's, set after the reference"]
    for metric, rule in slo.items():
        bound = "max" if "max" in rule else "min"
        body.append(f"{metric} = {{ percentile = {rule['percentile']}, {bound} = {rule[bound]:g} }}")
    p.write_text(text[:start] + "\n".join(body) + "\n" + text[end:])


PRIOR_SERVER_START_MIN = 10          # before the reference has measured one
PRIOR_TEST_MIN = 5                   # one run of a test, likewise


def prior_estimate(run_min, n_grader, n_dev, n_tests):
    """Minutes, before anything is measured. `traffic` and `tests` are one evaluation (a server start, the graded
    seeds; the tests), as the brief quotes them; `acceptance` is the whole of it, with the dev-seed report (a second
    server start and the dev seeds) that follows the grading."""
    traffic = PRIOR_SERVER_START_MIN + run_min * n_grader
    tests = PRIOR_TEST_MIN * n_tests
    dev = (PRIOR_SERVER_START_MIN + run_min * n_dev) if n_dev else 0
    return {"traffic": traffic, "tests": tests, "traffic+tests": traffic + tests, "acceptance": traffic + tests + dev}


def accept_estimate(timing, load, n_grader, n_dev, run_min):
    """The same minutes from what the reference measured (reference.timing): the fastest server start it saw, the
    traffic's own run time per seed at the chosen load, one run of each test. None if nothing was measured."""
    ready = min(timing.get("server_ready_s") or [0]) / 60 or PRIOR_SERVER_START_MIN
    per = (timing.get("traffic_s") or {}).get(f"{load:g}") or {}
    runs = [s for role in ("grader", "dev") for s in per.get(role) or []]
    one = (sum(runs) / len(runs) / 60) if runs else run_min
    tests = sum((timing.get("test_s") or {}).values()) / 60
    if not timing.get("server_ready_s") and not runs:
        return None
    stop = 1                                              # stopping a server, uploading the grader bundle
    traffic = ready + one * n_grader
    dev = (ready + one * n_dev + stop) if n_dev else 0
    return {"traffic": traffic, "tests": tests, "traffic+tests": traffic + tests,
            "acceptance": traffic + tests + stop + dev}


def estimate_line(est):
    return ("estimate_min = { " + ", ".join(f'"{k}" = {max(1, round(v))}' if "+" in k else f"{k} = {max(1, round(v))}"
                                            for k, v in est.items()) + " }")


def apply_operating_point(eid, norm, load, slo):
    """The customer's choice after the reference: the load the stock server is compared at, and the SLO. Into the
    entry: the traffic's default load (the brief's baseline row), the per-seed block measured at that load (dev copy
    and grader copy, from reference_rungs.json), and the task's [slo]."""
    tr = norm["traffic"]
    knob = tr["knob"]
    rungs = json.loads((eng_dir(eid) / "reference_rungs.json").read_text())
    at = rungs.get(f"{load:g}")
    if at is None:
        raise ValueError(f"{knob} {load:g} was not measured; choose one of {', '.join(rungs)}")
    entry = entry_dir(eid)
    for rel, role in ((Path("traffic") / tr["name"] / "reference.json", "dev"),
                      (Path("grader") / "traffic" / tr["name"] / "reference.json", "grader")):
        p = entry / rel
        ref = json.loads(p.read_text())
        ref["parameters"][knob]["default"] = load
        rm = ref.setdefault("reference_measurements", {})
        rm["by_seed"], rm["by_seed_load"] = at.get(role, {}), f"{load:g}"
        cal = ref.setdefault("calibration", {})
        cal["default_load"] = (f"{load:g}: the operating point the customer chose after the reference swept "
                               f"{', '.join(rungs)}")
        p.write_text(json.dumps(ref, indent=2) + "\n")
    write_slo(eid, slo)
    st = load_state(eid) or {}
    timing = ((st.get("stages") or {}).get("reference") or {}).get("result", {}).get("timing")
    w = norm["workload"]
    run_min = ((w.get("duration_s") or 600) + (tr.get("run") or {}).get("drain_s", 300)) / 60
    est = accept_estimate(timing or {}, load, len(w["grader_seeds"]), len(w.get("dev_seeds") or []), run_min)
    if est:
        toml = entry / "task.toml"
        toml.write_text(re.sub(r"(?m)^estimate_min = .*$", estimate_line(est), toml.read_text()))
