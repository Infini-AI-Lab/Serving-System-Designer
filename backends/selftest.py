#!/usr/bin/env python3
"""Exercise the execution backends.

    python3 backends/selftest.py            # the interface, image descriptions, GPU matching: no daemon, seconds
    python3 backends/selftest.py --live     # + the local backend for real: a container, exec, upload, snapshot,
                                            #   attach, loss detection, and (if a GPU is free) GPU passthrough

The live half needs Docker on this host. It never touches Modal: the Modal backend's only live dependency is
Modal itself, and every run exercises it.
"""
import argparse
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import backends as B  # noqa: E402
import backends.base  # noqa: E402,F401
from backends import local_docker as L  # noqa: E402

FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'}: {name}" + (f" -- {detail}" if detail and not ok else ""))
    if not ok:
        FAILED.append(name)


def offline():
    # --- the registry
    check("three backends are registered: daytona, local and modal", B.names() == ["daytona", "local", "modal"],
          str(B.names()))
    try:
        B.get_backend("nope")
        check("an unknown backend is refused", False)
    except SystemExit:
        check("an unknown backend is refused", True)

    # --- ImageSpec
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "pkg").mkdir()
        (d / "pkg" / "a.py").write_text("x = 1\n")
        (d / "pkg" / "__pycache__").mkdir()
        (d / "pkg" / "__pycache__" / "a.pyc").write_bytes(b"junk")
        (d / "f.sh").write_text("echo hi\n")
        spec = (B.ImageSpec("ubuntu:24.04").run("apt-get update", "echo 'multi\nline'")
                .copy(d / "pkg", "/opt/pkg", ignore=["__pycache__"]).copy(d / "f.sh", "/usr/local/bin/f")
                .env({"CONFIG": json.dumps({"model": "x", "path": "$HOME"}), "PLAIN": "1"}))
        again = B.ImageSpec.from_data(json.loads(json.dumps(spec.to_data())))
        check("an ImageSpec survives a round trip through plain data", again.digest() == spec.digest())
        dig = spec.digest()
        (d / "pkg" / "__pycache__" / "a.pyc").write_bytes(b"other junk")
        check("an ignored file does not change the digest", spec.digest() == dig)
        (d / "pkg" / "a.py").write_text("x = 2\n")
        check("a copied file's bytes change the digest", spec.digest() != dig)
        try:
            B.ImageSpec.from_data({"base": "x", "steps": [{"copy": str(d / "missing"), "to": "/x"}]})
            check("a copy of a missing path is refused at description time", False)
        except ValueError:
            check("a copy of a missing path is refused at description time", True)
        try:
            B.ImageSpec.from_data({"base": "x", "steps": [{"run": "a", "env": {}}]})
            check("a step with two kinds is refused", False)
        except ValueError:
            check("a step with two kinds is refused", True)

        # --- the local backend's Dockerfile
        ctx = d / "ctx"
        ctx.mkdir()
        text = L.write_context(spec, ctx)
        check("Dockerfile starts FROM the base", text.splitlines()[1] == "FROM ubuntu:24.04", text.splitlines()[1])
        check("steps keep their order", text.index("RUN apt-get update") < text.index("COPY s2/ /opt/pkg/")
              < text.index("COPY s3 /usr/local/bin/f") < text.index("ENV CONFIG="))
        check("a multi-line run becomes a heredoc", "RUN <<'SERVING_ENV_STEP'\necho 'multi\nline'\nSERVING_ENV_STEP" in text)
        check("ignored files stay out of the build context", not (ctx / "s2" / "__pycache__").exists()
              and (ctx / "s2" / "a.py").exists())
        check("ENV values with quotes and $ are escaped", 'ENV CONFIG="{\\"model\\": \\"x\\", \\"path\\": \\"\\$HOME\\"}"'
              in text, [l for l in text.splitlines() if l.startswith("ENV CONFIG")])

        # --- model steps: the local backend mounts one host copy read-only, recorded as an image label
        mspec = B.ImageSpec("ubuntu:24.04").model("org/m", "abc123", "/models/m").run("echo after")
        mctx = d / "mctx"
        mctx.mkdir()
        mtext = L.write_context(mspec, mctx)
        want = [{"src": str(L.model_dir(mspec.steps[0])), "dst": "/models/m"}]
        label = [l for l in mtext.splitlines() if l.startswith("LABEL serving-env.mounts=")]
        check("a model step becomes a mount label, not a download layer", label and json.loads(
            label[0].split("=", 1)[1].strip("'")) == want and "snapshot_download" not in mtext, mtext)
        check("the mount point exists in the image", "RUN mkdir -p /models/m" in mtext)
        check("the model cache is keyed by repo and revision", L.model_dir(mspec.steps[0]).parts[-2:] == ("org--m", "abc123"))
        other = B.ImageSpec("ubuntu:24.04").model("org/m", "abc124", "/models/m").run("echo after")
        check("a different revision is a different image", other.digest() != mspec.digest())
        try:
            B.ImageSpec.from_data({"base": "x", "steps": [{"model": "org/m", "to": "/m"}]})
            check("an unpinned model step is refused", False)
        except ValueError:
            check("an unpinned model step is refused", True)
        cmd = B.base.model_download_command(mspec.steps[0])
        check("Modal bakes a model step with the download command it always ran", cmd == (
            "python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('org/m', "
            "revision='abc123', local_dir='/models/m')\""), cmd)

        # --- the Modal backend builds the same description (lazily: no network)
        try:
            import modal
            img = B.get_backend("modal").image(spec.to_data())
            check("the Modal backend turns the same description into a modal.Image", isinstance(img, modal.Image))
        except ImportError:
            print("skip: modal not installed")

    # --- GPU matching: word-exact, in order
    cases = [("L4", "NVIDIA L4", True), ("L4", "NVIDIA L40S", False), ("L40S", "NVIDIA L40S", True),
             ("H100", "NVIDIA H100 80GB HBM3", True), ("H200", "NVIDIA H200 NVL", True),
             ("RTX-PRO-6000", "NVIDIA RTX PRO 6000 Blackwell Server Edition", True),
             ("A100-80GB", "NVIDIA A100-SXM4-80GB", True), ("A100-80GB", "NVIDIA A100-SXM4-40GB", False),
             ("H100", "NVIDIA H200 NVL", False)]
    for want, have, expect in cases:
        check(f"gpu {want!r} {'matches' if expect else 'does not match'} {have!r}", L.gpu_matches(want, have) == expect)

    # --- the environment describes its machine as data, with neither Modal nor backends imported
    src = (REPO / "envs" / "serving" / "env.py").read_text()
    check("envs/serving/env.py imports neither modal nor backends", "import modal" not in src and "backends" not in
          src.split("class Environment")[0])

    # --- external processes on a sandbox's GPU: identified via cgroup membership so container-owned processes are
    # excluded while external host jobs occupying VRAM are reported.
    import os
    import subprocess
    from types import SimpleNamespace
    from backends import local_docker as LD
    me = Path(f"/proc/{os.getpid()}/cgroup").read_text()
    ours = next((w for w in me.replace("/", " ").split() if len(w) > 3), "cgroup")   # a word in this process's cgroup
    saved_run, saved_sub = LD._run, subprocess.run

    def fake_smi(pid):
        return lambda *a, **k: SimpleNamespace(stdout=f"GPU-A, {pid}, 44000\nGPU-B, 1, 9\n", returncode=0)
    try:
        LD._run = lambda *a, **k: SimpleNamespace(returncode=0, stdout=f"nothere|GPU-A\n")
        subprocess.run = fake_smi(os.getpid())
        got = LD.LocalSandbox("x").foreign_gpu_use()
        check("a process outside the container on its GPU is another job's",
              len(got) == 1 and got[0].startswith(f"pid {os.getpid()} (44000 MiB)"), str(got))
        LD._run = lambda *a, **k: SimpleNamespace(returncode=0, stdout=f"{ours}|GPU-A\n")
        check("...one inside it, by its cgroup, is the sandbox's own", LD.LocalSandbox("x").foreign_gpu_use() == [])
        LD._run = lambda *a, **k: SimpleNamespace(returncode=0, stdout="nothere|GPU-C\n")
        check("...and a process on another GPU is no concern of this sandbox's", LD.LocalSandbox("x").foreign_gpu_use() == [])
        LD._run = lambda *a, **k: SimpleNamespace(returncode=0, stdout="nothere|GPU-A\n")
        subprocess.run = fake_smi(2 ** 22 + 7)   # above the default pid_max: no such process
        check("...nor one that exited after nvidia-smi listed it (the sandbox's own server stopping, most often)",
              LD.LocalSandbox("x").foreign_gpu_use() == [])
    finally:
        LD._run, subprocess.run = saved_run, saved_sub


def put(sb, files):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for remote, data in files.items():
            info = tarfile.TarInfo(remote.lstrip("/"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return sb.exec("tar xzf - -C / --no-same-owner", stdin=buf.getvalue(), timeout=120)


def live():
    be = B.get_backend("local")
    spec = B.ImageSpec("ubuntu:24.04").run("mkdir -p /workspace && echo built > /etc/serving-env-built")
    trap = "trap 'echo flushed > $CKPT/$RUN_ID/flushed; exit 0' TERM; while :; do sleep 1 & wait $!; done"
    run_id = "selftest-local"
    sb = be.create(spec.to_data(), resources=B.Resources(gpu_type="", cpu=1, memory_mb=1024), timeout_s=600,
                   entrypoint=trap, env={"PLAIN": "configured"}, secrets={"SECRET_TOKEN": "s3cr3t"}, run_id=run_id)
    try:
        check("a CPU container starts and is alive", sb.alive())
        r = sb.exec("cat /etc/serving-env-built; echo $PLAIN $SECRET_TOKEN $CKPT $RUN_ID")
        check("the image was built from the description", r.text.startswith("built"), r.text)
        check("env, secrets, CKPT and RUN_ID reach the container", "configured s3cr3t /checkpoint selftest-local" in r.text,
              r.text)
        r = sb.exec("ls -A /checkpoint; touch /checkpoint/$RUN_ID/probe && echo writable")
        check("only the run's own checkpoint directory is mounted", r.text.split() == ["selftest-local", "writable"], r.text)
        (L._state_dir() / "checkpoints" / run_id / "probe").unlink(missing_ok=True)
        ps = L._run(["inspect", "-f", "{{json .Config.Cmd}}", sb.id], text=True).stdout
        check("the secret is not on the container's command line", "s3cr3t" not in ps)
        leftovers = list(L._state_dir().glob("env-*"))
        check("the env-file holding secrets is deleted once the container starts", not leftovers, str(leftovers))
        check("upload through stdin (tar) works", put(sb, {"/workspace/x.txt": b"hello"}).returncode == 0
              and sb.exec("cat /workspace/x.txt").text == "hello")
        r = sb.exec("printf 'a\\nb\\n'", stream=lambda line: seen.append(line)) if (seen := []) is not None else None
        check("streamed exec delivers lines and the full output", seen == ["a\n", "b\n"] and r.text == "a\nb\n", str(seen))
        r = sb.exec("sleep 30", timeout=2)
        check("an exec timeout returns 124-ish and kills the command inside", r.returncode != 0
              and "sleep 30" not in sb.exec("ps -eo args").text)
        check("a failing command is a result, not a lost sandbox", sb.exec("exit 7").returncode == 7)
        r = sb.exec("ulimit -c; ulimit -Hc; grep 'core file size' /proc/1/limits | awk '{print $5, $6}'")
        check("no core dumps: soft and hard limits are 0 in exec and for the container",
              r.text.split() == ["0", "0", "0", "0"], r.text)
        r = sb.exec("cd /tmp && bash -c 'kill -SEGV $$'; ls /tmp | grep -c '^core' || true")
        check("a crashing process leaves no core file", r.text.strip().splitlines()[-1] == "0", r.text)
        ref = sb.snapshot()
        check("snapshot returns an image reference", ref.startswith("serving-env/snapshot:"), ref)
        again = be.attach(sb.id)
        check("attach finds the live container by id", again is not None and again.exec("cat /workspace/x.txt").text == "hello")
        sb2 = be.create(ref, resources=B.Resources(gpu_type="", cpu=1, memory_mb=1024), timeout_s=120,
                        entrypoint="sleep infinity", run_id=run_id + "-restored")
        check("a sandbox started from the snapshot has the old files", sb2.exec("cat /workspace/x.txt").text == "hello")
        sb2.terminate()
        L._run(["stop", "-t", "10", sb.id])
        flushed = (L._state_dir() / "checkpoints" / run_id / "flushed").exists()
        check("docker stop delivers SIGTERM to the main process (the preemption flush runs)", flushed)
        try:
            sb.exec("true")
            check("exec on a stopped container raises SandboxGone", False)
        except B.SandboxGone:
            check("exec on a stopped container raises SandboxGone", True)
        check("attach returns None for a stopped container", be.attach(sb.id) is None)
    finally:
        sb.terminate()
        L._run(["rmi", "-f", *[t for t in L._run(["images", "--filter", "label=serving-env.snapshot-of=selftest-local",
                                                   "--format", "{{.Repository}}:{{.Tag}}"], text=True).stdout.split()]])
        (L._state_dir() / "checkpoints" / run_id / "flushed").unlink(missing_ok=True)

    # --- GPU passthrough, if this host has a free GPU. Matching is the point: ask for exactly what is here.
    free = [g for g in L.local_gpus() if not g["busy"] and g["memory_used_mib"] < L.FREE_MEMORY_MIB
            and g["uuid"] not in L.claimed_gpus()]
    if not free:
        print("skip: no free GPU on this host")
        return
    want = free[0]["name"].replace("NVIDIA ", "")
    sb = be.create(spec.to_data(), resources=B.Resources(gpu_type=want, gpus=1, cpu=1, memory_mb=1024),
                   timeout_s=300, entrypoint="sleep infinity", run_id="selftest-gpu")
    try:
        got = sb.exec("nvidia-smi -L").text
        check(f"a matching GPU is passed through by UUID ({want})", sb.meta["gpus"][0]["uuid"] in got, got)
        check("the claim is visible to the next launch", sb.meta["gpus"][0]["uuid"] in L.claimed_gpus())
    finally:
        sb.terminate()
    other = "L4" if "L4" not in want else "H100"
    try:
        be.create(spec.to_data(), resources=B.Resources(gpu_type=other), timeout_s=60, entrypoint="true")
        check(f"a task on {other} is refused on a host without one", False)
    except RuntimeError as e:
        check(f"a task on {other} is refused on a host without one", "not comparable" in str(e), str(e)[:200])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    offline()
    if a.live:
        live()
    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)}")
        for f in FAILED:
            print(f"  {f}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
