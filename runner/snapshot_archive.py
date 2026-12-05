#!/usr/bin/env python3
"""A paused run's snapshot, kept on /home where an image prune cannot reach it.

The runner's snapshot is a `docker commit` of the sandbox: an image in this host's Docker store, which anyone with
Docker access can prune. Saving the run's own layers on disk outside the Docker store keeps a paused run recoverable
even if the host's Docker images are pruned.

Nearly all of a snapshot is its task image (about 43 GB, rebuilt from the task's description when it is gone); the
run's own part is the layers its commits added (tens of MB to a few GB). `save` writes those layers to
ARCHIVE_ROOT/<run_id>/<image>/layer-NN.tar.gz, bottom first, with the image's config (its secret-looking environment
variables, the sandbox's AGENT_API_KEY among them, left out: a resumed sandbox is given fresh ones) and meta.json (the
base task image and the layer lists). It does not use `docker save`, which stages the entire base+delta image on Docker's disk first: a short-lived container reads the layers' overlay2 directories,
read-only, and writes them as tar files in the image-layer format (overlayfs whiteouts become .wh. entries).
`restore` brings the image back under its tag: the layers applied file by file (deletions, replaced directories,
owners) onto the base task image when it is still on the host, else onto the task image as built now, and committed
with the snapshot's environment.

A run paused without a snapshot (no room on Docker's disk to commit) keeps its stopped container instead, which holds
that disk just the same. `save-kept` archives the container's writable layer in the same format, as the run's snapshot
under a new tag, and with --remove records that tag in run.json and removes the container: resume then restores the
image from the archive and starts the run from it on any free GPU.

    snapshot_archive.py save RUN_DIR [--wait]      archive the snapshot run.json names (once per image)
    snapshot_archive.py save-kept RUN_DIR [--remove]
    snapshot_archive.py restore RUN_DIR [--base IMAGE]
    snapshot_archive.py list
"""
import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVE_ROOT = Path(os.environ.get("SSD_SNAPSHOT_ARCHIVE") or REPO.parent / "snapshots")
HEADROOM_B = int(float(os.environ.get("SSD_SNAPSHOT_ARCHIVE_HEADROOM_GB", "15")) * 1e9)   # /home keeps this free
LABEL = "serving-env"
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSW|AUTH|CREDENTIAL|COOKIE", re.I)

# Runs in a container from the snapshot itself (it has python3), with the layers' overlay2 directories mounted read-only
# at /layers/NN and the archive directory at /out. Reading overlayfs's opaque-directory mark (a trusted.* xattr) needs
# CAP_SYS_ADMIN; the container has no network, and every mount but /out is read-only.
EXPORT = r'''
import os, stat, sys, tarfile
uid, gid = int(os.environ["OUT_UID"]), int(os.environ["OUT_GID"])
def opaque(p):
    for name in ("trusted.overlay.opaque", "user.overlay.opaque"):
        try:
            if os.getxattr(p, name, follow_symlinks=False) == b"y":
                return True
        except OSError:
            pass
    return False
def marker(name):
    t = tarfile.TarInfo(name); t.size = 0; t.mode = 0o600; t.mtime = 0
    return t
for nn in sorted(os.listdir("/layers")):
    root = "/layers/" + nn
    out = f"/out/layer-{nn}.tar.gz"
    with tarfile.open(out + ".part", "w:gz", compresslevel=3, format=tarfile.PAX_FORMAT) as t:
        for d, dirs, files in os.walk(root):
            dirs.sort(); files.sort()
            rel = os.path.relpath(d, root)
            if rel != ".":
                t.add(d, rel, recursive=False)
                if opaque(d):
                    t.addfile(marker(rel + "/.wh..wh..opq"))
            for name in dirs[:]:
                p = os.path.join(d, name)
                if os.path.islink(p):
                    dirs.remove(name)
                    t.add(p, os.path.normpath(os.path.join(rel, name)), recursive=False)
            for name in files:
                p = os.path.join(d, name)
                arc = os.path.normpath(os.path.join(rel, name))
                st = os.lstat(p)
                if stat.S_ISCHR(st.st_mode) and st.st_rdev == 0:          # overlayfs's deletion of a lower file
                    t.addfile(marker(os.path.join(os.path.dirname(arc), ".wh." + name)))
                elif stat.S_ISSOCK(st.st_mode):
                    continue
                else:
                    t.add(p, arc, recursive=False)
    os.replace(out + ".part", out)
    os.chown(out, uid, gid); os.chmod(out, 0o600)
    print(nn, os.path.getsize(out), flush=True)
'''

APPLY = r'''
import os, shutil, sys, tarfile
t = tarfile.open(sys.argv[1])
members = t.getmembers()
def gone(p):
    if os.path.isdir(p) and not os.path.islink(p):
        shutil.rmtree(p)
    elif os.path.lexists(p):
        os.remove(p)
for m in members:                                   # the layer's deletions first, as overlayfs applies them
    d, b = os.path.split(m.name)
    if b == ".wh..wh..opq":
        root = "/" + d
        if os.path.isdir(root) and not os.path.islink(root):
            for x in os.listdir(root):
                gone(os.path.join(root, x))
    elif b.startswith(".wh."):
        gone("/" + os.path.join(d, b[4:]))
# Docker writes these into every container and bind-mounts them over a running one: they are never the run's own.
DOCKER_OWN = {"etc/hostname", "etc/hosts", "etc/resolv.conf", ".dockerenv"}
keep = [m for m in members if not os.path.basename(m.name).startswith(".wh.") and m.name.lstrip("./") not in DOCKER_OWN]
for m in keep:                                      # a path that changes kind (a file where a directory was)
    p = "/" + m.name
    if os.path.lexists(p) and not (m.isdir() and os.path.isdir(p) and not os.path.islink(p)):
        gone(p)
try:
    t.extractall("/", members=keep, numeric_owner=True, filter="fully_trusted")
except TypeError:
    t.extractall("/", members=keep, numeric_owner=True)
print(len(keep), "entries")
'''


def cli():
    return os.environ.get("SERVING_ENV_CONTAINER_CLI", "docker")


def docker(*args, **kw):
    return subprocess.run([cli(), *args], capture_output=True, text=True, **kw)


def inspect(image, fmt):
    r = docker("image", "inspect", "-f", fmt, image)
    return r.stdout.strip() if r.returncode == 0 else None


def layers(image):
    out = inspect(image, "{{json .RootFS.Layers}}")
    return json.loads(out) if out else None


def short(image_id):
    return image_id.split(":")[-1][:16]


def run_dir_record(run_dir):
    return json.loads((Path(run_dir) / "run.json").read_text())


def find_base(image, all_layers, dest):
    """(tag or id, image id, layers) of the task image under the snapshot: the first ancestor without the snapshot label,
    else a local serving-env/task image whose layers start the snapshot's, else an earlier archive's base for this run."""
    cur = inspect(image, "{{.Parent}}")
    while cur:
        if not (inspect(cur, "{{index .Config.Labels \"" + LABEL + ".snapshot-of\"}}") or "").replace("<no value>", ""):
            ls = layers(cur)
            if ls and all_layers[:len(ls)] == ls:
                return cur, cur, ls
            break
        cur = inspect(cur, "{{.Parent}}")
    best = None
    r = docker("images", "--no-trunc", "--format", "{{.Repository}}:{{.Tag}} {{.ID}}", f"{LABEL}/task")
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2 or "<none>" in parts[0]:
            continue
        ls = layers(parts[1])
        if ls and len(ls) < len(all_layers) and all_layers[:len(ls)] == ls and (not best or len(ls) > len(best[2])):
            best = (parts[0], parts[1], ls)
    if best:
        return best
    for meta in sorted(dest.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            b = json.loads(meta.read_text())["base"]
        except (OSError, ValueError, KeyError):
            continue
        if all_layers[:len(b["layers"])] == b["layers"]:
            return b.get("tag") or b.get("id"), b.get("id"), b["layers"]
    return None


def scrub(config):
    """The image's Config without secret-looking environment variables: (config, names dropped)."""
    env = config.get("Env") or []
    dropped = sorted({e.split("=", 1)[0] for e in env if SECRET.search(e.split("=", 1)[0])})
    return {**config, "Env": [e for e in env if e.split("=", 1)[0] not in dropped]}, dropped


def save(run_dir, wait=False):
    rec = run_dir_record(run_dir)
    image, run_id = rec.get("snapshot_image_id"), rec["run_id"]
    if not image:
        return "no snapshot to archive"
    image_id = inspect(image, "{{.Id}}")
    all_layers = layers(image)
    if not image_id or not all_layers:
        return f"{image} is not on this host"
    dest = ARCHIVE_ROOT / run_id
    dest.mkdir(parents=True, exist_ok=True)
    os.chmod(ARCHIVE_ROOT, 0o700)
    stem = short(image_id)
    meta_path, layer_dir = dest / f"{stem}.json", dest / stem
    lock = open(dest / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
    except BlockingIOError:
        return f"{run_id}: an archive is being written"
    if meta_path.exists() and (layer_dir / "config.json").exists():
        return f"{run_id}: {image} is archived already ({layer_dir})"
    base = find_base(image, all_layers, dest)
    if not base:
        return f"{run_id}: refused: no task image under {image} found on this host, so its own layers cannot be told apart"
    base_tag, base_id, base_layers = base
    own = all_layers[len(base_layers):]
    graph = json.loads(inspect(image, "{{json .GraphDriver}}") or "{}")
    data = graph.get("Data") or {}
    dirs = [data.get("UpperDir")] + [x for x in (data.get("LowerDir") or "").split(":") if x]
    if graph.get("Name") != "overlay2" or len(dirs) != len(all_layers) or not all(dirs):
        return (f"{run_id}: refused: {image}'s layers are not overlay2 directories, one a layer "
                f"({graph.get('Name')}, {len(dirs)} for {len(all_layers)})")
    own_dirs = list(reversed(dirs[:len(own)]))         # bottom first, the order they apply in
    size = int(inspect(image, "{{.Size}}") or 0) - int(inspect(base_id, "{{.Size}}") or 0) if base_id else 0
    free = shutil.disk_usage(ARCHIVE_ROOT).free
    if free - max(size, 0) < HEADROOM_B:
        return (f"{run_id}: refused: the run's layers are about {size / 1e9:.1f} GB and {ARCHIVE_ROOT} has {free / 1e9:.1f} GB "
                f"free (keeps {HEADROOM_B / 1e9:.0f} GB); the snapshot stays only in Docker as {image}")
    part = dest / f".{stem}.part"
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir()
    mounts = []
    for i, d in enumerate(own_dirs):
        mounts += ["-v", f"{d}:/layers/{i:02d}:ro"]
    r = subprocess.run([cli(), "run", "--rm", "-i", "--network", "none", "--cap-add", "SYS_ADMIN", "--entrypoint", "python3",
                        "-e", f"OUT_UID={os.getuid()}", "-e", f"OUT_GID={os.getgid()}", *mounts, "-v", f"{part}:/out", image, "-"],
                       input=EXPORT, capture_output=True, text=True, timeout=7200)
    files = sorted(part.glob("layer-*.tar.gz"))
    if r.returncode != 0 or len(files) != len(own):
        shutil.rmtree(part, ignore_errors=True)
        return f"{run_id}: not archived: {(r.stderr or r.stdout).strip()[-400:]}"
    written = sum(f.stat().st_size for f in files)
    config, dropped = scrub(json.loads(inspect(image, "{{json .Config}}") or "{}"))
    (part / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    shutil.rmtree(layer_dir, ignore_errors=True)
    os.replace(part, layer_dir)
    os.chmod(layer_dir, 0o700)
    meta = {"run_id": run_id, "image": image, "image_id": image_id, "at": time.time(), "bytes": written,
            "base": {"tag": base_tag, "id": base_id, "layers": base_layers}, "own_layers": own, "env_dropped": dropped,
            "note": "the run's own layers, bottom first; restore: runner/snapshot_archive.py restore runs/<run_id>"}
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    os.chmod(meta_path, 0o600)
    for old in dest.glob("*.json"):                   # the newest snapshot is all resume reads
        if old != meta_path:
            shutil.rmtree(old.with_suffix(""), ignore_errors=True)
            old.unlink(missing_ok=True)
    return (f"{run_id}: archived {image} ({len(own)} layers of its own, {written / 1e9:.2f} GB compressed) to {layer_dir}"
            + (f"; left out of its config: {', '.join(dropped)}" if dropped else ""))


def snapshot_tag(run_id):
    """A new snapshot tag for the run, named as backends/local_docker.py names its commits (_snapshot_names)."""
    run = re.sub(r"[^a-z0-9_.-]", "-", str(run_id).lower())
    stem = run if len(run) <= 60 else f"{run[:51]}-{hashlib.sha1(run.encode()).hexdigest()[:8]}"
    return f"{LABEL}/snapshot:{stem}-{int(time.time())}"


def save_kept(run_dir, remove=False):
    """Archive a paused run's stopped container (its writable layer, on its own image) as the run's snapshot; with
    `remove`, record the snapshot in run.json and remove the container. Returns what happened."""
    run_dir = Path(run_dir)
    rec = run_dir_record(run_dir)
    run_id, cid = rec["run_id"], rec.get("sandbox_id") or ""
    if rec.get("phase") != "paused" or not rec.get("sandbox_kept_stopped"):
        return f"{run_id}: not archived: only a paused run that kept its stopped container ({rec.get('phase')})"
    r = docker("container", "inspect", cid)
    if r.returncode != 0:
        return f"{run_id}: not archived: its container {cid[:12]} is not on this host"
    c = json.loads(r.stdout)[0]
    if c["State"]["Status"] not in ("exited", "created") or (c["Config"].get("Labels") or {}).get(f"{LABEL}.run") != run_id:
        return f"{run_id}: not archived: container {cid[:12]} is {c['State']['Status']}, labelled for another run, or not ours"
    graph = c.get("GraphDriver") or {}
    upper = (graph.get("Data") or {}).get("UpperDir")
    if graph.get("Name") != "overlay2" or not upper:
        return f"{run_id}: not archived: the container's layer is not an overlay2 directory ({graph.get('Name')})"
    base_id = c["Image"]
    base_layers = layers(base_id)
    if not base_layers:
        return f"{run_id}: not archived: its image {base_id[:19]} is gone from this host"
    tags = json.loads(inspect(base_id, "{{json .RepoTags}}") or "[]")
    size = int(docker("container", "inspect", "--size", "-f", "{{.SizeRw}}", cid, timeout=900).stdout.strip() or 0)
    dest = ARCHIVE_ROOT / run_id
    dest.mkdir(parents=True, exist_ok=True)
    os.chmod(ARCHIVE_ROOT, 0o700)
    free = shutil.disk_usage(ARCHIVE_ROOT).free
    if free - size < HEADROOM_B:
        return (f"{run_id}: not archived: the container's layer is {size / 1e9:.1f} GB and {ARCHIVE_ROOT} has {free / 1e9:.1f} GB "
                f"free (keeps {HEADROOM_B / 1e9:.0f} GB)")
    lock = open(dest / ".lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return f"{run_id}: an archive is being written"
    stem = f"kept-{cid[:12]}"
    meta_path, layer_dir, part = dest / f"{stem}.json", dest / stem, dest / f".{stem}.part"
    done = (layer_dir / "config.json").exists() and (layer_dir / "layer-00.tar.gz").exists()
    if not meta_path.exists() and done:
        # written before, but not recorded (an archive moved into place, then its size read from the old path): read back
        t = subprocess.run(["gzip", "-t", str(layer_dir / "layer-00.tar.gz")], capture_output=True, text=True, timeout=7200)
        done = t.returncode == 0
    if not done:
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir()
        r = subprocess.run([cli(), "run", "--rm", "-i", "--network", "none", "--cap-add", "SYS_ADMIN", "--entrypoint", "python3",
                            "-e", f"OUT_UID={os.getuid()}", "-e", f"OUT_GID={os.getgid()}", "-v", f"{upper}:/layers/00:ro",
                            "-v", f"{part}:/out", base_id, "-"], input=EXPORT, capture_output=True, text=True, timeout=14400)
        files = sorted(part.glob("layer-*.tar.gz"))
        if r.returncode != 0 or len(files) != 1:
            shutil.rmtree(part, ignore_errors=True)
            return f"{run_id}: not archived: {(r.stderr or r.stdout).strip()[-400:]}"
        t = subprocess.run(["gzip", "-t", str(files[0])], capture_output=True, text=True, timeout=7200)
        if t.returncode != 0:
            shutil.rmtree(part, ignore_errors=True)
            return f"{run_id}: not archived: the layer's archive does not read back ({t.stderr.strip()[-200:]})"
        config, _ = scrub(c.get("Config") or {})
        (part / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        shutil.rmtree(layer_dir, ignore_errors=True)
        os.replace(part, layer_dir)
        os.chmod(layer_dir, 0o700)
    if not meta_path.exists():
        _, dropped = scrub(c.get("Config") or {})
        meta = {"run_id": run_id, "image": snapshot_tag(run_id), "image_id": None, "at": time.time(),
                "bytes": (layer_dir / "layer-00.tar.gz").stat().st_size, "layer_bytes": size, "container": cid,
                "stopped_at": c["State"].get("FinishedAt") or "",
                "base": {"tag": tags[0] if tags else base_id, "id": base_id, "layers": base_layers},
                "own_layers": [f"container {cid[:12]}"], "env_dropped": dropped,
                "note": "a paused run's stopped container, its writable layer on its image; restore: runner/snapshot_archive.py "
                        "restore runs/<run_id> (resume does it when the image is gone)"}
        meta_path.write_text(json.dumps(meta, indent=1) + "\n")
        os.chmod(meta_path, 0o600)
    meta = json.loads(meta_path.read_text())
    said = (f"{run_id}: archived its stopped container {cid[:12]} ({size / 1e9:.1f} GB layer, {meta['bytes'] / 1e9:.2f} GB "
            f"compressed) to {layer_dir} as {meta['image']}")
    if not remove:
        return said
    # The snapshot is the container as the pause left it: the agent had stopped, the pause's sync was done, and so
    # every command of the transcript is in it (snapshot_transcript_bytes, from the pause, stays).
    rec = run_dir_record(run_dir)
    if rec.get("sandbox_id") != cid or rec.get("phase") != "paused":
        return said + "; run.json changed meanwhile: the container is kept"
    rec.update(snapshot_image_id=meta["image"], snapshot_at=meta["at"], sandbox_kept_stopped=False,
               kept_container_archived={"container": cid, "archive": str(layer_dir), "at": meta["at"]})
    tmp = run_dir / "run.json.new"
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    os.replace(tmp, run_dir / "run.json")
    r = docker("rm", cid, timeout=900)
    return said + ("; recorded as the run's snapshot and the container removed" if r.returncode == 0
                   else f"; recorded as the run's snapshot, but the container could not be removed: {r.stderr.strip()[-200:]}")


def archived(run_id, image=None):
    """meta of the run's archive (of `image` when given), or None."""
    dest = ARCHIVE_ROOT / run_id
    for meta_path in sorted(dest.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if dest.is_dir() else []:
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        layer_dir = meta_path.with_suffix("")
        if (layer_dir / "config.json").exists() and (image is None or meta.get("image") == image):
            return {**meta, "path": str(layer_dir)}
    return None


ROOM_B = 10 * 10 ** 9                 # Docker's disk keeps this much free beyond a restore's own need


def restore(run_id, image, base=None, log=print):
    """Bring `image` back from the run's archive: on its base task image when that is still here, else on `base` (the
    task image as built now). Returns the image tag, or None with the reason logged."""
    restore.no_room = False
    if inspect(image, "{{.Id}}"):
        return image
    meta = archived(run_id, image)
    if not meta:
        log(f"no archive of {image} under {ARCHIVE_ROOT / run_id}")
        return None
    original = meta["base"].get("id")
    if original and (layers(original) or []) == meta["base"]["layers"]:
        base = original
    if not base:
        log(f"the task image {meta['base'].get('tag')} under {image} is gone; restore needs the task image as built now (--base)")
        return None
    need = 2 * int(meta.get("layer_bytes") or 3 * meta.get("bytes", 0)) + ROOM_B
    root = docker("info", "-f", "{{.DockerRootDir}}").stdout.strip() or "/var/lib/docker"
    with_room = shutil.disk_usage(root).free
    if with_room < need:
        log(f"not restoring {image} now: it needs about {need / 1e9:.0f} GB on Docker's disk (the layer unpacked, then "
            f"committed) and {with_room / 1e9:.0f} GB is free; the archive stays in {meta['path']}")
        restore.no_room = True
        return None
    name = f"{LABEL}-restore-{re.sub(r'[^a-zA-Z0-9_.-]', '-', run_id)[:50]}-{os.getpid()}"
    r = docker("create", "--name", name, "--network", "none", "--entrypoint", "sleep", base, "infinity")
    if r.returncode != 0:
        log(f"could not create a container from {base}: {r.stderr.strip()[-300:]}")
        return None
    try:
        docker("start", name, timeout=300)
        layer_files = sorted(Path(meta["path"]).glob("layer-*.tar.gz"))
        if len(layer_files) != len(meta["own_layers"]):
            raise RuntimeError(f"{len(layer_files)} layer files for {len(meta['own_layers'])} layers")
        for f in layer_files:
            for step in (["cp", str(f), f"{name}:/tmp/.snapshot-layer.tar.gz"],
                         ["exec", "-i", name, "sh", "-c", "python3 - /tmp/.snapshot-layer.tar.gz && rm -f /tmp/.snapshot-layer.tar.gz"]):
                r = subprocess.run([cli(), *step], input=APPLY if step[0] == "exec" else None, capture_output=True, text=True,
                                   timeout=3600)
                if r.returncode != 0:
                    raise RuntimeError(f"{step[0]} of {f.name} failed: {(r.stderr or r.stdout).strip()[-300:]}")
        docker("stop", "-t", "5", name, timeout=120)
        changes = ["-c", f"LABEL {LABEL}.snapshot-of={run_id}"]
        config = json.loads((Path(meta["path"]) / "config.json").read_text())
        for e in config.get("Env") or []:                   # the snapshot's environment (its secrets were never kept)
            k, _, v = e.partition("=")
            changes += ["-c", f"ENV {k}={json.dumps(v)}"]
        r = docker("commit", *changes, name, image, timeout=3600)
        if r.returncode != 0:
            raise RuntimeError(f"commit failed: {r.stderr.strip()[-300:]}")
        log(f"rebuilt {image} on {base[:40]} from the {len(layer_files)} archived layers in {meta['path']}")
        return image
    except (RuntimeError, OSError, KeyError, ValueError, subprocess.SubprocessError) as e:
        log(f"could not rebuild {image} from {meta['path']}: {e}")
        return None
    finally:
        docker("rm", "-f", name, timeout=300)


def release(run_id):
    """A finished run needs no snapshot: its archive goes with its Docker snapshots."""
    dest = ARCHIVE_ROOT / run_id
    if dest.is_dir():
        shutil.rmtree(dest, ignore_errors=True)


def spawn_save(run_dir):
    """Archive in the background: the pause does not wait for it. Its output goes to the run's directory."""
    log = open(Path(run_dir) / "snapshot-archive.log", "a")
    return subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "save", str(run_dir), "--wait"],
                            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save")
    s.add_argument("run_dir")
    s.add_argument("--wait", action="store_true", help="wait for an archive of this run being written, then check again")
    k = sub.add_parser("save-kept")
    k.add_argument("run_dir")
    k.add_argument("--remove", action="store_true", help="record it as the run's snapshot and remove the container")
    r = sub.add_parser("restore")
    r.add_argument("run_dir")
    r.add_argument("--base", help="the task image to rebuild onto when the archived base is gone")
    sub.add_parser("list")
    a = ap.parse_args()
    if a.cmd == "save":
        try:
            said = save(a.run_dir, wait=a.wait)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            said = f"not archived: {type(e).__name__}: {e}"
        print(time.strftime("%F %T"), said, flush=True)
        return 0 if "archived" in said and "not archived" not in said else 1
    if a.cmd == "save-kept":
        try:
            said = save_kept(a.run_dir, remove=a.remove)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            said = f"not archived: {type(e).__name__}: {e}"
        print(time.strftime("%F %T"), said, flush=True)
        return 0 if "archived its" in said else 1
    if a.cmd == "restore":
        rec = run_dir_record(a.run_dir)
        return 0 if restore(rec["run_id"], rec.get("snapshot_image_id") or "", a.base) else 1
    for dest in sorted(ARCHIVE_ROOT.glob("*")) if ARCHIVE_ROOT.is_dir() else []:
        meta = archived(dest.name)
        if meta:
            print(f"{dest.name}  {meta['image']}  {meta['bytes'] / 1e9:.2f} GB  {time.strftime('%m-%d %H:%M', time.localtime(meta['at']))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
