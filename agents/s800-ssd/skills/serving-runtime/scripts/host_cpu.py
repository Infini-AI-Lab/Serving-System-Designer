#!/usr/bin/env python3
"""host_cpu: what the container gives the serving processes, and what each of their threads used of it.

    host_cpu.py snap [--pattern REGEX] > before.json      a snapshot: cgroup CPU counters, every matching thread
    host_cpu.py diff before.json after.json [--top 15]     cores per thread, throttling, context switches
    host_cpu.py watch --seconds 60 [--pattern REGEX]       snap, wait, snap, diff

Reads /proc and the cgroup (v2) of this process; no GPU, no privileges. Take the two snapshots around a full traffic
window (or run `watch` beside it). The pattern matches a process's command line (default: sglang, which matches the
`sglang::scheduler` and `sglang::detokenizer` titles and the launch process that runs the frontend).

What to read: a thread at about 1.0 cores is running all the time (the scheduler thread also reads 1.0 when it polls
idle); `throttled` above zero means the cgroup quota stopped every thread of the container for that share of the
window; non-voluntary switches per second high on the scheduler thread mean another thread took its core; `cpus`
are the cores the process may run on (affinity), which is not the quota: the quota is cpu.max.
"""
import argparse
import json
import os
import re
import sys
import time

TCK = os.sysconf("SC_CLK_TCK")


def cgroup_dir():
    try:
        for line in open("/proc/self/cgroup"):
            if line.startswith("0::"):
                d = "/sys/fs/cgroup" + line.strip()[3:]
                if os.path.exists(os.path.join(d, "cpu.stat")):
                    return d
    except OSError:
        pass
    return "/sys/fs/cgroup"


def read_kv(path):
    out = {}
    try:
        for line in open(path):
            k, _, v = line.partition(" ")
            if v.strip().lstrip("-").isdigit():
                out[k] = int(v)
    except OSError:
        pass
    return out


def thread_stat(path):
    """(comm, utime+stime ticks, last cpu) from a /proc/.../stat file."""
    s = open(path).read()
    comm = s[s.index("(") + 1:s.rindex(")")]
    f = s[s.rindex(")") + 2:].split()
    return comm, int(f[11]) + int(f[12]), int(f[36])


def snap(pattern):
    cg = cgroup_dir()
    try:
        cpu_max = open(os.path.join(cg, "cpu.max")).read().strip()
    except OSError:
        cpu_max = "unreadable"
    procs = {}
    rx = re.compile(pattern)
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace").strip()
            if not cmd or not rx.search(cmd) or int(pid) == os.getpid():
                continue
            threads = {}
            for tid in os.listdir(f"/proc/{pid}/task"):
                comm, ticks, cpu = thread_stat(f"/proc/{pid}/task/{tid}/stat")
                st = read_kv_status(f"/proc/{pid}/task/{tid}/status")
                threads[tid] = {"comm": comm, "ticks": ticks, "cpu": cpu, **st}
            try:
                aff = sorted(os.sched_getaffinity(int(pid)))
            except OSError:
                aff = []
            procs[pid] = {"cmd": cmd[:90], "threads": threads, "affinity": aff}
        except (OSError, ValueError):
            continue
    return {"t": time.monotonic(), "cgroup": cg, "cpu_max": cpu_max, "cpu_stat": read_kv(os.path.join(cg, "cpu.stat")),
            "nproc": len(os.sched_getaffinity(0)), "procs": procs}


def read_kv_status(path):
    out = {}
    try:
        for line in open(path):
            if "ctxt_switches" in line:
                k, v = line.split(":")
                out[k.strip()] = int(v)
    except OSError:
        pass
    return out


def ranges(cpus):
    spans = []
    for c in cpus:
        if spans and c == spans[-1][1] + 1:
            spans[-1][1] = c
        else:
            spans.append([c, c])
    return ",".join(f"{x}-{y}" if x != y else f"{x}" for x, y in spans)


def diff(a, b, top):
    wall = b["t"] - a["t"]
    print(f"window {wall:.1f} s; affinity of this shell {b['nproc']} cpus; cpu.max {b['cpu_max']} "
          f"(quota/period; 'max' = no quota) in {b['cgroup']}")
    ca, cb = a["cpu_stat"], b["cpu_stat"]
    if "usage_usec" in cb:
        print(f"cgroup used {(cb['usage_usec'] - ca.get('usage_usec', 0)) / 1e6 / wall:.2f} cores", end="")
        if "throttled_usec" in cb:
            per = cb.get("nr_periods", 0) - ca.get("nr_periods", 0)
            thr = cb.get("nr_throttled", 0) - ca.get("nr_throttled", 0)
            print(f"; throttled {(cb['throttled_usec'] - ca.get('throttled_usec', 0)) / 1e6 / wall:.1%} of the window, "
                  f"in {thr} of {per} periods", end="")
        print()
    rows = []
    for pid, p in b["procs"].items():
        q = a["procs"].get(pid)
        if not q:
            continue
        tot = 0.0
        for tid, t in p["threads"].items():
            u = q["threads"].get(tid)
            if not u:
                continue
            cores = (t["ticks"] - u["ticks"]) / TCK / wall
            tot += cores
            nv = (t.get("nonvoluntary_ctxt_switches", 0) - u.get("nonvoluntary_ctxt_switches", 0)) / wall
            vo = (t.get("voluntary_ctxt_switches", 0) - u.get("voluntary_ctxt_switches", 0)) / wall
            rows.append((cores, pid, tid, t["comm"], nv, vo, t["cpu"]))
        print(f"pid {pid}: {tot:.2f} cores, {len(p['threads'])} threads, cpus {ranges(p['affinity'])}  {p['cmd']}")
    print(f"{'cores':>6s} {'pid':>8s} {'tid':>8s} {'thread':16s} {'invol/s':>8s} {'vol/s':>8s} {'last cpu':>8s}")
    for r in sorted(rows, reverse=True)[:top]:
        print(f"{r[0]:6.2f} {r[1]:>8s} {r[2]:>8s} {r[3]:16s} {r[4]:8.1f} {r[5]:8.1f} {r[6]:8d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("snap", "diff", "watch"))
    ap.add_argument("files", nargs="*")
    ap.add_argument("--pattern", default="sglang")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    if a.cmd == "snap":
        json.dump(snap(a.pattern), sys.stdout)
    elif a.cmd == "diff":
        if len(a.files) != 2:
            ap.error("diff needs two snapshot files")
        diff(*(json.load(open(f)) for f in a.files), a.top)
    else:
        s0 = snap(a.pattern)
        time.sleep(a.seconds)
        diff(s0, snap(a.pattern), a.top)


if __name__ == "__main__":
    main()
