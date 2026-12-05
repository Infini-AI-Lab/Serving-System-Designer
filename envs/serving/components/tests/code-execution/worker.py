"""Untrusted side of the executor. Receives code and inputs, never expected outputs.

The jail is established before candidate compilation; all output remains untrusted
JSON, compared by the parent, never unpickled. A failure to jail aborts execution.
"""
import contextlib
import ctypes
import errno
import importlib
import json
import os
import resource
import sys
import types

# Preload before chroot: the empty jail intentionally has no interpreter, library
# files or filesystem access. These cover HumanEval's standard-library solutions.
MODULES = ("array", "ast", "bisect", "cmath", "collections", "collections.abc", "copy",
           "dataclasses", "decimal", "enum", "fractions", "functools", "hashlib", "heapq",
           "itertools", "math", "numbers", "operator", "random", "re", "socket", "statistics",
           "string", "textwrap", "typing", "unicodedata")


def isolate(jail):
    for name in MODULES:
        importlib.import_module(name)
    libc = ctypes.CDLL(None, use_errno=True)
    seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)  # default: EPERM
    if not context:
        raise RuntimeError("seccomp_init failed")
    # No socket, process creation, exec, signals to other processes, ptrace, namespace,
    # privilege or resource-limit changes. Resolve names for the native architecture.
    allowed = ("read write readv writev close exit exit_group brk mmap munmap mprotect mremap madvise "
               "futex rseq set_robust_list rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack "
               "getpid getppid gettid getuid geteuid getgid getegid getgroups "
               "clock_gettime gettimeofday time nanosleep clock_nanosleep getrandom "
               "lseek fstat newfstatat stat lstat statx readlink readlinkat access faccessat faccessat2 "
               "getcwd open openat getdents64 ioctl fcntl dup dup2 dup3").split()
    try:
        for name in allowed:
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(context, 0x7fff0000, number, 0) != 0:
                raise RuntimeError(f"seccomp rule failed: {name}")
        os.chroot(jail)
        os.chdir("/")
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
        if libc.prctl(38, 1, 0, 0, 0) != 0:  # PR_SET_NO_NEW_PRIVS
            raise OSError(ctypes.get_errno(), "PR_SET_NO_NEW_PRIVS failed")
        if seccomp.seccomp_load(context) != 0:
            raise RuntimeError("seccomp_load failed")
    finally:
        seccomp.seccomp_release(context)


def encode(value):
    # Preserve tuple/list distinctions without pickle or arbitrary object reconstruction.
    # Hex avoids Python 3.11+'s decimal conversion limit for the benchmark's factorials.
    if type(value) is int and value.bit_length() > 4096:
        return {"type": "int", "hex": format(value, "x")}
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) in (list, tuple):
        return {"type": type(value).__name__, "items": [encode(v) for v in value]}
    if type(value) is dict:
        return {"type": "dict", "items": [[encode(k), encode(v)] for k, v in value.items()]}
    raise TypeError("unsupported return type")


def main():
    job = json.load(sys.stdin)
    memory = job["memory_mb"] * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (job["cpu_s"], job["cpu_s"]))
    resource.setrlimit(resource.RLIMIT_FSIZE, (job["output_bytes"], job["output_bytes"]))
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    output = sys.stdout
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        isolate(sys.argv[1])
        module = types.ModuleType("candidate")
        sys.modules["candidate"] = module
        scope = module.__dict__
        exec(compile(job["code"], "candidate.py", "exec"), scope)
        function = scope[job["entry_point"]]
        results = [encode(function(*args)) for args in job["inputs"]]
    json.dump(results, output, allow_nan=False)


if __name__ == "__main__":
    main()
