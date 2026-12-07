#!/usr/bin/env python3
"""Найти, какой именно rlimit ломает создание namespace."""
import resource
import subprocess

BASE = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "LANG", "C.UTF-8",
        "--hostname", "osa-sandbox",
        "--uid", "1000", "--gid", "1000",
        "--ro-bind", "/usr", "/usr",
        "--dir", "/etc",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--ro-bind-try", "/etc/localtime", "/etc/localtime",
        "--ro-bind-try", "/etc/ssl/certs", "/etc/ssl/certs",
        "--ro-bind-try", "/etc/python3", "/etc/python3",
        "--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", str(64 * 1024 * 1024),
        "--tmpfs", "/tmp",
        "--chmod", "1777", "/tmp",
        "--ro-bind", "/opt/osa_sandbox/runner.py", "/runner.py",
        "--", "/bin/echo", "OK"]


def mk(setter):
    def _f():
        if setter:
            setter()
    return _f


def only(name, **kw):
    def _f():
        for k, v in kw.items():
            resource.setrlimit(getattr(resource, k), (v, v))
    return _f


TESTS = [
    ("без лимитов", None),
    ("AS=512M", only("as", RLIMIT_AS=512 * 1024 * 1024)),
    ("CPU=10", only("cpu", RLIMIT_CPU=10)),
    ("NPROC=32", only("nproc", RLIMIT_NPROC=32)),
    ("FSIZE=16M", only("fsize", RLIMIT_FSIZE=16 * 1024 * 1024)),
    ("CORE=0", only("core", RLIMIT_CORE=0)),
]

for name, setter in TESTS:
    p = subprocess.run(BASE, capture_output=True, timeout=30,
                        preexec_fn=mk(setter))
    status = "OK  " if p.returncode == 0 else "FAIL"
    print(f"  {status} {name:<18} {p.stderr.decode()[:110].strip()}")

# все вместе
def _all():
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024,) * 2)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

p = subprocess.run(BASE, capture_output=True, timeout=30, preexec_fn=mk(_all))
print(f"  {'OK  ' if p.returncode == 0 else 'FAIL'} ВСЕ ВМЕСТЕ       "
      f"{p.stderr.decode()[:110].strip()}")

print()
print("=== setsid в preexec ===")
def _setsid():
    import os
    os.setsid()
p = subprocess.run(BASE, capture_output=True, timeout=30, preexec_fn=mk(_setsid))
print(f"  {'OK  ' if p.returncode == 0 else 'FAIL'} setsid             "
      f"{p.stderr.decode()[:110].strip()}")
