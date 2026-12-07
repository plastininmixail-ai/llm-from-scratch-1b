#!/usr/bin/env python3
"""Сравнение: запуск из wsl.exe -u sandbox vs из su sandbox."""
import os
import resource
import subprocess
import sys

print("=== кто я ===")
print("  uid=", os.getuid(), "pid=", os.getpid())
print("  процессов с моим uid:",
      len([p for p in os.listdir("/proc") if p.isdigit()]))
print()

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
        "--proc", "/proc", "--dev", "/dev",
        "--size", str(64 * 1024 * 1024),
        "--tmpfs", "/tmp", "--chmod", "1777", "/tmp",
        "--ro-bind", "/opt/osa_sandbox/runner.py", "/runner.py",
        "--", "/bin/echo", "OK"]


def limits():
    def _set():
        resource.setrlimit(resource.RLIMIT_AS,
                           (512 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
        resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
        resource.setrlimit(resource.RLIMIT_FSIZE,
                           (16 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        os.setsid()
    return _set


print("=== A) subprocess.run(BASE) БЕЗ preexec ===")
p = subprocess.run(BASE, capture_output=True, timeout=30)
print(f"  rc={p.returncode} {p.stderr.decode()[:140].strip()}")

print()
print("=== B) subprocess.run(BASE) С preexec (как в sandboxd) ===")
p = subprocess.run(BASE, capture_output=True, timeout=30,
                   preexec_fn=limits(), cwd="/",
                   env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
print(f"  rc={p.returncode} {p.stderr.decode()[:140].strip()}")

print()
print("=== C) только NPROC=32 ===")
def only_nproc():
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
p = subprocess.run(BASE, capture_output=True, timeout=30,
                   preexec_fn=only_nproc)
print(f"  rc={p.returncode} {p.stderr.decode()[:140].strip()}")

print()
print("=== D) только AS=512M ===")
def only_as():
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)
p = subprocess.run(BASE, capture_output=True, timeout=30, preexec_fn=only_as)
print(f"  rc={p.returncode} {p.stderr.decode()[:140].strip()}")

print()
print("=== E) RLIMIT_NPROC текущий ===")
print("  soft/hard =", resource.getrlimit(resource.RLIMIT_NPROC))
print("=== F) процессов всего в системе ===")
print("  ", len([p for p in os.listdir("/proc") if p.isdigit()]))
