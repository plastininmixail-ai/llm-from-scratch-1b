#!/usr/bin/env python3
"""Проверка cgroup v2: memory.max и pids.max из WSL (root)."""
import os
import resource
import subprocess
import sys

CG = "/sys/fs/cgroup/osa_sandbox_probe"

# создать cgroup
subprocess.run(["rmdir", CG], capture_output=True)
r = subprocess.run(["mkdir", "-p", CG], capture_output=True)
print("mkdir cgroup rc =", r.returncode, r.stderr.decode()[:120])

if r.returncode == 0:
    for f, val in (("memory.max", str(512 * 1024 * 1024)),
                   ("pids.max", "32"),
                   ("memory.swap.max", "0")):
        p = os.path.join(CG, f)
        try:
            with open(p, "w") as fh:
                fh.write(val)
            print(f"  записано {f} = {val}  -> OK")
        except Exception as e:
            print(f"  записано {f} = {val}  -> FAIL {type(e).__name__}: {e}")
    for f in ("memory.max", "pids.max", "memory.current", "pids.current",
              "memory.events"):
        p = os.path.join(CG, f)
        if os.path.exists(p):
            try:
                print(f"  {f} = {open(p).read().strip()[:120]}")
            except Exception as e:
                print(f"  {f} read err {e}")

print()
print("=== тест: процесс в cgroup, шрифт RAM 2 ГБ ===")
code = """
import resource, sys
try:
    b = bytearray(2 * 1024 * 1024 * 1024)
    print("ALLOCATED 2GB", len(b))
except MemoryError as e:
    print("MemoryError ->", e)
    sys.exit(3)
"""


def preexec():
    # присоединиться к cgroup, затем стать uid 1000
    with open(os.path.join(CG, "cgroup.procs"), "w") as f:
        f.write(str(os.getpid()))
    os.setgid(1000)
    os.setuid(1000)
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024,) * 2)


argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
        "--hostname", "osa-sandbox", "--uid", "1000", "--gid", "1000",
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
        "--dir", "/etc",
        "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
        "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
        "--ro-bind-try", "/etc/localtime", "/etc/localtime",
        "--ro-bind-try", "/etc/ssl/certs", "/etc/ssl/certs",
        "--ro-bind-try", "/etc/python3", "/etc/python3",
        "--ro-bind-try", "/etc/nsswitch.conf", "/etc/nsswitch.conf",
        "--proc", "/proc", "--dev", "/dev",
        "--size", str(64 * 1024 * 1024), "--tmpfs", "/tmp",
        "--chmod", "1777", "/tmp",
        "--", "/usr/bin/python3", "-I", "-c", code]

p = subprocess.run(argv, capture_output=True, timeout=60, preexec_fn=preexec)
print(f"  rc={p.returncode}")
print("  out:", p.stdout.decode().strip()[:300])
if p.stderr.strip():
    print("  err:", p.stderr.decode().strip()[:200])

print()
print("=== состояние cgroup после ===")
for f in ("memory.current", "memory.max", "pids.current", "pids.max",
          "memory.events"):
    p_ = os.path.join(CG, f)
    if os.path.exists(p_):
        try:
            print(f"  {f} = {open(p_).read().strip()[:200]}")
        except Exception:
            pass

subprocess.run(["rmdir", CG], capture_output=True)
