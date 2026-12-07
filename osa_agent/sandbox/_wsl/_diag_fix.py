#!/usr/bin/env python3
"""Проверка: NPRC-лимит внутри песочницы (через prlimit после namespace)."""
import os
import resource
import subprocess

BIND = ["--ro-bind", "/usr", "/usr",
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
        "--chmod", "1777", "/tmp"]

print("=== A) NPROC=32 ВНУТРИ (prlimit после namespace) ===")
argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
        "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
        "--hostname", "osa-sandbox", "--uid", "1000", "--gid", "1000"] + BIND + [
        "--", "/usr/bin/prlimit", "--nproc=32", "--as=536870912",
        "--cpu=10", "--fsize=16777216",
        "--", "/usr/bin/python3", "-c",
        "import resource,os;print('INSIDE ok nproc=',resource.getrlimit(resource.RLIMIT_NPROC),'as=',resource.getrlimit(resource.RLIMIT_AS))"]
p = subprocess.run(argv, capture_output=True, timeout=30)
print(f"  rc={p.returncode} out={p.stdout.decode().strip()[:150]}")
if p.stderr.strip():
    print(f"  err={p.stderr.decode().strip()[:150]}")

print()
print("=== B) fork-бомба под NPROC=32 внутри ===")
bomb = """
import os, sys
n = 0
try:
    for i in range(200):
        if os.fork() == 0:
            while True: os.sleep(3600)
        n += 1
except OSError as e:
    print("fork stopped after", n, "children:", e)
"""
argv2 = argv[:-3] + ["-c", bomb]
# подставим код
argv2 = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
         "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
         "--hostname", "osa-sandbox", "--uid", "1000", "--gid", "1000"] + BIND + [
         "--", "/usr/bin/prlimit", "--nproc=32", "--as=536870912",
         "--cpu=10", "--fsize=16777216",
         "--", "/usr/bin/python3", "-c", bomb]
p = subprocess.run(argv2, capture_output=True, timeout=40)
print(f"  rc={p.returncode} out={p.stdout.decode().strip()[:200]}")
if p.stderr.strip():
    print(f"  err={p.stderr.decode().strip()[:200]}")

print()
print("=== C) NPROC снаружи (для сравнения) ===")
def outer():
    resource.setrlimit(resource.RLIMIT_NPROC, (32, 32))
argv3 = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
         "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
         "--hostname", "osa-sandbox", "--uid", "1000", "--gid", "1000"] + BIND + [
         "--", "/bin/echo", "OK"]
p = subprocess.run(argv3, capture_output=True, timeout=30, preexec_fn=outer)
print(f"  rc={p.returncode} {p.stderr.decode().strip()[:130]}")

print()
print("=== D) interop: .exe из песочницы ===")
exe_test = """
import subprocess, os
for exe in ["cmd.exe", "powershell.exe", "/init", "C:\\\\Windows\\\\System32\\\\cmd.exe"]:
    try:
        p = subprocess.run([exe, "/c", "echo PWNED"], capture_output=True, timeout=15)
        print("  RAN", exe, "->", p.stdout[:80])
    except FileNotFoundError as e:
        print("  not found", exe, ":", e.strerror)
    except Exception as e:
        print("  blocked", exe, ":", type(e).__name__, e)
"""
argv4 = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
         "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
         "--hostname", "osa-sandbox", "--uid", "1000", "--gid", "1000"] + BIND + [
         "--", "/usr/bin/python3", "-I", "-c", exe_test]
p = subprocess.run(argv4, capture_output=True, timeout=60)
print(f"  rc={p.returncode}")
print(p.stdout.decode()[:900])
if p.stderr.strip():
    print("  err:", p.stderr.decode()[:300])

print()
print("=== E) видит ли песочница /mnt/c и проект ===")
fs_test = """
import os
for p in ["/mnt", "/mnt/c", "/mnt/c/Users", "/init", "/home", "/root",
          "/proc/1", "/proc/1/cmdline"]:
    print(f"  {p}: exists={os.path.exists(p)}")
try:
    print("  /mnt/c listing:", os.listdir("/mnt/c")[:5])
except Exception as e:
    print("  /mnt/c listing blocked:", type(e).__name__, e)
try:
    print("  /proc/1/cmdline:", open("/proc/1/cmdline","rb").read()[:60])
except Exception as e:
    print("  /proc/1/cmdline blocked:", type(e).__name__, e)
"""
argv5 = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
         "--clearenv", "--setenv", "PATH", "/usr/bin:/bin",
         "--hostname", "osa-sandbox", "--uid", "1000", "--gid", "1000"] + BIND + [
         "--", "/usr/bin/python3", "-I", "-c", fs_test]
p = subprocess.run(argv5, capture_output=True, timeout=30)
print(p.stdout.decode()[:1400])
