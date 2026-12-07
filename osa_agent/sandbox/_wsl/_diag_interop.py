#!/usr/bin/env python3
"""Проверка: работает ли мост Windows->WSL при [interop] enabled=false."""
import json
import subprocess
import sys

WSL = "wsl.exe"


def run(desc, args, timeout=90):
    p = subprocess.run([WSL, "-d", "Debian"] + args, capture_output=True,
                       timeout=timeout)
    out = p.stdout.decode("utf-8", "replace").replace("\x00", "")
    err = p.stderr.decode("utf-8", "replace").replace("\x00", "")
    print(f"  {desc}: rc={p.returncode}")
    if out.strip():
        print(f"    out: {out.strip()[:200]}")
    if err.strip():
        print(f"    err: {err.strip()[:200]}")
    return p.returncode, out


print("=== 1) БАЗА: wsl.exe -e из Windows (мост Windows->WSL) ===")
rc, out = run("echo via -e", ["-e", "/bin/echo", "BRIDGE_WORKS"])

print()
print("=== 2) interop из WSL -> Windows (cmd.exe) ===")
rc, out = run("cmd.exe", ["--", "cmd.exe", "/c", "echo INTEROP_WORKS"])

print()
print("=== 3) пишем /etc/wsl.conf с interop disabled ===")
CONF = """[interop]
enabled=false
appendWindowsPath=false

[automount]
enabled=false
root=/nonexistent
options=metadata
"""
subprocess.run([WSL, "-d", "Debian", "--", "bash", "-c",
                "cat > /etc/wsl.conf << 'OSAEOF'\n" + CONF + "OSAEOF\n"
                "cat /etc/wsl.conf"],
               capture_output=True, timeout=60)
rc, out = run("wsl.conf", ["--", "cat", "/etc/wsl.conf"])

print()
print("=== 4) shutdown + restart, проверяем мост и interop ===")
subprocess.run([WSL, "--shutdown"], capture_output=True, timeout=60)
import time
time.sleep(3)

rc, out = run("после shutdown: wsl -e (мост Windows->WSL)",
              ["-e", "/bin/echo", "BRIDGE_STILL_WORKS"])
rc, out = run("после shutdown: cmd.exe (interop из WSL)",
              ["--", "cmd.exe", "/c", "echo INTEROP_WORKS"])

print()
print("=== 5) /mnt после automount disabled ===")
rc, out = run("ls /mnt", ["--", "ls", "-la", "/mnt"])

print()
print("=== 6) direct /mnt/c доступ ===")
rc, out = run("ls /mnt/c", ["--", "ls", "/mnt/c"])

print()
print("=== 7) wslpath / доступ к файлам Windows ===")
rc, out = run("cat /mnt/c/Users/mixai/Desktop/llm-from-scratch/.env",
              ["--", "cat", "/mnt/c/Users/mixai/Desktop/llm-from-scratch/.env"])
