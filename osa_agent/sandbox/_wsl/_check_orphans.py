"""Проверка: не остаются ли процессы-сироты после таймаута."""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from osa_agent.sandbox.wsl_sandbox import run_python

EXE = r"C:\Windows\System32\wsl.exe"
ENV = {"PATH": r"C:\Windows\System32", "SystemRoot": r"C:\Windows",
       "LANG": "C.UTF-8"}


def ps_in_wsl():
    p = subprocess.run([EXE, "-d", "Debian", "--", "bash", "-c",
                        "ps -eo pid,ppid,stat,cmd --no-headers | grep -v grep "
                        "| head -40"],
                       capture_output=True, timeout=60, env=ENV)
    return p.stdout.decode("utf-8", "replace").replace("\x00", "")


print("=== процессы в WSL ДО ===")
print(ps_in_wsl() or "(пусто)")

print("=== запускаем fork-бомбу с таймаутом ===")
t0 = time.time()
r = run_python(
    "import os, time\n"
    "n=0\n"
    "try:\n"
    "    for i in range(60):\n"
    "        if os.fork()==0:\n"
    "            time.sleep(300)\n"
    "        n+=1\n"
    "except OSError as e:\n"
    "    print('STOPPED', n, e)\n"
    "time.sleep(300)\n")
print(f"  ok={r['ok']} exit={r['exit_code']} elapsed={r['elapsed']}s")
print(f"  stdout={ (r['stdout'] or '')[:200]!r}")

time.sleep(3)
print()
print("=== процессы в WSL ПОСЛЕ ===")
after = ps_in_wsl()
print(after or "(пусто)")

leftover = [l for l in after.splitlines()
            if "sleep 300" in l or "osa_work" in l]
print()
print(f"=== остатки (sleep 300 / osa_work): {len(leftover)} ===")
for l in leftover[:10]:
    print("  ", l)
