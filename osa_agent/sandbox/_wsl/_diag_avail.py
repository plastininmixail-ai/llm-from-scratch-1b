"""Диагностика check_available: почему test -f возвращает False."""
import os
import subprocess

EXE = r"C:\Windows\System32\wsl.exe"
D = "/opt/osa_sandbox/sandboxd.py"

print("=== 1) без env (наследуемое) ===")
p = subprocess.run([EXE, "-d", "Debian", "--", "test", "-f", D],
                   capture_output=True, timeout=30)
print(f"  rc={p.returncode} err={p.stderr.decode()[:150]}")

print()
print("=== 2) с env как в check_available ===")
p = subprocess.run([EXE, "-d", "Debian", "--", "test", "-f", D],
                   capture_output=True, timeout=30,
                   env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"})
print(f"  rc={p.returncode} err={p.stderr.decode()[:250]}")

print()
print("=== 3) с env как в run_python (Windows-формат) ===")
p = subprocess.run([EXE, "-d", "Debian", "--", "test", "-f", D],
                   capture_output=True, timeout=30,
                   env={"PATH": r"C:\Windows\System32",
                        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
                        "LANG": "C.UTF-8"})
print(f"  rc={p.returncode} err={p.stderr.decode()[:250]}")

print()
print("=== 4) через bash -c 'test -f ...' ===")
p = subprocess.run([EXE, "-d", "Debian", "--", "bash", "-c", f"test -f {D}"],
                   capture_output=True, timeout=30,
                   env={"PATH": r"C:\Windows\System32",
                        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
                        "LANG": "C.UTF-8"})
print(f"  rc={p.returncode} err={p.stderr.decode()[:250]}")

print()
print("=== 5) через bash -c 'test -f ... && echo YES' ===")
p = subprocess.run([EXE, "-d", "Debian", "--", "bash", "-c",
                    f"test -f {D} && echo YES || echo NO"],
                   capture_output=True, timeout=30,
                   env={"PATH": r"C:\Windows\System32",
                        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
                        "LANG": "C.UTF-8"})
print(f"  rc={p.returncode} out={p.stdout.decode()[:100]!r} "
      f"err={p.stderr.decode()[:200]}")

print()
print("=== 6) ls через bash ===")
p = subprocess.run([EXE, "-d", "Debian", "--", "bash", "-c",
                    f"ls -la /opt/osa_sandbox/ 2>&1 | head -6"],
                   capture_output=True, timeout=30,
                   env={"PATH": r"C:\Windows\System32",
                        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
                        "LANG": "C.UTF-8"})
print(f"  rc={p.returncode}\n  {p.stdout.decode()[:400]}")
