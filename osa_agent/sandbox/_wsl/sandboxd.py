#!/usr/bin/env python3
"""
sandboxd.py - ВНУТРИ WSL, хост-сторона песочницы.

Принимает JSON из stdin, строит команду bwrap, запускает, отдаёт JSON в stdout.
Никаких секретов, никакого окружения хоста.

Вход:  {"code": "...", "files": {name: "<base64>"}, "timeout": 15}
Выход: {"ok","stdout","stderr","exit_code","files","truncated","error","elapsed"}

ВАЖНО (результат диагностики):
  RLIMIT_NPROC нельзя ставить через preexec_fn ДО запуска bwrap -
  счётчик процессов uid 1000 мешает clone() при создании user namespace
  ("Creating new namespace failed: Resource temporarily unavailable").
  Поэтому все лимиты применяются ВНУТРИ песочницы через prlimit,
  уже после создания namespace.
"""
import json
import os
import subprocess
import sys
import time

# ---------------- лимиты (ТЗ А1, раздел 4) ----------------
MEM_BYTES = 512 * 1024 * 1024      # память 512 МБ
CPU_SEC = 10                        # CPU-время 10 с
WALL_SEC = 15                       # wall-clock 15 с
NPROC = 32                           # <= 32 процесса
FSIZE = 16 * 1024 * 1024            # файл <= 16 МБ
TMPFS_SIZE = 64 * 1024 * 1024       # tmpfs /tmp <= 64 МБ
MAX_OUT = 64 * 1024                 # stdout+stderr <= 64 КБ

RUNNER = "/opt/osa_sandbox/runner.py"
SANDBOX_UID = 1000
SANDBOX_GID = 1000

# Только эти пути видны в песочнице (read-only). /mnt, /home, /init,
# проект и файлы хоста НЕ монтируются.
RO_FILES = [
    "/etc/ld.so.cache",
    "/etc/alternatives",
    "/etc/localtime",
    "/etc/ssl/certs",
    "/etc/python3",
    "/etc/nsswitch.conf",
]


def build_bwrap():
    a = [
        "bwrap",
        "--unshare-all",          # user, ipc, pid, net, uts, cgroup
        "--die-with-parent",      # потомки умирают вместе с bwrap
        "--new-session",          # нет controlling tty
        "--clearenv",             # пустое окружение
        "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "HOME", "/tmp",
        "--setenv", "TMPDIR", "/tmp",
        "--hostname", "osa-sandbox",
        "--uid", str(SANDBOX_UID),
        "--gid", str(SANDBOX_GID),
        # --- файловая система: только нужное, read-only ---
        "--ro-bind", "/usr", "/usr",
        # /etc монтируется целиком из подготовленного read-only каталога.
        # Так корень остаётся неизменяемым (тест attack_write_usr),
        # а --remount-ro не нужен.
        # Отдельно ничего не биндим: /etc/localtime - симлинк, и bwrap
        # не умеет монтировать "поверх" симлинка.
        "--ro-bind", "/opt/osa_sandbox/etc", "/etc",
    ]
    a += [
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/sbin", "/sbin",
        "--proc", "/proc",
        "--dev", "/dev",
        "--size", str(TMPFS_SIZE),
        "--tmpfs", "/tmp",
        "--chmod", "1777", "/tmp",
        "--ro-bind", RUNNER, "/runner.py",
        # --- корень read-only ---
        # /etc и /usr уже ro-bind; / и /tmp переводятся в RO.
        # /tmp остаётся RW (отдельный mount, remount не рекурсивный).
        "--remount-ro", "/",
        # --- лимиты применяются ВНУТРИ namespace ---
        "--", "/usr/bin/prlimit",
        f"--nproc={NPROC}",
        f"--as={MEM_BYTES}",
        f"--cpu={CPU_SEC}",
        f"--fsize={FSIZE}",
        "--", "/usr/bin/python3", "-I", "/runner.py",
    ]
    return a


def main():
    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as e:
        json.dump({"ok": False, "stdout": "", "stderr": "",
                   "exit_code": -1, "files": {}, "truncated": False,
                   "error": f"bad json: {e}"}, sys.stdout)
        return 0

    code = req.get("code", "")
    files = req.get("files") or {}
    wall = int(req.get("timeout") or WALL_SEC)
    wall = max(1, min(wall, 60))

    argv = build_bwrap()
    t0 = time.time()
    try:
        proc = subprocess.run(
            argv,
            input=json.dumps({"code": code, "files": files}).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=wall,
            cwd="/",
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
        )
    except subprocess.TimeoutExpired:
        json.dump({
            "ok": False, "stdout": "",
            "stderr": f"[sandbox] wall-clock лимит {wall} с превышен, "
                      f"процесс убит",
            "exit_code": -9, "files": {}, "truncated": True,
            "error": "wall_timeout",
            "elapsed": round(time.time() - t0, 3),
            "wall_limit_sec": wall})
        return 0
    except Exception as e:
        json.dump({
            "ok": False, "stdout": "", "stderr": f"[sandbox] {e}",
            "exit_code": -1, "files": {}, "truncated": False,
            "error": "spawn_failed",
            "elapsed": round(time.time() - t0, 3),
            "wall_limit_sec": wall})
        return 0

    out = proc.stdout.decode("utf-8", "replace").strip()
    try:
        res = json.loads(out)
    except Exception:
        res = {
            "ok": False,
            "stdout": out[:MAX_OUT],
            "stderr": proc.stderr.decode("utf-8", "replace")[:MAX_OUT],
            "exit_code": proc.returncode,
            "files": {}, "truncated": True,
            "error": "runner_protocol_error",
        }

    res.setdefault("elapsed", round(time.time() - t0, 3))
    res["wall_limit_sec"] = wall
    json.dump(res, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
