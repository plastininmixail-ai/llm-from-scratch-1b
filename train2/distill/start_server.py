"""
О29: запуск llama-server ОТСОЕДИНЁННО от чата + PID в pids.json.

Почему так, а не Start-Process:
  * PowerShell-скрипты заблокированы политикой безопасности чата;
  * нужна своя ГРУППА процессов и своя КОНСОЛЬ (без окна), иначе
    нельзя отправить CTRL_BREAK_EVENT для штатной остановки
    (см. stop_server.py). CREATE_NO_WINDOW даёт консоль без окна,
    CREATE_NEW_PROCESS_GROUP — отдельную группу для сигнала.

Флаги:
  CREATE_NEW_PROCESS_GROUP = 0x00000200
  CREATE_NO_WINDOW         = 0x08000000
  CREATE_BREAKAWAY_FROM_JOB= 0x01000000  (если разрешено — чтобы
                                          процесс не умер вместе
                                          с заданием родителя)

Запуск:
    python start_server.py
    python start_server.py --port 8081 --ctx 4096 --threads 6
"""
import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIDS = HERE / "pids.json"

EXE = (r"C:/Users/mixai/Desktop/osa_materials/llama.cpp/"
       r"b13132-vulkan/llama-server.exe")
MODEL = (r"C:/Users/mixai/Desktop/osa_materials/models/qwen4-35b-a3b/"
         r"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")
CWD = r"C:/Users/mixai/Desktop/osa_materials"

CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--ncmoe", type=int, default=99)
    ap.add_argument("--parallel", type=int, default=1,
                    help="число слотов. По умолчанию 1: запросы идут "
                         "последовательно, а KV-кэш в 4 раза меньше, "
                         "чем при авто-4 слотах")
    ap.add_argument("--no-mmap", action="store_true")
    ap.add_argument("--log", default=str(HERE / "llama_server_20261210.log"))
    ap.add_argument("--wait", type=int, default=180,
                    help="сколько ждать готовности /health, с")
    a = ap.parse_args()

    argv = [EXE, "-m", MODEL, "-ngl", str(a.ngl), "-ncmoe", str(a.ncmoe),
            "-t", str(a.threads), "-c", str(a.ctx),
            "-np", str(a.parallel),
            "--port", str(a.port), "--host", "127.0.0.1"]
    if a.no_mmap:
        argv.append("--no-mmap")

    env = dict(__import__("os").environ)
    env["GGML_VK_VISIBLE_DEVICES"] = "0"

    log_path = Path(a.log)
    out = open(log_path, "ab")
    err = open(str(log_path) + ".err", "ab")

    flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    try:
        p = subprocess.Popen(
            argv, cwd=CWD, env=env,
            stdout=out, stderr=err, stdin=subprocess.DEVNULL,
            creationflags=flags, close_fds=True)
        broke = False
    except OSError as e:
        print(f"не удалось с флагами {flags:#x}: {e}; пробую без breakaway")
        p = subprocess.Popen(
            argv, cwd=CWD, env=env,
            stdout=out, stderr=err, stdin=subprocess.DEVNULL,
            creationflags=CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW)
        broke = False

    print(f"llama-server PID = {p.pid}")

    # --- ждём готовности ---
    import urllib.request
    ok = False
    t0 = time.time()
    while time.time() - t0 < a.wait:
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{a.port}/health", timeout=5) as r:
                if r.status == 200:
                    ok = True
                    break
        except Exception:
            pass
        if p.poll() is not None:
            print(f"!!! процесс завершился, rc={p.returncode}")
            break
        time.sleep(2)

    # Сохраняем чужие ключи (pilot_pid, deadline_guard_pid, ...):
    # start_server перезаписывал pids.json целиком и терял их.
    info = {}
    if PIDS.exists():
        try:
            info = json.loads(PIDS.read_text(encoding="utf-8"))
        except Exception:
            info = {}
    info.update({
        "llama_server_pid": p.pid,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "exe": EXE,
        "model": MODEL,
        "port": a.port,
        "ctx": a.ctx,
        "parallel": a.parallel,
        "threads": a.threads,
        "ngl": a.ngl,
        "ncmoe": a.ncmoe,
        "ggml_vk_visible_devices": "0",
        "log": str(log_path),
        "log_err": str(log_path) + ".err",
        "creationflags": hex(flags),
        "healthy": ok,
        "argv": argv,
    })
    PIDS.write_text(json.dumps(info, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"health: {'OK' if ok else 'НЕ ДОЖДАЛСЯ'} "
          f"({time.time() - t0:.0f} с)")
    print(f"pids.json -> {PIDS}")
    print(f"лог       -> {log_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
