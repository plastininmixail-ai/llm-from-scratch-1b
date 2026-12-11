"""
О29: ШТАТНАЯ остановка llama-server без force-kill.

У llama-server b13132 нет HTTP-эндпоинта /shutdown (в бинаре есть
только /health, /props, /slots, /metrics, /models). Поэтому штатный
способ — консольное событие Windows:

    AttachConsole(pid)  ->  SetConsoleCtrlHandler(NULL, TRUE)
    ->  GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid)  ->  FreeConsole()

CTRL_BREAK_EVENT доставляется процессу как сигнал; llama.cpp держит
обработчики сигналов и завершается сам (освобождает память, закрывает
сокет). Это НЕ taskkill /F: решение о выходе принимает сам процесс.

Если процесс не вышел за таймаут — мы НЕ убиваем его силой, а пишем
в лог «не завершился» и оставляем человеку решать.

Запуск:
    python stop_server.py                 # из pids.json
    python stop_server.py --pid 1234
    python stop_server.py --wait 60
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIDS = HERE / "pids.json"

CTRL_BREAK_EVENT = 1
kernel32 = ctypes.windll.kernel32


def process_alive(pid):
    """Жив ли процесс (OpenProcess + GetExitCodeProcess)."""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        code = ctypes.c_ulong(0)
        if not kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
            return False
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(h)


def send_ctrl_break(pid, log=print):
    """
    Отправить CTRL_BREAK_EVENT процессу pid.

    Две тонкости Windows, без которых не работает:
      1) AttachConsole падает с ERROR_ACCESS_DENIED, если у вызывающего
         процесса УЖЕ есть консоль (у нас — терминал). Поэтому сначала
         FreeConsole(), потом AttachConsole(pid).
      2) GetLastError через ctypes.windll не отслеживается — берём
         kernel32.GetLastError() напрямую.
    """
    if not kernel32.FreeConsole():
        # не критично: консоли могло не быть
        pass
    if not kernel32.AttachConsole(pid):
        err = kernel32.GetLastError()
        return False, f"AttachConsole({pid}) не удался, код {err}"
    try:
        # не дать сигналу убить нас самих
        kernel32.SetConsoleCtrlHandler(None, True)
        if not kernel32.GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pid):
            err = kernel32.GetLastError()
            return False, f"GenerateConsoleCtrlEvent не удался, код {err}"
        return True, "CTRL_BREAK_EVENT отправлен"
    finally:
        kernel32.FreeConsole()


def stop(pid, wait=60, log=print):
    if not process_alive(pid):
        log(f"процесс {pid} уже не существует")
        return True
    ok, msg = send_ctrl_break(pid, log)
    log(f"сигнал: {msg}")
    if not ok:
        return False
    t0 = time.time()
    while time.time() - t0 < wait:
        if not process_alive(pid):
            log(f"процесс {pid} завершился штатно за "
                f"{time.time() - t0:.1f} с")
            return True
        time.sleep(0.5)
    log(f"!!! процесс {pid} НЕ завершился за {wait} с. "
        f"НЕ применяю force-kill — решать человеку.")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=0)
    ap.add_argument("--wait", type=int, default=60)
    a = ap.parse_args()

    pid = a.pid
    if not pid:
        if not PIDS.exists():
            print("нет pids.json и не задан --pid")
            return 2
        pid = int(json.loads(PIDS.read_text(encoding="utf-8"))
                  ["llama_server_pid"])
    print(f"останавливаю llama-server PID={pid} (штатно, CTRL_BREAK)")
    ok = stop(pid, a.wait)
    print("ИТОГ:", "остановлен штатно" if ok else "НЕ остановлен")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
