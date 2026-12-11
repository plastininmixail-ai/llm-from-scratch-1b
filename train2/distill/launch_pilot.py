"""
О29: запуск пилота ОТСОЕДИНЁННО от чата + PID в pids.json.

Зачем отдельный launcher: run_distill.py должен пережить завершение
чата. Поэтому запускаем его с DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
| CREATE_NO_WINDOW — без окна, без привязки к консоли родителя.

В pids.json дописывается pilot_pid (llama_server_pid не трогаем).

Запуск:
    python launch_pilot.py
    python launch_pilot.py --n 1000 --until 20:00
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PIDS = HERE / "pids.json"
PY = sys.executable

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_NO_WINDOW = 0x08000000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--until", default="20:00")
    ap.add_argument("--max-tasks", type=int, default=0)
    # Имя набора: по умолчанию pilot.jsonl (как в пилоте 1). Для пилота 2
    # передаём --name pilot2, чтобы НЕ дописывать в pilot1.jsonl.
    ap.add_argument("--name", default="pilot",
                    help="префикс выходных файлов: <name>.jsonl, "
                         "<name>_log.txt, <name>_long.jsonl")
    ap.add_argument("--stop-server", action="store_true", default=True)
    ap.add_argument("--no-stop-server", dest="stop_server",
                    action="store_false")
    a = ap.parse_args()

    out = str(HERE / f"{a.name}.jsonl")
    log = str(HERE / f"{a.name}_log.txt")
    long_out = str(HERE / f"{a.name}_long.jsonl")

    argv = [PY, str(HERE / "run_distill.py"),
            "--n", str(a.n), "--seed", str(a.seed), "--until", a.until,
            "--out", out, "--log", log, "--long-out", long_out]
    if a.max_tasks:
        argv += ["--max-tasks", str(a.max_tasks)]
    if a.stop_server:
        argv += ["--stop-server"]

    stdout_log = open(HERE / f"{a.name}_stdout.log", "ab")
    flags = DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    p = subprocess.Popen(argv, cwd=str(HERE.parents[1]),
                         stdout=stdout_log, stderr=stdout_log,
                         stdin=subprocess.DEVNULL,
                         creationflags=flags, close_fds=True)

    print(f"run_distill PID = {p.pid}")
    time.sleep(3)
    if p.poll() is not None:
        print(f"!!! процесс сразу завершился, rc={p.returncode}")
        print((HERE / f"{a.name}_stdout.log").read_text(
            encoding="utf-8", errors="replace")[-2000:])
        return 1

    # --- дописать PID, не теряя llama_server_pid ---
    info = {}
    if PIDS.exists():
        try:
            info = json.loads(PIDS.read_text(encoding="utf-8"))
        except Exception:
            info = {}
    info["pilot_pid"] = p.pid
    info["pilot_started"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    info["pilot_argv"] = argv
    info["pilot_log"] = log
    info["pilot_out"] = out
    info["pilot_long"] = long_out
    info["pilot_cursor"] = str(Path(out).with_suffix(".cursor.json"))
    info["pilot_stop_file"] = str(HERE / "STOP")
    info["stop_server_at_end"] = a.stop_server
    PIDS.write_text(json.dumps(info, ensure_ascii=False, indent=1),
                    encoding="utf-8")

    print(f"pids.json -> {PIDS}")
    print(f"лог пилота -> {log}")
    print(f"jsonl      -> {out}")
    print(f"stop-файл  -> {HERE / 'STOP'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
