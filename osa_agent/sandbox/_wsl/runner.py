#!/usr/bin/env python3
"""
runner.py - ВНУТРИ песочницы (bwrap + prlimit).

Запускается под bwrap, читает JSON из stdin, выполняет код, пишет JSON в stdout.

Вход:  {"code": "...", "files": {"name": "<base64>"}}
Выход: {"ok": bool, "stdout": str, "stderr": str, "exit_code": int,
        "files": {name: "<base64>"}, "truncated": bool, "error": str}

ВАЖНО: код выполняется в ОТДЕЛЬНОЙ process group. При таймауте убивается
вся группа (os.killpg), иначе fork-дети переживают своего родителя и
продолжают занимать процессы/память после возврата результата.
"""
import base64
import json
import os
import signal
import subprocess
import sys
import time

WORK = "/tmp/osa_work"
MAX_OUT = 64 * 1024            # 64 КБ на stdout+stderr
MAX_FILE = 1024 * 1024         # 1 МБ суммарно на возвращаемые файлы
MAX_INPUT_FILE = 1024 * 1024   # 1 МБ на входной файл
INNER_TIMEOUT = 10             # секунд на сам код (host ставит wall 15 с)


def collect_files(root):
    """Собирает созданные файлы (только обычные файлы, без симлинков)."""
    out = {}
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in ("__pycache__",)]
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            try:
                st = os.lstat(p)
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                if st.st_size > MAX_FILE:
                    continue
                with open(p, "rb") as f:
                    data = f.read(MAX_FILE + 1)
                if len(data) > MAX_FILE:
                    data = data[:MAX_FILE]
                total += len(data)
                if total > MAX_FILE:
                    break
                rel = os.path.relpath(p, root)
                out[rel] = base64.b64encode(data).decode("ascii")
            except OSError:
                continue
    return out


def kill_group(proc):
    """Убивает всю process group запущенного кода."""
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    for sig in (signal.SIGKILL,):
        try:
            os.killpg(pgid, sig)
        except OSError:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def main():
    try:
        req = json.loads(sys.stdin.read())
    except Exception as e:
        json.dump({"ok": False, "stdout": "", "stderr": "",
                   "exit_code": -1, "files": {}, "truncated": False,
                   "error": f"bad request: {e}"}, sys.stdout)
        return 0

    code = req.get("code", "")
    if not isinstance(code, str):
        code = str(code)

    os.makedirs(WORK, exist_ok=True)
    os.chdir(WORK)

    for name, b64 in (req.get("files") or {}).items():
        safe = os.path.basename(name) or "input"
        try:
            data = base64.b64decode(b64)
            if len(data) > MAX_INPUT_FILE:
                data = data[:MAX_INPUT_FILE]
            with open(os.path.join(WORK, safe), "wb") as f:
                f.write(data)
        except Exception:
            pass

    t0 = time.time()
    truncated = False
    out = ""
    err = ""
    rc = -1

    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=WORK,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
             "HOME": WORK, "TMPDIR": WORK,
             "PYTHONIOENCODING": "utf-8",
             "PYTHONDONTWRITEBYTECODE": "1"},
        # своя process group -> killpg при таймауте
        start_new_session=True,
    )

    try:
        so, se = proc.communicate(timeout=INNER_TIMEOUT)
        out = so.decode("utf-8", "replace")
        err = se.decode("utf-8", "replace")
        rc = proc.returncode
        if len(so) > MAX_OUT or len(se) > MAX_OUT:
            truncated = True
    except subprocess.TimeoutExpired:
        kill_group(proc)
        try:
            so, se = proc.communicate(timeout=5)
        except Exception:
            so, se = b"", b""
        out = so.decode("utf-8", "replace")
        err = (se.decode("utf-8", "replace")
               + f"\n[timeout] код превысил {INNER_TIMEOUT} с и был убит")
        rc = -9
        truncated = True
    except MemoryError:
        out, err, rc = "", "[MemoryError] исчерпан лимит памяти", -9
    except Exception as e:
        out, err, rc = "", f"[runner error] {type(e).__name__}: {e}", -1

    elapsed = time.time() - t0

    if len(out) + len(err) > MAX_OUT:
        truncated = True
        budget = MAX_OUT
        if len(out) > budget:
            out = out[:budget]
            err = ""
        else:
            err = err[:max(0, budget - len(out))]

    files = collect_files(WORK)

    json.dump({
        "ok": rc == 0,
        "stdout": out,
        "stderr": err,
        "exit_code": rc,
        "files": files,
        "truncated": truncated,
        "error": "",
        "elapsed": round(elapsed, 3),
    }, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
