"""
Мост Windows -> WSL для песочницы run_python.

Хост-процесс на Windows вызывает:
    wsl.exe -d Debian -u sandbox -- /usr/bin/python3 /opt/osa_sandbox/sandboxd.py
и передаёт JSON по stdin. Секреты и окружение хоста НЕ передаются:
- env для wsl.exe - минимальный (только PATH/LANG);
- stdin - только {"code", "files"};
- WSL внутри имеет automount=off и interop=off.

Если WSL недоступен - возвращается ok=False с внятной ошибкой,
а не исключение.
"""
import base64
import json
import os
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional

# Пути внутри WSL
SANDBOXD = "/opt/osa_sandbox/sandboxd.py"
DISTRO = "Debian"
SANDBOX_USER = "sandbox"

# Лимиты (дублируются в sandboxd.py - единый источник истины там)
DEFAULT_TIMEOUT = 15
MAX_CODE_BYTES = 256 * 1024
MAX_INPUT_FILES = 8
MAX_INPUT_FILE_BYTES = 1024 * 1024
MAX_OUTPUT_BYTES = 64 * 1024
MAX_RETURN_FILES = 16


class SandboxUnavailable(RuntimeError):
    """WSL или песочница недоступны."""


def _bridge_env() -> Dict[str, str]:
    """
    Минимальное окружение для wsl.exe.

    ВАЖНО: PATH должен быть в Windows-формате. С POSIX-PATH вида
    "/usr/bin:/bin" wsl.exe не стартует вовсе (rc = -1, пустой stderr) -
    он пытается разобрать PATH как Windows-путь.
    Секреты хоста сюда НЕ попадают.
    """
    return {
        "PATH": os.path.join(os.environ.get("SystemRoot", r"C:\Windows"),
                             "System32"),
        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
        "LANG": "C.UTF-8",
    }


def wsl_exe() -> str:
    exe = shutil.which("wsl.exe") or shutil.which("wsl")
    if not exe:
        for p in (r"C:\Windows\System32\wsl.exe",):
            if os.path.exists(p):
                return p
        raise SandboxUnavailable("wsl.exe не найден в PATH")
    return exe


def check_available() -> Dict[str, Any]:
    """Проверка готовности песочницы (без запуска кода)."""
    info: Dict[str, Any] = {"wsl": False, "distro": False, "sandboxd": False,
                             "error": ""}
    try:
        exe = wsl_exe()
        info["wsl"] = True
        info["wsl_path"] = exe
    except SandboxUnavailable as e:
        info["error"] = str(e)
        return info

    try:
        p = subprocess.run(
            [exe, "-d", DISTRO, "--", "bash", "-c",
             f"test -f {SANDBOXD} && echo YES || echo NO"],
            capture_output=True, timeout=30, env=_bridge_env())
        out = p.stdout.decode("utf-8", "replace").replace("\x00", "").strip()
        info["distro"] = p.returncode == 0
        info["sandboxd"] = out.endswith("YES")
        if not info["sandboxd"]:
            info["error"] = (f"{SANDBOXD} не найден в {DISTRO} "
                             f"(развернуть: osa_agent/sandbox/_wsl/deploy.py)")
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


def _decode_files(files: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Принимает {'name': 'текст'} или {'name': '<base64>'}; отдаёт base64."""
    out: Dict[str, str] = {}
    if not files:
        return out
    for name, val in list(files.items())[:MAX_INPUT_FILES]:
        safe = os.path.basename(str(name)) or "input.txt"
        if isinstance(val, bytes):
            data = val[:MAX_INPUT_FILE_BYTES]
        else:
            s = str(val)
            # если это валидный base64 - decodим, иначе считаем текстом
            try:
                data = base64.b64decode(s, validate=True)
                if base64.b64encode(data).decode("ascii") != s.strip():
                    raise ValueError
            except Exception:
                data = s.encode("utf-8")
        if len(data) > MAX_INPUT_FILE_BYTES:
            data = data[:MAX_INPUT_FILE_BYTES]
        out[safe] = base64.b64encode(data).decode("ascii")
    return out


def run_python(code: str,
               files: Optional[Dict[str, Any]] = None,
               timeout: int = DEFAULT_TIMEOUT) -> Dict[str, Any]:
    """
    Выполняет код в изолированной Linux-песочнице.

    Возвращает:
        {ok, stdout, stderr, exit_code, files, truncated, error, elapsed}
    Никогда не бросает исключений - ошибка возвращается в ok/error.
    """
    t0 = time.time()
    result: Dict[str, Any] = {
        "ok": False, "stdout": "", "stderr": "", "exit_code": -1,
        "files": {}, "truncated": False, "error": "", "elapsed": 0.0,
    }

    if not isinstance(code, str):
        result["error"] = "code должен быть строкой"
        return result
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        result["error"] = (f"код длиннее {MAX_CODE_BYTES} байт "
                           f"({len(code.encode('utf-8'))})")
        return result

    timeout = max(1, min(int(timeout), 60))

    try:
        exe = wsl_exe()
    except SandboxUnavailable as e:
        result["error"] = str(e)
        result["elapsed"] = round(time.time() - t0, 3)
        return result

    payload = json.dumps({"code": code, "files": _decode_files(files),
                          "timeout": timeout}).encode("utf-8")

    argv = [exe, "-d", DISTRO, "-u", SANDBOX_USER, "--",
            "/usr/bin/python3", SANDBOXD]

    try:
        proc = subprocess.run(
            argv,
            input=payload,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout + 10,   # запас на spawn + teardown
            # Минимальное окружение: секреты хоста не передаются.
            env=_bridge_env(),
            cwd=os.path.abspath(os.sep),
        )
    except subprocess.TimeoutExpired:
        result["error"] = "wall_timeout"
        result["stderr"] = (f"[sandbox] превышен лимит {timeout} с "
                            f"на стороне моста")
        result["truncated"] = True
        result["exit_code"] = -9
        result["elapsed"] = round(time.time() - t0, 3)
        return result
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["elapsed"] = round(time.time() - t0, 3)
        return result

    out = proc.stdout.decode("utf-8", "replace").strip()
    try:
        res = json.loads(out)
    except Exception:
        result["error"] = "runner_protocol_error"
        result["stderr"] = proc.stderr.decode("utf-8", "replace")[:MAX_OUTPUT_BYTES]
        result["stdout"] = out[:MAX_OUTPUT_BYTES]
        result["truncated"] = True
        result["exit_code"] = proc.returncode
        result["elapsed"] = round(time.time() - t0, 3)
        return result

    # нормализация
    out_files: Dict[str, str] = {}
    for k, v in (res.get("files") or {}).items():
        if len(out_files) >= MAX_RETURN_FILES:
            break
        out_files[str(k)] = str(v)

    result.update({
        "ok": bool(res.get("ok")),
        "stdout": str(res.get("stdout", ""))[:MAX_OUTPUT_BYTES],
        "stderr": str(res.get("stderr", ""))[:MAX_OUTPUT_BYTES],
        "exit_code": int(res.get("exit_code", -1)),
        "files": out_files,
        "truncated": bool(res.get("truncated")),
        "error": str(res.get("error", "")),
        "elapsed": float(res.get("elapsed", time.time() - t0)),
    })
    return result


def decode_file(b64: str) -> bytes:
    """Хелпер: base64 -> bytes (для вызывающего кода на Windows)."""
    try:
        return base64.b64decode(b64)
    except Exception:
        return b""
