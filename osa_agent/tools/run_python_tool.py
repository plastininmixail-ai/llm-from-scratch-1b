"""
Инструмент run_python (А1) - выполнение кода в Linux-песочнице.

Мост: Windows -> wsl.exe -> sandboxd.py (bubblewrap + prlimit).

Изоляция (ТЗ п.4):
  - отдельные namespace: user, ipc, pid, net, uts, cgroup (--unshare-all)
  - net namespace без интерфейсов (только loopback внутри)
  - ФС: read-only /usr и /etc, пустой tmpfs /tmp (64 МБ),
    НЕТ /mnt, НЕТ home, НЕТ проекта
  - PID namespace: процессы хоста не видны
  - --die-with-parent, --clearenv (только PATH/LANG/HOME/TMPDIR)
  - interop выключен в WSL (нет доступа к .exe Windows)

Лимиты: память 512 МБ, CPU 10 с, wall 15 с, <= 32 процесса,
        файл <= 16 МБ, stdout+stderr <= 64 КБ.

ВАЖНО: код НЕ исполняется на Windows. Это прямой выход на ФС хоста
(см. AGENT_AUDIT.md) - здесь только изолированный Linux.
"""
from typing import Any, Dict, Optional

from ..sandbox.wsl_sandbox import check_available, run_python as _run_sandbox
from .registry import ToolResult

RUN_PYTHON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "code": {
            "type": "string",
            "description": (
                "Python-код для выполнения в изолированной Linux-песочнице "
                "(WSL2 + bubblewrap). Сеть недоступна, файловая система "
                "read-only кроме /tmp.\n"
                "ВАЖНО: чтобы увидеть результат, нужно ПЕЧАТАТЬ его - "
                "используй print(). Код без print() ничего не выводит, и "
                "ты получишь пустой stdout, а значит не сможешь назвать "
                "число. Пример: print(sum(i**2 for i in range(1, 51))) "
                "напечатает 42925. Не вычисляй результат в голове - "
                "посчитай в песочнице и напечатай."),
        },
        "timeout_s": {
            "type": "integer",
            "description": ("Лимит времени выполнения в секундах "
                            "(1..15). По умолчанию 15."),
            "minimum": 1,
            "maximum": 15,
        },
        "files": {
            "type": "object",
            "description": ("Входные файлы: имя -> текстовое содержимое. "
                            "Файлы появляются в рабочей папке."),
            "additionalProperties": {"type": "string"},
        },
    },
    "required": ["code"],
    "additionalProperties": False,
}


def _normalize_code(code: str) -> str:
    """
    Нормализация кода, пришедшего от модели.

    Модели часто передают перевод строки как ЛИТЕРАЛЬНЫЕ символы
    backslash+n (JSON-экранирование не было разобрано). Python такое
    не понимает:
        "with open('f','w') as f:\\n    f.write('x')"  -> SyntaxError

    Правило: если в коде НЕТ настоящих переводов строк, но есть
    escape-последовательности \\n, \\t, \\r - раскрываем их.
    Если настоящие переводы строк есть - не трогаем (код уже нормальный).

    Это не "исправление кода за модель", а приведение транспортного
    формата к исполняемому виду.
    """
    if not isinstance(code, str):
        return code
    if "\n" in code or "\r" in code:
        return code            # реальные переводы строк - всё ок
    if "\\n" not in code and "\\t" not in code and "\\r" not in code:
        return code
    out = code.replace("\\r\\n", "\n").replace("\\n", "\n")
    out = out.replace("\\r", "\n").replace("\\t", "\t")
    return out


def run_python(code: str,
               timeout_s: int = 15,
               files: Optional[Dict[str, Any]] = None) -> ToolResult:
    """
    Выполняет код в изолированной Linux-песочнице.

    Возвращает ToolResult с result = {
        "stdout", "stderr", "exit_code", "files", "truncated", "elapsed"
    }
    """
    if not isinstance(code, str) or not code.strip():
        return ToolResult(ok=False, error="пустой код")

    code = _normalize_code(code)

    try:
        timeout_s = int(timeout_s)
    except (TypeError, ValueError):
        timeout_s = 15
    timeout_s = max(1, min(timeout_s, 15))

    # быстрая проверка готовности, чтобы дать модели внятную ошибку
    info = check_available()
    if not info.get("sandboxd"):
        reason = info.get("error") or ("WSL/WSL2 не готовы")
        return ToolResult(
            ok=False,
            error="песочница недоступна: " + reason,
            meta={"sandbox": "unavailable", "executed": False,
                  "availability": info})

    res = _run_sandbox(code, files=files, timeout=timeout_s)

    if res.get("error") == "wall_timeout":
        return ToolResult(
            ok=False,
            error=(f"превышен лимит времени {timeout_s} с - процесс убит"),
            meta={"sandbox": "wsl2", "executed": True, **res})

    if res.get("error") == "spawn_failed" or res.get("error") == \
            "runner_protocol_error":
        return ToolResult(
            ok=False,
            error=f"сбой песочницы: {res.get('stderr') or res.get('error')}",
            meta={"sandbox": "wsl2", "executed": False, **res})

    payload = {
        "stdout": res.get("stdout", ""),
        "stderr": res.get("stderr", ""),
        "exit_code": res.get("exit_code", -1),
        "files": res.get("files", {}),
        "truncated": res.get("truncated", False),
        "elapsed": res.get("elapsed", 0),
    }
    # ok=False, если код завершился с ненулевым кодом - модель увидит
    # stdout/stderr и сможет исправить код (обычный цикл агента).
    if res.get("ok"):
        err_msg = ""
    else:
        stderr = (res.get("stderr") or "").strip()
        if stderr:
            err_msg = stderr.splitlines()[-1][:200]
        else:
            err_msg = ("код завершился с exit_code="
                       + str(res.get("exit_code")))

    return ToolResult(
        ok=bool(res.get("ok")),
        result=payload,
        error=err_msg,
        meta={"sandbox": "wsl2", "executed": True})
