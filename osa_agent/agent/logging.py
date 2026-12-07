"""
Логирование вызовов (А2, TZ_AGENT_v1 принцип 5).

Каждый вызов логируется: инструмент, аргументы, длительность, размер
результата, ошибка. БЕЗ секретов (аргументы проходят через фильтр).
"""
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ключи, значения которых не пишутся в лог
_SECRET_KEY_RE = re.compile(
    r"(token|secret|password|passwd|api[_-]?key|authorization|cookie|"
    r"credential|bearer|private[_-]?key)", re.I)


def redact(value: Any, _depth: int = 0) -> Any:
    """Рекурсивное удаление секретов из структуры для логирования."""
    if _depth > 6:
        return "<...>"
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(k, str) and _SECRET_KEY_RE.search(k):
                out[k] = "<redacted>"
            else:
                out[k] = redact(v, _depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [redact(v, _depth + 1) for v in value][:50]
    if isinstance(value, str) and len(value) > 2000:
        return value[:2000] + "...[обрезано]"
    return value


class AgentLogger:
    """Лог вызовов: JSONL-файл + память."""

    def __init__(self, log_dir: Path, session: str = "default",
                 echo: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session = session
        self.echo = echo
        self.path = self.log_dir / f"{session}.jsonl"
        self.records: List[Dict[str, Any]] = []

    def log(self, event: str, **fields: Any) -> Dict[str, Any]:
        rec = {
            "ts": time.time(),
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": self.session,
            "event": event,
        }
        rec.update(redact(fields))
        self.records.append(rec)
        try:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False,
                                   default=str) + "\n")
        except OSError:
            pass
        if self.echo:
            print(f"[{rec['time']}] {event} "
                  f"{json.dumps(redact(fields), ensure_ascii=False, default=str)}")
        return rec

    def log_tool_call(self, tool: str, arguments: Dict[str, Any],
                      duration_ms: float, ok: bool,
                      result_size: int, error: Optional[str] = None,
                      truncated: bool = False):
        return self.log(
            "tool_call",
            tool=tool,
            arguments=arguments,
            duration_ms=round(duration_ms, 2),
            ok=ok,
            result_size=result_size,
            error=error,
            truncated=truncated,
        )

    def log_model_call(self, model: str, messages_count: int,
                       tools_count: int, duration_ms: float,
                       has_tool_calls: bool, error: Optional[str] = None):
        return self.log(
            "model_call",
            model=model,
            messages=messages_count,
            tools=tools_count,
            duration_ms=round(duration_ms, 2),
            has_tool_calls=has_tool_calls,
            error=error,
        )

    def log_stop(self, reason: str, **fields: Any):
        return self.log("stop", reason=reason, **fields)
