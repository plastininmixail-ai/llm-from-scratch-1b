"""
Реестр инструментов (А2, TZ_AGENT_v1 п.1).

Каждый инструмент = JSON Schema (имя, описание, параметры) + Python-функция.
Результат = JSON {ok, result | error, truncated}.
Невалидные аргументы -> ошибка возвращается модели (не исключение).

ЗАПРЕЩЕНО: регулярки для выбора инструмента или ответа. Выбор делает модель
через нативный function calling.
"""
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolResult:
    """Единый формат результата инструмента."""
    ok: bool
    result: Any = None
    error: str = None
    truncated: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        payload = {"ok": self.ok}
        if self.ok:
            payload["result"] = self.result
        else:
            payload["error"] = self.error
        payload["truncated"] = self.truncated
        if self.meta:
            payload["meta"] = self.meta
        return json.dumps(payload, ensure_ascii=False, default=str)

    def to_model_text(self) -> str:
        """Текст, который уходит обратно в контекст модели."""
        return self.to_json()


@dataclass
class Tool:
    """Инструмент: схема + обработчик."""
    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[..., Any]
    # Ключ, по которому определяется "тот же самый вызов" для защиты от повторов
    idempotent: bool = True

    def schema(self) -> Dict[str, Any]:
        """Схема в формате Ollama/OpenAI function calling."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def openai_schema(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


class ToolRegistry:
    """Реестр инструментов агента."""

    def __init__(self, max_result_bytes: int = 8192):
        self._tools: Dict[str, Tool] = {}
        self.max_result_bytes = max_result_bytes

    def register(self, tool: Tool):
        if tool.name in self._tools:
            raise ValueError(f"инструмент уже зарегистрирован: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def add(self, name: str, description: str, parameters: Dict[str, Any],
            handler: Callable[..., Any], idempotent: bool = True) -> Tool:
        return self.register(Tool(name=name, description=description,
                                  parameters=parameters, handler=handler,
                                  idempotent=idempotent))

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        """Схемы для Ollama."""
        return [t.schema() for t in self._tools.values()]

    def openai_schemas(self) -> List[Dict[str, Any]]:
        return [t.openai_schema() for t in self._tools.values()]

    def call(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        """
        Вызов инструмента. Исключения превращаются в ToolResult(ok=False) -
        модель получает ошибку и может исправиться.
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                ok=False,
                error=(f"неизвестный инструмент: {name}. Доступные: "
                       f"{', '.join(self.names())}"))
        if not isinstance(arguments, dict):
            return ToolResult(ok=False,
                              error="аргументы должны быть объектом JSON")
        t0 = time.perf_counter()
        try:
            raw = tool.handler(**arguments)
            dt = (time.perf_counter() - t0) * 1000
            if isinstance(raw, ToolResult):
                raw.meta.setdefault("duration_ms", round(dt, 2))
                return raw
            # обрезка длинного результата
            text = raw if isinstance(raw, str) else json.dumps(
                raw, ensure_ascii=False, default=str)
            truncated = False
            if len(text.encode("utf-8")) > self.max_result_bytes:
                text = _truncate_bytes(text, self.max_result_bytes)
                truncated = True
            return ToolResult(ok=True, result=text, truncated=truncated,
                              meta={"duration_ms": round(dt, 2),
                                    "tool": name})
        except TypeError as e:
            # неверные аргументы -> модельу
            return ToolResult(
                ok=False,
                error=(f"неверные аргументы для {name}: {e}. "
                       f"Ожидаемая схема: "
                       f"{json.dumps(tool.parameters, ensure_ascii=False)}"),
                meta={"tool": name})
        except Exception as e:
            dt = (time.perf_counter() - t0) * 1000
            return ToolResult(ok=False,
                              error=f"{type(e).__name__}: {e}",
                              meta={"tool": name,
                                    "duration_ms": round(dt, 2)})


def _truncate_bytes(text: str, limit: int) -> str:
    """Обрезка по байтам с корректной границей UTF-8."""
    data = text.encode("utf-8")[:limit]
    try:
        s = data.decode("utf-8", errors="ignore")
    except Exception:
        s = data.decode("utf-8", errors="replace")
    return s + f"\n...[обрезано, лимит {limit} байт]"
