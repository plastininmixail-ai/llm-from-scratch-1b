"""
Интерфейс ModelBackend (TZ_AGENT_v1, принцип 2: сменная модель).

Один интерфейс для:
  - Qwen в Ollama (нативные tools)
  - своя модель ОСА в llama.cpp-сервере (OpenAI-совместимый /v1/chat/completions)
  - узел улья (реализация того же интерфейса)
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ToolCall:
    """Запрос модели на вызов инструмента."""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class ChatResponse:
    """Ответ модели."""
    content: str = ""
    tool_calls: List[ToolCall] = None
    raw: Dict[str, Any] = None
    finish_reason: str = ""
    error: str = None

    def __post_init__(self):
        if self.tool_calls is None:
            self.tool_calls = []

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


class ModelBackend:
    """Базовый интерфейс бэкенда."""

    name = "base"

    def chat(self, messages: List[Dict[str, Any]],
             tools: Optional[List[Dict[str, Any]]] = None,
             temperature: float = 0.0,
             max_tokens: int = 1024) -> ChatResponse:
        raise NotImplementedError

    def available(self) -> bool:
        """Доступен ли бэкенд сейчас."""
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"backend": self.name}


def message_assistant_tool_calls(content: str,
                                 tool_calls: List[ToolCall]) -> Dict[str, Any]:
    """Сборка assistant-сообщения с вызовами инструментов (Ollama-формат)."""
    return {
        "role": "assistant",
        "content": content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": tc.arguments,
                },
            }
            for tc in tool_calls
        ],
    }


def message_tool_result(tool_call_id: str, name: str,
                        content: str) -> Dict[str, Any]:
    """Сборка tool-сообщения с результатом."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
    }
