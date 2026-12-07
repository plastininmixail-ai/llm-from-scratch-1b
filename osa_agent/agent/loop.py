"""
Цикл агента (А2, TZ_AGENT_v1 п.2).

Сообщения -> модель (с tools) -> если tool_calls, выполнить ->
добавить результаты -> снова модель -> ... до финального ответа.

Лимиты:
  - ≤ 8 шагов инструментов на запрос
  - общий таймаут
  - защита от повторения одного и того же вызова (3 одинаковых подряд -> стоп)

Секреты не попадают в контекст модели: в сообщения идут только
результаты инструментов (обрезанные).
"""
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ..backends.base import (ChatResponse, ModelBackend,
                             message_assistant_tool_calls,
                             message_tool_result)
from ..tools.registry import ToolRegistry
from .logging import AgentLogger


@dataclass
class AgentResult:
    """Итог работы агента."""
    ok: bool
    final_text: str = ""
    steps: int = 0
    stop_reason: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    error: str = None
    duration_ms: float = 0.0

    def to_json(self) -> str:
        return json.dumps({
            "ok": self.ok,
            "final_text": self.final_text,
            "steps": self.steps,
            "stop_reason": self.stop_reason,
            "tool_calls": self.tool_calls,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
        }, ensure_ascii=False, default=str, indent=2)


class AgentLoop:
    """Цикл агента с лимитами."""

    def __init__(self, backend: ModelBackend, registry: ToolRegistry,
                 logger: AgentLogger,
                 max_tool_steps: int = 8,
                 max_repeat_same_call: int = 3,
                 total_timeout_s: float = 120.0,
                 max_history_messages: int = 40,
                 temperature: float = 0.0,
                 max_tokens: int = 1024):
        self.backend = backend
        self.registry = registry
        self.logger = logger
        self.max_tool_steps = max_tool_steps
        self.max_repeat_same_call = max_repeat_same_call
        self.total_timeout_s = total_timeout_s
        self.max_history_messages = max_history_messages
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call_key(self, name: str, arguments: Dict[str, Any]) -> str:
        """Ключ для обнаружения повторов: имя + канониные аргументы."""
        try:
            args = json.dumps(arguments, sort_keys=True, ensure_ascii=False,
                              default=str)
        except Exception:
            args = str(arguments)
        return f"{name}:{args}"

    def run(self, user_message: str,
            session: Optional[str] = None,
            extra_messages: Optional[List[Dict[str, Any]]] = None
            ) -> AgentResult:
        t_start = time.perf_counter()
        messages: List[Dict[str, Any]] = []
        if extra_messages:
            messages.extend(extra_messages)
        messages.append({"role": "user", "content": user_message})

        schemas = self.registry.schemas()
        calls_made: List[Dict[str, Any]] = []
        last_key = None
        repeat_count = 0
        steps = 0
        stop_reason = "final"

        while True:
            # --- проверка общего таймаута ---
            elapsed = time.perf_counter() - t_start
            if elapsed > self.total_timeout_s:
                stop_reason = "timeout"
                self.logger.log_stop("timeout",
                                     steps=steps,
                                     elapsed_s=round(elapsed, 2))
                return AgentResult(ok=False,
                                   final_text=self._last_text(messages),
                                   steps=steps, stop_reason=stop_reason,
                                   tool_calls=calls_made, messages=messages,
                                   error=f"превышен общий таймаут "
                                         f"{self.total_timeout_s} с",
                                   duration_ms=(time.perf_counter()
                                                - t_start) * 1000)

            # --- ограничение истории ---
            if len(messages) > self.max_history_messages:
                messages = messages[-self.max_history_messages:]

            # --- вызов модели ---
            t0 = time.perf_counter()
            resp: ChatResponse = self.backend.chat(
                messages, tools=schemas, temperature=self.temperature,
                max_tokens=self.max_tokens)
            dt = (time.perf_counter() - t0) * 1000
            self.logger.log_model_call(
                model=getattr(self.backend, "model", self.backend.name),
                messages_count=len(messages), tools_count=len(schemas),
                duration_ms=dt, has_tool_calls=resp.has_tool_calls,
                error=resp.error)

            if resp.error:
                self.logger.log_stop("model_error", error=resp.error)
                return AgentResult(ok=False,
                                   final_text=self._last_text(messages),
                                   steps=steps, stop_reason="model_error",
                                   tool_calls=calls_made, messages=messages,
                                   error=resp.error,
                                   duration_ms=(time.perf_counter()
                                                - t_start) * 1000)

            if not resp.has_tool_calls:
                messages.append({"role": "assistant",
                                 "content": resp.content or ""})
                stop_reason = "final"
                self.logger.log_stop("final", steps=steps)
                return AgentResult(ok=True,
                                   final_text=resp.content or "",
                                   steps=steps, stop_reason=stop_reason,
                                   tool_calls=calls_made, messages=messages,
                                   duration_ms=(time.perf_counter()
                                                - t_start) * 1000)

            # --- лимит шагов ---
            if steps >= self.max_tool_steps:
                stop_reason = "max_steps"
                self.logger.log_stop("max_steps", steps=steps)
                return AgentResult(
                    ok=False,
                    final_text=("Достигнут лимит шагов инструментов "
                                f"({self.max_tool_steps})."),
                    steps=steps, stop_reason=stop_reason,
                    tool_calls=calls_made, messages=messages,
                    error=f"превышен лимит шагов инструментов "
                          f"({self.max_tool_steps})",
                    duration_ms=(time.perf_counter() - t_start) * 1000)

            # --- добавляем assistant-сообщение с вызовами ---
            messages.append(message_assistant_tool_calls(resp.content,
                                                         resp.tool_calls))

            for tc in resp.tool_calls:
                # Проверка лимита шагов ВНУТРИ пачки: модель может вернуть
                # несколько tool_calls одним ответом, и все они должны
                # учитываться в лимите.
                if steps >= self.max_tool_steps:
                    stop_reason = "max_steps"
                    self.logger.log_stop("max_steps", steps=steps)
                    return AgentResult(
                        ok=False,
                        final_text=("Достигнут лимит шагов инструментов "
                                    f"({self.max_tool_steps})."),
                        steps=steps, stop_reason=stop_reason,
                        tool_calls=calls_made, messages=messages,
                        error=f"превышен лимит шагов инструментов "
                              f"({self.max_tool_steps})",
                        duration_ms=(time.perf_counter() - t_start) * 1000)

                steps += 1
                key = self._call_key(tc.name, tc.arguments)
                if key == last_key:
                    repeat_count += 1
                else:
                    repeat_count = 1
                    last_key = key

                if repeat_count > self.max_repeat_same_call:
                    stop_reason = "repeat_loop"
                    self.logger.log_stop("repeat_loop", tool=tc.name,
                                         steps=steps)
                    return AgentResult(
                        ok=False,
                        final_text=("Обнаружен повтор одного и того же "
                                    "вызова инструмента - остановка."),
                        steps=steps, stop_reason=stop_reason,
                        tool_calls=calls_made, messages=messages,
                        error=f"повторяющийся вызов: {tc.name}",
                        duration_ms=(time.perf_counter() - t_start) * 1000)

                # --- исполнение инструмента ---
                t1 = time.perf_counter()
                tres = self.registry.call(tc.name, tc.arguments)
                dt1 = (time.perf_counter() - t1) * 1000
                size = len(tres.to_model_text().encode("utf-8"))
                self.logger.log_tool_call(
                    tool=tc.name, arguments=tc.arguments,
                    duration_ms=dt1, ok=tres.ok, result_size=size,
                    error=tres.error, truncated=tres.truncated)
                calls_made.append({
                    "step": steps, "tool": tc.name,
                    "arguments": tc.arguments, "ok": tres.ok,
                    "duration_ms": round(dt1, 2), "result_size": size,
                    "error": tres.error, "truncated": tres.truncated,
                    # Ф (msg_029): id и результат вызова - чтобы
                    # сохранить полную структуру хода в истории.
                    "id": tc.id, "result": tres.to_model_text(),
                })
                messages.append(message_tool_result(
                    tc.id, tc.name, tres.to_model_text()))

    @staticmethod
    def _last_text(messages: List[Dict[str, Any]]) -> str:
        for m in reversed(messages):
            if m.get("role") == "assistant" and m.get("content"):
                return m["content"]
        return ""
