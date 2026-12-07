"""
osa_agent - фреймворк агента («руки») ОСА.

Пример:
    from osa_agent import Agent, load_config
    cfg = load_config()
    agent = Agent(cfg)
    res = agent.run("Посчитай 2+2")
    print(res.final_text)
"""
from pathlib import Path
from typing import Optional

from .agent.logging import AgentLogger
from .agent.loop import AgentLoop, AgentResult
from .agent.prompts import build_history_messages, system_message
from .backends.base import ChatResponse, ModelBackend, ToolCall
from .backends.ollama import OllamaBackend
from .backends.openai_compat import OpenAICompatBackend, load_env_value
from .config import ENV_FILE, Config, load_config
from .memory.store import MemoryStore
from .tools import build_registry
from .tools.registry import ToolRegistry, ToolResult

__version__ = "0.1.0"


def make_backend(cfg: Config) -> ModelBackend:
    """Создаёт бэкенд по конфигурации."""
    if cfg.backend.kind == "openai":
        key = load_env_value(cfg.backend.api_key_env, ENV_FILE)
        return OpenAICompatBackend(api_base=cfg.backend.api_base,
                                   model=cfg.backend.model,
                                   api_key=key,
                                   timeout_s=cfg.backend.timeout_s)
    return OllamaBackend(host=cfg.backend.host,
                          model=cfg.backend.model,
                          timeout_s=cfg.backend.timeout_s,
                          num_ctx=cfg.backend.num_ctx,
                          think=cfg.backend.think,
                          keep_alive=cfg.backend.keep_alive)


class Agent:
    """Фреймворк агента: бэкенд + реестр + цикл + память."""

    def __init__(self, cfg: Config = None, session: str = "default",
                 backend: ModelBackend = None,
                 store: MemoryStore = None):
        self.cfg = cfg or load_config()
        self.session = session
        self.backend = backend or make_backend(self.cfg)
        self.store = store if store is not None else MemoryStore(
            self.cfg.memory_db)
        self.logger = AgentLogger(self.cfg.log_dir, session=session)
        self._registry_session = None
        self.registry = self._build_registry(session)
        self.loop = AgentLoop(
            backend=self.backend, registry=self.registry, logger=self.logger,
            max_tool_steps=self.cfg.limits.max_tool_steps,
            max_repeat_same_call=self.cfg.limits.max_repeat_same_call,
            total_timeout_s=self.cfg.limits.total_timeout_s,
            max_history_messages=self.cfg.limits.max_history_messages,
            temperature=self.cfg.backend.temperature,
            max_tokens=self.cfg.limits.max_tokens)

    # ---------- реестр инструментов ----------
    def _build_registry(self, session: str) -> ToolRegistry:
        """Строит реестр. Память привязана к session (чат/диалог)."""
        reg = build_registry(self.cfg, store=self.store, session=session)
        self._registry_session = session
        return reg

    def _registry_for(self, session: str) -> ToolRegistry:
        """
        Реестр для конкретной сессии.

        Инструменты памяти привязаны к session на момент построения
        реестра (memory_save пишет в сессию). Поэтому при смене
        сессии (например, другой chat_id в Telegram) реестр
        перестраивается - иначе заметки чата A попадали бы в чат B.
        """
        if self._registry_session != session:
            self.registry = self._build_registry(session)
            self.loop.registry = self.registry
        return self.registry

    # ---------- публичное API ----------
    def run(self, message: str, session: Optional[str] = None
            ) -> AgentResult:
        """
        Один запрос к агенту.

        Ф (msg_029): в модель уходят СИСТЕМНЫЙ ПРОМПТ и ИСТОРИЯ диалога.
        Раньше extra_messages не передавался вообще - модель видела
        только текущий вопрос, из-за чего теряла контекст («в градусах»
        после вопроса про тангенс).
        """
        sess = session or self.session
        self._registry_for(sess)

        # 1) история ДО добавления текущего сообщения
        extra = []
        if self.cfg.limits.use_history:
            # limit считается в ЗАПИСЯХ (репликах), а history_turns -
            # в ПАРАХ «вопрос-ответ». Поэтому берём вдвое больше записей.
            hist = self.store.history(
                sess, limit=self.cfg.limits.history_turns * 2)
            extra = build_history_messages(
                hist, max_turns=self.cfg.limits.history_turns)

        # 2) системный промпт - всегда первым сообщением
        sys_msg = system_message(message)
        extra = [sys_msg] + extra

        self.store.add_message(sess, "user", message)
        res = self.loop.run(message, session=sess, extra_messages=extra)
        # Ф (msg_029): сохраняем вызовы инструментов с результатами,
        # чтобы в истории был виден полный ход (вопрос -> вызов ->
        # результат -> ответ). Без этого модель копировала из истории
        # паттерн «ответ сразу, без инструмента» и переставала
        # вызывать calculator в последующих вопросах.
        calls = []
        for tc in (res.tool_calls or []):
            if not isinstance(tc, dict):
                continue
            calls.append({
                "id": tc.get("id") or f"c{len(calls)}",
                "name": tc.get("tool") or tc.get("name") or "tool",
                "arguments": tc.get("arguments") or {},
                "result": tc.get("result") or "",
            })
        self.store.add_message(sess, "assistant", res.final_text,
                               meta={"steps": res.steps,
                                     "stop_reason": res.stop_reason,
                                     "calls": calls})
        return res

    def tools(self):
        return self.registry.names()

    def schemas(self):
        return self.registry.schemas()

    def history(self, session: Optional[str] = None, limit: int = 50):
        return self.store.history(session or self.session, limit=limit)

    def remember(self, content: str, kind: str = "fact"):
        return self.store.save_note(content, session=self.session, kind=kind)

    def recall(self, query: str, limit: int = 5):
        return self.store.search_notes(query, limit=limit)

    def forget(self, query=None, note_id=None):
        return self.store.forget(note_id=note_id, query=query)


__all__ = [
    "Agent", "AgentResult", "AgentLoop", "AgentLogger",
    "Config", "load_config", "MemoryStore", "ToolRegistry", "ToolResult",
    "ChatResponse", "ModelBackend", "ToolCall",
    "OllamaBackend", "OpenAICompatBackend", "build_registry", "make_backend",
]
