"""
Тонкий клиент бота к агенту osa_agent (А5).

Путь ответа:
    сообщение -> Agent.run() -> Qwen3 8B (Ollama) + инструменты реестра
    (calculator, run_python через песочницу А1, web_search, wiki_*,
    memory_save/memory_search/forget) -> ответ модели

ЗАПРЕЩЕНО (ТЗ, раздел 6):
  - _try_hardcoded / _try_smalltalk / KnowledgeBase - заученные ответы.
    Код перенесён в legacy/ (шапка «ЗАПРЕЩЁННЫЙ ПОДХОД»).
  - Любой regex, выбирающий ответ или инструмент.

Память (А4): история по chat_id (session = f"chat_{chat_id}"),
команда «забудь» работает через инструмент forget.

Безопасность:
  - токен ТОЛЬКО из .env (BOT_TOKEN). В коде токена нет.
  - ответы и логи без секретов.
  - длинные ответы режутся под лимит Telegram (4096 символов).
  - если агент/Ollama недоступны - честное сообщение об ошибке,
    НЕ заготовленный ответ.
"""
import asyncio
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

# Лимит Telegram на одно сообщение
TELEGRAM_LIMIT = 4096
# Запас под служебный суффикс
SAFE_LIMIT = TELEGRAM_LIMIT - 200


def _read_token(env_file: Path) -> str:
    """Читает BOT_TOKEN из .env. Токен НЕ логируется."""
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("BOT_TOKEN="):
                val = line.split("=", 1)[1].strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                    val = val[1:-1]
                return val.strip()
    except OSError:
        pass
    # запасной путь - переменная окружения
    return (os.environ.get("BOT_TOKEN") or "").strip()


def token_is_placeholder(token: str) -> bool:
    """Заглушка токена? (***, xxx, пусто, слишком короткий)"""
    if not token:
        return True
    t = token.strip()
    if set(t) <= {"*", "x", "X", "#", "?"}:
        return True
    if t.lower() in {"placeholder", "token", "your_token", "changeme"}:
        return True
    if len(t) < 20:
        return True
    # реальный токен Telegram: "<id>:<secret>"
    return ":" not in t


def clip(text: str, limit: int = SAFE_LIMIT) -> str:
    """Режет ответ под лимит Telegram."""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # не режем слово пополам
    sp = cut.rfind(" ")
    if sp > limit // 2:
        cut = cut[:sp]
    return cut + "\n\n[ответ обрезан из-за лимита Telegram]"


class AgentClient:
    """
    Обёртка над osa_agent.Agent для Telegram-бота.

    Агент создаётся ОДИН раз и переиспользуется (в нём кэш памяти,
    логгер и бэкенд). Сессия = chat_id, поэтому история диалога
    раздельна по чатам.
    """

    def __init__(self, project_dir: Path, session_for_chat=None):
        self.project_dir = Path(project_dir)
        self._agent = None
        self._sessions: Dict[str, str] = {}
        # по умолчанию session = chat_id
        self.session_for_chat = session_for_chat or (
            lambda chat_id: f"chat_{chat_id}")

    # ---------- ленивая инициализация ----------
    def _get_agent(self):
        if self._agent is None:
            from osa_agent import Agent, load_config
            cfg = load_config()
            self._agent = Agent(cfg, session="default")
        return self._agent

    def session_for(self, chat_id: Any) -> str:
        key = str(chat_id)
        if key not in self._sessions:
            self._sessions[key] = self.session_for_chat(key)
        return self._sessions[key]

    # ---------- основной вызов ----------
    async def answer(self, user_text: str, chat_id: Any = 0,
                     timeout_s: float = 180.0) -> Dict[str, Any]:
        """
        Отвечает на сообщение через агента (async - вызывается из handler).

        Возвращает:
            {ok, text, error, stop_reason, steps, tools_used, elapsed}
        """
        t0 = time.time()
        session = self.session_for(chat_id)
        try:
            agent = self._get_agent()
        except Exception as e:
            return {
                "ok": False,
                "text": (f"Агент недоступен: {type(e).__name__}: {e}\n"
                         f"Попробуйте позже."),
                "error": f"agent_init_failed: {type(e).__name__}: {e}",
                "stop_reason": "agent_init_failed",
                "steps": 0, "tools_used": [], "elapsed": 0.0,
            }

        try:
            res = await await_run(agent, user_text, session, timeout_s)
        except Exception as e:
            return {
                "ok": False,
                "text": (f"Не удалось получить ответ: {type(e).__name__}: {e}\n"
                         f"Попробуйте повторить сообщение."),
                "error": f"{type(e).__name__}: {e}",
                "stop_reason": "exception",
                "steps": 0, "tools_used": [], "elapsed": 0.0,
            }

        elapsed = time.time() - t0
        tools = []
        for tc in (res.tool_calls or []):
            if isinstance(tc, dict):
                tools.append(str(tc.get("name") or tc.get("tool") or "?"))

        text = res.final_text or ""
        if not res.ok or not text.strip():
            err = res.error or "модель не вернула ответ"
            text = (f"Не удалось получить ответ: {err}\n"
                    f"Попробуйте переформулировать вопрос.")

        return {
            "ok": bool(res.ok) and bool(text.strip()),
            "text": clip(text),
            "error": res.error or "",
            "stop_reason": res.stop_reason,
            "steps": res.steps,
            "tools_used": tools,
            "elapsed": elapsed,
        }


    # ---------- синхронная обёртка (для тестов и CLI) ----------
    def answer_sync(self, user_text: str, chat_id: Any = 0,
                    timeout_s: float = 180.0) -> Dict[str, Any]:
        """Синхронный вызов answer() - для тестов и вне event loop."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            # уже внутри event loop - выполняем блокирующе в потоке
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=1) as ex:
                return ex.submit(
                    lambda: asyncio.run(
                        self.answer(user_text, chat_id, timeout_s))
                ).result()
        return asyncio.run(self.answer(user_text, chat_id, timeout_s))


async def await_run(agent, user_text: str, session: str, timeout_s: float):
    """Запускает agent.run() в отдельном потоке с таймаутом."""
    loop = asyncio.get_running_loop()

    def _run():
        return agent.run(user_text, session=session)

    try:
        return await asyncio.wait_for(
            loop.run_in_executor(None, _run), timeout=timeout_s)
    except asyncio.TimeoutError:
        class _T:
            ok = False
            final_text = ""
            error = f"превышен лимит времени {timeout_s:.0f} с"
            stop_reason = "timeout"
            steps = 0
            tool_calls = []
        return _T()
