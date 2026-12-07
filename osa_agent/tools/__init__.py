"""
Сборка реестра инструментов osa_agent.

Здесь НЕТ регулярок для выбора инструмента - только регистрация схем
и обработчиков. Выбор инструмента делает модель (function calling).
"""
from pathlib import Path
from typing import Optional

from ..memory.store import MemoryStore
from .calculator import CALCULATOR_SCHEMA, calculator
from .memory import (FORGET_SCHEMA, MEMORY_SAVE_SCHEMA,
                     MEMORY_SEARCH_SCHEMA, make_memory_tools)
from .registry import ToolRegistry
from .run_python_tool import RUN_PYTHON_SCHEMA, run_python
from .web import FETCH_PAGE_SCHEMA, WEB_SEARCH_SCHEMA, fetch_page, web_search
from .wiki import (WIKI_PAGE_SCHEMA, WIKI_SEARCH_SCHEMA, wiki_page,
                   wiki_search)


def build_registry(cfg,
                   store: Optional[MemoryStore] = None,
                   session: Optional[str] = None) -> ToolRegistry:
    """
    Полный реестр инструментов.

    ПОРЯДОК ИНСТРУМЕНТОВ ВАЖЕН (см. А6): у Qwen3 8B длинное описание
    первого инструмента с примерами вызовов (cos(radians(50))) ломает
    NATIVE function calling - модель начинает писать вызов инструмента
    обычным текстом вместо tool_calls. Поэтому calculator регистрируется
    ПОСЛЕДНИМ, а подробное правило про радианы живёт в описании
    ПАРАМЕТРА expression (там native calling не ломается).
    """
    reg = ToolRegistry(max_result_bytes=cfg.limits.max_result_bytes)

    # --- web ---
    reg.add(name="web_search",
            description="Поиск в интернете. Возвращает список источников "
                        "(заголовок, URL, фрагмент).",
            parameters=WEB_SEARCH_SCHEMA,
            handler=web_search)
    reg.add(name="fetch_page",
            description="Загрузить страницу по URL и вернуть её текст. "
                        "Внутренние адреса запрещены.",
            parameters=FETCH_PAGE_SCHEMA,
            handler=fetch_page)

    # --- wiki ---
    reg.add(name="wiki_search",
            description="Найти статьи Википедии по запросу.",
            parameters=WIKI_SEARCH_SCHEMA,
            handler=lambda query, limit=5: wiki_search(
                query, limit=limit, summaries_path=cfg.wiki_summaries))
    reg.add(name="wiki_page",
            description="Получить текст статьи Википедии по названию.",
            parameters=WIKI_PAGE_SCHEMA,
            handler=lambda title: wiki_page(
                title, summaries_path=cfg.wiki_summaries))

    # --- память ---
    if store is not None:
        m_save, m_search, m_forget = make_memory_tools(store, session)
        reg.add(name="memory_save",
                description="Запомнить факт или предпочтение пользователя "
                            "на будущее.",
                parameters=MEMORY_SAVE_SCHEMA, handler=m_save)
        reg.add(name="memory_search",
                description="Найти сохранённые факты по запросу.",
                parameters=MEMORY_SEARCH_SCHEMA, handler=m_search)
        reg.add(name="forget",
                description="Забыть сохранённые записи (по тексту или id).",
                parameters=FORGET_SCHEMA, handler=m_forget)

    # --- run_python (песочница А1: WSL2 + bubblewrap) ---
    reg.add(name="run_python",
            description=("Выполнить Python-код в изолированной Linux-"
                         "песочнице (WSL2 + bubblewrap). Ограничения: "
                         "512 МБ памяти, 10 с CPU, 15 с wall, до 32 "
                         "процессов, файл до 16 МБ, вывод до 64 КБ. "
                         "Нет сети, нет доступа к файлам хоста, "
                         "переменные окружения не передаются. "
                         "Результат нужно ПЕЧАТАТЬ через print(), иначе "
                         "stdout будет пустым."),
            parameters=RUN_PYTHON_SCHEMA,
            handler=run_python)

    # --- calculator ПОСЛЕДНИМ (см. докстринг build_registry) ---
    reg.add(name="calculator",
            description=(
                "Вычислить арифметическое выражение "
                "(+ - * / // % **, скобки, sqrt, log, exp, sin/cos/tan, "
                "abs, round, factorial, gcd, min/max/sum, "
                "pi, e, tau, radians, degrees). "
                "sin/cos/tan принимают РАДИАНЫ: для угла в градусах пиши "
                "cos(radians(50)), а не cos(50); обратные asin/acos/atan "
                "дают радианы - для градусов используй degrees(asin(0.5))."),
            parameters=CALCULATOR_SCHEMA,
            handler=calculator)

    return reg


__all__ = ["build_registry"]
