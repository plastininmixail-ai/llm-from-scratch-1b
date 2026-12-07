"""
Инструменты памяти (А4): memory_save / memory_search / forget.

Привязаны к экземпляру MemoryStore (память между сессиями).
"""
from typing import Any, Dict, Optional

from ..memory.store import MemoryStore
from .registry import ToolResult

MEMORY_SAVE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "content": {
            "type": "string",
            "description": ("Факт, который нужно запомнить. Пиши "
                            "самодостаточное утверждение, чтобы его можно "
                            "было найти позже."),
        },
        "kind": {
            "type": "string",
            "description": ("Тип записи: fact (факт), preference "
                            "(предпочтение пользователя), note "
                            "(заметка)."),
            "enum": ["fact", "preference", "note"],
            "default": "fact",
        },
    },
    "required": ["content"],
    "additionalProperties": False,
}

MEMORY_SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Что нужно найти в памяти.",
        },
        "limit": {
            "type": "integer",
            "description": "Сколько записей вернуть (1..20).",
            "minimum": 1, "maximum": 20, "default": 5,
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

FORGET_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": ("Текст записи, которую нужно удалить. Если не "
                            "указан - удалить все записи. Чтобы удалить "
                            "всё, можно передать '*'."),
        },
        "note_id": {
            "type": "integer",
            "description": "ID конкретной записи для удаления.",
        },
    },
    "required": [],
    "additionalProperties": False,
}


def make_memory_tools(store: MemoryStore, session: Optional[str] = None):
    """Создаёт обработчики памяти, привязанные к store и session."""

    def memory_save(content: str, kind: str = "fact") -> ToolResult:
        try:
            rec = store.save_note(content, session=session, kind=kind)
        except Exception as e:
            return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
        return ToolResult(ok=True,
                          result={"id": rec["id"], "kind": rec["kind"],
                                  "content": rec["content"]},
                          meta={"tool": "memory_save"})

    def memory_search(query: str, limit: int = 5) -> ToolResult:
        try:
            rows = store.search_notes(query, limit=limit)
        except Exception as e:
            return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
        out = [{"id": r["id"], "content": r["content"], "kind": r["kind"],
                "created": r["created"]} for r in rows]
        return ToolResult(ok=True, result=out,
                          meta={"tool": "memory_search", "count": len(out)})

    def forget(query: Optional[str] = None,
               note_id: Optional[int] = None) -> ToolResult:
        try:
            res = store.forget(note_id=note_id, query=query)
        except Exception as e:
            return ToolResult(ok=False, error=f"{type(e).__name__}: {e}")
        return ToolResult(ok=True, result=res,
                          meta={"tool": "forget"})

    return memory_save, memory_search, forget
