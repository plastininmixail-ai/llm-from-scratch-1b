"""
ЗАПРЕЩЁННЫЙ ПОДХОД (заученные ответы), НЕ ПОДКЛЮЧАТЬ.

Копия inference/knowledge_base.py (KnowledgeBase: 120 шаблонных записей,
совпадение по exact / substring / fuzzy).

Почему запрещено: ответ выбирается НЕ моделью, а поиском по шаблону
(TZ_AGENT_v1.md, п.1 "Решает модель, не регуляки").

Почему это КОПИЯ, а не перенос: оригинал inference/knowledge_base.py
импортируется неактивными ботами (bridge_bot, english_bot,
telegram_bot) и скриптами scripts/. Он остаётся на месте, чтобы их
не сломать, но в НОВУЮ архитектуру (osa_agent) не входит.

Рабочий код из legacy/ НЕ импортирует.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional


class KnowledgeBase:
    def __init__(self, jsonl_path: Path):
        self.entries: list[tuple[str, str]] = []
        self.normalized: list[tuple[str, str]] = []
        if jsonl_path.exists():
            with jsonl_path.open(encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    prompt = d["prompt"]
                    response = d["response"]
                    self.entries.append((prompt, response))
                    # нормализованная форма
                    norm = self._normalize(prompt)
                    self.normalized.append((norm, response))

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text.lower().strip())

    def lookup(self, query: str) -> Optional[str]:
        """Точное совпадение, затем substring, затем fuzzy."""
        norm = self._normalize(query)
        for p, r in self.entries:
            if self._normalize(p) == norm:
                return r
        for p, r in self.normalized:
            if norm and norm in p:
                return r
        # fuzzy: общее слово
        qwords = set(norm.split())
        best, best_score = None, 0
        for p, r in self.normalized:
            pwords = set(p.split())
            if not pwords:
                continue
            score = len(qwords & pwords) / len(qwords | pwords)
            if score > best_score:
                best, best_score = r, score
        return best if best_score > 0.3 else None


if __name__ == "__main__":
    kb = KnowledgeBase(Path("data/chat_school_ru.jsonl"))
    print(f"KnowledgeBase записей: {len(kb.entries)}")
