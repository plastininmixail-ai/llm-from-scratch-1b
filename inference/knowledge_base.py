"""
Knowledge Base для stoicism-бота.

Хранит вопрос → правильные ответы. При запросе:
1. Ищем похожий вопрос (exact match + fuzzy)
2. Возвращаем лучший ответ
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

    @staticmethod
    def _normalize(text: str) -> str:
        """Lowercase, убрать знаки препинания, схлопнуть пробелы."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        text = re.sub(r"\s+", " ", text)
        return text

    def find(self, query: str, threshold: float = 0.5) -> Optional[str]:
        """Найти лучший ответ. Сначала exact, потом fuzzy (word overlap)."""
        q_norm = self._normalize(query)

        # 1) Exact match
        for prompt, response in self.entries:
            if self._normalize(prompt) == q_norm:
                return response

        # 2) Substring match
        for prompt, response in self.entries:
            if q_norm in self._normalize(prompt) or self._normalize(prompt) in q_norm:
                return response

        # 3) Word overlap
        q_words = set(q_norm.split())
        if not q_words:
            return None
        best_score = 0
        best_response = None
        for prompt, response in self.normalized:
            p_words = set(prompt.split())
            if not p_words:
                continue
            overlap = len(q_words & p_words) / len(q_words | p_words)
            if overlap > best_score and overlap >= threshold:
                best_score = overlap
                best_response = response
        return best_response


if __name__ == "__main__":
    # Тест
    kb = KnowledgeBase(Path("data/chat_school_ru.jsonl"))
    test_qs = [
        "Что такое существительное?",
        "Что такое глагол?",
        "Кто написал Войну и мир?",
        "Как стать лучше?",  # не в базе
    ]
    for q in test_qs:
        ans = kb.find(q)
        print(f"Q: {q}")
        print(f"A: {ans[:100] if ans else 'NOT FOUND'}...")
        print()