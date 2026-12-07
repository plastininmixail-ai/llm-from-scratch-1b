"""
Приёмка А4: память между сессиями + проверка запрета регулярок.

Проверяем:
  1. Агент сам сохраняет факт (memory_save)
  2. НОВАЯ сессия (новый экземпляр Agent, та же БД) - факт находится
  3. Агент находит сохранённый факт (memory_search)
  4. "забудь" удаляет
  5. В коде osa_agent НЕТ регулярок для выбора инструмента/ответа

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/test_a4_memory.py
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from osa_agent import Agent, load_config
from osa_agent.memory.store import MemoryStore

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append((name, detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" +
          (f"  ({detail})" if detail else ""))
    return cond


print("=" * 80)
print("А4-1. Агент сохраняет факт")
print("=" * 80)
tmp = Path(tempfile.mkdtemp())
cfg = load_config()
cfg.memory_db = tmp / "memory.sqlite3"
cfg.log_dir = tmp / "logs"

SECRET_FACT = ("Мой любимый цвет тёмно-синий, а рабочий псевдоним "
               "в сети — Мурец")

agent = Agent(cfg, session="s1")
res = agent.run(f"Запомни: {SECRET_FACT}")
used = [tc["tool"] for tc in res.tool_calls]
check("агент вызвал memory_save", "memory_save" in used, str(used))

store = MemoryStore(cfg.memory_db)
notes = store.list_notes()
check("факт записан в БД", len(notes) >= 1, f"записей {len(notes)}")
found_direct = store.search_notes("тёмно-синий")
check("факт находится прямым поиском", bool(found_direct),
      str(len(found_direct)))

print()
print("=" * 80)
print("А4-2. НОВАЯ СЕССИЯ (новый Agent, та же БД) - факт доступен")
print("=" * 80)
agent2 = Agent(cfg, session="s2")
res2 = agent2.run("Какой мой любимый цвет и какой у меня рабочий псевдоним?")
used2 = [tc["tool"] for tc in res2.tool_calls]
check("агент во второй сессии вызвал memory_search", "memory_search" in used2,
      str(used2))
text = res2.final_text.lower()
check("ответ содержит сохранённый факт",
      ("синий" in text) or ("тёмно-синий" in text)
      or ("мурец" in text), res2.final_text[:150])
print(f"     ответ: {res2.final_text[:220]}")

print()
print("=" * 80)
print("А4-3. «забудь» удаляет запись")
print("=" * 80)
res3 = agent2.run("Забудь всю информацию, которую ты сохранил обо мне.")
used3 = [tc["tool"] for tc in res3.tool_calls]
check("агент вызвал forget", "forget" in used3, str(used3))
store3 = MemoryStore(cfg.memory_db)
left = store3.count()
check("записей не осталось", left == 0, f"осталось {left}")

print()
print("=" * 80)
print("А4-4. Прямое API памяти: save -> новая сессия -> search -> forget")
print("=" * 80)
db = tmp / "direct.sqlite3"
s1 = MemoryStore(db)
s1.save_note("Пользователь работает по вторникам", session="x")
s2 = MemoryStore(db)
r = s2.search_notes("вторникам")
check("найдено в новом экземпляре магазина", bool(r),
      str(len(r)))
res_f = s2.forget(query="вторникам")
check("forget удалил", res_f["deleted"] >= 1, json.dumps(res_f))
check("после forget пусто", not MemoryStore(db).search_notes("вторникам"))

print()
print("=" * 80)
print("А4-5. ЗАПРЕТ РЕГУЛЯРОК: в коде osa_agent их нет")
print("=" * 80)
# Ищем подозрительные паттерны: keyword->tool маппинги, списки триггеров
SUSPICIOUS = [
    (r"if\s+.*\bin\s+\w*text\w*.*:\s*\n\s*\w+\s*=\s*[\"']\w+[\"']",
     "словарь: текст -> инструмент"),
    (r"keywords\s*=\s*\[", "список ключевых слов для выбора"),
    (r"if\s+[\"'].*[\"']\s+in\s+\w*_?lower\(\)", "проверка подстроки в тексте"),
    (r"HARDCODED", "захардкоженные ответы"),
    (r"SMALLTALK", "smalltalk-ответы"),
]
agent_dir = ROOT / "osa_agent"
py_files = [p for p in agent_dir.rglob("*.py")
            if ".venv" not in p.parts and "tests" not in p.parts]
print(f"  проверяем {len(py_files)} файлов в osa_agent/ (без .venv и tests)")
violations = []
for pat, label in SUSPICIOUS:
    rx = re.compile(pat)
    for p in py_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for m in rx.finditer(txt):
            line_no = txt[:m.start()].count("\n") + 1
            violations.append((label, p.relative_to(ROOT), line_no,
                               txt.splitlines()[line_no - 1].strip()[:80]))
if violations:
    for v in violations:
        print(f"    НАРУШЕНИЕ: {v[0]}  {v[1]}:{v[2]}  {v[3]}")
check("нет регулярок для выбора инструмента/ответа", not violations,
      f"нарушений {len(violations)}")

# Дополнительно: ищем любое упоминание старых регулярочных модулей
for bad in ("knowledge_base", "HARDCODED_ANSWERS", "SMALLTALK_ANSWERS",
            "osa_bot", "bridge_bot", "rag.py"):
    hits = []
    for p in py_files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        if bad in txt:
            hits.append(str(p.relative_to(ROOT)))
    check(f"нет ссылки на {bad}", not hits, str(hits))

print()
print("=" * 80)
print(f"ИТОГ А4: PASS {len(PASS)}, FAIL {len(FAIL)}")
print("=" * 80)
for n, d in FAIL:
    print(f"  FAIL: {n}  {d}")
sys.exit(1 if FAIL else 0)
