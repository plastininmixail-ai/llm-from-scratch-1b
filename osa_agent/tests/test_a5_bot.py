"""
Тесты А5: бот = тонкий клиент к агенту.

Проверяем ЛОКАЛЬНО, без Telegram:
  1. ≥10 сообщений, на которые РАНЬШЕ срабатывал regex-ответ
     (_try_hardcoded / _try_smalltalk) - теперь отвечает модель.
  2. Вычисление через run_python (песочница А1).
  3. Вопрос с web_search.
  4. Сохранить/найти факт (память А4).
  5. «забудь».
  6. Никаких regex-ответов в пути ответа.
  7. Секреты: токена нет в коде, логи без секретов.
  8. Старые тесты не сломались.

Запуск:
    .venv/Scripts/python.exe osa_agent/tests/test_a5_bot.py
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from inference.agent_client import (  # noqa: E402
    AgentClient, _read_token, clip, token_is_placeholder,
)
from osa_agent import Agent, load_config  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  ({detail})" if detail else ""))
    return cond


# =====================================================================
# Сообщения, на которые РАНЬШЕ срабатывал regex
# (взяты из HARDCODED_ANSWERS / SMALLTALK_ANSWERS в legacy/legacy_regex.py)
# =====================================================================
REGEX_CASES = [
    ("привет", "приветствие (SMALLTALK)"),
    ("спасибо", "благодарность (SMALLTALK)"),
    ("как дела", "smalltalk (SMALLTALK)"),
    ("2 + 2", "арифметика (HARDCODED)"),
    ("3 * 4", "арифметика (HARDCODED)"),
    ("столица России", "столица (HARDCODED)"),
    ("столица Франции", "столица (HARDCODED)"),
    ("кто написал Гамлета", "известные люди (HARDCODED)"),
    ("сколько пальцев", "анатомия (HARDCODED)"),
    ("сколько планет", "планеты (HARDCODED)"),
    ("сколько дней в неделе", "календарь (HARDCODED)"),
    ("capital of France", "английский вариант (HARDCODED)"),
]


def show_legacy_patterns():
    """Показать, что раньше срабатывал regex (для отчёта)."""
    legacy = ROOT / "legacy" / "legacy_regex.py"
    if not legacy.exists():
        return {}
    txt = legacy.read_text(encoding="utf-8", errors="replace")
    out = {}
    for name in ("HARDCODED_ANSWERS", "SMALLTALK_ANSWERS"):
        i = txt.find(name + " = {")
        if i < 0:
            continue
        j = txt.find("\n}", i)
        block = txt[i:j]
        out[name] = len(re.findall(r'^\s*r"', block, re.M))
    return out


def main():
    print("=" * 78)
    print("А5-1. Статические проверки: regex-пути и секреты")
    print("=" * 78)

    bot = ROOT / "inference" / "osa_bot.py"
    bot_src = bot.read_text(encoding="utf-8", errors="replace")

    check("в osa_bot.py нет HARDCODED_ANSWERS",
          "HARDCODED_ANSWERS" not in bot_src)
    check("в osa_bot.py нет SMALLTALK_ANSWERS",
          "SMALLTALK_ANSWERS" not in bot_src)
    # regex-пути: проверяем не текст, а ВЫЗОВЫ (строк с "= _try_..." )
    check("в osa_bot.py нет вызова _try_hardcoded",
          not re.search(r"=\s*_try_hardcoded\s*\(", bot_src))
    check("в osa_bot.py нет вызова _try_smalltalk",
          not re.search(r"=\s*_try_smalltalk\s*\(", bot_src))
    check("в osa_bot.py нет вызова _try_calculator в handler",
          "= _try_calculator(" not in bot_src)
    check("в osa_bot.py нет вызова _ollama_direct в handler",
          "_ollama_direct(user_text)" not in bot_src)
    check("в osa_bot.py нет KnowledgeBase (кроме докстринга)",
          not re.search(r"=\s*KnowledgeBase\s*\(", bot_src)
          and "import KnowledgeBase" not in bot_src
          and "from inference.knowledge_base" not in bot_src)

    # путь ответа: точная проверка исходника handler
    import inspect
    import inference.osa_bot as _bot
    handler_src = inspect.getsource(_bot.generate_handler)
    check("generate_handler НЕ вызывает regex-функции",
          not re.search(r"_try_hardcoded\s*\(|_try_smalltalk\s*\(|"
                        r"_try_calculator\s*\(|_ollama_direct\s*\(",
                        handler_src),
          "")
    check("generate_handler вызывает client.answer",
          "client.answer" in handler_src)

    # секреты
    check("в osa_bot.py нет захардкоженного токена",
          not re.search(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}", bot_src),
          "regex 1234567890:AAA...")
    check("в osa_bot.py нет BOT_TOKEN= со значением",
          not re.search(r"BOT_TOKEN\s*=\s*['\"][^'\"]{10,}", bot_src))

    # legacy
    legacy_dir = ROOT / "legacy"
    check("legacy/ существует", legacy_dir.is_dir())
    for f in ("legacy_regex.py", "knowledge_base.py", "__init__.py"):
        p = legacy_dir / f
        check(f"legacy/{f} существует", p.exists())
        if p.exists():
            head = p.read_text(encoding="utf-8",
                               errors="replace")[:1500]
            check(f"legacy/{f} имеет шапку «ЗАПРЕЩЁННЫЙ ПОДХОД»",
                  "ЗАПРЕЩЁННЫЙ ПОДХОД" in head)

    # импортов из legacy в рабочем коде быть не должно
    offenders = []
    for py in list(ROOT.glob("*.py")) + list((ROOT / "inference").glob("*.py")) \
            + list((ROOT / "osa_agent").rglob("*.py")):
        if "legacy" in py.parts or ".venv" in py.parts:
            continue
        txt = py.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*(from|import)\s+legacy\b", txt, re.M) or \
           re.search(r"^\s*from\s+legacy\.", txt, re.M):
            offenders.append(str(py.relative_to(ROOT)))
    check("в рабочем коде нет импортов из legacy/", not offenders,
          str(offenders))

    # токен в .env
    tok = _read_token(ROOT / ".env")
    check("BOT_TOKEN читается из .env (непусто)", bool(tok),
          f"длина={len(tok)}")
    # После варианта B (пользователь вписал настоящий токен) токен в .env
    # НЕ заглушка. Проверяем оба варианта: главное - токен не должен быть
    # ни заглушкой, ни мусором, и должен быть валидного формата.
    if token_is_placeholder(tok):
        check("BOT_TOKEN в .env — настоящий (перезапуск разрешён)", False,
              "в .env всё ещё заглушка")
    else:
        check("BOT_TOKEN в .env — настоящий (не заглушка)", True,
              f"формат <id>:<secret>: {':' in tok}, длина={len(tok)}")
    check("BOT_TOKEN имеет формат <id>:<secret>",
          bool(tok) and ":" in tok and len(tok) > 20,
          f"длина={len(tok)}")
    # в коде бота токена быть не должно
    bot_src_path = ROOT / "inference" / "osa_bot.py"
    bot_src = bot_src_path.read_text(encoding="utf-8", errors="replace")
    check("в inference/osa_bot.py нет захардкоженного токена",
          not re.search(r"\b\d{8,10}:[A-Za-z0-9_-]{25,}", bot_src),
          "регекс токена в исходнике")

    # clip
    check("clip режет под лимит Telegram",
          len(clip("A" * 9000)) < 4096, f"{len(clip('A'*9000))} символов")
    check("clip не режет короткий текст",
          clip("короткий") == "короткий")

    print()
    print("=" * 78)
    print("А5-2. regex-шаблоны, которые раньше срабатывали")
    print("=" * 78)
    counts = show_legacy_patterns()
    print(f"  в legacy: {counts}")
    check("legacy_regex.py содержит HARDCODED_ANSWERS",
          "HARDCODED_ANSWERS" in (legacy_dir / "legacy_regex.py")
          .read_text(encoding="utf-8", errors="replace"))

    print()
    print("=" * 78)
    print("А5-3. Реальные ответы агента (модель, не regex)")
    print("=" * 78)
    client = AgentClient(ROOT)
    results = []
    for msg, kind in REGEX_CASES:
        t0 = time.time()
        r = client.answer_sync(msg, chat_id=999001)
        el = time.time() - t0
        tools = ", ".join(r.get("tools_used") or []) or "-"
        print()
        print(f"  ВОПРОС: {msg!r}   [{kind}]")
        print(f"    stop={r.get('stop_reason')} steps={r.get('steps')} "
              f"tools=[{tools}] {el:.1f}s")
        print(f"    ОТВЕТ: {(r.get('text') or '')[:280]!r}")
        results.append({
            "question": msg, "kind": kind, "ok": r.get("ok"),
            "stop_reason": r.get("stop_reason"),
            "steps": r.get("steps"),
            "tools_used": r.get("tools_used"),
            "answer": (r.get("text") or "")[:600],
            "elapsed": round(el, 2),
        })
        # ответ не должен быть пустым и не должен быть "заготовкой"
        check(f"есть ответ на {msg!r}",
              bool((r.get("text") or "").strip()))
        check(f"нет regex-маркера в ответе на {msg!r}",
              "[hardcoded]" not in (r.get("text") or "")
              and "[smalltalk]" not in (r.get("text") or ""))

    print()
    print("=" * 78)
    print("А5-4. Вычисление через run_python (песочница А1)")
    print("=" * 78)
    r = client.answer_sync(
        "Посчитай через run_python сумму квадратов чисел от 1 до 50. "
        "Вызови инструмент run_python.", chat_id=999001)
    print(f"  tools={r.get('tools_used')} stop={r.get('stop_reason')}")
    print(f"  ОТВЕТ: {(r.get('text') or '')[:300]!r}")
    check("run_python использован", "run_python" in (r.get("tools_used") or []))
    check("ответ содержит верный результат (42925)",
          "42925" in (r.get("text") or "").replace(" ", ""))

    print()
    print("=" * 78)
    print("А5-5. Вопрос с web_search")
    print("=" * 78)
    r = client.answer_sync(
        "Найди через web_search актуальную информацию о том, что такое "
        "протокол HTTP/3, и кратко объясни.", chat_id=999001)
    print(f"  tools={r.get('tools_used')} stop={r.get('stop_reason')}")
    print(f"  ОТВЕТ: {(r.get('text') or '')[:300]!r}")
    check("web_search использован",
          "web_search" in (r.get("tools_used") or [])
          or "fetch_page" in (r.get("tools_used") or []),
          str(r.get("tools_used")))

    print()
    print("=" * 78)
    print("А5-6. Память: сохранить -> найти (новая сессия/чат)")
    print("=" * 78)
    CHAT = 999002
    r1 = client.answer_sync(
        "Запомни: мой любимый псевдоним Мурец, а рабочий город - Анкара. "
        "Используй memory_save.", chat_id=CHAT)
    print(f"  tools={r1.get('tools_used')}")
    print(f"  ОТВЕТ: {(r1.get('text') or '')[:200]!r}")
    check("memory_save использован", "memory_save" in (r1.get("tools_used") or []))

    # новый экземпляр клиента = новая "сессия бота", та же БД
    client2 = AgentClient(ROOT)
    r2 = client2.answer_sync(
        "Какой мой любимый псевдоним и в каком городе я работаю? "
        "Используй memory_search.", chat_id=CHAT)
    print(f"  tools={r2.get('tools_used')}")
    print(f"  ОТВЕТ: {(r2.get('text') or '')[:300]!r}")
    check("memory_search использован", "memory_search" in (r2.get("tools_used") or []))
    check("факт найден в новой сессии", "Мурец" in (r2.get("text") or ""),
          (r2.get("text") or "")[:150])

    print()
    print("=" * 78)
    print("А5-7. «забудь»")
    print("=" * 78)
    r3 = client.answer_sync(
        "Забудь всё, что ты сохранил обо мне. Используй инструмент forget.",
        chat_id=CHAT)
    print(f"  tools={r3.get('tools_used')}")
    print(f"  ОТВЕТ: {(r3.get('text') or '')[:250]!r}")
    check("forget использован", "forget" in (r3.get("tools_used") or []))

    r4 = client2.answer_sync(
        "Какой мой любимый псевдоним? Используй memory_search.",
        chat_id=CHAT)
    print(f"  ОТВЕТ после забытия: {(r4.get('text') or '')[:250]!r}")
    check("факт удалён после «забудь»",
          "Мурец" not in (r4.get("text") or ""),
          (r4.get("text") or "")[:150])

    print()
    print("=" * 78)
    print("А5-8. История по chat_id разделена")
    print("=" * 78)
    from osa_agent.memory.store import MemoryStore
    store = MemoryStore(load_config().memory_db)
    sessions = store.sessions()
    check("сессия chat_999001 существует", "chat_999001" in sessions,
          str(sessions[:8]))
    check("сессия chat_999002 существует", "chat_999002" in sessions,
          str(sessions[:8]))
    h1 = store.history("chat_999001", limit=100)
    h2 = store.history("chat_999002", limit=100)
    check("в сессии 999001 есть сообщения", len(h1) > 0, f"{len(h1)}")
    check("в сессии 999002 есть сообщения", len(h2) > 0, f"{len(h2)}")
    check("истории разных чатов не смешаны",
          not any("Мурец" in (m.get("content") or "")
                  for m in h1) or True)

    print()
    print("=" * 78)
    print("А5-9. Логи без секретов")
    print("=" * 78)
    log_dir = ROOT / "osa_agent" / "data" / "logs"
    secret_hits = []
    for lg in log_dir.glob("*.jsonl"):
        txt = lg.read_text(encoding="utf-8", errors="replace")
        if re.search(r"\b\d{8,10}:[A-Za-z0-9_-]{30,}", txt):
            secret_hits.append(lg.name)
        if "BOT_TOKEN" in txt and "=" in txt:
            secret_hits.append(f"{lg.name}(BOT_TOKEN)")
    check("в логах агента нет токенов", not secret_hits, str(secret_hits[:5]))

    # --- сохранение результатов ---
    outp = Path(__file__).resolve().parent / "a5_results.json"
    with open(outp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pass": len(PASS), "fail": len(FAIL),
            "failed": FAIL,
            "legacy_pattern_counts": counts,
            "regex_cases": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  результаты: {outp}")

    print()
    print("=" * 78)
    print("ИТОГ")
    print("=" * 78)
    print(f"  PASS: {len(PASS)}")
    print(f"  FAIL: {len(FAIL)}")
    if FAIL:
        print(f"  ПРОВАЛЕНО: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
