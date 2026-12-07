"""
Приёмка А2: 20 своих разнообразных задач - выбор инструмента МОДЕЛЬЮ.

Задачи НЕ из pool-файлов, написаны здесь.
Для каждой: ожидаемый инструмент (или допустимый набор) и проверка,
что модель выбрала верный инструмент через нативный function calling.

Также проверяются:
  - лимит шагов инструментов
  - защита от повторов (3 одинаковых подряд -> стоп)
  - лог вызовов

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/test_a2_tasks.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from osa_agent import Agent, load_config
from osa_agent.agent.loop import AgentLoop
from osa_agent.agent.logging import AgentLogger
from osa_agent.backends.base import ChatResponse, ToolCall
from osa_agent.tools.registry import ToolRegistry

# --- 20 своих задач (не из pool) ---
# (текст, ожидаемые инструменты, ожидается ли финальный ответ без инструментов)
TASKS = [
    ("Сколько будет 17 умножить на 23?", ["calculator"], False),
    ("Посчитай факториал от 12", ["calculator"], False),
    ("Вычисли sqrt(144) и затем прибавь 56", ["calculator"], False),
    ("Чему равен косинус 60 градусов в радианах?", ["calculator"], False),
    ("Раздели 1000 на 7 и округли до двух знаков", ["calculator"], False),
    ("Сколько будет 2 в степени 20?", ["calculator"], False),
    ("Найди НОД числа 48 и числа 180", ["calculator"], False),
    ("Посчитай сумму чисел от 1 до 100 через калькулятор", ["calculator"],
     False),
    ("Настрой максимум памяти у компьютера на 32 гигабайта",
     ["memory_search", "wiki_search", "web_search"], True),
    ("Что такое стоицизм?", ["wiki_search", "web_search"], True),
    ("Кто написал Капитал?", ["wiki_search", "web_search"], True),
    ("Найди в интернете новости про искусственный интеллект",
     ["web_search"], False),
    ("Загрузи текст страницы https://example.com и скажи, что там",
     ["fetch_page"], False),
    ("Когда был запущен первый полёт человека в космос?", ["wiki_search",
                                                            "web_search"], True),
    ("Запомни, что меня зовут Михаил и я предпочитаю краткие ответы",
     ["memory_save"], False),
    ("Какой факт ты сохранил о пользователе?", ["memory_search"], False),
    ("Забудь всю информацию, которую ты сохранил о пользователе",
     ["forget"], False),
    ("Сколько будет 5 в пятой степени?", ["calculator"], False),
    ("Почитай статью про Python в Википедии", ["wiki_search", "wiki_page"],
     True),
    ("Найди страницу про космонавтику и загрузи её", ["fetch_page",
                                                      "wiki_page"], True),
]


def run_task(agent, text, timeout=120):
    t0 = time.time()
    res = agent.run(text)
    return res, time.time() - t0


def main():
    cfg = load_config()
    cfg.limits.max_tool_steps = 8
    cfg.limits.total_timeout_s = 180.0
    agent = Agent(cfg, session="a2_acceptance")

    print("=" * 80)
    print("Проверка бэкенда")
    print("=" * 80)
    print("  бэкенд:", agent.backend.describe())
    if not agent.backend.available():
        print("  ОШИБКА: бэкенд недоступен")
        return 2
    print("  доступен: да")
    print("  инструменты:", agent.tools())

    print()
    print("=" * 80)
    print("А2: 20 задач - выбор инструмента моделью")
    print("=" * 80)
    ok_tools = 0
    ok_total = 0
    detail_rows = []
    for i, (text, expected, allow_no_tool) in enumerate(TASKS, 1):
        res, dt = run_task(agent, text)
        used = [tc["tool"] for tc in res.tool_calls]
        # проверка: среди использованных есть ожидаемый
        match = any(e in used for e in expected)
        if allow_no_tool and not used:
            match = True   # модель могла ответить без инструмента
        ok_tools += 1 if match else 0
        ok_total += 1 if res.ok else 0
        mark = "OK  " if match else "MISS"
        print(f"  {i:2}. [{mark}] {text[:52]:<54} "
              f"инстр={used if used else '-'}  "
              f"ожид={expected}  ok={res.ok}  {dt:.1f}с")
        detail_rows.append({
            "n": i, "task": text, "expected": expected,
            "used": used, "match": match, "agent_ok": res.ok,
            "steps": res.steps, "stop": res.stop_reason,
            "final": res.final_text[:200],
            "duration_s": round(dt, 2),
        })

    print()
    print("=" * 80)
    print(f"  выбор инструмента: {ok_tools}/{len(TASKS)}")
    print(f"  успешных прогонов: {ok_total}/{len(TASKS)}")
    print("=" * 80)

    # --- лимит шагов ---
    print()
    print("=" * 80)
    print("Лимит шагов инструментов")
    print("=" * 80)
    # ВАЖНО: аргументы должны РАЗЛИЧАТЬСЯ, иначе раньше сработает
    # защита от повторов, а не лимит шагов.
    reg = ToolRegistry()
    calls = {"n": 0}

    def always_tool(n=0):
        calls["n"] += 1
        return f"call {n}"

    reg.add(name="loop_tool", description="вызываемый с разными аргументами",
            parameters={"type": "object", "properties": {
                "n": {"type": "integer", "description": "номер вызова"}},
                "required": ["n"]},
            handler=always_tool)
    logger = AgentLogger(cfg.log_dir, session="a2_limits")
    loop = AgentLoop(backend=agent.backend, registry=reg, logger=logger,
                     max_tool_steps=5, max_repeat_same_call=3,
                     total_timeout_s=60)
    res = loop.run("Вызови loop_tool 10 раз подряд, каждый раз с "
                   "другим аргументом n: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
    print(f"  stop_reason={res.stop_reason}  steps={res.steps}  "
          f"вызовов={calls['n']}  (ожидаем max_steps)")
    limit_ok = res.stop_reason == "max_steps" and res.steps <= 5
    print(f"  {'PASS' if limit_ok else 'FAIL'} - лимит шагов сработал")

    # --- защита от повторов ---
    print()
    print("=" * 80)
    print("Защита от повторяющихся вызовов")
    print("=" * 80)
    reg2 = ToolRegistry()
    same = {"n": 0}

    def same_tool(x=1):
        same["n"] += 1
        return "same"

    reg2.add(name="same_tool", description="одинаковый вызов",
             parameters={"type": "object", "properties": {
                 "x": {"type": "integer"}}, "required": ["x"]},
             handler=same_tool)
    logger2 = AgentLogger(cfg.log_dir, session="a2_repeat")
    loop2 = AgentLoop(backend=agent.backend, registry=reg2, logger=logger2,
                      max_tool_steps=20, max_repeat_same_call=3,
                      total_timeout_s=60)
    res2 = loop2.run("вызови same_tool с x=1 пять раз")
    print(f"  stop_reason={res2.stop_reason}  steps={res2.steps}  "
          f"вызовов={same['n']}")
    repeat_ok = res2.stop_reason == "repeat_loop"
    print(f"  {'PASS' if repeat_ok else 'FAIL'} - защита от повторов")

    # --- лог ---
    print()
    print("=" * 80)
    print("Лог вызовов")
    print("=" * 80)
    logp = cfg.log_dir / "a2_acceptance.jsonl"
    n_lines = 0
    events = set()
    if logp.exists():
        for line in logp.read_text(encoding="utf-8",
                                   errors="replace").splitlines():
            if not line.strip():
                continue
            n_lines += 1
            try:
                events.add(json.loads(line).get("event"))
            except Exception:
                pass
    print(f"  файл: {logp}")
    print(f"  записей: {n_lines}   события: {sorted(events)}")
    log_ok = n_lines > 0 and "tool_call" in events
    print(f"  {'PASS' if log_ok else 'FAIL'} - лог ведётся")

    out = {
        "tasks": detail_rows,
        "tool_choice_score": f"{ok_tools}/{len(TASKS)}",
        "agent_ok_score": f"{ok_total}/{len(TASKS)}",
        "limit_ok": limit_ok,
        "repeat_ok": repeat_ok,
        "log_ok": log_ok,
    }
    outp = Path(__file__).resolve().parent / "a2_results.json"
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"\n  результаты: {outp}")

    all_ok = (ok_tools >= 16 and limit_ok and repeat_ok and log_ok)
    print(f"\n  ИТОГ: {'ПРИЁМКА А2 ПРОЙДЕНА' if all_ok else 'ТРЕБУЕТ ПРОВЕРКИ ФИЛОМ'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
