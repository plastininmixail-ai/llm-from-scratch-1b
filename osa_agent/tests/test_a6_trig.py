"""
Тест: тригонометрия в градусах vs радианах (живой баг из Telegram).

Суть бага: модель писала cos(50) вместо cos(radians(50)),
т.е. 0.965 вместо 0.6428.

Здесь проверяется, что ПОСЛЕ уточнения описания инструмента модель
сама выбирает правильное выражение и даёт верный численный ответ.
Никаких регулярок и подстановок: решает модель, мы только дали ей
точное описание инструмента.

Группы:
  - 5 вопросов с углами в ГРАДУСАХ
  - 2 вопроса с углами в РАДИАНАХ (чтобы обратное не сломать)
  - проверка: выражение, реально ушедшее в calculator, и численный ответ
    сверяется с эталоном (допуск 1e-3)

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/test_a6_trig.py
"""
import json
import math
import re
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from osa_agent import Agent, load_config

# (вопрос, ожидаемое значение, tol, подсказка-эталон)
DEG_TASKS = [
    ("Чему равен косинус 50 градусов?", math.cos(math.radians(50)), 1e-3,
     "cos(radians(50))"),
    ("Чему равен синус 30 градусов?", math.sin(math.radians(30)), 1e-3,
     "sin(radians(30))"),
    ("Чему равен тангенс 45 градусов?", math.tan(math.radians(45)), 1e-3,
     "tan(radians(45))"),
    ("Найди угол в градусах, синус которого равен 0.5",
     math.degrees(math.asin(0.5)), 1e-3,
     "degrees(asin(0.5))"),
    ("Чему равен косинус 60 градусов?", math.cos(math.radians(60)), 1e-3,
     "cos(radians(60))"),
]

RAD_TASKS = [
    ("Чему равен косинус 1 радиана?", math.cos(1.0), 1e-3, "cos(1)"),
    ("Чему равен синус 0.5 радиана?", math.sin(0.5), 1e-3, "sin(0.5)"),
]

NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?")


def parse_numbers(text: str):
    """Все числа из текста ответа (в том числе из строки результата)."""
    out = []
    for m in NUM_RE.finditer(text.replace(",", ".")):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            pass
    return out


def calc_exprs(res):
    """Выражения, реально ушедшие в инструмент calculator."""
    exprs = []
    for tc in res.tool_calls:
        if tc.get("tool") != "calculator":
            continue
        args = tc.get("arguments") or {}
        e = args.get("expression")
        if isinstance(e, str):
            exprs.append(e)
    return exprs


def results_of(res):
    """Числовые результаты, возвращённые calculator (из messages role=tool)."""
    vals = []
    for m in (res.messages or []):
        if m.get("role") == "tool":
            vals.append(str(m.get("content") or ""))
    return vals


def check_value(label, expected, got_text, tol):
    """Есть ли среди чисел в тексте число == expected (допуск tol)?"""
    nums = parse_numbers(got_text)
    for n in nums:
        if abs(n - expected) <= tol:
            return True, n, nums
    return False, None, nums


def main():
    cfg = load_config()
    cfg.limits.max_tool_steps = 8
    cfg.limits.total_timeout_s = 180.0
    # Ф (msg_029): уникальная сессия на каждый прогон. Фиксированная
    # сессия накапливала историю, и модель повторяла прошлый ответ
    # вместо вызова calculator (tool_calls=0 вместо 1).
    agent = Agent(cfg, session=f"a6_trig_{uuid.uuid4().hex[:8]}")

    print("=" * 80)
    print("Бэкенд")
    print("=" * 80)
    print("  ", agent.backend.describe())
    if not agent.backend.available():
        print("  ОШИБКА: бэкенд недоступен")
        return 2

    print()
    print("=" * 80)
    print("Описание calculator, которое видит модель")
    print("=" * 80)
    desc = agent.registry.get("calculator").description
    print("  " + desc[:400].replace("\n", "\n  "))

    rows = []
    for group, tasks in (("ГРАДУСЫ", DEG_TASKS), ("РАДИАНЫ", RAD_TASKS)):
        print()
        print("=" * 80)
        print(f"{group} ({len(tasks)} вопросов)")
        print("=" * 80)
        for text, expected, tol, hint in tasks:
            t0 = time.time()
            res = agent.run(text)
            dt = time.time() - t0
            exprs = calc_exprs(res)
            rvals = results_of(res)
            # ответ модели + результаты инструмента
            blob = " ".join([res.final_text or ""] + rvals)
            ok_val, found, nums = check_value(text, expected, blob, tol)
            # критерий по выражению ЗАВИСИТ от группы:
            #   градусы -> обязателен перевод (radians/degrees)
            #   радианы -> перевод ЗАПРЕЩЁН, угол берётся напрямую
            if group == "ГРАДУСЫ":
                used_radians = any(("radians" in e or "degrees" in e)
                                   for e in exprs)
                expr_ok = used_radians
                expr_rule = "перевод градусов есть"
            else:
                used_radians = True   # для радианов перевод не нужен
                no_conv = not any(("radians" in e or "degrees" in e)
                                  for e in exprs)
                expr_ok = no_conv
                expr_rule = "угол взят напрямую (без перевода)"
            mark = "OK  " if (ok_val and expr_ok and res.ok) else "MISS"
            print(f"  [{mark}] {text}")
            print(f"        выражение в calculator : {exprs}")
            print(f"        результат calculator   : {rvals}")
            print(f"        ответ модели           : {(res.final_text or '')[:130]}")
            print(f"        ожидалось {expected:.6f}  "
                  f"найдено: {found}  числа в ответе: {nums[:6]}")
            print(f"        правило выражения: {expr_rule} -> "
                  f"{'ok' if expr_ok else 'НАРУШЕНО'}")
            print(f"        ok={res.ok} stop={res.stop_reason} "
                  f"steps={res.steps}  {dt:.1f}с")
            rows.append({
                "group": group, "question": text,
                "expected": expected, "tolerance": tol,
                "found_value": found, "value_ok": ok_val,
                "expression_ok": expr_ok, "expression_rule": expr_rule,
                "used_radians": used_radians,
                "expressions": exprs, "calculator_results": rvals,
                "final": (res.final_text or "")[:300],
                "agent_ok": res.ok, "steps": res.steps,
                "duration_s": round(dt, 2),
                "pass": bool(ok_val and expr_ok and res.ok),
            })

    ok = sum(1 for r in rows if r["pass"])
    print()
    print("=" * 80)
    print(f"ИТОГ: {ok}/{len(rows)}")
    print("=" * 80)
    for r in rows:
        if not r["pass"]:
            print(f"  FAIL: {r['question']}")
            print(f"        выражения: {r['expressions']}")
            print(f"        ожидалось {r['expected']:.6f}, "
                  f"найдено {r['found_value']}")

    outp = Path(__file__).resolve().parent / "a6_trig_results.json"
    outp.write_text(json.dumps({"results": rows, "score": f"{ok}/{len(rows)}"},
                                ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  результаты: {outp}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
