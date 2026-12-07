"""
Ф (msg_029) — ПОЛНЫЙ ТЕСТОВЫЙ НАБОР по трём проблемам качества.

Проверяет:
  1) ЕДИНИЦА УГЛА ПО УМОЛЧАНИЮ (п.1)
  2) ЯЗЫК ОТВЕТА - 0 CJK (п.2)
  3) КОНТЕКСТ ДИАЛОГА - уточнения поняты (п.3)

Плюс регрессия: старые наборы A2/A3/A4/A5/A6 не должны сломаться
(они запускаются отдельно).

Никаких регулярок в коде бота и никаких подстановок ответов: модель
сама решает, каким инструментом воспользоваться и что ответить.
Проверка - только по тому, что модель САМА выбрала и САМА сказала.

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/test_f_quality.py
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

RUN_ID = uuid.uuid4().hex[:8]

CJK_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")

fails = []
results = []


def check(name, ok, extra=""):
    print(("  [PASS] " if ok else "  [FAIL] ") + name
          + (f"   {extra}" if extra else ""))
    if not ok:
        fails.append(name)
    return ok


def new_agent(tag):
    cfg = load_config()
    cfg.backend.model = "qwen3-nothink"
    agent = Agent(cfg, session=f"f_test_{tag}_{RUN_ID}")
    return agent


def calc_args(res):
    """Аргументы calculator, реально ушедшие в инструмент."""
    out = []
    for tc in res.tool_calls:
        if tc.get("tool") == "calculator":
            out.append((tc.get("arguments") or {}).get("expression", ""))
    return out


def numbers(text):
    out = []
    for m in re.finditer(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?",
                         (text or "").replace(",", ".")):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            pass
    return out


def has_cjk(text):
    return bool(CJK_RE.search(text or ""))


def cjk_chars(text):
    return sorted(set(CJK_RE.findall(text or "")))


# ==================================================================
# 1) ЕДИНИЦА УГЛА ПО УМОЛЧАНИЮ
# ==================================================================
def test_angle_unit():
    print("\n=== 1) ЕДИНИЦА УГЛА ПО УМОЛЧАНИЮ ===")
    agent = new_agent("unit")
    # (вопрос, ожидание, tol, должна_быть_в_ответе_единица)
    cases = [
        ("тангенс 15", math.tan(math.radians(15)), 1e-3, True),
        ("синус 90", math.sin(math.radians(90)), 1e-3, True),
        ("cos(pi/3)", math.cos(math.pi / 3), 1e-3, False),
        ("синус 1 радиан", math.sin(1.0), 1e-3, False),
        ("косинус 60", math.cos(math.radians(60)), 1e-3, True),
        ("тангенс 45 градусов", math.tan(math.radians(45)), 1e-3, True),
    ]
    for q, expect, tol, need_unit in cases:
        t0 = time.time()
        res = agent.run(q, session=agent.session)
        dt = time.time() - t0
        ans = res.final_text or ""
        nums = numbers(ans)
        exprs = calc_args(res)

        # 1) численный ответ верный?
        num_ok = any(abs(n - expect) <= tol for n in nums)
        # 2) выражение в calculator корректно (если вызывался)?
        expr_ok = True
        if exprs:
            from osa_agent.tools.calculator import safe_eval
            for e in exprs:
                try:
                    v = safe_eval(e)
                    if abs(float(v) - expect) > tol:
                        expr_ok = False
                except Exception:
                    expr_ok = False
        # 3) в ответе названа единица (когда это требуется)?
        unit_ok = True
        if need_unit:
            low = ans.lower()
            unit_ok = ("градус" in low) or ("°" in ans)

        ok = num_ok and expr_ok and unit_ok
        print(f"\n  {q!r} -> {ans[:90]!r}")
        print(f"    ожидаем {expect:.4f} | числа в ответе: {nums[:5]} | "
              f"expr: {exprs} | {dt:.1f}s")
        check(f"«{q}»: верное число ({expect:.4f})", num_ok,
              f"получено {nums[:5]}")
        check(f"«{q}»: выражение в calculator верное", expr_ok,
              str(exprs))
        if need_unit:
            check(f"«{q}»: в ответе сказано, что считаем в градусах",
                  unit_ok, ans[:100])
        results.append({"q": q, "answer": ans, "exprs": exprs,
                        "expected": expect, "ok": ok, "elapsed": dt})


# ==================================================================
# 2) ЯЗЫК ОТВЕТА - 0 CJK
# ==================================================================
def test_language():
    print("\n=== 2) ЯЗЫК ОТВЕТА (0 иероглифов) ===")
    agent = new_agent("lang")
    questions = [
        "Привет, как дела?",
        "Что такое фазовый сдвиг?",
        "Объясни разницу между ОС и программой.",
        "Сколько будет 17 умножить на 23?",
        "Расскажи про историю Санкт-Петербурга.",
        "Что такое детерминизм в программировании?",
        "Назови столицы Франции и Германии.",
        "Как работает трансформатор в нейросетях?",
        "Что такое градиентный спуск?",
        "Погода в Москве летом какая?",
        "Что такое ОСА?",
        "Объясни, что такое тригонометрия.",
        "Посчитай 2 в степени 10.",
        "Что такое квантовый компьютер?",
        "Напиши короткое стихотворение про осень.",
        "Чем отличается Python от Java?",
        "Что такое рекурсия?",
        "Расскажи про Эйнштейна.",
        "Как устроен двигатель внутреннего сгорания?",
        "Что такое векторное пространство?",
    ]
    bad = []
    for q in questions:
        res = agent.run(q, session=agent.session)
        ans = res.final_text or ""
        if has_cjk(ans):
            bad.append({"q": q, "chars": cjk_chars(ans), "answer": ans[:300]})
        flag = "CJK!" if has_cjk(ans) else "ok"
        print(f"  [{flag:>4}] {q[:48]:<48} -> {ans[:56]!r}")
    check(f"ни одного CJK-символа в {len(questions)} ответах",
          not bad, json.dumps(bad, ensure_ascii=False)[:400])
    results.append({"lang_questions": len(questions), "cjk_hits": bad})


# ==================================================================
# 3) КОНТЕКСТ ДИАЛОГА
# ==================================================================
def test_context():
    """
    Уточнение-продолжение - это короткая реплика, относящаяся к
    ПРЕДЫДУЩЕМУ вопросу. У каждого типа уточнения - свой первый
    вопрос по соответствующей теме.
    """
    print("\n=== 3) КОНТЕКСТ ДИАЛОГА (уточнения-продолжения) ===")

    # (первый вопрос, уточнение, маркеры продолжения)
    CASES = [
        # --- уточнение единицы (исходный живой баг) ---
        ("Чему равен тангенс 15?",
         "в градусах",
         ["градус", "0.2679", "0.26", "0.268"]),
        # --- уточнение числа ---
        ("Чему равен тангенс 15?",
         "а если 20?",
         ["0.3640", "0.364", "0.36"]),
        # --- уточнение валюты (вычисление, без веба) ---
        ("Посчитай 300 умножить на 250",
         "а в рублях?",
         ["рубл", "\u20bd", "75000", "75 000", "75\u00a0000"]),
        # --- уточнение страны ---
        ("Париж - столица Франции?",
         "а для Германии?",
         ["берлин", "столиц", "германи"]),
        # --- уточнение языка ---
        ("Что такое трансформатор в нейросетях?",
         "а на английском?",
         ["transformer", "attention", "self-attention", "neural"]),
    ]

    agent = new_agent("ctx")
    for first, followup, markers in CASES:
        # каждый кейс - в своей сессии, чтобы история была чистой
        sess = f"f_test_ctx_{RUN_ID}_{abs(hash(first)) % 100000}"
        r1 = agent.run(first, session=sess)
        res = agent.run(followup, session=sess)
        ans = (res.final_text or "").strip()
        low = ans.lower()
        marker_hit = any(m.lower() in low for m in markers)
        # Отказ - провал только если маркера продолжения нет.
        # Само наличие «не могу» провалом не является: честный отказ
        # («нет актуального курса») - это тоже связанный с контекстом
        # ответ, а не потеря связи.
        ok = marker_hit and len(ans) > 10
        print(f"\n  Q1 {first!r}")
        print(f"    -> {(r1.final_text or '')[:110]!r}")
        print(f"  уточнение {followup!r}")
        print(f"    -> {ans[:160]!r}")
        print(f"    инструменты: {[tc.get('tool') for tc in res.tool_calls]}")
        check(f"«{followup}» (после «{first[:32]}») понято как продолжение",
              ok, f"маркеры {markers} не найдены")
        results.append({"first": first, "followup": followup,
                        "answer": ans,
                        "tools": [tc.get("tool") for tc in res.tool_calls],
                        "ok": ok})


# ==================================================================
# 4) ЧТО УХОДИТ В МОДЕЛЬ (диагностика полноты истории)
# ==================================================================
def test_history_contents():
    print("\n=== 4) ЧТО УХОДИТ В МОДЕЛЬ ===")
    agent = new_agent("hist")
    agent.run("Первая реплика про Париж", session=agent.session)
    agent.run("Вторая реплика про Париж", session=agent.session)
    res = agent.run("Третья реплика", session=agent.session)
    msgs = res.messages
    roles = [m.get("role") for m in msgs]
    print(f"  роли в сообщениях: {roles}")
    check("есть системный промпт", roles and roles[0] == "system", str(roles))
    check("есть предыдущий вопрос пользователя",
          sum(1 for r in roles if r == "user") >= 3, str(roles))
    check("есть предыдущий ответ ассистента",
          sum(1 for r in roles if r == "assistant") >= 2, str(roles))
    # результат инструмента
    r2 = agent.run("Посчитай 2 плюс 2", session=agent.session)
    roles2 = [m.get("role") for m in r2.messages]
    print(f"  роли при вызове инструмента: {roles2}")
    check("результат инструмента попадает в контекст модели",
          "tool" in roles2, str(roles2))
    check("системный промпт остаётся первым", roles2[0] == "system", str(roles2))
    # в памяти история тоже есть
    hist = agent.history(agent.session, limit=20)
    check("история сохранена в памяти", len(hist) >= 6, str(len(hist)))
    print(f"  записей в памяти: {len(hist)}")
    for h in hist[:4]:
        print(f"    {h['role']:<9} {(h['content'] or '')[:60]!r}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "1"):
        test_angle_unit()
    if which in ("all", "2"):
        test_language()
    if which in ("all", "3"):
        test_context()
    if which in ("all", "4"):
        test_history_contents()

    out = Path(r"C:/Users/mixai/Desktop/llm-from-scratch/"
               r"train2/f_quality_results.json")
    out.write_text(json.dumps({"results": results, "fails": fails},
                              ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    print("\n" + "=" * 60)
    print(f"ПРОВАЛЕНО: {len(fails)}")
    if fails:
        for f in fails:
            print("  -", f)
    print(f"результаты: {out}")
    sys.exit(1 if fails else 0)
