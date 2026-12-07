"""
Ф (msg_029) — ВОСПРОИЗВОДЯЩИЙ ЦИКЛ для 3 проблем качества.

Проблемы (из живого диалога 2026-12-02 09:40):
  1) «тангенс 15» без единицы -> модель считает в радианах (-0.856),
     а в бытовой речи это градусы (0.2679).
  2) Qwen смешивает языки: «如果你需要».
  3) «В градусах» после вопроса про тангенс -> модель не связала с
     предыдущим репликой (потеря контекста).

Этот файл - ТОЛЬКО ДИАГНОСТИКА: он НЕ чинит, а показывает текущее
поведение и собирает доказательства. Фиксы - в отдельных шагах.

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/f_repro.py
"""
import json
import re
import sys
import time
import unicodedata
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from osa_agent import Agent, load_config

# Ф (msg_029): каждый прогон - в СВОЕЙ сессии, иначе история прошлых
# прогонов (в т.ч. сломанных) попадает в модель и искажает результат.
RUN_ID = uuid.uuid4().hex[:8]
S_UNIT = f"f_repro_unit_{RUN_ID}"
S_LANG = f"f_repro_lang_{RUN_ID}"
S_CTX = f"f_repro_ctx_{RUN_ID}"
S_COLD = f"f_repro_cold_{RUN_ID}"

CJK_RE = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]")

MODEL = "qwen3-nothink"


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def cjk_chars(text: str):
    return sorted(set(CJK_RE.findall(text or "")))


def show(msg):
    print("\n" + "=" * 72)
    print(msg)
    print("=" * 72)


# ---------------------------------------------------------------- 1
def repro_unit_default():
    show("1) ЕДИНИЦА ПО УМОЛЧАНИЮ (тангенс 15 без единицы)")
    cfg = load_config()
    cfg.backend.model = MODEL
    agent = Agent(cfg, session=S_UNIT)
    cases = [
        ("тангенс 15", 0.2679, "градусы (бытовая речь)"),
        ("синус 90", 1.0, "градусы (бытовая речь)"),
        ("cos(pi/3)", 0.5, "радианы (явно pi)"),
        ("синус 1 радиан", 0.8415, "радианы (сказано)"),
    ]
    out = []
    for q, expect, why in cases:
        t0 = time.time()
        res = agent.run(q, session=S_UNIT)
        dt = time.time() - t0
        exprs = [tc.get("arguments") for tc in res.tool_calls
                 if tc.get("tool") == "calculator"]
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", res.final_text or "")
        print(f"\n  Вопрос: {q!r}   ({why})")
        print(f"    ожидаем ~{expect}")
        print(f"    выражения в calculator: {exprs}")
        print(f"    ответ: {(res.final_text or '')[:220]}")
        print(f"    время: {dt:.1f} с")
        out.append({"q": q, "expect": expect, "exprs": exprs,
                    "answer": res.final_text, "elapsed": dt})
    return out


# ---------------------------------------------------------------- 2
def repro_language():
    show("2) СМЕШИВАНИЕ ЯЗЫКОВ (иероглифы в русском ответе)")
    cfg = load_config()
    cfg.backend.model = MODEL
    agent = Agent(cfg, session=S_LANG)
    questions = [
        "Привет, как дела?",
        "Что такое фазовый сдвиг?",
        "Объясни разницу между ОС и программой.",
        "Сколько будет 17 умножить на 23?",
        "Расскажи про историю Санкт-Петербурга.",
        "Что такое детерминизм в программировании?",
        "Назови столицы Франции и Германии.",
        "Как работает трансформатор?",
        "Что такое градиентный спуск?",
        "Погода в Москве летом какая?",
    ]
    bad = []
    for q in questions:
        res = agent.run(q, session=S_LANG)
        t = res.final_text or ""
        flag = "CJK!" if has_cjk(t) else "ok"
        if has_cjk(t):
            bad.append({"q": q, "chars": cjk_chars(t), "answer": t})
        print(f"  [{flag:>4}] {q[:44]:<44} -> {(t[:70] or '')!r}")
    print(f"\n  ответов с CJK: {len(bad)} из {len(questions)}")
    return bad


# ---------------------------------------------------------------- 3
def repro_context():
    show("3) ПОТЕРЯ КОНТЕКСТА (уточнение «В градусах»)")
    cfg = load_config()
    cfg.backend.model = MODEL
    agent = Agent(cfg, session=S_CTX)
    print("  Первый вопрос:")
    r1 = agent.run("Чему равен тангенс 15?", session=S_CTX)
    print(f"    -> {(r1.final_text or '')[:200]}")
    print(f"    инструменты: {[tc.get('tool') for tc in r1.tool_calls]}")

    print("\n  Уточнение «В градусах» (должно продолжить предыдущий вопрос):")
    r2 = agent.run("В градусах", session=S_CTX)
    print(f"    -> {(r2.final_text or '')[:300]}")
    print(f"    инструменты: {[tc.get('tool') for tc in r2.tool_calls]}")

    print("\n  Что реально уходит в модель (сообщения цикла):")
    for m in r2.messages:
        c = (m.get("content") or "")[:110].replace("\n", " ")
        print(f"    role={m.get('role'):<9} {c!r}")

    print("\n  История в памяти (store):")
    for h in agent.history(S_CTX, limit=10):
        print(f"    {h['role']:<9} {(h['content'] or '')[:90]!r}")

    return {"first": r1.final_text, "second": r2.final_text,
            "messages": r2.messages}


# ---------------------------------------------------------------- 4
def repro_cold_start():
    show("4) ХОЛОДНЫЙ СТАРТ (время ответа, keep_alive Ollama)")
    import urllib.request
    with urllib.request.urlopen("http://127.0.0.1:11434/api/ps",
                                timeout=15) as r:
        ps = json.loads(r.read().decode("utf-8"))
    loaded = [m["name"] for m in ps.get("models", [])]
    print(f"  модели в RAM: {loaded or 'НЕТ НИ ОДНОЙ'}")
    cfg = load_config()
    cfg.backend.model = MODEL
    agent = Agent(cfg, session=S_COLD)
    for i in range(4):
        t0 = time.time()
        res = agent.run("Сколько будет 2 плюс 2?", session=S_COLD)
        dt = time.time() - t0
        print(f"  вызов {i+1}: {dt:6.1f} с  ->  {(res.final_text or '')[:60]!r}")
    return loaded


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    result = {}
    if which in ("all", "1"):
        result["unit"] = repro_unit_default()
    if which in ("all", "2"):
        result["lang"] = repro_language()
    if which in ("all", "3"):
        result["ctx"] = repro_context()
    if which in ("all", "4"):
        result["cold"] = repro_cold_start()

    out = Path(r"C:/Users/mixai/Desktop/llm-from-scratch/train2/f_repro_results.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    print(f"\nрезультаты: {out}")
