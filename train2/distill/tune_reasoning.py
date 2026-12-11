"""
О29: подбор режима рассуждения учителя (п.2 ТЗ).

Требование: точность >=90% при самых коротких текстах, решение
(вопрос + рассуждение + ответ) <= 400 наших SPM-токенов.

Режимы:
  off    — enable_thinking=false (если шаблон поддерживает)
  on     — рассуждение по умолчанию
  budget — ограничение max_tokens на рассуждение

Запуск:
    python tune_reasoning.py --n 60 --modes off,on
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checker  # noqa: E402
import gen_tasks  # noqa: E402
import llm_client  # noqa: E402
from filters import SpmCounter, strip_thinking  # noqa: E402

PROMPT_RU = (
    "Реши задачу. Дай краткое рассуждение (не больше 3 строк), затем "
    "последней строкой напиши ровно «Ответ: <значение>». Пиши только "
    "по-русски, без markdown.\n\nЗадача: {q}"
)
PROMPT_EN = (
    "Solve the task. Give a brief reasoning (no more than 3 lines), then "
    "on the last line write exactly \"Answer: <value>\". Write only in "
    "English, no markdown.\n\nTask: {q}"
)


def build(task):
    tpl = PROMPT_RU if task["lang"] == "ru" else PROMPT_EN
    return [{"role": "user", "content": tpl.format(q=task["question"])}]


def run_mode(tasks, mode, spm, max_tokens=320):
    """Прогнать задачи в одном режиме. Возвращает список результатов."""
    out = []
    for t in tasks:
        msgs = build(t)
        kw = {}
        if mode == "off":
            kw["chat_template_kwargs"] = {"enable_thinking": False}
        mt = max_tokens
        if mode == "budget":
            mt = 200
        t0 = time.time()
        try:
            payload = {"model": "local", "messages": msgs,
                       "max_tokens": mt, "temperature": 0.0,
                       "top_p": 1.0, "top_k": 40,
                       "repeat_penalty": 1.0, "stream": False}
            payload.update(kw)
            r = llm_client.post("/v1/chat/completions", payload)
        except Exception as e:
            out.append({"id": t["id"], "family": t["family"],
                        "err": f"{type(e).__name__}: {e}"})
            continue
        el = time.time() - t0
        txt = r["choices"][0]["message"]["content"]
        u = r.get("usage", {})
        sol = strip_thinking(txt)
        final = checker.extract_final(sol, t["lang"])
        ok = (final is not None
              and checker.check(final, t["gold"], t["checker"]))
        ot = spm.count(t["question"]) + spm.count(sol)
        out.append({"id": t["id"], "family": t["family"], "lang": t["lang"],
                    "ok": ok, "final": final, "gold": t["gold"],
                    "finish": r["choices"][0].get("finish_reason"),
                    "teacher_tokens": u.get("completion_tokens"),
                    "prompt_tokens": u.get("prompt_tokens"),
                    "our_tokens": ot, "elapsed": el,
                    "raw_len": len(txt), "sol_len": len(sol)})
    return out


def summarize(name, res):
    good = [r for r in res if "err" not in r]
    errs = len(res) - len(good)
    if not good:
        return {"mode": name, "n": 0, "errors": errs}
    acc = sum(1 for r in good if r["ok"]) / len(good)
    ot = [r["our_tokens"] for r in good]
    tt = [r["teacher_tokens"] or 0 for r in good]
    el = [r["elapsed"] for r in good]
    trunc = sum(1 for r in good if r["finish"] == "length")
    return {"mode": name, "n": len(good), "errors": errs,
            "accuracy": round(acc, 4),
            "our_tokens_mean": round(statistics.mean(ot), 1),
            "our_tokens_p95": round(sorted(ot)[int(len(ot) * 0.95) - 1], 1),
            "our_tokens_max": max(ot),
            "over_400": sum(1 for x in ot if x > 400),
            "teacher_tokens_mean": round(statistics.mean(tt), 1),
            "elapsed_mean": round(statistics.mean(el), 2),
            "truncated": trunc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--modes", default="off,on")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    spm = SpmCounter()
    tasks = gen_tasks.make_batch(a.seed, a.n)
    # gold для code — из песочницы
    import code_gold
    tasks, e = code_gold.fill_code_gold(tasks)
    if e:
        print(f"!!! песочница: {e} ошибок")
    print(f"задач: {len(tasks)} (seed {a.seed})")

    all_res = {}
    for mode in a.modes.split(","):
        print(f"\n=== режим {mode} ===", flush=True)
        t0 = time.time()
        res = run_mode(tasks, mode, spm)
        all_res[mode] = res
        s = summarize(mode, res)
        print(json.dumps(s, ensure_ascii=False))
        print(f"  время: {time.time() - t0:.0f} с", flush=True)
        # по семействам
        per = {}
        for r in res:
            if "err" in r:
                continue
            per.setdefault(r["family"], []).append(r["ok"])
        print("  по семействам:",
              {k: f"{sum(v)}/{len(v)}" for k, v in sorted(per.items())})

    if a.out:
        Path(a.out).write_text(json.dumps(
            {"summaries": {m: summarize(m, r) for m, r in all_res.items()},
             "results": all_res}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        print(f"\nзаписано -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
