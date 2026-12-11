"""
О29: baseline на замороженном test_tasks.jsonl.

Считает точность модели на тестовом наборе БЕЗ фильтров набора
(отбраковка только техническая: нет строки «Ответ:», ошибка запроса).
Это база для сравнения со 150M до и после SFT.

Режимы:
  teacher — Qwen4-35B-A3B через llama-server (порт 8081)
  qwen3   — qwen3:8b через Ollama (днём, GPU, бот работает)

Запуск:
    python baseline.py --model teacher
    python baseline.py --model qwen3
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checker  # noqa: E402
import filters as F  # noqa: E402

TEST = HERE / "test_tasks.jsonl"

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

SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 40,
            "repeat_penalty": 1.0, "max_tokens": 320}
CHAT_KWARGS = {"chat_template_kwargs": {"enable_thinking": False}}


def ask_teacher(prompt, timeout=600):
    payload = {"model": "local",
               "messages": [{"role": "user", "content": prompt}],
               "stream": False, **SAMPLING, **CHAT_KWARGS}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
                                 data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        o = json.loads(r.read().decode("utf-8"))
    return (o["choices"][0]["message"]["content"],
            o.get("usage", {}).get("completion_tokens"))


def ask_qwen3(prompt, timeout=600):
    """qwen3:8b через Ollama /api/chat, рассуждение ВЫКЛЮЧЕНО.

    Почему "think": False. У qwen3:8b в Ollama 0.40 thinking — отдельное
    поле message.thinking, а content пустой: при num_predict=320 весь
    лимит уходит на рассуждение, и ответ не доходит до «Ответ:».
    Первый прогон без этого флага дал 31/111 верных (проверено:
    baseline_qwen3_think_bug.jsonl), 7 решений с пустым content и
    28 без строки ответа. С think=False content содержит готовое
    решение с «Answer: N» (проверено _q8_probe3.py).
    """
    payload = {"model": "qwen3:8b",
               "messages": [{"role": "user", "content": prompt}],
               "stream": False,
               "think": False,
               "options": {"temperature": 0.0, "top_p": 1.0, "top_k": 40,
                           "repeat_penalty": 1.0, "num_predict": 320}}
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request("http://127.0.0.1:11434/api/chat",
                                 data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        o = json.loads(r.read().decode("utf-8"))
    return o["message"]["content"], o.get("eval_count")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="teacher",
                    choices=["teacher", "qwen3"])
    ap.add_argument("--n", type=int, default=0, help="0 = все 450")
    ap.add_argument("--out", default=None)
    ap.add_argument("--until", default=None,
                    help="мягкий дедлайн ЧЧ:ММ: цикл сам остановится "
                         "и напечатает статистику по сделанной части")
    a = ap.parse_args()

    deadline = None
    if a.until:
        import datetime as dt
        hh, mm = (int(x) for x in a.until.split(":"))
        deadline = dt.datetime.now().replace(hour=hh, minute=mm,
                                             second=0, microsecond=0)
        print(f"мягкий дедлайн: {deadline:%H:%M}")

    tasks = [json.loads(ln) for ln in
             TEST.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if a.n:
        tasks = tasks[:a.n]
    print(f"модель: {a.model}, задач: {len(tasks)}")

    ask = ask_teacher if a.model == "teacher" else ask_qwen3

    out_path = Path(a.out) if a.out else (
        HERE / f"baseline_{a.model}.jsonl")
    fp = open(out_path, "a", encoding="utf-8")

    per = {}
    per_ood = {True: [0, 0], False: [0, 0]}
    lang_stat = {}
    n_ok = n_ans = n_err = 0
    done_n = 0
    stopped = None
    t0 = time.time()

    for i, t in enumerate(tasks):
        if deadline is not None:
            import datetime as dt
            if dt.datetime.now() >= deadline:
                stopped = f"дедлайн {a.until}"
                break
        tpl = PROMPT_RU if t["lang"] == "ru" else PROMPT_EN
        prompt = tpl.format(q=t["question"])
        try:
            raw, ctok = ask(prompt)
        except Exception as e:
            n_err += 1
            print(f"  !!! {t['id']}: {type(e).__name__}: {str(e)[:120]}")
            continue
        done_n += 1

        sol = F.strip_thinking(raw)
        final = checker.extract_final(sol, t["lang"])
        ok = (final is not None
              and checker.check(final, t["gold"], t["checker"]))
        if final is not None:
            n_ans += 1
        if ok:
            n_ok += 1

        fam = t["family"]
        per.setdefault(fam, [0, 0])
        per[fam][1] += 1
        if ok:
            per[fam][0] += 1
        ood = bool(t.get("ood"))
        per_ood[ood][1] += 1
        if ok:
            per_ood[ood][0] += 1
        lg = t["lang"]
        lang_stat.setdefault(lg, [0, 0])
        lang_stat[lg][1] += 1
        if ok:
            lang_stat[lg][0] += 1

        rec = {"id": t["id"], "family": fam, "lang": lg, "ood": ood,
               "tpl": t.get("tpl"), "question": t["question"],
               "gold": t["gold"], "final": final, "ok": ok,
               "solution": sol, "completion_tokens": ctok,
               "model": a.model, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fp.flush()

        if (i + 1) % 25 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(tasks)} ok={n_ok} "
                  f"({n_ok/max(done_n,1)*100:.1f}%)  {el/60:.1f} мин", flush=True)

    fp.close()
    el = time.time() - t0
    print()
    print(f"=== BASELINE {a.model} ===")
    if stopped:
        print(f"  ОСТАНОВКА: {stopped} — набор НЕ пройден полностью")
    print(f"  задач в наборе: {len(tasks)}, обработано: {done_n}, "
          f"ошибок запроса: {n_err}")
    print(f"  с ответом: {n_ans} ({n_ans/max(done_n,1)*100:.1f}%)")
    print(f"  верных: {n_ok} ({n_ok/max(done_n,1)*100:.1f}%)")
    print(f"  время: {el/60:.1f} мин")
    print("  по семействам:")
    for f in sorted(per):
        a_, b_ = per[f]
        print(f"    {f:9s}: {a_}/{b_} = {a_/b_*100:.1f}%")
    print("  по языкам:")
    for k in sorted(lang_stat):
        a_, b_ = lang_stat[k]
        print(f"    {k}: {a_}/{b_} = {a_/b_*100:.1f}%")
    print("  OOD / обычные:")
    for k in (False, True):
        a_, b_ = per_ood[k]
        if b_:
            print(f"    {'OOD' if k else 'обычные'}: {a_}/{b_} = {a_/b_*100:.1f}%")
    print(f"  файл: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
