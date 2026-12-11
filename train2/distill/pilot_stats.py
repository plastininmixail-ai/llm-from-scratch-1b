"""
О29: статистика по текущему pilot.jsonl (для отчёта).

Считает по фактическим записям, а не по счётчику в логе.
"""
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = HERE / "pilot.jsonl"
LP = HERE / "pilot_long.jsonl"

recs = []
for p in (P, LP):
    if not p.exists():
        continue
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                recs.append(json.loads(ln))
            except Exception:
                pass

print(f"ЗАПИСЕЙ: {len(recs)}")
if not recs:
    sys.exit(0)

ok = [r for r in recs if r.get("ok")]
print(f"принято (ok=true): {len(ok)} = {len(ok)/len(recs)*100:.1f}%")
print(f"отбраковано: {len(recs)-len(ok)}")
print()

print("ПРИЧИНЫ ОТБРАКОВКИ:")
for k, v in Counter(r.get("reject") for r in recs if not r.get("ok")).most_common():
    print(f"  {k}: {v}")
print()

print("ПО СЕМЕЙСТВАМ (принято / всего):")
fam = {}
for r in recs:
    f = r["family"]
    fam.setdefault(f, [0, 0])
    fam[f][1] += 1
    if r.get("ok"):
        fam[f][0] += 1
for f in sorted(fam):
    a, b = fam[f]
    print(f"  {f:9s}: {a}/{b} = {a/b*100:.1f}%")
print()

print("ПО ЯЗЫКАМ:")
lang = {}
for r in recs:
    lang.setdefault(r["lang"], [0, 0])
    lang[r["lang"]][1] += 1
    if r.get("ok"):
        lang[r["lang"]][0] += 1
for k in sorted(lang):
    a, b = lang[k]
    print(f"  {k}: {a}/{b} = {a/b*100:.1f}%")
print()

print("ПО СЛОЖНОСТИ:")
dif = {}
for r in recs:
    dif.setdefault(r["difficulty"], [0, 0])
    dif[r["difficulty"]][1] += 1
    if r.get("ok"):
        dif[r["difficulty"]][0] += 1
for k in sorted(dif):
    a, b = dif[k]
    print(f"  difficulty {k}: {a}/{b} = {a/b*100:.1f}%")
print()

ot = [r["our_tokens"] for r in recs if r.get("our_tokens")]
tt = [r["teacher_tokens"] for r in recs if r.get("teacher_tokens")]
el = [r["elapsed"] for r in recs if r.get("elapsed")]
if ot:
    print("НАШИ SPM-ТОКЕНЫ (вопрос+решение):")
    print(f"  mean={statistics.mean(ot):.1f} median={statistics.median(ot):.0f} "
          f"p95={sorted(ot)[int(len(ot)*0.95)-1]} max={max(ot)}")
    print(f"  >400 (в корзину long): {sum(1 for x in ot if x > 400)}")
if tt:
    print(f"ТОКЕНЫ УЧИТЕЛЯ: mean={statistics.mean(tt):.1f} max={max(tt)}")
if el:
    print(f"ВРЕМЯ НА ЗАДАЧУ: mean={statistics.mean(el):.2f} с, "
          f"сумма {sum(el)/60:.1f} мин")
    # реальная скорость по времени задач (без учёта пауз)
    rate = len(recs) / (sum(el) / 3600) if sum(el) else 0
    print(f"СКОРОСТЬ (по времени запросов): {rate:.0f} задач/ч")
print()

print("ДЛИНА РЕШЕНИЯ (символы):")
sl = [len(r.get("solution") or "") for r in ok]
if sl:
    print(f"  mean={statistics.mean(sl):.0f} max={max(sl)}")

print()
print("ПРИМЕР ПРИНЯТОЙ ЗАПИСИ:")
if ok:
    r = ok[0]
    print(f"  id={r['id']} family={r['family']} lang={r['lang']} "
          f"difficulty={r['difficulty']}")
    print(f"  question: {r['question'][:150]}")
    print(f"  gold={r['gold']!r} final={r['final']!r}")
    print(f"  our_tokens={r['our_tokens']} teacher_tokens={r['teacher_tokens']} "
          f"elapsed={r['elapsed']}")
    print(f"  solution: {(r.get('solution') or '')[:300]}")

print()
print("МЕТАДАННЫЕ:")
if recs:
    r = recs[0]
    print(f"  model_sha={r.get('model_sha','')[:16]}…")
    print(f"  llama_build={r.get('llama_build')} ({r.get('llama_build_sha')})")
    print(f"  sampling={r.get('sampling')}")
    print(f"  chat_kwargs={r.get('chat_kwargs')}")
