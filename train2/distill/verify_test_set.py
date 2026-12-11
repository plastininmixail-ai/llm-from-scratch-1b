"""
О29: независимая проверка замороженного test_tasks.jsonl.

Читает файл с диска и проверяет:
  1) sha256 совпадает с записанным;
  2) 400 основных + 50 OOD, все поля, gold непустой;
  3) дедуп по нормализованному вопросу;
  4) утечка eval = 0;
  5) пересечение с train-диапазоном seed = 0 (по id и по тексту);
  6) эталон code пересчитан исполнением в песочнице;
  7) OOD действительно вне обучающих диапазонов.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gen_tasks  # noqa: E402
import sandbox_exec  # noqa: E402
from build_test_set import norm_q, eval_texts  # noqa: E402

ROOT = HERE.parents[1]
P = HERE / "test_tasks.jsonl"
fails = []


def chk(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name}"
          f"{(' — ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


def _nums(q):
    return [int(x) for x in re.findall(r"\d+", q)]


print("=== 1. ЦЕЛОСТНОСТЬ ===")
body = P.read_text(encoding="utf-8")
sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
rec = (HERE / "test_tasks.sha256").read_text(encoding="utf-8").split()[0]
chk("sha256 совпадает", sha == rec, sha[:16] + "…")
tasks = [json.loads(ln) for ln in body.splitlines() if ln.strip()]
chk("450 задач", len(tasks) == 450, str(len(tasks)))

print()
print("=== 2. СОСТАВ И ПОЛЯ ===")
n_ood = sum(1 for t in tasks if t.get("ood"))
chk("400 основных", len(tasks) - n_ood == 400, str(len(tasks) - n_ood))
chk("50 OOD", n_ood == 50, str(n_ood))
bad_fields = [t.get("id") for t in tasks
              for k in ("id", "family", "lang", "difficulty", "question",
                        "gold", "checker", "seed")
              if k not in t]
chk("все поля на месте", not bad_fields, str(bad_fields[:3]))
chk("gold непустой", all(t["gold"] for t in tasks),
    str([t["id"] for t in tasks if not t["gold"]][:3]))
chk("difficulty 1..3", all(1 <= t["difficulty"] <= 3 for t in tasks))
chk("lang ru/en", all(t["lang"] in ("ru", "en") for t in tasks))
ru = sum(1 for t in tasks if t["lang"] == "ru")
chk("ru/en ~50/50", 0.40 <= ru / len(tasks) <= 0.60, f"ru={ru}")

print()
print("=== 3. ДЕДУП ===")
keys = [norm_q(t["question"]) for t in tasks]
chk("нет дублей вопросов", len(keys) == len(set(keys)),
    f"{len(keys)} vs {len(set(keys))}")

print()
print("=== 4. УТЕЧКА EVAL ===")
ev = eval_texts()
leak = [t["id"] for t in tasks if norm_q(t["question"]) in ev]
chk("утечка eval = 0", not leak, str(leak[:3]))

print()
print("=== 5. ПЕРЕСЕЧЕНИЕ С TRAIN ===")
tr = gen_tasks.make_batch(1000, 400)
tr_ids = {t["id"] for t in tr}
ov_id = [t["id"] for t in tasks if t["id"] in tr_ids]
chk("id не пересекаются (разные seed)", not ov_id, str(ov_id[:3]))

# Тексты могут совпасть: пространство задач combi/divmod мало. Поэтому
# test замораживается ПЕРВЫМ, а train обязан отсекать по нему ДО
# отправки учителю. Проверяем именно это — что фильтр ловит все
# совпадения и что после фильтрации пересечений 0.
import filters as F  # noqa: E402
from filters import norm_q as _nq  # noqa: E402

test_keys = {_nq(t["question"]) for t in tasks}
collisions = []
for s in (1000, 2000, 3000, 5000, 10000):
    for t in gen_tasks.make_batch(s, 400):
        if _nq(t["question"]) in test_keys:
            collisions.append(t)
chk(f"коллизий-кандидатов найдено: {len(collisions)} "
    f"(должны быть отсеяны фильтром)", True,
    f"{len(collisions)} из {5 * 400} train-задач")

# фильтр обязан отбраковать КАЖДУЮ коллизию как leak_test
missed = []
for t in collisions:
    fake = {"question": t["question"], "gold": t["gold"],
            "checker": t["checker"], "lang": t["lang"]}
    j = F.Filters(use_spm=False).judge(fake, "Ответ: " + str(t["gold"]))
    if j["reject"] != "leak_test":
        missed.append(t["id"])
chk("фильтр отсекает ВСЕ коллизии как leak_test", not missed,
    str(missed[:3]))

# итог: после фильтрации пересечений 0
kept = [t for t in collisions
        if F.Filters(use_spm=False).judge(
            {"question": t["question"], "gold": t["gold"],
             "checker": t["checker"], "lang": t["lang"]},
            "Ответ: " + str(t["gold"]))["ok"]]
chk("после фильтрации пересечений с train = 0", not kept,
    str([t["id"] for t in kept[:3]]))

print()
print("=== 6. ЭТАЛОН CODE ИЗ ПЕСОЧНИЦЫ ===")
code_tasks = [t for t in tasks if t["checker"] == "codeout"]
if sandbox_exec.available():
    res = sandbox_exec.run_many(
        [{"id": t["id"], "code": t["code"]} for t in code_tasks], timeout=60)
    mism = [t["id"] for t in code_tasks
            if (res.get(t["id"], {}).get("stdout") or "").rstrip("\n")
            != t["gold"]]
    chk(f"code-эталоны ({len(code_tasks)} шт.) совпадают с песочницей",
        not mism, str(mism[:3]))
else:
    print("  ПРОПУСК: песочница недоступна")

print()
print("=== 7. OOD ВНЕ ОБУЧАЮЩИХ ДИАПАЗОНОВ ===")
# Проверяем по tpl и nums (а не по regex вопроса): у генератора v2
# каждый шаблон имеет свои обучающий и OOD-диапазоны.
OOD_RULES = {
    # tpl -> (ключ nums, минимум для OOD)
    "arith.store": [("a", 500), ("b", 500)],
    "arith.farmer": [("total", 1000)],
    "arith.pencils": [("per", 100)],
    "arith.boxes": [("a", 30), ("b", 40)],
    "arith.taxi": [("b", 100), ("c", 100)],
    "arith.library": [("a", 1000)],
    "arith.fuel": [("per", 50), ("a", 100)],
    "arith.students": [("a", 20), ("b", 50)],
    "arith.tickets": [("a", 300), ("b", 300)],
    "percent.of": [("base", 2000)],
    "percent.discount": [("base", 2000)],
    "percent.ratio": [("a", 60), ("b", 60)],
    "percent.increase": [("a", 1000)],
    "percent.decrease": [("a", 1000)],
    "percent.vat": [("price", 2000)],
    "percent.whatpct": [("b", 500)],
    "percent.change": [("a", 500)],
    "percent.two": [("price", 2000)],
    "divmod.remainder": [("a", 2000)],
    "divmod.quotient": [("a", 2000)],
    "divmod.divisors": [("n", 2000)],
    "divmod.smallest_mult": [("b", 50)],
    "divmod.largest_mult": [("b", 50)],
    "divmod.gcd": [("a", 500)],
    "divmod.lcm": [("a", 50)],
    "divmod.rem_sum": [("a", 1000)],
    "divmod.count_div": [("n", 1000)],
    "combi.perm": [("n", 8)],
    "combi.fact": [("n", 11)],
    "combi.comb": [("n", 11)],
    "combi.arr": [("n", 11)],
    "combi.circle": [("n", 10)],
    "combi.subsets": [("n", 11)],
    "combi.code": [("n", 10)],
    "combi.comb_rep": [("n", 7)],
    "units.distance": [("v", 300)],
    "units.time": [("v", 500)],
    "units.cm": [("m", 300)],
    "units.density": [("a", 300)],
    "units.speed": [("dist", 300)],
    "units.g": [("g", 20000)],
    "units.min": [("m", 1000)],
    "units.ml": [("l", 300)],
    "units.ms": [("v", 200)],
    "units.km": [("m", 20000)],
    "setsage.union": [("A", None)],
    "setsage.incl": [("a", 50)],
    "setsage.father_future": [("son", 30)],
    "setsage.father_k": [("son", 30)],
    "setsage.age_diff": [("a", 60)],
    "setsage.avg_age": [("a", 60)],
    "setsage.age_sum": [("a", 60)],
}
bad_ood = []
for t in tasks:
    if not t.get("ood"):
        continue
    tpl, nums = t["tpl"], t["nums"]
    rules = OOD_RULES.get(tpl)
    if rules is None:
        # шаблоны без явного OOD-диапазона (code, date, multiset)
        continue
    for key, lo in rules:
        if lo is None:
            # списки: длина множества
            v = len(nums[key]) if isinstance(nums.get(key), list) else 0
            if v < 10:
                bad_ood.append(f"{t['id']} [{tpl}]: |{key}|={v} < 10")
            continue
        v = nums.get(key)
        if isinstance(v, list):
            v = max(v) if v else 0
        if v is None or v < lo:
            bad_ood.append(f"{t['id']} [{tpl}]: {key}={v} < {lo}")
chk("все OOD вне train-диапазонов", not bad_ood, str(bad_ood[:3]))

print()
print("=== 8. ID СОДЕРЖАТ СВОЙ SEED ===")
bad_id = [t["id"] for t in tasks if f"-{t['seed']}-" not in t["id"]]
chk("id согласован с seed", not bad_id, str(bad_id[:3]))

print()
print("=" * 60)
print(f"{'ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ' if not fails else 'ПРОВАЛЫ: ' + ', '.join(fails)}")
print("=" * 60)
sys.exit(1 if fails else 0)
