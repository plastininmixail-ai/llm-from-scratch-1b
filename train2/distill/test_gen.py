"""
О29: юнит-тесты генератора v2 и чекера.

Ключевое условие приёмки: ЭТАЛОНЫ ПЕРЕСЧИТАНЫ НЕЗАВИСИМО.
Ответ заново вычисляется из поля nums (числа задачи) по СВОЕЙ
формуле, а не берётся из поля gold.

Запуск:
    python test_gen.py
    python -m pytest train2/distill/test_gen.py -q
"""
import datetime as dt
import itertools
import math
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checker  # noqa: E402
import gen_tasks  # noqa: E402
from ru_plural import (NOUNS, NOUNS_ACC, NOUNS_GEN, NOUNS_IZ,  # noqa: E402
                       NOUNS_PO, plural_ru)

FAMS = gen_tasks.FAMILIES


# ======================================================== детерминизм
def test_determinism_same_process():
    a = gen_tasks.make_batch(2000, 40)
    b = gen_tasks.make_batch(2000, 40)
    assert [t["id"] for t in a] == [t["id"] for t in b]
    assert [t["question"] for t in a] == [t["question"] for t in b]
    assert [t["gold"] for t in a] == [t["gold"] for t in b]


def test_determinism_other_process():
    code = ("import sys, json; sys.path.insert(0, %r); "
            "import gen_tasks as g; "
            "print(json.dumps([t['question'] for t in "
            "g.make_batch(2000, 8)], ensure_ascii=False))" % str(HERE))
    outs = []
    for _ in range(2):
        p = subprocess.run([sys.executable, "-c", code],
                           capture_output=True, timeout=120)
        assert p.returncode == 0, p.stderr.decode("utf-8", "replace")[:500]
        outs.append(p.stdout.decode("utf-8"))
    assert outs[0] == outs[1], "генератор недетерминирован между процессами"


def test_different_seeds_differ():
    a = gen_tasks.make_batch(2000, 16)
    b = gen_tasks.make_batch(3000, 16)
    assert [t["question"] for t in a] != [t["question"] for t in b]


def test_train_and_test_seeds_disjoint():
    tr = gen_tasks.make_batch(2000, 200)
    te = gen_tasks.make_batch(900000, 400)
    assert not (set(t["id"] for t in tr) & set(t["id"] for t in te))


def test_fields_present():
    for t in gen_tasks.make_batch(2000, 160):
        for k in ("id", "family", "lang", "difficulty", "question",
                  "gold", "checker", "seed", "tpl", "nums"):
            assert k in t, f"нет поля {k} в {t.get('id')}"
        assert t["lang"] in ("ru", "en")
        assert 1 <= t["difficulty"] <= 3
        assert t["checker"] in ("number", "weekday", "date", "codeout")
        assert isinstance(t["nums"], dict) and t["nums"], \
            f"{t['id']}: пустой nums"


def test_lang_balance():
    ts = gen_tasks.make_batch(2000, 800)
    ru = sum(1 for t in ts if t["lang"] == "ru")
    frac = ru / len(ts)
    assert 0.40 <= frac <= 0.60, f"ru={frac:.2f}"


def test_family_balance():
    ts = gen_tasks.make_batch(2000, 400)
    per = {}
    for t in ts:
        per[t["family"]] = per.get(t["family"], 0) + 1
    for f in FAMS:
        assert per.get(f, 0) >= 40, f"{f}: {per.get(f)}"


def test_scenarios_per_family():
    """>= 8 сюжетов на семейство (требование Фила)."""
    counts = gen_tasks.scenario_counts()
    for f in FAMS:
        if f == "code":
            # у code один генератор, но 14 шаблонов кода x 4 формулировки
            assert counts[f] >= 1
            continue
        assert counts[f] >= 8, f"{f}: только {counts[f]} сюжетов"


def test_templates_per_family():
    """Число уникальных шаблонов (tpl) на семейство."""
    ts = gen_tasks.make_batch(2000, 800)
    per = {}
    for t in ts:
        per.setdefault(t["family"], set()).add(t["tpl"])
    for f in FAMS:
        if f == "code":
            continue
        assert len(per[f]) >= 8, f"{f}: шаблонов {len(per[f])}"


def test_dup_rate():
    """Доля дублей по нормализованному вопросу < 2%."""
    from filters import norm_q
    ts = gen_tasks.make_batch(2000, 1000)
    keys = [norm_q(t["question"]) for t in ts]
    dup = len(keys) - len(set(keys))
    frac = dup / len(keys)
    assert frac < 0.02, f"дублей {dup}/{len(keys)} = {frac*100:.2f}%"


# ======================================================== независимый пересчёт
def _g(t):
    """gold как Fraction/строка + nums."""
    return t["gold"], t["nums"], t["tpl"], t["lang"]


def test_arith_independent():
    for t in gen_tasks.make_batch(2000, 500, ["arith"]):
        gold, n, tpl, _ = _g(t)
        if tpl == "arith.store":
            exp = n["a"] + n["b"] - n["c"]
        elif tpl == "arith.farmer":
            total = n["a"] + n["b"]
            exp = total - total // 3
        elif tpl == "arith.pencils":
            exp = n["a"] // n["kids"] - n["gave"]
        elif tpl == "arith.boxes":
            exp = n["a"] * n["b"] - n["c"]
        elif tpl == "arith.taxi":
            exp = n["a"] * n["b"] + n["c"]
        elif tpl == "arith.library":
            exp = n["a"] - n["b"] + n["c"]
        elif tpl == "arith.fuel":
            exp = n["a"] - n["per"] * n["days"]
        elif tpl == "arith.students":
            exp = n["a"] * n["b"] - n["c"]
        elif tpl == "arith.tickets":
            exp = n["total"] - n["a"] - n["b"]
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")
        assert Fraction(gold) == Fraction(exp), \
            f"{t['id']} [{tpl}]: {t['question']!r} exp={exp} gold={gold}"


def test_percent_independent():
    for t in gen_tasks.make_batch(2000, 500, ["percent"]):
        gold, n, tpl, _ = _g(t)
        if tpl == "percent.of":
            exp = Fraction(n["base"] * n["pct"], 100)
        elif tpl == "percent.discount":
            exp = Fraction(n["base"] * (100 - n["pct"]), 100)
        elif tpl == "percent.ratio":
            assert str(n["a"] * n["k"]) in t["question"]
            exp = Fraction(n["b"] * n["k"])
        elif tpl == "percent.increase":
            exp = Fraction(n["a"] * (100 + n["pct"]), 100)
        elif tpl == "percent.decrease":
            exp = Fraction(n["a"] * (100 - n["pct"]), 100)
        elif tpl == "percent.vat":
            exp = Fraction(n["price"] * (100 + n["pct"]), 100)
        elif tpl == "percent.whatpct":
            exp = Fraction(n["a"] * 100, n["b"])
        elif tpl == "percent.change":
            exp = Fraction((n["b"] - n["a"]) * 100, n["a"])
        elif tpl == "percent.two":
            exp = Fraction(n["price"] * (100 - n["p1"]) * (100 - n["p2"]),
                           10000)
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")
        assert Fraction(gold) == exp, \
            f"{t['id']} [{tpl}]: exp={exp} gold={gold}"


def test_date_independent():
    for t in gen_tasks.make_batch(2000, 500, ["date"]):
        gold, n, tpl, lang = _g(t)
        days = (gen_tasks.RU_DAYS if lang == "ru" else gen_tasks.EN_DAYS)
        if tpl in ("date.dow", "date.dow_after", "date.firstdow"):
            if tpl == "date.firstdow":
                d = dt.date(n["y"], n["m"], 1)
            elif tpl == "date.dow":
                d = dt.date(n["y"], n["m"], n["d"])
            else:
                d = dt.date(n["y"], n["m"], n["d"]) + \
                    dt.timedelta(days=n["n"])
            exp = days[d.weekday()]
            assert gold == exp, f"{t['id']} [{tpl}]: exp={exp} gold={gold}"
        elif tpl in ("date.after", "date.before"):
            d = dt.date(n["y"], n["m"], n["d"])
            delta = n["n"] if tpl == "date.after" else -n["n"]
            exp = (d + dt.timedelta(days=delta)).strftime("%d.%m.%Y")
            assert gold == exp, f"{t['id']} [{tpl}]: exp={exp} gold={gold}"
        elif tpl == "date.diff":
            d = dt.date(n["y"], n["m"], n["d"])
            o = d + dt.timedelta(days=n["n"])
            exp = (o - d).days
            assert Fraction(gold) == exp, f"{t['id']} [{tpl}]"
        elif tpl == "date.dayofyear":
            d = dt.date(n["y"], n["m"], n["d"])
            exp = d.timetuple().tm_yday
            assert Fraction(gold) == exp, f"{t['id']} [{tpl}]"
        elif tpl == "date.daysinmonth":
            first = dt.date(n["y"], n["m"], 1)
            nxt = (dt.date(n["y"] + 1, 1, 1) if n["m"] == 12
                   else dt.date(n["y"], n["m"] + 1, 1))
            exp = (nxt - first).days
            assert Fraction(gold) == exp, f"{t['id']} [{tpl}]"
        elif tpl == "date.leap":
            y = n["y"]
            exp = 1 if ((y % 4 == 0 and y % 100 != 0) or y % 400 == 0) else 0
            assert Fraction(gold) == exp, f"{t['id']} [{tpl}]"
        elif tpl == "date.since_ny":
            d = dt.date(n["y"], n["m"], n["d"])
            exp = d.timetuple().tm_yday - 1
            assert Fraction(gold) == exp, f"{t['id']} [{tpl}]"
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")


def test_divmod_independent():
    for t in gen_tasks.make_batch(2000, 500, ["divmod"]):
        gold, n, tpl, _ = _g(t)
        if tpl == "divmod.remainder":
            exp = n["a"] % n["b"]
        elif tpl == "divmod.quotient":
            exp = n["a"] // n["b"]
        elif tpl == "divmod.divisors":
            # независимо: перебором
            x = n["n"]
            exp = sum(1 for i in range(1, x + 1) if x % i == 0)
        elif tpl == "divmod.smallest_mult":
            b, v = n["b"], n["n"]
            exp = (v // b + 1) * b
        elif tpl == "divmod.largest_mult":
            b, v = n["b"], n["n"]
            exp = (v - 1) // b * b
        elif tpl == "divmod.gcd":
            # независимо: перебором
            a, b = n["a"], n["b"]
            exp = max(i for i in range(1, min(a, b) + 1)
                      if a % i == 0 and b % i == 0)
        elif tpl == "divmod.lcm":
            a, b = n["a"], n["b"]
            g = max(i for i in range(1, min(a, b) + 1)
                    if a % i == 0 and b % i == 0)
            exp = a * b // g
        elif tpl == "divmod.rem_sum":
            exp = (n["a"] + n["b"]) % n["c"]
        elif tpl == "divmod.count_div":
            exp = sum(1 for i in range(1, n["n"] + 1) if i % n["d"] == 0)
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")
        assert Fraction(gold) == Fraction(exp), \
            f"{t['id']} [{tpl}]: exp={exp} gold={gold}"


def test_combi_independent():
    """Независимый пересчёт ПЕРЕБОРОМ (itertools), как просил Фил."""
    for t in gen_tasks.make_batch(2000, 500, ["combi"]):
        gold, n, tpl, _ = _g(t)
        if tpl == "combi.perm":
            exp = len(list(itertools.permutations(range(n["n"]))))
        elif tpl == "combi.fact":
            exp = len(list(itertools.permutations(range(n["n"]))))
        elif tpl == "combi.comb":
            exp = len(list(itertools.combinations(range(n["n"]), n["k"])))
        elif tpl == "combi.arr":
            exp = len(list(itertools.permutations(range(n["n"]), n["k"])))
        elif tpl == "combi.multiset":
            # перебор: генерируем все перестановки и считаем уникальные
            word = "A" * n["counts"][0]
            for i, c in enumerate(n["counts"][1:], start=1):
                word += chr(ord("A") + i) * c
            exp = len(set(itertools.permutations(word)))
        elif tpl == "combi.comb_rep":
            nn, k = n["n"], n["k"]
            exp = len(list(itertools.combinations_with_replacement(
                range(nn), k)))
        elif tpl == "combi.circle":
            # круговые рассадки: (n-1)! — проверим перебором для малых n
            nn = n["n"]
            if nn <= 7:
                perms = itertools.permutations(range(nn))
                seen = set()
                for p in perms:
                    # канонический вид: начиная с 0
                    i = p.index(0)
                    seen.add(p[i:] + p[:i])
                exp = len(seen)
            else:
                exp = math.factorial(nn - 1)
        elif tpl == "combi.subsets":
            nn = n["n"]
            exp = len(list(itertools.chain.from_iterable(
                itertools.combinations(range(nn), r)
                for r in range(nn + 1))))
        elif tpl == "combi.code":
            nn, k = n["n"], n["k"]
            exp = len(list(itertools.product(range(nn), repeat=k)))
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")
        assert Fraction(gold) == Fraction(exp), \
            f"{t['id']} [{tpl}]: exp={exp} gold={gold}"


def test_combi_unambiguous():
    """
    Формулировки combi должны явно указывать порядок/повторения.

    Для subsets и multiset понятие порядка неприменимо — там
    однозначность задана самим определением, поэтому не проверяем.
    """
    for t in gen_tasks.make_batch(2000, 300, ["combi"]):
        q = t["question"]
        tpl = t["tpl"]
        if tpl == "combi.comb":
            assert "НЕ важен" in q or "does NOT matter" in q, \
                f"{t['id']}: не сказано, что порядок не важен"
        if tpl == "combi.comb_rep":
            assert "НЕ важен" in q or "does NOT matter" in q, \
                f"{t['id']}: не сказано, что порядок не важен"
        if tpl in ("combi.perm", "combi.arr", "combi.code"):
            assert "важен" in q or "matters" in q, \
                f"{t['id']}: не сказано, что порядок важен"
        if tpl in ("combi.comb_rep", "combi.code"):
            assert "повторяться" in q or "may repeat" in q, \
                f"{t['id']}: не сказано про повторения"
        if tpl == "combi.multiset":
            assert "неразличимы" in q or "indistinguishable" in q, \
                f"{t['id']}: не сказано, что одинаковые буквы неразличимы"
        if tpl == "combi.circle":
            assert "поворотом" in q or "rotating" in q or "rotation" in q, \
                f"{t['id']}: не сказано про поворот"


def test_units_independent():
    for t in gen_tasks.make_batch(2000, 500, ["units"]):
        gold, n, tpl, _ = _g(t)
        if tpl == "units.distance":
            exp = Fraction(n["v"] * n["t"])
        elif tpl == "units.time":
            exp = Fraction(n["dist"], n["v"])
        elif tpl == "units.cm":
            exp = Fraction(n["m"] * 100)
        elif tpl == "units.density":
            exp = Fraction(n["b"], n["a"])
        elif tpl == "units.speed":
            exp = Fraction(n["dist"], n["t"])
        elif tpl == "units.g":
            exp = Fraction(n["g"], 1000)
        elif tpl == "units.min":
            exp = Fraction(n["m"], 60)
        elif tpl == "units.ml":
            exp = Fraction(n["l"] * 1000)
        elif tpl == "units.ms":
            exp = Fraction(n["v"] * 1000, 3600)
        elif tpl == "units.km":
            exp = Fraction(n["m"], 1000)
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")
        assert Fraction(gold) == exp, f"{t['id']} [{tpl}]: exp={exp} gold={gold}"


def test_setsage_independent():
    for t in gen_tasks.make_batch(2000, 500, ["setsage"]):
        gold, n, tpl, _ = _g(t)
        if tpl == "setsage.union":
            exp = len(set(n["A"]) | set(n["B"]))
        elif tpl == "setsage.inter":
            exp = len(set(n["A"]) & set(n["B"]))
        elif tpl == "setsage.diff":
            exp = len(set(n["A"]) - set(n["B"]))
        elif tpl == "setsage.symdiff":
            exp = len(set(n["A"]) ^ set(n["B"]))
        elif tpl == "setsage.incl":
            exp = n["a"] + n["b"] - n["c"]
        elif tpl == "setsage.father_future":
            exp = n["father"] + n["years"]
        elif tpl == "setsage.father_k":
            exp = Fraction(n["father"] - n["k"] * n["son"], n["k"] - 1)
        elif tpl == "setsage.age_diff":
            exp = n["a"] - n["b"]
        elif tpl == "setsage.avg_age":
            exp = Fraction(n["a"] + n["b"] + n["c"], 3)
        elif tpl == "setsage.age_sum":
            exp = n["a"] + n["b"] + 2 * n["years"]
        else:
            raise AssertionError(f"неизвестный шаблон {tpl}")
        assert Fraction(gold) == Fraction(exp), \
            f"{t['id']} [{tpl}]: exp={exp} gold={gold}"


def test_no_negative_gold():
    """Отрицательный эталон допустим только в age_diff."""
    for t in gen_tasks.make_batch(2000, 800):
        g = t.get("gold")
        if g and re.fullmatch(r"-\d+", str(g)):
            assert t["tpl"] == "setsage.age_diff", \
                f"{t['id']} [{t['tpl']}]: отрицательный эталон {g}"


def test_sanity_conditions():
    """Условия должны быть осмысленными."""
    for t in gen_tasks.make_batch(2000, 800):
        n, tpl = t["nums"], t["tpl"]
        if tpl == "arith.students":
            assert n["c"] <= n["a"] * n["b"] // 2, f"{t['id']}: абсурд"
        if tpl == "arith.boxes":
            assert n["c"] < n["a"] * n["b"], f"{t['id']}: брака больше всего"
        if tpl == "arith.pencils":
            assert n["gave"] < n["per"], f"{t['id']}: отдал больше, чем есть"
        if tpl == "arith.store":
            assert n["c"] <= n["a"] + n["b"], f"{t['id']}: продал больше"
        if tpl == "arith.library":
            assert n["b"] <= n["a"], f"{t['id']}: выдал больше, чем было"
        if tpl == "arith.fuel":
            assert n["per"] * n["days"] <= n["a"], f"{t['id']}: бак пустеет"
        if tpl == "setsage.incl":
            assert n["c"] <= min(n["a"], n["b"]), f"{t['id']}: общих больше"


# ======================================================== чекер
def test_checker_numbers():
    assert checker.check("42", "42", "number")
    assert checker.check(" 42 ", "42", "number")
    assert checker.check("42.", "42", "number")
    assert checker.check("-7", "-7", "number")
    assert checker.check("0,75", "3/4", "number")
    assert checker.check("0.75", "3/4", "number")
    assert checker.check("75%", "3/4", "number")
    assert checker.check("1 000", "1000", "number")
    assert checker.check("1,000,000", "1000000", "number")
    assert checker.check("2/4", "1/2", "number")
    assert checker.check("1 1/2", "3/2", "number")
    assert not checker.check("43", "42", "number")
    assert not checker.check("abc", "42", "number")
    assert not checker.check(None, "42", "number")
    assert not checker.check("", "42", "number")
    assert checker.check("3 часа", "3", "number")
    assert checker.check("433,5 рубля", "867/2", "number")
    assert checker.check("120 овец", "120", "number")
    assert not checker.check("5 яблок и 3 груши", "5", "number")
    assert not checker.check("3 часа 5 минут", "3", "number")


def test_checker_weekday():
    assert checker.check("понедельник", "понедельник", "weekday")
    assert checker.check("Понедельник", "понедельник", "weekday")
    assert checker.check("вторник", "вторник", "weekday")
    assert checker.check("Monday", "Monday", "weekday")
    assert checker.check("monday", "Monday", "weekday")
    assert checker.check("среду", "среда", "weekday")
    assert checker.check("пятницу", "пятница", "weekday")
    assert not checker.check("среда", "четверг", "weekday")
    assert not checker.check("Tuesday", "Monday", "weekday")


def test_checker_date():
    assert checker.check("05.03.2021", "05.03.2021", "date")
    assert checker.check("5.3.2021", "05.03.2021", "date")
    assert checker.check("05/03/2021", "05.03.2021", "date")
    assert not checker.check("06.03.2021", "05.03.2021", "date")
    assert not checker.check("32.13.2021", "05.03.2021", "date")


def test_checker_codeout():
    assert checker.check("16", "16", "codeout")
    assert checker.check("0123456789", "0123456789", "codeout")
    assert checker.check("3 1", "3 1", "codeout")
    assert checker.check("16\n", "16", "codeout")
    assert not checker.check("17", "16", "codeout")
    assert not checker.check("1 6", "16", "codeout")


def test_extract_final():
    assert checker.extract_final("Рассуждаю...\nОтвет: 42", "ru") == "42"
    assert checker.extract_final("Thinking...\nAnswer: 42", "en") == "42"
    assert checker.extract_final("Ответ: 1\nОтвет: 2", "ru") == "2"
    assert checker.extract_final("просто текст", "ru") is None
    assert checker.extract_final("Ответ:", "ru") is None
    assert checker.extract_final("Ответ:   ", "ru") is None
    assert checker.extract_final("Answer: 7", "ru") == "7"


# ======================================================== язык решения
def test_detect_lang_not_fooled():
    """Математика и код не должны считаться чужим языком."""
    import filters as F
    # символы ⌊ ⌋ и переменные — верное русское решение
    s = ("Используем алгоритм Целера (день недели по дате). "
         "Для 5 декабря 2004 года: q=5, m=12, K=4, J=20. "
         "Формула: h = (q + ⌊13(m+1)/5⌋ + K + ⌊K/4⌋ + ⌊J/4⌋ + 5J) mod 7 "
         "= 148 mod 7 = 1, это воскресенье.")
    assert F.detect_lang(s) in ("ru", "other"), F.detect_lang(s)
    # имена функций
    s2 = "max(8, 11, 5) = 11, min(8, 11, 5) = 5, разница равна 6."
    assert F.detect_lang(s2) in ("ru", "other"), F.detect_lang(s2)
    # только формула
    assert F.detect_lang("C(9,4) = 126") == "other"
    # настоящий mismatch ловится
    assert F.detect_lang("We start with 161 kg and add 78 kg. "
                         "Then subtract 39 kg, so the answer is 200.") == "en"
    assert F.detect_lang("Сначала было 161 кг, привезли ещё 78 кг. "
                         "Затем продали 39 кг, осталось 200 кг.") == "ru"


# ======================================================== OOD
def test_ood_differs():
    for t in gen_tasks.make_batch(950000, 50, ood=True):
        assert t["ood"] is True
        n, tpl = t["nums"], t["tpl"]
        if tpl == "arith.store":
            assert max(n["a"], n["b"]) >= 500, f"{t['id']}: не OOD"
        if tpl in ("arith.boxes", "arith.students"):
            assert max(n["a"], n["b"]) >= 30, f"{t['id']}: не OOD"
        if tpl == "divmod.remainder":
            assert n["a"] >= 2000, f"{t['id']}: не OOD"
        if tpl == "units.cm":
            assert n["m"] >= 300, f"{t['id']}: не OOD"
        if tpl == "units.time":
            assert n["v"] >= 500, f"{t['id']}: не OOD"


# ======================================================== песочница
def test_code_gold_from_sandbox():
    import code_gold
    import sandbox_exec
    if not sandbox_exec.available():
        print("  песочница недоступна - пропуск")
        return
    ts = gen_tasks.make_batch(2000, 24, ["code"])
    ts, errs = code_gold.fill_code_gold(ts)
    assert errs == 0, f"ошибок песочницы: {errs}"
    for t in ts:
        assert t["gold"], f"{t['id']}: пустой gold"
        out = sandbox_exec.run_one(t["code"]).rstrip("\n")
        assert out == t["gold"], \
            f"{t['id']}: повторное исполнение {out!r} != {t['gold']!r}"


# ======================================================== грамматика
def test_plural_rule():
    """Требуемые Филом случаи."""
    EXPECT = {1: "карандаш", 2: "карандаша", 5: "карандашей",
              11: "карандашей", 12: "карандашей",
              21: "карандаш", 22: "карандаша", 25: "карандашей",
              111: "карандашей", 112: "карандашей"}
    for n, want in EXPECT.items():
        got = plural_ru(n, NOUNS["pencil"])
        assert got == want, f"{n}: {got} != {want}"


def test_no_grammar_errors_in_ru():
    """
    В ru-вопросах нет несогласованных «N существительное».

    Исключение: «2025 года» — год всегда в родительном падеже,
    это НЕ согласование по числу. Такие пары пропускаем.
    """
    ALL = {}
    for table in (NOUNS, NOUNS_GEN, NOUNS_IZ, NOUNS_ACC, NOUNS_PO):
        for noun, forms in table.items():
            for f in forms:
                ALL.setdefault(f, []).append(forms)
    bad = []
    for t in gen_tasks.make_batch(2000, 800):
        if t["lang"] != "ru":
            continue
        for m in re.finditer(r"\b(\d+)\s+([а-яё]+)\b", t["question"]):
            n, word = int(m.group(1)), m.group(2)
            if word not in ALL:
                continue
            # год: «2025 года» — всегда родительный падеж;
            # «2065 год» в шаблоне про високосный год — именительный
            # падеж, тоже не согласование по числу
            if word in ("года", "год") and 1000 <= n <= 2999:
                continue
            if not any(plural_ru(n, forms) == word for forms in ALL[word]):
                bad.append((t["id"], n, word))
    assert not bad, f"ошибок согласования {len(bad)}: {bad[:5]}"


def _run_all():
    fns = [(k, v) for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    fails = []
    for name, fn in fns:
        try:
            fn()
            print(f"  PASS {name}")
        except AssertionError as e:
            print(f"  FAIL {name}: {str(e)[:200]}")
            fails.append(name)
        except Exception as e:
            print(f"  ERROR {name}: {type(e).__name__}: {str(e)[:200]}")
            fails.append(name)
    print(f"\n{len(fns) - len(fails)}/{len(fns)} PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(_run_all())
