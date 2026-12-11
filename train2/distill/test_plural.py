"""
О29: юнит-тест согласования числительных.

Требуемые Филом случаи: 1, 2, 5, 11, 12, 21, 22, 25, 111, 112.
Плюс проверка на ВСЕХ существительных из таблиц и на отсутствие
несогласованных конструкций в сгенерированных ru-вопросах.
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gen_tasks  # noqa: E402
from ru_plural import (E, N, NA, NG, NI, NP, NOUNS, NOUNS_ACC,  # noqa: E402
                       NOUNS_GEN, NOUNS_IZ, NOUNS_PO, plural_ru)

fails = []


def chk(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name}"
          f"{(' — ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


print("=== 1. ТРЕБУЕМЫЕ СЛУЧАИ (карандаш) ===")
EXPECT = {
    1: "карандаш", 2: "карандаша", 5: "карандашей",
    11: "карандашей", 12: "карандашей",
    21: "карандаш", 22: "карандаша", 25: "карандашей",
    111: "карандашей", 112: "карандашей",
}
for n, want in EXPECT.items():
    got = plural_ru(n, NOUNS["pencil"])
    chk(f"{n:4d} -> {want}", got == want, f"получено {got}")

print()
print("=== 2. ВСЕ ТАБЛИЦЫ: границы 1/2/5/11/21 ===")
ALL_TABLES = {
    "NOUNS": NOUNS, "NOUNS_GEN": NOUNS_GEN, "NOUNS_IZ": NOUNS_IZ,
    "NOUNS_ACC": NOUNS_ACC, "NOUNS_PO": NOUNS_PO,
}
for tname, table in ALL_TABLES.items():
    for noun, forms in table.items():
        ok = (plural_ru(1, forms) == forms[0]
              and plural_ru(2, forms) == forms[1]
              and plural_ru(5, forms) == forms[2]
              and plural_ru(11, forms) == forms[2]
              and plural_ru(21, forms) == forms[0])
        chk(f"{tname}.{noun}", ok,
            f"{plural_ru(1,forms)}/{plural_ru(2,forms)}/"
            f"{plural_ru(5,forms)}/{plural_ru(11,forms)}/"
            f"{plural_ru(21,forms)}")

print()
print("=== 3. СБОРКА ФРАЗ ===")
chk("N(1,'pencil')", N(1, "pencil") == "1 карандаш", N(1, "pencil"))
chk("N(2,'pencil')", N(2, "pencil") == "2 карандаша", N(2, "pencil"))
chk("N(5,'pencil')", N(5, "pencil") == "5 карандашей", N(5, "pencil"))
chk("N(11,'sheep')", N(11, "sheep") == "11 овец", N(11, "sheep"))
chk("N(1,'sheep')", N(1, "sheep") == "1 овца", N(1, "sheep"))
chk("NG(2,'day_gen')", NG(2, "day_gen") == "2 дня", NG(2, "day_gen"))
chk("NG(1,'day_gen')", NG(1, "day_gen") == "1 день", NG(1, "day_gen"))
# падежи, которых раньше не было (msg_059, п.1)
chk("NI(1,'person')", NI(1, "person") == "1 человека", NI(1, "person"))
chk("NI(2,'person')", NI(2, "person") == "2 человек", NI(2, "person"))
chk("NI(5,'book')", NI(5, "book") == "5 книг", NI(5, "book"))
chk("NI(21,'box')", NI(21, "box") == "21 коробки", NI(21, "box"))
chk("NA(1,'book')", NA(1, "book") == "1 книгу", NA(1, "book"))
chk("NA(3,'book')", NA(3, "book") == "3 книги", NA(3, "book"))
chk("NA(2,'person')", NA(2, "person") == "2 человека", NA(2, "person"))
chk("NP(1,'person')", NP(1, "person") == "1 человеку", NP(1, "person"))
chk("NP(5,'person')", NP(5, "person") == "5 человек", NP(5, "person"))
chk("NP(1,'detail')", NP(1, "detail") == "1 детали", NP(1, "detail"))

print()
print("=== 4. НЕТ НЕСОГЛАСОВАННЫХ КОНСТРУКЦИЙ В ru-ВОПРОСАХ ===")
ALL_FORMS = {}
for table in ALL_TABLES.values():
    for noun, forms in table.items():
        for f in forms:
            ALL_FORMS.setdefault(f, []).append(forms)

# «2025 года» — норма: год в датах стоит в родительном падеже;
# «2065 год» — тоже норма: «является ли 2065 год високосным».
# Год — это номер, а не счётный предмет, из проверки исключаем.
YEAR_GEN = re.compile(r"\b\d{4}\s+год(?:а)?\b")

tasks = gen_tasks.make_batch(2000, 600)
ru = [t for t in tasks if t["lang"] == "ru"]
bad = []
for t in ru:
    q = YEAR_GEN.sub("", t["question"])
    for m in re.finditer(r"\b(\d+)\s+([а-яё]+)\b", q):
        n, word = int(m.group(1)), m.group(2)
        if word not in ALL_FORMS:
            continue
        ok = any(plural_ru(n, forms) == word for forms in ALL_FORMS[word])
        if not ok:
            want = sorted({plural_ru(n, forms)
                           for forms in ALL_FORMS[word]})
            bad.append((t["id"], n, word, want))
chk(f"проверено {len(ru)} ru-вопросов", not bad, f"ошибок {len(bad)}")
for rid, n, word, want in bad[:20]:
    print(f"    {rid}: «{n} {word}» -> нужно {want}")

print()
print("=== 4b. КОНТЕКСТНЫЕ ПРОВЕРКИ (предлог -> своя таблица) ===")
# Общая проверка выше пропускает ошибку, если слово есть в НЕСКОЛЬКИХ
# таблицах («человека» есть и в NOUNS_IZ, и в NOUNS_ACC). Поэтому
# проверяем строго по контексту: предлог однозначно задаёт падеж.
CONTEXT = [
    (r"[Ии]з\s+(\d+)\s+([а-яё]+)\b", NOUNS_IZ, "из"),
    (r"\bпо\s+(\d+)\s+([а-яё]+)\b", NOUNS_PO, "по"),
    (r"\bпо\s+(\d+)\s+([а-яё]+)\b",
     {"seat_dat": NOUNS_GEN["seat_dat"]}, "по (места)"),
    (r"[Вв]ыбрать\s+(\d+)\s+([а-яё]+)\b", NOUNS_ACC, "выбрать"),
    (r"[Вв]ыбирают\s+(\d+)\s+([а-яё]+)\b", NOUNS_ACC, "выбирают"),
    (r"[Чч]ерез\s+(\d+)\s+([а-яё]+)\b", {"day_gen": NOUNS_GEN["day_gen"]},
     "через"),
    (r"\bза\s+(\d+)\s+([а-яё]+)\b", {"day_gen": NOUNS_GEN["day_gen"]}, "за"),
    (r"[Мм]ежду\s+(\d+)\s+([а-яё]+)\b",
     {"child_ins": NOUNS_GEN["child_ins"]}, "между"),
]
ctx_bad = []
for t in ru:
    q = t["question"]
    for rx, table, label in CONTEXT:
        for m in re.finditer(rx, q):
            n, word = int(m.group(1)), m.group(2)
            forms = None
            for f in table.values():
                if word in f:
                    forms = f
                    break
            if forms is None:
                continue          # слово не из этой таблицы — не наш случай
            if plural_ru(n, forms) != word:
                ctx_bad.append((t["id"], label, n, word, plural_ru(n, forms)))
chk(f"контекстных ошибок: {len(ctx_bad)}", not ctx_bad)
for rid, label, n, word, want in ctx_bad[:20]:
    print(f"    {rid}: «{label} {n} {word}» -> нужно «{n} {want}»")

print()
print("=== 5. МЕСЯЦ В ИМЕНИТЕЛЬНОМ ПАДЕЖЕ ===")
months_bad = [t["id"] for t in ru
              if t["tpl"] == "date.daysinmonth"
              and re.search(r"месяце «(января|февраля|марта|апреля|мая|июня|"
                            r"июля|августа|сентября|октября|ноября|"
                            r"декабря)»", t["question"])]
chk("нет «месяце «февраля»»", not months_bad, str(months_bad[:3]))

print()
print("=== 6. АНГЛИЙСКИЕ ФОРМЫ ===")
chk("E(1,'pencil')", E(1, "pencil") == "1 pencil", E(1, "pencil"))
chk("E(2,'pencil')", E(2, "pencil") == "2 pencils", E(2, "pencil"))
chk("E(2,'person')", E(2, "person") == "2 people", E(2, "person"))
chk("E(2,'sheep')", E(2, "sheep") == "2 sheep", E(2, "sheep"))

print()
print("=" * 60)
print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not fails else
      f"ПРОВАЛЫ ({len(fails)}): " + ", ".join(fails[:10]))
print("=" * 60)
sys.exit(1 if fails else 0)
