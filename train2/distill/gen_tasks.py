"""
О29: генератор задач для дистилляции (версия 2).

Что изменилось по возврату Фила:
  1) Согласование числительных (ru_plural): «2 дня», «1 карандаш»,
     «183 карандаша», «64 овцы».
  2) >= 8 разных сюжетов и формулировок на семейство и язык
     (раньше было 2-4), плюс варьирование порядка данных в условии.
  3) combi: формулировки однозначны — явно указано, важен порядок
     или нет, с повторениями или без.
  4) Каждая задача несёт tpl (имя шаблона) и nums (числа), чтобы
     тест мог пересчитать эталон НЕЗАВИСИМО.

Задачи и эталоны порождает КОД (детерминированно от seed), не модель.
Учитель пишет только решение.

Запуск:
    python gen_tasks.py --seed 2000 --n 50
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ru_plural import E, N, NA, NG, NI, NP  # noqa: E402

FAMILIES = ["arith", "percent", "date", "divmod", "combi", "units",
            "code", "setsage"]

RU_DAYS = ["понедельник", "вторник", "среда", "четверг", "пятница",
           "суббота", "воскресенье"]
EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
           "Saturday", "Sunday"]
RU_MONTHS = ["января", "февраля", "марта", "апреля", "мая", "июня",
             "июля", "августа", "сентября", "октября", "ноября",
             "декабря"]
RU_MONTHS_NOM = ["январь", "февраль", "март", "апрель", "май", "июнь",
                 "июль", "август", "сентябрь", "октябрь", "ноябрь",
                 "декабрь"]
EN_MONTHS = ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November",
             "December"]


# ======================================================== инфраструктура
def _rng(seed, family, idx):
    """
    Отдельный поток на (seed, family, idx).

    НЕ hash(): хеш строк рандомизируется между процессами.
    """
    key = f"{seed}|{family}|{idx}".encode("utf-8")
    d = hashlib.sha256(key).digest()
    return random.Random(int.from_bytes(d[:8], "big"))


def _int(r, lo, hi, ood=False, olo=None, ohi=None):
    """Число из обучающего или OOD-диапазона."""
    if ood and olo is not None:
        return r.randint(olo, ohi)
    return r.randint(lo, hi)


def _fmt(x):
    """
    Число без хвоста .0; дроби — через Fraction.

    None возвращаем как None: для семейства code эталон заполняется
    позже (исполнением в песочнице). Раньше str(None) давал строку
    "None", и тест ловил gold="None".
    """
    if x is None:
        return None
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        return f"{x.numerator}/{x.denominator}"
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.4f}".rstrip("0").rstrip(".")
    return str(x)


def _task(q, gold, checker="number", diff=1, tpl="", nums=None, **extra):
    d = {"question": q, "gold": _fmt(gold), "checker": checker,
         "difficulty": diff, "tpl": tpl, "nums": nums or {}}
    d.update(extra)
    return d


def _order(r, variants):
    """Выбрать вариант формулировки (варьирование порядка данных)."""
    return variants[r.randrange(len(variants))]


# ======================================================== АРИФМЕТИКА
def a_store(r, lang, ood):
    a = _int(r, 10, 200, ood, 500, 5000)
    b = _int(r, 10, 200, ood, 500, 5000)
    c = _int(r, 5, 200, ood, 200, 3000)
    c = min(c, a + b)
    if lang == "ru":
        v = [f"В магазине было {N(a,'kg')} товара. Утром привезли ещё "
             f"{N(b,'kg')}, а вечером продали {N(c,'kg')}. Сколько "
             f"килограммов осталось?",
             f"Утром в магазин привезли {N(b,'kg')} товара, а вечером "
             f"продали {N(c,'kg')}. До этого в магазине было "
             f"{N(a,'kg')}. Сколько килограммов осталось?",
             f"Вечером продали {N(c,'kg')} товара. Утром привезли "
             f"{N(b,'kg')}, а всего до этого было {N(a,'kg')}. "
             f"Сколько килограммов осталось?"]
    else:
        v = [f"A store had {E(a,'kg')} of goods. In the morning "
             f"{E(b,'kg')} more arrived, and in the evening {E(c,'kg')} "
             f"were sold. How many kilograms are left?",
             f"In the morning {E(b,'kg')} arrived, and in the evening "
             f"{E(c,'kg')} were sold. Before that the store had "
             f"{E(a,'kg')}. How many kilograms are left?",
             f"In the evening {E(c,'kg')} were sold. In the morning "
             f"{E(b,'kg')} arrived, and before that there were "
             f"{E(a,'kg')}. How many kilograms are left?"]
    return _task(_order(r, v), a + b - c, diff=1, tpl="arith.store",
                 nums={"a": a, "b": b, "c": c})


def a_farmer(r, lang, ood):
    b = _int(r, 10, 200, ood, 500, 3000)
    total = _int(r, 30, 400, ood, 1000, 9000)
    if total % 3:
        total += 3 - (total % 3)
    a = total - b
    if a < 1:
        b = max(1, total // 2)
        a = total - b
    gold = total - total // 3
    if lang == "ru":
        v = [f"У фермера было {N(a,'sheep')}. Он купил ещё {N(b,'sheep')}, "
             f"затем продал треть от общего числа. Сколько овец осталось?",
             f"Фермер купил {N(b,'sheep')}, а до этого у него было "
             f"{N(a,'sheep')}. Затем он продал треть от общего числа. "
             f"Сколько овец осталось?"]
    else:
        v = [f"A farmer had {E(a,'sheep')}. He bought {E(b,'sheep')} more, "
             f"then sold one third of the total. How many sheep are left?",
             f"A farmer bought {E(b,'sheep')}, and before that he had "
             f"{E(a,'sheep')}. Then he sold one third of the total. "
             f"How many sheep are left?"]
    return _task(_order(r, v), gold, diff=2, tpl="arith.farmer",
                 nums={"a": a, "b": b, "total": total})


def a_pencils(r, lang, ood):
    kids = r.randint(2, 12)
    per = _int(r, 3, 60, ood, 100, 900)
    a = per * kids
    gave = r.randint(1, per - 1)
    gold = per - gave
    if lang == "ru":
        v = [f"В коробке {N(a,'pencil')}. Их разделили поровну между "
             f"{NG(kids,'child_ins')}, затем каждый ребёнок отдал "
             f"{N(gave,'pencil')} учителю. Сколько карандашей осталось "
             f"у одного ребёнка?",
             f"{NG(kids,'child_ins')} поделили поровну {N(a,'pencil')}. "
             f"После этого каждый отдал {N(gave,'pencil')} учителю. "
             f"Сколько карандашей осталось у одного ребёнка?"]
    else:
        v = [f"There are {E(a,'pencil')} in a box. They were shared equally "
             f"among {E(kids,'child')}, then each child gave "
             f"{E(gave,'pencil')} to the teacher. How many pencils does one "
             f"child have left?",
             f"{E(kids,'child')} shared {E(a,'pencil')} equally. After that "
             f"each gave {E(gave,'pencil')} to the teacher. How many pencils "
             f"does one child have left?"]
    return _task(_order(r, v), gold, diff=3, tpl="arith.pencils",
                 nums={"a": a, "kids": kids, "per": per, "gave": gave})


def a_boxes(r, lang, ood):
    a = _int(r, 2, 20, ood, 30, 90)
    b = _int(r, 2, 30, ood, 40, 200)
    total = a * b
    c = r.randint(1, max(1, total - 1))
    gold = total - c
    if lang == "ru":
        v = [f"На склад привезли {N(a,'box')}, в каждой по {NP(b,'detail')}. "
             f"Затем {N(c,'detail')} брака убрали. Сколько деталей осталось?",
             f"В каждой из {NI(a,'box')} лежит {NP(b,'detail')}. После того "
             f"как убрали {N(c,'detail')} брака, сколько деталей осталось?"]
    else:
        v = [f"{E(a,'box')} arrived, each containing {E(b,'detail')}. Then "
             f"{E(c,'detail')} defective ones were removed. How many parts "
             f"are left?",
             f"Each of {E(a,'box')} holds {E(b,'detail')}. After removing "
             f"{E(c,'detail')} defective ones, how many parts are left?"]
    return _task(_order(r, v), gold, diff=2, tpl="arith.boxes",
                 nums={"a": a, "b": b, "c": c})


def a_taxi(r, lang, ood):
    a = _int(r, 2, 15, ood, 20, 60)
    b = _int(r, 5, 60, ood, 100, 400)
    c = _int(r, 1, 50, ood, 100, 900)
    gold = a * b + c
    if lang == "ru":
        v = [f"Таксист сделал {NA(a,'trip')} по {NP(b,'km')} каждая, "
             f"а затем проехал ещё {N(c,'km')}. Какой путь он проехал?",
             f"Сначала таксист проехал {N(c,'km')}, а потом сделал "
             f"{NA(a,'trip')} по {NP(b,'km')}. Какой путь он проехал?"]
    else:
        v = [f"A taxi driver made {E(a,'trip')} trips of {E(b,'km')} each, "
             f"then drove {E(c,'km')} more. What distance did he cover?",
             f"First the driver covered {E(c,'km')}, then made {E(a,'trip')} "
             f"trips of {E(b,'km')}. What distance did he cover?"]
    return _task(_order(r, v), gold, diff=2, tpl="arith.taxi",
                 nums={"a": a, "b": b, "c": c})


def a_library(r, lang, ood):
    a = _int(r, 50, 400, ood, 1000, 9000)
    b = _int(r, 10, 150, ood, 300, 3000)
    c = _int(r, 10, 150, ood, 300, 3000)
    b = min(b, a)
    gold = a - b + c
    if lang == "ru":
        v = [f"В библиотеке было {N(a,'book')}. Читателям выдали "
             f"{N(b,'book')}, а вернули {N(c,'book')}. Сколько книг "
             f"в библиотеке?",
             f"Читатели вернули {N(c,'book')}, а до этого библиотека "
             f"выдала {N(b,'book')} из {NI(a,'book')}. Сколько книг "
             f"в библиотеке?"]
    else:
        v = [f"A library had {E(a,'book')}. {E(b,'book')} were lent out, "
             f"and {E(c,'book')} were returned. How many books does the "
             f"library have?",
             f"Readers returned {E(c,'book')}, after the library had lent "
             f"{E(b,'book')} of its {E(a,'book')}. How many books does the "
             f"library have?"]
    return _task(_order(r, v), gold, diff=2, tpl="arith.library",
                 nums={"a": a, "b": b, "c": c})


def a_fuel(r, lang, ood):
    per = _int(r, 5, 30, ood, 50, 200)
    days = r.randint(2, 10)
    a = per * days + _int(r, 5, 200, ood, 100, 3000)
    gold = a - per * days
    if lang == "ru":
        v = [f"В баке было {N(a,'liter')} топлива. Расход — "
             f"{N(per,'liter')} в день. Сколько литров останется через "
             f"{NG(days,'day_gen')}?",
             f"Расход топлива — {N(per,'liter')} в день. В баке было "
             f"{N(a,'liter')}. Сколько литров останется через "
             f"{NG(days,'day_gen')}?"]
    else:
        v = [f"A tank held {E(a,'liter')} of fuel. Consumption is "
             f"{E(per,'liter')} per day. How many liters are left after "
             f"{E(days,'day')}?",
             f"Fuel consumption is {E(per,'liter')} per day. The tank held "
             f"{E(a,'liter')}. How many liters are left after {E(days,'day')}?"]
    return _task(_order(r, v), gold, diff=2, tpl="arith.fuel",
                 nums={"a": a, "per": per, "days": days})


def a_students(r, lang, ood):
    a = _int(r, 2, 12, ood, 20, 60)
    b = _int(r, 10, 30, ood, 50, 200)
    total = a * b
    # отсутствующих не больше половины — иначе условие абсурдно
    c = r.randint(1, max(1, total // 2))
    gold = total - c
    if lang == "ru":
        v = [f"В школе {N(a,'class')}, в каждом по {NP(b,'person')}. "
             f"Сегодня отсутствуют {N(c,'person')}. Сколько учеников "
             f"присутствуют?",
             f"Сегодня отсутствуют {N(c,'person')}. В школе {N(a,'class')}, "
             f"в каждом по {NP(b,'person')}. Сколько учеников присутствуют?"]
    else:
        v = [f"A school has {E(a,'class')} with {E(b,'person')} each. "
             f"Today {E(c,'person')} are absent. How many students are "
             f"present?",
             f"Today {E(c,'person')} are absent. The school has "
             f"{E(a,'class')} with {E(b,'person')} each. How many students "
             f"are present?"]
    return _task(_order(r, v), gold, diff=2, tpl="arith.students",
                 nums={"a": a, "b": b, "c": c})


def a_tickets(r, lang, ood):
    a = _int(r, 10, 150, ood, 300, 3000)
    b = _int(r, 10, 150, ood, 300, 3000)
    total = a + b + _int(r, 5, 200, ood, 200, 5000)
    gold = total - a - b
    if lang == "ru":
        v = [f"В кассе было {N(total,'ticket')}. Утром продали {N(a,'ticket')}, "
             f"днём — {N(b,'ticket')}. Сколько билетов осталось?",
             f"Утром продали {N(a,'ticket')}, днём — {N(b,'ticket')}. Всего "
             f"в кассе было {N(total,'ticket')}. Сколько билетов осталось?"]
    else:
        v = [f"A ticket office had {E(total,'ticket')}. In the morning "
             f"{E(a,'ticket')} were sold, and at noon {E(b,'ticket')}. "
             f"How many tickets are left?",
             f"In the morning {E(a,'ticket')} were sold, at noon "
             f"{E(b,'ticket')}. The office had {E(total,'ticket')} in "
             f"total. How many tickets are left?"]
    return _task(_order(r, v), gold, diff=1, tpl="arith.tickets",
                 nums={"a": a, "b": b, "total": total})


ARITH = [a_store, a_farmer, a_pencils, a_boxes, a_taxi, a_library,
         a_fuel, a_students, a_tickets]


# ======================================================== ПРОЦЕНТЫ
PCTS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80]


def p_of(r, lang, ood):
    base = _int(r, 100, 2000, ood, 2000, 9000)
    pct = r.choice(PCTS)
    if lang == "ru":
        q = f"Найдите {pct}% от числа {base}. Ответ дайте числом."
    else:
        q = f"Find {pct}% of the number {base}. Give a number."
    return _task(q, Fraction(base * pct, 100), diff=1, tpl="percent.of",
                 nums={"base": base, "pct": pct})


def p_discount(r, lang, ood):
    base = _int(r, 100, 2000, ood, 2000, 9000)
    pct = r.choice([10, 20, 25, 30, 40, 50])
    if lang == "ru":
        v = [f"Товар стоил {N(base,'ruble')}. Скидка {pct}%. Какова цена "
             f"после скидки?",
             f"Скидка {pct}% действует на товар, который стоил "
             f"{N(base,'ruble')}. Какова цена после скидки?"]
    else:
        v = [f"An item cost {E(base,'ruble')}. The discount is {pct}%. "
             f"What is the price after the discount?",
             f"A {pct}% discount applies to an item that cost "
             f"{E(base,'ruble')}. What is the price after the discount?"]
    return _task(_order(r, v), Fraction(base * (100 - pct), 100), diff=2,
                 tpl="percent.discount", nums={"base": base, "pct": pct})


def p_ratio(r, lang, ood):
    a = _int(r, 2, 40, ood, 60, 400)
    b = _int(r, 2, 40, ood, 60, 400)
    while b == a:
        b = _int(r, 2, 40, ood, 60, 400)
    k = r.choice([2, 3, 4, 5])
    if lang == "ru":
        q = (f"Пропорция: {a} относится к {b} так же, как {a * k} "
             f"относится к x. Найдите x.")
    else:
        q = f"Proportion: {a} is to {b} as {a * k} is to x. Find x."
    return _task(q, b * k, diff=2, tpl="percent.ratio",
                 nums={"a": a, "b": b, "k": k})


def p_increase(r, lang, ood):
    a = _int(r, 50, 500, ood, 1000, 5000)
    pct = r.choice([10, 20, 25, 30, 50])
    if lang == "ru":
        v = [f"Число {a} увеличили на {pct}%. Какое число получилось?",
             f"На {pct}% увеличили число {a}. Какое число получилось?"]
    else:
        v = [f"The number {a} was increased by {pct}%. What is the result?",
             f"By {pct}% the number {a} was increased. What is the result?"]
    return _task(_order(r, v), Fraction(a * (100 + pct), 100), diff=2,
                 tpl="percent.increase", nums={"a": a, "pct": pct})


def p_decrease(r, lang, ood):
    a = _int(r, 50, 500, ood, 1000, 5000)
    pct = r.choice([10, 20, 25, 30, 50])
    if lang == "ru":
        v = [f"Число {a} уменьшили на {pct}%. Какое число получилось?",
             f"На {pct}% уменьшили число {a}. Какое число получилось?"]
    else:
        v = [f"The number {a} was decreased by {pct}%. What is the result?",
             f"By {pct}% the number {a} was decreased. What is the result?"]
    return _task(_order(r, v), Fraction(a * (100 - pct), 100), diff=2,
                 tpl="percent.decrease", nums={"a": a, "pct": pct})


def p_vat(r, lang, ood):
    price = _int(r, 100, 1500, ood, 2000, 9000)
    pct = r.choice([10, 20])
    if lang == "ru":
        v = [f"Цена без НДС — {N(price,'ruble')}. НДС {pct}%. Какова цена "
             f"с НДС?",
             f"НДС {pct}% начисляется на цену {N(price,'ruble')}. Какова "
             f"цена с НДС?"]
    else:
        v = [f"The price without VAT is {E(price,'ruble')}. VAT is {pct}%. "
             f"What is the price with VAT?",
             f"VAT of {pct}% is added to a price of {E(price,'ruble')}. "
             f"What is the price with VAT?"]
    return _task(_order(r, v), Fraction(price * (100 + pct), 100), diff=2,
                 tpl="percent.vat", nums={"price": price, "pct": pct})


def p_whatpct(r, lang, ood):
    b = _int(r, 20, 500, ood, 500, 9000)
    a = r.randint(1, b - 1)
    # Правка 11.12.2026 (О29 §14): формат ответа задан ЯВНО. Эталон
    # 100*a/b в конечную дробь часто не пишется (93.6% задач), и
    # учитель честно отвечает «84.62%» — без указания формата это
    # неоднозначно. Теперь задача требует округления до десятых,
    # и чекер сравнивает по этому округлению.
    if lang == "ru":
        q = (f"Какой процент составляет число {a} от числа {b}? "
             f"Ответ дайте в процентах, округлив до десятых.")
    else:
        q = (f"What percentage is the number {a} of the number {b}? "
             f"Give the answer in percent, rounded to one decimal place.")
    return _task(q, Fraction(a * 100, b), diff=2, tpl="percent.whatpct",
                 nums={"a": a, "b": b}, precision=1)


def p_change(r, lang, ood):
    a = _int(r, 20, 400, ood, 500, 9000)
    pct = r.choice([10, 20, 25, 50, 100])
    b = a + a * pct // 100
    # Правка 11.12.2026 (О29 §14): см. p_whatpct — формат задан явно.
    if lang == "ru":
        q = (f"Число изменилось с {a} до {b}. На сколько процентов оно "
             f"выросло? Округлите до десятых.")
    else:
        q = (f"A number changed from {a} to {b}. By what percentage did "
             f"it increase? Round to one decimal place.")
    return _task(q, Fraction((b - a) * 100, a), diff=3, tpl="percent.change",
                 nums={"a": a, "b": b}, precision=1)


def p_two(r, lang, ood):
    price = _int(r, 100, 1000, ood, 2000, 9000)
    p1 = r.choice([10, 20, 25])
    p2 = r.choice([10, 20, 25])
    gold = Fraction(price * (100 - p1) * (100 - p2), 10000)
    if lang == "ru":
        q = (f"Товар стоил {N(price,'ruble')}. Сначала применили скидку "
             f"{p1}%, затем ещё {p2}% от новой цены. Какова итоговая цена?")
    else:
        q = (f"An item cost {E(price,'ruble')}. First a {p1}% discount was "
             f"applied, then another {p2}% off the new price. What is the "
             f"final price?")
    return _task(q, gold, diff=3, tpl="percent.two",
                 nums={"price": price, "p1": p1, "p2": p2})


PERCENT = [p_of, p_discount, p_ratio, p_increase, p_decrease, p_vat,
           p_whatpct, p_change, p_two]


# ======================================================== ДАТЫ
def _mkdate(r, ood):
    year = _int(r, 2000, 2030, ood, 1900, 2100)
    month = r.randint(1, 12)
    day = r.randint(1, 28)
    return dt.date(year, month, day)


def _datestr(d, lang):
    if lang == "ru":
        return f"{d.day} {RU_MONTHS[d.month-1]} {d.year} года"
    return f"{EN_MONTHS[d.month-1]} {d.day}, {d.year}"


def d_dow(r, lang, ood):
    d = _mkdate(r, ood)
    if lang == "ru":
        q = f"Какой день недели был {_datestr(d,'ru')}?"
    else:
        q = f"What day of the week was {_datestr(d,'en')}?"
    gold = (RU_DAYS if lang == "ru" else EN_DAYS)[d.weekday()]
    return _task(q, gold, checker="weekday", diff=2, tpl="date.dow",
                 nums={"y": d.year, "m": d.month, "d": d.day})


def d_after(r, lang, ood):
    d = _mkdate(r, ood)
    n = _int(r, 1, 60, ood, 200, 900)
    t = d + dt.timedelta(days=n)
    if lang == "ru":
        q = (f"Какое число будет через {NG(n,'day_gen')} после "
             f"{_datestr(d,'ru')}? Ответ в формате ДД.ММ.ГГГГ.")
    else:
        q = (f"What date is {E(n,'day')} after {_datestr(d,'en')}? "
             f"Answer in DD.MM.YYYY format.")
    return _task(q, t.strftime("%d.%m.%Y"), checker="date", diff=3,
                 tpl="date.after",
                 nums={"y": d.year, "m": d.month, "d": d.day, "n": n})


def d_before(r, lang, ood):
    d = _mkdate(r, ood)
    n = _int(r, 1, 60, ood, 200, 900)
    t = d - dt.timedelta(days=n)
    if lang == "ru":
        q = (f"Какое число было за {NG(n,'day_gen')} до "
             f"{_datestr(d,'ru')}? Ответ в формате ДД.ММ.ГГГГ.")
    else:
        q = (f"What date was {E(n,'day')} before {_datestr(d,'en')}? "
             f"Answer in DD.MM.YYYY format.")
    return _task(q, t.strftime("%d.%m.%Y"), checker="date", diff=3,
                 tpl="date.before",
                 nums={"y": d.year, "m": d.month, "d": d.day, "n": n})


def d_diff(r, lang, ood):
    d = _mkdate(r, ood)
    n = _int(r, 1, 365, ood, 400, 2000)
    o = d + dt.timedelta(days=n)
    if lang == "ru":
        q = (f"Сколько дней между {_datestr(d,'ru')} и "
             f"{_datestr(o,'ru')}?")
    else:
        q = (f"How many days are between {_datestr(d,'en')} and "
             f"{_datestr(o,'en')}?")
    return _task(q, n, diff=2, tpl="date.diff",
                 nums={"y": d.year, "m": d.month, "d": d.day, "n": n})


def d_dow_after(r, lang, ood):
    d = _mkdate(r, ood)
    n = _int(r, 1, 90, ood, 200, 900)
    t = d + dt.timedelta(days=n)
    if lang == "ru":
        q = (f"Какой день недели будет через {NG(n,'day_gen')} после "
             f"{_datestr(d,'ru')}?")
    else:
        q = (f"What day of the week will it be {E(n,'day')} after "
             f"{_datestr(d,'en')}?")
    gold = (RU_DAYS if lang == "ru" else EN_DAYS)[t.weekday()]
    return _task(q, gold, checker="weekday", diff=3, tpl="date.dow_after",
                 nums={"y": d.year, "m": d.month, "d": d.day, "n": n})


def d_dayofyear(r, lang, ood):
    d = _mkdate(r, ood)
    if lang == "ru":
        q = (f"Какой по счёту день года — {_datestr(d,'ru')}? "
             f"Считайте 1 января первым днём.")
    else:
        q = (f"What day number of the year is {_datestr(d,'en')}? "
             f"Count January 1 as day 1.")
    return _task(q, d.timetuple().tm_yday, diff=2, tpl="date.dayofyear",
                 nums={"y": d.year, "m": d.month, "d": d.day})


def d_daysinmonth(r, lang, ood):
    year = _int(r, 2000, 2030, ood, 1900, 2100)
    month = r.randint(1, 12)
    first = dt.date(year, month, 1)
    nxt = (dt.date(year + 1, 1, 1) if month == 12
           else dt.date(year, month + 1, 1))
    cnt = (nxt - first).days
    if lang == "ru":
        q = f"Сколько дней в месяце «{RU_MONTHS_NOM[month-1]}» {year} года?"
    else:
        q = f"How many days are in {EN_MONTHS[month-1]} {year}?"
    return _task(q, cnt, diff=1, tpl="date.daysinmonth",
                 nums={"y": year, "m": month})


def d_leap(r, lang, ood):
    year = _int(r, 1900, 2100)
    is_leap = (year % 4 == 0 and year % 100 != 0) or year % 400 == 0
    if lang == "ru":
        q = (f"Является ли {year} год високосным? Ответьте 1 (да) "
             f"или 0 (нет).")
    else:
        q = (f"Is the year {year} a leap year? Answer 1 (yes) or 0 (no).")
    return _task(q, 1 if is_leap else 0, diff=2, tpl="date.leap",
                 nums={"y": year})


def d_firstdow(r, lang, ood):
    year = _int(r, 2000, 2030, ood, 1900, 2100)
    month = r.randint(1, 12)
    d = dt.date(year, month, 1)
    if lang == "ru":
        q = (f"Каким днём недели было 1 {RU_MONTHS[month-1]} "
             f"{year} года?")
    else:
        q = (f"What day of the week was {EN_MONTHS[month-1]} 1, {year}?")
    gold = (RU_DAYS if lang == "ru" else EN_DAYS)[d.weekday()]
    return _task(q, gold, checker="weekday", diff=2, tpl="date.firstdow",
                 nums={"y": year, "m": month})


def d_since_ny(r, lang, ood):
    d = _mkdate(r, ood)
    days = d.timetuple().tm_yday - 1
    if lang == "ru":
        q = (f"Сколько дней прошло с 1 января {d.year} года до "
             f"{_datestr(d,'ru')}? Считайте 1 января нулевым днём.")
    else:
        q = (f"How many days have passed since January 1, {d.year} up to "
             f"{_datestr(d,'en')}? Count January 1 as day zero.")
    return _task(q, days, diff=2, tpl="date.since_ny",
                 nums={"y": d.year, "m": d.month, "d": d.day})


DATE = [d_dow, d_after, d_before, d_diff, d_dow_after, d_dayofyear,
        d_daysinmonth, d_leap, d_firstdow, d_since_ny]


# ======================================================== ДЕЛИМОСТЬ
def m_remainder(r, lang, ood):
    a = _int(r, 20, 500, ood, 2000, 90000)
    b = _int(r, 2, 17, ood, 17, 97)
    if lang == "ru":
        q = f"Какой остаток при делении {a} на {b}?"
    else:
        q = f"What is the remainder when {a} is divided by {b}?"
    return _task(q, a % b, diff=1, tpl="divmod.remainder",
                 nums={"a": a, "b": b})


def m_quotient(r, lang, ood):
    b = _int(r, 2, 17, ood, 17, 97)
    k = _int(r, 2, 60, ood, 100, 400)
    a = b * k + r.randint(0, b - 1)
    if lang == "ru":
        q = f"Чему равно неполное частное при делении {a} на {b}?"
    else:
        q = f"What is the integer quotient of {a} divided by {b}?"
    return _task(q, a // b, diff=1, tpl="divmod.quotient",
                 nums={"a": a, "b": b})


def m_divisors(r, lang, ood):
    n = _int(r, 2, 200, ood, 2000, 9000)
    # эталон считаем РАЗЛОЖЕНИЕМ на простые (тест пересчитает перебором)
    x, cnt, p = n, 1, 2
    while p * p <= x:
        e = 0
        while x % p == 0:
            x //= p
            e += 1
        if e:
            cnt *= e + 1
        p += 1
    if x > 1:
        cnt *= 2
    if lang == "ru":
        q = f"Сколько делителей у числа {n}?"
    else:
        q = f"How many divisors does the number {n} have?"
    return _task(q, cnt, diff=3, tpl="divmod.divisors", nums={"n": n})


def m_smallest_mult(r, lang, ood):
    b = _int(r, 3, 20, ood, 50, 200)
    k = _int(r, 5, 40, ood, 25, 60)
    lo, hi = (k - 1) * b + 1, k * b - 1
    n = r.randint(lo, hi) if hi > lo else lo
    if lang == "ru":
        q = f"Какое наименьшее число, кратное {b}, больше {n}?"
    else:
        q = f"What is the smallest multiple of {b} greater than {n}?"
    return _task(q, (n // b + 1) * b, diff=2, tpl="divmod.smallest_mult",
                 nums={"b": b, "n": n})


def m_largest_mult(r, lang, ood):
    b = _int(r, 3, 20, ood, 50, 200)
    k = _int(r, 5, 40, ood, 25, 60)
    n = k * b + r.randint(1, b - 1)
    if lang == "ru":
        q = f"Какое наибольшее число, кратное {b}, меньше {n}?"
    else:
        q = f"What is the largest multiple of {b} less than {n}?"
    return _task(q, (n - 1) // b * b, diff=2, tpl="divmod.largest_mult",
                 nums={"b": b, "n": n})


def m_gcd(r, lang, ood):
    a = _int(r, 10, 300, ood, 500, 9000)
    b = _int(r, 10, 300, ood, 500, 9000)
    if lang == "ru":
        q = f"Найдите наибольший общий делитель чисел {a} и {b}."
    else:
        q = f"Find the greatest common divisor of {a} and {b}."
    return _task(q, math.gcd(a, b), diff=2, tpl="divmod.gcd",
                 nums={"a": a, "b": b})


def m_lcm(r, lang, ood):
    a = _int(r, 2, 40, ood, 50, 300)
    b = _int(r, 2, 40, ood, 50, 300)
    if lang == "ru":
        q = f"Найдите наименьшее общее кратное чисел {a} и {b}."
    else:
        q = f"Find the least common multiple of {a} and {b}."
    return _task(q, a * b // math.gcd(a, b), diff=3, tpl="divmod.lcm",
                 nums={"a": a, "b": b})


def m_rem_sum(r, lang, ood):
    a = _int(r, 20, 300, ood, 1000, 9000)
    b = _int(r, 20, 300, ood, 1000, 9000)
    c = _int(r, 3, 17, ood, 17, 97)
    if lang == "ru":
        q = f"Какой остаток при делении суммы {a} + {b} на {c}?"
    else:
        q = f"What is the remainder when the sum {a} + {b} is divided by {c}?"
    return _task(q, (a + b) % c, diff=2, tpl="divmod.rem_sum",
                 nums={"a": a, "b": b, "c": c})


def m_count_div(r, lang, ood):
    n = _int(r, 20, 300, ood, 1000, 9000)
    d = _int(r, 2, 15, ood, 17, 97)
    if lang == "ru":
        q = (f"Сколько чисел от 1 до {n} включительно делится на {d} "
             f"нацело?")
    else:
        q = f"How many numbers from 1 to {n} inclusive are divisible by {d}?"
    return _task(q, n // d, diff=2, tpl="divmod.count_div",
                 nums={"n": n, "d": d})


DIVMOD = [m_remainder, m_quotient, m_divisors, m_smallest_mult,
          m_largest_mult, m_gcd, m_lcm, m_rem_sum, m_count_div]


# ======================================================== КОМБИНАТОРИКА
def c_perm(r, lang, ood):
    n = _int(r, 3, 8, ood, 8, 9)
    # разные сюжеты: иначе n=3..8 даёт всего 6 уникальных вопросов
    if lang == "ru":
        v = [f"На полке {N(n,'book')}, все разные. Сколькими способами "
             f"их можно расставить в ряд? Порядок книг важен.",
             f"В очереди {N(n,'person')}, все разные. Сколькими способами "
             f"их можно поставить в ряд? Порядок важен.",
             f"Есть {N(n,'ticket')} с разными номерами. Сколькими способами "
             f"их можно разложить в ряд? Порядок важен.",
             f"{N(n,'detail')} разного размера. Сколькими способами их можно "
             f"выложить в ряд? Порядок важен."]
    else:
        v = [f"There are {E(n,'book')} on a shelf, all distinct. In how "
             f"many ways can they be arranged in a row? The order of the "
             f"books matters.",
             f"There are {E(n,'person')} in a queue, all distinct. In how "
             f"many ways can they be lined up? The order matters.",
             f"There are {E(n,'ticket')} with different numbers. In how many "
             f"ways can they be laid out in a row? The order matters.",
             f"There are {E(n,'detail')} of different sizes. In how many "
             f"ways can they be placed in a row? The order matters."]
    return _task(_order(r, v), math.factorial(n), diff=1, tpl="combi.perm",
                 nums={"n": n})


def c_fact(r, lang, ood):
    n = _int(r, 3, 10, ood, 11, 12)
    if lang == "ru":
        v = [f"Вычислите факториал числа {n}.",
             f"Чему равно {n}! (факториал числа {n})?",
             f"Найдите произведение всех натуральных чисел от 1 до {n} "
             f"включительно."]
    else:
        v = [f"Compute the factorial of {n}.",
             f"What is {n}! (the factorial of {n})?",
             f"Find the product of all natural numbers from 1 to {n} "
             f"inclusive."]
    return _task(_order(r, v), math.factorial(n), diff=1, tpl="combi.fact",
                 nums={"n": n})


def c_comb(r, lang, ood):
    n = _int(r, 4, 10, ood, 11, 14)
    k = r.randint(2, min(n - 1, 4))
    if lang == "ru":
        v = [f"Из {NI(n,'person')} нужно выбрать {NA(k,'person')} в команду. "
             f"Порядок выбора НЕ важен. Сколькими способами это можно "
             f"сделать?",
             f"Из {NI(n,'book')} нужно выбрать {NA(k,'book')} для выставки. "
             f"Порядок выбора НЕ важен. Сколькими способами это можно "
             f"сделать?",
             f"Из {NI(n,'ticket')} нужно выбрать {NA(k,'ticket')} "
             f"для розыгрыша. Порядок выбора НЕ важен. Сколькими способами "
             f"это можно сделать?"]
    else:
        v = [f"From {E(n,'person')} you must choose {E(k,'person')} for a "
             f"team. The order of selection does NOT matter. In how many "
             f"ways can this be done?",
             f"From {E(n,'book')} you must choose {E(k,'book')} for an "
             f"exhibition. The order of selection does NOT matter. In how "
             f"many ways can this be done?",
             f"From {E(n,'ticket')} you must choose {E(k,'ticket')} for a "
             f"raffle. The order of selection does NOT matter. In how many "
             f"ways can this be done?"]
    return _task(_order(r, v), math.comb(n, k), diff=2, tpl="combi.comb",
                 nums={"n": n, "k": k})


def c_arr(r, lang, ood):
    n = _int(r, 4, 10, ood, 11, 14)
    k = r.randint(2, min(n, 3))
    if lang == "ru":
        v = [f"Из {NI(n,'person')} выбирают {NA(k,'person')} и рассаживают "
             f"по {NG(k,'seat_dat')} в ряд. Порядок важен. Сколькими "
             f"способами это можно сделать?",
             f"Из {NI(n,'detail')} выбирают {NA(k,'detail')} и раскладывают "
             f"по {NG(k,'seat_dat')} в ряд. Порядок важен. Сколькими "
             f"способами это можно сделать?",
             f"Из {NI(n,'book')} выбирают {NA(k,'book')} и ставят "
             f"по {NG(k,'seat_dat')} в ряд. Порядок важен. Сколькими "
             f"способами это можно сделать?"]
    else:
        v = [f"From {E(n,'person')}, {E(k,'person')} are chosen and seated "
             f"in a row of {E(k,'seat')}. The order matters. In how many "
             f"ways can this be done?",
             f"From {E(n,'detail')}, {E(k,'detail')} are chosen and placed "
             f"in a row of {E(k,'seat')}. The order matters. In how many "
             f"ways can this be done?",
             f"From {E(n,'book')}, {E(k,'book')} are chosen and put in a row "
             f"of {E(k,'seat')}. The order matters. In how many ways can "
             f"this be done?"]
    return _task(_order(r, v), math.perm(n, k), diff=3, tpl="combi.arr",
                 nums={"n": n, "k": k})


# слова с повторяющимися буквами — мультимножественные перестановки
_WORDS = ["ААБ", "ААББ", "АААБ", "АББ", "ААБВ", "ААББВ", "ААААБ",
          "АБВГ", "АААББ", "ААБББ", "АААААБ", "ААБВГ", "ААББВГ",
          "ААААББ", "АБВГД", "АААБВ", "ААБВВ", "ААААААБ", "ААБББВ"]
_WORDS_EN = ["AAB", "AABB", "AAAB", "ABB", "AABC", "AABBC", "AAAAB",
             "ABCD", "AAABB", "AABBB", "AAAAAB", "AABCD", "AABBCD",
             "AAAABB", "ABCDE", "AAABC", "AABCC", "AAAAAAB", "AABBBC"]


def c_multiset(r, lang, ood):
    idx = r.randrange(len(_WORDS))
    w = _WORDS[idx] if lang == "ru" else _WORDS_EN[idx]
    n = len(w)
    counts = {}
    for ch in w:
        counts[ch] = counts.get(ch, 0) + 1
    gold = math.factorial(n)
    for v in counts.values():
        gold //= math.factorial(v)
    if lang == "ru":
        q = (f"Сколько различных перестановок букв слова «{w}» существует? "
             f"Одинаковые буквы неразличимы.")
    else:
        q = (f"How many distinct permutations of the letters of the word "
             f"\"{w}\" exist? Identical letters are indistinguishable.")
    return _task(q, gold, diff=3, tpl="combi.multiset",
                 nums={"n": n, "counts": sorted(counts.values())})


def c_comb_rep(r, lang, ood):
    n = _int(r, 2, 6, ood, 7, 10)
    k = _int(r, 2, 4, ood, 5, 6)
    if lang == "ru":
        q = (f"Есть {N(n,'kind')} пирожков. Нужно выбрать {NA(k,'pastry')}, "
             f"пирожки могут повторяться, порядок НЕ важен. Сколькими "
             f"способами это можно сделать?")
    else:
        q = (f"There are {E(n,'kind')} of pastries. You must choose "
             f"{E(k,'pastry')}; pastries may repeat and the order does NOT "
             f"matter. In how many ways can this be done?")
    return _task(q, math.comb(n + k - 1, k), diff=3, tpl="combi.comb_rep",
                 nums={"n": n, "k": k})


def c_circle(r, lang, ood):
    n = _int(r, 3, 9, ood, 10, 12)
    if lang == "ru":
        v = [f"{N(n,'person')} рассаживаются за круглый стол. Рассадки, "
             f"переходящие друг в друга поворотом стола, считаются "
             f"одинаковыми. Сколькими способами их можно рассадить?",
             f"{N(n,'detail')} раскладывают по кругу. Раскладки, "
             f"переходящие друг в друга поворотом, считаются одинаковыми. "
             f"Сколькими способами их можно разложить?"]
    else:
        v = [f"{E(n,'person')} are seated at a round table. Seatings that "
             f"differ only by rotating the table are considered the same. "
             f"In how many ways can they be seated?",
             f"{E(n,'detail')} are placed in a circle. Arrangements that "
             f"differ only by rotation are considered the same. In how many "
             f"ways can they be placed?"]
    return _task(_order(r, v), math.factorial(n - 1), diff=3,
                 tpl="combi.circle", nums={"n": n})


def c_subsets(r, lang, ood):
    n = _int(r, 2, 10, ood, 11, 14)
    if lang == "ru":
        v = [f"Дано множество из {NI(n,'element')}. Сколько у него "
             f"подмножеств, включая пустое и само множество?",
             f"Сколько различных подмножеств у множества из "
             f"{NI(n,'element')}, включая пустое и само множество?"]
    else:
        v = [f"A set has {E(n,'element')}. How many subsets does it have, "
             f"including the empty set and the set itself?",
             f"How many distinct subsets does a set of {E(n,'element')} "
             f"have, including the empty set and the set itself?"]
    return _task(_order(r, v), 2 ** n, diff=2, tpl="combi.subsets",
                 nums={"n": n})


def c_code(r, lang, ood):
    n = _int(r, 2, 9, ood, 10, 12)
    k = _int(r, 2, 4, ood, 5, 6)
    if lang == "ru":
        q = (f"Нужно составить код из {NI(k,'digit')}, используя "
             f"{n} разных цифр. Цифры могут повторяться, порядок важен. "
             f"Сколько разных кодов существует?")
    else:
        q = (f"A code of {E(k,'digit')} is made from {n} distinct "
             f"digits. Digits may repeat and the order matters. How many "
             f"different codes exist?")
    return _task(q, n ** k, diff=2, tpl="combi.code",
                 nums={"n": n, "k": k})


COMBI = [c_perm, c_fact, c_comb, c_arr, c_multiset, c_comb_rep,
         c_circle, c_subsets, c_code]


# ======================================================== ЕДИНИЦЫ
def u_distance(r, lang, ood):
    v = _int(r, 20, 120, ood, 300, 3000)
    t = r.randint(1, 9)
    if lang == "ru":
        q = (f"Автомобиль ехал {NG(t,'hour_gen')} со скоростью {v} км/ч. "
             f"Какое расстояние он проехал? Ответ в километрах.")
    else:
        q = (f"A car drove for {E(t,'hour')} at {v} km/h. What distance "
             f"did it cover? Answer in kilometers.")
    return _task(q, v * t, diff=1, tpl="units.distance",
                 nums={"v": v, "t": t})


def u_time(r, lang, ood):
    v = _int(r, 10, 60, ood, 500, 1500)
    dist = v * r.randint(2, 8)
    if lang == "ru":
        q = (f"Какое время нужно, чтобы проехать {dist} км со скоростью "
             f"{v} км/ч? Ответ в часах.")
    else:
        q = (f"How long does it take to travel {dist} km at {v} km/h? "
             f"Answer in hours.")
    return _task(q, Fraction(dist, v), diff=2, tpl="units.time",
                 nums={"dist": dist, "v": v})


def u_cm(r, lang, ood):
    m = _int(r, 1, 40, ood, 300, 3000)
    if lang == "ru":
        q = f"Сколько сантиметров в {NG(m,'meter_prep')}?"
    else:
        q = f"How many centimeters are in {E(m,'meter')}?"
    return _task(q, m * 100, diff=1, tpl="units.cm", nums={"m": m})


def u_density(r, lang, ood):
    a = _int(r, 20, 120, ood, 300, 3000)
    b = r.randint(2, 8)
    if lang == "ru":
        q = (f"В {NG(a,'liter_prep')} раствора содержится {N(b,'kg')} соли. "
             f"Сколько килограммов соли в 1 литре? Ответ дробью.")
    else:
        q = (f"{E(a,'liter')} of solution contain {E(b,'kg')} of salt. "
             f"How many kilograms of salt are in 1 liter? Answer as a "
             f"fraction.")
    return _task(q, Fraction(b, a), diff=2, tpl="units.density",
                 nums={"a": a, "b": b})


def u_speed(r, lang, ood):
    t = r.randint(2, 9)
    dist = _int(r, 20, 120, ood, 300, 3000) * t
    if lang == "ru":
        q = (f"Пешеход прошёл {dist} км за {NG(t,'hour_gen')}. Какова его "
             f"скорость в км/ч? Ответ дробью, если нужно.")
    else:
        q = (f"A walker covered {dist} km in {E(t,'hour')}. What is his "
             f"speed in km/h? Answer as a fraction if needed.")
    return _task(q, Fraction(dist, t), diff=2, tpl="units.speed",
                 nums={"dist": dist, "t": t})


def u_g(r, lang, ood):
    g = _int(r, 500, 9000, ood, 20000, 90000)
    if lang == "ru":
        q = (f"Сколько килограммов в {g} граммах? Ответ дробью, если "
             f"нужно.")
    else:
        q = f"How many kilograms are in {g} grams? Answer as a fraction if needed."
    return _task(q, Fraction(g, 1000), diff=2, tpl="units.g", nums={"g": g})


def u_min(r, lang, ood):
    m = _int(r, 30, 600, ood, 1000, 9000)
    if lang == "ru":
        q = f"Сколько часов в {m} минутах? Ответ дробью, если нужно."
    else:
        q = f"How many hours are in {m} minutes? Answer as a fraction if needed."
    return _task(q, Fraction(m, 60), diff=2, tpl="units.min", nums={"m": m})


def u_ml(r, lang, ood):
    l = _int(r, 1, 40, ood, 300, 3000)
    if lang == "ru":
        q = f"Сколько миллилитров в {NG(l,'liter_prep')}?"
    else:
        q = f"How many milliliters are in {E(l,'liter')}?"
    return _task(q, l * 1000, diff=1, tpl="units.ml", nums={"l": l})


def u_ms(r, lang, ood):
    v = _int(r, 18, 144, ood, 200, 900)
    if lang == "ru":
        q = (f"Скорость {v} км/ч. Какова она в м/с? Ответ дробью, если "
             f"нужно.")
    else:
        q = (f"A speed is {v} km/h. What is it in m/s? Answer as a fraction "
             f"if needed.")
    return _task(q, Fraction(v * 1000, 3600), diff=3, tpl="units.ms",
                 nums={"v": v})


def u_km(r, lang, ood):
    m = _int(r, 500, 9000, ood, 20000, 90000)
    if lang == "ru":
        q = f"Сколько километров в {m} метрах? Ответ дробью, если нужно."
    else:
        q = f"How many kilometers are in {m} meters? Answer as a fraction if needed."
    return _task(q, Fraction(m, 1000), diff=2, tpl="units.km", nums={"m": m})


UNITS = [u_distance, u_time, u_cm, u_density, u_speed, u_g, u_min,
         u_ml, u_ms, u_km]


# ======================================================== КОД
CODE_TEMPLATES = [
    ("s = 0\nfor i in range(1, {n}+1):\n    s += i\nprint(s)", "sum_range"),
    ("print({a} * {b} + {c})", "expr"),
    ("x = {a}\nx = x * 2\nx = x - {c}\nprint(x)", "assign"),
    ("print(len('[' + 'a' * {n} + ']'))", "strlen"),
    ("s = 0\nfor i in range({n}):\n    if i % 2 == 0:\n        s += i\nprint(s)",
     "even_sum"),
    ("print({a} // {b}, {a} % {b})", "divmod"),
    ("d = {{}}\nfor i in range({n}):\n    d[i] = i * i\nprint(d[{c}])",
     "dict"),
    ("print(sum([{a}, {b}, {c}]))", "sum3"),
    ("s = ''\nfor i in range({n}):\n    s += str(i)\nprint(s)", "concat"),
    ("print(max({a}, {b}, {c}) - min({a}, {b}, {c}))", "maxmin"),
    ("x = [{a}, {b}, {c}]\nx.sort()\nprint(x[0])", "sort_first"),
    ("print(bin({a}).count('1'))", "popcount"),
    ("s = 0\nfor i in range(1, {n}+1):\n    if i % {b} == 0:\n        s += i\n"
     "print(s)", "mult_sum"),
    ("print(len(str({a} * {b})))", "numlen"),
]

CODE_Q_RU = [
    "Что напечатает следующий код на Python?\n\n```python\n{code}\n```\n"
    "Приведите только то, что выведет программа.",
    "Какой вывод у этого фрагмента Python?\n\n```python\n{code}\n```\n"
    "Напишите только результат выполнения.",
    "Определите, что выведет программа:\n\n```python\n{code}\n```\n"
    "Ответ — только строка вывода.",
    "Что появится на экране после запуска этого кода?\n\n```python\n{code}\n```\n"
    "Укажите только вывод.",
]
CODE_Q_EN = [
    "What does the following Python code print?\n\n```python\n{code}\n```\n"
    "Give only the output of the program.",
    "What is the output of this Python snippet?\n\n```python\n{code}\n```\n"
    "Write only the result of execution.",
    "Determine what the program prints:\n\n```python\n{code}\n```\n"
    "The answer is only the output line.",
    "What appears on the screen after running this code?\n\n```python\n{code}\n```\n"
    "Give only the output.",
]


def k_code(r, lang, ood):
    lo, hi = (2, 12) if not ood else (12, 30)
    a = r.randint(lo, hi)
    b = r.randint(max(2, lo), hi)
    c = r.randint(max(1, lo // 2), hi)
    n = r.randint(max(2, lo), hi)
    while c >= n:
        n = c + 1
    tpl, name = CODE_TEMPLATES[r.randrange(len(CODE_TEMPLATES))]
    code = tpl.format(a=a, b=b, c=c, n=n)
    variants = CODE_Q_RU if lang == "ru" else CODE_Q_EN
    q = variants[r.randrange(len(variants))].format(code=code)
    diff = 2 if name in ("sum_range", "expr", "sum3", "maxmin",
                         "sort_first") else 3
    return _task(q, None, checker="codeout", diff=diff,
                 tpl=f"code.{name}",
                 nums={"a": a, "b": b, "c": c, "n": n}, code=code)


CODE = [k_code]


# ======================================================== МНОЖЕСТВА/ВОЗРАСТ
def _sets(r, ood):
    n = _int(r, 2, 9, ood, 10, 20)
    m = _int(r, 2, 9, ood, 10, 20)
    A = sorted(r.sample(range(1, 30), n))
    B = sorted(r.sample(range(1, 30), m))
    return A, B


def s_union(r, lang, ood):
    A, B = _sets(r, ood)
    if lang == "ru":
        q = (f"Даны множества A = {A} и B = {B}. Сколько элементов "
             f"в объединении A ∪ B?")
    else:
        q = (f"Given sets A = {A} and B = {B}. How many elements are in "
             f"the union A ∪ B?")
    return _task(q, len(set(A) | set(B)), diff=2, tpl="setsage.union",
                 nums={"A": A, "B": B})


def s_inter(r, lang, ood):
    A, B = _sets(r, ood)
    if lang == "ru":
        q = (f"Даны множества A = {A} и B = {B}. Сколько элементов "
             f"в пересечении A ∩ B?")
    else:
        q = (f"Given sets A = {A} and B = {B}. How many elements are in "
             f"the intersection A ∩ B?")
    return _task(q, len(set(A) & set(B)), diff=2, tpl="setsage.inter",
                 nums={"A": A, "B": B})


def s_diff(r, lang, ood):
    A, B = _sets(r, ood)
    if lang == "ru":
        q = (f"Даны множества A = {A} и B = {B}. Сколько элементов "
             f"в разности A \\ B?")
    else:
        q = (f"Given sets A = {A} and B = {B}. How many elements are in "
             f"the difference A \\ B?")
    return _task(q, len(set(A) - set(B)), diff=2, tpl="setsage.diff",
                 nums={"A": A, "B": B})


def s_symdiff(r, lang, ood):
    A, B = _sets(r, ood)
    if lang == "ru":
        q = (f"Даны множества A = {A} и B = {B}. Сколько элементов "
             f"в симметрической разности A Δ B?")
    else:
        q = (f"Given sets A = {A} and B = {B}. How many elements are in "
             f"the symmetric difference A Δ B?")
    return _task(q, len(set(A) ^ set(B)), diff=3, tpl="setsage.symdiff",
                 nums={"A": A, "B": B})


def s_incl(r, lang, ood):
    a = _int(r, 5, 40, ood, 50, 400)
    b = _int(r, 5, 40, ood, 50, 400)
    c = r.randint(1, min(a, b))
    if lang == "ru":
        q = (f"В классе {N(a,'person')} занимаются математикой, "
             f"{N(b,'person')} — физикой, а {N(c,'person')} — и тем и "
             f"другим. Сколько всего человек занимается хотя бы одним "
             f"предметом?")
    else:
        q = (f"In a class {E(a,'person')} study mathematics, {E(b,'person')} "
             f"study physics, and {E(c,'person')} study both. How many "
             f"people study at least one subject?")
    return _task(q, a + b - c, diff=3, tpl="setsage.incl",
                 nums={"a": a, "b": b, "c": c})


def s_father_future(r, lang, ood):
    son = _int(r, 3, 20, ood, 30, 120)
    k = r.randint(2, 4)
    father = son * k
    years = r.randint(1, 15)
    if lang == "ru":
        q = (f"Сыну {NG(son,'year_gen')}, отцу {NG(father,'year_gen')}. "
             f"Сколько лет будет отцу, когда сыну исполнится {son + years}?")
    else:
        q = (f"The son is {E(son,'year')} old and the father is "
             f"{E(father,'year')}. How old will the father be when the son "
             f"turns {son + years}?")
    return _task(q, father + years, diff=1, tpl="setsage.father_future",
                 nums={"son": son, "father": father, "years": years})


def s_father_k(r, lang, ood):
    k = r.randint(2, 5)
    son = _int(r, 3, 20, ood, 30, 120)
    father = son * k
    if lang == "ru":
        q = (f"Сейчас отцу {NG(father,'year_gen')}, а сыну "
             f"{NG(son,'year_gen')}. Через сколько лет отец будет в {k} "
             f"раза старше сына?")
    else:
        q = (f"Now the father is {E(father,'year')} and the son is "
             f"{E(son,'year')}. In how many years will the father be {k} "
             f"times as old as the son?")
    gold = Fraction(father - k * son, k - 1)
    return _task(q, gold, diff=3, tpl="setsage.father_k",
                 nums={"son": son, "father": father, "k": k})


def s_age_diff(r, lang, ood):
    a = _int(r, 10, 50, ood, 60, 300)
    b = _int(r, 10, 50, ood, 60, 300)
    if lang == "ru":
        q = (f"Одному человеку {NG(a,'year_gen')}, другому "
             f"{NG(b,'year_gen')}. На сколько лет первый старше второго? "
             f"Если младше, ответьте отрицательным числом.")
    else:
        q = (f"One person is {E(a,'year')} old, another is {E(b,'year')}. "
             f"How many years older is the first than the second? If "
             f"younger, answer with a negative number.")
    return _task(q, a - b, diff=1, tpl="setsage.age_diff",
                 nums={"a": a, "b": b})


def s_avg_age(r, lang, ood):
    a = _int(r, 10, 50, ood, 60, 300)
    b = _int(r, 10, 50, ood, 60, 300)
    c = _int(r, 10, 50, ood, 60, 300)
    if lang == "ru":
        q = (f"В группе три человека: {NG(a,'year_gen')}, "
             f"{NG(b,'year_gen')} и {NG(c,'year_gen')}. Каков их средний "
             f"возраст? Ответ дробью, если нужно.")
    else:
        q = (f"A group has three people aged {E(a,'year')}, {E(b,'year')} "
             f"and {E(c,'year')}. What is their average age? Answer as a "
             f"fraction if needed.")
    return _task(q, Fraction(a + b + c, 3), diff=2, tpl="setsage.avg_age",
                 nums={"a": a, "b": b, "c": c})


def s_age_sum(r, lang, ood):
    a = _int(r, 10, 50, ood, 60, 300)
    b = _int(r, 10, 50, ood, 60, 300)
    years = r.randint(1, 20)
    if lang == "ru":
        q = (f"Сейчас двум людям {NG(a,'year_gen')} и {NG(b,'year_gen')}. "
             f"Какова будет сумма их возрастов через {NG(years,'year_gen')}?")
    else:
        q = (f"Two people are now {E(a,'year')} and {E(b,'year')} old. "
             f"What will be the sum of their ages in {E(years,'year')}?")
    return _task(q, a + b + 2 * years, diff=2, tpl="setsage.age_sum",
                 nums={"a": a, "b": b, "years": years})


SETSAGE = [s_union, s_inter, s_diff, s_symdiff, s_incl, s_father_future,
           s_father_k, s_age_diff, s_avg_age, s_age_sum]


GEN = {"arith": ARITH, "percent": PERCENT, "date": DATE,
       "divmod": DIVMOD, "combi": COMBI, "units": UNITS,
       "code": CODE, "setsage": SETSAGE}


def make_task(seed, family, idx, lang=None, ood=False):
    r = _rng(seed, family, idx)
    if lang is None:
        lang = "ru" if r.random() < 0.5 else "en"
    scen = GEN[family]
    fn = scen[r.randrange(len(scen))]
    t = fn(r, lang, ood)
    t["id"] = f"{family}-{seed}-{idx:06d}"
    t["family"] = family
    t["lang"] = lang
    t["seed"] = seed
    t["ood"] = bool(ood)
    return t


def _qkey(q):
    """Ключ вопроса для дедупа (совпадает с filters.norm_q)."""
    import re as _re
    s = _re.sub(r"\s+", " ", str(q).strip().lower())
    return _re.sub(r"[^\w\s]", "", s, flags=_re.UNICODE)


def make_batch(seed, n, families=None, lang=None, ood=False, dedup=True):
    """
    Собрать батч из n задач.

    dedup=True: при повторе вопроса берём СЛЕДУЮЩИЙ idx того же
    семейства. Так доля дублей падает ниже 2% без ручного отсева —
    задача с тем же idx и тем же seed детерминирована, поэтому
    повторный запуск даёт тот же набор.

    Причина: пространство параметров части шаблонов мало
    (combi.circle: n=3..9 × 2 сюжета = 14 уникальных вопросов),
    и без этого на 1000 задач выходило 2,5% дублей.
    """
    families = families or FAMILIES
    out = []
    seen = set()
    per = n // len(families)
    extra = n - per * len(families)
    for fi, fam in enumerate(families):
        cnt = per + (1 if fi < extra else 0)
        got = 0
        idx = 0
        # запас idx: до 20 попыток на задачу
        while got < cnt and idx < cnt * 20:
            t = make_task(seed, fam, idx, lang=lang, ood=ood)
            idx += 1
            if dedup:
                k = _qkey(t["question"])
                if k in seen:
                    continue
                seen.add(k)
            out.append(t)
            got += 1
        if got < cnt:
            # пространство вопросов исчерпано — берём что есть
            pass
    return out


def scenario_counts():
    """Сколько сюжетов в каждом семействе (для отчёта)."""
    return {f: len(GEN[f]) for f in FAMILIES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--family", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--ood", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fams = [a.family] if a.family else None
    tasks = make_batch(a.seed, a.n, fams, a.lang, ood=a.ood)
    lines = [json.dumps(t, ensure_ascii=False) for t in tasks]
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"записано {len(tasks)} -> {a.out}")
    else:
        for ln in lines:
            print(ln)


if __name__ == "__main__":
    main()
