r"""
О29: чекер ответа учителя.

ok = (final == gold) после нормализации.

Нормализация:
  * числа: целые, десятичные, с разделителями тысяч, со знаком;
  * дроби: "3/4", "1 1/2", "0,75";
  * проценты: "50%" -> 0.5 (если эталон дробный);
  * дни недели: ru/en, падежи, регистр;
  * даты: ДД.ММ.ГГГГ;
  * вывод кода: построчное сравнение без хвостовых пробелов.

Правка 11.12.2026 (Фил, О29 §14). Найдено ТРИ независимых дефекта
сравнения чисел — все давали ЛОЖНЫЕ отказы верных ответов.

1. Неоднозначная запись «1.000» / «610.875».
   Прежнее правило тысяч («\d{1,3}[.,]\d{3}») срабатывало и на
   десятичную дробь с тремя знаками: «610.875» читалось как 610875.
   Теперь число читается НЕОДНОЗНОЧНО (оба прочтения), и выбор
   делает ЭТАЛОН: ответ принимается, если согласуется хотя бы с
   одним кандидатом.

2. Знак «%» означал ТОЛЬКО долю (50% -> 0.5).
   В задачах «какой процент составляет» эталон — САМО число в
   процентах (50, а не 0.5). Теперь «%» допускает оба прочтения,
   и выбор снова делает эталон.

3. Требовалось ТОЧНОЕ равенство.
   Эталон 3100/313 = 9,90351… % в конечную дробь НЕ пишется, и
   учитель честно ответил «≈ 9,9 %» — а чекер браковал.
   Теперь: если эталон НЕ пишется конечной десятичной дробью,
   ответ принимается, если он равен ЭТАЛОНУ, округлённому до той
   точности, которую сам ответ заявил:
       round(final, k) == round(gold, k),  k = знаков после запятой.
   Если в задаче объявлена точность (precision), округляем до неё.

   Правило НЕ действует, когда эталон пишется точно (конечная
   дробь): «0,8» вместо «0,75» — это ошибка, а не округление.
   Целые ответы (k = 0) — только ТОЧНОЕ равенство: правка целые
   ответы не трогает.

Никаких "на глаз": сравниваем с эталоном, посчитанным кодом.
"""
import datetime as dt
import re
import unicodedata
from fractions import Fraction

RU_DAYS = {"понедельник": 0, "вторник": 1, "среда": 2, "среду": 2,
           "четверг": 3, "пятница": 4, "пятницу": 4, "суббота": 5,
           "субботу": 5, "воскресенье": 6}
EN_DAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
           "friday": 4, "saturday": 5, "sunday": 6}
RU_DAY_NAMES = ["понедельник", "вторник", "среда", "четверг", "пятница",
                "суббота", "воскресенье"]
EN_DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                "Saturday", "Sunday"]

_NBSP = " "
_NNBSP = " "

_NUM_RE = re.compile(r"[-+]?\d[\d\s  ]*(?:[.,]\d+)?"
                     r"(?:\s*/\s*\d+)?")
_ANSWER_RU = re.compile(r"^\s*Ответ\s*[:：]\s*(.+?)\s*$", re.I | re.M)
_ANSWER_EN = re.compile(r"^\s*Answer\s*[:：]\s*(.+?)\s*$", re.I | re.M)

# Знак приблизительности в начале ответа: «≈ 9,9 %», «примерно 9,9».
# Слова-приближения требуют границы слова, иначе «approximately» съел бы
# начало числа. Символы (≈, ~) — всегда отделены пробелом или концом.
_APPROX_RE = re.compile(
    r"^(?:\s*(?:≈|~|<=|≥|>=)\s*"
    r"|\s*(?:approx\.?|approximately|aproximadamente|примерно|около|"
    r"порядка|приблизительно)(?![^\W\d_]))+", re.I)

# Смешанная дробь "1 1/2" — ДО удаления пробелов (иначе "11/2").
_MIXED_RE = re.compile(r"^([-+]?)\s*(\d+)\s+(\d+)\s*/\s*(\d+)$")

# «1.000» / «1,000» — неоднозначно: 1000 или 1.0
_ONE_GROUP_RE = re.compile(r"^[-+]?\d{1,3}[.,]\d{3}$")
# «1.000.000» / «1,000,000» — однозначно тысячи
_MANY_GROUP_RE = re.compile(r"^[-+]?\d{1,3}(?:[.,]\d{3}){2,}$")

# Хвост-единица измерения после числа: «3 часа», «433,5 рубля», «120 овец».
_NUM_HEAD = re.compile(r"^\s*([-+]?\d[\d\s]*(?:[.,]\d+)?"
                       r"(?:\s*/\s*\d+)?)\s*(.*)$", re.S)


def _clean(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = s.replace(_NBSP, " ").replace(_NNBSP, " ")
    return s.strip()


def extract_final(text, lang="ru"):
    """
    Достаёт финальный ответ из решения учителя.

    Берём ПОСЛЕДНУЮ строку «Ответ:»/«Answer:». Если её нет —
    None (такое решение бракуется).
    """
    if text is None:
        return None
    t = _clean(text)
    pat = _ANSWER_RU if lang == "ru" else _ANSWER_EN
    m = pat.findall(t)
    if m:
        return _clean(m[-1])
    # если язык перепутан, пробуем второй вариант
    other = _ANSWER_EN if lang == "ru" else _ANSWER_RU
    m2 = other.findall(t)
    if m2:
        return _clean(m2[-1])
    return None


# ------------------------------------------------------- разбор чисел
def _strip_approx(s):
    """Убрать знак приблизительности в начале ответа."""
    t = _clean(s)
    prev = None
    while prev != t:
        prev = t
        t = _APPROX_RE.sub("", t)
    return t.strip()


def _parse_plain(s):
    """
    Одно основное чтение числа; None, если это не число.

    Понимает: "42", "-3", "3/4", "1 1/2", "0,75", "0.75", "1 000 000",
    "610.875" (ДЕСЯТИЧНАЯ, не тысячи!), "1,000,000" (тысячи).
    """
    s = _clean(s).strip().rstrip(".")
    if not s:
        return None

    # Смешанная дробь "1 1/2" — ДО удаления пробелов (иначе "11/2").
    m = _MIXED_RE.match(s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        whole, num, den = int(m.group(2)), int(m.group(3)), int(m.group(4))
        if den == 0:
            return None
        return Fraction(sign * (whole * den + num), den)

    t = s.replace(_NBSP, " ").replace(_NNBSP, " ")
    t = re.sub(r"\s+", " ", t).strip()
    if "/" in t:
        parts = t.split("/")
        if len(parts) != 2:
            return None
        try:
            a = Fraction(parts[0].strip().replace(",", "."))
            b = Fraction(parts[1].strip().replace(",", "."))
        except (ValueError, ZeroDivisionError):
            return None
        if b == 0:
            return None
        return a / b

    # пробелы в числе — разделитель тысяч
    t = t.replace(" ", "")
    if _MANY_GROUP_RE.match(t):
        t = re.sub(r"[.,]", "", t)
    t = t.replace(",", ".")
    try:
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


def _number_with_tail(s, pct=False):
    """
    Число с хвостом-единицей: «3 часа», «433,5 рубля», «120 овец».

    Принимаем ТОЛЬКО если после числа нет других цифр (иначе
    «5 яблок и 3 груши» неоднозначно) и хвост короткий.
    Без этого верный ответ учителя «433,5 рубля» браковался при
    gold = 867/2.
    """
    m = _NUM_HEAD.match(s)
    if not m:
        return None
    head, tail = m.group(1).strip(), m.group(2).strip()
    if not head:
        return None
    if tail:
        if any(ch.isdigit() for ch in tail):
            return None
        if len(tail) > 30:
            return None
    head = head.replace(" ", "").replace(",", ".")
    try:
        v = Fraction(head)
    except (ValueError, ZeroDivisionError):
        return None
    return v / 100 if pct else v


def _to_fraction(s):
    """
    Строка -> Fraction. None, если не число.

    Понимает: "42", "-3", "3/4", "1 1/2", "0,75", "0.75", "1 000 000",
    "50%" (как 50/100).
    """
    s = _clean(s).strip().rstrip(".")
    if not s:
        return None
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()

    v = _parse_plain(s)
    if v is None:
        v = _number_with_tail(s.replace(",", "."), pct)
    if v is None:
        return None
    return v / 100 if pct else v


def _numeric_variants(core):
    """Набор прочтений числа (без учёта знака «%»)."""
    out = set()
    v = _parse_plain(core)
    if v is not None:
        out.add(v)
    v = _number_with_tail(core.replace(",", "."))
    if v is not None:
        out.add(v)
    # неоднозначное «1.000» / «1,000»: ещё и целое 1000
    t = core.replace(_NBSP, "").replace(_NNBSP, "").replace(" ", "")
    if _ONE_GROUP_RE.match(t):
        try:
            out.add(Fraction(int(re.sub(r"[.,]", "", t))))
        except ValueError:
            pass
    return out


def _candidates(s):
    """
    Все правдоподобные ЧИСЛОВЫЕ прочтения строки ответа.

    Нужны, потому что две записи неоднозначны:
      * «1.000» — 1000 или 1.0 (тысячи или десятичная дробь);
      * «50%» — 50 (процентов) или 0.5 (доля).
    Выбор делает эталон: ответ принимается, если СОГЛАСУЕТСЯ хотя бы
    с одним кандидатом.
    """
    t = _strip_approx(s)
    if not t:
        return set()
    pct = t.endswith("%")
    core = t[:-1].strip() if pct else t
    out = set()
    for v in _numeric_variants(core):
        if pct:
            out.add(v)
            out.add(v / 100)
        else:
            out.add(v)
    return out


def _written_decimals(s):
    """Сколько знаков после запятой в ЗАПИСИ ответа."""
    t = _strip_approx(s).rstrip("%").strip()
    m = re.search(r"\d\s*[.,](\d+)", t)
    return len(m.group(1)) if m else 0


def terminating_decimal(fr):
    """True, если дробь пишется конечной десятичной дробью."""
    d = fr.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    return d == 1


def _round_half_up(fr, k):
    """Округление до k знаков (half-up, от нуля)."""
    if k < 0:
        return fr
    sign = -1 if fr < 0 else 1
    a = -fr if fr < 0 else fr
    scaled = a * (10 ** k)
    n, d = scaled.numerator, scaled.denominator
    q = (2 * n + d) // (2 * d)      # floor(n/d + 1/2)
    return Fraction(sign * q, 10 ** k)


def _weekday_index(s):
    k = _clean(s).lower().strip(".,!?;:")
    k = k.replace("ё", "е")
    if k in RU_DAYS:
        return RU_DAYS[k]
    if k in EN_DAYS:
        return EN_DAYS[k]
    return None


def _date_key(s):
    m = re.fullmatch(r"\s*(\d{1,2})[./](\d{1,2})[./](\d{4})\s*", _clean(s))
    if not m:
        return None
    try:
        return dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
    except ValueError:
        return None


def norm_number(s):
    """Число -> каноническая строка; None, если не число."""
    f = _to_fraction(s)
    if f is None:
        return None
    return f"{f.numerator}/{f.denominator}"


def normalize(s, checker):
    """Канонический вид ответа для сравнения с эталоном."""
    if s is None:
        return None
    if checker == "number":
        return norm_number(s)
    if checker == "weekday":
        i = _weekday_index(s)
        return None if i is None else str(i)
    if checker == "date":
        d = _date_key(s)
        return None if d is None else d.isoformat()
    if checker == "codeout":
        lines = [ln.rstrip() for ln in _clean(s).splitlines()]
        while lines and not lines[-1]:
            lines.pop()
        return "\n".join(lines)
    return _clean(s)


def check(final, gold, checker, precision=None):
    """
    ok = (нормализованный final == нормализованный gold).

    final=None (нет строки «Ответ:») -> False.

    Для checker == "number" сравнение числовое. Допускается ровно
    ОДНО послабление — и только там, где оно математически
    оправдано:
      * если эталон НЕ пишется конечной десятичной дробью
        (например 3100/313 = 9,90351…), принимается ответ, равный
        округлению эталона до заявленной им точности;
      * если задача объявила точность (precision), сравниваем
        round(final, p) == round(gold, p).
    Для эталонов, которые пишутся точно, и для ЦЕЛЫХ ответов
    действует только точное равенство.
    """
    if final is None:
        return False
    if checker == "number":
        g = _to_fraction(gold)
        if g is None:
            return False
        cands = _candidates(final)
        if not cands:
            return False
        if g in cands:
            return True
        if precision is not None:
            target = _round_half_up(g, precision)
            return any(_round_half_up(c, precision) == target
                       for c in cands)
        if terminating_decimal(g):
            return False          # эталон пишется точно — только равенство
        k = _written_decimals(final)
        if k < 1:
            return False          # целый ответ — только точное равенство
        target = _round_half_up(g, k)
        return any(_round_half_up(c, k) == target for c in cands)
    a = normalize(final, checker)
    b = normalize(gold, checker)
    if a is None or b is None:
        return False
    return a == b


def canonical_gold(gold, checker):
    """Канонический эталон — чтобы дедуп и отчёт были единообразны."""
    return normalize(gold, checker)
