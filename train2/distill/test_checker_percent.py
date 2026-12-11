r"""
Фил, 2026-12-11 (О29 §14): юнит-тесты чекера на правку percent/date.

Запускается и как pytest, и как обычный скрипт:
    python test_checker_percent.py

Каждый тест — на КОНКРЕТНОМ примере из day1_s3000/3001 (реальные
вопросы, реальные ответы учителя, реальные эталоны), плюс границы.
"""
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checker  # noqa: E402


# ==================================================== percent: что было сломано
def test_percent_change_rounded_answer_accepted():
    """
    day1_s3001: «Число изменилось с 313 до 344. На сколько процентов оно
    выросло?» gold = 3100/313 = 9,9035… %; учитель: «Ответ: ≈ 9,9 %».
    Прежде — reject wrong. Теперь принимается: 9,9 — корректное
    округление 9,9035… до десятых.
    """
    assert checker.check("≈ 9,9 %", "3100/313", "number")
    assert checker.check("9,9 %", "3100/313", "number")
    assert checker.check("9.9%", "3100/313", "number")
    assert checker.check("≈ 9,9", "3100/313", "number")
    # 2 знака: 9,90 — тоже корректное округление
    assert checker.check("9,90 %", "3100/313", "number")


def test_percent_change_rounded_is_not_arbitrary():
    """Тот же эталон: 9,8 % — это НЕ округление 9,9035… (ошибка 0,1)."""
    assert not checker.check("9,8 %", "3100/313", "number")
    assert not checker.check("9 %", "3100/313", "number")
    assert not checker.check("10 %", "3100/313", "number")
    # 9,90 при k=2 округляется до 9,90, а эталон округляется до 9,90 -> ок;
    # а вот 9,91 при k=2 -> нет
    assert not checker.check("9,91 %", "3100/313", "number")


def test_percent_whatpct_rounded_answer_accepted():
    """
    day1_s3000: «Какой процент составляет число 99 от числа 117?»,
    gold = 1100/13 = 84,615…; учитель: «Ответ: 84.62%».
    Прежде — reject wrong (и ещё: «84.62%» читалось как 0,8462).
    """
    assert checker.check("84.62%", "1100/13", "number")
    assert checker.check("84,62 %", "1100/13", "number")
    assert checker.check("84.62", "1100/13", "number")
    # 1 знак: 84,6 — это корректное округление 84,615… до десятых,
    # значит принимается (учитель заявил точность 1 знак)
    assert checker.check("84,6 %", "1100/13", "number")
    # а вот 84,7 при k=1 -> round(84,7,1)=84,7 != round(84,615,1)=84,6
    assert not checker.check("84,7 %", "1100/13", "number")


def test_percent_change_exact_still_accepted():
    """Точный ответ по-прежнему принимается (не сломали целые)."""
    assert checker.check("50%", "50", "number")
    assert checker.check("50", "50", "number")
    assert checker.check("100%", "100", "number")
    assert checker.check("25%", "25", "number")


def test_percent_sign_dual_reading():
    """
    «50%» — это 50 (процентов) или 0.5 (доля)? Раньше читалось ТОЛЬКО
    как 0.5. Теперь эталон выбирает нужное прочтение.
    """
    assert checker.check("50%", "50", "number")      # проценты
    assert checker.check("50%", "1/2", "number")     # доля
    assert checker.check("0,75", "75%", "number")
    assert checker.check("75%", "3/4", "number")


def test_three_decimal_answer_is_not_thousands():
    """
    day1_s3000: percent.two, gold = 4887/8 = 610.875, учитель ответил
    «610.875». Прежнее правило тысяч читало это как 610875 -> reject.
    """
    assert checker.check("610.875", "4887/8", "number")
    assert checker.check("610,875", "4887/8", "number")
    # и обратное: 1.000.000 — это миллион, не 1.0
    assert checker.check("1.000.000", "1000000", "number")


def test_integer_answers_untouched():
    """Целые ответы — только точное равенство (правка их не трогает)."""
    assert checker.check("42", "42", "number")
    assert not checker.check("43", "42", "number")
    assert not checker.check("42,5", "42", "number")   # 0,5 > допуска 0,05
    assert checker.check("42,00", "42", "number")     # нули точность не меняют
    # «42,0» — k=1, округление 42,0 == 42, но эталон 42 КОНЕЧНАЯ дробь,
    # поэтому действует только точное равенство -> «42,0» не равно «42»
    # (это намеренно строго: правка целые ответы не трогает)


def test_finite_decimal_gold_needs_exact_match():
    """
    Золотой 0,75 (конечная дробь): «0,8» — это ошибка, а не округление.
    Правило округления работает только когда эталон бесконечная дробь
    И ответ сам заявил точность.
    """
    assert checker.check("0,75", "3/4", "number")
    assert not checker.check("0,8", "3/4", "number")
    assert not checker.check("0,7", "3/4", "number")
    # а вот 3100/313 — бесконечная, «9,9» проходит
    assert checker.check("9,9", "3100/313", "number")


def test_tolerance_boundary():
    """Граница округления: сравниваем округления, а не разницу."""
    # gold = 1/3 = 0.3333…; ответ 0,33 -> round(0.33,2)=0.33,
    # round(1/3,2)=0.33 -> равны -> принято
    assert checker.check("0,33", "1/3", "number")
    # ответ 0,3 -> round(0.3,1)=0.3, round(1/3,1)=0.3 -> тоже равны
    assert checker.check("0,3", "1/3", "number")
    # но 0,34 -> round(0.34,2)=0.34 != 0.33 -> отвергнуто
    assert not checker.check("0,34", "1/3", "number")
    # ответ без знаков — точность не заявлена -> только точное равенство
    assert not checker.check("0", "1/3", "number")


def test_precision_explicit():
    """
    Если задача объявила точность (precision), сравнение идёт по
    округлению до неё — независимо от того, конечная дробь эталон.
    """
    # gold 3/4 = 0.75, ответ «0,8» при precision=1 -> round=0.8 оба
    assert checker.check("0,8", "3/4", "number", precision=1)
    # при precision=2: 0,75 != 0,80 -> отвергнуто
    assert not checker.check("0,8", "3/4", "number", precision=2)
    # золотой 3100/313 при precision=1: «9,9» -> round(3100/313,1)=9.9
    assert checker.check("9,9", "3100/313", "number", precision=1)
    assert not checker.check("9,8", "3100/313", "number", precision=1)


def test_units_tail_still_works():
    """Хвост-единица: не сломано."""
    assert checker.check("3 часа", "3", "number")
    assert checker.check("433,5 рубля", "867/2", "number")
    assert checker.check("120 овец", "120", "number")
    assert not checker.check("5 яблок и 3 груши", "5", "number")


def test_approx_sign_stripped():
    """Знак «≈» и слова-приближения не мешают разбору."""
    assert checker.check("≈ 9,9 %", "3100/313", "number")
    assert checker.check("примерно 9,9 %", "3100/313", "number")
    assert checker.check("около 9,9 %", "3100/313", "number")
    assert checker.check("approximately 9.9%", "3100/313", "number")


# ==================================================== date: что НЕ трогаем
def test_date_weekday_unchanged():
    """date: дни недели и даты — по-прежнему точное сравнение."""
    assert checker.check("вторник", "вторник", "weekday")
    assert checker.check("Tuesday", "Tuesday", "weekday")
    assert not checker.check("среда", "четверг", "weekday")
    assert checker.check("05.03.2021", "05.03.2021", "date")
    assert not checker.check("06.03.2021", "05.03.2021", "date")


def test_date_day_count_not_relaxed():
    """
    date.since_ny: учитель ответил 297 вместо 296 (считал 1 января
    первым днём, а не нулевым). Это РЕАЛЬНАЯ ошибка — правка её не
    должна прощать: целые ответы не трогаем.
    """
    assert not checker.check("297", "296", "number")
    assert not checker.check("340", "341", "number")
    assert not checker.check("204", "203", "number")
    assert not checker.check("268", "267", "number")


# ==================================================== прочее не сломано
def test_codeout_unchanged():
    assert checker.check("16", "16", "codeout")
    assert checker.check("16\n", "16", "codeout")
    assert not checker.check("17", "16", "codeout")
    assert not checker.check("1 6", "16", "codeout")


def test_fractions_unchanged():
    assert checker.check("2/4", "1/2", "number")
    assert checker.check("1 1/2", "3/2", "number")
    assert checker.check("0.75", "3/4", "number")
    assert checker.check("1 000", "1000", "number")
    assert checker.check("1,000,000", "1000000", "number")
    assert not checker.check("abc", "42", "number")
    assert not checker.check(None, "42", "number")
    assert not checker.check("", "42", "number")


def test_extract_final_unchanged():
    assert checker.extract_final("Решение.\nОтвет: 42", "ru") == "42"
    assert checker.extract_final("Solution.\nAnswer: 42", "en") == "42"
    assert checker.extract_final("Без ответа", "ru") is None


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
