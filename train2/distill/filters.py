"""
О29: фильтры приёмки решения учителя.

Отбраковка (ТЗ п.3):
  * ok = (final == gold) после нормализации;
  * дедуп по нормализованному тексту вопроса;
  * утечка: вопрос не совпадает дословно с eval-наборами и с
    замороженным test_tasks.jsonl;
  * язык решения != язык задачи;
  * китайские иероглифы (CJK);
  * обрыв без строки «Ответ:»/«Answer:».

Также отсев по длине: решение (вопрос + рассуждение + ответ) должно
укладываться в <=400 наших SPM-токенов. Длиннее — в отдельную
корзину, в основной набор не идёт.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import checker  # noqa: E402

ROOT = HERE.parents[1]
EVALS = ROOT / "train2" / "evals"
TEST_SET = HERE / "test_tasks.jsonl"
SPM_PATH = ROOT / "train2" / "tokenizer" / "osa-tokenizer-32k.model"

MAX_OUR_TOKENS = 400

# CJK: китайские, японские, корейские иероглифы
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                  r"\u3040-\u30ff\uac00-\ud7af]")
# кириллица и латиница — для определения языка текста
_CYR = re.compile(r"[а-яёА-ЯЁ]")
_LAT = re.compile(r"[a-zA-Z]")


def norm_q(q):
    """Нормализация текста вопроса (дедуп и утечка)."""
    s = re.sub(r"\s+", " ", str(q).strip().lower())
    s = re.sub(r"[^\w\s]", "", s, flags=re.UNICODE)
    return s


def has_cjk(text):
    return bool(_CJK.search(text or ""))


# fenced-блоки кода
_FENCE = re.compile(r"```.*?```", re.S)
# инлайн-код и одиночные идентификаторы: `x`, x=5, C(9,4), mod
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
# вызов функции: max( min( len( str( bin( sum( range( print(
_CALL = re.compile(r"[^\W\d_]+\s*\(", re.UNICODE)
# присваивание/оператор рядом с идентификатором: x = 5, a+b, h mod 7
_CODEISH = re.compile(
    r"[^\W\d_]{1,12}\s*(?:[=+\-*/%<>]=?|\bmod\b|\bdiv\b)\s*[\d(]"
    r"|[\d)]\s*[=+\-*/%<>]=?\s*[^\W\d_]{1,12}", re.UNICODE)
# математические операторы, функции и имена алгоритмов: в верном решении
# на русском они стоят на латинице, но языком прозы не являются
_MATH_WORDS = {
    "mod", "div", "gcd", "lcm", "max", "min", "abs", "sqrt", "pow",
    "log", "ln", "exp", "sin", "cos", "tan", "floor", "ceil", "round",
    "sum", "len", "int", "str", "bin", "hex", "oct", "range", "print",
    "sorted", "enumerate", "zip", "map", "filter", "set", "dict",
    "list", "tuple", "float", "bool", "true", "false", "none",
    "zeller", "euler", "gauss", "sundays", "pascal", "newton",
    "congruence", "algorithm", "python",
}

# Правка 11.12.2026 (О29 §14): календарные и алгоритмические ТЕРМИНЫ.
# Это не проза, поэтому язык решения они не определяют. Без этого
# русское решение вида «Используем Known Dates: …» считалось смешанным
# (11 ложных отказов lang_mixed на 5900 записей day1).
_TECH_WORDS = {
    "known", "gregorian", "julian", "calendar", "formula", "weekday",
    "weekdays", "dates", "date", "leap", "remainder", "quotient",
    "divisor", "divisors", "consider", "january", "february", "march",
    "april", "june", "july", "august", "september", "october",
    "november", "december", "jan", "feb", "mar", "apr", "jun", "jul",
    "aug", "sep", "sept", "oct", "nov", "dec",
}

# Шаблоны, формулировку которых меняли 11.12.2026 (О29 §14): из-за
# смены текста вопроса ТЕКСТОВЫЙ сторож утечки их больше не ловит,
# поэтому для них нужен семантический сторож (tpl + nums).
_SEMANTIC_GUARD_TPLS = {"percent.whatpct", "percent.change"}


def _strip_code(text):
    """
    Убрать код и формулы, оставив прозу.

    Убираем:
      * fenced-блоки ```...```;
      * вызовы функций — токен, за которым идёт «(»: max( min( len( bin(;
      * присваивания и выражения с операторами: x = 9, a+b, h mod 7.

    Без этого верные решения «max(8, 11, 5) = 11, min(8, 11, 5) = 5,
    разница равна 6» считались смешанным языком из-за имён функций.
    """
    t = _FENCE.sub(" ", text or "")
    t = _CALL.sub(" ", t)
    t = _CODEISH.sub(" ", t)
    return t


def detect_lang(text, min_words=3):
    """
    Язык ПРОЗЫ решения: 'ru', 'en', 'mixed' или 'other'.

    Считаем только СЛОВА длиной >= 3 букв. Причина: в верном решении
    на русском полно латинских идентификаторов — переменные q, m, K,
    J, h, x, mod, имена функций. Раньше они считались наравне с
    прозой, и верные решения браковались как lang_mixed
    (date-1000-000016 с символами ⌊ ⌋, code-1000-000001 «x = 9, затем
    x = 9 * 2 = 18»).

    Математические символы (⌊ ⌋ · − —) не являются буквами и в подсчёт
    не попадают вовсе.

    Правка 11.12.2026 (О29 §14): календарные и алгоритмические
    термины (Known Dates, Gregorian Calendar, remainder, Leap, названия
    месяцев) — тоже не проза, они исключены. Без этого русское
    решение «Используем Known Dates: 1 января 2017 — воскресенье…»
    считалось смешанным: 11 ложных отказов lang_mixed на 5900 записей
    day1 (замер, _o29_lang3.py).

    Если слов меньше min_words (решение состоит из формул) — 'other',
    и фильтр язык не проверяет: чисто математическое решение верно
    на любом языке.
    """
    if not text:
        return "other"
    t = _strip_code(text)
    cyr = lat = 0
    for w in _TOKEN.findall(t):
        if len(w) < 3:
            continue          # переменные x, q, K, m — не слова
        if w.lower() in _MATH_WORDS:
            continue          # mod, max, gcd, Zeller — не проза
        if w.lower() in _TECH_WORDS:
            continue          # Known Dates, remainder, Leap — не проза
        c = len(_CYR.findall(w))
        l = len(_LAT.findall(w))
        if c > l:
            cyr += 1
        elif l > c:
            lat += 1
    tot = cyr + lat
    if tot < min_words:
        return "other"
    if cyr / tot >= 0.85:
        return "ru"
    if lat / tot >= 0.85:
        return "en"
    return "mixed"


def strip_thinking(text):
    """
    Убрать блоки рассуждения (<thought>/<think>) из решения.

    В основной набор идёт решение БЕЗ тегов thinking.
    """
    if not text:
        return ""
    t = text
    for open_tag, close_tag in (("<thought>", "</thought>"),
                                ("<think>", "</think>")):
        # незакрытый тег в начале — всё до конца считаем рассуждением
        if open_tag in t and close_tag not in t:
            t = t.split(open_tag, 1)[0]
        t = re.sub(re.escape(open_tag) + r".*?" + re.escape(close_tag),
                   "", t, flags=re.S)
    return t.strip()


class SpmCounter:
    """Счётчик наших SPM-токенов (32k)."""

    def __init__(self, path=SPM_PATH):
        import sentencepiece as sp
        self.t = sp.SentencePieceProcessor()
        self.t.Load(str(path))
        self.vocab = self.t.GetPieceSize()

    def count(self, text):
        return len(self.t.EncodeAsIds(text or ""))


class Filters:
    """Набор фильтров с накопленными причинами отбраковки."""

    def __init__(self, use_spm=True):
        self.seen = set()
        self.reasons = {}
        self._spm = None
        if use_spm:
            try:
                self._spm = SpmCounter()
            except Exception as e:
                print(f"!!! SPM не загружен: {type(e).__name__}: {e}")

        self.eval_keys = self._load_eval_keys()
        self.test_keys = self._load_test_keys()
        self.test_semantic = self._load_test_semantic()

    def _load_eval_keys(self):
        out = set()
        for p in sorted(EVALS.glob("facts*.jsonl")):
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                for k in ("question", "q", "prompt", "text"):
                    if isinstance(o.get(k), str):
                        out.add(norm_q(o[k]))
        p = EVALS / "prompts.txt"
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    out.add(norm_q(ln))
        return out

    def _load_test_keys(self):
        """Вопросы замороженного test — train обязан их обходить."""
        out = set()
        if TEST_SET.exists():
            for ln in TEST_SET.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    o = json.loads(ln)
                except Exception:
                    continue
                if isinstance(o.get("question"), str):
                    out.add(norm_q(o["question"]))
        return out

    def _load_test_semantic(self):
        """
        Семантические ключи замороженного test: (tpl, nums).

        Правка 11.12.2026 (О29 §14). Для шаблонов, у которых 11.12
        сменили формулировку (percent.whatpct, percent.change), ТЕКСТОВЫЙ
        сторож утечки перестал работать: вопрос в train стал отличаться
        от вопроса в test. Чтобы утечки не было, для этих шаблонов
        сравнивается не текст, а (шаблон, числа) — то есть смысл задачи.

        Замер: без этого на seed 3001/3002/3009/3011 в train попадали
        4 задачи, совпадающие с test по смыслу (_o29_leak2.py).
        """
        out = set()
        if not TEST_SET.exists():
            return out
        for ln in TEST_SET.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            tpl = o.get("tpl")
            if tpl in _SEMANTIC_GUARD_TPLS:
                out.add((tpl, json.dumps(o.get("nums"), sort_keys=True,
                                        ensure_ascii=False)))
        return out

    def _rej(self, reason):
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def our_tokens(self, question, solution):
        if self._spm is None:
            return None
        return self._spm.count(question) + self._spm.count(solution)

    def judge(self, task, raw_text):
        """
        Проверить решение учителя.

        Возвращает dict с полями:
          ok, final, solution, our_tokens, reject (причина или None),
          keep_long (в корзину «длинных», не в основной набор).
        """
        q = task["question"]
        lang = task["lang"]
        res = {"ok": False, "final": None, "solution": "", "our_tokens": None,
               "reject": None, "keep_long": False, "teacher_tokens": None}

        if not raw_text or not raw_text.strip():
            res["reject"] = "empty"
            self._rej("empty")
            return res

        if has_cjk(raw_text):
            res["reject"] = "cjk"
            self._rej("cjk")
            return res

        sol = strip_thinking(raw_text)
        if not sol.strip():
            res["reject"] = "empty_after_strip"
            self._rej("empty_after_strip")
            return res

        final = checker.extract_final(sol, lang)
        if final is None:
            res["reject"] = "no_answer_line"
            self._rej("no_answer_line")
            return res
        res["final"] = final
        res["solution"] = sol

        # --- язык решения vs язык задачи ---
        # Проверяем по тексту решения (не по строке ответа: там может
        # быть только число).
        body = re.sub(r"^\s*(Ответ|Answer)\s*[:：].*$", "", sol,
                      flags=re.M | re.I)
        dl = detect_lang(body)
        if dl in ("ru", "en") and dl != lang:
            res["reject"] = f"lang_mismatch({dl}!={lang})"
            self._rej("lang_mismatch")
            return res
        if dl == "mixed":
            res["reject"] = "lang_mixed"
            self._rej("lang_mixed")
            return res

        # --- утечка ---
        k = norm_q(q)
        if k in self.eval_keys:
            res["reject"] = "leak_eval"
            self._rej("leak_eval")
            return res
        if k in self.test_keys:
            res["reject"] = "leak_test"
            self._rej("leak_test")
            return res

        # --- утечка по СМЫСЛУ (шаблон + числа) ---
        # Для шаблонов со сменённой формулировкой текстовый сторож
        # не срабатывает, поэтому сравниваем (tpl, nums).
        tpl = task.get("tpl")
        if tpl in _SEMANTIC_GUARD_TPLS:
            sk = (tpl, json.dumps(task.get("nums"), sort_keys=True,
                                  ensure_ascii=False))
            if sk in self.test_semantic:
                res["reject"] = "leak_test_semantic"
                self._rej("leak_test_semantic")
                return res

        # --- дедуп ---
        if k in self.seen:
            res["reject"] = "dup"
            self._rej("dup")
            return res

        # --- правильность ---
        # precision: задача сама объявила требуемое округление
        # («округлите до десятых») — тогда сравнение идёт по нему.
        if not checker.check(final, task["gold"], task["checker"],
                             precision=task.get("precision")):
            res["reject"] = "wrong"
            self._rej("wrong")
            return res

        res["ok"] = True
        self.seen.add(k)

        # --- длина в наших токенах ---
        ot = self.our_tokens(q, sol)
        res["our_tokens"] = ot
        if ot is not None and ot > MAX_OUR_TOKENS:
            res["keep_long"] = True
            self._rej("too_long_for_main")
        return res

    def report(self):
        return dict(sorted(self.reasons.items(), key=lambda kv: -kv[1]))


if __name__ == "__main__":
    f = Filters()
    print(f"eval-ключей: {len(f.eval_keys)}, test-ключей: {len(f.test_keys)}")
    if f._spm:
        print(f"SPM vocab: {f._spm.vocab}")
        print(f"тест: 'Ответ: 42' -> {f._spm.count('Ответ: 42')} токенов")
    t = {"question": "Сколько будет 2+2?", "gold": "4", "checker": "number",
         "lang": "ru"}
    print(filt := f.judge(t, "Складываем.\nОтвет: 4"))
    print("причины:", f.report())
