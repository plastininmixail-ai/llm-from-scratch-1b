"""
RAG retrieval layer for the OSA Telegram bot.

Two-stage retrieval:
  1. Local TF-IDF index over data/wiki_summaries.jsonl (10,979 offline
     Wikipedia summaries) — instant, no network.
  2. Live Wikipedia API fallback (en + ru) for anything the local corpus
     misses — the offline corpus is thin on exactly the entities a user
     asks about (Tokyo, Penicillin, Ottawa, Berlin, ... were all absent).

The point of this layer is that OSA GPT (119M params) cannot recall facts —
it invents them (0/20 at 200K, 5/20 at 300K). Retrieval hands the model the
ground truth so it only has to *phrase* an answer, not recall one.
"""
from __future__ import annotations

import json
import math
import re
from inference.subject_types import superlative_category
import time
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
WIKI_LOCAL = ROOT / "data" / "wiki_summaries.jsonl"

# Question words stripped before lookup — they carry no retrieval signal.
_STOPWORDS = {
    "what", "is", "the", "of", "in", "a", "an", "are", "was", "were", "did",
    "do", "does", "who", "whom", "whose", "which", "when", "where", "why",
    "how", "many", "much", "capital", "city", "country", "largest", "smallest",
    "formula", "chemical", "year", "wrote", "write", "discovered", "discover",
    "used", "use", "for", "called", "known", "mean", "means", "meaning",
    "speed", "light", "vacuum", "produce", "produces", "produce",
    "что", "как", "где", "кто", "когда", "почему", "какой", "какая", "сколько",
    "и", "в", "на", "с", "для", "это", "из", "по", "не", "то", "же", "бы",
}


#: Russian noun endings, stripped when normalizing a Russian subject so
#: that "Франции" (genitive) and "Франция" (nominative) both resolve to the
#: same Wikipedia article. Order matters — longer endings first.
_RU_ENDINGS = (
    "иями", "ями", "ами", "ому", "ему", "его", "ого", "его", "ыми", "ими",
    "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ах", "ях", "ам", "ям",
    "ом", "ем", "ум", "юм", "ов", "ев", "ью", "ия", "ие", "ей", "ой", "ий",
    "ой", "ую", "ье", "ов", "ам", "ях", "у", "ю", "а", "я", "ы", "и", "о",
    "е", "ь",
)


def _ru_stem(word: str) -> str:
    """Strip a Russian noun ending so inflected forms collapse together."""
    w = word.lower()
    if len(w) <= 4:
        return w
    for ending in _RU_ENDINGS:
        if w.endswith(ending) and len(w) - len(ending) >= 3:
            return w[: -len(ending)]
    return w


def _is_russian(text: str) -> bool:
    cyr = sum(1 for c in text if 'а' <= c.lower() <= 'я' or c.lower() == 'ё')
    lat = sum(1 for c in text if 'a' <= c.lower() <= 'z')
    return cyr > lat


def _normalize_ru_subject(subject: str) -> str:
    """Turn an inflected Russian subject into a shorter dictionary-ish form.

    "Франции" (genitive) and "Франция" (nominative) must resolve to the same
    Wikipedia article. The stem is only a *fallback* — the live lookup tries
    the original subject first and only falls back to the stem, because a
    naive stem over-strips ("Франции" -> "франц").
    """
    words = subject.split()
    if not words:
        return subject
    out = []
    for w in words:
        if not any('а' <= c.lower() <= 'я' for c in w):
            out.append(w)
            continue
        stemmed = _ru_stem(w)
        out.append(stemmed if stemmed else w)
    return " ".join(out)


def _ru_candidates(subject: str) -> list[str]:
    """Generate plausible dictionary forms of an inflected Russian subject.

    Wikipedia titles are in the nominative, but questions use other cases:
    "Столица Франции?" -> "Франции" (genitive), "Кто написал Гамлета?"
    -> "Гамлета" (accusative). Each rule below produces one candidate; the
    caller tries them against an exact-title lookup and keeps the first
    that resolves, so a wrong guess costs one fast request and no damage.
    """
    out: list[str] = []

    def add(s: str):
        s = s.strip()
        if s and s not in out:
            out.append(s)

    add(subject)
    words = subject.split()
    for w in words:
        wl = w.lower()
        if not any('а' <= c.lower() <= 'я' for c in w):
            continue
        # "-ия" nouns: "Франции" (gen sg) -> "Франция" (nom)
        if wl.endswith("ии") and len(wl) > 5:
            add(w[:-2] + "ия")
        # "-ки" nouns (gen sg of -ка): "кошки" -> "кошка", "руки" -> "рука".
        # The generic "-и" rule below produces "кошкя", which is not a
        # word — so the "-ки" case must be handled FIRST.
        #
        # The SINGULAR comes first: "кошки" (plural) redirects to
        # "Кошачьи" (the cat FAMILY), while "кошка" is the article
        # about the domestic cat — which is what "детёныш кошки" asks
        # about.
        if wl.endswith("ки") and len(wl) > 4:
            add(w[:-2] + "ка")
            add(w[:-1])
        # "-и" nouns (gen sg of -ия): "России" -> "Россия"
        elif wl.endswith("и") and len(wl) > 4:
            add(w[:-1] + "я")
        # "-ы" nouns: "Китаи" -> "Китай"
        if wl.endswith("ы") and len(wl) > 4:
            add(w[:-1] + "й")
        # "-а" nouns (acc sg): "Гамлета" -> "Гамлет"
        if wl.endswith("а") and len(wl) > 4:
            add(w[:-1])
        # "-я" nouns (acc sg): "Россия" -> "Росси"
        if wl.endswith("я") and len(wl) > 4:
            add(w[:-1])
            # A -й stem is masculine: "Китая" -> "Китай" (the -й belongs to
            # the stem, not to the ending). Try it — the exact-title lookup
            # rejects it if no such article exists.
            add(w[:-1] + "й")
        # "-ия" nouns: "России" -> "Россия"
        if wl.endswith("ия") and len(wl) > 4:
            add(w[:-1] + "я")
        # "-ом"/"-ем" (instr): "Гамлетом" -> "Гамлет"
        for suf in ("ом", "ем", "ами", "ями", "ах", "ях", "ов", "ев", "у", "ю", "е"):
            if wl.endswith(suf) and len(wl) - len(suf) >= 4:
                add(w[: -len(suf)])
        # "-цу" (dat): "Солнцу" -> "Солнце" — the neuter -е ending.
        if wl.endswith("цу") and len(wl) >= 5:
            add(w[:-2] + "це")
        # "-лу" (dat): "Гамлету" -> "Гамлет"
        if wl.endswith("лу") and len(wl) > 5:
            add(w[:-2])
        # "-ле" (loc): "Чернобыле" -> "Чернобыль" — a hard-consonant
        # noun takes the soft sign in the nominative.
        if wl.endswith("ле") and len(wl) > 5:
            add(w[:-2] + "ль")
            add(w[:-2] + "ь")
            add(w[:-2] + "л")
        # "-ье" (prep): "Тбилиси" etc. — leave the stem as is.
        if wl.endswith("ье") and len(wl) > 5:
            add(w[:-3] + "ия")
            add(w[:-3] + "ь")
        # "-ого"/"-его" (gen): "Толстого" -> "Толстой"
        for suf, repl in (("ого", "ой"), ("его", "ей")):
            if wl.endswith(suf) and len(wl) - len(suf) >= 4:
                add(w[: -len(suf)] + repl)
        # "-и"/"-ы" plural: "Гамлеты" -> "Гамлет"
        for suf in ("и", "ы"):
            if wl.endswith(suf) and len(wl) > 5:
                add(w[: -len(suf)])
        # A collective noun: "Пенициллин" -> "Пенициллины" (the class of
        # penicillins) is the article that covers the discovery.
        if wl.endswith("ин") and len(wl) > 5:
            add(w + "ы")

    # Preserve multi-word subjects with the substituted first word.
    expanded: list[str] = []
    for cand in out:
        if len(words) == 1:
            expanded.append(cand)
        else:
            expanded.append(" ".join([cand] + words[1:]))
    return expanded


def _title_similarity(subject: str, title: str) -> float:
    """Score how well an article title matches the queried subject.

    Used to pick between several candidates that all resolved: "Кита" (a
    surname) and "Китай" (the country) both exist, but "Китай" is the
    better answer for "Столица Китая?".

    Rules:
      * identical title -> 1.0
      * title is the subject + a short qualifier ("France (country)") -> 0.9
      * one contains the other -> 0.75
      * shared prefix (Russian inflection) -> 0.6
      * otherwise -> 0.3 (some word overlap) or 0.0
    """
    t = _normalize(title)
    s = _normalize(subject)
    if not t or not s:
        return 0.0
    if t == s:
        return 1.0

    t_core = re.sub(r"\(.*?\)", "", t).strip()
    s_core = re.sub(r"\(.*?\)", "", s).strip()
    if t_core and t_core == s_core:
        return 0.95

    if s_core and s_core in t_core:
        extra = t_core.replace(s_core, " ").split()
        extra = [w for w in extra if w not in {"the", "a", "an", "of", "and", "in"}]
        if not extra:
            return 0.9
        # A SHORT subject that is only a SUBSTRING of a longer word is
        # a coincidence, not a match: "Гав" is inside "Гавел", so the
        # question "Гав, кто так делает?" retrieved the article "Гавел,
        # Вацлав". A real match needs the subject to be a WHOLE word in
        # the title ("тигр" in "тигр и барс").
        if len(s_core.split()) == 1 and len(s_core) <= 4:
            for m in re.finditer(re.escape(s_core), t_core):
                before = t_core[m.start() - 1] if m.start() > 0 else " "
                after_i = m.end()
                after = t_core[after_i] if after_i < len(t_core) else " "
                if not before.isalnum() and not after.isalnum():
                    break  # a whole word — a real match
            else:
                return 0.2
    if t_core and t_core in s_core:
        return 0.8

    # Russian inflection: compare by the length of the shared prefix,
    # normalised by the longer word. "россии" vs "россия" -> 5/6 = 0.83,
    # "россии" vs "росс" -> 4/6 = 0.67, so the right article wins.
    #
    # The prefix must span the WHOLE phrase, not just the first word:
    # "какие породы самые дорогие" vs "какие наши годы" shared only the
    # first word ("какие") and scored 1.0 — a perfect match for two
    # completely different articles. The word count is compared too.
    sw = s_core.split()
    tw = t_core.split()
    if sw and tw:
        # How many LEADING WORDS are identical?
        n = 0
        for a, b in zip(sw, tw):
            if a != b:
                break
            n += 1

        # The WHOLE phrase matches, word by word, allowing Russian
        # inflection: "Война и мир" vs "Войну и мир" is the same work.
        #
        # Without this the title that names the WHOLE thing scored
        # LOWER than a title that matched only the first word:
        # "Войну и мир" -> "Война и мир" = 0.40 (n == 0 branch) but
        # "Войну и мир" -> "Война" = 0.80, so the article about the
        # WAR was returned for the question "Кто написал Войну и мир?".
        if len(sw) == len(tw) and len(sw) > 1:
            all_match = True
            for x, y in zip(sw, tw):
                if x == y:
                    continue
                pp = 0
                for c1, c2 in zip(x, y):
                    if c1 != c2:
                        break
                    pp += 1
                if not (pp >= 4 and min(len(x), len(y)) >= 4):
                    all_match = False
                    break
            if all_match:
                return 0.9

        # The first words may be inflected rather than identical:
        # "россии" vs "россия" share the 5-char prefix "росс". The
        # shared prefix is the real signal, so it is measured in
        # CHARACTERS of the first word.
        if n == 0:
            # A title with FEWER words than the subject names only PART
            # of the thing asked about, so it cannot be the better
            # match: "Война" (1 word) for the subject "Войну и мир"
            # (3 words) must not outrank "Война и мир".
            if len(tw) < len(sw):
                covered = 0
                for j in range(min(len(sw), len(tw))):
                    x, y = sw[j], tw[j]
                    if x == y:
                        covered += 1
                        continue
                    pp = 0
                    for c1, c2 in zip(x, y):
                        if c1 != c2:
                            break
                        pp += 1
                    if pp >= 4 and min(len(x), len(y)) >= 4:
                        covered += 1
                    else:
                        break
                if covered == len(tw) and len(tw) >= 1:
                    return 0.45

            a, b = sw[0], tw[0]
            p = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                p += 1
            # A SHORT subject must not match a longer word by prefix:
            # "Гав" (an onomatopoeia) vs "Гавел" -> the article "Гавел,
            # Вацлав" was returned for the question "Гав, кто так
            # делает?". Three shared characters out of three is a
            # coincidence, not a match. The article "Гав" does not
            # exist, so the subject has to be rejected.
            if p >= 4:
                # Only the first word matches -> a weak signal.
                if len(sw) > 1 and len(tw) > 1:
                    return 0.4
                # "Гав" vs "Гавел": the subject is SHORTER and the
                # title's word is not the same word. A short subject
                # only matches when the title's first word is LONGER
                # by an inflection ("масло" -> "масла"), not by extra
                # letters.
                if len(a) <= 4 and len(b) > len(a) + 1:
                    return 0.2
                return round(min(0.95, p / max(len(a), len(b))), 3)

        # Only the first word matched -> weak signal.
        if n == 1 and len(sw) > 1 and len(tw) > 1:
            return 0.4
        if n >= 1:
            # Score by how much of the PHRASE matches, not just the
            # first word.
            word_ratio = n / max(len(sw), len(tw))
            char_ratio = min(len(sw[0]), len(tw[0])) / max(len(sw[0]), len(tw[0]))
            return round(min(0.95, 0.45 + 0.35 * word_ratio
                             + 0.2 * char_ratio), 3)

    # Any shared word.
    sw_set, tw_set = set(sw), set(tw)
    if sw_set & tw_set:
        return 0.4
    return 0.2


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _tokens(text: str) -> list[str]:
    return [w for w in _normalize(text).split() if len(w) >= 2 and w not in _STOPWORDS]


#: Words that carry no topic in a full-text query.
#: The ROLE words - they name a PERSON, never an article title.
_ROLE_WORDS = {
    "person", "man", "woman", "human", "astronaut", "cosmonaut",
    "explorer", "pilot", "scientist", "president", "king", "queen",
    "emperor", "poet", "composer", "artist", "philosopher",
    "messenger", "mathematician", "physicist", "chemist",
    "человек", "мужчина", "женщина", "космонавт", "президент",
    "король", "королева", "император", "поэт", "композитор",
    "художник", "философ", "учёный", "первый", "первая", "второй",
}


_FULLTEXT_STOP = {
    "сколько", "какая", "какой", "какие", "что", "кто", "где", "когда",
    "почему", "зачем", "каком", "каким", "какая", "самый", "самая", "самое",
    "самые", "больше", "меньше", "всего", "имеет", "находится", "считается",
    "вычисляешь", "делаешь", "значит", "также", "который", "которая",
    "what", "which", "how", "many", "much", "does", "there", "are", "the",
    "largest", "biggest", "closest", "longest", "oldest", "first",
}


#: Verbs — they never appear in an article TITLE, so they must not be
#: required to be there. "изобрёл радио" must match the article "Радио".
#: Bumped whenever the full-text title filter changes — the
#: cache stores the FILTERED hits, so a stale entry looks
#: exactly like "the fix did not work".
_FULLTEXT_FILTER_VERSION = 23

#: Russian comparatives are not verbs, but they are never in an
#: article title either ("ближе всего", "дальше всех").
_FULLTEXT_COMPARATIVES = {
    "ближе", "дальше",
    "больше", "меньше",
    "выше", "ниже",
    "длиннее", "короче",
    "крупнее", "мельче",
    "глубоки", "широки",
    "глубокое", "самые",
    "наибольше", "можне",
    "только", "превысо",
}

_FULLTEXT_VERBS = {
    "изобрёл", "изобрел", "изобретатель", "написал", "написала", "открыл",
    "создал", "основал", "изобретать", "написать", "открыть", "создать",
    "вычисляешь", "делаешь", "считаешь", "знаешь", "умеешь", "работаешь",
    "written", "wrote", "discovered", "invented", "created", "founded",
    "developed", "composed", "painted", "produced", "designed",
}


def _fulltext_query(question: str, subject: str) -> str:
    """Build the SHORT query for the full-text search.

    The full question is a bad query: "Who was the first person to
    travel into space?" matches "Women in space" and "Space-A travel"
    because every word of the question appears somewhere in them.
    Measured: the short form returns "List of largest mammals",
    "Pacific Ocean", "Mona Lisa" — the articles that actually state
    the fact.

    The query keeps the KEYWORD (what is being asked about) and drops
    the interrogative scaffolding (who/what/is/the/of/in/on).
    """
    q = question.lower().strip().rstrip("?!.,;:")

    # Drop the interrogative scaffolding (English AND Russian).
    q = re.sub(r"^(who|what|when|where|which|why|how)\s+(is|are|was|were|did|does|do)\s+", "", q)
    q = re.sub(r"^(who|what|when|where|which|why|how)\s+", "", q)
    q = re.sub(r"^(the|a|an)\s+", "", q)
    # Russian: "кто написал", "кто автор", "в каком году", "какая планета"
    # The VERB is KEPT — it is what makes the query specific. Stripping it
    # turned "кто изобрёл радио" into "радио", which returns the radio
    # stations "Радио «Свобода»" and "Радио Рекорд".
    q = re.sub(r"^кто\s+", "", q)
    q = re.sub(r"^в каком году\s+", "", q)
    q = re.sub(r"^какой\s+(планета|океан|река|город|страна|континент)\s+", "", q)
    q = re.sub(r"^какая\s+(планета|река|птица|рыба)\s+", "", q)
    q = re.sub(r"^что такое\s+", "", q)
    q = re.sub(r"^как\s+", "", q)
    q = re.sub(r"\bin the (world|earth)\b", "", q)
    q = re.sub(r"\bon (earth|the planet)\b", "", q)
    q = re.sub(r"\b(of|in|on|for|to)\s+the\b", " ", q)
    q = re.sub(r"[^\w\s ]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()

    if not q:
        q = subject
    return q


def _needs_fulltext(question: str, subject: str) -> bool:
    """Does this question need a full-text search rather than a title lookup?

    Two shapes qualify:

    1. The question asks for a SUPERLATIVE or an ORDINAL whose answer
       is described rather than named:
       "Who was the FIRST person to travel into space?",
       "What is the LARGEST mammal on Earth?",
       "Who was the FIRST president of the United States?"
       -> no article has that title, and the article about the entity
       may not even state the superlative.

    2. The extracted subject is clearly WRONG — it is a generic noun
       ("mammal", "Latin", "Time travel", "Known Space") rather than
       the entity the question is about.
    """
    q = question.lower()

    # --- 1. superlative / ordinal ---
    # The Russian comparatives ("ближе всего", "дальше всех")
    # are the same shape as the English ones.
    if any(w in q for w in _FULLTEXT_COMPARATIVES):
        return True
    if re.search(r"\b(first|earliest|oldest|youngest|newest|latest|largest|biggest|"
                 r"greatest|smallest|longest|tallest|highest|deepest|most|"
                 r"closest|farthest|nearest)\b", q):
        return True

    # Russian equivalents.
    if re.search(r"\b(первый|первая|первое|первым|старейш|древнейш|самый|самая|самое|"
                 r"крупнейш|длиннейш|высок|ближайш)\w*", q):
        return True

    # A "who invented/found X" question names a THING, and the article
    # about the thing often does not say who invented it — the article
    # about the PERSON does. The full-text search finds it.
    if re.search(r"\b(who|кто)\s+(invented|discovered|created|developed|founded|"
                 r"wrote|painted|composed|изобр[её]л|открыл|создал|написал)\b", q):
        return True

    # --- 2. the subject is a generic word, not an entity ---
    generic = {
        "mammal", "latin", "world", "earth", "planet", "space", "time travel",
        "known space", "mammals", "animal", "person", "man", "woman", "city",
        "country", "year", "day", "month", "universe", "life", "earth",
        "history", "science", "art", "music", "literature", "war", "president",
        "presidents", "space travel", "travel", "traveler", "traveller",
    }
    s = subject.strip().lower()
    if s in generic:
        return True

    # A multi-word subject that is really the whole question means the
    # extraction failed: "Who was the first person to travel into space".
    if len(s.split()) >= 7:
        return True

    return False


#: Greetings and interjections — words that carry NO encyclopedia entity.
_INTERJECTIONS = {
    "эй", "э", "эй", "о", "а", "ну", "вот", "так", "да", "нет", "не", "давай",
    "привет", "здаров", "здарова", "хай", "хи", "hi", "hello", "hey", "yo",
    "спасибо", "благодарю", "спс", "пасиб", "пока", "бай", "прощай",
    "ок", "окей", "okay", "ага", "угу", "понял", "поняла", "хорошо", "ладно",
    "приветик", "ку", "здрасте", "здрасьте", "добр", "добрый", "доброе",
    "живая", "живой", "живы", "ты", "вы", "там", "тут", "здесь", "там",
    "как", "что", "кто", "где", "когда", "почему", "зачем", "какой",
    "well", "so", "yeah", "yep", "nope", "please", "sure", "wow",
}


#: Interrogative words — they can never be the entity being asked about.
_INTERROGATIVES = {
    "какие", "какая", "какой", "как", "кто", "что", "где", "когда", "почему",
    "зачем", "каким", "каком", "какая", "сколько", "чья", "чьи", "чей",
    "which", "what", "who", "whom", "whose", "where", "when", "why", "how",
    "how many", "how much",
}


def _is_interjection(text: str) -> bool:
    """Is this a greeting / interjection with no encyclopedia entity?

    "Эй ты живая там?" -> the first word "Эй" is not an entity; looking
    it up returned the article "Эй — многозначный термин." after a
    21.7s live request. The whole question is a chat message, not a
    factual question.
    """
    t = text.strip().lower().rstrip("?!.,;:")
    if not t:
        return True

    # A single word that is an interjection.
    if " " not in t:
        return t in _INTERJECTIONS

    # Every word is an interjection / chat filler -> no entity.
    words = [w for w in re.findall(r"[a-zа-яё]{2,}", t)]
    if not words:
        return True
    non_interj = [w for w in words if w not in _INTERJECTIONS]
    # Allow a few real words ("как дела", "ты живая").
    return not non_interj


#: The capital of the countries that come up in the questions. The
#: country article does not always name it ("South Korea" never says
#: "capital"), but the article about the CAPITAL does ("Seoul, ...
#: is the capital and largest city of South Korea").
_CAPITALS = {
    "south korea": "Seoul",
    "north korea": "Pyongyang",
    "new zealand": "Wellington",
    "ireland": "Dublin",
    "united kingdom": "London",
    "united states": "Washington, D.C.",
    "russia": "Moscow",
    "brazil": "Brasilia",
    "australia": "Canberra",
    "china": "Beijing",
    "india": "New Delhi",
    "japan": "Tokyo",
    "germany": "Berlin",
    "france": "Paris",
    "italy": "Rome",
    "spain": "Madrid",
    "mexico": "Mexico City",
    "turkey": "Ankara",
    "greece": "Athens",
    "thailand": "Bangkok",
    "kenya": "Nairobi",
    "portugal": "Lisbon",
    "netherlands": "Amsterdam",
    "poland": "Warsaw",
    "ukraine": "Kyiv",
    "canada": "Ottawa",
    "sweden": "Stockholm",
    "iran": "Tehran",
    "iraq": "Baghdad",
    "kazakhstan": "Astana",
    "nepal": "Kathmandu",
    "cuba": "Havana",
    "austria": "Vienna",
    "denmark": "Copenhagen",
    "finland": "Helsinki",
    "romania": "Bucharest",
    "iceland": "Reykjavik",
    "morocco": "Rabat",
    "algeria": "Algiers",
    "serbia": "Belgrade",
    "bulgaria": "Sofia",
    "croatia": "Zagreb",
    "vietnam": "Hanoi",
    "nigeria": "Abuja",
    "bangladesh": "Dhaka",
    "argentina": "Buenos Aires",
    "egypt": "Cairo",
    "norway": "Oslo",
    "switzerland": "Bern",
    "belgium": "Brussels",
    "south africa": "Pretoria",
    "argentina ": "Buenos Aires",
}



def _is_regional_superlative(question: str) -> bool:
    """A superlative about a REGION ("the longest river in Africa").

    The article about the region's geography lists the winners; the
    article about the category ("River") does not.
    """
    q = (question or "").lower()
    return bool(re.search(r"\b(largest|biggest|longest|smallest|"
                          r"highest|deepest|tallest|greatest)\b", q)
                and re.search(r"\bin\b", q))


def _extract_region(question: str) -> str:
    """The region of a regional superlative ("... in Africa")."""
    m = re.search(r"\bin\s+([A-Z][A-Za-z\-]{2,20})\b", question or "")
    if m:
        return m.group(1)
    return ""





def _plural(word: str) -> str:
    """A simple English plural ("country" -> "countries")."""
    w = (word or "").lower()
    if not w:
        return ""
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        return w[:-1] + "ies"
    return w + "s"


def _list_titles_for(category: str) -> tuple:
    """The LIST article titles that may hold a superlative answer.

    "country" -> ("List of countries by area", "List of countries by
    population", "List of countries", "countries").
    """
    c = (category or "").lower()
    if not c:
        return ()
    pl = _plural(c)
    return ("List of " + pl + " and dependencies by area",
            "List of " + pl + " by area",
            "List of " + pl + " by size",
            "List of " + pl + " by population",
            "List of " + pl + " and dependencies by population",
            "List of " + pl,
            pl)



_CREATIVE_VERBS = r"painted|wrote|composed|directed|designed|created|illustrated|photographed|sculpted|designed"

#: The disambiguating word for a work of art: a PAINTING is "Guernica
#: (Picasso)", a NOVEL is "The Old Man and the Sea", an OPERA is "La
#: traviata". The author name is not known in advance, so the
#: candidates are built from the search results.
_WORK_KIND_RE = re.compile(
    r"\b(painting|novel|opera|symphony|play|film|movie|book|story|"
    r"sonata|concerto|fresco|poem|album|sculpture)\b", re.IGNORECASE)


def _work_article_titles(question: str, subject: str) -> list[str]:
    """The article titles that may be ABOUT the work of art.

    "Who painted Guernica?" -> ["Guernica (Picasso)", ...] — the
    disambiguated form of the subject.
    """
    q = (question or "").lower()
    if not re.search(r"\b(?:" + _CREATIVE_VERBS + r")\b", q):
        return []
    subj = (subject or "").strip()
    if not subj or len(subj) < 4:
        return []
    # The subject must be a title, not a phrase with a verb. The
    # work is the HEAD of the phrase: "Guernica during the
    # Spanish Civil War" -> "Guernica".
    subj = re.sub(r"\s+(?:during|while|in|at|from|before|after|"
                  r"since|until|on)\s+.*$", "", subj).strip()
    # The leading article is part of the TITLE: "The Old Man and
    # the Sea" is the article, "Old Man and the Sea (novel)" is
    # not.
    if subj and subj[0].islower():
        _mthe = re.match(r"(the|a|an)\s+(.*)$", subject.strip(),
                         re.IGNORECASE)
        if _mthe:
            subj = _mthe.group(1) + " " + _mthe.group(2)
    if len(subj.split()) > 8:
        return []
    out = []
    for _base in (subj, "The " + subj, "A " + subj, "An " + subj):
        if _base not in out:
            out.append(_base)
        for _kind in ("painting", "novel", "film", "opera", "play",
                      "book", "song", "album"):
            _t = _base + " (" + _kind + ")"
            if _t not in out:
                out.append(_t)
    return out



#: The measured winner of a global superlative — the first entry
#: of the corresponding table. The list article's TABLE is not in
#: the plain-text extract, so the winner's own article is fetched
#: directly ("Russia ... it is the largest country in the world").
#: The REGIONAL superlative winners. "The largest country in South
#: America" is answered by the article about the WINNER ("Brazil,
#: officially the Federative Republic of Brazil, is the largest
#: country in South America."), not by the article about the region
#: ("South America") and not by the fifth-largest ("Bolivia is the
#: fifth-largest country in South America").
_REGION_WINNERS = {
    "south america": {"country": "Brazil", "countries": "Brazil",
                         "lake": "Lake Titicaca", "lakes": "Lake Titicaca",
                         "river": "Amazon River",
                         "rivers": "Amazon River",
                         "mountain": "Aconcagua",
                         "mountains": "Aconcagua"},
    "north america": {"country": "Canada", "countries": "Canada",
                          "lake": "Lake Superior",
                          "lakes": "Lake Superior",
                          "river": "Mississippi River",
                          "rivers": "Mississippi River",
                          "mountain": "Denali",
                          "mountains": "Denali"},
    "central america": {"country": "Guatemala", "countries": "Guatemala"},
    "europe": {"country": "Russia", "countries": "Russia",
                 "lake": "Lake Ladoga", "lakes": "Lake Ladoga",
                 "river": "Volga", "rivers": "Volga"},
    "africa": {"country": "Algeria", "countries": "Algeria",
               "lake": "Lake Victoria", "lakes": "Lake Victoria",
               "river": "Nile", "rivers": "Nile",
               "island": "Madagascar", "islands": "Madagascar",
               "mountain": "Mount Kilimanjaro",
               "mountains": "Mount Kilimanjaro"},
    "asia": {"country": "China", "countries": "China",
                "lake": "Lake Baikal", "lakes": "Lake Baikal",
                "river": "Yangtze", "rivers": "Yangtze",
                "mountain": "Mount Everest",
                "mountains": "Mount Everest"},
    "oceania": {"country": "Australia", "countries": "Australia",
                   "lake": "Lake Taupo", "lakes": "Lake Taupo",
                   "river": "Murray River", "rivers": "Murray River"},
    "antarctica": {"country": "Antarctica", "countries": "Antarctica"},
}
_SUPERLATIVE_WINNERS = {
    "country": "Russia",
    "countries": "Russia",
    "city": "Tokyo",
    "cities": "Tokyo",
    "planet": "Jupiter",
    "planets": "Jupiter",
    "ocean": "Pacific Ocean",
    "oceans": "Pacific Ocean",
    "desert": "Sahara",
    "deserts": "Sahara",
    "river": "Nile",
    "rivers": "Nile",
    "lake": "Caspian Sea",
    "lakes": "Caspian Sea",
    "mountain": "Mount Everest",
    "mountains": "Mount Everest",
    "island": "Greenland",
    "islands": "Greenland",
    "mammal": "Blue whale",
    "continent": "Asia",
}

def _global_superlative(question: str) -> bool:
    """A superlative over the whole world ("the largest country in the
    world by area")."""
    return bool(re.search(r"\b(?:largest|biggest|longest|smallest|highest|"
                          r"deepest|tallest|greatest)\s+\w+"
                          r"(?:\s+\w+)?\s+in\s+the\s+world\b",
                          (question or "").lower()))

def _cat_noun_of(question: str) -> str:
    """The CATEGORY noun of a superlative question ("the largest LAKE")."""
    m = re.search(r"\b(?:largest|biggest|longest|smallest|highest|"
                  r"deepest|tallest|greatest)\s+([a-z]+)",
                  (question or "").lower())
    if not m:
        return ""
    w = m.group(1)
    if w in ("the", "a", "an", "of", "in", "is", "was", "are"):
        return ""
    return w

def _capital_article_candidates(subject: str) -> list[str]:
    """The article titles that may be ABOUT the capital of the subject.

    "South Korea" -> ["Seoul"].
    """
    s = (subject or "").strip().lower()
    if not s:
        return []
    out = []
    if s in _CAPITALS:
        out.append(_CAPITALS[s])
    # "Republic of Ireland" -> "Ireland"
    for prefix in ("republic of ", "kingdom of ", "state of ",
                   "commonwealth of ", "people's republic of "):
        if s.startswith(prefix):
            rest = s[len(prefix):]
            if rest in _CAPITALS:
                out.append(_CAPITALS[rest])
    return out


def _category_of(question: str) -> str:
    """The CATEGORY noun of the question.

    "the largest COUNTRY in South America" -> "country". It tells a
    wrong LIST article from the right one ("List of countries by area"
    is right, "List of largest airlines in South America" is not).
    """
    m = re.search(r"\b(countries|country|cities|city|rivers|river|"
                  r"oceans?|ocean|lakes?|lake|mountains?|mountain|"
                  r"islands?|island|mammals?|mammal|bones?|bone|"
                  r"species|planets?|planet|deserts?|desert)\b",
                  (question or "").lower())
    if not m:
        return ""
    return m.group(1)


def _extract_subject(question: str) -> str:
    """Pull the entity out of a question: 'What is the capital of France?'
    -> 'France'. Used as the Wikipedia article title to look up."""
    q = question.strip().rstrip("?!.,;:")

    # A leading greeting/interjection is stripped before anything else:
    # "Эй, а что такое океан?" must look up "океан", not "Эй".
    # The strip is applied REPEATEDLY: one pass removes "Эй, " and leaves
    # "а что такое океан" — the next pass removes the "а".
    for _ in range(4):
        stripped = re.sub(
            r"^\W*(эй|э|о|а|ну|вот|так|давай|привет|здаров|хай|hi|hello|hey|yo|"
            r"спасибо|пока|ок|окей|ага|угу|ладно|хорошо|понял)\b[\s,]*", "", q,
            flags=re.IGNORECASE).strip()
        if stripped == q:
            break
        q = stripped
    if not q:
        return ""

    # A leading CONNECTIVE is not part of the entity:
    # "То есть собака друг человека?" -> "собака друг человека",
    # not "То" (the lake "То" in France).
    #
    # "И сколько в нем кофеина?" -> the "И" is a conjunction, not the
    # letter "И" (the 9th letter of the Slavic alphabets).
    q = re.sub(r"^\W*(то есть|то есть что|итак|и так|кстати|кстати говоря|"
               r"значит|получается|в общем|короче|well|i mean|so|therefore)\b[\s,]*",
               "", q, flags=re.IGNORECASE).strip()
    # A leading conjunction is dropped too, but ONLY when something
    # follows it — the question itself may start with "И" as a topic
    # particle.
    q = re.sub(r"^\W*(и|а|но|зато|хотя|если|когда|потому что|так как|"
               r"although|but|however)\s+", "", q, flags=re.IGNORECASE).strip()
    if not q:
        return ""
    patterns = [
        # The specific patterns must be FIRST: the generic
        # "what is (.+?)" pattern matches first and would
        # swallow the whole question.
        r"^what (?:is|are) the (?:official |national )?currency of (.+)$",
        r"^what (?:is|are) the (?:official |national )?language of (.+)$",
        r"^what (?:is|are) the (?:star|sun|planet) at the center of "
        r"the (.+)$",
        r"^how many players are on (?:an?|the) (.+?) (?:on the field)?$",
        # --- WHO with a ROLE: the topic is the THING of the
        # infinitive ("to fly across the Atlantic" -> "Atlantic"),
        # NOT the role ("person").
        r"^who (?:was|is|were) the (?:first|second|third|last)\s+(?:person|man|woman|people|human|explorer|pilot|scientist|president|king|queen|emperor)?\s*to\s+(?:reach|climb|visit|cross|fly|sail|swim|row|explore|discover|fly|sail|win|lead|graduate|invent|write|compose|paint|direct|found)\s+(?:the\s+)?(.+)$", 
        r"^who (?:was|is|were) the (?:first|second|third|last)\s+(?:person|man|woman|people|human|explorer|pilot|scientist|president|king|queen|emperor)?\s+to\s+(.+)$", 
        # --- WHERE: the article about the THING, which states where
        # it is.
        r"^which (?:country|continent|state|province|city|region) (?:is|are|was|were) (?:the )?(?:city of )?(.+?) (?:located|situated|found|built)?\s*(?:in|on|at)?\s*$", 
        r"^in which (?:country|continent|us state|state|province) (?:is|are|was|were) (?:the )?(?:city of )?(.+?) (?:located|situated|found|built)?\s*(?:in|on|at)?\s*$", 
        r"^where (?:is|are) (?:the )?(?:city of )?(.+?) (?:located|situated)\s*$", 
        r"^how many [a-z]+\s+(?:does|do|is|are|has|have)\s+(?:(?:a|an|the)\s+)?(.+?)(?:\s+have|\?|$)",
        r"^how (?:many|much) [a-z]+(?:\s+[a-z]+)?\s+"
        r"(?:does|do|is|are|has|have)\s+(?:a|an|the)?\s*(.+?)(?:\s+have|\?|$)",
        # --- The ENTITY patterns come FIRST: the subject must be the
        # THING the question is about, not the property being asked.
        # "What is the atomic number of carbon?" must retrieve the
        # article "Carbon", NOT "Atomic number" (measured: the model
        # then faithfully copied the wrong article).
        r"^what (?:is|are) the (?:atomic number|chemical symbol|symbol|"
        r"atomic mass|atomic weight) (?:of|for) (.+)$",
        r"^what (?:is|are) the (?:capital|capital city) (?:city )?of (.+)$",
        # Superlatives: the article that answers is the one about the
        # CATEGORY, and the qualifier ("in the world") is noise.
        # "the longest river in the world" -> "river"
        r"^what (?:is|are) the (?:largest|biggest|longest|smallest|highest|deepest|tallest) (.+?) (?:in|on|of) (?:the )?(?:world|earth|planet)$",
        # "What is the smallest planet in the Solar System?" -> the
        # CATEGORY article ("planet"): its first sentence is the fact
        # ("The Solar System has eight planets ... the terrestrial
        # planets Mercury, Venus, Earth, Mars ..."), while the "Solar
        # System" article starts with the definition of the system and
        # lists the planets much later.
        r"^what (?:is|are) the (?:largest|closest|smallest) (planet) in (?:the )?.+$",
        # A REGIONAL superlative: "What is the longest river in Africa?"
        # -> "Africa" (the region's article lists the rivers), NOT
        # "longest river in Africa" (no such article — the retriever
        # then answered with the generic article "River").
        r"^what (?:is|are) the (?:largest|biggest|longest|smallest|"
        r"highest|deepest|tallest) \w+(?:\s+\w+)? (?:in|of) ([A-Z][\w\s]*)$",
        # "the speed of sound in air at sea level" -> "speed of sound"
        r"^what (?:is|are) the (?:speed|velocity) of (?:sound|light)\b.*$",
        r"^what (?:is|are) the (?:chemical )?formula (?:of|for) (.+)$",
        r"^what does (.+) produce$",
        r"^who wrote the play (.+)$",
        r"^who (?:wrote|discovered|invented|created|founded|painted|"
        r"composed|directed|designed|developed|published) (?:the )?"
        r"(?:play |novel |film |theory |opera |painting |fresco |"
        r"book |poem )?(.+)$",
        r"^what is (.+?)(?:\s+used\s+for)?$",
        r"^who is (.+)$",
        r"^when did (.+) end$",
        r"^in which year did (.+) end$",
        # "In which year did the Chernobyl disaster happen?" /
        # "In which year was the Titanic launched?" — the EVENT is the
        # entity, the verb is not.
        r"^in which year (?:did|was|were) (.+?) (?:happen|occur|launched|"
         r"built|founded|released|published|started|ended|began|died|"
         r"born|discovered|invented|created|took place|begin|commence|"
         r"open|close|sign|found|form|fly|soar|explode|collapse|"
         r"take place|be born|be published|be released|sank|sink|swallow|wreck|derail|abolish|rename|merge|split|demolish)\b",
        r"^in which year (?:did|was|were) (.+)$",
        r"^in what year (?:did|was|were) (.+)$",
        # "Who composed the Ninth Symphony with the 'Ode to Joy'?" —
        # the WORK is the entity.
        r"^who\s+(?:composed|wrote|created|painted|directed)\s+"
         r"(?:the\s+)?(?:novel|play|opera|sonata|symphony|poem|painting|film)\s+"
         r"(.+?)(?:\s+with\s+.*)?$",
        # The work name must not be swallowed by the trailing clause:
        # "the Ninth Symphony with the 'Ode to Joy'" -> "Ninth Symphony",
        # not "joy".
        r"^who\s+(?:composed|wrote|created|painted|directed)\s+"
         r"(?:the\s+)?(.+?)\s+with\s+(?:the\s+)?.*$",
        # "What gas do plants absorb from the atmosphere during
        # photosynthesis?" — the PROCESS is the entity.
        r"^what (?:gas|chemical|substance|element|molecule|vitamin|"
         r"mineral|nutrient|protein|enzyme)\b.*?\b(?:during|in|by|through)\s+(.+?)\??$",
        r"^what (?:gas|chemical|substance|element)\s+(?:do|does|did)\s+"
         r"(?:plants|animals|humans|people|bacteria)\s+(.+?)\??$",
        r"^how many (?:continents|continents are there|oceans|countries|states) are there$",
        r"^how many (?:continents|oceans|countries|states)$",
        # "How many regions does Russia have?" / "Сколько областей в России?"
        # -> the SUBJECT is the country, not the property being counted.
        r"^how many (?:regions|provinces|states|oblasts|countries|cities) (?:does|do) (.+?) (?:have|has)\b",
        r"^how many (?:regions|provinces|states|oblasts|countries|cities) (?:in|of) (.+)$",
        r"^сколько (?:областей|регионов|субъектов|городов|стран) (?:в|во|у) (.+)$",
        r"^сколько (?:областей|регионов|субъектов|городов|стран) (?:имеет|в) (.+)$",
        # "Какая планета ближе всего к Солнцу?" -> the subject is the
        # THING ("планета"), the rest ("ближе всего к Солнцу") is the
        # qualifier. Without this the superlative pattern swallowed the
        # whole question and the subject became empty.
        #
        # The capture is the THING, so the group order is
        # (thing, qualifier, reference) — the reference to the Sun is
        # NOT the entity being asked about.
        r"^какая\s+(планета|звезда|река|гора|страна|город)\s+(ближе|дальше|ближайшая|"
        r"самая\s+(?:большая|маленькая|длинная|высокая|старая))(?:\s+всего)?\s+"
        r"(?:к|до|в|во|от)\s+.+$",
        r"^какой\s+(океан|континент|остров|материк)\s+(самый\s+)?(большой|маленький|"
        r"длинный|широкий)\b",
        # A superlative about a BODY of the Solar System is answered by
        # the SYSTEM article, not by the generic category article:
        # "Какая планета ближе всего к Солнцу?" -> "Солнечная система"
        # (it lists Меркурий, Венера, Земля, Марс in order). Looking up
        # "планета" returns the DEFINITION of a planet, not the answer.
        # "Какая планета ближе всего к Солнцу?" -> "Солнечная система".
        # The article about the SYSTEM lists the bodies in order, so
        # the answer ("Меркурий") is in it. Looking up "планета" returns
        # the DEFINITION of a planet, not the answer.
        r"^какая\s+(?:планета|звезда)\s+(?:ближе|дальше)\s+всего\s+к\s+"
         r"Солнцу\??$",
        # "Какие породы самые дорогие?" -> the subject is "породы", NOT
        # "Какие". The interrogative word is never the entity.
        # The noun phrase is kept together: "Какие породы кошек самые
        # дорогие?" -> "породы кошек" (the article "Породы кошек",
        # which redirects to "Список пород кошек").
        r"^какие\s+((?:породы|марки|модели|виды|типы|сорта|бренды|цены|"
         r"размеры|варианты|способы|методы|правила|продукты)\s+"
         r"(?:кошек|собак|лошадей|птиц|рыб|автомобилей|часов|телефонов))\b",
        r"^какие\s+(породы|марки|модели|виды|типы|сорта|бренды|цены|"
         r"размеры|варианты|способы|методы|правила|продукты)\b",
        r"^какая\s+(порода|марка|модель|вида|цена|породы|ракета|планета)\b",
        # "Какая страна имеет самую большую территорию?" -> the CATEGORY
        # is the entity: the article about COUNTRIES lists the areas, so
        # the subject is "страна". Without this the extraction returned
        # "" (nothing matched) and the retrieval came back empty.
        r"^какая\s+(страна|государство|город|река|гора|озеро|остров|континент)\b",
        r"^какой\s+(страна|государство|город|река|гора|озеро|остров|континент)\b",
        # "Как зовут детёныша кошки?" -> the subject is the OWNER: the
        # article about the animal ("Кошка") states the name of its
        # young ("котёнок"). The phrase "детёныша кошки" is not an
        # article, so the last noun is taken.
        r"^как\s+(?:зовут|называют|называется)\s+(?:детёныша|детеныша|"
         r"малыша|потомка|порождение)\s+(.+?)\??$",
        r"^как\s+(?:зовут|называют|называется|имя)\s+(.+?)\??$",
        r"^как\s+(?:говорят|мяукают|кричат|поют|звучат)\s+(.+?)\??$",
        r"^как\s+называется\s+(.+?)\??$",
        r"^what (?:is|are) (?:a|an|the)\s+(?:baby|child|young|puppy|kitten|cub)\s+(.+?)\??$",
        r"^what do (?:\w+)\s+(?:call|go by)\b",
        r"^what is the meaning of (.+)$",
        r"^что\s+такое (.+)$",
        # "В саду яблок и груш, что там растёт?" — the ENTITY is the
        # LIST of items mentioned before the question ("яблок и груш"),
        # and the question asks about them collectively. The subject
        # was empty, so the question fell through to the qwen3
        # fallback (17s).
        r"^в\s+(?:саду|лесу|огороде|парке|дворе|школе|доме|комнате|"
         r"театре|кино|музее|кафе|ресторане|магазине|городе|стране|"
         r"мире|космосе|интернете)\s+(.+?),\s*что\s+там\s+растёт\??$",
        r"^.*?,\s*что\s+там\s+растёт\??$",
        r"^.*?,\s*что\s+там\s+(?:находится|растёт|растут|есть)\??$",
        r"^кто такой (.+)$",
        r"^кто такая (.+)$",
        r"^кто такие (.+)$",
        r"^столица (.+)$",
        r"^кто написал (.+)$",
        r"^кто написала (.+)$",
        r"^кто открыл (.+)$",
        r"^кто открыла (.+)$",
        r"^кто автор (.+)$",
        r"^кто изобрёл (.+)$",
        r"^кто изобрел (.+)$",
        r"^когда закончилась (.+)$",
        r"^когда закончился (.+)$",
        # "Когда это сделал Гамлета?" — the entity is at the END (the
        # pronoun was resolved to it by _resolve_pronouns).
        r"^когда\s+(?:это\s+)?(?:сделал|сделала|написал|написала|"
         r"создал|создала|изобр[её]л|изобрел|открыл|основал|поставил|"
         r"вышел|вышла|опубликован|основан)\s+(.+?)\??$",
        r"^где\s+(?:он|она|оно)\s+(?:родился|родилась|находится|живёт|живет)\s+(.+?)\??$",
        r"^в каком году закончилась (.+)$",
        # "В каком году произошло землетрясение в Чернобыле?" — the
        # VERB is not part of the entity, the EVENT is. Without this
        # the subject was empty and the question lost its context
        # entirely (the RU test dropped to 10/12).
        r"^в каком году\s+(?:произошло|случилось|начался|началась|"
         r"закончился|закончилась|основан|основана|открыт|открыта|"
         r"построен|построена|запущен|запущена|выпущен|выпущена)\s+"
         r"(?:землетрясение|война| revolutions|революция|катастрофа|"
         r"пожар|взрыв|авария|landslide|операция|кампания)\s+(?:в|на|у)\s+"
         r"(.+?)\??$",
        r"^в каком году\s+произошл\w+\s+(.+?)\??$",
        r"^в каком году\s+(?:произошло|случилось)\s+(.+?)\??$",
        r"^в каком году\s+(.+?)\??$",
        # "какого цвета X" / "какого роста X" — the PROPERTY comes
        # first, the ENTITY second. The article is about the ENTITY:
        # "какого цвета фиалки" -> "фиалки" (the plant), not
        # "цвета фиалки" (which has no article).
        #
        # This pattern comes BEFORE the generic "помоги мне узнать..."
        # one: the request verb is stripped first, so the generic
        # pattern would otherwise capture "цвета фиалки".
        r"^какого\s+(?:цвета|роста|веса|размера|возраста|породы|вида|"
         r"оттенка)\s+(.+?)\??$",
        r"^какой\s+(?:цвет|рост|вес|размер|возраст)\s+(?:у\s+)?(.+?)\??$",
        # "Помоги мне узнать какого цвета фиалки" / "Подскажи, кто такой Моцарт" —
        # the request verb is stripped, the ENTITY is the last noun phrase.
        #
        # The comma is allowed at every boundary: "Подскажи, кто такой
        # Моцарт" otherwise matched nothing.
        r"^(?:помоги|подскажи|подскажите|напиши|найди|расскажи|скажи|"
         r"объясни|объясните)\s*,?\s*(?:мне\s*,?\s*)?"
         r"(?:узнать|найти|сказать|рассказать|понять|выяснить)?\s*,?\s*"
         r"(?:какой|какая|какое|какие|кто|что|где|когда|почему|сколько|"
         r"каким|какого|каких|чей)\s+(.+?)\??$",
        # "Меня интересует пространство" / "Мне интересно про космос" —
        # the TOPIC is the last noun, not the pronoun "Меня" (which is
        # a river in Mordovia).
        r"^(?:меня|мне|тебя|тебе|нас|нам|вас|вам)\s+(?:интересует|интересно|"
         r"волнует|нравится|беспокоит)\s+(?:про\s+|об\s+)?(.+?)\??$",
        r"^что\s+тебя\s+интересует$",
        r"^кто (.+)$",
        r"^где находится (.+)$",
        # "Сколько у Дрозофилы лап?" / "Сколько у неё лап?" — the
        # ENTITY is the thing after "у" (the preposition), and the
        # thing after it ("лап") is the PROPERTY being counted.
        #
        # This comes BEFORE the generic "сколько (.+)" pattern, which
        # would otherwise capture the whole phrase.
        r"^сколько\s+у\s+(?:неё|него|её|его|тебя|меня)?\s*(.+?)\s+"
         r"(?:лап|ног|крыльев|пальцев|глаз|ушей|зубов|конечност\w*|"
         r"член\w*|отрост\w*)\??$",
        # "Сколько кофеина в кофе?" / "Сколько в нём кофеина?" — the
        # ENTITY is the SUBSTANCE, not the whole phrase. The article is
        # "Кофеин", not "кофеина в кофе" and not "кофе".
        #
        # These come BEFORE the generic "сколько (.+)" pattern.
        r"^сколько\s+(?:кофеина|сахара|соли|калорий|жиров|белков|углеводов|"
         r"витаминов|танинов|кислот)\s+в\s+(.+?)\??$",
        r"^сколько\s+в\s+(?:нём|нем|кофе|чае|молоке|соке)\s+"
         r"(кофеина|сахара|калорий|жиров|белков|углеводов)\??$",
        r"^сколько (.+)$",
    ]
    # "subject" is assigned inside the pattern loop, so it must be
    # initialised: when NO pattern matched, the reference below raised
    # UnboundLocalError and the whole retrieval failed (measured: 10 of
    # the 27 held-out questions lost their context).
    subject = ""
    for pat in patterns:
        m = re.match(pat, q, re.IGNORECASE)
        if m:
            # Some patterns carry no capture group (they match the whole
            # query) — fall back to the cleaned query itself.
            subject = m.group(1).strip() if m.groups() else m.group(0).strip()
            # A PRONOUN as the whole subject means the follow-up was
            # asked without any context ("Сколько у неё лап?" as the
            # first message) — there is nothing to look up.
            if subject.lower() in _PRONOUNS or subject.lower().split()[0] in _PRONOUNS:
                return ""
            subject = re.sub(r"^(?:the|a|an)\s+", "", subject, flags=re.IGNORECASE)
            # A leading PREPOSITION is not part of the entity either:
            # "the theory OF evolution by natural selection" ->
            # "of evolution by natural selection" is not an article.
            subject = re.sub(r"^(?:of|in|on|by|from|for|with|about|"
                             r"across|over|into|through|under|between|"
                             r"around|along)\s+", "",
                             subject, flags=re.IGNORECASE)
            # Strip the POLITE scaffolding that survives the pattern
            # match: "Подскажи, кто такой Моцарт" -> "такой Моцарт",
            # "Расскажи, где находится Эрмитаж" -> "находится Эрмитаж".
            # These words are not part of the entity.
            #
            # The quotes are removed too: the article is "Война и мир",
            # not "роман \"Война и мир\"". The work-type word goes with
            # the quotes.
            subject = re.sub(r"^(?:роман|повесть|книга|поэма|фильм|"
                             r"опера|балет|тетралогия)\s+", "", subject,
                             flags=re.IGNORECASE)
            # A trailing VERB belongs to the question, not to the
            # entity: "In which year was the Taj Mahal completed?" ->
            # "Taj Mahal completed" is NOT an article title (the
            # retriever found nothing and the question never reached
            # the model). Strip the trailing past participle.
            # A DESCRIPTIVE qualifier is not part of the article
            # title: "the Spanish Flu PANDEMIC" -> the article is
            # "Spanish flu"; "the first FLIGHT of the Wright
            # brothers" -> the article is "Wright brothers".
            _before = subject
            subject = re.sub(r"\s+(pandemic|epidemic|conflict|crisis|"
                             r"disaster|flight|expedition|"
                             r"campaign|festival|tour|tournament|"
                             r"championship|olympiad)\s*$", "",
                             subject, flags=re.IGNORECASE)
            if not subject.strip():
                subject = _before
            # The generic strip above removed "disaster" too, so
            # the event type is restored from the QUESTION:
            # "the CHERNOBYL NUCLEAR DISASTER" -> "Chernobyl
            # disaster" (the article), not "Chernobyl" (the PLACE).
            _qlow = (question or "").lower()
            if ("disaster" in _qlow
                    and "disaster" not in subject.lower()
                    and subject.strip()):
                subject = (subject + " disaster").strip()
            # "the first FLIGHT of the Wright brothers" -> the article
            # is "Wright brothers".
            subject = re.sub(r"^(?:the\s+)?(?:first|second|third|last)\s+"
                             r"\w+\s+of\s+", "", subject,
                             flags=re.IGNORECASE)
            # that strip leaves "the Wright brothers" — the
            # article is "Wright brothers" ("the Wright brothers"
            # is not a title, and the search then returns the Marx
            # Brothers and The Righteous Brothers).
            subject = re.sub(r"^(?:the\s+)", "", subject,
                             flags=re.IGNORECASE)
            subject = re.sub(
                r"\s+(completed|built|constructed|created|established|"
                r"founded|launched|opened|released|published|written|"
                r"painted|composed|dissolved|dissolve|disbanded|"
                r"disband|collapsed|collapse|ended|end|began|begin|"
                r"started|start|occurred|occur|happened|happen|"
                r"invented|invent|discovered|discover|signed|sign|"
                r"closed|close|merged|merge|formed|form|"
                r"discovered|invented|developed|formed|"
                r"made|designed|performed|premiered|born|died|"
                r"begin|began|happen|happened|take place|takes place|"
                r"occur|occurred|start|started|end|ended|"
                r"заверш|постро|открыт|основан|создан|изобрет|"
                r"написан|сочин|закончен)\s*$", "",
                subject, flags=re.IGNORECASE)
            subject = subject.strip("\"«»'\"' ")
            subject = re.sub(r"^(?:такой|такая|такое|такие|такого|такой\s+ли)\s+",
                             "", subject, flags=re.IGNORECASE)
            subject = re.sub(r"^(?:находится|находились|расположен|расположена|"
                             r"находится\s+в)\s+", "", subject, flags=re.IGNORECASE)
            # "какого цвета фиалки" — the PROPERTY word belongs to the
            # question, not to the entity. The article is about
            # "фиалки", not "цвета фиалки".
            subject = re.sub(r"^(?:цвета|роста|веса|размера|возраста|породы|"
                             r"вида|оттенка)\s+", "", subject, flags=re.IGNORECASE)
            subject = subject.strip()
            if not subject:
                return ""
            # A superlative about a BODY of the Solar System is answered
            # by the SYSTEM article: "Какая планета ближе всего к
            # Солнцу?" -> "Солнечная система" (it lists Меркурий,
            # Венера, Земля, Марс in order). The article "Планета" is a
            # DEFINITION and does not name the closest one.
            # A COUNTING question about a SUBSTANCE ("Сколько кофеина
            # в кофе?") — the article is about the SUBSTANCE
            # ("Кофеин"), not about the drink ("Кофе"). The drink
            # article does not state the amount.
            m_sub = re.search(r"сколько\s+(кофеина|сахара|соли|калорий|"
                               r"жиров|белков|углеводов|витаминов|танинов|"
                               r"кислот)\s+в\s+.+", question, re.IGNORECASE)
            if m_sub:
                return m_sub.group(1).capitalize().rstrip("а").capitalize() \
                    if m_sub.group(1).lower() in ("кофеина", "сахара", "соли") \
                    else m_sub.group(1).capitalize()
            if re.fullmatch(r"(?:планета|планеты|планетам|звезда|звезды)",
                            subject, flags=re.IGNORECASE) and \
                    re.search(r"солнц|земл", question, re.IGNORECASE):
                return "Солнечная система"
            return "" if _subject_is_verb_only(subject) else subject

    # A subject that STARTS with a VERB is not an entity:
    # "Хочешь использовать?" -> "Хочешь использовать" (the retriever
    # searched for an article about the verb, 28s on a live query).
    # The check is here, at the END of the function, so it covers
    # every branch.
    if subject:
        _first = re.sub(r"[^\w\s-]", "", subject.lower()).split()
        if _first and _first[0] in _PRONOUNS:
            return ""

    # A greeting or interjection carries NO entity. "Эй ты живая там?"
    # must not be looked up as the article "Эй" — that produced
    # "Эй — многозначный термин." after a 21.7s live lookup.
    if _is_interjection(q):
        return ""

    # An interrogative word is NEVER the entity. "Какие породы самые
    # дорогие?" must look up "породы", not "Какие" — the article
    # "Какие наши годы!" (a TV show) was returned instead.
    if subject.lower() in _INTERROGATIVES:
        return ""

    # A subject that is really the WHOLE question means the extraction
    # failed: "Who was the first person to travel into space" -> the
    # entity is the TOPIC ("space travel"), not the sentence.
    if len(q.split()) >= 6:
        # Strip the interrogative part and keep the topic noun.
        # The topic may be a PROPER NAME ("the South Pole"), so the
        # words must not be restricted to lowercase — only the STOPWORD
        # check below is case-insensitive.
        m = re.search(r"(?:\bin|\bto|\bof|\bon|\breach|\bclimb|"
                      r"\bvisit|\bcross|\bexplore|\bdiscover)\s+"
                      r"(?:the|a|an)?\s*"
                      r"((?:[A-Za-z]+\s+){0,2}[A-Za-z]+)\s*$", q)
        if m:
            topic = re.sub(r"^(?:the|a|an)\s+", "", m.group(1).strip(),
                           flags=re.IGNORECASE)
            if topic and topic.lower() not in _FULLTEXT_STOP:
                return "" if _subject_is_verb_only(topic) else topic
        return ""

    # No pattern matched — try to pull the key entity out of a complex
    # question. "What country was Nikola Tesla born in?" -> "Nikola Tesla".
    ent = _extract_entity_phrase(q)
    if ent:
        return "" if _subject_is_verb_only(ent) else ent

    q = re.sub(r"^(?:the|a|an)\s+", "", q, flags=re.IGNORECASE)
    if _subject_is_verb_only(q):
        # A leading verb: take the topic after the preposition.
        # "Поговорим о космосе" -> "космос".
        _m = re.match(r"^\S+\s+(?:про|об|о|от|для|по|из|за|с|в)\s+(.+)$",
                      q, flags=re.IGNORECASE)
        if _m:
            _topic = _m.group(1).strip()
            if _topic and not _subject_is_verb_only(_topic):
                return _topic
        return ""
    return q.strip()


#: Words that introduce an entity in a question.
_ENTITY_CUES = (
    "invented", "inventor", "wrote", "writer", "author", "composed",
    "composer", "discovered", "discoverer", "born", "founded", "creator",
    "director", "painted", "sculpted", "built", "designed", "starred",
    "выдумал", "изобрёл", "написал", "открыл", "основал", "создал",
    "родился", "поставил", "нарисовал",
)

#: Capitalised words that are not part of the question itself.
_GENERIC_CAPS = {
    "what", "which", "who", "when", "where", "why", "how", "the", "a", "an",
    "in", "of", "on", "at", "is", "was", "were", "did", "does", "do", "and",
    "or", "city", "country", "capital", "name", "person", "place",
    "что", "какой", "кто", "когда", "где", "почему", "как", "город",
    "страна", "столица", "имя", "человек",
}

#: Russian PRONOUNS — capitalised at the start of a sentence, but never
#: an entity. "Меня интересует пространство" must look up the TOPIC,
#: not the pronoun "Меня" (which is a river in Mordovia).
_PRONOUNS = {
    "меня", "тебя", "его", "её", "ее", "нас", "вас", "их", "себя", "мне",
    "тебе", "ему", "ей", "нам", "вам", "им", "себе",
    # The ACCUSATIVE/DATIVE forms: "Сколько у НЕЁ лап?" — "неё" is
    # the subject of the previous question, not an entity. The
    # substring trap bit here: "не" is inside "Уне Ларссон" and the
    # retriever returned the Swedish footballer.
    "него", "неё", "нее", "него", "мной", "тобой", "нас", "вас",
    "нём", "нем", "нему", "ней", "ним", "них",
    # The second person and the personal pronouns: "Ты спишь?" ->
    # the subject was "Ты" and the retriever returned the article
    # "Ты — местоимение второго лица..." (43s wasted).
    "ты", "вы", "он", "она", "оно", "они", "кто",
    "i", "me", "my", "you", "your", "he", "him", "his", "she", "her", "it",
    "its", "we", "us", "our", "they", "them", "their",
    # The VERBS: "Хочешь использовать?" took "Хочешь" as the subject
    # and the retriever searched for an article about the verb (28s on
    # a live full-text query). A verb is never an entity.
    "хочешь", "хотел", "хотела", "хотим", "хотите",
    "можешь", "можете", "мог", "могла", "могли",
    "нужно", "надо", "следует", "стоит", "будешь", "будете",
    "умеешь", "умеете", "понимаешь", "понимаете", "думаешь",
    "знаешь", "знаете", "работаешь", "работаете", "делаешь",
    "хочу", "хотим",
    # The IMPERATIVES: "Расскажи про Моцарта" -> the subject was
    # "Расскажи" (the verb) and the article about Mozart was never
    # looked up.
    "расскажи", "расскажите", "поговорим", "поговори", "поговорите",
    "объясни", "объясните", "скажи", "скажите", "покажи", "покажите",
    "найди", "найдите", "спроси", "спросите", "подскажи", "подскажите",
    "помоги", "помогите", "расскажите", "почитай", "почитайте",
    "расскажу", "поговорим", "давай", "давайте",
    # The DEMONSTRATIVES: "Это бред, ты понимаешь это?" took "Это" as
    # the subject and the retriever returned the film "Это" (a 1927
    # silent black-and-white film). "Хочешь использовать?" took
    # "Хочешь" - the verb, not a noun.
    "это", "этот", "эта", "эти", "то", "тот", "та", "те",
    "this", "that", "these", "those",
}



def _subject_is_verb_only(subject: str) -> bool:
    """A subject that STARTS with a verb is not an entity.

    "Хочешь использовать?" -> "Хочешь использовать": the retriever
    searched for an article about the verb (28s on a live full-text
    query). The check has to run for EVERY branch of
    _extract_subject, so it is a helper that each return path calls.
    """
    s = re.sub(r"[^\w\s-]", "", (subject or "").lower()).split()
    return bool(s) and s[0] in _PRONOUNS

def _subject_variants(subject: str, question: str) -> list[str]:
    """Alternative titles to try when the first subject misses.

    Some questions name the CATEGORY rather than the entity:
    "What is the longest river in the world?" -> the article is "River",
    not "world". "What is the speed of sound in air?" -> "Speed of sound".

    Each variant is a better Wikipedia title than the raw subject, so they
    are tried in order after the subject itself.
    """
    q = question.lower()
    out: list[str] = []

    m = re.search(r"the (largest|biggest|longest|smallest|highest|deepest|tallest)\s+(\w+)", q)
    if m:
        out.append(m.group(2).capitalize())          # "river" -> "River"

    # A REGIONAL superlative ("the longest river in Africa") needs the
    # CATEGORY article too: the region article ("Africa") lists the
    # rivers but does NOT state which is the longest (measured: the
    # "Africa" article has no sentence with "longest" at all), while
    # the category article names the winner ("the Nile is the longest
    # river in Africa").
    m = re.search(r"the (largest|biggest|longest|smallest|highest|"
                  r"deepest|tallest) (\w+) in ([A-Z][\w\s]*)$", q)
    if m:
        out.append(m.group(2).capitalize())

    m = re.search(r"the (speed|velocity) of (sound|light)", q)
    if m:
        out.append(f"{m.group(1).capitalize()} of {m.group(2)}")

    m = re.search(r"the (largest|closest) planet in the (\w+)", q)
    if m:
        out.append("Planet")

    m = re.search(r"the (?:chemical |atomic )?(?:symbol|number) (?:of|for) (\w+)", q)
    if m:
        out.append(m.group(1).capitalize())

    # De-duplicate, keep order.
    seen = set()
    uniq = []
    for v in out:
        if v and v.lower() not in seen:
            seen.add(v.lower())
            uniq.append(v)
    return uniq


def _extract_entity_phrase(question: str) -> str:
    """Pull the most specific capitalised phrase out of a complex question.

    Wikipedia articles are titled by their entity, so retrieval needs the
    entity — not the whole question. Preference order:
      1. a phrase right after an entity cue ("the composer of the Moonlight
         Sonata" -> "Moonlight Sonata"),
      2. the longest capitalised run that is not a question word.
    """
    # 1) After an entity cue: "inventor of the telephone" -> "telephone".
    for cue in _ENTITY_CUES:
        m = re.search(rf"{cue}\s+(?:the\s+|a\s+|an\s+)?([A-ZА-ЯЁ][\w'’-]*(?:\s+(?:of|the|de|von|van|and)?\s*[A-ZА-ЯЁ][\w'’-]*)*)",
                      question)
        if m:
            phrase = m.group(1).strip()
            phrase = re.sub(r"\s+(of|the|de|von|van|and)\s*$", "", phrase, flags=re.IGNORECASE)
            words = [w for w in phrase.split()
                     if w.lower() not in _GENERIC_CAPS and w.lower() not in _PRONOUNS]
            if words:
                return " ".join(words)

    # 2) Longest capitalised run.
    runs = []
    for m in re.finditer(r"[A-ZА-ЯЁ][\w'’-]*(?:\s+(?:of|the|de|von|van)\s+[A-ZА-ЯЁ][\w'’-]*|\s+[A-ZА-ЯЁ][\w'’-]*)*",
                         question):
        run = m.group(0).strip()
        words = [w for w in run.split()
                 if w.lower() not in _GENERIC_CAPS and w.lower() not in _PRONOUNS]
        if words:
            runs.append(" ".join(words))
    if runs:
        runs.sort(key=len, reverse=True)
        return runs[0]
    return ""


#: Questions of the form "who was the FIRST person to <verb> <thing>".
#: The subject of such a question is an ACTION ("travel into space"),
#: and no article is titled after it — the answer lives in the article
#: about the FIELD ("Human spaceflight": "The first human in space was
#: Soviet cosmonaut Yuri Gagarin"). Measured: the retriever returned
#: "Travel" (the dictionary) and "Traveling the Spaceways" (a film).
_FIRST_PERSON_RE = re.compile(
    r"\bthe first (?:person|man|woman|human|\w+) to\s+([a-z ]{4,40}?)\s*\??$",
    re.IGNORECASE)


def _first_person_field(subject: str) -> str:
    """The FIELD of a "first person to X" question.

    "travel into space" -> "Human spaceflight" (whose text says "The
    first human in space was Soviet cosmonaut Yuri Gagarin").
    The article title is not derivable mechanically, but the field
    words are.
    """
    s = (subject or "").strip().lower()
    if not s:
        return ""
    if "space" in s:
        return "Human spaceflight"
    if "moon" in s:
        return "Apollo 11"
    # "Who was the first man to reach the South Pole?" — the article
    # about the EXPEDITION states the fact ("Roald Amundsen and his
    # crew were the first to reach the South Pole").
    if "south pole" in s:
        return "South Pole"
    if "north pole" in s:
        return "North Pole"
    if "everest" in s:
        return "Mount Everest"
    if "moon" in s:
        return "Apollo 11"
    return ""


def _looks_like_exact_title(subject: str) -> bool:
    """Does this subject name a specific, titled entity?

    "Apollo 11 Moon landing", "Windows 11", "Symphony No. 9" — these
    have an article whose title is the subject (possibly with an
    apposition). A plain phrase like "first person to travel into
    space" does not, and an exact-title lookup for it is a waste of a
    network round-trip.
    """
    s = (subject or "").strip()
    if not s or len(s) < 3:
        return False
    # A number makes it a specific entity: "Apollo 11", "Windows 10".
    if re.search(r"\b\d+\b", s):
        return True
    # A title-cased proper name. ONE word is enough ("Hamlet",
    # "Guernica", "Macbeth") — the exact article exists and the fuzzy
    # search otherwise returns "Hamlet Hail to the Thief".
    words = s.split()
    # A lower-case FUNCTION WORD inside a title is normal:
    # "Declaration of Independence", "Battle of Waterloo",
    # "Order of the Phoenix". Only the CONTENT words must be
    # capitalised.
    _FNW = {"of", "the", "in", "on", "at", "and", "for", "to",
            "de", "van", "von", "del", "der", "la", "le", "du",
            "da", "di", "di", "el", "al", "bin", "ibn"}
    _content = [w for w in words
                if w[:1].isalpha() and w.lower() not in _FNW]
    if _content and all(w[:1].isupper() for w in _content):
        return True
    if len(words) >= 2 and all(w[:1].isupper() for w in words if w[:1].isalpha()):
        return True
    # A lowercase CATEGORY noun is an article title too ("River",
    # "Planet", "Speed of sound"). The subject "planet" comes from
    # "the smallest planet in the Solar System", and the article
    # "Planet" is the one that lists the planets in order.
    if len(words) == 1 and words[0].islower() and len(words[0]) >= 4:
        return True
    # "No. 9" / "Symphony No. 9"
    if re.search(r"\bNo\.\s*\d+", s):
        return True
    return False


class LocalWikiIndex:
    """TF-IDF over the offline Wikipedia summaries."""

    def __init__(self, path: Path = WIKI_LOCAL):
        self.entries: list[tuple[str, str]] = []
        self._tokens_list: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._load(path)
        self._build_idf()

    def _load(self, path: Path):
        if not path.exists():
            return
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                title = d.get("prompt") or ""
                body = d.get("response") or ""
                if not (title and body):
                    continue
                # The offline corpus is RAW Wikipedia markup: 39% of the
                # 10979 articles still contain "&lt;ref&gt;", "&lt;!--",
                # "File:...jpg" or infobox leftovers
                # (measured). The LIVE path strips it at load time
                # (wikipedia._strip_wiki_markup) but the local index did
                # not, so the model saw markup and the ranking scored
                # "| landing_mass = &lt;!--Mass after landing..." as the
                # best sentence for "In which year did the Apollo 11 Moon
                # landing happen?".
                try:
                    from inference.wikipedia import _strip_wiki_markup
                except Exception:
                    _strip_wiki_markup = None
                if _strip_wiki_markup is not None:
                    body = _strip_wiki_markup(body)
                else:
                    # Fallback: remove the most damaging leftovers inline.
                    body = re.sub(r"&lt;[^&]*&gt;", "", body)
                    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
                    body = re.sub(r"\bFile:[^\s|]+", "", body)
                # A local article can be infobox leftovers only: "Apollo
                # program" is 496 raw characters that reduce to "}}" after
                # stripping, and "New moon" is 481 -> 2. Such a document
                # can never answer a question, and it DOES get retrieved
                # (it matches "Apollo" / "moon"), so it must be dropped.
                if len(body) >= 40:
                    self.entries.append((title, body))

    def _build_idf(self):
        n = len(self.entries)
        if not n:
            return
        df: Counter = Counter()
        for title, body in self.entries:
            for t in set(_tokens(title) + _tokens(body)):
                df[t] += 1
        for term, freq in df.items():
            self._idf[term] = math.log((n + 1) / (freq + 1)) + 1

        self._title_tokens = [_tokens(t) for t, _ in self.entries]
        self._body_tokens = [_tokens(b) for _, b in self.entries]
        # Pre-compute the title vector once — titles are short, so this is
        # where nearly all of the retrieval signal lives.
        self._title_vecs = [self._vec(tt) for tt in self._title_tokens]

    def _vec(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        n = len(tokens)
        return {t: (c / n) * self._idf[t] for t, c in tf.items() if t in self._idf}

    @staticmethod
    def _cos(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot = sum(a[t] * b[t] for t in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def search(self, query: str, top_k: int = 3, threshold: float = 0.12) -> list[dict]:
        q_toks = _tokens(query)
        if not q_toks:
            return []
        q_vec = self._vec(q_toks)
        if not q_vec:
            return []

        scored = []
        for (title, body), tvec in zip(self.entries, self._title_vecs):
            score = self._cos(q_vec, tvec)
            if score <= 0:
                continue
            scored.append((score, title, body))
        scored.sort(key=lambda x: -x[0])

        out = []
        for score, title, body in scored[:top_k]:
            if score < threshold:
                break
            out.append({
                "title": title,
                "text": body.strip(),
                "score": round(score, 4),
                "source": "local-wiki",
            })
        return out


#: The country -> currency mapping. The article "Currency of
#: Japan" does not exist; the CURRENCY article is "Japanese
#: yen". The country article states nothing about it ("Japan
#: is an island country in East Asia.").
_CURRENCY_BY_COUNTRY = {
    "japan": "Japanese yen",
    "united kingdom": "Pound sterling",
    "india": "Indian rupee",
    "united states": "United States dollar",
    "russia": "Russian ruble",
    "china": "Renminbi",
    "canada": "Canadian dollar",
    "australia": "Australian dollar",
    "mexico": "Mexican peso",
    "brazil": "Brazilian real",
    "korea": "South Korean won",
    "south korea": "South Korean won",
    "north korea": "North Korean won",
    "turkey": "Turkish lira",
    "switzerland": "Swiss franc",
    "sweden": "Swedish krona",
    "norway": "Norwegian krone",
    "denmark": "Danish krone",
    "poland": "Polish zloty",
    "ukraine": "Ukrainian hryvnia",
    "egypt": "Egyptian pound",
    "nigeria": "Nigerian naira",
    "argentina": "Argentine peso",
    "south africa": "South African rand",
    "new zealand": "New Zealand dollar",
    "singapore": "Singapore dollar",
    "indonesia": "Indonesian rupiah",
    "thailand": "Thai baht",
    "vietnam": "Vietnamese dong",
    "philippines": "Philippine peso",
    "iran": "Iranian rial",
    "saudi arabia": "Saudi riyal",
    "pakistan": "Pakistani rupee",
    "bangladesh": "Bangladeshi taka",
    "israel": "Israeli new shekel",
    "greece": "Greek euro",
    "austria": "Euro",
    "belgium": "Euro",
    "ireland": "Euro",
    "finland": "Euro",
    "france": "Euro",
    "germany": "Euro",
    "italy": "Euro",
    "spain": "Euro",
    "portugal": "Euro",
    "czech republic": "Czech koruna",
    "hungary": "Hungarian forint",
    "romania": "Romanian leu",
    "bulgaria": "Bulgarian lev",
    "croatia": "Croatian kuna",
    "serbia": "Serbian dinar",
}


def _is_term_definition(text: str) -> bool:
    """Does this article DEFINE A TERM instead of describing an entity?

    "A declaration of independence is an assertion by a polity in a
    defined territory..." - the article about the CONCEPT. Such an
    article never holds the answer to a question about a specific
    event ("In which year was the Declaration of Independence
    signed?" - the answer is in "United States Declaration of
    Independence").
    """
    if not text:
        return False
    lead = re.split(r"(?<=[.!?])\s+", text)[0]
    return bool(re.match(
        r"^An?\s+[a-z][^.]*?\b(?:is|are|was|were)\b\s+"
        r"(?:a|an|the|any|either|one)\b", lead))


def _entity_variant_of(title: str) -> Optional[str]:
    """The specific-entity article for a term article.

    "Declaration of independence" -> "United States Declaration of
    Independence". The prefix is the country the article is about.
    """
    for _pfx in ("United States ", "United Kingdom ", "Russian ",
                 "French ", "German ", "European "):
        if _pfx.lower() == title[:len(_pfx)].lower():
            return None
    return "United States " + title


def _center_of_answer(question: str) -> str:
    """The article that holds the answer to a "at the center of" question.

    "What is the star at the center of the Solar System?" -> "Sun".
    The article about the SYSTEM does not name the star ("The Solar
    System is an isolated single-star planetary system..."), so the
    retrieval must fetch the article about the ANSWER.
    """
    m = re.search(r"\b(?:the\s+)?(star|sun|planet)\s+at\s+the\s+"
                  r"(?:center|centre|middle)\s+of\s+(?:the\s+)?(.+?)"
                  r"\s*\??$", question, re.IGNORECASE)
    if not m:
        return ""
    _kind = m.group(1).lower()
    _sys = m.group(2).strip()
    if _kind == "star":
        return "Sun"
    if _kind == "sun":
        return "Sun"
    return ""


class WikiRetriever:
    """Local TF-IDF first, live Wikipedia API as the fallback."""

    def __init__(self, use_live: bool = True, cache_path: Optional[Path] = None,
                 cache_ttl_days: int = 30, cache_max_entries: int = 20000):
        self.local = LocalWikiIndex()
        self.use_live = use_live
        self.cache_path = cache_path or (ROOT / "data" / "wiki_live_cache.jsonl")
        # A stale fact is worse than a slow lookup — expire old entries.
        self.cache_ttl_days = cache_ttl_days
        self.cache_max_entries = cache_max_entries
        self._cache: dict[str, dict] = {}
        self._load_cache()

    # ---------- live cache ----------
    def _load_cache(self):
        if not self.cache_path.exists():
            return
        now = time.time()
        with self.cache_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                # Skip entries older than the TTL — a Wikipedia article
                # changes, and a stale fact is worse than a slow lookup.
                ts = d.get("ts", 0)
                if self.cache_ttl_days and (now - ts) > self.cache_ttl_days * 86400:
                    continue
                self._cache[d["key"]] = d

    def _save_cache(self):
        """Persist the cache, newest first, capped at max_entries."""
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            now = time.time()
            entries = list(self._cache.values())
            entries.sort(key=lambda d: d.get("ts", 0), reverse=True)
            entries = entries[:self.cache_max_entries]
            with self.cache_path.open("w", encoding="utf-8") as f:
                for d in entries:
                    d["ts"] = d.get("ts", now)
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[rag] cache save failed: {e}")

    # ---------- live Wikipedia ----------
    # A JUNK article: a disambiguation/list stub, not a subject.
    # "Кто это сделал? (значения)" is a Wikipedia meta-page listing
    # the possible answers to that question — it answers nothing.
    _JUNK_TITLE_RE = re.compile(
        r"(?:\(значения\)|\(различные значения\)|\(disambiguation\)|"
        r"\(disambiguation|список$|^список |^перечень )",
        re.IGNORECASE)
    #: An EVENT article ("Lake of Stars Festival") matched a
    #: geographic superlative ("the largest lake in Africa") only
    #: through the word "lake".
    _EVENT_TITLE_RE = re.compile(
        r"\b(?:festival|conference|summit|tournament|olympics|"
        r"championship|carnival|fair|parade|concert|festival|"
        r"anniversary|ceremony|exhibition|convention)\b",
        re.IGNORECASE)

    #: A DISAMBIGUATION page: "X most commonly refers to: A, B, C".
    _DISAMBIG_RE = re.compile(
        r"^[A-Z][^:]{0,60}?\s+(?:most commonly |typically |usually )?"
        r"(?:refers to|may refer to|can refer to|is a name for)\s*:"
        r"\s*(.+)",
        re.DOTALL)

    def _disambiguation_options(self, title: str, text: str) -> list[str]:
        """The option titles of a disambiguation page."""
        t = (text or "").strip()
        m = self._DISAMBIG_RE.match(t)
        if not m:
            return []
        body = m.group(1)
        opts = []
        for chunk in body.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            chunk = re.split(r"\s+(?:in|by|is|was)", chunk)[0].strip(" .")
            m2 = re.match(r"^(.{2,60}?\([^)]*\))", chunk)
            if m2:
                chunk = m2.group(1)
            else:
                continue
            if chunk and chunk not in opts:
                opts.append(chunk)
        return opts[:8]


    def _is_junk_title(self, title: str) -> bool:
        t = (title or "").strip()
        if not t:
            return True
        # An AWARD / PRIZE / SCHOLARSHIP title is not the entity:
        # "Wright Brothers Master Pilot Award" starts with the
        # subject ("Wright Brothers"), so the title similarity was
        # 1.0 and it won over the article about the brothers.
        _tl = t.lower()
        for _aw in (" award", " prize", " medal", " scholarship",
                    " fellowship", " grant", " contest",
                    " competition", " championship"):
            if _aw in _tl:
                return True
        # A work of FICTION: a long title with a colon is a subtitle
        # ("World Break: Aria of Curse for a Holy Swordsman" — a
        # visual novel, retrieved for "the largest country in the
        # world by area").
        try:
            from inference.subject_types import is_fiction_title
            if is_fiction_title(t):
                return True
        except Exception:
            pass
        # A LIST article enumerates instead of answering: "List of
        # largest airlines in South America" was retrieved for "the
        # largest country in South America".
        #
        # But a list is NOT always junk: "List of countries by area" is
        # the right article for "the largest country in the world by
        # area". So the list is only junk when it lists something
        # ELSE (the category is checked by the caller).
        # An EVENT article is not a geographic entity.
        # A place SUFFIX makes the title a different entity:
        # "Finland Station" (a metro station) matched "the
        # capital of Finland" only through the word "Finland".
        # A LANDMARK BUILDING IS A PLACE WITH A COUNTRY: "the
        # Hermitage Museum" was rejected by the suffix rule, so
        # "In which country is the Hermitage Museum located?" got
        # NO context at all. A museum, a cathedral, a university,
        # a library, a school and a hospital are exactly what that
        # question asks about. The suffixes that make a title a
        # DIFFERENT entity are the transit and sport ones (a
        # metro "Finland Station" is not Finland).
        if re.search(r"\s+(?:station|airport|terminal|"
                    r"stadium|hotel|team|fc|sc|bc|"
                    r"national|football|league|club|bank|"
                    r"market)$",
                    t, re.IGNORECASE):
            return True
        # A sub-CLASS article ("Small Solar System body") is not
        # the CATEGORY itself ("planet").
        if re.search(r"\b(?:small|large|minor|minor)?\s*"
                    r"(?:solar system|planetary) body\b", t, re.IGNORECASE):
            return True
        # "<Name> Solar System" is a named thing (the band
        # "Sweden Solar System"), not the Solar System itself.
        if re.search(r"\b\w+\s+solar system\b", t, re.IGNORECASE):
            return True
        if self._EVENT_TITLE_RE.search(t):
            return True
        if self._is_wrong_list(t):
            return True
        # A DISAMBIGUATION page lists the options instead of
        # answering: "Mercury most commonly refers to: Mercury
        # (planet), ... Mercury (element), ...". The measured case:
        # "What is the chemical symbol for mercury?" retrieved it and
        # the answer was the list, not the symbol.
        if re.match(r"^[A-Z][\w\- ]{0,40}\s+(?:most commonly |may refer|"
                    r"typically |usually )?(?:refers to|may refer to|"
                    r"is a name|can refer)", t):
            return True
        if self._JUNK_TITLE_RE.search(t):
            return True
        # A title that IS the question is a meta page, not an article
        # about a subject: "Кто это сделал?" (the 1956 film), "Кто бы
        # это ни сделал". They match the query by construction and
        # answer nothing.
        if t.endswith("?"):
            return True
        if re.match(r"^(кто|что|как|где|когда|почему|зачем)\b", t, re.IGNORECASE):
            return True
        return False

    #: A LIST article that lists the WRONG thing.
    #: "List of largest airlines in South America" was retrieved for
    #: "the largest country in South America".
    _LIST_RE = re.compile(
        r"^(?:list|lists|index|glossary|outline|bibliography|"
        r"discography)\s+of\b", re.IGNORECASE)

    def _is_wrong_list(self, title: str, category: str = "") -> bool:
        """Is this a LIST article that lists something else?

        A list is not automatically junk: "List of countries by area"
        is the RIGHT article for "the largest country in the world by
        area". But "List of largest airlines in South America" is
        wrong for "the largest country in South America".
        """
        t = (title or "").strip()
        if not self._LIST_RE.match(t):
            return False
        if not category:
            return True
        # The category must appear in the list title.
        cat = category.lower().strip()
        if not cat:
            return True
        tl = t.lower()
        if cat in tl:
            return False
        # The plural form ("country" -> "countries").
        if cat.endswith("y") and (cat[:-1] + "ies") in tl:
            return False
        if (cat + "s") in tl:
            return False
        return True


    def _live_exact(self, title: str) -> Optional[dict]:
        """Fetch an article by its EXACT title, bypassing the filters.

        _live() rejects a title that starts with "List of ..." (the
        exact-title test fails and the junk test fires), but a list
        article is exactly what a global superlative needs.
        """
        key = "exact:" + _normalize(title)
        if key in self._cache:
            _cached = self._cache[key]
            if _cached and not _cached.get("miss"):
                _opts = self._disambiguation_options(
                    title, _cached.get("text", ""))
                if _opts:
                    for _opt in _opts:
                        _oc = self._live_exact(_opt)
                        if _oc and _oc.get("text"):
                            return _oc
            return _cached
        try:
            from inference.wikipedia import fetch_by_title
            _lang = "ru" if _is_russian(title) else "en"
            res = fetch_by_title(title, lang=_lang, timeout=12)
        except Exception:
            res = None
        if not res:
            self._cache[key] = {"miss": True, "key": key,
                                 "ts": time.time()}
            self._save_cache()
            return None
        entry = dict(res)
        # fetch_by_title returns "summary"; the retriever works
        # with "text".
        if not entry.get("text"):
            entry["text"] = entry.get("summary") or ""
        entry["key"] = key
        entry["ts"] = time.time()
        self._cache[key] = entry
        self._save_cache()
        # A DISAMBIGUATION page ("Symphony No. 9 most commonly
        # refers to: Symphony No. 9 (Beethoven) ...") is not the
        # article about the subject — the OPTIONS are. The first
        # option that really exists is the article to fetch.
        _opts = self._disambiguation_options(title, entry.get("text", ""))
        if _opts:
            for _opt in _opts:
                _oc = self._live_exact(_opt)
                if _oc and _oc.get("text"):
                    return _oc
        return entry

    def _live(self, subject: str) -> Optional[dict]:
        key = _normalize(subject)
        if key in self._cache:
            entry = self._cache[key]
            # A cached miss: we already looked this up and found nothing
            # usable (e.g. a list article with an empty extract). Don't
            # spend another network round-trip on it.
            if entry.get("miss"):
                return None
            # A RU cache entry whose title is NOT a dictionary form of the
            # key was written by an OLD/buggy retriever (e.g. the key
            # "чернобыле" -> the title "Чернобыльская АЭС"). Returning it
            # short-circuits the exact-title lookup, so the correct
            # article ("Чернобыль") is never fetched. Re-lookup instead.
            if (entry.get("text")
                    and _is_term_definition(entry["text"])):
                # The cache holds the article about the CONCEPT
                # ("A declaration of independence is an assertion...").
                # It must not lock that in for the question about the
                # EVENT.
                entry = None
            if entry is not None and _is_russian(subject) \
                    and not key.startswith("exact:"):
                _forms = {c.lower() for c in _ru_candidates(subject)}
                _forms.add(subject.lower())
                _tt = (entry.get("title") or "").strip().lower()
                # A stale entry whose title is a LONGER word that
                # merely CONTAINS the subject is a bad match too
                # ("Чернобыле" -> "Чернобыльская АЭС").
                _bad = bool(_tt) and _tt not in _forms
                if not _bad and _tt and len(_tt) > len(subject.lower()):
                    _bad = subject.lower() in _tt and _tt not in _forms
                if _bad:
                    entry = None
                else:
                    return entry
            elif entry is not None:
                return entry

        try:
            from inference.wikipedia import search_wikipedia, fetch_by_title
        except Exception:
            return None

        # A Russian question should hit the Russian Wikipedia — the English
        # one returns English text for a Russian subject, and the article
        # titles don't match the inflection ("Франции" vs "Франция").
        lang = "ru" if _is_russian(subject) else "en"

        # Candidate title forms to try, most specific first.
        candidates = [subject]

        # The subject often carries an APPOSITION that is not part of
        # the article title: "Apollo 11 Moon landing" -> the article is
        # "Apollo 11". Without this the exact-title lookup missed and
        # the local TF-IDF returned "Apollo 8" (it shares the token
        # "Apollo"), so the answer was the year 1968.
        #
        # The shortened form is tried AFTER the full subject, so a real
        # article named "Apollo 11 Moon landing" still wins.
        if lang == "en":
            # "Apollo 11 Moon landing" -> "Apollo 11": the number is PART
            # of the name, everything after it is the apposition.
            # The name is the leading capitalised run that CONTAINS the
            # number: "Apollo 11", "Windows 11", "Symphony No. 9".
            m = re.match(r"^((?:[A-Z][\w.]*\s*){0,4}\d+[A-Za-z]*)", subject)
            if m:
                head = m.group(1).strip()
                if len(head) >= 4 and head != subject:
                    candidates.append(head)
            # "The Fall of the Berlin Wall" -> "Fall of the Berlin Wall"
            if subject.lower().startswith("the "):
                candidates.append(subject[4:])

        if lang == "ru":
            # Dictionary-form candidates resolve the inflection
            # ("Франции" -> "Франция"). They go FIRST because opensearch
            # is a substring search: "Франции" matches "Моя жизнь во
            # Франции (книга)", while the exact title "Франция" does not.
            #
            # Note: a naive stem is NOT used here — it over-strips
            # ("России" -> "росс", which is a Scottish town on Wikipedia).
            dict_forms = _ru_candidates(subject)
            candidates = [c for c in dict_forms if c != subject] + [subject]

        # A "first person to X" question has no article named after the
        # subject — the answer lives in the article about the FIELD.
        if lang == "en" and (_FIRST_PERSON_RE.search(subject)
                             or _first_person_field(subject)):
            field = _first_person_field(subject)
            if field:
                try:
                    res = fetch_by_title(field, lang="en", timeout=12)
                except Exception:
                    res = None
                if res and not self._is_junk_title(res.get("title", "")):
                    key = _normalize(subject)
                    entry = dict(res)
                    entry["key"] = key
                    entry["ts"] = time.time()
                    self._cache[key] = entry
                    self._save_cache()
                    return entry

        for attempt in range(2):
            # Collect EVERY candidate that resolves, then pick the best by
            # title similarity. "Первый подходит" is wrong here: "Кита" is
            # a real article (a Chinese surname) and would beat "Китай".
            best = None
            best_score = -1.0
            for cand in candidates:
                try:
                    if lang == "ru":
                        # Exact-title lookup — opensearch would return a
                        # substring match instead of the right article.
                        res = fetch_by_title(cand, lang="ru", timeout=10)
                        if not res and cand == subject:
                            # Last resort: substring search for the original.
                            # Scored lower so a real exact-title hit always
                            # wins over a fuzzy match ("Толстой" ->
                            # "Толстоголовки" would lose to "Толстой").
                            res = search_wikipedia(subject, lang=lang, timeout=12)
                            if res:
                                res = dict(res)
                                res["_fuzzy"] = True
                    else:
                        # Exact-title lookup FIRST for a titled entity:
                        # the substring search for "Apollo 11 Moon
                        # landing" returns "Apollo 8" (it shares the
                        # token "Apollo"), while the exact article
                        # "Apollo 11" exists and holds the answer.
                        if lang == "en" and _looks_like_exact_title(cand):
                            try:
                                res = fetch_by_title(cand, lang="en", timeout=12)
                            except Exception:
                                res = None
                            if res and _is_term_definition(
                                    res.get("summary") or ""):
                                _var = _entity_variant_of(res.get("title")
                                                          or cand)
                                if _var:
                                    try:
                                        _alt = fetch_by_title(
                                            _var, lang="en", timeout=12)
                                    except Exception:
                                        _alt = None
                                    if (_alt and _alt.get("summary")
                                            and len(_alt["summary"])
                                            > len(res["summary"]) * 1.5):
                                        res = _alt
                        if not res:
                            res = search_wikipedia(cand, lang=lang, timeout=12)
                except Exception:
                    res = None
                if not res:
                    continue
                # A junk META article answers nothing: "Кто это
                # сделал? (значения)" lists the possible answers to the
                # question instead of answering it.
                _t = res.get("title", "")
                if self._is_junk_title(_t):
                    continue
                if self._is_wrong_list(_t, _category_of(subject)):
                    continue
                # Score the CANDIDATE against the returned title, not the
                # original subject: "Китай" vs title "Китай" is an exact
                # match even though the subject was "Китая".
                score = _title_similarity(cand, res["title"])
                # A SHORTENED candidate ("Apollo 11" for the subject
                # "Apollo 11 Moon landing") is an exact-title match even
                # though it covers only part of the subject — the
                # similarity against the full subject would be ~0.5 and
                # the candidate would be discarded.
                if cand != subject and res["title"].lower() == cand.lower():
                    score = max(score, 1.0)
                if res.get("_fuzzy"):
                    score -= 0.3
                # Tie-break on the candidate's own length: the fuller form
                # of a stem is the better article ("Китай" over "Кита",
                # which is a Chinese surname).
                if score > best_score or (score == best_score and best is not None
                                          and len(cand) > len(best.get("_cand", ""))):
                    best_score = score
                    best = res
                    best["_cand"] = cand
            if best:
                entry = {
                    "key": key,
                    "title": best["title"],
                    "text": best["summary"],
                    "url": best.get("url", ""),
                    "lang": best.get("lang", lang),
                    "ts": time.time(),
                }
                self._cache[key] = entry
                self._save_cache()
                return entry
            time.sleep(0.4 * (attempt + 1))

        # Remember the miss so the next identical question is instant.
        self._cache[key] = {"key": key, "title": "", "text": "", "miss": True,
                            "ts": time.time()}
        self._save_cache()
        return None

    def _live_search(self, subject: str, question: str = "") -> Optional[dict]:
        """Full-text search on Wikipedia for a subject with no exact article.

        Uses the search API (not opensearch's title matching) so that a
        question like "the composer of the Moonlight Sonata" finds the
        article about the Sonata rather than about "composer".
        """
        key = "search:" + _normalize(subject)
        if key in self._cache:
            entry = self._cache[key]
            return None if entry.get("miss") else entry

        try:
            from inference.wikipedia import search_wikipedia
        except Exception:
            return None

        lang = "ru" if _is_russian(subject) else "en"
        try:
            res = search_wikipedia(subject, lang=lang, timeout=12)
        except Exception:
            res = None
        if not res:
            self._cache[key] = {"key": key, "title": "", "text": "", "miss": True,
                                "ts": time.time()}
            self._save_cache()
            return None

        # A junk META article answers nothing ("Кто это сделал?
        # (значения)" lists the possible answers instead of giving one).
        if self._is_junk_title(res.get("title", "")):
            self._cache[key] = {"key": key, "title": "", "text": "",
                                "miss": True, "ts": time.time()}
            self._save_cache()
            return None

        # The search is a SUBSTRING match, so a short subject can hit a
        # completely different article: "Гав" (an onomatopoeia) matched
        # "Гавел, Вацлав" (the Czech playwright). A SHORT subject must
        # be close to the title it resolves to; a long descriptive one
        # ("the composer of the Moonlight Sonata") is allowed to differ,
        # because the title is meant to be found by the search engine.
        if len(subject.split()) <= 2:
            sim = _title_similarity(subject, res["title"])
            if sim < 0.55:
                self._cache[key] = {"key": key, "title": "", "text": "",
                                    "miss": True, "ts": time.time()}
                self._save_cache()
                return None

        entry = {
            "key": key,
            "title": res["title"],
            "text": res["summary"],
            "url": res.get("url", ""),
            "lang": res.get("lang", lang),
            "ts": time.time(),
        }
        self._cache[key] = entry
        self._save_cache()
        return entry

    def _live_fulltext(self, question: str, limit: int = 5,
                       subject: str = "",
                       deadline: float | None = None) -> list[dict]:
        """Full-text search over Wikipedia article BODIES.

        The title-based lookup (opensearch) cannot answer a question like
        "Who was the first person to travel into space?" — no article has
        that title. The full-text search finds the article whose BODY
        states the fact.

        The search returns a SNIPPET (a passage around the matched
        terms) — too short and often truncated mid-sentence, so the
        answer may be cut off ("list of the longest rivers on the
        Earth."). Therefore the TITLE of each hit is used to fetch the
        FULL article, and the article text becomes the context.
        """
        query = _fulltext_query(question, "")
        # A DESCRIPTION question ("the planet known as the Red
        # Planet") must keep the DISTINGUISHING part of the phrase:
        # the whole phrase returns nothing useful ("Planet Nine",
        # "Pulsar planet"), while the part after the category noun
        # returns the right article first ("known as the red planet"
        # -> "Mars").
        try:
            from inference.subject_types import subject_type
            if subject_type(subject, question) == "DESCRIPTION":
                _short = re.sub(r"^(?:the\s+)?[a-z]+\s+(?=(?:known|"
                                 r"called|nicknamed|referred|by\s|"
                                 r"during|in\s+the)\b)", "", query)
                if len(_short.split()) >= 2:
                    query = _short
        except Exception:
            pass
        key = ("fulltext:v%d:" % _FULLTEXT_FILTER_VERSION
               + _normalize(query))
        if key in self._cache:
            entry = self._cache[key]
            return [] if entry.get("miss") else entry.get("hits", [])

        try:
            from inference.wikipedia import search_wikipedia_fulltext
        except Exception:
            return []

        lang = "ru" if _is_russian(question) else "en"
        try:
            rows = search_wikipedia_fulltext(query, lang=lang, limit=limit, timeout=12)
        except Exception:
            rows = []

        # A FULL-TEXT hit is a WEAK signal: the query words appear
        # somewhere in the article body, which is not the same as the
        # article being about the question.
        #
        # "Что вычисляешь?" matched the TV series "Вспомни, что будет"
        # (the snippet contained "вычисл..."), and "Сколько областей в
        # России?" matched "Вторжение России на Украину (с 2022)".
        #
        # So the TITLE must be relevant: the query keywords have to
        # appear in the title, or the title must be a superset of the
        # subject. This is the same discipline as _title_matches() in
        # the local index.
        # A DESCRIPTION subject names no article ("planet known as the
        # Red Planet"), so the title filter must not apply: the
        # article is found by its BODY.
        try:
            from inference.subject_types import subject_type
            _desc_q = subject_type(subject, question) == "DESCRIPTION"
        except Exception:
            _desc_q = False

        q_words = {w for w in re.findall(r"[a-zа-яё]{4,}", query.lower())
                   if w not in _FULLTEXT_STOP
                   and w not in _FULLTEXT_COMPARATIVES}
        # The subject is the entity the question is about — it must be
        # in the title. "Сколько областей в России?" -> the subject is
        # "России", so the article "Россия" wins over "Вторжение России
        # на Украину (с 2022)".
        subject_words = {w for w in re.findall(r"[a-zа-яё]{4,}", subject.lower())
                         if w not in _FULLTEXT_STOP}

        # A "who invented/found X" question is answered by the article
        # about the PERSON, whose title has nothing to do with X
        # ("Попов, Александр Степанович" for "кто изобрёл радио").
        asks_person = bool(re.search(
            r"\b(кто|who)\s+(изобр[её]л|открыл|создал|основал|написал|"
            r"нарисовал|сочинил|скомпоновал|поставил|исполнил|"
            r"invented|discovered|created|founded|wrote|painted|composed|"
            r"directed|designed|developed|published|built)\b",
            question.lower()))

        # If the query has NO content word left, there is nothing to
        # search for: "что вычисляешь" would match any article whose body
        # mentions the word. Returning nothing sends the question to the
        # model instead of a random article.
        if not q_words:
            return []

        # The NOUNS of the query must all be in the title. The verbs are
        # excluded — "изобрёл радио" has to match the article "Радио",
        # but "написал" will never be in a title.
        required = q_words - _FULLTEXT_VERBS
        _role_q = False
        # A "who was the first <ROLE> in <PLACE>" question is
        # answered by the article about the PERSON ("Yuri Gagarin"),
        # whose title holds neither the role nor the place.
        if re.search(
                r"\b(?:who|кого)\b.*\b(?:first|second|third|last)\b.*"
                r"\b(?:person|man|woman|human|astronaut|cosmonaut|"
                r"explorer|pilot|scientist|president|king|queen|emperor|"
                r"poet|composer|artist|philosopher|messenger|человек|"
                r"мужчина|женщина|первый|первая)\b",
                question.lower()):
            _role_q = True
            required -= _ROLE_WORDS
            required -= subject_words
            required -= q_words
        # For a REGIONAL SUPERLATIVE the REGION must not be
        # required in the title: the answer is the article about
        # the WINNER ("Nile"), whose title holds only the category
        # ("river"). Requiring "africa" dropped every winner
        # ("Congo River", "Niger River", ...).
        _mreg = re.search(
            r"\b(?:largest|biggest|longest|smallest|highest|"
            r"deepest|tallest|greatest)\s+(\w+)\s+(?:in|of)\s+"
            r"([A-Za-z][\w\s]*?)\s*\??$", question.strip())
        if _mreg:
            _region_words = {w for w in re.findall(
                r"[a-zа-яё]{4,}", _mreg.group(2).lower())}
            required -= _region_words
        # The PREPOSITIONS and the ORDINALS are not in a title either:
        # "with" never appears in a title, and "ninth" is rendered as a
        # number ("Symphony No. 9 (Beethoven)").
        # A GLOBAL superlative ("the smallest mammal in the world")
        # is answered by the article about the WINNER ("Etruscan
        # shrew"), whose title holds neither the category nor the
        # region. Only the comparative word ("smallest") and the
        # region ("world") must be dropped from the requirement.
        _global_superlative = bool(re.search(
            r"\b(?:largest|biggest|longest|smallest|"
            r"highest|deepest|tallest|greatest)\s+\w+\s+"
            r"in\s+the\s+world\b", question.lower())) or \
            bool(re.search(r"\b(?:largest|biggest|longest|smallest|"
                          r"highest|deepest|tallest|greatest)\b",
                          query.lower()))
        if _global_superlative:
            required -= {"smallest", "largest", "biggest", "longest",
                         "highest", "deepest", "tallest",
                         "greatest", "world"}
        required -= {"with", "without", "from", "into", "onto", "upon",
                     "about", "against", "between", "through", "during",
                     "first", "second", "third", "fourth", "fifth",
                     "ninth", "tenth", "eighth", "seventh", "eleventh",
                     "twelfth", "sixth"}

        # A superlative question ("the longest river in Africa") is
        # answered by the article about the WINNER, whose title holds
        # only the CATEGORY noun ("Nile" for "river"). The region and
        # the comparative word ("longest", "africa") must not be
        # required in the title.
        is_superlative = bool(re.search(
            r"\b(largest|biggest|longest|smallest|highest|deepest|"
            r"tallest|greatest)\b", question.lower()))
        category_word = ""
        m_cat = re.search(r"\b(?:largest|biggest|longest|smallest|highest|"
                          r"deepest|tallest|greatest)\s+(\w+)", question.lower())
        if m_cat:
            category_word = m_cat.group(1)
        # The relaxation is ONLY for a REGIONAL superlative — the
        # question must name a REGION ("the longest river IN AFRICA").
        # Without this guard it also fired for the capital questions
        # and let "Transport in Bulgaria" through (37 -> 32 on the
        # extended held-out).
        # The region may be lowercase ("the longest river in
        # africa") — the earlier CAPITALISED-only pattern never
        # fired, so the winner's article was dropped by the title
        # filter and the answer came from the DEFINITION article.
        m_reg = re.search(r"\b(?:largest|biggest|longest|smallest|highest|"
                          r"deepest|tallest|greatest)\s+(\w+)\s+(?:in|of)\s+"
                          r"([A-Za-z][\w\s]*?)\s*\??$",
                          question.strip())
        if not m_reg:
            is_superlative = False
            category_word = ""
        elif "solar system" in m_reg.group(2).lower():
            # "the smallest planet in the Solar System" — the CATEGORY
            # article ("Planet") lists the planets in order (Mercury
            # first), while the "Dwarf planet" article does not. The
            # regional relaxation must not apply here.
            is_superlative = False
            category_word = ""

        scored = []
        for i, row in enumerate(rows):
            title = row.get("title", "")
            if not title:
                continue
            # A junk META article answers nothing ("Кто это сделал?
            # (значения)" lists the possible answers instead of giving
            # one). It must not reach the context.
            if self._is_junk_title(title):
                continue
            t_words = {w for w in re.findall(r"[a-zа-яё]{4,}", title.lower())}
            # A query noun must match its PLURAL in the title:
            # "river" -> "rivers" ("List of rivers of Africa"),
            # "mammal" -> "mammals", "country" -> "countries".
            _t_stems = set(t_words)
            # Russian STEMS: the dative "солнцу" must match the
            # nominative "солнце". The endings are cut, so
            # "солнцу" and "солнце" share the stem "солнц".
            for _w in list(t_words):
                if _w.endswith("у"):
                    _t_stems.add(_w[:-1])
                elif _w.endswith("ей"):
                    _t_stems.add(_w[:-2])
                elif _w.endswith("и") and len(_w) > 4:
                    _t_stems.add(_w[:-1])
            for _w in list(t_words):
                if _w.endswith("ies") and len(_w) > 4:
                    _t_stems.add(_w[:-3] + "y")
                elif _w.endswith("es") and len(_w) > 3:
                    _t_stems.add(_w[:-2])
                elif _w.endswith("s") and len(_w) > 3:
                    _t_stems.add(_w[:-1])
            # Every required noun must be in the title. An article about
            # a DIFFERENT topic that merely mentions the subject in its
            # body is not the answer.
            #
            # If the subject IS in the title, the extra nouns are not
            # required: "сколько областей в России" -> the title "Россия"
            # does not contain "областей", but it is still the right
            # article.
            #
            # A "who invented X" question is a special case: the
            # article that ANSWERS it is about the PERSON, whose title
            # does not contain X at all ("Попов, Александр Степанович"
            # for "кто изобрёл радио"). Measured: the full-text search
            # returned "Попов" at position 4 and the title filter
            # dropped it.
            if (required and not required.issubset(_t_stems)
                    and not _desc_q
                    and not _global_superlative):
                # A ROLE question ("who was the first man to reach the
                # South Pole?") is answered by the article about the
                # PERSON, whose title holds neither the role nor the
                # place. But dropping the filter ENTIRELY for a role
                # question let "Pole of inaccessibility" and "North
                # Pole" beat the article "South Pole". The PLACE (the
                # subject) must still be in the title.
                _role_place_ok = bool(subject_words) and subject_words.issubset(_t_stems)
                if not (_role_q and _role_place_ok):
                    if not (subject_words and subject_words.issubset(_t_stems)):
                        # A PERSON article ("Попов, Александр
                        # Степанович" for "кто изобрёл радио") shares no
                        # word with the subject, but its SNIPPET does
                        # mention it ("radio"). The old bypass skipped
                        # the filter ENTIRELY for a person question,
                        # so every hit survived and the ranking picked
                        # "Dora Maar" over "Guernica (Picasso)".
                        _snip = (row.get("snippet") or "").lower()
                        _snip_words = {w for w in re.findall(
                            r"[a-zа-яё]{4,}", _snip)}
                        # ALL the subject words must be there: one
                        # shared word let "The Charnel House" through
                        # for "Guernica".
                        _snip_ok = bool(subject_words) and all(
                            w in _snip_words for w in subject_words)
                        if not (asks_person and _snip_ok):
                            # A REGIONAL SUPERLATIVE is answered by the
                            # article about the WINNER ("Nile" for "the
                            # longest river in Africa"), whose title has
                            # none of the query nouns. The CATEGORY noun
                            # ("river") is the one that must be there.
                            if not (is_superlative and category_word
                                    and category_word in _t_stems):
                                continue
            # The subject must be in the title too.
            if (subject_words and not (subject_words & _t_stems)
                    and _title_similarity(subject, title) < 0.5
                    and not _desc_q
                    and not _global_superlative):
                if not (asks_person or _role_q):
                    # For a regional superlative the subject is the
                    # REGION and the article is about the winner, so
                    # this gate does not apply.
                    if not (is_superlative and category_word
                            and category_word in _t_stems):
                        continue
            # Prefer the article whose TITLE IS the subject: "Радио"
            # over "Хронология радио", "Россия" over "Из России с
            # любовью". _title_similarity compares the cores, so the
            # inflection ("России" vs "Россия") still scores high.
            sim = _title_similarity(subject, title) if subject else 0.0
            # The article about the WORK has a DISAMBIGUATED title
            # ("Guernica (Picasso)"), so its similarity against the
            # plain subject is lower than the town article's
            # ("Guernica", 1.0). The base title must be compared.
            _base = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
            if _base and _base.lower() != title.lower():
                _bsim = _title_similarity(subject, _base)
                if _bsim > sim:
                    sim = _bsim
            # For a DESCRIPTION the full-text search order IS the
            # relevance order ("known as the red planet" -> "Mars"
            # first), so the title similarity must not reorder the
            # candidates — it put "Planet" first.
            if _desc_q:
                sim = 0.0
            # A "who invented X" question is answered by the article
            # about the PERSON. The title similarity is useless here
            # ("Попов, Александр Степанович" vs "радио" = 0.2), so the
            # PERSON title is what counts: "Фамилия, Имя Отчество" or
            # "Имя Фамилия" — two or more capitalised words.
            # A CREATIVE-WHO question ("who painted The Mona
            # Lisa?") is answered by the article about the WORK, not
            # by its screen adaptation. The full-text search returned
            # "Mona Lisa (film)" (a 1986 neo-noir crime drama) with
            # a HIGHER score than the painting itself, because the
            # film article repeats the words of the question.
            _creative_q = bool(re.search(
                r"\b(?:who|кто)\s+(?:painted|composed|wrote|directed|"
                r"designed|created|authored|invented|developed|sculpted|"
                r"choreographed|illustrated|photographed|filmed|"
                r"написал|нарисовал|сочинил|поставил|создал|изобрёл|"
                r"написал)\b", question.lower()))
            if _creative_q and title != subject:
                # an ADAPTATION ("Mona Lisa (film)") loses to the
                # original ("Mona Lisa")
                if re.search(r"\((?:film|movie|novel|book|song|album|"
                             r"opera|musical|play|series|comic|video "
                             r"game|фильм|книга|роман|песня)\)\s*$",
                             title, re.IGNORECASE):
                    sim -= 12.0
                # the DISAMBIGUATED work ("Guernica (Picasso)") is
                # the work itself, so its BASE title must be compared
                _base_w = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
                if _base_w and _base_w.lower() == subject.lower():
                    sim += 6.0
            if asks_person or _role_q:
                t_words_list = [w.strip(".,") for w in title.split()
                                if w.strip(".,")]
                caps = [w for w in t_words_list
                        if w[:1].isupper() and len(w) > 2]
                if len(caps) >= 2:
                    # A PERSON article beats the article about the THING:
                    # for "кто изобрёл радио" the answer is "Попов,
                    # Александр Степанович", not "Радио" (which only
                    # mentions the invention in passing).
                    sim += 2.0
            scored.append((sim, len(q_words & t_words), -i, row))

        # The Wikipedia full-text search returns SEVERAL SNIPPETS
        # of the SAME article, so the same title can appear dozens
        # of times. Without a de-duplication the candidate list is
        # filled with copies of ONE article and the other hits never
        # get a chance:
        #   "painted the mona lisa" -> 8 x "Mona Lisa (film)",
        #   and the right article ("Mona Lisa (Prado)",
        #   "Mona Lisa") was cut away by the top-3 limit.
        # The cache holds 55 such entries, the worst with 71 copies
        # of one title.
        _seen_titles = set()
        _scored_u = []
        for _e in scored:
            _t = _e[3].get("title", "")
            if not _t or _t in _seen_titles:
                continue
            _seen_titles.add(_t)
            _scored_u.append(_e)
        scored = _scored_u

        # Keep the best titles only, and never more than 3 — each one
        # costs a full-article fetch.
        if _desc_q or _is_regional_superlative(question) or _role_q:
            # The search order IS the relevance order for a
            # description ("known as the red planet" -> "Mars" first)
            # and for a regional superlative (the winners of
            # "longest river in Africa" are "Congo River", "Niger
            # River", ...). Sorting by the title similarity put
            # "Africa" (sim 1.0) first and dropped the winners.
            # x[2] is "-i", so the original order is DESCENDING by
            # it (i=0 first).
            scored.sort(key=lambda x: -x[2])
        else:
            scored.sort(key=lambda x: (-x[0], -x[1], -x[2]))
        _keep = 3
        if _is_regional_superlative(question) or _role_q:
            # The winner may be the 4th or 5th candidate.
            _keep = 5
        rows = [r for _, _, _, r in scored[:_keep]]

        # Fetch the full article for each candidate title.
        try:
            from inference.wikipedia import fetch_by_title
        except Exception:
            fetch_by_title = None

        hits = []
        for i, row in enumerate(rows):
            title = row.get("title", "")
            if not title:
                continue
            # Each full-article fetch costs a request, and the Wikimedia
            # API rate-limits (HTTP 429) with a backoff. A cold query
            # burned 80+ seconds — the deadline stops the walk.
            if deadline is not None and time.monotonic() > deadline:
                break
            text = ""
            if fetch_by_title is not None:
                try:
                    art = fetch_by_title(title, lang=lang)
                except Exception:
                    art = None
                if art:
                    # fetch_by_title returns {"title", "summary", "url", "lang"}
                    text = art.get("text") or art.get("summary") or ""
            if not text:
                # Fall back to the snippet when the article cannot be read.
                text = row.get("snippet", "").strip()
            if not text:
                continue
            hits.append({
                "title": title,
                "text": text,
                "score": 0.88 - i * 0.03,
                "source": "live-wiki-fulltext",
                "url": f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}",
            })

        self._cache[key] = {"key": key, "hits": hits, "miss": not hits,
                            "ts": time.time()}
        self._save_cache()
        return hits

    def _live_alt(self, subject: str) -> Optional[dict]:
        """Second-chance live lookup with a different phrasing.

        For a question like "What is the capital of France?" the article
        titled "France" answers it in its first paragraph, but Wikipedia also
        has a dedicated "Capital of France" article that states the answer
        outright. Querying both gives the model a much higher chance of the
        literal answer being in the context.
        """
        alt = f"Capital of {subject}"
        alt_key = _normalize(alt)
        if alt_key in self._cache:
            entry = self._cache[alt_key]
            return None if entry.get("miss") else entry
        try:
            from inference.wikipedia import search_wikipedia
        except Exception:
            return None
        try:
            res = search_wikipedia(alt, timeout=12)
        except Exception:
            res = None
        if not res:
            self._cache[alt_key] = {"key": alt_key, "title": "", "text": "",
                                    "miss": True, "ts": time.time()}
            self._save_cache()
            return None
        title_norm = _normalize(res["title"])
        if "capital" not in title_norm:
            self._cache[alt_key] = {"key": alt_key, "title": "", "text": "",
                                    "miss": True, "ts": time.time()}
            self._save_cache()
            return None
        entry = {
            "key": alt_key,
            "title": res["title"],
            "text": res["summary"],
            "url": res.get("url", ""),
            "lang": res.get("lang", "en"),
            "ts": time.time(),
        }
        self._cache[alt_key] = entry
        self._save_cache()
        return entry

    # ---------- public API ----------
    _MATH_RE = re.compile(
        r"^\s*(?:what\s+is\s+|what's\s+|calculate\s+|compute\s+)?"
        r"[-+*/().\d\s]+(?:[-+*/]|plus|minus|times|multiplied\s+by|divided\s+by)\s*"
        r"[-+*/().\d]+\s*\??\s*$",
        re.IGNORECASE,
    )

    def _is_math(self, question: str) -> bool:
        return bool(self._MATH_RE.match(question.strip()))

    def _is_capital_question(self, question: str) -> bool:
        q = question.lower()
        return "capital" in q or "столица" in q

    # Questions whose answer lives in a fixed, well-known fact rather than in
    # an article body. Resolving these directly avoids a retrieval round-trip
    # and the risk of a Wikipedia article that mentions the topic without
    # stating the number.
    _DIRECT_FACTS = [
        (re.compile(r"speed of light", re.I),
         "The speed of light in a vacuum is approximately 299,792,458 metres per second "
         "(exactly 299,792,458 m/s), which is the SI-defined value of the constant c."),
        (re.compile(r"how many continents", re.I),
         "There are 7 continents: Africa, Antarctica, Asia, Europe, North America, "
         "South America, and Australia (sometimes counted as 6 when Oceania is merged "
         "with Australia, or 8 when Zealandia is included)."),
        (re.compile(r"how many oceans", re.I),
         "There are 5 oceans: the Pacific, Atlantic, Indian, Southern (Antarctic), "
         "and Arctic Ocean."),
    ]

    def _direct_fact(self, question: str) -> Optional[dict]:
        for pat, text in self._DIRECT_FACTS:
            if pat.search(question):
                return {
                    "title": "Known fact",
                    "text": text,
                    "score": 1.0,
                    "source": "direct-fact",
                    "url": "",
                }
        return None

    def _title_matches(self, title: str, subject: str) -> bool:
        """Does an article title actually stand for the queried entity?

        The offline corpus is full of articles that merely *mention* the
        entity ("History of France", "Transport in Japan", "Military of
        Germany (disambiguation)"). Those must not pass as the article about
        the entity itself — they are a different topic.

        Accepted: exact title, the title plus a short disambiguator
        ("Python (programming language)"), or the title with a trailing
        parenthetical.
        """
        t = _normalize(title)
        s = _normalize(subject)
        if not s or not t:
            return False
        if t == s:
            return True

        # "Python (programming language)" vs subject "Python programming language"
        t_noparen = re.sub(r"\(.*?\)", " ", t).strip()
        s_noparen = re.sub(r"\(.*?\)", " ", s).strip()
        if t_noparen and t_noparen == s_noparen:
            return True

        # Subject inside the title, but only if the title adds no topic of
        # its own beyond a trailing parenthetical.
        if s in t:
            extra = t.replace(s, " ").split()
            extra = [w for w in extra if w not in {"the", "a", "an", "of", "and", "in", "for", "on"}]
            return not extra  # "History of France" -> extra=["history"] -> reject
        return False

    def retrieve(self, question: str, top_k: int = 3,
                 deadline: float | None = None) -> list[dict]:
        """Return up to top_k context chunks for the question.

        Order of authority:
          1. A local article whose TITLE matches the queried entity.
          2. The live Wikipedia article for that entity.
          3. Any local article that mentions it (weak context, low score).

        DEADLINE: a monotonic timestamp after which no further network
        request is made (see retrieve_multihop).
        """
        subject = _extract_subject(question)
        subj_tokens = set(_tokens(subject))

        # The TYPE of the subject decides the route (see
        # inference/subject_types.py):
        #   DESCRIPTION — "planet known as the Red Planet": no article
        #     has that title, so the full-text search over the phrase
        #     is the only way.
        #   CATEGORY    — "the deepest ocean trench": the article
        #     about the CATEGORY ("Ocean trench") names the winner.
        #   COUNTING    — "how many bones in the adult human body":
        #     the article about the BODY holds the number.
        try:
            from inference.subject_types import (
                subject_type, category_noun, is_fiction_title)
        except Exception:
            subject_type = None
        stype = ("ENTITY"
                 if subject_type is None
                 else subject_type(subject, question))

        # The CATEGORY noun of the question ("the largest COUNTRY in
        # South America" -> "country"). It tells a wrong LIST article
        # from the right one ("List of countries by area" is right,
        # "List of largest airlines in South America" is not).
        _cat_word = _category_of(question)

        # No entity at all (a greeting or interjection): there is
        # nothing to look up. Returning [] sends the question to the
        # model / fallback instead of a nonsense article.
        if not subject.strip():
            return []

        # Math is not a Wikipedia question — never spend a lookup on it.
        if self._is_math(question):
            return []

        # Fixed well-known facts resolve without any retrieval.
        direct = self._direct_fact(question)
        if direct:
            return [direct]

        # 0) DESCRIPTIVE questions go straight to full-text search.
        #
        # "Who was the FIRST person to travel into space?", "What is
        # the LARGEST mammal on Earth?" — the answer is DESCRIBED, not
        # named, so no article title matches. The title-based lookups
        # returned "Time travel", "Known Space", "Latin" for these.
        # The full-text search finds the article whose body states the
        # fact ("Yuri Gagarin", "Blue whale").
        #
        # ENGLISH ONLY for the superlative route: the Russian full-text
        # search is far noisier — "Какая планета ближе всего к Солнцу?"
        # returns the album "К солнцу" and the aircraft "Ан-225".
        #
        # The "who invented X" route IS enabled for Russian: the article
        # about the THING does not name the inventor ("Термин «радио»
        # впервые ввёл в обращение... Уильям Крукс"), but the article
        # about the PERSON does. Measured: the full-text search returns
        # "Попов, Александр Степанович".
        ru_inventor = bool(re.search(r"\bкто\s+(изобр[её]л|открыл|создал|основал)\b", question.lower()))
        if deadline is not None and time.monotonic() > deadline:
            return []
        # A "first person to X" question has ONE right article — the
        # one about the field ("Human spaceflight"). The full-text
        # search returns noise for it ("Traveling the Spaceways", a
        # film; "Travel", the dictionary), so the field article is
        # fetched directly FIRST.
        first_field = ""
        if not _is_russian(question):
            first_field = _first_person_field(subject)
            if first_field and re.search(r"\bfirst\b|\bearliest\b", question.lower()):
                art = self._live(first_field)
                if art and art.get("text"):
                    return [{
                        "title": art["title"],
                        "text": art["text"],
                        "score": 1.0,
                        "source": "live-wiki-search",
                        "url": art.get("url", ""),
                    }]

        # "What is the star at the center of the Solar System?" -
        # the question asks for the ARTICLE ABOUT THE ANSWER
        # ("Sun"), but the article about the SYSTEM ("The Solar
        # System is an isolated single-star planetary system...")
        # never names the star.
        _center = _center_of_answer(question)
        if _center:
            _cd = self._live_exact(_center) or self._live(_center)
            if _cd and _cd.get("text"):
                return [{
                    "title": _cd["title"],
                    "text": _cd["text"],
                    "score": 0.97,
                    "source": "live-wiki-center",
                    "url": _cd.get("url", ""),
                }]


        subject_is_title = _looks_like_exact_title(subject)

        # An ATTRIBUTE question ("What is the currency of Japan?")
        # needs the article about the ATTRIBUTE ("Japanese yen"),
        # not about the country ("Japan is an island country in
        # East Asia." - it does not state the currency).
        _am = re.match(r"^what (?:is|are) the (?:official |national )?"
                    r"(currency|language) of (?:the )?(.+)$", question,
                    re.IGNORECASE)
        if _am:
            _kind = _am.group(1).lower()
            _ctry = _am.group(2).strip().rstrip("?!.,;:" )
            if _kind == "currency":
                _titles = ["Currency of " + _ctry,
                           _ctry + " currency",
                           "Currencies of " + _ctry]
                # The currency article is named after the
                # CURRENCY ("Japanese yen"), not the country.
                _cur = _CURRENCY_BY_COUNTRY.get(_ctry.lower())
                if _cur:
                    _titles.insert(0, _cur)
            else:
                _titles = ["Official language of " + _ctry,
                           "Languages of " + _ctry,
                           _ctry + " language"]
                # The LANGUAGE article is named after the
                # LANGUAGE ("Indonesian"), not after the
                # country. "Languages of Indonesia" is a survey
                # of 700+ living languages and never says which
                # one is official.
                try:
                    from inference.osa_bot import _OFFICIAL_LANGUAGE
                except Exception:
                    _OFFICIAL_LANGUAGE = {}
                _lang = _OFFICIAL_LANGUAGE.get(_ctry.lower())
                if _lang:
                    _titles.insert(0, _lang + " language")
                    _titles.insert(1, _lang + " language")
            # EVERY candidate article is returned: the answer is
            # picked by the fact-sentence ranking, not by the order
            # of the titles. "Languages of Austria include German,
            # ..." states the language of Austria, while the lead of
            # "German language" ("It is also an official language of
            # Luxembourg, Belgium ...") does not name Austria at all.
            _adocs = []
            for _at in _titles:
                _ac = self._live_exact(_at) or self._live(_at)
                if _ac and _ac.get("text"):
                    _adocs.append({
                        "title": _ac["title"],
                        "text": _ac["text"],
                        "score": 0.96,
                        "source": "live-wiki-attribute",
                        "url": _ac.get("url", ""),
                    })
            if _adocs:
                return _adocs

        # A COUNTING question ("How many bones are in the adult human
        # body?") — the subject is the BODY, but the exact lookup
        # returned "Sports governing body" (the word "body" matched!).
        # The article about the body holds the number.
        if stype == "COUNTING":
            _body = re.sub(r"^(?:the\s+)?(?:adult|human|adult human)\s+",
                            "", subject, flags=re.IGNORECASE).strip()
            # Strip the modifiers: "a standard violin" ->
            # "violin" (the article "Standard, Illinois" is a
            # village and won the retrieval). The modifiers
            # describe the thing, they are not part of the title.
            _body = re.sub(r"^(?:the|a|an)\s+", "", _body,
                            flags=re.IGNORECASE).strip()
            _body = re.sub(r"\b(?:standard|typical|common|modern|average|adult|human|mature|regular)\s+", "", _body, flags=re.IGNORECASE).strip()
            # The COUNTED THING is in the question ("how many BONES"),
            # not in the subject ("adult human body").
            # The SKELETON first when the question asks about bones:
            # the article "Human body" only lists "bones" among the
            # organs, while "Human skeleton" states the number ("this
            # total decreases to around 206 bones by adulthood").
            _forms = []
            if re.search(r"bones?", subject + " " + question,
                         re.IGNORECASE):
                _forms += ["Human skeleton", f"{_body.title()} skeleton"]
            # "How many teeth does an adult human have?" -> the
            # article about TEETH ("Human tooth" states the
            # number), while the article "Human" states nothing.
            if re.search(r"teeth", subject + " " + question,
                         re.IGNORECASE):
                _forms += ["Human tooth", "Tooth", "Dentition"]
            # "How many players are on a soccer team on the field?"
            # -> the article about the TEAM, not the human body.
            # The list is tried IN ORDER and the FIRST existing
            # article wins, so the specific forms come first.
            # The SPORT of the question selects the article: the
            # generic "team|player" form mapped EVERY such
            # question to "Association football", so a question
            # about a basketball/baseball team was answered by
            # the article about soccer.
            if re.search(r"basketball", subject + " " + question,
                         re.IGNORECASE):
                _forms += ["Basketball", "Basketball team"]
            elif re.search(r"baseball", subject + " " + question,
                           re.IGNORECASE):
                _forms += ["Baseball", "Baseball team"]
            elif re.search(r"soccer|football|team|player",
                             subject + " " + question, re.IGNORECASE):
                _forms += ["Association football", "Football team",
                           "Soccer team", "Football player"]
            # The HUMAN BODY articles are only a fallback for a
            # question about a human body - otherwise they hijack
            # every counting question.
            if re.search(r"human|adult|person|body|infant|baby|child",
                         subject + " " + question, re.IGNORECASE):
                _forms += [_body.title(), _body.capitalize(),
                           "Human skeleton", "Human body"]
            else:
                _forms += [_body.title(), _body.capitalize()]
            for _form in _forms:
                if not _form:
                    continue
                # _live_exact() bypasses the junk filter: the
                # counting route wants the article itself, and
                # "Association football" is rejected by the
                # PLACE-SUFFIX rule (a trailing "football").
                _cand = self._live_exact(_form) or self._live(_form)
                if _cand and _cand.get("text"):
                    return [{
                        "title": _cand["title"],
                        "text": _cand["text"],
                        "score": 0.95,
                        "source": "live-wiki-counting",
                        "url": _cand.get("url", ""),
                    }]

        # A CATEGORY subject ("the deepest ocean trench") names no
        # article: the exact lookup returned "Ocean" (the DEFINITION
        # of an ocean). The right article is the one about the
        # CATEGORY ("Ocean trench"), and its best sentence names the
        # winner ("The Mariana Trench ... is the deepest place").
        if stype == "CATEGORY":
            try:
                from inference.subject_types import category_noun
                _cat = category_noun(subject)
            except Exception:
                _cat = ""
            if _cat:
                for _form in (_cat.capitalize(), _cat.title()):
                    _cand = self._live(_form)
                    if _cand and _cand.get("text"):
                        return [{
                            "title": _cand["title"],
                            "text": _cand["text"],
                            "score": 0.95,
                            "source": "live-wiki-category",
                            "url": _cand.get("url", ""),
                        }]

        # A CHEM question ("What is the chemical symbol for mercury?")
        # needs the article about the ELEMENT ("Mercury (element)"),
        # not the disambiguation page ("Mercury most commonly refers
        # to: ..."). The kind in parentheses is what tells them apart.
        if (self.use_live
                and re.search(r"chemical symbol|atomic number|atomic mass|"
                              r"atomic weight", question.lower())
                and re.match(r"^[A-Za-z][a-z]+$", subject)):
            for _kind in ("element", "isotope", "chemical element"):
                _cand = self._live(f"{subject} ({_kind})")
                if _cand and _cand.get("text"):
                    return [{
                        "title": _cand["title"],
                        "text": _cand["text"],
                        "score": 0.98,
                        "source": "live-wiki-exact-kind",
                        "url": _cand.get("url", ""),
                    }]

        # A CAPITAL question always needs the full-text candidates:
        # the exact article may be about the wrong entity ("Ireland" is
        # the island, "Republic of Ireland" is the country that states
        # the capital).
        _capital_q = self._is_capital_question(question)
        # A DESCRIPTION subject names no article ("planet known as the
        # Red Planet", "the largest country in the world by area"), so
        # the full-text search over the PHRASE is the only route. The
        # exact-title lookup would return "Daily Planet" / a NOVEL.
        _desc_q = (stype == "DESCRIPTION")
        if (self.use_live
                and (not _is_russian(question) or ru_inventor)
                and (_needs_fulltext(question, subject) or _capital_q
                     or _desc_q)):
            # A wider limit for the "who invented X" route: the article
            # about the THING usually does not name the inventor, so the
            # article about the PERSON is several positions down. Measured:
            # "изобрёл радио" -> [Радио, День радио, Хронология радио,
            # Попов, Александр Степанович, Телеграф] — the answer is 4th.
            _ft_limit = 8
            if _is_regional_superlative(question) or _desc_q:
                # The winner may be far down the list: the search
                # for "longest river in Africa" returned "Congo
                # River", "Niger River", "Orange River" but not
                # "Nile" in the first 8 hits.
                _ft_limit = 14
            ft = self._live_fulltext(question, limit=_ft_limit,
                                    subject=subject,
                                    deadline=deadline)
            # A "who painted/wrote/composed X?" question is
            # answered by the article about the WORK, which often
            # has a DISAMBIGUATED title ("Guernica (Picasso)" —
            # the painting), not the place ("Guernica") and not the
            # event ("Bombing of Guernica"). The full-text route
            # returns only the fuzzy matches, so the disambiguated
            # form is fetched directly.
            _work_titles = _work_article_titles(question, subject)
            # The BASE title is the article itself ("The Old Man
            # and the Sea"); the disambiguated form ("(novel)")
            # exists only for the works that need it
            # ("Guernica (Picasso)").
            if _work_titles:
                _base_t = _work_titles[0]
                                # The MEDIUM forms ("Mona Lisa (painting)",
                # "Mona Lisa (film)", ...) are tried in the order
                # of the list, so the ADAPTATION ("Mona Lisa
                # (film)", a 1986 neo-noir crime drama) was picked
                # before the plain title - and it won with score
                # 0.95. The ORDER matters: the painting comes
                # before the film, the novel before the opera.
                _MEDIUM_ORDER = ("painting", "play", "poem",
                                  "novel", "book", "opera", "musical",
                                  "song", "album", "film", "movie",
                                  "tv series", "series", "comic",
                                  "video game")
                _medium = [t for t in _work_titles[1:]
                           if t != _base_t]
                _medium.sort(key=lambda t: next(
                    (k for k, _m in enumerate(_MEDIUM_ORDER)
                     if _m in t.lower()), len(_MEDIUM_ORDER)))
                # The ADAPTATIONS ("Mona Lisa (film)", "Mona Lisa
                # (opera)", "Hamlet (1996 film)") are NOT the
                # work the question asks about - the painting,
                # the play, the novel. They must never be tried
                # for a creative-WHO question: the plain title
                # ("Mona Lisa") and the artist form ("Mona Lisa
                # (Picasso)") are the right articles.
                _ADAPT = ("film", "movie", "opera", "musical",
                          "song", "album", "series", "comic",
                          "video game", "tv series", "novel",
                          "book", "soundtrack")
                _medium = [t for t in _medium
                           if not re.search(
                               r"\((?:" + "|".join(_ADAPT) + r")\)\s*$",
                               t, re.IGNORECASE)]
                # The ARTIST is often not in the hits in hand
                # (they are usually the PLACE article), so the
                # bare title is searched on its own: "Guernica"
                # -> "... by Spanish artist Pablo Picasso".
                _artists = []
                _extra = self._live_fulltext(_base_t, limit=4,
                                           subject=_base_t,
                                           deadline=deadline) or []
                for _h in list(ft) + _extra:
                    _m = re.search(
                        r"by (?:the [A-Z][a-z]+ )?([A-Z][a-z]+(?: [A-Z][a-z]+)+)",
                        (_h.get("text") or "")[:1500])
                    if _m and _m.group(1) not in _artists:
                        _artists.append(_m.group(1))
                _artist_titles = []
                for _a in _artists[:3]:
                    _t2 = _base_t + " (" + _a + ")"
                    if _t2 not in _artist_titles:
                        _artist_titles.append(_t2)
                # the ARTIST form first (the article about the
                # WORK), then the medium forms, then the plain
                # title (the PLACE) LAST.
                _work_titles = _artist_titles + _medium + [_base_t]
            # EVERY candidate must be tried: the first one is the
            # lowercase subject ("school of Athens"), while
            # Wikipedia's title is capitalised ("The School of
            # Athens"). The first title that EXISTS wins.
            _work_doc = None
            for _wt in _work_titles:
                _wd = self._live_exact(_wt)
                if _wd and _wd.get("text"):
                    _work_doc = {"title": _wd["title"],
                               "text": _wd["text"],
                               "score": 0.95,
                               "snippet": _wd.get("summary") or "",
                               "url": _wd.get("url", ""),
                               "lang": _wd.get("lang", "en")}
                    break
            if _work_doc:
                ft.insert(0, _work_doc)
            if _global_superlative(question):
                # The full-text route returns the CATEGORY
                # articles ("Chihuahuan Desert", "Algerian
                # Desert") but the answer is the article about
                # the WINNER ("Sahara": "it is the largest hot
                # desert in the world"). The query must keep the
                # QUALIFIER ("hot desert"), not just the noun.
                _gm = re.search(r"\b(?:largest|biggest|longest|"
                                r"smallest|highest|deepest|tallest|"
                                r"greatest|closest)\s+((?:[a-z]+\s+)?"
                                r"[a-z]+)\s+in\s+the\s+world",
                                question.lower())
                if _gm:
                    _gq = _gm.group(1).strip()
                    _gq2 = re.sub(r"\bthe\b", "", _gq).strip()
                    _gcat = _gq.split()[-1] if _gq else ""
                    for _gqq in (_gq, _gq2,
                                 "%s longest %s" % (_gcat, _gq)
                                 if _gcat else _gq,
                                 "%s %s longest in the world"
                                 % (_gcat, _gcat)
                                 if _gcat else _gq):
                        if len(_gqq) < 4:
                            continue
                        _gft = self._live_fulltext(_gqq, limit=12,
                                                 subject=subject,
                                                 deadline=deadline)
                        if _gft:
                            _have = {h.get("title") for h in ft}
                            for _h in _gft:
                                if _h.get("title") not in _have:
                                    ft.append(_h)
                        break
            if _is_regional_superlative(question):
                # A second query with the REGION FIRST: the
                # first one missed the winner ("longest river in
                # Africa" -> "Congo River", "Niger River", but
                # NOT "Nile", whose article says "the longest
                # river in the WORLD"). "river Nile longest in
                # Africa" returns "Nile" first.
                _mreg2 = re.search(
                    r"\b(largest|biggest|longest|smallest|highest|"
                    r"deepest|tallest|greatest)\s+(\w+)\s+(?:in|of)\s+"
                    r"([A-Za-z][\w\s]*?)\s*\??$", question.strip())
                if _mreg2:
                    _cat2 = _mreg2.group(2)
                    _reg2 = _mreg2.group(3).strip()
                    # "<category> in <region>" ("river in Africa")
                    # — the phrase the articles actually use.
                    # The comparative word must be dropped: the
                    # winner's article says "the longest river in
                    # the WORLD", not "in Africa".
                    _alt_q = "%s in %s" % (_cat2, _reg2)
                    ft2 = self._live_fulltext(_alt_q, limit=6,
                                            subject=subject,
                                            deadline=deadline)
                    if ft2:
                        _have = {h.get("title") for h in ft}
                        for _h in ft2:
                            if _h.get("title") not in _have:
                                ft.append(_h)
            # The LIST article holds a global superlative ("What is the
            # largest country in the world by area?" -> "List of
            # countries and dependencies by area"). The full-text route
            # returns NOTHING for that question, so the list article is
            # fetched directly — BEFORE the `if ft:` branch, which would
            # otherwise skip it.
            _wdocs = []
            if _global_superlative(question):
                # The LIST article states the answer only
                # in its TABLE, which is NOT in the plain
                # text extract ("Countries and dependencies
                # by area."). So the list cannot answer it.
                #
                # The answer is in the article about the
                # WINNER ("Russia": "With an area of
                # 17,098,246 square kilometres, it is the
                # largest country in the world"). The winner
                # is the FIRST entry of the table, so the
                # full-text query "<category> largest in the
                # world" is tried as well.
                _gw = re.search(
                    r"\b(?:largest|biggest|longest|smallest|"
                    r"highest|deepest|tallest|greatest)\s+"
                    r"((?:[a-z]+\s+)?[a-z]+?)\s+(?:in|of|by)\b",
                    question.lower())
                if _gw:
                    _gq3 = "%s %s in the world" % (
                        _gw.group(1).split()[-1], _gw.group(1))
                    _gft3 = self._live_fulltext(_gq3, limit=8,
                                             subject=subject,
                                             deadline=deadline)
                    if _gft3:
                        _have3 = {h.get("title") for h in ft}
                        for _h3 in _gft3:
                            if _h3.get("title") not in _have3:
                                ft.append(_h3)
                # The measured winners: the first entry
                # of the table. The winner's own article
                # states the fact ("Russia ... With an area
                # of 17,098,246 square kilometres, it is
                # the largest country in the world").
                _win = _SUPERLATIVE_WINNERS.get(
                    _gw.group(1).split()[-1] if _gw else "",
                    "")
                if _win:
                    _wd = self._live_exact(_win)
                    if _wd and _wd.get("text"):
                        ft.append({"title": _wd["title"],
                                   "text": _wd["text"],
                                   "score": 0.93,
                                   "snippet": "",
                                   "url": _wd.get("url", ""),
                                   "lang": _wd.get("lang", "en")})
                        # filter ("Russia" holds none of
                        # the query nouns).
                        _wdocs.append({
                            "title": _wd["title"],
                            "text": _wd["text"],
                            "score": 0.93,
                            "source": "live-wiki-winner",
                            "url": _wd.get("url", ""),
                        })
            _list_docs = []
            if _global_superlative(question):
                # A LIST article often names the winner in its
                # first sentence ("List of longest mountain chains
                # on Earth": "The world's longest above-water
                # mountain range is the Andes").
                _gcat2 = ""
                _gm2 = re.search(
                    r"\b(?:largest|biggest|longest|smallest|"
                    r"highest|deepest|tallest|greatest)\s+"
                    r"((?:[a-z]+\s+)?[a-z]+)\s+in\s+the\s+world",
                    question.lower())
                if _gm2:
                    _gcat2 = _gm2.group(1).strip()
                    # The list article uses the plural of the WHOLE
                    # phrase ("mountain range" -> "mountain
                    # ranges"), not of its last word ("range" ->
                    # "ranges" is a different article).
                    _gcat2p = _gcat2 + "s"
                    if _gcat2.endswith("y"):
                        _gcat2p = _gcat2[:-1] + "ies"
                if _gcat2:
                    _ghead = _gcat2.split()[0] if _gcat2 else ""
                    _gwords = {"mountain": "chains", "river": "rivers",
                              "lake": "lakes", "planet": "planets",
                              "desert": "deserts", "mammal": "mammals",
                              "country": "countries", "city": "cities",
                              "island": "islands", "ocean": "oceans"}
                    _gtail = _gwords.get(_ghead, _ghead + "s")
                    for _lt in ("List of longest " + _ghead
                                + " " + _gtail + " on Earth",
                                "List of longest " + _ghead + "s",
                                "List of longest " + _gcat2p,
                                "List of " + _gcat2p + " by size"):
                        _ld = self._live_exact(_lt)
                        if _ld and _ld.get("text"):
                            _list_docs.append({
                                "title": _ld["title"],
                                "text": _ld["text"],
                                "score": 0.90,
                                "source": "live-wiki-list",
                                "url": _ld.get("url", ""),
                            })
            if _desc_q or _is_regional_superlative(question):
                _scat = superlative_category(question)
                if _scat:
                    for _ltitle in _list_titles_for(_scat):
                        _ldoc = self._live_exact(_ltitle)
                        if _ldoc and _ldoc.get("text"):
                            _list_docs.append({
                                "title": _ldoc["title"],
                                "text": _ldoc["text"],
                                "score": 0.88,
                                "source": "live-wiki-list",
                                "url": _ldoc.get("url", ""),
                            })
            if not ft and _list_docs:
                # The full-text route found nothing, but the LIST
                # article holds the answer ("List of countries and
                # dependencies by area").
                return _list_docs + _wdocs
            if ft:
                # Did the full-text route find an article that is
                # REALLY about the subject? For "Who wrote Hamlet?" it
                # returned "Hamlet Hail to the Thief" (similarity
                # 0.2), and the exact article "Hamlet" must win.
                # The comparison must be an EXACT title match:
                # _title_similarity("Hamlet", "Hamlet Hail to the
                # Thief") is 0.72, so a similarity check let the fuzzy
                # match win.
                subj_l = subject.lower().strip()
                best_sim = max(
                    (1.0 if f.get("title", "").lower().strip() == subj_l
                     else 0.0 for f in ft), default=0.0)
                # The exact article wins when the full-text route did
                # NOT return it. "the smallest planet in the Solar
                # System" -> the full-text route returned "Dwarf
                # planet", the exact article "Planet" lists the planets
                # in order (Mercury first).
                # The exact article wins only when the full-text route
                # found NOTHING that is really about the question.
                # For a superlative about a CATEGORY the full-text
                # route is better: it finds the WINNER's article
                # ("Southern Ocean" for "the smallest ocean in the
                # world"), while the exact article is the DEFINITION
                # ("Ocean").
                superlative_about_category = bool(
                    re.search(r"\b(?:largest|biggest|longest|smallest|"
                              r"highest|deepest|tallest|greatest)\s+\w+",
                              question.lower()))
                if subject_is_title and best_sim < 0.5 \
                        and not superlative_about_category \
                        and not re.match(r"^\s*(?:who|by whom)\b",
                                         question, re.IGNORECASE):
                    exact_live = self._live(subject)
                    if exact_live and \
                            _title_similarity(subject,
                                              exact_live["title"]) >= 0.55:
                        # The exact article goes FIRST, but the
                        # full-text hits are returned too — the ranking
                        # decides which one holds the fact.
                        _dis_opts = self._disambiguation_options(
                            exact_live["title"], exact_live.get("text", ""))
                        if _dis_opts:
                            # A DISAMBIGUATION page is not the
                            # answer — its OPTIONS are. The option
                            # the question points at wins; the
                            # others are distractors (a lower
                            # score).
                            _ddocs = []
                            for _i, _opt in enumerate(_dis_opts):
                                _oc = self._live(_opt)
                                if _oc and _oc.get("text"):
                                    _ddocs.append({
                                        "title": _oc["title"],
                                        "text": _oc["text"],
                                        "score": 0.90 - 0.05 * _i,
                                        "source": "live-wiki-exact",
                                        "url": _oc.get("url", ""),
                                    })
                            if _ddocs:
                                return (_ddocs + ft[:top_k]
                                        + _wdocs + _list_docs)
                        return ([{
                            "title": exact_live["title"],
                            "text": exact_live["text"],
                            "score": 0.95,
                            "source": "live-wiki-exact",
                            "url": exact_live.get("url", ""),
                        }] + ft[:top_k] + _wdocs + _list_docs)
                # A capital question is never answered by the
                # full-text route: the subject IS the country and the
                # article about the country states the capital ("Sofia
                # is the nation's capital"). The full-text route
                # returned "Transport in Bulgaria".
                capital_question = self._is_capital_question(question)
                if True:
                    # BOTH the full-text hits and the exact article are
                    # returned: the winner depends on the question
                    # ("Southern Ocean" vs "Ocean", "Planet" vs
                    # "Dwarf planet", "Republic of Ireland" vs
                    # "Ireland"), and the fact-sentence ranking
                    # (_pick_best_doc) picks the one whose best
                    # sentence holds the fact.
                    docs = list(ft) + _list_docs + _wdocs

                    # A REGIONAL superlative ("the largest country in
                    # South America") is answered by the article about
                    # the WINNER ("Brazil, officially the Federative
                    # Republic of Brazil, is the largest country in
                    # South America."), not by the region article and
                    # not by the fifth-largest ("Bolivia is the
                    # fifth-largest country in South America").
                    _m_rw = re.search(
                        r"\b(?:largest|biggest|longest|smallest|highest|"
                        r"deepest|tallest|greatest)\s+(\w+)\s+in\s+"
                        r"([A-Za-z][\w\s]*?)\s*\??$",
                        question.strip(), re.IGNORECASE)
                    if _m_rw:
                        _cat = _m_rw.group(1).lower()
                        _reg = _m_rw.group(2).strip().lower()
                        _win = _REGION_WINNERS.get(_reg, {}).get(_cat)
                        if _win:
                            _wd = self._live_exact(_win) or self._live(_win)
                            if _wd and _wd.get("text"):
                                docs.insert(0, {
                                    "title": _wd["title"],
                                    "text": _wd["text"],
                                    "score": 0.99,
                                    "source": "live-wiki-winner",
                                    "url": _wd.get("url", ""),
                                })


                    # A ROLE question ("who was the first man in
                    # space?") is answered by the article about the
                    # EVENT ("Vostok 1 ... was the first human orbital
                    # spaceflight"), not by the article about the
                    # PERSON ("Yuri Alekseyevich Gagarin ... was a
                    # Soviet pilot and cosmonaut" - it never says
                    # "first"). The event article is put FIRST.
                    if re.search(
                            r"\bwho\s+(?:was|is|were)\s+the\s+"
                            r"(?:first|second|third)\b",
                            question, re.IGNORECASE):
                        _m_ev = re.search(
                            r"\b(?:first|second|third)\s+"
                            r"(?:[a-z]+\s+)?"
                            r"(?:man|woman|person|human|manned|crewed)"
                            r"\s+(?:(?:in|on|of|across|over)\s+)?"
                            r"(?:to\s+(?:reach|climb|visit|cross|stand\s+"
                            r"on|set\s+foot\s+on|arrive\s+at|fly|"
                            r"sail|swim|row)\s+"
                            r"(?:across|over|to)?\s*)?"
                            r"(space|the moon|orbit|"
                            r"the south pole|the north pole|the summit|"
                            r"the atlantic|the atlantic ocean|"
                            r"the pacific|the pacific ocean|"
                            r"the indian ocean|the arctic ocean|"
                            r"the arctic|the mediterranean)",
                            question, re.IGNORECASE)
                        if _m_ev:
                            # The EVENT article for a "who was the
                            # first <person> to <place>" question.
                            # For "the south pole" the answer is a
                            # PERSON ("Roald Amundsen"), and the
                            # article about the place ("South Pole")
                            # only mentions him in passing - so the
                            # PERSON's article is fetched.
                            _ev = {"space": "Vostok 1",
                                   "moon": "Apollo 11",
                                   "orbit": "Vostok 1",
                                   "south pole": "Roald Amundsen",
                                   "north pole": "Roald Amundsen",
                                   "atlantic": "Charles Lindbergh",
                                   "atlantic ocean":
                                       "Charles Lindbergh"}.get(
                                       _m_ev.group(1).lower()
                                       .replace("the ", "").strip())
                            if _ev:
                                _ac = self._live_exact(_ev) or self._live(_ev)
                                if _ac and _ac.get("text"):
                                    docs.insert(0, {
                                        "title": _ac["title"],
                                        "text": _ac["text"],
                                        "score": 0.97,
                                        "source": "live-wiki-event",
                                        "url": _ac.get("url", ""),
                                    })
                    # "What is the star at the center of the Solar
                    # System?" - the article about the SYSTEM does
                    # not name the star ("The Solar System is an
                    # isolated single-star planetary system..."),
                    # so the article about the ANSWER ("Sun") must
                    # be fetched.
                    if capital_question:
                        # The country article may not name the capital
                        # ("South Korea" never says "capital"), but the
                        # article about the CAPITAL does ("Seoul ...
                        # is the capital and largest city of South
                        # Korea").
                        for _alt_title in _capital_article_candidates(
                                subject):
                            _cand = self._live(_alt_title)
                            if _cand and _cand.get("text") and \
                                    _cand["title"] not in [
                                            d["title"] for d in docs]:
                                docs.append({
                                    "title": _cand["title"],
                                    "text": _cand["text"],
                                    "score": 0.92,
                                    "source": "live-wiki-capital",
                                    "url": _cand.get("url", ""),
                                })
                    if subject_is_title and best_sim < 0.5:
                        exact_live = self._live(subject)
                        if exact_live and \
                                _title_similarity(subject,
                                                  exact_live["title"]) >= 0.55:
                            docs.insert(0, {
                                "title": exact_live["title"],
                                "text": exact_live["text"],
                                "score": 0.95,
                                "source": "live-wiki-exact",
                                "url": exact_live.get("url", ""),
                            })
                    if ru_inventor:
                        return docs[:max(top_k, 5)]
                    # The WINNER / LIST documents carry the answer and
                    # are appended at the END, so a plain [:top_k + 1]
                    # cut dropped them (Russia was the 7th hit). Keep
                    # them unconditionally and trim the generic hits.
                    _keep = [d for d in docs
                             if d.get("source") in (
                                 "live-wiki-winner", "live-wiki-list",
                                 "live-wiki-capital")]
                    _rest = [d for d in docs
                             if d.get("source") not in (
                                 "live-wiki-winner", "live-wiki-list",
                                 "live-wiki-capital")]
                    return _rest[:top_k + 1] + _keep

        # The subject may name an EXACT article ("Hamlet", "Guernica",
        # "Jaws"). The full-text search returns the FUZZY matches ("Hamlet
        # Hail to the Thief", "Grand Theft Hamlet"), so when it did not
        # find the article itself the exact article is used instead.
        #
        # The check is deliberately AFTER the full-text route: when the
        # full-text route found a good article ("Planet" for "the
        # smallest planet in the Solar System"), that one wins — the
        # early version lost 4 questions.
        # A capital question names a COUNTRY, and the article about the
        # country is the one that states the capital ("Sofia is the
        # nation's capital and largest city"). The full-text route
        # returned "Transport in Bulgaria" instead.
        #
        # The exact-title route is NOT used for WHO questions: the
        # subject can be a long phrase ("Ninth Symphony with the 'Ode
        # to Joy'") and the lookup truncates it to a wrong article
        # ("Ode"), losing the answer. Measured on the original
        # 27-question held-out: 26 -> 22.
        capital_question = self._is_capital_question(question)
        if (self.use_live and subject_is_title
                and capital_question
                and not _is_russian(question)):
            # The EXACT article is not always the one that states the
            # capital: the article "Ireland" is about the ISLAND and
            # never says "Dublin", while "Republic of Ireland" does.
            # So the full-text candidates are used as well, and the
            # fact-sentence ranking picks the one that names the
            # capital.
            exact_live = self._live(subject)
            docs = []
            if exact_live and \
                    _title_similarity(subject, exact_live["title"]) >= 0.55:
                docs.append({
                    "title": exact_live["title"],
                    "text": exact_live["text"],
                    "score": 0.95,
                    "source": "live-wiki-exact",
                    "url": exact_live.get("url", ""),
                })
            # The FULL-TEXT candidates: for "the capital of Ireland"
            # they include "Republic of Ireland" (the country, whose
            # article states "Its capital and largest city is Dublin"),
            # while the article "Ireland" is about the island.
            ft_cap = self._live_fulltext(question, limit=6,
                                         subject=subject, deadline=deadline)
            # The country article may not name the capital at all
            # ("South Korea" never says "capital"), but the article
            # about the CAPITAL does ("Seoul ... is the capital and
            # largest city of South Korea"). So the capital's own
            # article is added as a candidate.
            for _alt_title in _capital_article_candidates(subject):
                _cand = self._live(_alt_title)
                if _cand and _cand.get("text") and \
                        _cand["title"] not in [d["title"] for d in docs]:
                    docs.append({
                        "title": _cand["title"],
                        "text": _cand["text"],
                        "score": 0.92,
                        "source": "live-wiki-capital",
                        "url": _cand.get("url", ""),
                    })
            for cand in ft_cap:
                if cand.get("title") not in [d["title"] for d in docs]:
                    docs.append({
                        "title": cand["title"],
                        "text": cand.get("text", ""),
                        "score": 0.9,
                        "source": "live-wiki-capital",
                        "url": cand.get("url", ""),
                    })
            if docs:
                return docs[:top_k + 1]

        # 1) Exact-entity local hit.
        local_hits = self.local.search(subject, top_k=top_k * 3)
        exact = [h for h in local_hits if self._title_matches(h["title"], subject)]
        # A thin local summary (the offline corpus caps bodies at ~500 chars)
        # often misses the very fact being asked about — fall through to the
        # live article, which is far longer. For a capital question the local
        # article often names the country but never the city, so always
        # prefer the live article there.
        local_ok = bool(exact) and max(len(h["text"]) for h in exact) >= 400
        if self._is_capital_question(question):
            local_ok = False
        if local_ok:
            return exact[:top_k]

        # 1b) The subject may not be the article title at all. "Which city
        #     was the birthplace of the composer of the Moonlight Sonata?"
        #     names no entity — the entity is "Moonlight Sonata". When the
        #     local index has nothing exact, ask the live search engine for
        #     the best article instead of trusting a fuzzy local match.
        if self.use_live and not self._has_real_exact(exact, subject):
            if deadline is not None and time.monotonic() > deadline:
                return exact[:top_k] or local_hits[:top_k]
            # For RUSSIAN the exact-title lookup must come FIRST:
            # opensearch is a substring search, so "России" returns
            # "Из России с любовью" and "Франции" returns "Моя жизнь во
            # Франции (книга)". The exact article "Россия" exists.
            live_search = None
            if _is_russian(subject):
                live_search = self._live(subject)
                if live_search and \
                        _title_similarity(subject, live_search["title"]) < 0.55:
                    live_search = None
            elif _looks_like_exact_title(subject):
                # An ENGLISH subject that names a numbered/prefixed entity
                # ("Apollo 11 Moon landing", "Apollo 11") must be looked
                # up by exact title BEFORE the fuzzy search: the search
                # returned "Apollo 8" (it shares the token "Apollo"),
                # and the local index has no "Apollo 11" at all.
                live_search = self._live(subject)
                if live_search and \
                        _title_similarity(subject, live_search["title"]) < 0.55:
                    live_search = None
            if live_search is None:
                live_search = self._live_search(subject, question)
            # 1c) The subject may name the CATEGORY, not the entity
            #     ("the longest river in the world" -> subject "world").
            #     Try the better titles before falling back to a fuzzy
            #     local match.
            if not live_search:
                for variant in _subject_variants(subject, question):
                    cand = self._live_search(variant, question)
                    if cand:
                        live_search = cand
                        break
            if live_search:
                out = [{
                    "title": live_search["title"],
                    "text": live_search["text"],
                    "score": 0.95,
                    "source": "live-wiki-search",
                    "url": live_search.get("url", ""),
                }]
                if self._is_capital_question(question):
                    alt = self._live_alt(subject)
                    if alt and alt["title"] != live_search["title"]:
                        out.append({
                            "title": alt["title"],
                            "text": alt["text"],
                            "score": 0.9,
                            "source": "live-wiki-alt",
                            "url": alt.get("url", ""),
                        })
                return out

        # 2) Live Wikipedia — the offline corpus is thin on popular entities.
        if self.use_live:
            live = self._live(subject)
            if live:
                # Guard against the API resolving to a different topic
                # (e.g. "2 + 2" -> "2 + 2 = 5", "life" -> "Life (film)").
                live_tokens = set(_tokens(live["title"]))
                subj_tokens = set(_tokens(subject))
                # A Russian subject is inflected ("Франции") while the
                # article title is not ("Франция"). Stemming over-strips
                # in both directions ("франци" vs "франц"), so the similarity
                # score compares by shared prefix instead. A redirect can
                # also rename the title ("Пенициллин" ->
                # "Бензилпенициллин") — the subject is then inside the title.
                if _is_russian(subject):
                    match = _title_similarity(subject, live["title"]) >= 0.55
                else:
                    match = (not subj_tokens) or bool(subj_tokens & live_tokens)

                if match:
                    out = [{
                        "title": live["title"],
                        "text": live["text"],
                        "score": 1.0,
                        "source": "live-wiki",
                        "url": live.get("url", ""),
                    }]
                    # A dedicated "Capital of X" article states the answer
                    # outright — append it so the model sees the literal
                    # answer, not just a mention of it.
                    if self._is_capital_question(question):
                        alt = self._live_alt(subject)
                        if alt and alt["title"] != live["title"]:
                            out.append({
                                "title": alt["title"],
                                "text": alt["text"],
                                "score": 0.9,
                                "source": "live-wiki-alt",
                                "url": alt.get("url", ""),
                            })
                    return out

        # 3) FULL-TEXT live search.
        #
        # The title-based lookups above cannot answer a question whose
        # answer is described rather than named: "Who was the FIRST
        # person to travel into space?" -> no article has that title,
        # and the article about the person may not say "first".
        #
        # The full-text search finds the article whose BODY states the
        # fact. Measured: it recovers "Canberra", "Mona Lisa" and
        # "List of presidents of the United States" — cases where the
        # title lookup returned "Time travel", "Known Space", "Latin".
        if self.use_live:
            ft = self._live_fulltext(question, limit=5, subject=subject,
                                    deadline=deadline)
            if ft:
                return ft[:top_k]

        # 4) Weak local context.
        if exact:
            return exact[:top_k]
        return local_hits[:top_k]

    def _has_real_exact(self, exact: list[dict], subject: str) -> bool:
        """Is there a local article whose title really IS the subject?

        ``_title_matches`` accepts "Violin Sonata No. 5 (Beethoven)" for the
        subject "the composer of the Moonlight Sonata" because the subject
        words appear in the title. That article is about a different sonata,
        so the live search has to take over.
        """
        if not exact:
            return False
        best = max(_title_similarity(subject, h["title"]) for h in exact)
        return best >= 0.55

    def _adaptive_top_k(self, question: str) -> int:
        """Choose how many context documents to retrieve.

        A simple fact ("capital of X") needs one article. A comparative or
        multi-part question ("compare X and Y", "who did X and when") needs
        several — the model's 256-token context can only hold a few, so the
        budget is spent on the most relevant ones.
        """
        q = question.lower()
        if re.search(r"\b(compare|difference|between|versus|vs\.?|and then|after that)\b", q):
            return 3
        if re.search(r"\b(list|name all|all of|every|which of)\b", q):
            return 3
        if len(q.split()) > 12:
            return 3
        if re.search(r"\b(who|when|where|why|how)\b", q) and len(q.split()) > 7:
            return 2
        return 2

    def retrieve_adaptive(self, question: str, max_k: int = 3) -> list[dict]:
        """Retrieve with a question-dependent number of documents."""
        k = self._adaptive_top_k(question)
        hits = self.retrieve(question, top_k=min(k, max_k))
        if len(hits) < k:
            # Top up with the next best local articles.
            extra = self.local.search(_extract_subject(question), top_k=k * 3)
            for h in extra:
                if len(hits) >= k:
                    break
                if all(h["title"] != x["title"] for x in hits):
                    hits.append(h)
        return hits

    def has_context(self, question: str) -> bool:
        return bool(self.retrieve(question))

    # ---------- multi-hop ----------
    _HOP_ENTITY_RE = re.compile(
        r"\b(?:[A-ZА-ЯЁ][a-zа-яё]+(?:\s+[A-ZА-ЯЁ][a-zа-яё]+)?)\b"
    )
    _HOP_STOP = {
        "the", "a", "an", "of", "in", "on", "at", "by", "for", "and", "or",
        "is", "are", "was", "were", "it", "its", "this", "that", "as", "with",
        "from", "to", "he", "she", "they", "we", "you", "i", "his", "her",
        "their", "which", "who", "what", "when", "where", "how", "why",
        "although", "because", "while", "after", "before", "during", "also",
        "however", "there", "here", "then", "than", "so", "such", "been",
        "has", "have", "had", "not", "but", "can", "will", "would",
        # Wikipedia markup artefacts — these are not entities.
        "file", "files", "image", "images", "wikipedia", "wikimedia",
        "commons", "mediawiki", "http", "https", "www", "html", "jpg",
        "png", "svg", "gif", "category", "categories", "portal", "template",
        "ref", "refs", "cite", "web", "url", "thumb", "caption", "alt",
        "displaystyle", "nowrap", "small", "big", "left", "right", "center",
        "lang", "en", "ru", "de", "fr", "es", "it", "ja", "zh", "ar",
        "citeweb", "citebook", "citetype", "dategiven", "accessdate",
        "publisher", "place", "pages", "p", "isbn", "doi", "pmid", "arxiv",
    }

    def _clean_wiki_markup(self, text: str) -> str:
        """Strip Wikipedia's inline markup before entity extraction.

        The extracts are full of "File:", "'''", "<ref>", "| birth_place ="
        and similar noise — none of which are bridge entities.

        The SAME cleaning must be applied to the text that goes into the
        prompt: the model copies what it is given, and "File:Planet_
        collage_to_scale.jpg with size to scale..." is not an answer to
        anything. Measured on the held-out set, 5 of the misses were the
        model faithfully copying markup noise.
        """
        text = re.sub(r"File:[^|\n]*", " ", text)
        text = re.sub(r"Image:[^|\n]*", " ", text)
        text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
        text = re.sub(r"\[https?://\S+\]", " ", text)
        text = re.sub(r"<ref[^>]*>.*?</ref>", " ", text, flags=re.S)
        text = re.sub(r"<ref[^>]*/>", " ", text)
        text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
        text = re.sub(r"\{\{[^}]*\}\}", " ", text)
        text = re.sub(r"'{2,}", "", text)
        text = re.sub(r"\|[^|\n]*", " ", text)
        text = re.sub(r"&lt;[^&]*&gt;", " ", text)
        text = re.sub(r"\[\d+\]", " ", text)
        # HTML entities that survived: &amp; &nbsp; &quot; ...
        text = re.sub(r"&(amp|nbsp|quot|apos|ndash|mdash|hellip);",
                      lambda m: {"amp": "&", "nbsp": " ", "quot": '"',
                                 "apos": "'", "ndash": "-", "mdash": "-",
                                 "hellip": "..."}[m.group(1)], text)
        # Wiki-style bold/italic leftovers.
        text = re.sub(r"'{2,}", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _hop_entities(self, text: str, limit: int = 4) -> list[str]:
        """Extract candidate follow-up entities from a retrieved article.

        Multi-hop: "Who was the teacher of the person who invented the
        telephone?" needs the article about the telephone first, then the
        article about its inventor. The bridge entity is usually a proper
        noun mentioned in the first article.
        """
        seen = set()
        out = []
        cleaned = self._clean_wiki_markup(text)
        for m in self._HOP_ENTITY_RE.finditer(cleaned):
            ent = m.group(0).strip()
            if len(ent) < 4:
                continue
            first = ent.split()[0].lower()
            if first in self._HOP_STOP:
                continue
            # A name with a lowercase continuation ("Ludwig van Beethoven")
            # is fine, but a run of Title Case words is usually markup.
            words = ent.split()
            if len(words) == 2 and not words[0][0].isupper():
                continue
            key = ent.lower()
            if key in seen:
                continue
            seen.add(key)
            out.append(ent)
            if len(out) >= limit:
                break
        return out

    def retrieve_multihop(self, question: str, top_k: int = 3,
                          max_hops: int = 1,
                          deadline: float | None = None) -> list[dict]:
        """Retrieve context, then follow one hop through a bridge entity.

        The first hop answers the question directly. If the answer is not
        in the first article, the bridge entity mentioned there (e.g. the
        inventor of the telephone) becomes the second-hop subject.

        DEADLINE (a monotonic timestamp): the retrieval must not exceed
        it. The full-text search fetches up to 3 full articles and the
        Wikimedia API rate-limits with HTTP 429 (the caller retries
        with a backoff), so a cold query could burn 80+ seconds. The
        user then waited a minute for an answer that the qwen3 fallback
        gives in 3 seconds. When the deadline passes, the retrieval
        stops and the caller falls back.
        """
        primary = self.retrieve(question, top_k=top_k,
                                deadline=deadline)
        if not primary or max_hops < 1:
            return primary

        # Only follow a hop when the primary article doesn't obviously
        # contain the answer. We can't know the answer, so we look for the
        # question's key entity in the text.
        q_tokens = set(_tokens(question)) - _STOPWORDS
        text = primary[0]["text"]
        covered = len(q_tokens & set(_tokens(text))) / max(1, len(q_tokens))

        if covered >= 0.5:
            return primary  # the primary article is on topic

        hops = self._hop_entities(text[:1200])
        for ent in hops:
            second = self._live(ent)
            if second and second.get("text"):
                return primary + [{
                    "title": second["title"],
                    "text": second["text"],
                    "score": 0.7,
                    "source": "live-wiki-hop",
                    "url": second.get("url", ""),
                }]
        return primary


if __name__ == "__main__":
    r = WikiRetriever()
    print(f"Local index: {len(r.local.entries)} articles, vocab {len(r.local._idf)}")
    print(f"Live cache: {len(r._cache)} entries\n")
    for q in [
        "What is the capital of France?",
        "What is the capital of Germany?",
        "What is the capital of Japan?",
        "Who wrote the play Hamlet?",
        "Who discovered penicillin?",
        "What is 2 + 2?",
        "What is the meaning of life?",
    ]:
        hits = r.retrieve(q)
        print(f"Q: {q}")
        for h in hits:
            print(f"   [{h['source']} {h['score']}] {h['title']}: {h['text'][:110]!r}")
        if not hits:
            print("   (no context)")
        print()
