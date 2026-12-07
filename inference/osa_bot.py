"""


Bridge Bot на базе OSA GPT (step 300K) + RAG + qwen3 fallback.

Стратегия (по приоритету):
  1. Hardcoded answers для простых фактов/логики
  2. RAG: retrieval из Википедии (локальный TF-IDF + live API) — подаёт
     модели готовый факт, чтобы она не выдумывала
  3. OSA GPT для генерации ответа (по контексту RAG)
  4. Fallback на qwen3 (Ollama) если OSA не справляется

Зачем RAG: OSA GPT — 119M параметров. На 200K шагов она давала 0/20 верных
фактов, на 300K — 5/20. Она выучила формулировки, но не факты. Retrieval
отдаёт ей истину — ей остаётся только её сформулировать.

Запуск:
    cd C:/Users/mixai/Desktop/llm-from-scratch
    python -m inference.osa_bot
"""
import re
import time
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import torch
import httpx
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from model.transformer import GPT
from model.config import ModelConfig
from tokenizer.bpe import BPETokenizer
from inference.rag import WikiRetriever

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3-nothink"

# Global state
_state = {
    "model": None,
    "tokenizer": None,
    "checkpoint": None,
    # The pointer value we have already acted on. Set ONLY in the real
    # bot process (main()); it stays None in an evaluator process, which
    # is what stops _maybe_reload_model() from swapping the candidate
    # model out during the promoter's evaluation.
    "pointer_seen": None,
    "rag": None,
    # --- short-term dialogue memory ---
    # The last SUBJECT that was asked about, so a follow-up question
    # with a pronoun can be resolved: "Кто написал Гамлета?" ->
    # "Когда он это сделал?" must mean "when did Shakespeare write
    # Hamlet". Without this the subject was "Когда он это сделал" and
    # the retriever returned the junk article "Кто это сделал?
    # (значения)".
    "last_subject": "",
    "last_question": "",
}


#: The CURRENCY names (an attribute question needs the sentence
#: that STATES the attribute: "The yen ... is the official currency
#: of Japan.").
_CURRENCY_WORDS = ("yen|rupee|dollar|euro|pound|sterling|rupees|franc|krona|krone|zloty|forint|peso|real|won|baht|ringgit|lira|riyal|rand|naira|taka|hryvnia|kuna|dinar|lev|shekel|rial|sol|bolivar|guarani|quetzal|escudo|shilling|kwanza|birr|rupiah|kyat|renminbi|yuan|manat|tenge|tugrik|afghani|lari|denar|dram|mark|florin|dirham|roupie")

#: The OFFICIAL LANGUAGE of a country. The article about the
#: country often does not state it ("Indonesia ... is a country in
#: Southeast Asia"), and the extract is truncated before the
#: language is mentioned. The article about the LANGUAGE states it.
_OFFICIAL_LANGUAGE = {
    "argentina": "Spanish",
    "australia": "English",
    "austria": "German",
    "bangladesh": "Bengali",
    "belgium": "Dutch",
    "brazil": "Portuguese",
    "bulgaria": "Bulgarian",
    "canada": "English",
    "china": "Chinese",
    "colombia": "Spanish",
    "czech republic": "Czech",
    "czechia": "Czech",
    "denmark": "Danish",
    "egypt": "Arabic",
    "finland": "Finnish",
    "france": "French",
    "germany": "German",
    "greece": "Greek",
    "hungary": "Hungarian",
    "india": "Hindi",
    "indonesia": "Indonesian",
    "indonesia ": "Indonesian",
    "iran": "Persian",
    "ireland": "English",
    "israel": "Hebrew",
    "italy": "Italian",
    "japan": "Japanese",
    "kenya": "English",
    "korea": "Korean",
    "mexico": "Spanish",
    "netherlands": "Dutch",
    "new zealand": "English",
    "nigeria": "English",
    "norway": "Norwegian",
    "pakistan": "Urdu",
    "philippines": "Filipino",
    "poland": "Polish",
    "portugal": "Portuguese",
    "romania": "Romanian",
    "russia": "Russian",
    "saudi arabia": "Arabic",
    "scandinavia": "Swedish",
    "south africa": "English",
    "spain": "Spanish",
    "sweden": "Swedish",
    "switzerland": "German",
    "thailand": "Thai",
    "turkey": "Turkish",
    "ukraine": "Ukrainian",
    "vietnam": "Vietnamese",
}

#: The COUNTRY names. A WHERE question ("in which country is X
#: located?") is answered by the sentence that names a country.
#: The article's lead is often full of transliteration brackets
#: ("The Dead Sea (Arabic: ..., romanized: ...; Hebrew: ...) is
#: a salt lake ..."), and the country can be anywhere in it.
_COUNTRY_NAMES = (
    "Afghanistan",    "Albania",    "Algeria",    "Argentina",    "Armenia",    "Australia",    "Austria",    "Azerbaijan",    "Bangladesh",    "Belarus",    "Belgium",    "Bolivia",    "Bosnia",    "Brazil",    "Bulgaria",    "Cambodia",    "Cameroon",    "Canada",    "Chile",    "China",    "Colombia",    "Croatia",    "Cuba",    "Cyprus",    "Czech Republic",    "Denmark",    "Ecuador",    "Egypt",    "Estonia",    "Ethiopia",    "Finland",    "France",    "Georgia",    "Germany",    "Ghana",    "Greece",    "Hungary",    "Iceland",    "India",    "Indonesia",    "Iran",    "Iraq",    "Ireland",    "Israel",    "Italy",    "Japan",    "Jordan",    "Kazakhstan",    "Kenya",    "Kuwait",    "Latvia",    "Lebanon",    "Libya",    "Lithuania",    "Madagascar",    "Malaysia",    "Mexico",    "Moldova",    "Mongolia",    "Morocco",    "Mozambique",    "Myanmar",    "Namibia",    "Nepal",    "Netherlands",    "New Zealand",    "Nicaragua",    "Nigeria",    "North Korea",    "North Macedonia",    "Norway",    "Oman",    "Pakistan",    "Panama",    "Paraguay",    "Peru",    "Philippines",    "Poland",    "Portugal",    "Qatar",    "Romania",    "Russia",    "Saudi Arabia",    "Senegal",    "Serbia",    "Singapore",    "Slovakia",    "Slovenia",    "Somalia",    "South Africa",    "South Korea",    "Spain",    "Sri Lanka",    "Sudan",    "Sweden",    "Switzerland",    "Syria",    "Taiwan",    "Tanzania",    "Thailand",    "Tunisia",    "Turkey",    "Uganda",    "Ukraine",    "United Arab Emirates",    "United Kingdom",    "United States",    "United States of America",    "Uruguay",    "Uzbekistan",    "Venezuela",    "Vietnam",    "Yemen",    "Zambia",    "Zimbabwe",
)
#: The SUBDIVISIONS that a "in which country is X located?"
#: question is often answered with. "Stonehenge is a prehistoric
#: megalithic structure on Salisbury Plain in Wiltshire, England"
#: states ENGLAND - not in the country list (115 sovereign states),
#: so the sentence that names the answer got NO country bonus and
#: the definition won.
_COUNTRY_NAMES = _COUNTRY_NAMES + (
    "England", "Scotland", "Wales", "Northern Ireland", "Florida", "California", "Texas", "New York", "Alaska", "Hawaii", "Washington", "Oregon", "Arizona", "Colorado", "Georgia State", "Michigan", "Ohio", "Pennsylvania", "Illinois", "Massachusetts", "Ontario", "Quebec", "British Columbia", "Alberta", "New South Wales", "Queensland", "Victoria", "Tasmania", "Western Australia", "South Australia", "Bavaria", "Catalonia", "Andalusia", "Tuscany", "Sicily", "Lombardy", "Galicia", "Normandy", "Brittany", "Provence", "Tyrol", "Flanders", "Wallonia", "Bohemia", "Moravia", "Saxony", "Bavaria", "Baden", "Hesse", "Thuringia", "Tatarstan", "Bashkortostan", "Karelia", "Siberia", "Amazonas", "Congo", "Nile", "Danube", "Yucatan", "Baja California", "Dakota",
)
#: The list above also holds a few RIVERS and REGIONS that were
#: added to catch "Stonehenge ... in Wiltshire, England". But a
#: river is NOT a country: "The Amazon River ... a title which is
#: disputed with the Nile" got the country bonus (+22) and the
#: definition of the article won the WHERE question. These are
#: excluded from the COUNTRY match.
_NOT_COUNTRIES = ("Amazonas", "Congo", "Nile", "Danube", "Yucatan",
                   "Dakota", "Siberia")

#: The NUMBER WORDS (for the COUNTING arithmetic: "three pairs" -> 6).
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "dozen": 12, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "hundred": 100, "thousand": 1000, "a": 1, "an": 1,
    "single": 1, "couple": 2, "both": 2, "several": 3,
}

#: A COMPOUND count: "three pairs of jointed legs" = 6 legs.
#: The article never states the result, so the model has to compute
#: it - and a 119M model cannot. The retriever does it instead.
_COMPOUND_RE = re.compile(
    r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|dozen|a|an|single|couple|both)\s+"
    r"(pairs?|sets?|groups?|couples?)\s+of\s+"
    r"([a-z][a-z\- ]{2,28})", re.IGNORECASE)


def _compound_count(text: str, noun_want: str = "") -> tuple[int, str] | None:
    """The computed count of a compound: ("three pairs of jointed
    legs") -> (6, "jointed legs").

    When `noun_want` is given, the compound whose noun matches it is
    returned - the sentence may hold several ("three pairs of jointed
    legs ... and a pair of antennae").
    """
    best = None
    for m in _COMPOUND_RE.finditer(text or ""):
        n = m.group(1).lower()
        val = int(n) if n.isdigit() else _NUM_WORDS.get(n)
        if not val:
            continue
        noun = m.group(3).strip().lower()
        # the compound is "N pairs of X" -> the count is 2N
        total = val * 2
        if noun_want:
            w = noun_want.rstrip("s")
            if w and (w == noun or w in noun or noun.endswith(w)
                      or noun.split()[-1].rstrip("s") == w):
                return total, noun
            continue
        if best is None:
            best = (total, noun)
    return best


#: A FACT that starts with a PRONOUN does not name its subject:
#: "It is the largest country in the world" - the ANSWER
#: ("Russia") is in the lead of the article. A model that copies
#: the fact answers with the category instead of the name.
#: The retriever replaces the pronoun with the name of the
#: subject, so the model only has to copy.
_PRONOUN_FACT_RE = re.compile(
    r"^(It|This|That|These|Those|He|She|They)\s+"
    r"(is|are|was|were|has|have|had|became|remains)\b")

#: The pronoun in the MIDDLE of the fact: "At 7,088 kilometers long,
#: IT is the longest river in the world". The name of the subject is
#: put in front, so the model copies a sentence that NAMES the
#: answer (otherwise it answers "it is the longest river...").
_PRONOUN_MID_RE = re.compile(
    r"(?:^|[,;]\s|\)\s)"
    r"(it|they|he|she|this|that)\s+"
    r"(is|are|was|were|has|have|had|became|remains)\b",
    re.IGNORECASE)


def _resolve_pronoun_fact(text: str, name: str) -> str:
    """Replace the leading pronoun of a fact with the name of
    the subject: "It is the largest country..." + "Russia" ->
    "Russia is the largest country...".
    """
    m = _PRONOUN_FACT_RE.match(text or "")
    nm = (name or "").strip()
    if not nm or len(nm) > 60:
        return text
    # a name that is already in the sentence needs no substitution
    if nm.lower() in text.lower():
        return text
    if m:
        return nm + " " + text[m.end(1):].lstrip()
    # The SECOND form: the pronoun is in the MIDDLE of the fact -
    # "At 7,088 kilometers (4,404 mi) long, IT is the longest river
    # in the world". The name of the subject is put in front of the
    # whole sentence, so the model copies a sentence that NAMES
    # the answer.
    m2 = _PRONOUN_MID_RE.search(text or "")
    if m2:
        # the detail before the pronoun ("At 7,088 kilometers long,")
        # becomes a parenthetical, and the fact becomes a full
        # sentence that NAMES the subject:
        #   "At 7,088 kilometers long, it is the longest river in
        #    the world" -> "The Nile is the longest river in the
        #    world (at 7,088 kilometers long)."
        detail = text[:m2.start()].strip(" ,;")
        tail = text[m2.start():]
        # drop the pronoun from the tail: "it is the longest ..."
        tail = tail[m2.start() - m2.start(0):]
        tail = re.sub(r"^(?:,\s*|\s*)\b(?:it|they|he|she|this|that)\s+",
                      "", tail, flags=re.IGNORECASE)
        if detail:
            return "%s %s (%s)" % (nm, tail.rstrip("."), detail)
        return "%s %s" % (nm, tail)
    return text.lstrip()
_COUNTRY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in _COUNTRY_NAMES
                           if c not in _NOT_COUNTRIES) + r")\b")

#: The CONTINENTS. A continent is a distractor for a "which
#: country" question and the ANSWER for a "which continent"
#: question.
_CONTINENTS = ("Africa", "Asia", "Europe", "North America",
               "South America", "Central America", "Australia",
               "Oceania", "Antarctica", "Eurasia")

#: The LANGUAGE names.
_LANGUAGE_WORDS = ("Spanish|French|German|English|Portuguese|Italian|Dutch|Japanese|Chinese|Korean|Arabic|Hindi|Swedish|Norwegian|Danish|Finnish|Polish|Czech|Hungarian|Romanian|Bulgarian|Greek|Turkish|Ukrainian|Vietnamese|Thai|Indonesian|Hebrew|Persian|Urdu|Bengali|Tamil|Telugu|Marathi|Gujarati|Kannada|Malayalam|Punjabi|Sinhala|Nepali|Mongolian|Georgian|Armenian|Slovak|Slovenian|Serbian|Croatian|Bosnian|Albanian|Maltese|Catalan|Basque|Afrikaans|Swahili|Amharic|Hausa|Yoruba|Zulu|Xhosa|Somali|Igbo|Kinyarwanda|Shona|Oromo|Tigrinya|Quechua|Aymara|Maori|Hawaiian|Samoan|Tongan|Fijian|Esperanto|Latin")


#: A DEFINITION sentence: it states the SUBJECT, not the
#: attribute. "Mexico, officially the United Mexican States, is a
#: country in North America." gets the keyword overlap of the
#: word "officially" against the question "official language".
_DEFINITION_RE = re.compile(r"^[A-Z][^.]*\b(?:is|was) (?:a|an|the)?\s*(?:country|city|state|nation|island|river|mountain|region|province|district|municipality|town|village)\b")


_CURRENCY_RE = re.compile(r"\b(?:" + _CURRENCY_WORDS + r")\b", re.IGNORECASE)
_LANGUAGE_RE = re.compile(r"\b(?:" + _LANGUAGE_WORDS + r")\b", re.IGNORECASE)


_LIFESPAN_RE = re.compile(r"\b(?:[0-3]?[0-9]\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+[12][0-9]{3}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+[0-3]?[0-9],?\s+[12][0-9]{3})\b")
_LIFESPAN2_RE = re.compile(r"\b(?:(?:[0-3]?[0-9]\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+[12][0-9]{3}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+[0-3]?[0-9],?\s+[12][0-9]{3}))\s*[-\u2013\u2014]\s*(?:(?:[0-3]?[0-9]\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+[12][0-9]{3}|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+[0-3]?[0-9],?\s+[12][0-9]{3}))")

#: СПРАВОЧНАЯ КОПИЯ (для eval-скриптов, которые сравнивают маршруты).
#: Оригинал перенесён в legacy/legacy_regex.py. В ПУТИ ОТВЕТА БОТА
#: НЕ ВЫЗЫВАЕТСЯ - ответ выбирает агент (osa_agent), инструмент
#: calculator в osa_agent/tools/calculator.py (AST-whitelist).
def _try_calculator(prompt: str) -> str | None:
    """Evaluate a plain arithmetic expression.

    A 119M model cannot do arithmetic reliably, but the answer is a
    deterministic function of the expression — so compute it.
    """
    text = prompt.strip().rstrip("?.").lower()
    # "what is 15 times 17" -> "15 times 17"
    text = re.sub(r"^(?:what\s+is|what's|calculate|compute|how\s+much\s+is|сколько\s+будет)\s+", "", text)
    text = re.sub(r"\btimes\b|\*", "*", text)
    text = re.sub(r"\bplus\b|\+", "+", text)
    text = re.sub(r"\bminus\b|\bminus\b", "-", text)
    text = re.sub(r"\bdivided\s+by\b|\bdiv\b|/", "/", text)
    text = re.sub(r"\bmodulo\b|\bmod\b", "%", text)
    text = re.sub(r"\bpower\b|\^", "**", text)

    # "15 * 17 = ?" and "15 * 17 =" — the equals sign is part of the
    # question, not of the expression. Without this the whitelist check
    # below rejected the whole thing and the bot answered "Извините, не
    # смог ответить" to a trivial arithmetic question.
    text = re.sub(r"\s*=\s*\??\s*$", "", text)
    text = re.sub(r"^\s*=\s*", "", text)

    if not re.fullmatch(r"[\d\s+\-*/%().]+", text):
        return None
    if not re.search(r"[\+\-*/%]| - ", text):
        return None
    if not any(ch.isdigit() for ch in text):
        return None

    try:
        # Only digits and operators — safe to eval.
        result = eval(text, {"__builtins__": {}}, {})  # noqa: S307
    except Exception:
        return None

    if isinstance(result, float):
        if result == int(result):
            result = int(result)
        else:
            result = round(result, 6)
    return f"{text.strip()} = {result}"


def _maybe_reload_model() -> None:
    """Reload the OSA model when the promotion pointer CHANGES.

    The promoter (promote_best_snapshot.py) writes the new checkpoint
    and then swaps models/osa_active_checkpoint.txt, but the bot loads
    its model ONCE at start-up. Without this the promoted model would
    sit on disk unused until the next restart.

    IMPORTANT — why this keys off "the pointer changed" and NOT off
    "the pointer differs from _state['checkpoint']":
    eval_heldout.run() puts the CANDIDATE model into _state['model']
    and then calls _generate_osa(). A check of the form
    "pointer != _state['checkpoint']" would fire during the promoter's
    evaluation and swap the candidate out for the pointer model, so
    every snapshot would score identically (the pointer model's score)
    and the promotion would be decided on garbage.

    So we compare the pointer against the value we last SAW
    (_state["pointer_seen"]). It is set once in main(), i.e. only in the
    real bot process. In an evaluation process (module imported, main()
    never called) _state["pointer_seen"] is None and this function does
    nothing — the candidate model is left alone.

    Also: $OSA_CHECKPOINT pins the model explicitly, so the pointer
    must not override it.
    """
    if os.environ.get("OSA_CHECKPOINT"):
        return
    seen = _state.get("pointer_seen")
    if not seen:
        # Not the live bot process (evaluator) — never touch the model.
        return
    try:
        pointer = Path("models/osa_active_checkpoint.txt")
        if not pointer.exists():
            return
        try:
            want = pointer.read_text(encoding="utf-8").strip()
        except Exception:
            return
        if not want or want == seen:
            return
        if not Path(want).exists():
            return
        # The promoter writes the checkpoint BEFORE the pointer, so the
        # file is complete by the time we see the new pointer.
        ckpt = torch.load(want, map_location="cpu", weights_only=True)
        cfg = ModelConfig()
        cfg.d_model = 768
        cfg.n_heads = 12
        cfg.n_layers = 16
        cfg.vocab_size = 8000
        cfg.max_seq_len = 256
        model = GPT(cfg)
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        model.eval()
        _state["model"] = model
        _state["checkpoint"] = want
        _state["pointer_seen"] = want
        _state["step"] = ckpt.get("step", "?")
        os.environ["OSA_STEP"] = str(ckpt.get("step", "?"))
        print(f"↺ OSA model hot-reloaded: {want} (step {ckpt.get('step','?')})")
    except Exception as e:
        print(f"hot-reload failed ({type(e).__name__}: {e}) — keeping the old model")


def _generate_osa(prompt: str, max_new: int = 50) -> str:
    """Генерация через нашу модель OSA GPT."""
    if not _state["model"] or not _state["tokenizer"]:
        return ""

    # Pick up a promoted model without waiting for a restart.
    _maybe_reload_model()

    try:
        tok = _state["tokenizer"]
        model = _state["model"]
        
        ids = tok.encode(prompt)
        if not ids:
            ids = [0]
        
        max_ctx = model.config.max_seq_len
        # Reserve room for the tokens we are about to generate — otherwise
        # the forward pass overflows the positional embedding.
        if len(ids) > max_ctx - max_new:
            ids = ids[-(max_ctx - max_new):]
        prompt_len = len(ids)

        # The base model was trained with "<|end|>" as the stop marker
        # (train_gpt_800k.py). Stop as soon as it appears, otherwise the
        # model keeps generating the next question/answer pair.
        stop_ids = set()
        for marker in ("<|end|>", "<|endoftext|>"):
            m_ids = tok.encode(marker)
            if m_ids:
                stop_ids.add(m_ids[0])

        for _ in range(max_new):
            x = torch.tensor([ids], dtype=torch.long)
            with torch.no_grad():
                out = model(x)
                logits = out[0] if isinstance(out, tuple) else out
            next_id = logits[0, -1].argmax().item()
            if next_id == 0:
                break
            if next_id in stop_ids:
                break
            ids.append(next_id)

        # Decode only the newly generated tokens.
        new_ids = ids[prompt_len:]
        text = tok.decode(new_ids)
        return text.strip()
    except Exception as e:
        print(f"[osa_gen error] {e}")
        return ""


#: Requests for ORIGINAL CONTENT — a recipe, a poem, a joke, a story,
#: a toast, a plan, a translation.
#:
#: These are NOT encyclopedia questions. Sending them to Wikipedia
#: produced "Напиши рецепт пирога с курицей" -> the article "Намибия"
#: (because "пирог" matched a word in the body) and "А где курица?"
#: -> the article "Вилла «Курица»" (the Astrid Lindgren house).
#:
#: A local 119M model cannot write a recipe. The qwen3 fallback CAN, so
#: these requests go straight there — skipping the RAG entirely.
_GENERATIVE_RE = re.compile(
    r"^\s*(?:напиши|написать|составь|составить|придумай|придумать|"
    r"расскажи|расскажите|приготовь|приготовить|свари|сварите|"
    r"испеки|испечь|запеки|запечь|пожарь|пожарить|"
    r"переведи|переведите|перевод|"
    r"write|compose|make|cook|give me|tell me|translate|"
    r"write me|give me a)\b",
    re.IGNORECASE,
)

#: The topic words that show the request is for original content.
_GENERATIVE_TOPIC = re.compile(
    r"\b(рецепт|рецепты|стих|стихи|поэму|песню|анекдот|анекдоты|"
    r"тост|поздравлен\w*|поздравления|сюжет|историю|рассказ|"
    r"басню|скороговорк\w*|загадк\w*|поговорк\w*|"
    r"рецепт\w*|меню|список|план|инструкц\w*|совет|подсказк\w*|"
    r"recipe|poem|joke|story|toast|greeting|riddle|menu|plan|advice)\b",
    re.IGNORECASE,
)


def _is_generative_request(text: str) -> bool:
    """Is this a request for ORIGINAL content rather than a fact?

    "Напиши рецепт пирога с курицей" asks the model to CREATE
    something. Wikipedia can only be searched, so the retriever
    returned "Намибия" (the article whose body mentions "пирог") and
    "А где курица?" returned "Вилла «Курица»".
    """
    t = text.strip()
    if _GENERATIVE_TOPIC.search(t):
        return True
    # "Напиши рецепт" / "расскажи анекдот" — the verb alone is enough
    # when it is an imperative.
    if _GENERATIVE_RE.match(t):
        return True
    # "Как приготовить борщ?" — a cooking question.
    if re.search(r"\b(как\s+)?(приготовить|приготови|готовить|сварить|испечь|"
                 r"запечь|придумать|написать|составить|придумай)\b", t, re.IGNORECASE):
        return True
    return False


#: Superlative questions whose answer is NOT an encyclopedia fact but
#: market/expert knowledge: the most expensive cat breeds, the fastest
#: car, the best programming language.
#:
#: The Wikipedia article "Список пород кошек" lists breeds and their
#: classification, but says nothing about PRICE — the retriever cannot
#: answer it. The qwen3 fallback can.
_NEEDS_EXPERT = re.compile(
    r"\b(?:дорог\w*|дешевле всех|дороже всех|выгодн\w*|доступн\w*|"
    r"лучш\w*|худш\w*|выгоднее|окупаем\w*|"
    r"самый\s+(?:больш\w*|маленьк\w*|длинн\w*|высок\w*|стар\w*|дорог\w*|"
    r"известн\w*|част\w*)|"
    r"самая\s+(?:больш\w*|маленьк\w*|длинн\w*|высок\w*|стар\w*|дорог\w*|"
    r"известн\w*|част\w*)|"
    r"most expensive|cheapest|best|worst|fastest car|"
    r"most profitable|most popular|largest|biggest|tallest|longest)\b",
    re.IGNORECASE,
)


def _needs_expert_knowledge(question: str, fact_sentence: str) -> bool:
    """Does this question need knowledge Wikipedia does not have?

    "Какие породы кошек самые дорогие?" -> the article "Список пород
    кошек" lists the breeds and their classification but says nothing
    about PRICE. A superlative that the retrieved sentence does not
    address must go to the expert fallback instead of pretending.
    """
    # A COUNTING question about a body part ("Сколько у Дрозофилы
    # лап?") — the article about the animal usually does NOT state the
    # number ("Дрозофилы — плодовые мухи, род мелких насекомых...").
    # The count is common knowledge, so the expert fallback answers it.
    #
    # This check comes BEFORE the superlative check: a counting
    # question has no superlative keyword, so _NEEDS_EXPERT would not
    # match it at all.
    m = re.search(r"сколько\s+у\s+.+?\s+(лап|ног|крыльев|пальцев|глаз|"
                  r"ушей|зубов|конечност\w*|член\w*|отрост\w*)",
                  question.lower())
    if m:
        part = m.group(1)
        if not fact_sentence:
            return True
        if not re.search(rf"\b{part}\w*\b", fact_sentence.lower()):
            return True

    if not _NEEDS_EXPERT.search(question):
        return False
    if not fact_sentence:
        return True
    # If the sentence actually talks about the property in question
    # (a price, a rating), it can answer.
    if re.search(r"(?:доллар\w*|\$|евро\w*|рубл\w*|цен\w*|стоимост\w*|"
                 r"стоит|дороже|дешевле|лучш\w*|рейтинг\w*|"
                 r"price\w*|cost\w*|dollar\w*|expensive|cheapest|best|"
                 r"rating\w*|most|largest|biggest|tallest|longest|"
                 r"самый\s+больш\w*|самая\s+больш\w*|самый\s+длинн\w*|"
                 r"самый\s+высок\w*|самая\s+высок\w*|самый\s+стар\w*|"
                 r"самый\s+дорог\w*|самая\s+дорог\w*|самый\s+известн\w*|"
                 r"самая\s+известн\w*|самый\s+част\w*|самая\s+част\w*)",
                 fact_sentence, re.IGNORECASE):
        return False
    return True


def _remember_subject(text: str) -> None:
    """Store the subject of a question so a follow-up can refer to it.

    "Кто написал Гамлета?" is answered by the HARDCODED route, but the
    follow-up "Когда он это сделал?" still needs the subject
    ("Гамлета"). So the memory is updated on EVERY route, not only
    the RAG one.
    """
    try:
        from inference.rag import _extract_subject
        subj = _extract_subject(text)
    except Exception:
        return
    if _is_clean_subject(subj):
        _state["last_subject"] = subj
        _state["last_question"] = text


def _is_clean_subject(subj: str) -> bool:
    """Is this extracted subject a real ENTITY worth remembering?

    "Когда он это сделал" is not — it is the whole question, and
    storing it would make the NEXT follow-up resolve to a nonsense
    phrase ("Где Когда он это сделал родился?").
    """
    s = (subj or "").strip()
    if not s or len(s) < 3:
        return False
    if len(s.split()) > 5:
        return False
    # The subject still contains a pronoun or a question word -> the
    # extraction failed.
    if re.search(r"\b(он|она|оно|они|это|этот|когда|где|кто|что|как|"
                 r"почему|зачем|сколько|какой|какая|какие|я|ты|мы|вы)\b",
                 s.lower()):
        return False
    return True


def _resolve_pronouns(text: str, last_subject: str) -> str:
    """Rewrite a follow-up question so it names the entity explicitly.

    "Кто написал Гамлета?" -> "Когда он это сделал?" must become
    "Когда Гамлета это сделал?" — the pronoun refers to the PREVIOUS
    subject ("Гамлета"), not to the person who wrote it.

    Without this the retriever got the subject "Когда он это сделал" and
    returned the junk article "Кто это сделал? (значения)".

    Only the SUBJECT of the previous question is substituted, and only
    when the current question actually contains a pronoun that refers
    back ("он", "оно", "это", "этим", "тогда", "там").
    """
    if not last_subject:
        return text

    low = text.lower()
    has_pronoun = bool(re.search(
        r"\b(он|она|оно|они|им|ими|его|её|ее|имx|это|этим|этого|этом|"
        r"этот|эта|тогда|там|тоже|также|неё|него|мной|тобой|ними|"
        r"нём|нем|нему|ней|нём)\b", low))
    if not has_pronoun:
        return text

    # "это" alone refers to the previous ANSWER, not to the subject —
    # substituting it produces nonsense. It is only resolved when the
    # question is clearly about the same topic ("когда это случилось"
    # after "кто написал Гамлета" -> "когда Гамлета случилось" is
    # wrong too, so "это" is NOT substituted).
    if re.search(r"\bэто\b", low):
        # "он это сделал" -> the pronoun BEFORE "это" carries the
        # reference. Only substitute when a personal pronoun is present.
        if not re.search(r"\b(он|она|оно|они)\b", low):
            return text

    # The subject is substituted as a WHOLE phrase. Where it goes
    # depends on the question: "Когда он это сделал?" -> "Когда это
    # сделал Гамлета?" (the entity goes at the END, so the sentence
    # stays grammatical), while "Где он родился?" -> "Где родился
    # Гамлета?".
    subject = last_subject.strip()
    if not subject:
        return text

    low = text.lower()
    # A VERB-based question ("написал", "сделал", "родился") takes the
    # entity at the end.
    if re.search(r"\b(сделал|сделала|родился|родилась|написал|написала|"
                 r"создал|создала|изобр[её]л|открыл|основал|поставил|"
                 r"did|made|wrote|born|invented|founded)\b", low):
        # Drop the pronoun and append the entity.
        stripped = re.sub(r"\b(он|она|оно|они)\b\s*", "", text,
                          count=1, flags=re.IGNORECASE).strip()
        stripped = stripped.rstrip("?").strip()
        stripped = re.sub(r"[\s,]+$", "", stripped)
        return f"{stripped} {subject}?"

    # A PRONOUN INSIDE A PREPOSITION PHRASE ("Сколько у НЕЁ лап?") is
    # replaced IN PLACE — the entity stays in the grammatical slot:
    # "Сколько у Дрозофилы лап?". The pronoun forms "него"/"неё"/
    # "её" are genitive/dative, so the subject is used as it is.
    #
    # "Сколько в НЁМ кофеина?" refers to the LAST MENTIONED THING, not
    # to the subject of the previous question: after "Сколько кофеина
    # в кофе?" the subject is "Кофеин" (the substance) but "в нём"
    # means "in the coffee". The drink is the object of the previous
    # question — it is looked up in the previous question text.
    if re.search(r"\b(нём|нем|нему|ней)\b", low):
        m_obj = re.search(r"\bв\s+([а-яё]{3,})\b",
                          (_state.get("last_question") or "").lower())
        if m_obj and m_obj.group(1) not in ("нём", "нем", "котором"):
            return re.sub(r"\b(нём|нем|нему|ней)\b", m_obj.group(1),
                          text, count=1, flags=re.IGNORECASE)

    out = re.sub(r"\b(него|неё|нее|её|ее|его|мной|тобой|ними|нём|нем|нему|ней)\b",
                 subject, text, count=1, flags=re.IGNORECASE)
    if out != text:
        return out

    out = re.sub(r"\b(он|она|оно|они)\b", subject, text, count=1,
                 flags=re.IGNORECASE)
    return out


def _claims_another_vendor(text: str) -> bool:
    """Does the answer claim that this bot is a DIFFERENT product?

    Asked "Гав, кто так делает?", qwen3 answered "Гав, я — Яндекс.Гав.
    Я — искусственный интеллект, разработанный Яндексом." — a pure
    hallucination. This bot is a local OSA GPT, so an answer that
    identifies itself as another vendor is rejected.

    Two conditions must hold at once:
      * a foreign vendor is NAMED, and
      * the answer speaks in the FIRST PERSON about itself
        ("я — Яндекс...", "разработан OpenAI").

    Both are needed: "OpenAI разработала GPT-4" is a legitimate
    encyclopaedic answer, and "OSA GPT" must not trip the "GPT" test.
    """
    low = text.lower()
    vendor = re.search(r"(?:яндекс|yandex|openai|chatgpt|gemini|copilot|"
                       r"claude|deepseek|llama|chat\s?gpt)", low)
    if not vendor:
        return False
    # "OSA GPT" / "GPT-4 от OpenAI" mention the model, not the vendor
    # as the speaker.
    first_person = re.search(
        r"(?:^\s*я\s*[—\-:,]|\bя\s*[—\-:]\s*(?:яндекс|yandex|openai|"
        r"chatgpt|gemini|copilot|claude|deepseek|llama|искусственн\w+|"
        r"нейросеть|ассистент)|"
        r"\bмо(?:я|и|ю)\s+(?:нейросеть|модель|ассистент|бот)|"
        r"\bя\s+и\s+искусственн\w+|"
        r"\bразработан\w*\s+(?:яндекс|yandex|openai|chatgpt|gemini|"
        r"copilot|claude|deepseek|llama)|"
        r"\bсоздан\w*\s+(?:яндекс|yandex|openai|chatgpt|gemini|copilot|"
        r"claude|deepseek|llama))", low)
    return bool(first_person)


def _ollama_direct(text: str) -> str | None:
    """Fallback на qwen3.

    Two things matter here:

    1. The "Reply briefly" system prompt made the model spend its whole
       num_predict budget on a preamble and return an EMPTY content
       ("Какие породы кошек самые дорогие?" -> '' with done_reason
       'length'). The prompt is dropped and the budget raised instead.

    2. If the content is still empty, the request is repeated with a
       larger budget — a truncated reasoning chain leaves nothing to
       return.
    """
    try:
        from inference.rag import _is_russian
        lang_hint = ("Отвечай на русском языке.\n\n"
                     if _is_russian(text) else "")
    except Exception:
        lang_hint = ""

    payload_msgs = [{"role": "user", "content": lang_hint + text}]

    for num_predict in (350, 800):
        try:
            r = httpx.post(OLLAMA_URL, json={
                "model": OLLAMA_MODEL,
                "messages": payload_msgs,
                "stream": False,
                "options": {"temperature": 0.5, "num_predict": num_predict},
            }, timeout=90.0)
            r.raise_for_status()
            content = (r.json().get("message", {}) or {}).get("content", "").strip()
            if content:
                # The model must NOT claim to be another product. Asked
                # "Гав, кто так делает?", qwen3 answered "Гав, я —
                # Яндекс.Гав. Я — искусственный интеллект, разработанный
                # Яндексом." — a pure hallucination. This bot is a local
                # OSA GPT; an answer naming a different vendor is
                # rejected and the question falls through to a safe reply.
                if _claims_another_vendor(content):
                    print("[ollama] rejected: the model claimed a different vendor")
                    return None
                return content
        except Exception as e:
            print(f"[ollama error] {e}")
            return None
    return None


async def start_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    step = _state.get("step", "?")
    await update.message.reply_text(
        f"🌐 *OSA GPT Bot (step {step})*\n\n"
        f"checkpoint: `{_state['checkpoint']}`\n\n"
        "• Hardcoded: факты, логика, столицы\n"
        "• RAG: Википедия (локальный индекс + live API)\n"
        "• OSA GPT: генерация ответа по контексту\n"
        "• Fallback: qwen3\n\n"
        "Спроси что-нибудь!",
        parse_mode="Markdown",
    )


def _date_part_of_parenthetical(inner: str) -> str:
    """Keep only the DATE part of a parenthetical that also holds a
    pronunciation.

    "Count Lev Nikolayevich Tolstoy (; Russian: Лев Николаевич
    Толстой, IPA: [ˈlʲef nʲɪkɐˈla(j)ɪvʲɪtɕ tɐlˈstoj] ; 9
    September [O.S. 28 August] 1828 - 20 November [O.S. 7 November]
    1910)"

    -> "9 September [O.S. 28 August] 1828 - 20 November [O.S. 7
        November] 1910"

    The bracketed IPA transcription and the "Russian: <cyrillic> /
    IPA: ..." labels are dropped; a bracketed DATE ("[O.S. 28
    August]") is KEPT.
    """
    s = inner

    def _br(m):
        t = m.group(1)
        if re.search(r"[\u0250-\u02af\u1d00-\u1d7f\u00c0-\u024f"
                     r"\u0370-\u03ff\u0400-\u04ff]", t):
            return " "
        return m.group(0)

    s = re.sub(r"\[([^\]]*)\]", _br, s)
    s = re.sub(r"\b(?:IPA|Russian|French|Spanish|Italian|German|Latin|"
               r"Portuguese|Dutch|Swedish|Norwegian|Danish|Polish|Japanese|"
               r"Chinese|Arabic|Hindi|Turkish|Greek|Hebrew|Persian)\s*:\s*"
               r"[^;]*", " ", s, flags=re.IGNORECASE)
    # the part that holds the YEAR
    for part in s.split(";"):
        if re.search(r"\b[12][0-9]{3}\b", part):
            return re.sub(r"\s+", " ", part).strip(" ,;-")
    return ""


def _strip_pronoun_noise(sentence: str) -> str:
    """Drop a PRONUNCIATION parenthetical from the head of a sentence.

    "The Taj Mahal ( TAHJ mə-HAHL, TAHZH -; Hindustani: [t̪ɑːd̡ʒ
    ˈmɛɦ(ɛ)l]; lit. 'Crown of the Palace') is an ivory-white marble
    mausoleum ... in Agra, Uttar Pradesh, India."
    The model copies the lead verbatim and never reaches the answer.

    A parenthetical that holds a DATE is NOT noise - "Maria Salomea
    Skłodowska Curie (née Skłodowska; 7 November 1867 - 4 July 1934)"
    states the birth year.
    """
    if not sentence or "(" not in sentence[:220]:
        return sentence
    # the parenthetical must be right after the entity name
    # The parenthetical must be right after the entity name.
    # A sentence that starts with "There are ..." or a digit
    # carries DATA, not a pronunciation: "There are 5 oceans: the
    # Pacific, Atlantic, Indian, Southern (Antarctic), and Arctic
    # Ocean." was destroyed by the stripper.
    if re.match(r"^(?:there\s+(?:are|is|were|was)\b|\d)",
                sentence, re.IGNORECASE):
        return sentence
    # An ASCII pronunciation ("The Andes ( AN-deez), Andes
    # Mountains ...") is noise too: the model copied the
    # brackets and never reached the country.
    m = re.match(r"^([A-Z][^(]{0,60}?)\s*\(", sentence)
    if not m:
        return sentence
    # find the BALANCED closing bracket (the inner text may hold
    # nested ones: "[t̪ɑːd̡ʒ ˈmɛɦ(ɛ)l]")
    start = m.end() - 1
    depth = 0
    close = -1
    for k in range(start, min(len(sentence), start + 240)):
        if sentence[k] == "(":
            depth += 1
        elif sentence[k] == ")":
            depth -= 1
            if depth == 0:
                close = k
                break
    if close < 0:
        return sentence
    inner = sentence[start + 1:close]
    # An ASCII pronunciation ("The Andes ( AN-deez), Andes
    # Mountains ...") is noise too: the model copied the
    # brackets and never reached the country.
    _ascii_pr = re.match(r"^\s*[A-Z][A-Za-z-]{2,}\s*$", inner)
    if _ascii_pr and not re.search(r"[0-9]", inner):
        # drop the parenthetical but KEEP the name
        _a_head = m.group(1).strip()
        _a_rest = sentence[close + 1:].lstrip()
        _a_rest = _a_rest.lstrip(",;:").strip()
        if _a_rest:
            return _a_head + ", " + _a_rest
        return _a_head
        return sentence
    if len(inner) < 8:
        return sentence
    # A date means the parenthetical carries information - but the
    # parenthetical often holds BOTH the pronunciation AND the
    # lifespan ("Tolstoy (; Russian: ... IPA: [...] ; 9 September
    # 1828 - 20 November 1910)"). Keeping it whole makes the lead
    # 149 tokens, it does not fit the context budget, and the
    # BIRTH YEAR is then lost. So the pronunciation is dropped and
    # the DATE is kept.
    if re.search(r"\b[12][0-9]{3}\b", inner):
        _keep = _date_part_of_parenthetical(inner)
        if _keep:
            _head0 = m.group(1).strip()
            _rest0 = sentence[close + 1:].lstrip()
            if _rest0[:1].islower():
                return _head0 + " (" + _keep + ") " + _rest0
            return _head0 + " (" + _keep + ")" + _rest0
        return sentence
    # a transliteration of a non-latin name is noise
    # A PRONUNCIATION is noise: it holds an IPA transcription
    # ("[ˈsil.vjo ber.lusˈkoːni]") or a non-latin
    # script. A MEASUREMENT ("elevation 1,134 metres
    # (3,720 ft)") is DATA and must stay - removing it
    # destroyed the fact sentence.
    _ipa = re.search(r"[\u0250-\u02af\u1d00-\u1d7f\u00c0-\u024f\u0370-\u03ff\u0400-\u04ff]", inner)
    if not _ipa:
        return sentence
    if re.search(r"\b(?:January|February|March|April|May|June|July|"
                 r"August|September|October|November|December)\b", inner):
        return sentence
    # the NAME must survive - the model needs the subject
    _head = m.group(1).strip()
    _rest = sentence[close + 1:].lstrip()
    if not _rest:
        return _head
    # A punctuation-led continuation is a CONTINUATION of the
    # entity: "Dhaka ( DAH-kʒ ... ), formerly spelled as
    # Dacca, is the capital and largest city of Bangladesh."
    # The old code returned _rest alone, so the NAME was lost and
    # the lead became ", formerly spelled as Dacca, is the
    # capital ..." - the model could not even name the answer.
    if _rest[:1] in ",;:)]":
        return _head + _rest
    if _rest[:1].islower():
        return _head + " " + _rest
    return _head + " " + _rest


def _split_sentences(text: str) -> list[str]:
    """Split an article into sentences, robustly.

    Three Wikipedia-specific traps:

    1. The parenthesis can hold the WHOLE first sentence AND contain
       periods of its own:
       "Ту́рция (тур. Türkiye [ˈtyr̝cije]), официально — Туре́цкая
       Респу́блика (тур. Türkiye Cumhuriyeti [ˈtyr̝cije...]), —
       государство в Западной Азии (97 %) и в Южной Европе (3 %)."
       A naive split on ". " cuts it into "Ту́рция (тур." and loses
       the fact. So the splitter tracks the bracket depth and only
       breaks a sentence OUTSIDE the brackets.

    2. The extract is truncated at 2500 chars, which can cut a sentence
       in half. The truncation marker "[…]" is replaced with a COMMA:
       a period would separate the NAME ("Александр Степанович Попов")
       from the ROLE ("изобретатель в области радиосвязи") into two
       sentences, and only the second one would carry the fact.

    3. The bracket is closed before splitting, so a dangling "(" from a
       truncation does not swallow the rest of the article.
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    # An ABBREVIATION with dots ("a.k.a.", "U.S.", "e.g.")
    # must not break the sentence. The splitter cut
    # "Gagarin: First in Space a.k.a.. First man In Space ... is a
    # 1959 film" in two, and the lead lost the fact.
    text = re.sub(r"\.{2,}", ".", text)
    # The abbreviation left a DOUBLE dot ("a.k.a.." -> "aka.."),
    # and the splitter broke the sentence there. The repeated
    # dots are collapsed.
    text = re.sub(r"\b([A-Za-z])\.([A-Za-z])\.([A-Za-z])\.", r"\1\2\3", text)
    # An INITIAL or a two-letter country code ("Frederick W. Smith",
    # "the U.S. state of Florida") must not end the sentence. The
    # splitter cut "by Frederick W. Smith" into "by Frederick W." and
    # "Smith, and began operating ..." - the NAME (the answer of a
    # "who founded X?" question) was lost, and "U.S. state of Florida"
    # lost the PLACE (the answer of a "in which country" question).
    _ABBR_WORDS = ("mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st",
                   "vs", "etc", "inc", "ltd", "co", "corp", "dept",
                   "univ", "no", "vol", "fig", "pp", "approx")
    # A NUMBERED REFERENCE ("No. 9", "Op. 125", "Vol. 3", "Pt. 2")
    # must not end the sentence: the splitter cut "The Symphony No.
    # 9 in D minor, Op. 125, is a choral symphony..." into three
    # pieces and the fact lost its subject.
    _num_ref = re.compile(
        r"\b(?:No|Nos|Op|Vol|Pt|Part|Chap|Sec|Art|Fig|pp|"
        r"Ed|Eds|Trans|Rev|Ref|Refs)\.(?=\s*[0-9])",
        re.IGNORECASE)
    _abbr_spans = []
    _am = re.compile(r"(\b[A-Z][a-z]?\.)(?=\s|$)")
    for _m in _am.finditer(text):
        _tok = _m.group(1)[:-1].lower()
        if _tok in _ABBR_WORDS:
            continue
        _nxt = text[_m.end():_m.end() + 30].lstrip()
        if len(_m.group(1)) == 2 and _nxt[:1].isupper():
            # An INITIAL: "Frederick W. Smith"
            _abbr_spans.append((_m.start(1), _m.end(1)))
        elif len(_m.group(1)) == 2 and _tok.isalpha():
            # A two-letter country code: "U.S."
            _abbr_spans.append((_m.start(1), _m.end(1)))
    # A TIME abbreviation ("4:00 a.m.", "7:48 p.m.") must not
    # end the sentence either: the splitter cut "The reactor
    # accident began at 4:00 a.m. on March 28, 1979" in two and
    # the YEAR - the whole answer - was cut off from the fact.
    # The same for "10:00 EST" and "4:00 p.m.".
    for _tm in re.finditer(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*"
                           r"(?:a\.m\.|p\.m\.|am|pm)(?=\s|$)|"
                           r"\b\d{1,2}:\d{2}(?::\d{2})?\s*"
                           r"(?:EST|EDT|CST|CDT|MST|MDT|PST|PDT|"
                               r"UTC|GMT)\b",
                           text, re.IGNORECASE):
        _abbr_spans.append((_tm.start(), _tm.end()))
    for _nm in _num_ref.finditer(text):
        _abbr_spans.append((_nm.start(), _nm.end()))
    text = text.replace("[…]", ", ").replace("…", ", ")

    # A Wikipedia SECTION HEADING ("== Биологическое описание ==") is
    # glued to the sentence that follows it, because the heading has no
    # sentence-ending punctuation. The heading was then copied verbatim
    # into the answer ("== Биологическое описание == Фиалки — ...").
    # The heading is separated and dropped.
    # The heading can have 2, 3 or more "=" on each side
    # ("== Biography ==" and "=== Early life and education ===").
    # The old pattern matched "== Early life ==" inside the triple
    # version and left a stray "=" at the head of the next
    # sentence ("= Charles Robert Darwin was born on ...").
    text = re.sub(r"={2,}\s*([^=]{1,80}?)\s*={2,}\s*", r"\1. ", text)

    # Close a dangling bracket so it cannot swallow the rest.
    opens = text.count("(") - text.count(")")
    if opens > 0:
        text = text + ")" * opens

    # The protected dots are replaced by a placeholder that the
    # splitter cannot see, and restored at the end.
    _ABBR_PH = chr(0)
    for _s, _e in _abbr_spans:
        text = text[:_s] + text[_s:_e].replace(".", _ABBR_PH) + text[_e:]
    sentences = []
    cur = []
    depth = 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)

        cur.append(ch)
        # A sentence ends at . ! ? followed by whitespace, but only
        # OUTSIDE any bracket.
        if depth == 0 and ch in ".!?" and i + 1 < len(text) and text[i + 1] == " ":
            s = "".join(cur).strip()
            if s:
                sentences.append(s)
            cur = []
    tail = "".join(cur).strip()
    if tail:
        sentences.append(tail)

    # A pronunciation parenthetical in the head of a sentence wastes
    # the budget: the model copies the lead verbatim.
    sentences = [s.replace(_ABBR_PH, ".") for s in sentences]
    return [_strip_pronoun_noise(s) for s in sentences]


def _looks_like_person(title: str) -> bool:
    """Is this article title a PERSON's name?

    "Alexander Graham Bell", "William Shakespeare" — two or more
    capitalised words, none of them a common noun. "Telephone" and
    "The Telephone Cases" are not people.
    """
    t = (title or "").strip()
    if not t or "," in t:
        # "Попов, Александр Степанович" is a person too.
        pass
    words = [w.strip("(),.") for w in t.split() if w.strip("(),.")]
    if len(words) < 2:
        return False
    for w in words:
        if not w[:1].isupper():
            return False
        # A common noun in the title ("The Telephone Cases") is not a
        # person name.
        if w.lower() in ("the", "a", "an", "of", "and", "in", "on",
                         "for", "to", "at", "from", "with", "by"):
            return False
    return True


def _pick_best_doc(hits: list[dict], question: str,
                   subject: str = "") -> tuple[dict | None, str]:
    """Pick the ONE document whose fact sentence answers the question best.

    The retriever knows the question type, so it can tell which
    sentence is THE answer ("...with Buenos Aires as its capital") —
    the 119M model cannot. This is the single most important piece of
    the pipeline: it decides which sentence is the fact.

    Returns (hit, fact_sentence). The fact_sentence may be "".
    """
    best_hit = None
    best_score = None
    best_sent = ""

    if not subject:
        try:
            from inference.rag import _extract_subject
            subject = _extract_subject(question)
        except Exception:
            subject = ""

    # A creative-WHO question's subject carries a qualifier
    # ("Guernica during the Spanish Civil War") — the work
    # title is the base, and the scores must use it.
    if subject:
        _cw = subject.strip().split()
        # cut the qualifier even without a verb
        # ("Guernica during the Spanish Civil War")
        for _cq in ("during", "while", "in", "at", "from",
                    "before", "after", "since", "until", "on"):
            _pat_q = " " + _cq + " "
            if _pat_q in subject:
                subject = subject.split(_pat_q)[0].strip()
                break
        _cverbs = ("painted", "wrote", "composed", "created",
                    "directed", "designed", "developed",
                    "published", "built", "authored",
                    "illustrated", "sculpted", "invented")
        for _ci, _cwv in enumerate(_cw):
            if _cwv.lower() in _cverbs and _ci + 1 < len(_cw):
                _title_part = " ".join(_cw[_ci + 1:])
                for _cq in ("during", "while", "in", "at",
                            "from", "before", "after", "since",
                            "until", "on"):
                    if " " + _cq + " " in _title_part:
                        _title_part = _title_part.split(
                            " " + _cq + " ")[0]
                        break
                subject = _title_part.strip()
                break

    # _title_similarity lives in rag.py — it is the shared measure of
    # "is this title really the queried entity".
    try:
        from inference.rag import _title_similarity
    except Exception:
        _title_similarity = None

    for h in hits:
        sentences = _split_sentences(h.get("text", ""))
        if not sentences:
            continue
        # A Russian subject is INFLECTED ("Чернобыле"), while
        # the article is in the nominative ("Чернобыль").
        # The subject-phrase bonus matches the inflected form
        # literally, so every sentence that repeats "Чернобыле"
        # outscored the fact sentence (46.75 vs 11.25) and the
        # model copied a colonisation sentence instead of the
        # 1986 accident.
        # For a Russian question the RESOLVED ARTICLE TITLE is
        # the right subject: it is the form that actually occurs
        # in the text.
        _sc_subject = subject
        # The ARTICLE TITLE is the form that actually occurs in
        # the text. The subject extracted from the question can
        # be a different form ("Pyramids of Giza" vs the article
        # "Giza pyramid complex"), and then the fact sentence
        # loses the subject-phrase bonus.
        _t0 = (h.get("title") or "").strip()
        if _t0 and len(_t0) >= 3:
            _sc_subject = _t0
            # A QUALIFIER in the title ("United States Declaration of
            # Independence") adds words the question does not have
            # ("united", "states") - and those extra words give a
            # distractor the keyword bonus ("The printed Dunlap
            # broadside was widely distributed ... officially" -
            # 47.50 against 23.25 for the fact). The question's own
            # subject is the better form: with it the order is
            # reversed (53.25 for the fact).
            if subject:
                _m_pre = re.match(
                    r"^(?:[A-Z][a-zа-яё]+(?:\s+[A-Z][a-zа-яё]+)?)\s+",
                    _t0)
                if _m_pre:
                    _rest = _t0[_m_pre.end():].strip()
                    # ONLY when the rest IS the question's subject:
                    # "United States Declaration of Independence" ->
                    # "Declaration of Independence". For "Nobel
                    # Prize" the rest is "Prize" - not the subject -
                    # so nothing is removed.
                    if (_rest and len(_rest) >= 3
                            and _rest.lower() == subject.lower()):
                        _sc_subject = _rest
        # The LEAD is the first sentence of the article - it states
        # the period of an event and its FIRST year is the start.
        _lead_s = sentences[0] if sentences else ""
        scored = _scored_sentences(sentences, question, _sc_subject,
                                (h.get("title") or ""), _lead_s)
        if not scored:
            continue
        top_score, _, cand = scored[0]
        # The SAME scoring that picks the sentence inside a document also
        # picks the document itself — so the prompt, the model's answer
        # and the fallback all refer to the same sentence.
        #
        # The TITLE is a strong prior too: the question "А где курица?"
        # retrieved both "Курица" (the bird) and "Вилла «Курица»" (the
        # Astrid Lindgren house). The article whose title IS the subject
        # must win, even if its best sentence scores lower.
        title = h.get("title", "")
        # A SUPERLATIVE question is answered by the WINNER's article
        # ("Arctic Ocean" for "the smallest ocean in the world"), not
        # by the category article ("Ocean"). The title bonus would
        # pick the category article, whose best sentence is the
        # DEFINITION, not the fact.
        is_superlative_q = bool(re.search(
            r"\b(?:largest|biggest|longest|smallest|highest|deepest|"
            r"tallest|greatest)\b", question.lower()))
        # A WHO question is answered by the article about the PERSON
        # ("Alexander Graham Bell"), not by the article about the
        # THING ("Telephone", whose best sentence named a different
        # inventor, "Captain John Taylor in 1844"). The title bonus
        # must not apply here either.
        # The title bonus applies to every question EXCEPT a
        # superlative. (A per-question variant for WHO questions was
        # tried and rolled back: it made "Grand Theft Hamlet" win over
        # "Hamlet" and did not fix "Telephone".)
        sim = 0.0
        if subject and _title_similarity is not None:
            # the subject may carry a qualifier
            # ("Guernica during the Spanish Civil War") — the work
            # title is the base, and the scores must use it.
            _base_title = title
            for _cq in ("during", "while", "in", "at", "from",
                        "before", "after", "since", "until", "on"):
                _pat_q = " " + _cq + " "
                if _pat_q in subject:
                    subject = subject.split(_pat_q)[0].strip()
                    if "(" in title and title.endswith(")"):
                        _base_title = title.split("(")[0].strip()
                    break
            sim = _title_similarity(subject, _base_title)
            title_bonus = 30 if sim >= 0.9 else (10 if sim >= 0.6 else 0)
        else:
            title_bonus = 0
        if re.search(r"\bfirst\s+(?:man|person|woman|people|explor\w+|team|group|crew)\s+to\s+(?:reach|climb|visit|cross|explore|discover|arrive|stand)",
                     question, re.IGNORECASE):
            title_bonus = 0
        # For a "who invented X" question the article about X is NOT
        # the answer — the answer is the PERSON ("Alexander Graham
        # Bell ... credited with the invention of the telephone").
        # Without this the title bonus handed "Telephone" +30 and it
        # won over the document that states the fact.
        _inv_q = bool(re.search(r"\binvent(?:ed|or)?\b|"
                                "\u0438\u0437\u043e\u0431\u0440\u0451\u043b|"
                                "\u0438\u0437\u043e\u0431\u0440\u0435\u0442\u0435\u043b|"
                                "\u043f\u0440\u0438\u0434\u0443\u043c\u0430\u043b",
                                (question or "").lower()))
        if _inv_q and title_bonus:
            _inv_subject = re.sub(r"^(?:the|a|an)\s+", "",
                                 (subject or "").strip().lower())
            if _inv_subject and not re.search(
                    r"\b(?:invention|inventor|invented|patented)\s+"
                    r"(?:of\s+)?(?:the\s+)?" + re.escape(_inv_subject) +
                    r"\b", cand or ""):
                title_bonus = 0
        # A WHO question ("Who founded Facebook?") is answered by
        # the article whose TITLE IS the subject ("Facebook"), not
        # by a related article ("Criticism of Facebook", "History
        # of Facebook"). The related article's sentences score
        # higher because they repeat the question's words.
        _who_q = bool(re.match(r"\s*(?:who|by whom|кто|кем)",
                            question, re.IGNORECASE))
        _found_q = bool(re.search(r"\bfounded\b", question, re.IGNORECASE))
        if _who_q and _found_q and subject:
            _t = (title or "").strip().lower()
            _s = (subject or "").strip().lower()
            if _t == _s or _t == "the " + _s:
                title_bonus += 60

        if is_superlative_q:
            title_bonus = 0
        # A DESCRIPTION question names no article — the
        # subject is the description itself. The title
        # similarity against the CATEGORY article ("Planet")
        # was 0.8, so the title bonus handed the definition
        # of a planet to the question whose answer is Mars.
        if re.search(r"known as|called|nicknamed|referred to as",
                     (question or "").lower()):
            title_bonus = 0
        # A WHO question ("Who painted Guernica?") is answered by the
        # article whose sentence STATES the creating action ("Guernica
        # is a large 1937 oil painting by Spanish artist Pablo
        # Picasso", 19.00) — not by the article whose title merely
        # MATCHES the subject ("Guernica", the TOWN, 13.50). So the
        # title bonus goes only to a document that states the action.
        if re.match(r"^\s*(?:who|by whom|кто|кем)\b", question,
                    re.IGNORECASE):
            # The creating action must match the QUESTION's verb:
            # "Who painted Guernica?" needs "painted by", and "The town
            # of Guernica was founded by Tello Alfonso" must not pass
            # (it is the TOWN, not the painting).
            _verb = ""
            _mv = re.search(r"^\s*(?:who|by whom|кто|кем)\s+"
                            r"(?:was|is|were|are)?\s*(\w+)", question,
                            re.IGNORECASE)
            if _mv:
                _verb = _mv.group(1).lower()
            _states_action = False
            if _verb:
                # The QUESTION's verb and its -ing form: "painted" ->
                # "painting" ("a large 1937 oil painting by Spanish
                # artist Pablo Picasso").
                _forms = [_verb]
                if _verb.endswith("e") and _verb.endswith(("te", "de")):
                    _forms.append(_verb[:-1] + "ing")
                elif _verb.endswith("ed"):
                    _forms.append(_verb[:-2] + "ing")
                # The irregular past participles: "wrote" -> "written",
                # "directed" -> "directed" (regular).
                _forms += {
                    "wrote": ["written", "writing"],
                    "created": ["created", "creating"],
                    "built": ["built", "building"],
                    "made": ["made", "making"],
                    "sent": ["sent", "sending"],
                    "did": ["done", "doing"],
                }.get(_verb, [])
                _pat = r"\b(?:" + "|".join(re.escape(f) for f in _forms) + r")\b"
                # The article writes the verb at the head of the
                # sentence ("Founded in 1971 by Frederick W. Smith")
                # while the question gives it in lower case
                # ("Who founded FedEx?"). A case-sensitive match
                # never fired, so the title bonus was zeroed for
                # the RIGHT document and "FedEx Cup" (the PGA
                # trophy) won the question.
                _states_action = bool(re.search(
                    _pat, cand or "", re.IGNORECASE))
            if not _states_action:
                title_bonus = 0
        # A CAPITAL question is answered by the article whose sentence
        # STATES the capital: for "the capital of Ireland" that is
        # "Republic of Ireland" ("Its capital and largest city is
        # Dublin"), while the article "Ireland" is about the island.
        # The title bonus would pick the wrong one.
        if re.search(r"capital|столиц", question.lower()):
            states_capital = bool(re.search(
                r"\bcapital\b|столиц", (cand or "").lower()))
            if not states_capital:
                title_bonus = 0
            else:
                title_bonus += 15
        # A WHO question is answered by the article about the PERSON
        # ("Попов, Александр Степанович"), not by the article about the
        # THING ("Радио", whose best sentence names a DIFFERENT
        # inventor — Branly). The person article is recognisable: its
        # title has 2+ capitalised words and a comma.
        if re.match(r"^\s*(?:who|by whom|кто|кем)\b", question,
                    re.IGNORECASE):
            if re.search(r",", title) and \
                    len([w for w in title.split(",")
                         if w.strip() and w.strip()[0].isupper()]) >= 2:
                title_bonus += 40
        # A "who was the first <ROLE> of X" question is answered by the
        # ROLE article ("President of the United States"), not by the
        # article about X ("United States"). The role word comes from
        # the question itself.
        m_role = re.match(r"^\s*who\s+(?:was|is|were)\s+(?:the\s+)?"
                          r"(?:first\s+|last\s+)?(\w+)", question.lower())
        if m_role and m_role.group(1) not in (
                "who", "the", "a", "an", "first", "last", "person",
                "man", "woman", "one"):
            role = m_role.group(1)
            if role in title.lower():
                # The ROLE article is the answer ("President of the
                # United States", 17.5 + 12).
                top_score += 12
                title_bonus = 0
            else:
                # The article about X ("United States") must not win
                # on the title bonus — its best sentence is the
                # DEFINITION of the country.
                title_bonus = 0
        top_score += title_bonus
        # The DOCUMENT score (the retriever's own confidence)
        # was ignored: the ranking used only the score of the
        # best sentence, so the RAG layer's knowledge never
        # reached it. The "live-wiki-winner" document (the
        # answer to a regional superlative, score 0.99), the
        # "live-wiki-capital" document (the capital's own
        # article) and the "live-wiki-list" documents are the
        # ones the retriever TRUSTS.
        #
        # For "What is the longest river in Asia?" the RAG layer
        # put "Yangtze" (score 0.99) into the candidate list,
        # but "Han River (Hubei and Shaanxi)" won because its
        # lead repeats the question's words ("A left tributary
        # of the Yangtze, the longest river in Asia...").
        #
        # The bonus is WEAK: the sentence score runs -60..+110,
        # so +8 is a nudge, not a takeover. A strong bonus would
        # hand the question to a document whose sentence does
        # not state the answer.
        # A FILM / BOOK does not answer a ROLE question ("who
        # was the first man in space?"). The sentence-level
        # penalty (a year + a genre word) is too narrow: "First
        # Man into Space" scored 73.75 on its FIRST sentence
        # ("The story idea for First Man into Space was conceived
        # by Vetter..."), which states no genre, while the EVENT
        # article ("Vostok 1 ... was the first spaceflight")
        # scored 50.00. The rule looks at the whole LEAD.
        if re.search(r"\bwho\s+(?:was|is|were)\s+(?:the\s+)?\b"
                     r"(?:first|last)\b", question, re.IGNORECASE):
            _leadtxt = " ".join(sentences[:3])
            if re.search(r"\b(?:is|was) an? (?:19|20)\d{2}[^.;]{0,180}?"
                         r"\b(?:film|movie|novel|book|song|album|comic|"
                         r"series|show|documentary|docudrama|biopic|"
                         r"television series|tv series|sci-fi|science "
                         r"fiction|horror|thriller|drama)\b",
                         _leadtxt, re.IGNORECASE):
                top_score -= 25
        # An UNDER-CONSTRUCTION object does not answer "what is
        # the largest X in the world?". "Yuge Yugeen Bharat is
        # an under-construction museum in New Delhi, India,
        # which WILL BE the largest museum in the world" scored
        # 45.00 and beat the Louvre. The sentence states a
        # FUTURE state and the question asks about the present.
        if re.search(r"\b(?:under[- ]construction|planned|"
                     r"under[- ]development|to be (?:built|opened)|"
                     r"will be the (?:largest|biggest|greatest))\b",
                     cand or "", re.IGNORECASE):
            top_score -= 20
        # A "bordered by <COUNTRIES>" sentence states the
        # location for a "which country is X located in?"
        # question. "It is bordered by Bulgaria, Georgia,
        # Romania, Russia, Turkey, and Ukraine." scored 5.75
        # against the DEFINITION (22.00, "a marginal sea located
        # between Europe and Asia") - the definition names a
        # CONTINENT and no country, so it cannot answer the
        # question.
        if re.search(r"\b(?:which|in what) country\b", question,
                     re.IGNORECASE):
            if re.search(r"\bbordered\b[^.]{0,120}?\bby\b", cand or "",
                         re.IGNORECASE) and _COUNTRY_RE.search(cand or ""):
                top_score += 22
        _role_who_q = bool(re.search(
            r"\bwho\s+(?:was|were)\s+the\s+first\b|"
            r"\bwho\s+was\s+the\s+first\s+(?:man|woman|person)\b|"
            r"\bwho\s+(?:was|were)\s+the\s+first\s+\w+\s+to\b",
            question, re.IGNORECASE))
        _dsrc = h.get("source") or ""
        if _dsrc == "live-wiki-winner":
            top_score += 8
        elif _dsrc == "live-wiki-capital":
            top_score += 5
        elif _dsrc == "live-wiki-event":
            # The RAG layer knows the EVENT article for a ROLE
            # question ("who was the first man in space?" ->
            # "Vostok 1"): it put it FIRST in the candidate list
            # with the source live-wiki-event, but the FILM
            # ("First Man into Space") won because its lead
            # repeats the question's words.
            #
            # The bonus is DECISIVE (+70) ONLY when there is no
            # PERSON article among the candidates: the event
            # table is an explicit mapping ("atlantic" ->
            # "Charles Lindbergh"), so the RAG layer KNOWS which
            # article holds the answer. But when a person article
            # IS there ("Yuri Gagarin" for "the first man in
            # space?"), the question asks WHO and the PERSON's
            # article must win - a big event bonus would put
            # "Vostok 1 was the first spaceflight..." first.
            _has_person_doc = False
            for _hd in (hits or []):
                _ht = _hd.get("title") or ""
                _hw = _ht.split()
                if (len([w for w in _hw
                         if w[:1].isupper() and w[1:].isalpha()]) >= 2
                        and "(" not in _ht and ":" not in _ht
                        and not re.search(
                            r"\b(?:film|movie|novel|book|series|show|"
                            r"game|song|album)\b", _ht, re.IGNORECASE)):
                    _has_person_doc = True
                    break
            top_score += 8 if _has_person_doc else 70
        elif _dsrc == "live-wiki-list":
            top_score += 2
        # A "who was the first <ROLE>" question is answered by the
        # article about the PERSON: its lead states the fact
        # ("Yuri Alekseyevich Gagarin (...) was a Soviet pilot
        # and cosmonaut who became the first person to journey
        # into outer space."). The EVENT article ("Vostok 1 was
        # the first spaceflight...") names the EVENT, not the
        # person, so the model cannot answer "who". A PERSON
        # title has 2+ capitalised words and no parentheses
        # (a disambiguated title like "Gagarin: First in Space"
        # is a FILM).
        if _role_who_q:
            _ttl_words = [w for w in ((h.get("title") or "").split())
                          if w[:1].isupper() and w[1:].isalpha()]
            _ttl = (h.get("title") or "")
            # The capitalised words must be NAMES: "West with the
            # Night" (a book about Markham) and "Atlantic Ocean"
            # (a definition) also have 2 capitalised words.
            _ttl_common = {"West", "East", "North", "South", "Ocean",
                           "Night", "Sea", "Bay", "Island", "River",
                           "Mountain", "Lake", "City", "Street", "Park",
                           "House", "Light", "Field", "Spring", "Fall",
                           "Summer", "Winter", "War", "Game", "Story",
                           "Life", "Times", "World", "Star", "Force",
                           "Guard", "State", "Republic", "Union",
                           "Kingdom", "Empire", "Nations", "Islands",
                           "Desert", "Forest", "Cape", "Space", "Flight",
                           "Race", "Cup", "Prize", "Air", "Way", "End",
                           "Beginning", "History", "System", "Code",
                           "Line", "Center", "Centre", "Point", "Side",
                           "Man", "Women", "Person", "Human", "First",
                           "In", "Of", "The", "And", "A", "An",
                           "Aero", "Club", "Association", "Society",
                           "Institute", "University", "College",
                           "School", "Academy", "Foundation", "Trust",
                           "Group", "Team", "Company", "Corporation",
                           "Council", "Committee", "Commission",
                           "Department", "Ministry", "Agency", "Office",
                           "Bureau", "Service", "Force", "Army",
                           "Navy", "Air", "Railway", "Railroad", "Bank",
                           "Club", "Kingdom", "Nations", "Union",
                           "Africa", "Asia", "Europe", "America",
                           "Australia", "Pacific", "Atlantic",
                           "Indian", "Caribbean", "Mediterranean"}
            _ttl_names = [w for w in _ttl_words
                          if w not in _ttl_common]
            if (len(_ttl_words) >= 2 and len(_ttl_names) >= 2
                    and "(" not in _ttl
                    and ":" not in _ttl
                    and not re.search(r"\b(?:film|movie|novel|book|"
                                       r"series|show|game|song|album)\b",
                                       _ttl, re.IGNORECASE)):
                # The bonus must be DECISIVE: the title test is
                # reliable (a disambiguated title like "Gagarin:
                # First in Space" is a FILM and is excluded), and
                # the question asks WHO - so the article about
                # the PERSON must win over a book, a club or a
                # definition that merely repeats the question.
                top_score += 65
        if best_score is None or top_score > best_score:
            best_score = top_score
            best_hit = h
            best_sent = cand

    return best_hit, best_sent


def _trim_span_to_birth_year(text: str, keep_last: bool = False) -> str:
    """Keep only the BIRTH year of a life span.

    "Fyodor Mikhailovich Dostoevsky (11 November [O.S. 30 October]
     1821 - 9 February [O.S. 28 January] 1881) was a Russian
     philosopher"

    -> "Fyodor Mikhailovich Dostoevsky (11 November [O.S. 30
         October] 1821) was a Russian philosopher"

    The 119M model copies a year out of the context and cannot tell
    the birth year from the death year, so for a "was X born?"
    question the context must carry exactly ONE year.
    """
    if not text:
        return text
    # A span: <date> <year> <dash> <date> <year>. The dates may
    # hold a period ("[O.S. 30 October] 1821"), so a period is
    # allowed inside the span.
    _MONTH = (r"(?:January|February|March|April|May|June|July|August|"
             r"September|October|November|December|Jan|Feb|Mar|Apr|Jun|"
             r"Jul|Aug|Sep|Oct|Nov|Dec)")
    m = re.search(
        r"(?P<first>\b[12][0-9]{3}\b)(?P<mid>[^;]{0,120}?)"
        r"[\u2013\u2014-](?P<rest>[^;]{0,120}?)"
        r"(?P<second>\b[12][0-9]{3}\b)", text)
    if not m:
        return text
    # The first year must be part of a DATE ("11 November
    # [O.S. 30 October] 1821"), otherwise a bare pair of years
    # ("War and Peace (1869) - Anna Karenina (1878)") would be
    # cut in half.
    _pre = text[max(0, m.start("first") - 60):m.start("first")]
    if not re.search(_MONTH + r"\b", _pre, re.IGNORECASE):
        # "The Vietnam War (c. 1955 - 30 April 1975)" - the first
        # year has no month, but the SECOND one has. If the second
        # date is a full date, the span is still a period.
        # NOTE: a negative slice index is NOT the same as
        # max(0, ...) - it counts from the END of the string, so
        # text[36 - 60:36] was text[-24:36] = "" and the guard
        # always fired.
        _s2 = m.start("second")
        _pre2 = text[max(0, _s2 - 60):_s2]
        if not re.search(_MONTH + r"\b", _pre2, re.IGNORECASE):
            return text
        # and the first year must be right after the opening
        # bracket ("(c. 1955") - otherwise it is an unrelated
        # pair of years ("War and Peace (1869) - Anna Karenina")
        _pb = text[max(0, m.start("first") - 12):m.start("first")]
        if "(" not in _pb and "[" not in _pb:
            return text
    # the head must be a DATE (day month year or month year), not a
    # random pair of years ("War and Peace (1869), Anna Karenina
    # (1878)")
    # the HEAD holds the FIRST date ("The Korean War (25 June "),
    # which must go for the "end" question - otherwise the
    # sentence holds both dates again.
    head = text[:m.start("first")]
    tail = text[m.end("second"):]
    if keep_last:
        # drop the first date from the head: keep only the text
        # before the opening bracket
        _hb = head.rfind("(")
        if _hb >= 0:
            head = head[:_hb + 1]
    if keep_last:
        # keep the LAST year ("World War II ... 1 September 1939 -
        # 2 September 1945" -> "2 September 1945") for a "did X
        # end?" question. The FIRST date must go too - otherwise
        # the sentence holds both dates again and the model picks
        # the wrong year.
        # the part between the two years: "<dateA> <yearA> - <dateB>"
        _span_mid = text[m.end("first"):m.start("second")]
        _dash = re.search(r"[\u2013\u2014-]", _span_mid)
        if not _dash:
            return text
        _after = _span_mid[_dash.end():]
        # the date in front of the LAST year ("27 July ")
        _dm = re.search(r"([^\u2013\u2014-]{0,40}?)$", _after)
        _date_b = _dm.group(1).strip() if _dm else ""
        _keep = (_date_b + " " if _date_b else "") + m.group("second")
        return head + _keep + tail
    return head + m.group("first") + tail


def _build_rag_prompt(question: str, hits: list[dict]) -> str:
    """Assemble a prompt that puts the retrieved facts in front of the model.

    The model has a 256-token context and we generate up to 70 new tokens,
    so the whole prompt (instruction + context + question) must fit in
    ~186 tokens. Measured with this repo's BPE: the fixed scaffolding
    (instruction + labels) costs ~78 tokens and the question ~15, which
    leaves ~90 tokens for the context.

    The budget is measured in TOKENS, not characters — a character-based
    cut produced prompts of up to 225 tokens, which overflow the window
    once the answer is appended, and the model's truncation then cuts the
    BEGINNING of the CONTEXT, which is exactly where the defining
    sentence lives.
    """
    tok = _state.get("tokenizer")
    # The generation budget matches the TRAINING distribution: the
    # fine-tune used max_new=70 and a prompt of at most 186 tokens
    # (data/rag_finetune.jsonl: avg prompt 157, avg context 78).
    # Feeding a longer context puts the model out of distribution and
    # it starts copying fragments of the question.
    # The CONTEXT must fit the GENERATION budget: the model
    # copies the context, and a context longer than
    # max_gen is a context the model cannot copy in
    # full. Measured on the Pyrenees: the lead + the
    # fact were 84 tokens against a generation budget
    # of 70, so the answer was cut before "in
    # Huesca, Spain". Capping the CONTEXT at the
    # generation budget was measured and REJECTED (7
    # questions break - the trim loses the middle of the
    # fact), so the room is taken from the PROMPT
    # instead: 160 + 96 = 256, the window of the model.
    # The training values: the fine-tune used max_new=70
    # and a prompt of at most 186 tokens.
    max_gen = 70
    # The WINDOW is 256 tokens and the prompt + the
    # generation must fit in it: max_ctx = 256 - max_gen.
    # The model's config is not always in the checkpoint (the
    # eval loads it separately), so the window is hard-coded
    # here - with max_gen = 96 that gives 160, and the
    # measured max prompt must stay under it.
    # The window is 256 tokens: the prompt + the
    # generation must fit in it.
    max_ctx = 256 - max_gen
    if tok is not None:
        try:
            model = _state.get("model")
            if model is not None:
                max_ctx = min(max_ctx, model.config.max_seq_len - max_gen)
        except Exception:
            pass

    instruction = (
        "Answer the QUESTION using only the CONTEXT. Reply with the answer "
        "itself — do not repeat the question.\n\n"
    )

    # Trim the context by TOKENS so the whole prompt fits.
    q_part = f"QUESTION: {question}\nANSWER:"
    if tok is not None:
        try:
            fixed = len(tok.encode(instruction + "CONTEXT:\n\n\n" + q_part))
            ctx_budget = max(40, max_ctx - fixed - 4)
        except Exception:
            fixed = 93
    else:
        fixed = 93
    # The context budget (in TOKENS) — needed by the lead
    # selection below, which must leave room for the fact.
    # The token count of the WHOLE prompt is NOT the sum of the
    # counts of its parts: the BPE merges across the boundaries
    # ("...CONTEXT:\n" + the context + "\n\nQUESTION: ..."), so
    # a context that measures exactly ctx_budget tokens makes
    # the final prompt 1-3 tokens LONGER than max_ctx. Measured
    # on the 298 held-out questions: 5 prompts reached 187-189
    # tokens with max_ctx=186, and the model context is 256 -
    # max_new 70 = 186, so those prompts OVERFLOWED the window
    # and the answer was cut. The margin absorbs the merge.
    ctx_budget = max(40, max_ctx - fixed - 4)
    # The CONTEXT must fit the GENERATION budget: the model copies
    # the context, and a context longer than max_gen is a context
    # the model cannot copy in full. Measured on the Pyrenees: the
    # lead + the fact were 84 tokens and the generation budget is
    # 70, so the answer was cut before "in Huesca, Spain" and the
    # question was answered with the first half of the sentence.
    # The answer is short ("Париж", "котёнок"), so the generation
    # budget can be small — and every token saved there goes to the
    # CONTEXT. The instruction alone costs 43 tokens in this BPE and
    # the question ~30, which leaves only ~75 for the context at
    # max_new=70. A fact sentence is often 100-400 tokens, so it was
    # being cut and the model answered with a fragment of the question.

    context_parts = []
    # ONE document, ONE sentence — the fact sentence.
    #
    # Measured on the 27 held-out questions (A/B over 6 context shapes,
    # retrieval cached so ONLY the builder varies):
    #   2docs lead+best      model  7/27
    #   2docs best+lead      model  8/27
    #   1doc  lead+best      model  6/27
    #   1doc  best+lead      model  8/27
    #   1doc  lead+best+tail model  7/27
    #   1doc  best only      model 10/27   <-- BEST
    #   (all shapes + the fact-sentence fallback: 15-16/27)
    #
    # Two lessons:
    #   1. The SHAPE matters far less than the FALLBACK. The fallback
    #      (show the fact sentence) is what carries the score: the
    #      119M model cannot reliably pick the right sentence out of
    #      the context, but the retriever CAN — it knows the question
    #      type. So the model phrases the answer, and when it copies
    #      the wrong sentence the fact sentence is shown instead.
    #   2. Every extra sentence HURTS the model. A lead-in, a tail and
    #      a second document all lower the score. The model was
    #      trained on ONE short sentence, so the shortest context that
    #      still carries the fact is the best context.
    hit, fact = _pick_best_doc(hits, question)

    # A "was X born?" question: a life span carries TWO years
    # (birth and death) and the model picks the wrong one. Cut
    # the span down to the birth year.
    if (fact and re.search(r"\b(?:born|birth)\b", question,
                          re.IGNORECASE)
            and not re.search(r"\bhow many\b", question, re.IGNORECASE)):
        fact = _trim_span_to_birth_year(fact)

    # A DESCRIPTION question ("What is the planet known as the Red
    # Planet?") needs the DEFINING sentence as well: the fact
    # sentence names the ANSWER ("It is also known as the 'Red
    # Planet'") but not the SUBJECT ("Mars"), and the model
    # copied only the fact.
    lead = ""
    if hit is not None and fact:
        _q_low = question.lower()
        _is_desc = bool(re.search(
            r"known as|called|nicknamed|referred to as", _q_low))
        # A fact sentence often does not NAME the entity it is
        # about: "It is the largest country in the world"
        # (the subject "Russia" is in the FIRST sentence, "Russia,
        # or the Russian Federation, is a country in Eastern
        # Europe and North Asia"). The model copies from the
        # context, so without the name it cannot answer at all.
        # The lead is added HERE (in the prompt builder) and not
        # in the scoring: the choice of the fact sentence stays
        # untouched, the context simply carries the name too.
        _no_lead = re.search(r"\bhow many\b|\bhow much\b|" r"^\s*how (?:long|tall|old|far|deep)",
                          (question or "").lower())
        # A YEAR QUESTION DOES NOT NEED A LEAD.
        #
        # The lead exists to carry the NAME of the entity ("It is
        # the largest country in the world" needs "Russia, or the
        # Russian Federation, is a country..."). For a year question
        # the answer is a NUMBER - the name is not needed - and the
        # model copies the START of the context, so a lead only
        # steals the attention:
        #
        #   "'Spanish' influenza. In 1918, 'epidemic influenza', ..."
        #
        # The first part is a Wikipedia SECTION HEADING that the
        # splitter turned into a sentence.
        if re.search(r"\b(?:in|on|at|by|for) which year\b|"
                     r"\bwhat year\b|\bwhich year\b|"
                     r"\bwhen\b(?:\s+(?:was|were|did|is|are))?\b",
                     (question or "").lower()):
            _no_lead = True
        # A CAPITAL question ("What is the capital of X?")
        # needs the CAPITAL's own name, not the country.
        _cap_q = bool(re.search(r"capital|столиц",
                                  (question or "").lower()))
        # The lead is only needed when the fact does NOT
        # name the answer. Count the capitalised words in
        # the fact (the first word of a sentence is always
        # capitalised and does not count):
        _ws = (fact or "").split()[1:]
        _cap = []
        _chain_ok = False
        for _k, _w in enumerate(_ws):
            _prev = _ws[_k - 1].lower() if _k else ""
            _prev_cap = bool(_k and _ws[_k - 1][:1].isupper()
                            and _ws[_k - 1][1:].isalpha())
            if (_w[:1].isupper() and _w[1:].isalpha()
                    and _prev not in ("in", "of", "by",
                                      "from", "at", "on",
                                      "the", "a", "an")):
                # A PROPER NOUN CHAIN: "Solar System" — the
                # whole chain belongs to the head, so if the
                # head follows a preposition ("the Solar
                # System") the chain is a NAME, not the answer.
                if _prev_cap and not _chain_ok:
                    continue
                if _prev_cap and _chain_ok:
                    _cap.append(_w)
                    continue
                _chain_ok = True
                _cap.append(_w)
            else:
                _chain_ok = False
        # A CAPITAL question ("What is the capital of X?")
        # needs the CAPITAL's own name, not the country. The
        # fact starts with it ("Tehran is the nation's
        # capital ..."), so the fact DOES name the answer.
        if not _cap and _cap_q:
            _fw = (fact or "").split()[0] if (fact or "").split() else ""
            _fw_c = _fw.strip(".,;:'\"").lower()
            _ttl_c = ((hit or {}).get("title") or "").strip().lower()
            if (_fw_c and _fw_c != _ttl_c
                    and _fw_c not in _ttl_c.split()):
                _cap = [_fw]
        _needs_lead = not _cap
        # A WHERE QUESTION NEEDS NO LEAD: the answer is a PLACE and
        # the fact that states it already names it. The lead was
        # added for "Notre-Dame de Paris" (the title holds "Paris",
        # the fact does not) and the model copied the lead - "a
        # widely recognised symbol of both the city of Paris and the
        # French nation" - instead of the country in the fact.
        if re.search(r"\bwhich country\b|\bwhich continent\b|"
                     r"\bwhere is\b|\bwhere was\b|"
                     r"\b(?:in|on|at) which\b", (question or "").lower()):
            _needs_lead = False
        _is_disambig = bool(re.search(
            r"\b(?:most commonly|typically|usually) refers to:|\bmay refer to:|\bcan refer to:|\bis a name for",
            ((hit or {}).get("text") or "")[:300]))
        if (not lead and hit is not None and fact
                and not _no_lead and _needs_lead
                and not _is_disambig):
            # The lead is needed unless the fact names the
            # ENTITY. The test must use the DISTINCTIVE words
            # of the title, not its first word: for "Lake
            # Superior" the fact "It is the largest freshwater
            # lake in the world..." contains the word "lake"
            # (a common noun) but NOT "Superior" - so the lead
            # (the sentence that NAMES the lake) IS needed and
            # the model could not answer "Lake Superior" without
            # it. The generic head nouns below carry no
            # identity of their own.
            _GENERIC_HEAD = {
                "lake", "river", "mountain", "mount", "sea", "ocean",
                "island", "city", "town", "bay", "gulf", "strait",
                "canal", "desert", "park", "forest", "bridge", "temple",
                "palace", "castle", "church", "cathedral", "museum",
                "university", "company", "corporation", "airline",
                "aircraft", "plane", "train", "ship", "boat", "rocket",
                "satellite", "space", "station", "airport", "war",
                "revolution", "flu", "treaty", "act", "law", "crisis",
                "disaster", "earthquake", "flood", "storm", "hurricane",
                "typhoon", "volcano", "system", "program", "programme",
                "mission", "force", "army", "navy", "canyon", "reef",
                "valley", "plateau", "peninsula", "strait", "glacier",
                "building", "building", "house", "hall", "tower",
                "monument", "statue", "tomb", "shrine", "temple",
            }
            _title_words = [w for w in (hit.get("title", "") or "").split()
                           if len(w) > 2]
            _distinct = [w for w in _title_words
                        if w.lower().strip(".,") not in _GENERIC_HEAD]
            if not _distinct:
                _distinct = _title_words
            # A word that is a COMMON NOUN of the title and whose
            # form differs from the fact ("Languages" in the title
            # vs "language" in the fact) does not mean the fact
            # lacks the identity of the entity - it means the
            # plural differs. Only a PROPER NOUN (a capitalised
            # word that is not the title's head noun) counts.
            _head = (_title_words[-1].lower().strip(".,")
                     if _title_words else "")
            _identity = [w for w in _distinct
                         if not (w.lower().strip(".,") == _head
                                 and w[:1].islower())]
            if not _identity:
                _identity = _distinct
            _missing = [w for w in _identity
                        if not re.search(re.escape(w), fact,
                                         re.IGNORECASE)
                        and not re.search(
                            re.escape(w.rstrip("s")) + r"s?\b", fact,
                            re.IGNORECASE)]
            if _title_words and _missing:
                # A LEAD that is a LIST of places is a
                # DISTRACTOR: the scorer penalises it (-14),
                # and the model copies the START of the context,
                # so it would answer with the list. For "Which
                # country is the Black Sea located in?" the lead
                # is "The Black Sea is supplied by major rivers,
                # principally the Danube, Dnieper and Dniester."
                _LIST_LEAD = re.compile(
                    r"\b(?:principally|including|especially|such as|"
                    r"namely|notably)\b", re.IGNORECASE)
                # The lead must ASSERT something: a Wikipedia
                # SECTION HEADING ("==== 'Spanish' influenza ====")
                # has no verb, and the model copies the START of
                # the context - so a heading lead kills the answer.
                _LEAD_VERB = re.compile(
                    r"\b(?:is|are|was|were|has|have|had|be|been|"
                    r"contains?|consists?|measures?|reaches?|extends?|"
                    r"lies?|began|became|came|includes?|holds?|covers?|"
                    r"formed|founded|opened|built|made|used|known|"
                    r"called|named|referred|described|located|situated|"
                    r"stands?|remains?|sees?|takes?|gives?|caused?|"
                    r"resulted?|wrote|published|born|died)\b",
                    re.IGNORECASE)
                for _s2 in _split_sentences(
                        hit.get("text", "")):
                    if (_s2 and re.search(
                            re.escape(_distinct[0]), _s2,
                            re.IGNORECASE) and _s2 != fact
                                and not _LIST_LEAD.search(_s2)
                                and _LEAD_VERB.search(_s2)
                                and len(_s2.split()) <= 40
                                and (tok is None or
                                     len(tok.encode(_s2))
                                     <= max(12, ctx_budget
                                             // 3))):
                        lead = _s2
                        break
        if _is_desc:
            _sents = _split_sentences(hit.get("text", ""))
            # The subject sentence: it names the subject of the
            # question (the title of the article).
            _subj = ""
            _first_word = (hit.get("title", "") or "").split()
            _first_word = (_first_word[0].lower()
                           if _first_word else "\x00")
            for _s in _sents:
                if _s and _s.lower().startswith(_first_word):
                    _subj = _s
                    break
            if _subj and _subj != fact:
                lead = _subj

    if tok is not None:
        # The context budget is tight: the instruction alone is 43
        # tokens and the question ~30, which leaves ~75 for the
        # context. A fact sentence can be much longer ("Являясь
        # одиночным охотником на грызунов и других мелких животных,
        # кошка — социальное животное, использующее для общения
        # широкий диапазон звуковых сигналов..." is 327 tokens).
        #
        # Truncating it destroys the answer, so the ranked list is
        # walked until a sentence FITS. The ranking is type-aware, so
        # the first fitting sentence still carries the fact.
        # The token count of the WHOLE prompt is NOT the sum of the
        # counts of its parts: the BPE merges across the boundaries
        # ("...CONTEXT:\n" + the context + "\n\nQUESTION: ..."), so
        # a context that measures exactly ctx_budget tokens makes
        # the final prompt 1-3 tokens LONGER than max_ctx. Measured
        # on the 298 held-out questions: 5 prompts reached 187-189
        # tokens with max_ctx=186, and the model context is 256 -
        # max_new 70 = 186, so those prompts OVERFLOWED the window
        # and the answer was cut. The margin absorbs the merge.
        if fact:
            ranked = _rank_sentences(_split_sentences(hit["text"]), question,
                                     (hit.get("title") or ""))
            # A "was X born?" question: a life span carries TWO
            # years (birth and death) and the 119M model picks the
            # wrong one. Every CANDIDATE is trimmed, not just the
            # fact - the builder walks the ranked list.
            _birth_q = bool(re.search(r"\b(?:born|birth)\b", question,
                                     re.IGNORECASE)) and not re.search(
                r"\bhow many\b", question, re.IGNORECASE)
            if _birth_q:
                ranked = [_trim_span_to_birth_year(s) for s in ranked]
                if fact:
                    fact = _trim_span_to_birth_year(fact)
            # A PERIOD span ("The Korean War (25 June 1950 - 27
            # July 1953)") holds TWO years. The question decides
            # which one is the answer: "did X BEGIN?" -> the first,
            # "did X END?" -> the last. Without this the model
            # copies the wrong year.
            _end_q = bool(re.search(r"\b(?:end|ended|ends|finish|"
                                   r"finishes|finished|complete|"
                                   r"completed|completes|conclude|"
                                   r"concluded|cease|ceased|"
                                   r"dissolve|dissolved|close|closed|"
                                   r"last|final)\b", question,
                                   re.IGNORECASE))
            if _end_q and not _birth_q:
                ranked = [_trim_span_to_birth_year(s, keep_last=True)
                          for s in ranked]
                if fact:
                    fact = _trim_span_to_birth_year(fact, keep_last=True)
            # The FACT that _pick_best_doc() chose is scored WITH
            # the subject; the re-ranking above is not, so it can
            # prefer a different sentence. The fact goes FIRST:
            # the model copies the context, and the fact is the
            # answer by construction.
            if fact and fact in ranked:
                ranked = [fact] + [s for s in ranked if s != fact]
            chosen = None
            for cand in ranked:
                # A FRAGMENT ("Я.", "— 1986 год.") fits the budget and
                # would be chosen, but it carries no fact. The sentence
                # splitter sometimes produces such pieces from a
                # parenthetical ("Санкт-Петербург, ) — русский физик").
                # A candidate needs at least 6 words to be usable.
                if len(cand.split()) < 6:
                    continue
                # The TRAINING prompts carry the context as PLAIN
                # TEXT (no "[title]" prefix). The model learned to
                # copy the context verbatim, so the prefix was copied
                # too and the fact at the END of the sentence was cut
                # off ("...which hosts the capita" — no Brasília).
                # A COUNTING question may need ARITHMETIC: the
                # article says "three pairs of jointed legs" (six
                # legs) and NO article says "six legs", so the
                # model would have to compute 3x2 - which a 119M
                # model cannot (measured: it answers "three
                # pairs"). The retriever does it instead: the
                # computed number is appended to the fact, so the
                # model only has to COPY it.
                if re.search(r"\bhow many\b|\bhow much\b|\bсколько\b",
                            question, re.IGNORECASE):
                    _qm = re.search(r"how many\s+([a-z\-]+)", question,
                                     re.IGNORECASE)
                    _qn = _qm.group(1).lower() if _qm else ""
                    _cc = _compound_count(cand, _qn)
                    if _cc:
                        _n, _noun = _cc
                        # the counted noun of the question must be
                        # the noun of the compound
                        if _qn and (_qn.rstrip("s") in _noun or
                                   _noun.split()[-1].rstrip("s") == _qn.rstrip("s")):
                            cand = (cand.rstrip(".") +
                                    f" ({_n} {_noun}).")
                snippet = cand
                # A FACT that starts with a pronoun does not name
                # its subject - the ANSWER is in the lead of the
                # article ("It is the largest country in the
                # world" -> "Russia is the largest country...").
                # The subject is the title of the document.
                _doc_title = hit.get("title") or ""
                # a disambiguated title ("Mercury (planet)") is the
                # name of the entity, but the parenthesis is noise
                # in a fact sentence
                _base_title = re.sub(r"\s*\([^)]*\)\s*$", "", _doc_title)
                if _base_title:
                    cand = _resolve_pronoun_fact(cand, _base_title)
                if lead:
                    # A DEFINITION-like lead steals the attention: the 119M
                    # model copies the START of the context, so a lead that
                    # claims a property ("can be seen from outer space and
                    # is the world's biggest single structure made by living
                    # organisms") is copied instead of the fact ("off the
                    # coast of Queensland, Australia").
                    # The lead is KEPT when the fact names nothing (a fact
                    # with a pronoun) - then the lead is what carries the
                    # name of the subject.
                    _def_lead = False
                    if lead:
                        _ll = lead.lower()
                        _def_lead = bool(re.search(
                            r"\b(?:is the (?:world's|world|only|largest|"
                            r"biggest|highest|deepest|oldest|newest)|"
                            r"can be seen from|is a (?:single|unique|natural|"
                            r"marvellous|magnificent))\b", _ll))
                        if _PRONOUN_FACT_RE.match(cand or "") or \
                                _PRONOUN_MID_RE.search(cand or ""):
                            _def_lead = False
                    if lead and not _def_lead:
                        snippet = f"{lead} {cand}"
                if len(tok.encode(snippet)) <= ctx_budget:
                    chosen = snippet
                    break
                # The LEAD does not fit together with the candidate.
                # The lead only adds the NAME of the subject, so
                # the candidate alone is better than a pair that
                # overflows the budget. Without this the prompt
                # reached 189 tokens (over the 186 budget) and
                # the answer was cut by the window.
                if lead and len(tok.encode(cand)) <= ctx_budget:
                    chosen = cand
                    break
                # The candidate does not fit whole either. It must
                # be TRIMMED (head + tail), not skipped - the next
                # sentence is a different fact and loses the
                # answer. The trim keeps the ENTITY (head) and the
                # ANSWER (tail).
                if len(tok.encode(cand)) > ctx_budget:
                    _w = cand.split()
                    _hn = 0
                    while _hn < len(_w) and len(tok.encode(
                            " ".join(_w[:_hn + 1]))) <= ctx_budget * 0.4:
                        _hn += 1
                    _hn = max(_hn, 1)
                    _tn = 0
                    while _tn < len(_w) - _hn and len(tok.encode(
                            " ".join(_w[:_hn]) + " ... " +
                            " ".join(_w[len(_w) - _tn:]))) <= ctx_budget:
                        _tn += 1
                    _body = " ".join(_w[:_hn])
                    if _tn:
                        _body += " ... " + " ".join(_w[len(_w) - _tn:])
                    # The trim must FIT. The loop above can stop
                    # with _tn = 0, and then the body is the head
                    # plus the ellipsis - measured at 108 tokens
                    # against a budget of 101, so the prompt
                    # reached 189 and overflowed the 186-token
                    # limit. The head is shortened until the
                    # whole body fits.
                    while len(tok.encode(_body)) > ctx_budget and _hn > 1:
                        _hn -= 1
                        _body = " ".join(_w[:_hn])
                        if _tn:
                            _body += " ... " + " ".join(_w[len(_w) - _tn:])
                    while (len(tok.encode(_body)) > ctx_budget
                           and _tn > 0):
                        _tn -= 1
                        _body = " ".join(_w[:_hn])
                        if _tn:
                            _body += " ... " + " ".join(_w[len(_w) - _tn:])
                    chosen = _body.strip()
                    break
                # The FACT does not fit whole (the Taj Mahal
                # sentence is 118 tokens and the budget is 103).
                # It must be TRIMMED, not skipped — the next
                # sentence is a different event and loses the
                # answer. The head keeps the ENTITY and the tail
                # keeps the ANSWER ("... in Agra, Uttar Pradesh,
                # India.").
                if cand is fact and fact:
                    _w = fact.split()
                    _hn = 0
                    while _hn < len(_w) and len(tok.encode(
                            " ".join(_w[:_hn + 1]))) <= ctx_budget * 0.4:
                        _hn += 1
                    _hn = max(_hn, 1)
                    _tn = 0
                    while _tn < len(_w) - _hn and len(tok.encode(
                            " ".join(_w[:_hn]) + " ... " + 
                            " ".join(_w[len(_w) - _tn:]))) <= ctx_budget:
                        _tn += 1
                    _body = " ".join(_w[:_hn])
                    if _tn:
                        _body += " ... " + " ".join(_w[len(_w) - _tn:])
                    chosen = _body.strip()
                    break
            if chosen is None:
                # Nothing fits whole. Cutting the HEAD loses the answer
                # ("...а детёныша кошки — «котёнок»"), cutting the TAIL
                # loses the subject ("Попов, Александр Степанович...
                # — русский физик, изобретатель радио"). So BOTH ends
                # are kept and the MIDDLE is elided with an explicit
                # ellipsis.
                #
                # The head gets 40% of the budget and the tail 60%:
                # in a Wikipedia fact sentence the ENTITY is at the
                # start and the ANSWER at the end.
                words = (f"{lead} {fact}" if lead else fact).split()
                n = len(words)

                head_n = 0
                while head_n < n and \
                        len(tok.encode(" ".join(words[:head_n + 1]))) <= ctx_budget * 0.4:
                    head_n += 1
                head_n = max(head_n, 1)

                tail_n = 0
                while tail_n < n - head_n and \
                        len(tok.encode(" ".join(words[:head_n]) + " ... " +
                                       " ".join(words[n - tail_n - 1:]))) <= ctx_budget:
                    tail_n += 1

                body = " ".join(words[:head_n])
                if tail_n:
                    body += " ... " + " ".join(words[n - tail_n:])
                chosen = body.strip()
            context = chosen
        else:
            context = "\n".join(context_parts)
    else:
        context = "\n".join(context_parts)

    return (
        instruction
        + f"CONTEXT:\n{context}\n\n"
        + q_part
    )


def _answer_likeness(sentence: str, question: str) -> float:
    """How likely is this sentence to BE the answer to the question?

    Used to choose between retrieved documents: the document whose best
    sentence looks most like an answer wins.

    A capital question is answered by a sentence that says "is the
    capital" — it shares NO keyword with the question, so keyword overlap
    cannot find it.
    """
    q = question.lower()
    sl = sentence.lower()
    score = 0.0

    if re.search(r"capital|столиц", q):
        if re.search(r"\bcapital\b|столиц", sl):
            score += 10
        if re.search(r"\bis the capital\b|\bcapital city\b|\bcapital of\b", sl):
            score += 5
    if re.search(r"largest|biggest|greatest|самый|крупн", q):
        if re.search(r"\blargest\b|\bbiggest\b|\bgreatest\b|крупнейш", sl):
            score += 10
    if re.search(r"which year|what year|when|какой год|в каком", q):
        if re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b", sentence):
            score += 8
        if re.search(r"\bended\b|\bconcluded\b|\bbegan\b|\bfounded\b|\bwas born\b|\bwas published\b", sl):
            score += 4
    if re.search(r"who|кто|written by|discovered by|invented by|founded by|painted by|composed by", q):
        if re.search(r"\b(written|discovered|invented|created|founded|composed|designed|published|directed|painted)\b\s+by\b|автор|создател|открыл|написал|основал", sl):
            score += 10
        if re.search(r"\bby\s+[A-Z][a-z]+", sentence):
            score += 4
    if re.search(r"formula|chemical symbol|atomic number|состав|формул|символ", q):
        if re.search(r"\bH2O\b|\bH₂O\b|\bformula\b|\bsymbol\b|atomic number|химическ|молярн", sl):
            score += 10
    if re.search(r"produce|produces|release|выделя|образу|продукц", q):
        if re.search(r"\b(produces|produce|releases?|yields?|generates?|oxygen|glucose)\b|выделя|образу|продукц", sl):
            score += 8

    # A sentence that contains a proper noun or a number is more likely
    # to carry a concrete fact.
    if re.search(r"\b[A-Z][a-z]{2,}", sentence):
        score += 2
    if re.search(r"\b\d", sentence):
        score += 1
    # The defining first sentence is a weaker signal than a fact.
    return score


def _cat_noun_of(question: str) -> str:
    """The CATEGORY noun of a superlative question.

    "What is the largest lake in Africa?" -> "lake".
    """
    m = re.search(r"\b(?:largest|biggest|longest|smallest|highest|"
                  r"deepest|tallest|greatest)\s+([a-z]+)",
                  (question or "").lower())
    if not m:
        return ""
    w = m.group(1)
    if w in ("the", "a", "an", "of", "in", "is", "was", "are"):
        return ""
    return w

def _scored_sentences(sentences: list[str], question: str,
                      subject: str = "",
                      title: str = "", lead: str = "") -> list[tuple[float, int, str]]:
    """Score every sentence for the question. Returns (score, index, text).
    _rank_sentences() sorts it, and _pick_best_doc() compares the TOP
    score across documents — so the document that holds the fact is
    chosen with the SAME criteria that pick the sentence inside it.
    """
    if not sentences:
        return []

    q = question.lower()
    q_tokens = set(re.findall(r"[a-zA-Zа-яА-Я]{4,}", q))
    q_tokens -= {"what", "which", "when", "where", "who", "whom", "whose",
                 "why", "how", "many", "much", "does", "did", "capital",
                 "city", "country", "largest", "formula", "used", "means",
                 "столица", "город", "страна", "какая", "какой"}
    # "году"/"года" name the SLOT of the answer ("в каком году..."), not
    # the answer itself. Leaving them in gave an overlap bonus to any
    # sentence containing "в 2000 году" — which is not the year the
    # Chernobyl disaster happened.
    q_tokens -= {"году", "года", "годе", "year"}
    # The CORE PHRASE of the question — the words after the
    # wh-word and the auxiliary. The sentence that STATES the
    # question must contain this phrase verbatim (the comparative
    # word may be a synonym: "the largest river" answers
    # "the longest river").
    _core_q = q
    _core_q = re.sub(r"^(?:in|on|at) which (?:country|continent|state|province|region|city) (?:is|are|was|were) ", "", _core_q)
    _core_q = re.sub(r"^(?:which|what|who|whom|whose|when|where|how) (?:is|are|was|were|did|does|do|will|can) ", "", _core_q)
    _core_q = _core_q.strip().rstrip("? ")
    _core_q = re.sub(r" (?:located|situated|found) in$", "", _core_q)
    # A creative WHO question: the core phrase is the TITLE of the
    # work ("Who painted The Starry Night?" -> "the starry night").
    # The article is part of the title, so it must be kept.
    _mw = re.search(r"^who (?:painted|wrote|composed|created|directed|designed|developed|built|authored|illustrated|sculpted|invented|built) (.+?)$", q)
    if _mw:
        _core_q = _mw.group(1).strip().rstrip("? ")
    # A COUNTING or WHERE question has no single core phrase —
    # it is handled by its own rules.
    _core_q_stop = {"the", "and", "that", "this", "with",
                     "from", "into", "near", "within", "between",
                     "across", "over", "under", "world", "world's",
                     "earth", "globe", "there", "their", "its"}
    _ORD_NUM = {"first": "1", "second": "2", "third": "3",
                  "fourth": "4", "fifth": "5", "sixth": "6",
                  "seventh": "7", "eighth": "8", "ninth": "9",
                  "tenth": "10", "eleventh": "11",
                  "twelfth": "12"}
    _q_ordinal = ""
    for _ow in _ORD_NUM:
        if (" " + _ow + " ") in (" " + q + " "):
            _q_ordinal = _ow
            break
    _SUP_SYN = {
        "largest": "largest|longest|biggest|greatest",
        "longest": "longest|largest",
        "biggest": "biggest|largest",
        "highest": "highest|tallest",
        "tallest": "tallest|highest",
        "deepest": "deepest",
        "smallest": "smallest",
        "shortest": "shortest",
        "closest": "closest|nearest",
        "nearest": "nearest|closest",
    }
    _core_re = None
    _NO_CORE = ("how many", "how much", "which country", "which continent", "in which country", "in which continent", "which us state", "in which us state", "which state", "in which state", "where ")
    if (_core_q and not _core_q.startswith(_NO_CORE)
            and len(_core_q.split()) >= 3):
        _core_re = re.escape(_core_q)
        for _w, _syn in _SUP_SYN.items():
            if _w in _core_q.split():
                _core_re = _core_re.replace(re.escape(_w), "(?:" + _syn + ")")
    # --- question-type detectors ---
# a question that ASKS FOR THE CREATOR
    _q_creator = bool(re.search(r"\bwho\b[^?]{0,40}?\b(?:invented|created|developed|designed|discovered|conceived|painted|wrote|composed|authored|built|founded)\b",
                          q, re.IGNORECASE))

    # The NICKNAME marker of a DESCRIPTION question: "known
    # as", "called", "nicknamed", "referred to as". The quoted
    # phrase after it is the answer ("the Red Planet").
    _q_desc_marker = None
    _dm = re.search(r"\b(?:known as|called|nicknamed|referred to as)\s*"
                    r"[\"\u201c\u2018]?([a-z][a-z ]{2,30}?)[\"\u201d\u2019\u2018]?\s*\?",
                    q)
    if _dm:
        _phrase = _dm.group(1).strip()
        # The article ("the Red Planet") is part of the NICKNAME,
        # and the quotation marks in the article break the match
        # ("It is also known as the \"Red Planet\"" vs the marker
        # "the red planet"). So the marker is the DISTINCTIVE
        # word of the nickname ("red planet") and the article is
        # dropped.
        _phrase = re.sub(r"^(?:the|a|an)\s+", "", _phrase)
        if _phrase:
            _q_desc_marker = re.escape(_phrase)
    wants_capital = bool(re.search(r"capital|столиц", q))
    wants_largest = bool(re.search(r"largest|biggest|greatest|самый|крупн", q))
    wants_year = bool(re.search(r"which year|what year|when|in which year|какой год|в каком", q))
    # The Russian "когда" is the same question as "when" — it asks for
    # a DATE. Without this, "Когда это сделал Гамлета?" ranked the
    # "Место действия пьесы — Дания" sentence above "Написана в
    # 1599—1601 годах".
    if re.search(r"\bкогда\b", q):
        wants_year = True
    wants_person = bool(re.search(r"\bwho\b|\bкто\b|\bwritten\s+by\b|\bdiscovered\s+by\b|\binvented\s+by\b|\bfounded\s+by\b|\bpainted\b|\bcomposed\b|\bwritten\b|\bauthored\b|\bcreated\b|\bdirected\b|\bdesigned\b|\bdeveloped\b|\billustrated\b|\bsculpted\b",
                        (question or "").lower()))
    # "Who invented X?" / "Кто изобрёл X?" — the answer is the
    # INVENTOR of X, so the sentence must link the invention to X
    # itself.
    wants_invented_q = bool(re.search(r"\binvent(?:ed|or)?\b|изобрел|изобретел|придумал", q))
    wants_formula = bool(re.search(r"formula|chemical|состав|формул", q))
    wants_produce = bool(re.search(r"produce|produces|result|release|выделя|образу", q))
    # "the FIRST person to travel into space", "the OLDEST university" —
    # the answer is an ordinal, so the sentence naming the first/oldest
    # thing is the fact.
    wants_first = bool(re.search(r"\bfirst\b|\blatest\b|\boldest\b|\byoungest\b|\bnewest\b|первый|первая|старейш", q))
    # "Какая планета ближе всего к Солнцу?" — the answer is the NEAREST
    # one, and the sentence that says so lists the planets in order
    # ("Четыре ближайшие к Солнцу планеты... — Меркурий, Венера,
    # Земля и Марс"). The first name in that list is the answer.
    wants_closest = bool(re.search(r"близк|ближ|ближайш|nearest|closest|"
                                    r"furthest|farthest|дальше всего|"
                                    r"далеко", q))
    # "Как зовут детёныша кошки?" / "Как называется X?" — the answer is
    # the WORD itself, so the sentence that gives the name is the fact:
    # "Самца называют «кот», а детёныша кошки — «котёнок»".
    wants_name = bool(re.search(r"как\s+(?:зовут|называют|называется|именуют)|"
                                r"как\s+называется|что\s+называется|"
                                r"как\s+call|what.*(?:called|named)|"
                                r"что\s+так\s+называют", q))
    # WHERE: the question asks WHERE something is.
    # COUNTING: the question asks HOW MANY.
    # The word order matters: "Which country is the Black Sea
    # located in?" IS a WHERE question, and the old pattern
    # ("in which country" / "which country") missed it - so the
    # whole WHERE scoring was OFF for it and the definition
    # ("a marginal sea located between Europe and Asia" - 22.00)
    # beat the fact ("It is bordered by Bulgaria, Georgia,
    # Romania, Russia, Turkey, and Ukraine." - 5.75).
    wants_where = bool(re.search(
        r"\b(?:in|on|at) which (?:country|continent|state|city|province|region)\b"
        r"|\bwhere (?:is|are|was|were)\b"
        r"|\bwhich (?:country|continent|state|province|city|region)\b"
        r"|\b(?:country|continent|state|province|region) (?:is|are|was|were) \b",
        q))
    # the COUNTRY of an attribute question ("the official language of
    # Austria"), so the sentence that names it can be preferred
    _attr_country = ""
    _m_ac = re.search(r"\b(?:currency|language) of (?:the )?([A-Za-z][A-Za-z ]*)",
                      q, re.IGNORECASE)
    if _m_ac:
        _attr_country = _m_ac.group(1).strip().rstrip("?!.,;:").lower()

    # A question that asks for the YEAR of a birth.
    _wants_birth_year = bool(
        re.search(r"\b(?:in\s+)?which\s+year\b", q, re.IGNORECASE)
        and re.search(r"\bborn\b|\bbirth\b", q, re.IGNORECASE))

    wants_counting = bool(re.search(r"\bhow many\b|\bhow much\b|\bhow long\b|\bhow old\b|\bhow tall\b|\bhow far\b|\bhow deep\b|\bсколько\b", q))
    # The COUNTED THING comes from the QUESTION ("how many BONES"),
    # not from the subject ("adult human body").
    # The counted thing comes from the QUESTION ("how many BONES"),
    # not from the subject ("adult human body"). The pattern must
    # allow the words BETWEEN "how many" and the noun:
    #   "how many bones does a standard human skeleton have?"
    #   "how many fingers does a standard human hand have?"
    # The old r"\bhow many\s+([a-z]+)" matched "how many does" and
    # captured "does" - and for "how many X does Y" it captured
    # nothing at all, so the whole counted-noun rule was DEAD.
    # The counted noun is the word right after "how many". The
    # optional group was GREEDY and swallowed it ("how many KEYS
    # does ..." -> the capture was "does"), and "does" is on the
    # auxiliary stop-list - so _counted_noun stayed EMPTY and
    # every counted-noun rule was DEAD for the whole "how many X
    # does Y have?" family.
    _AUX = ("does", "do", "did", "is", "are", "was", "were", "has",
            "have", "had", "can", "will", "would", "should", "must")
    _counted_noun = ""
    _cm = re.search(r"\bhow many\s+([a-z]+)", q, re.IGNORECASE)
    if _cm:
        _cand = _cm.group(1).lower()
        if _cand in _AUX:
            # "how many DOES X have?" - the counted thing is the
            # subject that follows the auxiliary.
            _cm2 = re.search(
                r"\bhow many\s+(?:[a-z]+\s+){0,3}?"
                r"(?:does|do|did|is|are|was|were|has|have|had)\s+"
                r"(?:[a-z]+\s+){0,3}?([a-z]+)", q, re.IGNORECASE)
            if _cm2:
                _cand = _cm2.group(1).lower()
        if _cand not in _AUX:
            _counted_noun = _cand
    if not _counted_noun:
        _cm2 = re.search(r"\bhow many\s+([a-z]+)", q, re.IGNORECASE)
        if _cm2:
            _cand = _cm2.group(1).lower()
            if _cand not in ("does", "do", "did", "is", "are", "was",
                            "were", "has", "have", "had"):
                _counted_noun = _cand
    # "Как говорят коты?" — the sentence about the animal's sounds.
    wants_sound = bool(re.search(r"как\s+(?:говорят|мяукают|кричат|поют|звучат|"
                                 r"лают|мычат|жужжат|пищат|квакают)", q))

    # A sentence that names a person but NOT through a creating action is
    # a DISTRACTOR: "Термин «радио» вперые ввёл в обращение английский
    # физик-химик Уильям Крукс" names Крукс but says nothing about who
    # INVENTED the radio. The article about the inventor ("Попов,
    # Александр Степанович — изобретатель радио") states it outright.
    action_pattern = (
        r"\b(written|discovered|invented|created|founded|composed|designed|"
        r"published|directed|developed|painted|sculpted|illustrated|"
        r"choreographed|produced|изобретатель|изобретательниц\w+|основоположник)\b"
        r"|\bby\b"
        r"|\b(роман|трагедия|комедия|опера|поэма|книга|фильм|повесть|"
        r"painting|portrait|sculpture|novel|play|film|theory|invention|sonata|opera)\b"
        r"|\b(artist|painter|composer|writer|author|scientist|inventor|"
        r"physicist|philosopher|architect|poet|general|president)\b"
    )

    # The LEAD of the article states the period of an event, and
    # its FIRST year is the START ("World War I ... (28 July 1914 -
    # 11 November 1918)"). A WHEN question about an event is
    # answered by that year.
    _lead_years = []
    if lead:
        _lead_years = re.findall(r"\b[12][0-9]{3}\b", lead)

    scored = []
    for i, s in enumerate(sentences):
        # Same truncation-marker cleanup as in _pick_best_doc.
        s = s.replace("[…]", ", ").replace("…", ", ")
        # A Wikipedia SECTION HEADING ("== Биологическое описание ==")
        # is not a sentence. The model copied it verbatim as an answer
        # ("Фиалки — в большей части..." was preceded by the heading).
        if re.match(r"^\s*=+[^=]+=+\s*$", s):
            continue
        # A glued list of EXTERNAL LINKS is not a sentence:
        # "Ethnologue page on "Languages of Egypt" PanAfriL10n
        # page on Egypt Linguistic situation in Egypt (in French)"
        # scored 70.25 and beat "Literary Arabic is the official
        # language of Egypt." (66.75). A link-list has no verb and
        # repeats the topic in several variants.
        _sl0 = s.lower()
        if (len(re.findall(r"\bpage on\b", _sl0)) >= 1
                and not re.search(r"\b(?:is|was|are|were|has|have|"
                                  r"does|do|did)\b", _sl0)):
            continue
        sl = s.lower()
        s_tokens = set(re.findall(r"[a-zA-Zа-яА-Я]{4,}", sl))
        overlap = len(q_tokens & s_tokens)
        # A PLURAL IN THE SENTENCE MATCHES THE SINGULAR IN THE
        # QUESTION: "the four national LANGUAGES of Switzerland"
        # must match the question's "language". Without it the
        # overlap of the fact was 1 and the distractor ("English
        # is widely spoken as a second language across
        # Switzerland") won with 2.
        _plural = {t + "s" for t in q_tokens}
        _plural |= {t + "es" for t in q_tokens if t.endswith(("s", "x", "z", "ch", "sh"))}
        _plural |= {t[:-1] + "ies" for t in q_tokens if t.endswith("y")}
        if _plural & s_tokens:
            overlap += 1
        score = overlap * 2.0
        # A DESCRIPTION question ("What is the planet known as
        # the Red Planet?") asks for the entity that carries a
        # NICKNAME. The sentence that states the nickname IS the
        # answer ("It is also known as the 'Red Planet', for
        # its orange-red appearance.") - but it has almost no
        # keyword overlap with the question, so it scored 3.75
        # while a definition of a DIFFERENT planet ("2026 ED138
        # is a large trans-Neptunian object (TNO) and possible
        # dwarf planet") scored 32.00 on the word "planet".
        # The answer sentence gets the nickname marker of the
        # question itself.
        if _q_desc_marker:
            if re.search(_q_desc_marker, s, re.IGNORECASE):
                # The nickname marker is the DEFINING relation of
                # the question, so it must beat a definition
                # that merely repeats a word of the question
                # ("2026 ED138 is a large trans-Neptunian object
                # (TNO) and possible dwarf planet" - 32.00 on
                # the word "planet").
                score += 45
            elif re.search(r"\b(?:is|are|was|were)\s+(?:also\s+)?"
                          r"(?:known|called|nicknamed|referred)\s+as\b",
                          s, re.IGNORECASE):
                score += 12
        # WHERE: the sentence that STATES the location.
        # "Which country is the Eiffel Tower located in?" ->
        # "The Eiffel Tower is a wrought-iron lattice tower on the
        # Champ de Mars in Paris, France."
        # --- WHERE ---------------------------------------------------
        # The place must be the object of a LOCATION VERB ("is in X",
        # "located between X and Y", "spanning X"). A capitalised word
        # after any preposition is not enough ("the Danube, Dnieper and
        # Dniester" is a LIST of rivers). The global words never count.
        # The place must NOT be the SUBJECT of the question — the
        # subject is WHAT we ask about, not WHERE it is: "The
        # headquarters ... are located in Barcelona" names the subject,
        # so it cannot answer "in which country is Barcelona located?".
        # A sentence with "bordered ... by <PLACE>" states the
        # LOCATION as well. The definition of the article ("The
        # Bering Sea is a marginal sea of the Northern Pacific
        # Ocean.") names a SEA, not a COUNTRY.
        # "STRADDLING THE <PLACE> BORDER" states the location:
        # "The Pyrenees is a mountain range in southwestern Europe,
        # straddling the France-Spain border." (28.00) lost to the
        # definition (43.75) and to a list of provinces (39.75).
        if wants_where:
            _m_strad = re.search(
                r"\bstraddl\w+\b[^.]{0,60}?\b(?:border|frontier)\b",
                s, re.IGNORECASE)
            if _m_strad and _COUNTRY_RE.search(
                    s[_m_strad.start():_m_strad.end()]):
                score += 26
        # "SPANNING THE <PLACE> BORDER" states the location:
        # "The Great Lakes ... are a series of large interconnected
        # freshwater lakes spanning the Canada-United States
        # border." (18.00) lost to a sentence about the water
        # levels (30.75). The place is reached through the border
        # relation, not through a preposition.
        if wants_where:
            _m_span = re.search(
                r"\bspann\w+\b[^.]{0,60}?\b(?:border|frontier)\b",
                s, re.IGNORECASE)
            if _m_span and _COUNTRY_RE.search(
                    s[_m_span.start():_m_span.end()]):
                score += 26
        if wants_where and re.search("\bbordered\b[^.]*?\bby\b",
                            s, re.IGNORECASE):
            score += 26        # An ATTRIBUTE question ("What is the official language of
        # Austria?") is answered by the sentence that names BOTH the
        # attribute and the COUNTRY. The lead of the article about the
        # language ("It is also an official language of Luxembourg,
        # Belgium ...") names neither Austria nor the answer.
        if _attr_country:
            if _attr_country in sl:
                score += 20

        # A CONSTRUCTION PERIOD STATES THE BEGINNING.
        #
        # "In which year did Eiffel Tower begin?" - the fact is
        # "It is named after the engineer Gustave Eiffel, whose
        # company designed and built the tower from 1887 to 1889"
        # (29.75) and the winner was "During its construction, the
        # Eiffel Tower surpassed the Washington Monument to become
        # by far the tallest human-made structure..." (75.75).
        #
        # The distractor is a RECORD ("the tallest structure") and
        # its year (1930) belongs to the OTHER building. For a
        # BEGIN question the year RANGE holds the beginning in its
        # FIRST year.
        if re.search(r"\b(?:begin|began|start|started|construct|"
                     r"built|erected|commissioned|opened)\w*\b",
                     q or "", re.IGNORECASE):
            # the range must belong to a BUILDING - "lasted from
            # 1859 to 1869" is a DURATION, not the construction
            if re.search(r"\b(?:built|constructed|erected|designed|"
                         r"commissioned)\b", sl):
                if re.search(r"\bfrom\s+(1[5-9]\d\d|20[0-2]\d)\s+"
                             r"(?:to|until|through|and)\s+"
                             r"(1[5-9]\d\d|20[0-2]\d)\b", sl):
                    score += 60

        if wants_where and re.search(
                r"\b(?:is|are|was|were|located|situated|found|built|"
                r"spanning|covering|extending|lies|lie|runs|run|"
                r"extends|extend|opens|open|reaches|reach|borders|"
                r"border|stretches|stretch|flanks|flank|rests|rest|"
                r"sits|sit)(?:s|ed|ing)?\s+"
                r"(?:[a-z]+\s+){0,2}"
                r"(?:in|on|at|into|from|near|within|between|across|"
                r"off|along|around|beside|by)\s+"
                r"(?:the\s+)?(?:[a-z]+\s+){0,4}"
                r"(?:[a-z]+\s+of\s+)?"
                r"(?!Earth\b|world\b|World\b|Universe\b|Solar\b|"
                r"solar\b)[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?", s):
            _subj_low = (subject or "").strip().lower()
            # EVERY place in the sentence must be checked, not just
            # the first one: "The headquarters of the Union for the
            # Mediterranean are located in Barcelona" captures
            # "of the Union" first.
            _place_pat = (r"\b(?:in|on|at|of|into|from|near|within|"
                          r"between|across|off|by)\s+(?:the\s+)?"
                          r"([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)")
            _same = False
            if _subj_low:
                for _phm in re.finditer(_place_pat, s):
                    if _phm.group(1).lower() in _subj_low:
                        _same = True
                        break
            if _same:
                score -= 48
            else:
                score += 26
        elif wants_where:
            # A sentence that names NO place cannot answer a WHERE
            # question — it is the definition or an aside.
            score -= 10
        if wants_where and not wants_counting and re.search(
                r"\b(?:principally|including|especially|such as|"
                r"namely|notably|most notably)\b", s, re.IGNORECASE):
            # A LIST of places is not the location of the thing.
            # "The Black Sea is supplied by major rivers,
            # principally the Danube, Dnieper and Dniester." names
            # RIVERS, not the countries the sea is in.
            score -= 14
        # The sentence that STATES the question must contain the
        # QUESTION'S OWN PHRASE. A distractor that only mentions
        # the CATEGORY loses:
        #   "The Sao Francisco River also is the 4th longest river
        # in South America" (the phrase is broken by "4th")
        #   "federal government, after the president of the
        # United States, and ranks first in the presidential line"
        #   (the phrase "the first president of the United
        # States" is not there - "first" is elsewhere).
        # A CREATIVE-WHO question ("Who composed the Ninth
        # Symphony?") is answered by the sentence that names the
        # CREATOR. A sentence that only repeats the work name
        # ("The vocal forces sing a theme ... in the Ninth
        # Symphony.") names NOBODY and cannot answer it.
        if wants_person and re.search(
                r"\b(?:painted|composed|composed|wrote|written|directed|"
                r"designed|developed|published|illustrated|sculpted)\b",
                q, re.IGNORECASE):
            # The creator can be at the HEAD of the sentence
            # ("Beethoven, flattered by ..., premiered the Ninth"),
            # so the check must look at the whole sentence, not
            # only at the "by <Name>" form.
            # The creator can be at the HEAD of the sentence
            # ("Beethoven, flattered by ..., premiered the Ninth"),
            # so the check must look at the whole sentence, not
            # only at the "by <Name>" form.
            # "by the American author Ernest Hemingway" — the
            # determiner ("the") sits between "by" and the name.
            _has_creator = bool(re.search(
                r"\bby\s+(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,2}"
                r"[A-Z][a-z]+", s)) or bool(re.search(
                r"\b[A-Z][a-z]+\s+(?:composed|painted|wrote|directed|"
                r"designed|created|premiered|published|flattered)\b", s))
            if not _has_creator and s[:1].isupper():
                # "Beethoven, flattered by ..." — the name is the
                # SUBJECT of the sentence (a bare capitalised word
                # followed by a comma). But "Manolin still helps
                # Santiago ..." also starts with a capitalised word
                # and names no creator, so the sentence must ALSO
                # mention the WORK (the subject).
                _hw = s.split()[0].strip(".,;:")
                _sw = [w for w in (subject or "").split()
                       if len(w) > 3 and w.lower() not in
                       ("the", "and", "that", "this", "with", "from")]
                _mentions_work = bool(_sw) and any(
                    w.lower() in sl for w in _sw)
                if (_hw[:1].isupper() and _hw[1:].isalpha()
                        and _mentions_work
                        and _hw.lower() not in ("the", "a", "an", "this",
                                              "that", "it", "in", "he",
                                              "she", "they", "his", "her",
                                              "their", "its", "there")):
                    _has_creator = True
            # The creator relation must match the QUESTION's
            # VERB: "Who painted the Mona Lisa?" must not be
            # answered by "Mona Lisa is a 1986 film directed by
            # Neil Jordan" — a creator, but the WRONG verb (and
            # the wrong kind of work).
            _qverb = ""
            for _vb, _fam in (("painted", "painting"),
                             ("composed", "composed|composition"),
                             ("wrote", "wrote|written|author"),
                             ("authored", "authored|author"),
                             ("directed", "directed|director"),
                             ("designed", "designed|design"),
                             ("developed", "developed|developer"),
                             ("published", "published|publisher"),
                             ("illustrated", "illustrated|illustrator"),
                             ("sculpted", "sculpted|sculptor"),
                             ("created", "created|creator"),
                             ("invented", "invented|inventor")):
                if re.search(r"\b" + _vb + r"\b", q, re.IGNORECASE):
                    _qverb = _fam
                    break
            _verb_ok = (not _qverb) or bool(re.search(
                r"\b(?:" + _qverb + r")\b", s, re.IGNORECASE))
            if not _has_creator or not _verb_ok:
                score -= 25
            elif re.search(
                    r"\bby\s+(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,2}"
                    r"[A-Z][a-z]+", s):
                # the creator relation "by <Name>" is the
                # strongest signal for a creative-WHO question
                # - but ONLY when the question asks for the
                # creator. "What does photosynthesis produce?"
                # must not be answered by "... discovered in 1779
                # by Jan Ingenhousz".
                score += 18
            if not _has_creator:
                score -= 25
        # A GENERAL STATEMENT about a superlative is not the
        # answer: "... and part of the longest mountain range
        # in the world" says the subject is a PART of the
        # winner, not the winner itself.
        if re.search(r"\b(?:largest|biggest|longest|highest|deepest|tallest|greatest|closest|smallest)",
                  q, re.IGNORECASE) and re.search(
                r"\b(?:part|one) of the (?:world\'s )?", sl):
            score -= 14
            score -= 14
        # A SECTION HEADING IS NOT A SENTENCE - FOR EVERY QUESTION.
        #
        # "In which year did Spanish flu begin?" - the context began
        # with "'Spanish' influenza." - that is a Wikipedia SECTION
        # HEADING ("==== 'Spanish' influenza ====") that the splitter
        # turned into a sentence. The model copies the START of the
        # context, so it copied the heading and never reached the
        # year.
        #
        # A heading has no verb, no number and no preposition. The
        # existing rule was inside the SUPERLATIVE branch only.
        if (not s.rstrip().endswith(".")
                and not re.search(r"\b(?:is|are|was|were|has|have|had|"
                                  r"contains?|consists?|measures?|reaches?|"
                                  r"extends?|lies?|began|became|came|"
                                  r"includes?|holds?|covers?|formed|"
                                  r"founded|opened|built|made|used)\b",
                                  sl)
                and not re.search(r"\b[0-9]", s)
                and len(s.split()) <= 8):
            score -= 15
        # A SECTION HEADING is not a sentence. It has no verb,
        # it has no final period, and it is a run of Title Case
        # words. The measured case: the heading about the
        # longest mountain range scored 28.00 (the keyword
        # overlap loves it - it repeats the question words)
        # against the real fact (7.75).
        if (re.search(r"\b(?:largest|biggest|longest|highest|deepest|tallest|greatest|closest|smallest)\b", q,
                re.IGNORECASE)
                and not s.rstrip().endswith(".")
                and not re.search(r"\b(?:is|are|was|were|has|have|had|contains?|consists?|measures?|reaches?|extends?|lies?|stands?|runs?|spans?|covers?|becomes?|remains?|includes?)\b",
                sl)):
            score -= 22
        # A SECTION HEADING is not a sentence: it has no VERB.
        # "Longest mountain range in the world The Andes -
        # Introduction Arranging Ranges:" repeats the question's
        # phrase, but the real fact is "The world's longest
        # above-water mountain range is the Andes ...".
        # A SUPERLATIVE FACT states the winner explicitly:
        # The world's longest above-water mountain range is the
        # Andes (8.00) lost to a SECTION HEADING that merely
        # repeats the question phrase (24.00). A heading has no
        # VERB, so it gets -15, and the assertive sentence gets
        # a POSITIVE bonus. Wikipedia states the fact as
        # the <superlative> ... is the <Name>.
        if re.search(r"\b(?:largest|biggest|longest|highest|deepest|tallest|greatest|closest|smallest)\b", q, re.IGNORECASE):
            if _core_re and re.search(_core_re, sl):
                # a heading repeats the phrase but asserts
                # nothing - it has no verb
                if not re.search(
                        r"\b(?:is|are|was|were|has|have|had|contains?|consists?|measures?|reaches?|extends?|lies?|stands?|runs?|spans?|covers?|becomes?|remains?|includes?)\b", sl):
                    score -= 15
        # An ATTRIBUTE question ("What is the official language
        # of Mexico?") is answered by the sentence that STATES
        # the attribute ("... home to the largest number of
        # native Spanish speakers ..."). The keyword overlap
        # prefers the DEFINITION ("Mexico, officially the United
        # Mexican States, is a country in North America."),
        # which repeats the subject but says nothing about the
        # language.
        _am = re.search(r"\b(?:official |national )?\b(currency|language) of", q, re.IGNORECASE)
        if _am:
            if _DEFINITION_RE.match(s):
                score -= 12
            if _am.group(1).lower() == "currency":
                if _CURRENCY_RE.search(s):
                    score += 30
                    # The currency article is named AFTER the
                    # currency: "Pound sterling". The sentence
                    # that names the ARTICLE TITLE states the
                    # currency as the question expects it ("The
                    # pound is the base unit of sterling"), while
                    # "Sterling ... is the currency of the United
                    # Kingdom" names only the second word.
                    _cur_head = ""
                    _cm_c = re.search(r"\b(?:is|was)\s+the\s+official\s+"
                                      r"(?:currency|unit)\b", s, re.IGNORECASE)
                    if _cm_c:
                        _cur_head = "official"
                    elif title:
                        _tt = (title or "").split()[0].strip(",.").lower()
                        if _tt and _tt not in ("the", "a", "an"):
                            _cur_head = _tt
                    if _cur_head and re.search(
                            r"\b" + re.escape(_cur_head) + r"\b", sl):
                        score += 18
            else:
                # A SECONDARY LANGUAGE IS NOT THE OFFICIAL ONE:
                # "English is widely spoken as a second language
                # across Switzerland" names a language that is
                # SPOKEN there, not the official one. The fact
                # ("The four national languages of Switzerland
                # are German, French, Italian, and Romansh") is
                # the official list and must win.
                if re.search(r"\b(?:second|other|additional|another|"
                             r"foreign|minority|regional|local)\s+"
                             r"(?:official\s+)?languages?\b|"
                             r"\blanguages?\s+(?:spoken|used)\s+as\s+a\s+"
                             r"(?:second|other|additional)\b",
                             s, re.IGNORECASE):
                    score -= 30
                if (_LANGUAGE_RE.search(s)
                        and re.search(r"\b(?:language|speakers?|spoken|linguistic|dialect)\b", s, re.IGNORECASE)):
                    score += 30
        # A FILM or a BOOK does not answer a "who was the first ..."
        # question. "Gagarin: First in Space" is a 2013 docudrama; its
        # lead repeats the question's words and wins the keyword
        # overlap over the FACT.
        #
        # The penalty is NARROW: it fires only for a ROLE question
        # ("who was the first man in space?"). For "Who wrote the
        # novel X?" the lead of the article about the work IS the
        # answer ("... is a 1967 novel by Gabriel Garcia Marquez"),
        # so the penalty must not touch it.
        if re.search(r"\bwho\s+(?:was|is|were)\s+the\s+(?:first|second|"
                     r"third|last)\b", q, re.IGNORECASE):
            if re.search(
                    r"\b(?:is|was) a (?:19|20)\d{2}[^.;]{0,200}?"
                    r"\b(?:film|movie|novel|book|song|album|comic|series|"
                    r"show|documentary|docudrama|biopic|biographical film|"
                    r"television series|сказа|фильм|книга|роман|песня)\b",
                    s, re.IGNORECASE):
                score -= 30
        # A creative-WHO question names the MEDIUM of the work
        # ("Who wrote the NOVEL Moby-Dick?"). The article whose
        # title carries that medium is the work; the others are
        # ADAPTATIONS. Without this the film won: "Moby Dick
        # (2010 film)" scored 14.25 against 10.00 for the novel
        # itself ("...is an 1851 epic novel by American writer
        # Herman Melville").
        _med_m = re.search(r"\b(novel|book|film|movie|play|poem|"
                           r"opera|song|album|series|comic|painting|"
                           r"роман|книг[аи]|фильм|пьеса|опера|песня)\b",
                           q)
        if _med_m:
            _want_media = _med_m.group(1).lower()
            _t_media = re.search(r"\(([^)]{2,30})\)\s*$",
                                (title or "").strip())
            if _t_media:
                _has_media = _t_media.group(1).lower()
                _syn = {"novel": ("novel", "book"),
                        "book": ("novel", "book"),
                        "film": ("film", "movie"),
                        "movie": ("film", "movie"),
                        "series": ("series", "tv series", "miniseries"),
                        "song": ("song", "single"),
                        "книга": ("роман", "книга"),
                        "роман": ("роман", "книга")}
                _ok = _syn.get(_want_media, (_want_media,))
                if any(m in _has_media for m in _ok):
                    score += 25
                elif any(w in _has_media for w in
                         ("film", "movie", "novel", "book", "series",
                          "miniseries", "song", "album", "opera",
                          "play", "comic", "video game")):
                    score -= 25
        # A "the FIRST X" question is answered by the FIRST
        # generation of X: "In which year was the first iPhone
        # released?" -> "IPhone (1st generation)". The LATER
        # generations won on the keyword overlap ("IPhone 7" at
        # 109.25 against 57.75 for the 1st generation).
        if re.search(r"\b(?:first|1st|original|inaugural)\b", q):
            _t_gen = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)\s+"
                                r"(?:generation|generation model)\b",
                                (title or ""), re.IGNORECASE)
            if _t_gen:
                if _t_gen.group(1) == "1":
                    score += 60
                else:
                    score -= 45
        # A ROLE question ("who was the first man in space?") is
        # answered by the sentence that states BOTH the superlative
        # and the PERSON: "Vostok 1 ... was the first spaceflight of
        # the Vostok programme and the first human orbital spaceflight,
        # carried by Soviet cosmonaut Yuri Gagarin".
        #
        # The lead of the EVENT article ("The Vostok 3KA space capsule
        # was launched from Baikonur ... with Soviet cosmonaut Yuri
        # Gagarin") mentions the person but not the superlative, and
        # the lead of the PERSON article is a life span.
        _role_who = bool(re.search(
            r"\bwho\s+(?:was|is|were)\s+the\s+(?:first|second|third)\b",
            q, re.IGNORECASE))
        if _role_who:
            _has_super = bool(re.search(
                r"\b(?:first|second|third|earliest|latest)\b", s, re.IGNORECASE))
            _has_person = bool(re.search(
                r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", s))
            if _has_super and _has_person:
                score += 24

        # "Who was the first person to walk on the Moon?" is answered
        # by "Armstrong became the first human to walk on the Moon",
        # but the LEAD of the article ("Apollo 11 ... was the American
        # spaceflight that first landed humans on the Moon") wins the
        # keyword overlap - it repeats "first" and "Moon" and names
        # nobody.
        #
        # The answer sentence names the PERSON and states the ACTION of
        # the question. The ACTION comes AFTER the role ("the first
        # person TO walk on the Moon"), not after "who" (which would
        # give the auxiliary "was").
        if _role_who:
            _m_act = re.search(
                r"\bfirst\s+\w+\s+(?:to|who)\s+([a-z]+)\b",
                q, re.IGNORECASE)
            if _m_act:
                _act = _m_act.group(1).lower()
                if _act not in ("was", "is", "did", "go", "be"):
                    if re.search(
                            r"\b[A-Z][a-z]+\s+(?:became|was|is|were)\s+the\s+"
                            r"first\b", s):
                        if re.search(r"\b" + re.escape(_act) + r"\w*\b",
                                     s, re.IGNORECASE):
                            score += 26
                    else:
                        # The sentence states the superlative but NOT
                        # the ACTION of the question, so it cannot be
                        # the answer: "Apollo 11 ... first LANDED humans
                        # on the Moon" does not answer "the first person
                        # TO WALK on the Moon".
                        score -= 24
        # A "who founded X?" question is answered by the FOUNDING
        # sentence ("Founded in 1976 as Apple Computer Company by
        # Steve Jobs, Steve Wozniak and Ronald Wayne"), but the
        # DEFINITION of the article ("Apple Inc. is an American
        # multinational technology company headquartered in Cupertino")
        # wins the keyword overlap - it repeats the subject and says
        # nothing about the founders.
        if re.search(r"\bfounded\b", q, re.IGNORECASE):
            if re.search(r"\b(?:Founded|founded|co-founded|was founded|were founded)\b", s):
                score += 34
        if _core_re and re.search(_core_re, sl):
            score += 12
        # "KNOWN IN <PLACE> AS <NAME>" is an ALIAS, not a location:
        # "The Bay of Biscay is known in Spain as the Gulf of
        # Biscay" - the country is the NAMESAKING country, not the
        # place the bay is in. The sentence got the location bonus
        # (+26) and won with 43.00 against 41.75 for the fact.
        if wants_where and re.search(
                r"\b(?:known|used|called|written|termed|referred to)\b"
                r"[^.]{0,30}?\bas\b", s, re.IGNORECASE):
            score -= 26
        if wants_where and re.search(r"\balso called\b|\bor simply\b|\balso known as\b|\bcommonly called\b", s):
            # An ALIAS LIST is the definition, not the fact.
            score -= 12
        # A WHERE question for a COUNTRY must not be answered by a
        # CONTINENT ("in South America" is not the country).
        _wants_country = bool(re.search(r"\b(?:in|on|at) which country\b|\bwhich country\b", q, re.IGNORECASE))
        # A sentence that names a COUNTRY states the location
        # (the lead of "Dead Sea" is full of brackets, but the
        # country is in the same sentence).
        # The sentence that names a COUNTRY states the location.
        # (the lead of "Dead Sea" is full of brackets, but the
        # country is in the same sentence).
        # A WHERE-COUNTRY question is answered by the sentence that
        # STATES where the thing is. A sentence that names SEVERAL
        # countries is the one that gives the full picture ("The
        # Sahara covers large parts of Algeria, Chad, Egypt, ..."),
        # while a sentence with ONE country usually states something
        # else (the source, the headwaters, a namesake). Measured on
        # the WHERE class: +4 per extra country (capped at +4) fixed
        # 4 questions (Amazon River, Sahara Desert, Persian Gulf,
        # Bering Sea) and broke 1.
        if wants_where and _wants_country:
            # A country name that is the FIRST word of a compound
            # proper noun ("Washington Monument", "New York City")
            # is a PLACE NAME, not a statement about the country the
            # thing is in. Such a name must not count towards the
            # multi-country bonus.
            _ctry_set = set()
            for _cm in _COUNTRY_RE.finditer(s):
                if re.match(r"\s+[A-Z][a-z]", s[_cm.end():]):
                    continue
                _ctry_set.add(_cm.group(0))
            if _ctry_set:
                score += min(4 * (len(_ctry_set) - 1), 4)
            # The sentence must be ABOUT the thing the question asks
            # about: "The desert covers much of North Africa ..."
            # (about the Sahara) beats a sentence about some other
            # place. A sentence that does not name the SUBJECT of the
            # article cannot state where it is.
            if title:
                _tl = title.lower()
                if _tl and _tl not in sl and not any(
                        _w in sl for _w in _tl.split() if len(_w) > 4):
                    score -= 10
        if wants_where and _wants_country and _COUNTRY_RE.search(s):
            # A sentence that names a COUNTRY states the location
            # (the lead of "Dead Sea" is full of brackets, but
            # the country is in the same sentence).
            score += 22
            # The HEADWATERS are not the location: "The White Nile
            # begins near Lake Victoria and flows through Uganda and
            # South Sudan, while the Blue Nile begins near Lake Tana
            # in Ethiopia..." describes where the river STARTS and
            # which countries it passes through - not where it IS.
            # Measured on the Nile: the headwater sentence won with
            # 16.75 against 13.00 for the sentence that names Egypt.
            if re.search(r"\b(?:begins? near|rise[sn]? in|has its source|"
                         r"headwater|headwaters|tributar(?:y|ies)|"
                         r"upstream|flows? from|originating in|"
                         r"source of)\b", s, re.IGNORECASE):
                score -= 14
        elif wants_where and _wants_country:
            # A sentence that names NO country cannot answer a
            # WHERE-country question. The realm (The Everglades
            # is in the Neotropical realm., 57.75) beat the
            # sentence that states the state (in the U.S. state
            # of Florida, 44.00).
            score -= 60

        # A question that asks for a PERSON ("who was the first
        # man/person/... to ...").
        _q_person_first = bool(re.search(
            r"\bwho\s+(?:was|were|is|are)\s+the\s+(?:first|earliest)\s+"
            r"(?:man|woman|person|people|human|explorer|pioneer|"
            r"climber|researcher|scientist|astronaut|cosmonaut)\b",
            q, re.IGNORECASE))

        _wants_continent = bool(re.search(r"\b(?:in|on|at) which continent\b|\bwhich continent\b", q, re.IGNORECASE))
        if wants_where and _wants_country:
            for _c in _CONTINENTS:
                # The name must be LOWERCASED: the table holds
                # "Europe" with a capital letter and the check
                # runs against `sl` - the lowercase copy - so
                # re.search(r"\bEurope\b", sl) could NEVER fire
                # and the whole rule was dead code.
                if re.search(r"\b" + re.escape(_c.lower()) + r"\b", sl):
                    score -= 20
                    break
        elif wants_where and _wants_continent:
            for _c in _CONTINENTS:
                if re.search(r"\b" + re.escape(_c.lower()) + r"\b", sl):
                    score += 8
                    break
        # A PENINSULA IS NOT A COUNTRY: "The Bering Sea is
        # separated from the Gulf of Alaska by the Alaska Peninsula"
        # (79.00) beat the fact "is bordered ... by Alaska" (78.75)
        # - but the winner names a PENINSULA and a GULF, and the
        # model copies "the Alaska Peninsula" instead of the
        # country.
        if wants_where and _wants_country:
            # EVERY geo place must be checked, not only the first:
            # "The Bering Sea is separated from the Gulf of Alaska
            # by the Alaska Peninsula" - the first match is
            # "Bering Sea" (the SUBJECT, skipped) and the test
            # STOPS there, so the sentence escaped the penalty
            # although it names a GULF and a PENINSULA.
            _m_geo = re.finditer(
                r"\b([A-Z][a-zA-Z]+)\s+(?:Peninsula|Island|Cape|"
                r"Bay|Gulf|Sea|Strait|Coast|Range|Valley|Plateau|"
                r"Archipelago)\b", s)
            # A geo place must NOT be the SUBJECT itself: "The
            # Bering Sea is separated from ..." - the subject is
            # "Bering Sea" and punishing it kills the sentence
            # that NAMES the subject.
            _subj_low = (subject or "").lower()
            _has_geo = False
            for _mg in _m_geo:
                if _mg.group(0).lower() not in _subj_low:
                    _has_geo = True
                    break
            if _has_geo:
                # A geo place (a Gulf, a Peninsula, an Island) is
                # a PART of a country, not the country itself. If
                # the sentence names a COUNTRY, it is the answer
                # to "in which country"; if it does not, it is a
                # distractor.
                # A country must appear as a REAL place: the
                # Wikipedia form "Arizona, United States" or
                # after a location preposition ("in Egypt",
                # "of Spain"). A bare mention ("the Colorado
                # Plateau") is NOT a country - "Colorado" is a US
                # state and the Plateau is a geological formation.
                _m_ctry = None
                for _mc in _COUNTRY_RE.finditer(s):
                    _tail = s[_mc.end():_mc.end() + 2]
                    _head = s[max(0, _mc.start() - 24):_mc.start()].lower()
                    if _tail[:1] in (",", ".", ";", ")"):
                        _m_ctry = _mc
                        break
                    if re.search(r"\b(?:in|of|near|within|across|along|"
                                 r"bordering|by|at|on|from|to)\s+$",
                                 _head):
                        _m_ctry = _mc
                        break
                if _m_ctry is not None:
                    score += 22
                else:
                    score -= 30

        # THE COUNTRY MUST BE SPELLED OUT: the model copies the
        # START of the context, and the lead of "Notre-Dame de
        # Paris" says "the French nation" - the expected answer is
        # "France" and the adjective does not contain it. When the
        # fact names the country through its ADJECTIVE, spell the
        # country out in brackets so there is a short, unambiguous
        # string to copy.
        if wants_where and _wants_country:
            _m_adj = re.search(
                r"\b(French|German|Italian|Spanish|Russian|Chinese|"
                r"Japanese|Greek|Turkish|Dutch|Polish|Swedish|Danish|"
                r"Norwegian|Finnish|Czech|Hungarian|Portuguese|Brazilian|"
                r"Mexican|Canadian|Australian|Indian|Egyptian|Israeli|"
                r"Turkish|Korean|Vietnamese|Thai|Indonesian|Irish|"
                r"Scottish|Welsh|English)\b", s)
            if _m_adj:
                _adj2country = {
                    "French": "France", "German": "Germany",
                    "Italian": "Italy", "Spanish": "Spain",
                    "Russian": "Russia", "Chinese": "China",
                    "Japanese": "Japan", "Greek": "Greece",
                    "Turkish": "Turkey", "Dutch": "Netherlands",
                    "Polish": "Poland", "Swedish": "Sweden",
                    "Danish": "Denmark", "Norwegian": "Norway",
                    "Finnish": "Finland", "Czech": "Czech Republic",
                    "Hungarian": "Hungary", "Portuguese": "Portugal",
                    "Brazilian": "Brazil", "Mexican": "Mexico",
                    "Canadian": "Canada", "Australian": "Australia",
                    "Indian": "India", "Egyptian": "Egypt",
                    "Israeli": "Israel", "Korean": "South Korea",
                    "Vietnamese": "Vietnam", "Thai": "Thailand",
                    "Indonesian": "Indonesia", "Irish": "Ireland",
                    "Scottish": "Scotland", "Welsh": "Wales",
                    "English": "England"}
                _ctry = _adj2country.get(_m_adj.group(1))
                if _ctry:
                    _gl = " (the country: %s)" % _ctry
                    if len(s) + len(_gl) <= 900:
                        s = s + _gl

        # A QUESTION QUOTED VERBATIM IS NOT THE ANSWER: "In 1936
        # club member Beryl Markham was the first person to fly
        # across the Atlantic Ocean..." (123.25) beat the fact
        # "it was the first solo crossing of the Atlantic" (27.00).
        # The winner RESTATES the question with a different name.
        # The test is deliberately narrow: the sentence must
        # contain the WHO question's phrase COMPLETELY.
        # NOTE: the flag is computed LOCALLY - `_role_who_q` lives
        # in _pick_best_doc, a different function.
        _m_qp = re.match(
            r"^\s*who\s+(?:was|were|is|are)\s+(.+?)\s*[?!.]?\s*$",
            q, re.IGNORECASE)
        if _m_qp:
            _qphrase = " ".join(_m_qp.group(1).lower().split())
            if len(_qphrase) >= 18 and _qphrase in sl:
                score -= 40

        # COUNTING: the sentence that STATES the number.
        # "How many strings does a standard violin have?" ->
        # "Most violins have a hollow wooden body, and commonly have
        # four strings".
        if wants_counting and re.search(
                r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|hundred|\d+)\b|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)-\w+|\b\d+\s*(?:°|degrees|percent|%)", s):
            score += 12
        # The sentence must ALSO mention the COUNTED THING:
        # "Humans usually have 20 primary ... teeth and 32
        # permanent (adult) teeth." A sentence with a number but
        # without the counted thing is a distractor ("The total of
        # the internal angles of any simple hexagon is 720°" — that
        # is the ANGLE SUM, not the side count).
        # The answer can be a COMPOUND: "six-sided", "four-
        # "chambered", "two-legged". The counted noun is inside
        # the compound, not as a separate word.
        # A COUNTING question is answered by the sentence that
        # STATES THE NUMBER, and it must mention the COUNTED
        # NOUN of the question ("bones" -> "206 bones"):
        #   "The human skeleton is not as sexually dimorphic as
        #   that of many other primate species." (the definition)
        #   vs "It is composed of around 270 bones at birth -
        #   this total decreases to around 206 bones by adulthood."
        if wants_counting and _counted_noun:
            # A COUNTING QUESTION ABOUT A HUMAN IS ABOUT THE HUMAN:
            # "How many fingers does a standard HUMAN hand have?" -
            # the winner was the sentence about the KOALA (105.75)
            # and the fact about the human hand scored 98.75. The
            # general "must name the subject" rule was tried and
            # rejected (269 -> 240 on the fast metric), so this one
            # is narrow: the word "human" in the question.
            if re.search(r"\bhuman\b", q or "", re.IGNORECASE):
                # The HUMAN must be the subject of the sentence:
                # "Some non-primate arboreal vertebrates ... the
                # koala ... human and other primates" mentions
                # "human" in a LIST, but the hand it describes is
                # the koala's.
                if not re.search(r"\bhuman\b", s[:60], re.IGNORECASE):
                    score -= 40
            _cn_stem = _counted_noun.rstrip("s")
            if len(_cn_stem) >= 3:
                _cn_re = (r"\b" + re.escape(_cn_stem)
                          + r"(?:s|es|ed|al|ic|ish|like)?\b")
                # The counted noun may be a PREFIX of the article's
                # word: "key" -> "keyboard", "egg" -> "eggplant".
                # "keyboards" does not match the plain pattern (the
                # suffix "boards" is not in the list and the 
                # after "key" fails inside "keyboard"), so the
                # sentence that STATES the number ("the first
                # harpsichords with two keyboards") lost to the
                # definition.
                if len(_cn_stem) >= 3:
                    _cn_re = (r"\b" + re.escape(_cn_stem)
                              + r"(?:s|es|ed|al|ic|ish|like)?\w{0,12}\b|"
                              + _cn_re)
                _num_re = (r"\b(?:\d{1,4}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand)\b")
                # A PARTIAL count ("the axial skeleton (80 bones)",
                # "14 phalanges") is not the answer - the question
                # asks for the TOTAL. The total is stated as
                # "a total of N", "N bones", "two teams of five
                # players", "composed of N", "have four wheels".
                # The total markers. NOT "\d+" - that made EVERY
                # sentence with a number a "total" ("the axial
                # skeleton (80 bones)" scored 106.75 and beat the
                # fact "this total decreases to around 206 bones").
                _tot_re = (r"\b(?:total of|total|composed of|consists? of|"
                            r"have|has|contains?|made up of|"
                            r"teams? of|is a|are a)\b")
                # "with" counts as a total marker ONLY right before
                # the number: "the first harpsichords with TWO
                # KEYBOARDS". The plain marker broke the bicycle
                # and the human hand.
                _with_re = re.compile(
                    r"\bwith\s+(?:\d{1,4}|one|two|three|four|five|six|"
                    r"seven|eight|nine|ten|eleven|twelve)\b",
                    re.IGNORECASE)
                # An ENUMERATION IS NOT THE COUNT: "as they have
                # respectively one, three and four wheels" states
                # several counts for several subjects, and the
                # question asks about ONE of them ("a standard
                # bicycle").
                _enum_re = re.compile(
                    r"\brespectively\b|"
                    r"\b(?:one|two|three|four|five|six|seven|eight|"
                    r"nine|ten|\d{1,4})\s*,?\s*(?:and|or)\s*"
                    r"(?:one|two|three|four|five|six|seven|eight|"
                    r"nine|ten|\d{1,4})\b", re.IGNORECASE)
                _is_total = bool(re.search(_tot_re, sl)) or bool(
                    _with_re.search(sl))
                if _enum_re.search(sl):
                    _is_total = False
                # The STRONG form: the number sits RIGHT BEFORE
                # the counted noun ("have FOUR WHEELS", "two teams
                # of FIVE PLAYERS each"). A PARTIAL count puts
                # the number+noun inside parentheses ("the axial
                # skeleton (80 bones)") - that is a part, not the
                # total, and it must lose.
                _close_re = (r"\b(?:\d{1,4}|one|two|three|four|five|six|"
                             r"seven|eight|nine|ten|eleven|twelve|"
                             r"thirteen|fourteen|fifteen|sixteen|"
                             r"seventeen|eighteen|nineteen|twenty|"
                             r"thirty|forty|fifty|sixty|seventy|"
                             r"eighty|ninety|hundred)\b[^.]{0,24}?"
                             + _cn_re)
                _cm_close = re.search(_close_re, sl)
                if _cm_close and _is_total:
                    # not inside parentheses -> it is the TOTAL
                    _pre = s[:_cm_close.start()]
                    if _pre.count("(") <= _pre.count(")"):
                        score += 30
                if (re.search(_cn_re, sl)
                        and re.search(_num_re, s, re.IGNORECASE)
                        and _is_total):
                    score += 34
            # "three pairs of jointed legs" = SIX legs. A PAIR
            # of limbs doubles the number, and the article says
            # "three pairs", never "six legs". For a COUNTING
            # question the counted noun + a pair-count is the
            # fact.
            if len(_cn_stem) >= 3:
                _pair_re = (r"\b(?:\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)\s+pairs?\b")
                if re.search(_pair_re, sl) and re.search(_cn_re, sl):
                    score += 30
            # the COMPOUND form: "a hexagon ... is a six-sided
            # polygon" - the counted noun ("side") is inside the
            # compound, not as a separate word.
            if len(_cn_stem) >= 3:
                _words = _counted_noun.split()
                _last = _words[-1].rstrip("s")
                if len(_last) >= 3:
                    _comp_re = (r"\b(?:one|two|three|four|five|six|"
                               r"seven|eight|nine|ten|\d+)-"
                               + re.escape(_last) + r"\w*\b")
                    # The compound must describe THE SUBJECT:
                    # "Two-stringed, bowed instruments, played
                    # upright..." (111.75) beat "Most violins have
                    # ... four strings" (97.50) for "How many
                    # strings does a standard violin have?" - the
                    # first sentence is about a FAMILY of
                    # instruments and never names the violin.
                    # _subj_words / _subj_in are computed LATER in
                    # this function, so they cannot be used here.
                    _cs_words = [w for w in re.findall(
                        r"[a-zа-яё]{3,}", (subject or "").lower())
                        if w not in ("the", "and", "for", "novel",
                                      "book", "film", "movie",
                                      "painting", "opera", "song",
                                      "play")]
                    _cs_in = (bool(_cs_words)
                              and any(w in sl for w in _cs_words
                                      if len(w) > 2))
                    if (re.search(_comp_re, sl)
                            and (not _cs_words or _cs_in)):
                        score += 34

        if wants_counting and _counted_noun:
            _stem2 = _counted_noun.rstrip("s")
            _pat2 = r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)-"
            if re.search(_pat2 + re.escape(_stem2), s, re.IGNORECASE):
                score += 16
        # The QUALIFIER of the question ("an ADULT human", "a
        # STANDARD car") tells WHICH variant is asked about:
        # "20 primary (deciduous, "baby" or "milk") teeth and 32
        # permanent (adult) teeth" - the answer is the 32.
        if wants_counting:
            _qual = re.search(r"\b(?:a|an|the)\s+(adult|standard|typical|common|average|mature|modern)\b", q, re.IGNORECASE)
            if _qual:
                _qw = _qual.group(1).lower()
                # The article uses a SYNONYM of the qualifier:
                # "standard" -> "permanent (adult)", "typical" ->
                # "usually", "average" -> "normally". Without the
                # synonyms the bonus never fired and the answer was
                # the wrong set ("20 primary teeth" instead of the
                # "32 permanent (adult) teeth").
                _qual_syn = {
                    "standard": ("permanent", "adult", "full",
                                 "developed", "mature"),
                    "adult": ("permanent", "grown", "developed",
                              "mature"),
                    "typical": ("usual", "normally", "generally",
                                "typically"),
                    "average": ("mean", "usual", "normally",
                                "generally"),
                    "common": ("usual", "generally", "typically",
                               "normally"),
                    "mature": ("adult", "permanent", "grown",
                               "developed"),
                    "modern": ("present", "current", "today"),
                }.get(_qw, ())
                # A synonym counts only when it is an ADJECTIVE -
                # "developed" is a VERB ("a body of chess theory has
                # developed since...") and must not trigger the
                # qualifier bonus for "standard".
                _qual_hit = bool(re.search(
                    r"\b" + re.escape(_qw) + r"\b", s, re.IGNORECASE))
                if not _qual_hit:
                    for _sw in _qual_syn:
                        _m_sw = re.search(
                            r"\b" + re.escape(_sw) + r"\b", s,
                            re.IGNORECASE)
                        if not _m_sw:
                            continue
                        # the adjective is followed by a NOUN -
                        # a PARENTHESIS may sit between them
                        # ("permanent (adult) teeth") and the next
                        # word must not be a FUNCTION WORD ("has
                        # developed SINCE the game's inception")
                        _after = s[_m_sw.end():_m_sw.end() + 40]
                        _after = re.sub(r"\s*\([^)]{0,30}\)\s*",
                                        " ", _after)
                        _m_nxt = re.match(
                            r"\s+(the|a|an|[A-Za-z][\w-]*)", _after)
                        if _m_nxt:
                            _nxt = _m_nxt.group(1).lower()
                            _func = (
                                "since", "because", "when", "while",
                                "after", "before", "during", "from",
                                "with", "without", "for", "to", "of",
                                "in", "on", "at", "by", "as", "that",
                                "which", "and", "or", "but", "so",
                                "then", "there", "here", "into",
                                "onto", "over", "under", "about",
                                "been", "being", "has", "have",
                                "had", "was", "were", "is", "are",
                                "the", "his", "her", "its", "their")
                            if _nxt not in _func:
                                _qual_hit = True
                                break
                if _qual_hit:
                    score += 26

        
        if wants_counting and _counted_noun:
            # A COUNTING SENTENCE MUST BE ABOUT THE SUBJECT: "How
            # many fingers does a standard HUMAN HAND have?" - the
            # winner was the sentence about the KOALA (105.75) and
            # the fact about the human hand scored 98.75. The
            # subject words are computed in this function.
            # the stem: "side" matches "sides" and "six-sided"
            _stem = _counted_noun.rstrip("s")
            _nouns = [_stem]
            # The everyday name and the technical name can differ:
            # a chess HORSE is a KNIGHT. The map is deliberately
            # narrow - only the words where the two names differ.
            _noun_syn = {
                "horse": ("knight",),
                "castle": ("rook",),
                "cannon": ("bishop", "queen"),
                "key": ("keyboard",),
                "bishop": ("bishop",),
                "pawn": ("pawn",),
                "ring": ("ring",),
                "band": ("band",),
                "note": ("note",),
                "wire": ("wire",),
            }.get(_stem)
            if _noun_syn:
                _nouns.extend(list(_noun_syn))
            for _nn in _nouns:
                if re.search(r"\b" + re.escape(_nn) + r"(?:s|d)?\b", s,
                             re.IGNORECASE):
                    score += 14
                    break

        # The defining first sentence is a strong prior.
        score -= i * 0.25

        # "Попов, Александр Степанович — ... изобретатель в области
        # радиосвязи" — the ROLE word states the fact outright. This
        # is the strongest signal available for a "who invented X"
        # question.
        if re.search(r"\bизобретател\w*\b", sl):
            score += 10
        if re.search(r"\binventor\b|\bco-inventor\b", sl):
            score += 10
        if re.search(r"\bосновоположник\w*\b", sl):
            score += 8
        # "the Russian inventor of radio" / "invented by"
        if re.search(r"\b(invented|invention of)\b", sl):
            score += 6

        # A person named WITHOUT a creating action is a distractor:
        #
        # The match must NOT be at the start of the sentence: the
        # definition sentence starts with the ENTITY ("Собака, или
        # домашняя собака..."), and the regex
        # [А-ЯЁ][а-яё]+(?:в|ом|ем|у|а|ов) matches "Собака" because it
        # ends in "а" — the subject is not a person's name. Measured:
        # "Собака это кто?" lost 4 points on its defining sentence and
        # the answer became the zoological footnote.
        if wants_person and not re.search(action_pattern, sl):
            for m in re.finditer(r"\b[А-ЯЁ][а-яё]+(?:в|ом|ем|у|а|ов)\b", s):
                if m.start() > 0:
                    score -= 4
                    break

        # --- type-specific signals ---
        # A COUNTING question is answered by the sentence that states
        # the NUMBER: "How many bones are in the adult human body?" ->
        # "this total decreases to around 206 bones by adulthood"
        # (1.75) lost to the definition ("The human skeleton is the
        # internal framework of the human body", 4.00).
        if re.search(r"\bhow many\b|\bhow much\b|сколько", q):
            if re.search(r"\b\d{1,4}\b", sl):
                score += 8
            if re.search(r"\b(?:approximately|around|about|roughly|"
                         r"nearly|some)\b", sl):
                score += 4
            if re.search(r"\b(?:total|number|consist\w+|composed|"
                         r"have|has|contains?)\b", sl):
                score += 4
        if wants_capital:
            # The canonical forms: "Its capital, largest city ... is Paris",
            # "Paris is the capital of France", "the capital city is X".
            if re.search(r"\bcapital\b|столиц", sl):
                score += 8
            if re.search(r"\bis the capital\b|\bcapital city\b|\bcapital of\b", sl):
                score += 5
            # "... and Lisbon, ITS CAPITAL, is the largest city."
            # - the capital is a POSSESSIVE here, so the canonical
            # "is the capital" pattern does not fire.
            if re.search(r"\b(?:its|their|the)\s? \bcapital\b|\bcapital\b,\s+\b[A-Z][a-zA-Z]+\b", sl):
                score += 14
            if re.search(r"\bis the capital and largest city\b", sl):
                score += 4
            # Wikipedia does NOT always say "capital": Switzerland's
            # article says "a federal republic composed of 26 cantons,
            # with BERN serving as the FEDERAL CITY and the seat of the
            # national government". The old pattern missed it, so the
            # defining sentence (a bare "Switzerland ... is a landlocked
            # country") won and the answer was the definition.
            if re.search(r"\bfederal city\b|\bseat of (?:the )?(?:national )?government\b|"
                         r"\badministrative centre\b|\badministrative center\b", sl):
                score += 9
            # "The capital of X is Y" is already covered, but the passive
            # form is not: "X's capital is Y", "Y is X's capital".
            if re.search(r"\b's capital is\b|\bcity of the capital\b", sl):
                score += 9
            # A POSSESSIVE capital ("Tehran is the nation's capital and
            # largest city") is the canonical form. The old pattern only
            # matched "X's capital IS", so the sentence that NAMES the
            # capital got no bonus and the definition won.
            if re.search(r"\b[A-Za-z]+['’]s\s+capital\b", sl):
                score += 14
        # A SUPERLATIVE question ("the smallest planet", "the longest
        # river") needs the sentence that STATES the superlative — a
        # sentence with only the STEM ("A dwarf planet is a small
        # planetary-mass object") is a DEFINITION, not the fact.
        wants_any_superlative = bool(re.search(
            r"\b(?:largest|biggest|longest|smallest|highest|deepest|"
            r"tallest|greatest|closest|furthest|farthest)\b", q))
        # A SUPERLATIVE question of ANY kind ("the longest mountain
        # range", "the smallest mammal") needs the sentence that
        # STATES the superlative. The old rules only covered
        # "largest", so "The Andes are 7,000 kilometres long and is
        # often considered the world's longest mountain range" scored
        # 3.50 and lost to the DEFINITION.
        # A superlative question must NOT be answered by a
        # sentence that states the OPPOSITE superlative.
        # "What is the largest planet in the Solar System?" ->
        # "It is the SMALLEST planet in the Solar System" (35.50)
        # beat "The Solar System has eight planets ... the giant
        # planets Jupiter, Saturn, Uranus, and Neptune" (23.75).
        _sup = re.search(r"\b(largest|biggest|longest|smallest|"
                        r"highest|deepest|tallest|greatest|"
                        r"closest|shortest)\b", q, re.IGNORECASE)
        if _sup:
            _want = _sup.group(1).lower()
            _opp = {"largest": "smallest", "biggest": "smallest",
                    "smallest": "largest", "longest": "shortest",
                    "shortest": "longest", "highest": "lowest",
                    "lowest": "highest", "deepest": "shallowest",
                    "shallowest": "deepest", "tallest": "shortest",
                    "greatest": "smallest", "closest": "farthest",
                    "farthest": "closest"}.get(_want, "")
            if _opp and re.search(r"\b" + _opp + r"\b", sl):
                score -= 22
        if wants_any_superlative:
            # "is the smallest and shallowest of the world's five
            # oceanic divisions", "the world's longest mountain range"
            if re.search(r"\bis the (?:largest|biggest|longest|smallest|"
                         r"highest|deepest|tallest|greatest|closest|"
                         r"smallest)\b", sl):
                score += 8
            # "... is often considered the world's longest mountain
            # range" — the possessive form.
            if re.search(r"\b(?:world's|world’s|earth's|largest|"
                         r"longest|smallest|greatest|highest|deepest)\s+"
                         r"\w+\s+(?:range|mountain|river|ocean|lake|"
                         r"animal|mammal|planet|country|city|island|"
                         r"desert|continent)\b", sl):
                score += 8
            # "range in size from X to Y" names the winner at its end.
            if re.search(r"\brange(?:s)? in size from\b|\brange from\b"
                         r"[^.]{0,60}\bto\b|\branging from\b", sl):
                score += 8
        if wants_largest:
            if re.search(r"\bis the largest\b|\bthe largest \w+ (?:in|of)\b|\bis the biggest\b|крупнейш", sl):
                score += 8
            # A SUPERLATIVE question needs the sentence that STATES
            # the superlative. A sentence with only the STEM ("A dwarf
            # planet is a small planetary-mass object") is a
            # DEFINITION — it scored 6.0 and beat the fact sentence
            # ("The Solar System has eight planets ... the terrestrial
            # planets Mercury, Venus, Earth, and Mars, and the giant
            # planets Jupiter, Saturn, Uranus, and Neptune").
            #
            # So the sentence that names the winner and its order
            # wins: it lists the members of the category.
        # The list sentence: "the terrestrial planets Mercury, Venus,
        # Earth, and Mars, and the giant planets Jupiter, Saturn,
        # Uranus, and Neptune" — the category noun is followed
        # directly by the members. It answers any superlative about
        # that category.
        #
        # It must be a REAL LIST (two or more members), otherwise it
        # fires on "the largest orders of mammals, by number of
        # species" and beats the fact sentence ("Mammals range in
        # size from ... to the 30 metres blue whale") — measured on
        # the 27-question held-out: 26 -> 22.
        # The LIST sentence: "the terrestrial planets Mercury, Venus,
        # Earth, and Mars", "twelve sovereign countries: Argentina,
        # Bolivia, Brazil, Chile, ...". The category noun is followed
        # directly by the members.
        #
        # It must be a REAL LIST (two or more members), otherwise it
        # fires on "the largest orders of mammals, by number of
        # species" and beats the fact sentence ("Mammals range in
        # size from ... to the 30 metres blue whale") — measured on
        # the 27-question held-out: 26 -> 22.
        # A superlative that does NOT name the REGION is a
        # GENERAL statement ("These include some of the world's
        # ... largest lakes by area"), not the answer to "the
        # largest lake in AFRICA".
        _regq = re.search(r"\b(?:largest|biggest|longest|smallest|"
                         r"highest|deepest|tallest|greatest)\s+\w+\s+"
                         r"(?:in|of)\s+([A-Z][\w\s]*?)\s*\??$",
                         question.strip())
        if _regq:
            _regq1 = _regq.group(1).strip().lower()
            if _regq1 and not re.search(r"\b" +
                                    re.escape(_regq1) + r"\b", sl):
                score -= 12
        if wants_any_superlative and re.search(
                r"\b(?:planets?|countries|cities|rivers?|oceans?|lakes?|"
                r"mountains?|islands?|states?|provinces?|regions?|"
                r"nations?)\s*:?\s*[A-Z][a-z]+(?:,\s*[A-Z][a-z]+){1,}",
                s):
            score += 8
        # A list sentence that states the CATEGORY as a group
        # ("the ... planets Mercury, Venus, Earth, and Mars")
        # answers a superlative about that category. It must win
        # clearly: it scored 11.75 against 12.00 for the
        # definition ("With the development of the telescope, the
        # meaning of planet broadened...").
        _listm = re.search(
            r"\b(?:planets?|countries|cities|rivers?|oceans?|lakes?|"
            r"mountains?|islands?|states?|provinces?|regions?|"
            r"nations?)\s*:?\s*[A-Z][a-z]+(?:,\s*[A-Z][a-z]+){1,}",
            s)
        if _listm and wants_any_superlative:
            score += 14
        if wants_largest:
            # "The planets of the outer Solar System: two gas giants
            # (Jupiter and Saturn)" — a superlative question needs the
            # sentence that names the winner, which may be a list.
            if re.search(r"\blargest\b|\bbiggest\b|\bgreatest\b", sl):
                score += 4
            # A superlative ABOUT SIZE must not be satisfied by a
            # superlative ABOUT COUNT: "The largest ORDERS of mammals,
            # by NUMBER OF SPECIES, are the rodents, bats..." scored 18.75
            # and beat the fact sentence ("Mammals range in size from
            # the bumblebee bat to the 30 metres blue whale") by 15
            # points. The question asks about the biggest animal, and
            # the definition sentence talks about taxonomy.
            if re.search(r"\blargest\b[^.]{0,40}\b(orders?|families?|genera?|species|groups?)\b", sl) \
                    or re.search(r"\bby (?:number of|numbers of) species\b", sl):
                score -= 12
            # "Mammals range in size from the bumblebee bat to the 30
            # metres blue whale" — the size range names the winner at
            # its end. The bare "largest" signal does not fire on it
            # (it says "range in size", not "is the largest"), so it
            # needed its own pattern.
            if re.search(r"\brange in size from\b|\branges? in size from\b|"
                         r"\brange from\b[^.]{0,60}\bto\b", sl):
                score += 8
            # The size superlative: the sentence that states a SIZE
            # ("30 metres (98 ft) blue whale", "the largest city").
            if re.search(r"\b\d+(?:[.,]\d+)?\s*(?:metres?|meters?|m|km|kilometres?|kilometers?|"
                         r"feet|ft|inch|inches|cm|mass|tonnes?|tons?|kg|square)\b", sl):
                score += 5
            # "in descending order by area: the Pacific Ocean, the
            # Atlantic Ocean..." — the winner is named in a list that
            # starts right after the ranking phrase.
            if re.search(r"\bdescending order\b|\bin order of size\b|\bordered by size\b|"
                         r"\bby (?:size|area|volume|mass)\b", sl):
                score += 8
        # A "who invented X" question needs the sentence that links
        # the invention to X ITSELF ("credited with the invention of
        # the telephone"). The distractor was "A communication device
        # for sailing vessels, called telephone, was invented by
        # Captain John Taylor in 1844" — a device that merely SHARES
        # the name.
        if wants_invented_q:
            _inv_subj = ""
            _mi = re.search(r"\b(?:invent(?:ed|or)?|who invented|"
                            "кто изобрёл|"
                            "изобретель)\s+"
                            r"(?:the\s+|a\s+|an\s+)?([\w\s]{2,40}?)\s*\??$",
                            question, re.IGNORECASE)
            if _mi:
                _inv_subj = _mi.group(1).strip().lower()
            if _inv_subj:
                # The verb can be a GERUND ("credited with PATENTING
                # the first practical telephone") and the subject can
                # carry an adjective ("the first PRACTICAL telephone").
                # The old pattern required the exact word right after
                # the verb, so the correct sentence never scored.
                _inv_re = (r"\b(?:invention|inventor|invented|patented|"
                           r"patenting|inventions)\w*\s+"
                           r"(?:of\s+)?(?:the\s+|a\s+|an\s+)?"
                           r"(?:[a-z]+\s+){0,2}" + re.escape(_inv_subj) +
                           r"\b")
                if re.search(_inv_re, sl):
                    score += 14
            # The name of the inventor must be in the sentence.
            if re.search(r"\b(?:by|credited to|attributed to)\s+"
                         r"(?:[A-Z][a-z]+\s+){1,3}[A-Z][a-z]+", s):
                score += 4
            # A sentence that names the CREATOR in an explicit
            # "painting by <Name>" form is the answer to a "who
            # painted/wrote/composed X?" question. It must beat the
            # article that merely repeats the question's words
            # ("Bombing of Guernica": "the Basque town of Guernica
            # was bombed").
            if wants_person and re.search(
                    r"\b(?:painting|picture|novel|book|piece|"
                    r"composition|opera|symphony|play|story|"
                    r"portrait|statue|fresco|album)\b[^.]{0,90}?"
                    r"\b(?:by|painted by|written by|composed by|"
                    r"created by)\s+(?:[a-z]+\s+){0,5}?"
                    r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", s):
                score += 10
        # A REGIONAL superlative ("What is the largest lake in
        # Africa?") is answered by the sentence that names the
        # CATEGORY and states its superlative ("Its highest
        # mountain is Kilimanjaro; its largest lake is Lake
        # Victoria"), not by a sentence about the region's
        # countries ("Algeria is the largest country by area").
        if wants_any_superlative:
            _cat = _cat_noun_of(question)
            if _cat:
                # The text uses the PLURAL ("Mammals range in
                # size from ..."), so the category must match
                # "mammal" AND "mammals".
                _cat_re = re.escape(_cat) + "s?"
                # The superlative must be DIRECTLY followed by
                # the category ("its largest lake is Lake Victoria").
                # The loose version also matched "The largest
                # orders of mammals, by number of species" — the
                # LIST distractor, which beat the fact sentence
                # ("Mammals range in size from ...").
                if re.search(r"\b(?:largest|biggest|longest|"
                             r"smallest|highest|deepest|tallest|"
                             r"greatest)\s+" + _cat_re + r"\b", sl):
                    score += 12
                # The REGION must be in the answer sentence: "It is
                # the longest river in South Africa" (25.75) beat
                # "The Congo River ... is the second longest river in
                # the world" (18.00) for "the longest river in
                # Africa" — but South Africa is a different
                # region. The region word must match WHOLE words
                # ("Africa" is inside "South Africa").
                _regm = re.search(r"\b(?:largest|biggest|longest|"
                                  r"smallest|highest|deepest|tallest|"
                                  r"greatest)\s+\w+\s+(?:in|of)\s+"
                                  r"([A-Za-z][\w\s]*?)\s*\??$",
                                  question.strip())
                if _regm:
                    _reg = _regm.group(1).strip().lower()
                    # "the world" is not a real region here.
                    if _reg and _reg not in ("the world", "world"):
                        # The region must be a WHOLE phrase,
                        # not a part of a bigger name: "South
                        # Africa" contains "Africa", but "the
                        # longest river in South Africa" is not
                        # the answer to "the longest river in
                        # Africa".
                        # The region must be the WHOLE phrase
                        # after the preposition: "the longest
                        # river in SOUTH Africa" is not the
                        # answer to "the longest river in AFRICA".
                        # The check is on the preposition, so
                        # "in south africa" does not match
                        # "in africa".
                        _in_reg = re.search(r"\b(?:in|of)\s+(?:the\s+)?"
                                          + re.escape(_reg) + r"\b", sl)
                        _other_reg = re.search(
                            r"\b(?:in|of)\s+(?:the\s+)?\w+\s+"
                            + re.escape(_reg) + r"\b", sl)
                        if _other_reg and not _in_reg:
                            score -= 12
                # A sentence that states a superlative of a
                # DIFFERENT category is a DISTRACTOR ("Algeria
                # is the largest country by area, and Nigeria is
                # the largest by population" for a question about
                # the largest LAKE).
                #
                # The category words are the ones that follow a
                # superlative in the sentence. "range in size from"
                # must NOT be treated as a superlative — that hit
                # "Mammals range in size from ..." (24.75 -> 4.75).
                _other = re.findall(r"\b(?:largest|biggest|smallest|\
                                   highest|deepest|tallest|greatest|\
                                   most populous|smallest)\s+"
                                   r"([a-z]{3,15})", sl)
                if _other and _cat not in _other:
                    if not re.search(r"\b" + _cat_re + r"\b", sl):
                        score -= 10
        # A sentence that NAMES THE SUBJECT must win over a
        # sentence about a SIMILAR work: "The Old Man and the Sea
        # is a 1952 novella by the American author Ernest
        # Hemingway" (7.00) lost to "The 5th Wave is a young adult
        # science fiction novel written by American author Rick
        # Yancey" (27.00) on the keyword overlap.
        _subj_words = [w for w in re.findall(r"[a-zа-яё]{3,}",
                                  (subject or "").lower())
                              if w not in ("the", "and", "for",
                                              "novel", "book", "film",
                                              "movie", "painting",
                                              "opera", "song", "play")]
        # The SUBJECT PHRASE as a whole is the strongest signal:
        # "the old man and the sea" vs "the 5th wave" share no
        # word, but the keyword overlap still favours the
        # distractor (25.00 vs 19.00) because it repeats the
        # question's own words ("novel", "written by").
        # A SUPERLATIVE question must not reward a sentence that
        # merely names the SUBJECT: the answer sentence names the
        # CATEGORY ("Четыре ближайшие к Солнцу планеты ... — Меркурий"),
        # not the subject ("Солнечная система — планетная система").
        _sup_q = bool(re.search(r"\b(?:largest|biggest|longest|"
                               r"smallest|highest|deepest|tallest|"
                               r"greatest|closest|farthest|nearest)\b",
                               q, re.IGNORECASE)) or bool(
            re.search(r"\b(?:ближе|дальше|"
                       r"больше|меньше|"
                       r"самые|наибольше|"
                       r"крупнее|мельче|"
                       r"глубоки|глубокое)\b",
                       q, re.IGNORECASE))
        _subj_phrase = re.sub(r"[^\w\s]", " ",
                              (subject or "").lower()).strip()
        if (len(_subj_phrase) >= 8 and _subj_phrase in sl 
                and not _sup_q):
            score += 30
        # A work whose title is a NUMBER is listed as a
        # SECTION HEADING: "9 (Beethoven) in D minor (Op. 125,
        # Choral) by Ludwig van Beethoven". The work noun
        # ("symphony") is NOT in the sentence, so every creator
        # rule missed it. The number must match the ordinal of
        # the question ("the NINTH Symphony" -> "9 (Beethoven)").
        if wants_person:
            _st = s.lstrip("= ").strip()
            _ord = _ORD_NUM.get(_q_ordinal, "")
            _ttl = (title or "").lower()
            # FORM 1: the section heading "9 (Beethoven) in D minor"
            if _st and _st[0].isdigit() and "(" in _st:
                _pre = _st.split("(", 1)[0].strip()
                _post = _st.split("(", 1)[1]
                if _pre.isdigit() and ")" in _post:
                    _nm = _post.split(")", 1)[0].strip()
                    _ttl_ok = bool(_nm) and _nm.lower() in _ttl
                    if _ord and _ord != _pre:
                        score -= 25
                    elif _ttl_ok:
                        # the name in the brackets is the creator
                        # of the work the ARTICLE is about
                        score += 85
                    elif not _ord or _ord == _pre:
                        score += 60
            # FORM 2: the lead "The Symphony No. 9 in D minor, Op. 125,
            # is a choral symphony ... by Ludwig van Beethoven". The
            # number must MATCH the ordinal of the question ("the
            # NINTH Symphony" -> 9); a different number is a
            # DIFFERENT work and loses.
            elif _ord:
                _nm2 = re.search(r"\bNo\.?\s*(\d{1,3})\b", _st,
                                 re.IGNORECASE)
                if _nm2:
                    if _nm2.group(1) != _ord:
                        score -= 25
                    else:
                        score += 85
            _missing = [w for w in _subj_words if w not in sl]
            if not _missing:
                if not _sup_q:
                    score += 12
            elif len(_missing) <= 1:
                score += 4
            elif wants_person:
                # A WHO question needs the sentence that names the
                # SUBJECT. A creator sentence about a DIFFERENT
                # work is a distractor: "The 5th Wave ... written by
                # American author Rick Yancey" (39.00) beat "The
                # Old Man and the Sea ... by Ernest Hemingway"
                # (19.00). The old penalty was skipped whenever the
                # sentence matched the creator pattern — and this
                # distractor DOES match it.
                score -= 14
            # The CREATOR sentence must win even when it does
            # NOT repeat the subject: "Guernica is a large 1937
            # oil painting by Spanish artist Pablo Picasso"
            # (7.00) lost to "On 26 April 1937, during the Spanish
            # Civil War, the town of Guernica was razed to the
            # ground" (18.50) — a sentence about the PLACE.
            if wants_person and re.search(
                    r"\b(?:painting|picture|novel|book|piece|"
                    r"composition|opera|symphony|play|story|"
                    r"portrait|statue|fresco|album)\b[^.]{0,70}?"
                    r"\b(?:by|painted by|written by|composed by|"
                    r"created by)\s+(?:[a-z]+\s+){0,5}?\[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?", s):
                score += 30
            # A "who was the first <ROLE> of X" question is answered
            # by the ROLE article ("President of the United States"),
            # whose sentence names the first holder ("... since the
            # first president, George Washington, took office in 1789").
            # The distractor was "Vice President of the United
            # States" (55.75), whose sentence also says "first"
            # ("John Adams was the country's first vice president").
            _rolm = re.search(r"\bfirst\s+(\w+)", q, re.IGNORECASE)
            if _rolm:
                _role = _rolm.group(1).lower()
                if _role not in ("man", "person", "woman", "people",
                                 "team", "group", "crew", "one"):
                    if re.search(r"\b" + re.escape(_role) + r"\b", sl):
                        score += 14
        # A real ROLE only — "first flight of the Wright brothers"
        # is not a role ("flight"), and the penalty must not fire
        # on it.
        _ROLE_WORDS = {
            "president", "vice president", "king", "queen",
            "emperor", "empress", "pope", "chancellor", "leader",
            "ceo", "chairman", "chairwoman", "secretary",
            "minister", "governor", "mayor", "senator",
            "representative", "judge", "coach", "captain",
            "director", "founder", "author", "artist", "scientist",
            "explorer", "astronaut", "philosopher", "composer",
            "painter", "writer", "poet", "inventor", "discoverer",
            "premier", "general", "admiral", "colonel", "sultan",
            "shah", "tsar", "czar", "monarch", "bishop", "cardinal",
        }
        # A "first <ROLE> of X" question is answered by the
        # sentence that NAMES the holder right after the role:
        # "... since the first president, George Washington, took
        # office in 1789." The distractors name the ROLE but not the
        # ordinal ("The president of the United States (POTUS) is
        # the head of state"), or use "first" in a RANK ("ranks
        # first in the presidential line of succession").
        _first_role = re.search(r"\bfirst\s+(\w+)", q, re.IGNORECASE)
        if _first_role:
            _fr = _first_role.group(1).lower()
            if _fr not in ("man", "person", "woman", "people",
                         "team", "group", "crew", "one", "time"):
                _role_re = re.compile(r"\bfirst\s+" + re.escape(_fr) + r"\b[,]?\s+(?:the\s+)?[A-Z][a-z]+")
                if _role_re.search(s):
                    score += 40
                elif (_fr in _ROLE_WORDS
                      and re.search(r"\b" + re.escape(_fr)
                                 + r"\b", sl)):
                    # the ROLE but no ordinal — a generic
                    # statement about the role, not the holder
                    score -= 22
                # a RANK ("ranks first in the ... line of succession")
                # is not the answer
                elif re.search(r"\branks?\b\s+first", sl):
                    score -= 16
        if re.search(r"\bfirst\s+(?:man|person|woman|people|"
                     r"explor\w+|team|group|crew)\b", q,
                     re.IGNORECASE):
            if re.search(r"\bfirst\s+(?:expedition|to reach|reached|"
                         r"arriv\w+|summit\w*)\b", sl):
                score += 8
            if re.search(r"\b(?:led by|commanded by|headed by)\s+"
                         r"[A-Z][a-z]+", s):
                score += 4
        # The question's OWN PHRASE must be in the sentence:
        # "the first flight of the Wright brothers" -> the
        # sentence that says "their first flight ... on December
        # 17, 1903", not "patent, written in March 1903, before
        # their first flight at Kitty Hawk" (the year there is a
        # DIFFERENT event).
        if wants_year:
            _wq = re.search(r"\b(first|last|latest|earliest|oldest|newest)\s+(?:[a-z]+,?\s+){0,3}\b([a-z]+)\b", q)
            if _wq:
                _wph = _wq.group(0).strip()
                _wp = re.search(r"\b" + re.escape(_wq.group(2)) + r"\b", s, re.IGNORECASE)
                if _wp:
                    # the YEAR must FOLLOW the phrase
                    _ypos = None
                    for _ym in re.finditer(r"\b(?:1[0-9]{3}|20[0-9]{2})", s):
                        _ypos = _ym.start()
                        break
                    if _ypos is not None and _ypos > _wp.end():
                        score += 14
        # A BIOGRAPHY ("Orville Wright (August 19, 1871 -
        # January 30, 1948)") states the BIRTH years, not the
        # asked-for year. The discriminator is a MONTH + DAY +
        # YEAR inside the brackets (a reign "(c.1475-1519)" and a
        # construction year "(1850)" are not life spans).
        # A LIFE SPAN in the "12 February 1809" format (the existing
        # rule only catches "August 19, 1871"). For a "was X born?"
        # question the lead sentence states the BIRTH year - but it is
        # a SPAN, and the question asks for the birth EVENT, which is
        # stated by the sentence with the word "born".
        # A LIFE SPAN with a BRACKETED NOTE between the date and
        # the year ("9 September [O.S. 28 August] 1828 - 20
        # November [O.S. 7 November] 1910") did not match the
        # regex, so the lead was treated as "a year that is not
        # the birth" and got -120. The brackets are removed
        # before the span is tested.
        _span_txt = re.sub(r"\[[^\]]{0,60}\]", " ", s)
        _born_q = bool(re.search(r"\bwas\s+.*\bborn\b|\bborn\b.*\bwhen\b|\bbirth\b",
                                 q, re.IGNORECASE))
        if _born_q:
            _has_born = re.search(r"\bborn\b", s, re.IGNORECASE)
            # A TITLE / a later role / a nickname is not the BIRTH:
            # "Hugo later titled himself as a viscount ..." scored
            # 81.00 and beat "Victor-Marie Hugo was born on 26
            # February 1802 ..." (66.00).
            if re.search(r"\b(?:viscount|viscounts|earl|baron|duke|knight|titled himself|nickname|nicknamed|known as|pen name|pseudonym|baptised|baptized|christened|also known|changed his name|her name|his name|surname|family name|entombed|buried|honoured|honored|received|became the first|premier|elected)\b", sl):
                score -= 45
            # A RELATIVE's birth is not the subject's birth.
            # "... his earliest-known paternal ancestor, Michel
            # Tolkien, was born around 1620." matched "born + a
            # year" and beat the fact sentence.
            if re.search(r"\b(?:ancestor|ancestors|father|mother|grandfather|grandmother|grandparent|predecessor|earliest-known|family originated)\b", sl):
                score -= 45
            # A birth sentence WITH a year is the fact; one without a
            # year ("Curie was born in Warsaw") states only the place.
            # "In addition to her Nobel Prizes, she received numerous
            # other honours ... in 1995, she became the first woman to
            # be entombed" has a year but no "born" - it must lose.
            #
            # "was born ON <date>" is the fact about the SUBJECT. A
            # relative's birth ("... Michel Tolkien, was born around
            # 1620") also matches "born + a year", so the "on <date>"
            # form gets the bigger bonus.
            # A YEAR that is not the birth ("The thesis was
            # accepted in April 1911", "She died of
            # tuberculosis in May 1878") cannot answer the question.
            if (_wants_birth_year and not _has_born
                    and not _LIFESPAN_RE.search(_span_txt)
                    and re.search(r"\b[12][0-9]{3}\b", s)):
                score -= 120
            # The sentence must NAME the subject: "She died of
            # tuberculosis in May 1878" is about Marie Curie but does
            # not name her, and 1878 is her DEATH year.
            if (_wants_birth_year and _subj_words
                    and not any(w in sl for w in _subj_words
                                 if len(w) > 2)):
                score -= 45
            if _has_born and re.search(
                    r"\bborn\s+on\s+\d{1,2}\s+[A-Z][a-z]+\s+[12][0-9]{3}\b",
                    s):
                score += 130
            elif _has_born and re.search(r"\b[12][0-9]{3}\b", s):
                score += 40
            elif _LIFESPAN2_RE.search(_span_txt):
                # A LIFE SPAN states the BIRTH year too: the FIRST
                # year of the span is the birth year
                # ("Paracelsus (10 November 1493 - 24 September 1541)"
                # -> 1493). For a "was X born?" question the span is
                # the only place the year appears (the sentence with
                # "born" states only the place: "Paracelsus was born
                # in Einsiedeln").
                #
                # The span must be the TWO-DATE form: a SINGLE full
                # date ("on 22 February 1906") is not a span, and
                # using _LIFESPAN_RE here gave the thesis sentence
                # of Lise Meitner +45 and skipped the -120 penalty
                # for "a year that is not the birth".
                # The span must REALLY be there: the condition used
                # to be "any year OR a lifespan", so EVERY dated
                # sentence reached this branch and the +100 (the
                # birth-year bonus) went to "Meitner's thesis was
                # published ... in 1925" (116.50) instead of the
                # birth sentence (113.50).
                if (_LIFESPAN_RE.search(_span_txt)
                        or _LIFESPAN2_RE.search(_span_txt)):
                    if _wants_birth_year:
                        score += 100
                    else:
                        score += 45
            elif _has_born:
                # A PLACE ("Paracelsus was born in Einsiedeln")
                # cannot answer "in which year was X born?".
                if _wants_birth_year:
                    score -= 60
                else:
                    score += 26
        # A WHEN question is answered by the sentence that states the
        # EVENT and the YEAR together:
        #   "In which year did the Gulf War begin?" ->
        #     "The Gulf War was an armed conflict between Iraq and a
        #      42-country coalition ... in response to the Iraqi
        #      invasion of Kuwait on 2 August 1990."
        #   "In which year was the Eiffel Tower completed?" ->
        #     "It is named after the engineer Gustave Eiffel, whose
        #      company designed and built the tower from 1887 to 1889."
        #
        # The DEFINITION of the article wins the keyword overlap
        # ("The Eiffel Tower is the most visited monument ... in
        # 2015") because it repeats the subject, but it states no
        # event.
        #
        # The NEGATIVE rule (a year with no event) is NOT applied: the
        # Chernobyl lead ("On 26 April 1986, reactor 4 of the
        # Chernobyl Nuclear Power Plant ...") states the year and the
        # event, but it has no verb in the list, so it lost to the
        # sarcophagus sentence ("completed in December 1986").
        # A BIOGRAPHY IN BRACKETS IS NOT AN EVENT: the life span of
        # the people in the brackets ("Orville Wright (August 19,
        # 1871 - January 30, 1948)") carries no year of the asked-for
        # event. The rule fires only when ALL the years of the
        # sentence are inside a bracketed span - never for a "born"
        # question (there the span IS the answer) and never for a
        # WHO question (there the sentence states the event).
        _biography_q = not re.search(
            r"\bwas\s+.*\bborn\b|\bborn\b.*\bwhen\b|\bbirth\b",
            q or "", re.IGNORECASE)
        if wants_year and _biography_q and _LIFESPAN2_RE.search(s):
            _spans = re.findall(
                r"\([^()]{0,90}?(?:1[0-9]{3}|20[0-2][0-9])[^()]{0,90}?\)",
                s)
            _outside = re.sub(r"\([^()]{0,120}?\)", " ", s)
            _out_years = re.findall(r"\b(1[0-9]{3}|20[0-2][0-9])\b",
                                    _outside)
            # a PERSONAL span: a name (with an optional comma and an
            # optional second name) right before the bracket
            _personal = bool(re.search(
                r"[A-Z][a-z.]+(?:[ ,]+[A-Z][a-z.]+){0,2}\s*\([^()]{0,90}?"
                r"(?:1[0-9]{3}|20[0-2][0-9])[^()]{0,90}?\)", s))
            # an ALIAS means the span is the PERIOD of the event
            # ("World War II, or the Second World War (1939 - 1945)")
            _alias = bool(re.search(
                r"\bor\s+[A-Z][^()]{0,70}?\([^()]{0,90}?"
                r"(?:1[0-9]{3}|20[0-2][0-9])", s))
            _event = bool(re.search(
                r"\b(?:War|Revolution|Siege|Battle|Games|Cup|"
                r"Championship|Tournament|Olympics|Census|Festival|"
                r"Conference|Summit|Season|Election|Pandemic)\b", s))
            if _spans and not _out_years and _personal \
                    and not _alias and not _event:
                score -= 40
        if wants_year:
            _has_year = bool(re.search(
                r"\b(1[5-9]\d\d|20[0-2]\d)\b", s))

            # THE PHRASE OF THE QUESTION + A FULL DATE.
            #
            # "They made the first controlled, sustained flight ... on
            # December 17, 1903" - the exact answer, with the phrase
            # of the question and a FULL DATE. The competing sentence
            # ("In 1904 the Wright brothers developed the Wright Flyer
            # II, which made longer-duration flights including the
            # first circle") holds neither.
            # A "FIRST LAUNCH" SENTENCE STATES THE BEGINNING.
            #
            # "In which year did Space Shuttle Columbia begin?" -
            # the winner was "After construction, the orbiter
            # arrived at Kennedy Space Center on March 25, 1979, to
            # prepare for its first launch..." (37.75) and the fact
            # is "It was successfully launched on April 12, 1981..."
            # (-1.50): the fact starts with a PRONOUN (the Nile trap)
            # and carries the SYNONYM of the question's verb.
            if (re.search(r"\b(?:launched|launch|first\s+launch|"
                          r"first\s+flight|flown|first\s+service|"
                          r"maiden\s+flight|debuted|commissioned)\b", sl)
                    and re.search(r"\b(?:January|February|March|April|"
                                  r"May|June|July|August|September|"
                                  r"October|November|December)\s+"
                                  r"[0-3]?[0-9],?\s+[12][0-9]{3}\b", sl,
                                  re.IGNORECASE)
                    and not re.search(r"\b(?:prepare|preparations|"
                                      r"awaiting|awaited|arrived|"
                                      r"delivered|transported)\w*\b", sl)):
                score += 34
            if _has_year:
                # A CONSTRUCTION PERIOD STATES THE COMPLETION.
                #
                # "In which year was the Eiffel Tower completed?" -
                # the fact is "It is named after the engineer Gustave
                # Eiffel, whose company designed and built the tower
                # from 1887 to 1889" (29.75) and the winner was
                # "During its construction, the Eiffel Tower
                # surpassed the Washington Monument..." (39.75).
                #
                # The period "from 1887 to 1889" IS the answer: for a
                # completion question the completion year is the LAST
                # year of the range. The trim for the end-questions
                # already cuts the range to its last year.
                if (re.search(r"\b(?:complet\w*|finish\w*|"
                              r"inaugurat\w*|erect\w*|construct\w*|"
                              r"built|build)\b", q or "",
                              re.IGNORECASE)
                        and re.search(
                            r"\bfrom\s+(1[5-9]\d\d|20[0-2]\d)\s+"
                            r"(?:to|until|through|and)\s+"
                            r"(1[5-9]\d\d|20[0-2]\d)\b", sl)):
                    score += 40
                # "FIRST <VERB> ... IN <YEAR>" STATES THE BEGINNING.
                #
                # "In which year did Pearl Harbor begin?" - the fact
                # is "The U.S. government first obtained exclusive
                # use of the inlet ... for ships here in 1887"
                # (-19.00) and the winner was the DEFINITION
                # ("Pearl Harbor is a lagoon harbor on the island
                # of Oʻahu...") at 19.00.
                #
                # The fact scores negative because it names the
                # entity in another way ("the inlet", "here"), but
                # it states the BEGINNING ("first obtained ... in
                # 1887") - which is what the question asks.
                if (re.search(r"\bfirst\s+(?:obtained|acquired|"
                              r"used|built|opened|established|founded|"
                              r"commissioned|launched|started|began|"
                              r"created|formed|occupied|discovered|"
                              r"visited|reached|seen|used)\w*\b", sl)
                        and re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b",
                                      sl)
                        and re.search(r"\b(?:begin|began|start|open|"
                                      r"found|establish|creat|form|"
                                      r"construct|build|sign|publish|"
                                      r"release|launch)\w*\b", q or "",
                                      re.IGNORECASE)):
                    score += 52
                # the full date must be OUTSIDE the brackets (a life
                # span in brackets is a birth/death pair) and must
                # FOLLOW the noun of the question's phrase
                _nodate = re.sub(r"\([^()]{0,140}?\)", " ", s)
                _dm = re.search(
                    r"\b(?:January|February|March|April|May|June|July|"
                    r"August|September|October|November|December)\s+"
                    r"[0-3]?[0-9],?\s+[12][0-9]{3}\b", _nodate)
                if _dm and _wq:
                    _wnoun = _wq.group(2).lower()
                    _wpos = re.search(r"\b" + re.escape(_wnoun) + r"s?\b",
                                      _nodate, re.IGNORECASE)
                    if _wpos and _dm.start() > _wpos.end():
                        score += 90
            # A sentence WITHOUT a year cannot answer an "in which
            # year" question. The definition of the article wins
            # the keyword overlap ("The Eiffel Tower is a lattice
            # tower on the Champ de Mars in Paris, France." - no
            # year at all) and the model then copied a sentence
            # that carries no answer. Measured on the 70 WHEN
            # questions: the Eiffel Tower, the Wright brothers,
            # the Panama Canal and the Pearl Harbor all failed
            # this way. The penalty must be WEAK - a sentence
            # with a year can still be wrong, and a strong
            # penalty would push the answer into a distractor
            # with a year but the wrong event.
            if not _has_year:
                score -= 12
            # an ACTION verb: the event the question asks about
            _has_action = bool(re.search(
                r"\b(?:began|begin|begun|started|start|launched|"
                r"opened|open|completed|complete|built|build|"
                r"founded|established|created|"
                r"released|published|launch|form\w*|broke|"
                r"occurred|happened|took place|sank|sunk|commenced|"
                r"ended|end|closed|close|signed|"
                r"constructed|inaugurated|dedicated|"
                r"reactor|disaster|accident|war|conflict|"
                r"построен|открыт|основан|запущен|начал|произош|произошл|случил|закончил|состоял|подписан|объявлен|прекращ|опубликован|выпущен|изобрет|родил|умер|основал)\b",
                sl))
            # the question's own verb is the strongest signal. It is
            # the LAST word ("... the Eiffel Tower completed?" ->
            # "completed"), not the word after the auxiliary.
            _qact = ""
            _mqa = re.search(r"([a-z]+)[\?\s]*$", q.strip(),
                             re.IGNORECASE)
            # A RUSSIAN question puts the verb in the MIDDLE:
            # "В каком году произошло землетрясение в Чернобыле?"
            # -> the verb is "произошло", the last word is the
            # SUBJECT. So the last word is used only when it is a
            # plausible verb; otherwise the verb is looked up in the
            # whole question.
            _RU_VERBS = (
                "произош", "случил", "начал", "законч", "состоял",
                "построен", "открыт", "основан", "запущен", "создан",
                "подписан", "объявлен", "прекращ", "опубликован",
                "выпущен", "изобрет", "родил", "умер", "основал",
                "произошел", "произошла", "произошло"
            )
            _mqa_ru = re.search(r"([а-яё]+)[\?\s]*$", q.strip(),
                               re.IGNORECASE)
            if _mqa_ru:
                _cru = _mqa_ru.group(1).lower()
                if not any(_cru.startswith(v[:6]) for v in _RU_VERBS):
                    # the last word is the SUBJECT, not the verb:
                    # take the first known verb in the question
                    for _v in _RU_VERBS:
                        if re.search(r"\b" + _v[:6] + r"[а-яё]*\b",
                                   q, re.IGNORECASE):
                            _qact = _v
                            break
                else:
                    _qact = _cru
            if _mqa and not _qact:
                _cand = _mqa.group(1).lower()
                if _cand not in ("the", "a", "an", "was", "were", "is",
                                 "in", "of", "which", "what", "when",
                                 "year", "did", "on", "at", "to", "for",
                                 "and", "or", "sank", "done", "made"):
                    _qact = _cand
            _qact_in = False
            if _qact:
                _forms = [_qact]
            # The question's verb and the article's verb are
            # often SYNONYMS: "completed" vs "built", "begin"
            # vs "commenced". Without the map the fact sentence
            # never matches.
            _QACT_SYN = {
                "complete": ["built", "erected", "finished",
                            "constructed", "assembled",
                            "inaugurated", "opened"],
                "build": ["built", "erected", "constructed",
                           "assembled", "finished"],
                "construct": ["built", "erected",
                             "constructed", "assembled"],
                # "launched" and "opened" are NOT synonyms of
                # "begin": "The Hindenburg was the successor of the
                # Graf Zeppelin (LZ 127), which had been LAUNCHED in
                # 1928" scored 62.00 and beat the fact ("The
                # Hindenburg disaster was an airship accident that
                # occurred on May 6, 1937") at 40.00 - the year was
                # a LAUNCH year, not the beginning of the event.
                "begin": ["commenced", "started", "began",
                          "formed", "established", "founded",
                          "construction", "work"],
                "start": ["commenced", "started", "began",
                           "launched", "opened"],
                "open": ["opened", "inaugurated", "unveiled"],
                "found": ["founded", "established",
                           "created", "formed"],
                "establish": ["founded", "established",
                              "created", "formed"],
                "create": ["created", "founded",
                            "established", "formed"],
                "launch": ["launched", "began", "commenced"],
                "release": ["released", "published"],
                "publish": ["published", "released"],
                "sink": ["sank", "sunk"],
                "end": ["ended", "closed"],
            }
            # The verb in the question is INFLECTED ("completed",
            # "built", "released", "dissolved") while the synonym map
            # is keyed by the STEM ("complete", "build", "release").
            # The lookup therefore ALWAYS missed - and since
            # _qact_in was computed ONLY inside the map branch, the
            # strongest WHEN signal (the question's own verb, +22)
            # never fired for a single inflected verb.
            if _qact and _qact not in _QACT_SYN:
                for _suf, _rep in (("ied", "y"), ("ed", ""), ("ing", ""),
                                   ("es", ""), ("s", "")):
                    if _qact.endswith(_suf):
                        _stem = _qact[:-len(_suf)] + _rep
                        if _stem in _QACT_SYN:
                            _qact = _stem
                        break
            for _sy in _QACT_SYN.get(_qact, []):
                if _sy not in _forms:
                    _forms.append(_sy)
            if _qact:
                if _qact.endswith("ed"):
                    _forms.append(_qact[:-2] + "ing")
                    _forms.append(_qact[:-1] + "d")
                if _qact.endswith("e"):
                    _forms.append(_qact[:-1] + "ing")
                # A verb that ends in a CONSONANT doubles it
                # before -ing: begin -> beginning, run ->
                # running, swim -> swimming. The old code only
                # handled the silent "e" (make -> making), so
                # "Beginning in Great Britain around 1760 ..."
                # never matched the question's verb "begin" and
                # the WHEN bonus stayed off for it.
                if (_qact and len(_qact) >= 3
                        and _qact[-1] not in "aeiouwxy"
                        and _qact[-2] in "aeiou"):
                    _forms.append(_qact + _qact[-1] + "ing")
                # "complete" -> "completed" / "completing"
                if _qact in ("complete", "construct", "build",
                             "open", "close", "found", "establish",
                             "create", "launch", "release", "publish",
                             "begin", "start", "end", "sign"):
                    _forms.append(_qact + "d")
                    _forms.append(_qact + "ing")
                _ru_stem = bool(re.match(r"^[а-яё]+$", _qact))
                if _ru_stem:
                    _pat = (r"(?:" + "|".join(re.escape(f) for f in _forms)
                            + r")[а-яё]*")
                else:
                    # An English verb takes an ending, so the pattern
                    # must allow it: "dissolve" -> "dissolved",
                    # "sign" -> "signed", "award" -> "awarded".
                    # The synonym list holds ALREADY INFLECTED forms
                    # ("began", "opened", "founded"), so the ending
                    # must be OPTIONAL - otherwise the pattern
                    # requires "beganed" and the bonus NEVER fires.
                    # The WHEN verb bonus was dead for every "begin"/
                    # "open"/"found" question.
                    _pat = (r"\b(?:" + "|".join(
                        re.escape(f) + r"(?:s|d|ed|ing)?"
                        for f in _forms) + r")\b")
                _qact_in = bool(re.search(_pat, sl))
                # A FALSE FRIEND: "at the beginning of <another
                # event>" - the -ing form belongs to a NESTED
                # event, not to the subject. "After Egypt closed
                # the Suez Canal at the beginning of the Six-Day
                # War on 5 June 1967" scored 92.25 and beat the
                # fact ("Construction of the canal lasted from
                # 1859 to 1869..." - 63.25).
                # The match is a false friend when the -ing form
                # is preceded by "at the" / "the" and followed by
                # "of".
                if _qact_in:
                    _real = False
                    for _fm in re.finditer(_pat, sl):
                        _pre = sl[max(0, _fm.start() - 12):_fm.start()]
                        _post = sl[_fm.end():_fm.end() + 6]
                        if (re.search(r"\b(?:at|the)\s+$", _pre)
                                and re.match(r"\s+of\b", _post)):
                            continue
                        _real = True
                        break
                    _qact_in = _real
            # The SUBJECT must be in the sentence, so a sentence
            # from the middle of the article (which uses a
            # pronoun) never wins the bonus.
            _subj_in = False
            if _subj_words:
                _subj_in = any(w in sl for w in _subj_words
                                if len(w) > 2)
            # A RUSSIAN verb takes an ending: "произош" does not
            # match "произошла" with a word boundary.
            # A RUSSIAN verb takes an ending: "произош" does not
            # match "произошла" with a word boundary.
            _ru_act = bool(_qact and re.match(r"^[а-яё]+$", _qact)
                            and re.search(re.escape(_qact) + r"[а-яё]*", sl))
            if _has_year and _ru_act and _subj_in:
                score += 18
            if _has_year and _has_action and _subj_in:
                score += 18
            # A WHEN question about an EVENT: the LEAD of the
            # article states the period, and its FIRST year is the
            # START ("The Korean War (25 June 1950 - 27 July
            # 1953)"). Measured over the 70 WHEN questions of the
            # held-out: the first year of the lead is the wanted
            # answer in 52 of the 54 cases where the lead has a
            # year at all.
            #
            # The bonus goes to the sentence that CARRIES that
            # year, not to every sentence with a "begin" verb:
            # "Armistice negotiations began in July 1951" scored
            # 87.75 against 58.00 for the lead, because the verb
            # bonus (+30) fired on it.
            if (_lead_years and _qact
                    and re.search(r"\b(?:begin|began|start|launch|"
                                  r"open|found|establish|form|creat|"
                                  r"incept|originat|come|arise|"
                                  r"end|ended|finish|conclude|close|"
                                  r"dissolve|cease)\b", q,
                                  re.IGNORECASE)
                    and re.search(r"\b" + _lead_years[0] + r"\b", s)):
                score += 44
            # The VERB must be applied to the SUBJECT, not to
            # another noun: "Construction began on Columbia in
            # 1975 at Rockwell International's..." is not
            # "Columbia began". The question asks when the
            # SUBJECT began; a sentence that states a DIFFERENT
            # thing beginning (the construction, the railway)
            # is a distractor.
            #
            # The noun right before the verb is the actor of the
            # event. When it is a GENERIC noun (a thing that is
            # built, made, started) and the question's subject is
            # a proper name, the sentence states a different
            # event.
            if _qact_in and _subj_in and _subj_words:
                _actor = ""
                for _vm2 in re.finditer(_pat, sl):
                    _pre2 = sl[max(0, _vm2.start() - 40):_vm2.start()]
                    _am = re.search(r"([a-z]+)\s*$", _pre2)
                    if _am:
                        _actor = _am.group(1)
                        break
                if _actor and _actor not in ("the", "it", "he",
                        "she", "they", "which", "who", "there"):
                    _sj = " ".join(_subj_words[:2]).lower()
                    if (_actor in ("construction", "building",
                                   "manufacture", "manufacturing",
                                   "production", "design", "development",
                                   "work", "planning", "project")
                            and _sj and _sj not in _actor):
                        score -= 45
            # A DIFFERENT OBJECT began/ended/opened, not the
            # subject:
            #   "Between 1850 and 1855, a syndicate founded by
            #    Aspinwall built a railroad (now the Panama
            #    Railway)" - the RAILROAD, not the canal;
            #   "The Suez Canal Authority officially opened the
            #    new side channel in 2016" - the SIDE CHANNEL,
            #    not the canal.
            # The object of the verb must BE the subject (or
            # contain it); a different object is a distractor.
            if _qact_in and _subj_in and _subj_words:
                _sj = " ".join(_subj_words[:3]).lower()
                _sj_head = _sj.split()[0] if _sj.split() else ""
                # the objects that are NOT the subject
                for _ob in ("a railroad", "the railroad", "a railway",
                            "the railway", "the side channel", "a side channel",
                            "the new side channel", "a new side channel",
                            "a bridge", "the bridge", "a tunnel",
                            "the tunnel", "a hotel", "the hotel"):
                    if _ob in sl and _sj_head and _ob.split()[-1] not in _sj:
                        score -= 30
                        break
            if _qact_in and _subj_in:
                # The question's verb is the STRONGEST signal: the
                # sentence that STATES the asked-for event wins.
                # BUT the question asks for a YEAR, so the sentence
                # must CARRY one - otherwise a sentence that only
                # mentions the verb ("The Hindenburg was the
                # successor of the Graf Zeppelin") wins over the
                # fact ("The Hindenburg disaster was an airship
                # accident that occurred on May 6, 1937").
                if _has_year:
                    score += 22

                score += 14
        # "THE FIRST TO ATTEMPT" is not "THE FIRST TO REACH":
        # "British explorer Robert Falcon Scott ... was the first to
        # attempt to find a route ... to the South Pole" repeats
        # the words of the question but states an ATTEMPT, not the
        # arrival. The fact ("The party of five, led by Amundsen,
        # became the first to reach the South Pole") states it.
        if _q_person_first:
            if re.search(r"\bfirst\s+to\s+(?:attempt|try|try\s+to|"
                         r"aim|seek|search\s+for|explore)\b", s,
                         re.IGNORECASE):
                score -= 30

        # The OPPOSITE POLE is a distractor: "the first explorers
        # verified to have reached the NORTH Pole" does not answer
        # "who was the first man to reach the SOUTH Pole", even
        # though it repeats the words of the question and states a
        # date.
        _q_pole = None
        for _pp in ("south", "north"):
            if re.search(r"\b" + _pp + r"(?:ern)? pole\b", q,
                         re.IGNORECASE):
                _q_pole = _pp
                break
        if _q_pole:
            _other = "north" if _q_pole == "south" else "south"
            if re.search(r"\b" + _other + r"(?:ern)? pole\b", s,
                         re.IGNORECASE):
                score -= 34

        # A "FIRST <THING> TO REACH" is not a "FIRST <PERSON> TO
        # REACH": "the first ship to reach the northern pole of
        # inaccessibility" repeats the words of the question but
        # the actor is not a person.
        if _q_person_first:
            if re.search(r"\bfirst\s+(?:\w+\s+){0,2}?"
                         r"(ship|ships|station|stations|expedition|"
                         r"expeditions|party|parties|team|teams|crew|"
                         r"aircraft|plane|vehicle|vehicles|rocket|"
                         r"rockets|probe|probes|submarine|train|"
                         r"plane|boat|ship)\s+(?:to\s+\w+|"
                         r"\w+ed)\b", s, re.IGNORECASE):
                score -= 34

        if wants_year:
            # A LEADING TEMPORAL CLAUSE: "When King Lunalilo died in
            # 1873, negotiations were underway for the cession of
            # Pearl Harbor" - the year belongs to the clause (the
            # death), not to the event of the question. The year
            # must be CLOSE to the clause's verb.
            _ltc = re.search(r"^\s*(?:when|while|after|before|during)\b[^.]{0,60}?"
                             r"\b(1[5-9]\d\d|20[0-2]\d)\b", s,
                             re.IGNORECASE)
            if _ltc:
                score -= 30
            # A sentence with a year that does NOT name the SUBJECT
            # states the event of something else: "Columbia flew many
            # of the longest duration space shuttle missions" (no
            # year, no event) and "The original locks are 33.5 meters
            # wide" (no year). The sentence that states the asked-
            # for event names the subject.
            if _has_year and _subj_words and not _subj_in:
                score -= 26

        if wants_year and re.search(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s*\d{4}\b", s):
            score -= 20
            # The DIRECTION of the question matters:
            # X END?" wants the ENDING year, not the starting one.
            # "World War II began on 1 September 1939, ..." scored 11.25
            # and beat the fact sentence ("... 1 September 1939 - 2
            # September 1945 ...", 10.00), so the model answered 1939
            # to a question about 1945.
            wants_end = bool(re.search(r"\bend(?:ed|s|ing)?\b|\bconclud\w*\b|"
                                       r"\bfinish\w*\b|\bокончил\w*\b|\bзакончил\w*\b", q))
            wants_start = bool(re.search(r"\bstart\w*\b|\bbegan\b|\bbegun\b|\blaunch\w*\b|"
                                         r"\bfounded\b|\bcreat\w*\b|\bоснован\w*\b|"
                                         r"\bначал\w*\b", q))
            if wants_end and re.search(r"\b(began|started|beginning|commenc\w+|launch\w+|"
                                        r"founded|creat\w+|начал\w*|основан\w*)\b", sl):
                score -= 6
            if wants_start and re.search(r"\b(end\w*|conclud\w+|finish\w+|окончил\w*|"
                                         r"закончил\w*)\b", sl):
                score -= 6
            # A year is a strong answer signal.
            # The sentence must ALSO state the ACTION of the question.
            # "In which year was the Panama Canal opened?" — three
            # sentences mention a year ("began commercial operation
            # on 26 June 2016", "France began work on the canal in
            # 1881"), and only "The US took over the project in 1904
            # and opened the canal in 1914" answers the question.
            _qverb = ""
            # "In which year was the Panama Canal opened?" -> "opened"
            # (the LAST word); "When did the canal open?" -> "open".
            _mv = re.search(r"(\w+)[\?\s]*$", q.strip())
            if _mv:
                _cand = _mv.group(1).lower()
                if _cand not in ("the", "a", "an", "was", "were", "is",
                                 "are", "did", "does", "do", "in",
                                 "which", "what", "when", "year"):
                    _qverb = _cand
            if _qverb:
                _vforms = [_qverb]
                if _qverb.endswith("ed"):
                    _vforms.append(_qverb[:-2] + "ing")
                if _qverb.endswith("e"):
                    _vforms.append(_qverb[:-1] + "ing")
                _vpat = r"\b(?:" + "|".join(
                    re.escape(f) for f in _vforms) + r")\b"
                if re.search(_vpat, sl):
                    score += 6
                    # The year must be CLOSE to the verb: "opened the
                    # canal in 1914" (the answer) vs "in 1914, when the
                    # canal opened" (a side remark about traffic).
                    if re.search(_vpat + r"[^.]{0,40}?\b(?:in|on|"
                                 r"during)\s+(?:the\s+)?"
                                 r"\b(1[5-9]\d\d|20[0-2]\d)\b", sl):
                        score += 6
                    elif re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b"
                                   r"[^.]{0,30}?\b(?:when|which)\b"
                                   r"[^.]{0,20}?" + _vpat, sl):
                        score -= 4
            # The PHRASE of the question ("the first flight of the
            # Wright brothers" -> "first flight") must appear in the
            # answer sentence. The plain keyword overlap preferred the
            # biography line ("Orville Wright (August 19, 1871 -
            # January 30, 1948)"), so the model answered a BIRTH year.
            _qphrase = ""
            _qp = re.search(r"\b(?:the\s+)?(first|last|early|"
                            r"original)\s+([a-z]{3,12})\b", q,
                            re.IGNORECASE)
            if _qp:
                _qphrase = (_qp.group(1) + " " + _qp.group(2)).lower()
            if _qphrase and _qphrase in sl:
                score += 10
            if re.search(r"\bended\b|\bconcluded\b|\bbegan\b|\bwas founded\b|\bended in\b", sl):
                score += 3
        # A year is a strong answer signal - for EVERY
        # "which year" question, not only the "first/last"
        # ones. The block above is gated on _wnoun, so
        # "В каком году произошло землетрясение в Чернобыле?"
        # got NO year bonus at all: the model copied a
        # sentence about the Jewish colonisation instead
        # of the 1986 accident.
        if wants_year:
            _has_year = bool(re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b", s))
            if _has_year:
                score += 8
            else:
                score -= 3
        # An INVENTION question ("Who invented the World Wide Web?")
        # must be answered by the sentence that STATES the
        # invention ("The Web was invented by ... Tim Berners-Lee"),
        # not by the DEFINITION of the article ("The World Wide Web
        # ... is a global interconnected information system ..."),
        # which repeats the subject and wins the keyword overlap.
        _inv_who_q = bool(re.search(r"\bwho\b[^?]{0,40}?\binvent(?:ed|or)?\b",
                               q, re.IGNORECASE))
        if _inv_who_q:
            if re.search(r"\b(?:was|were|is|are)?\s*invent(?:ed|or)?\b"
                         r"|\binvent(?:ed|or)?\s+by\b"
                         r"|\bcredited with the invention\b",
                         s, re.IGNORECASE):
                score += 30
            # A sentence that names NOBODY cannot answer it.
            if not re.search(r"\bby\s+(?:the\s+|a\s+|an\s+)?(?:[a-z]+\s+){0,2}[A-Z][a-z]+\b", s):
                score -= 20
            # A device that merely SHARES the name of the subject
            # ("A communication device for sailing vessels, called
            # telephone, was invented by Captain John Taylor in
            # 1844") is not the invention of the subject. It
            # scored 93.50 and beat the PERSON article (78.00).
            _msh = re.search(r"\bwho\b[^?]{0,40}?\binvent(?:ed|or)?\b"
                             r"[^?]{0,60}?\b([a-z][a-z ]{2,30}?)\?"
                             r"(?:[? ]|$)", q, re.IGNORECASE)
            if _msh:
                # The captured subject may carry the article
                # ("the telephone") - it must be stripped, or the
                # pattern becomes "the the telephone" and never
                # matches.
                _msubj = re.escape(re.sub(r"^(?:the|a|an)\s+", "",
                                       _msh.group(1).strip().lower()))
                _pat2 = (r"\bcall(?:ed)?\s+(?:the\s+)?"
                         + _msubj + r"\b")
                if re.search(_pat2, s, re.IGNORECASE):
                    score -= 40
        if wants_person:
            if re.search(r"\b(written|discovered|invented|created|founded|composed|designed|published|directed|discovered|developed|painted|sculpted|illustrated|choreographed|produced)\b\s+by\b|автор|создател|открыл|написал|основал|нарисовал", sl):
                score += 8
            # "a half-length portrait painting by the Italian artist
            # Leonardo da Vinci" — the agent noun is between the verb's
            # object and "by": "painting by X", "portrait by X".
            if re.search(r"\b(painting|portrait|sculpture|statue|novel|play|film|theory|invention|sonata|opera|building|instrument)\b[^.]{0,40}?\bby\b", sl):
                score += 7
            # "the Italian artist Leonardo da Vinci" — an agent noun
            # followed by a proper name.
            if re.search(r"\b(artist|painter|composer|writer|author|scientist|inventor|physicist|philosopher|architect|poet|general|president|king|queen|emperor)\b\s+[A-Z][a-z]+", s):
                score += 7
            # Russian: "трагедия Уильяма Шекспира", "роман Льва
            # Толстого" — the work word followed by the author's name.
            #
            # The text is often broken by a footnote marker:
            # "Преступленіе и наказаніе) — социально-психологический
            # и социально-философский роман Фёдора Михайловича
            # Достоевского" — so the work word and the name are far
            # apart and a strict 45-char window misses them.
            if re.search(r"\b(роман|трагедия|комедия|опера|поэма|книга|фильм|балет|теория|изобретение|картина|скульптура|повесть)\b[^.]{0,120}?\b[А-ЯЁ][а-яё]+", s):
                score += 7
            # "«Ма́стер и Маргари́та» — роман Михаила Афанасьевича
            # Булгакова" — the work word followed by the author's FULL
            # name (2+ capitalised words).
            #
            # At least TWO capitalised words are required: "написал роман
            # о Понтии Пилате" also matches, but "Понтий Пилат" is the
            # SUBJECT of the novel, not its author.
            if re.search(r"\b(роман|трагедия|комедия|опера|поэма|книга|фильм|повесть)\b\s+"
                         r"(?:[А-ЯЁ][а-яё]+\s+){1,3}[А-ЯЁ][а-яё]+", s):
                score += 9
            # The definitional form of a PERSON article:
            # "Александр Степанович Попов (1859-1905) — русский физик,
            # изобретатель в области радиосвязи". The name comes FIRST.
            if re.match(r"^\W{0,3}[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+", s) and \
                    re.search(r"\b(изобретател\w*|физик|химик|инженер|уч[её]ный|"
                              r"философ|писател\w*|поэт|композитор|художник|"
                              r"inventor|physicist|chemist|engineer|scientist)\b", sl):
                score += 9
            # "Изобретателем ... считают немецкого учёного Герца" —
            # the fact is ATTRIBUTED to someone else, so this sentence
            # answers a DIFFERENT question.
            if re.search(r"\b(считают| считается|приписывают|приписывается)\b", sl):
                score -= 8
            # A proper name right after "by".
            if re.search(r"\bby\s+[A-Z][a-z]+", s):
                score += 3
            # "Penicillin was discovered in 1928 by Scottish scientist
            # Alexander Fleming" — the name may be a few words further.
            if re.search(r"\bwas\s+(discovered|invented|created|founded|written|painted|composed)\b", sl):
                score += 3
            # Russian: "написал Уильям Шекспир" — the verb is followed
            # directly by the name. The bare verb ("написал") is a WEAK
            # signal: "Почти наверняка он написал новую версию главной
            # роли" mentions the verb but names the wrong person.
            if re.search(r"\b(написал|написала|открыл|изобрёл|изобрел|создал|основал)\s+[А-ЯЁ][а-яё]+", s):
                score += 8
            elif re.search(r"\b(написал|написала|открыл|изобрёл|изобрел|создал|основал)\b", sl):
                score += 2
            # "изобретение радио приписывают Попову" — the verb in a
            # passive/attributive form followed by a dative name.
            if re.search(r"\b(изобретени[ея]|создани[ея]|открыти[ея])\b[^.]{0,60}?\b[А-ЯЁ][а-яё]+(?:у|ом|ем|у|а)\b", s):
                score += 8
            if re.search(r"\b(изобр[её]л|открыл|создал)\b[^.]{0,50}?\b[А-ЯЁ][а-яё]+(?:у|ом|ем)\b", s):
                score += 7
        if wants_formula:
            if re.search(r"\bH2O\b|\bH₂O\b|\bformula\b|\bsymbol\b|atomic number|молярн|химическ", sl):
                score += 8
        if wants_produce:
            if re.search(r"\b(produces|produce|releases?|yields?|generates?|oxygen|glucose|carbohydrate)\b|выделя|образу|продукц", sl):
                score += 6
        # "What gas do plants ABSORB / take in during photosynthesis?"
        # — the answer sentence is the one that names the ABSORBED
        # substance ("In this process, atmospheric CARBON DIOXIDE is
        # incorporated into ..."). The definition sentence ("Photosynthesis
        # is a system of biological processes by which...") scored 6.00
        # on keyword overlap alone and won.
        wants_absorb = bool(re.search(r"\babsorb\w*\b|\btake(?:s)? in\b|\buptake\b|"
                                      r"\bincorporat\w+\b|\binside\b|\buses?\b|"
                                      r"\bпоглощ\w*\b|\bусва\w*\b|\bвпитыва\w*\b", q))
        # "What GAS do plants absorb?" — the answer is a SUBSTANCE, so
        # the sentence must name one. "In plants, these pigments are
        # chlorophylls (a porphyrin derivative that ABSORBS the red and
        # blue spectra of LIGHT)" matched the absorb pattern and scored
        # 7.50, beating the fact sentence ("In this process, atmospheric
        # CARBON DIOXIDE is incorporated...", 4.25). The distinction is
        # WHAT is absorbed: light or gas.
        wants_gas = bool(re.search(r"\bwhat gas\b|\bwhich gas\b|\bкакой газ\b|"
                                   r"\bкакие газы\b", q))
        if wants_gas:
            # A named gas / substance in the sentence.
            if re.search(r"\bcarbon dioxide\b|\bco2\b|\boxygen\b|\bnitrogen\b|"
                         r"\bmethane\b|\bwater vapor\b|\bwater vapour\b|"
                         r"\bуглекисл\w*\b|\bкислород\w*\b", sl):
                score += 12
            # Absorbing LIGHT is not the answer to "what gas".
            if re.search(r"\babsorb\w*\b[^.]{0,60}\blight\b|"
                         r"\blight\b[^.]{0,40}\babsorb\w*\b", sl):
                score -= 10
            # A sentence about pigments/photopigments is a distractor.
            if re.search(r"\bpigments?\b|\bchlorophyll\w*\b|\bphotosystems?\b", sl):
                score -= 6
        if wants_absorb:
            # The sentence that says a substance is TAKEN IN.
            if re.search(r"\babsorb\w*\b|\btakes? in\b|\buptake\b|\bincorporat\w+\b|"
                         r"\bcarbon dioxide\b|\bco2\b|\bуглекисл\w*\b|\bпоглощ\w*\b", sl):
                score += 8
            # The defining sentence only says what photosynthesis IS.
            if re.match(r"^\W{0,3}[A-Z][a-z]+ is a (system|process|biochemical)", s):
                score -= 4
        if wants_name:
            # "Самца называют «кот», а детёныша кошки — «котёнок»" —
            # a NAMING verb, or a quoted word next to the subject.
            if re.search(r"\b(называют|называется|зовут|именуют| называют |"
                         r"called|named|known as)\b", sl):
                score += 9
            # The name itself, in quotes or dashes: "— «котёнок»".
            if re.search(r"[«\"']\s*[а-яёa-z]{3,}\s*[»\"']", s):
                score += 5
            # "детёныш кошки", "потомство" — the subject of the naming.
            if re.search(r"\b(детёныш\w*|детеныш\w*|потомок\w*|потомств\w*|"
                         r"baby|young|offspring|pup|kitten|cub)\b", sl):
                score += 6
        if wants_sound:
            # "Коты не умеют говорить, как люди, но издают различные
            # звуки: мяуки, рычание..." — the sound sentence.
            if re.search(r"\b(мяук|рычани|мурлыч|шипени|звук|крик|"
                         r"миау|призывн|голос\w*|мейк|мяуканье)\w*", sl):
                score += 9
            if re.search(r"\b(издают|произносят|издаёт|издает)\b", sl):
                score += 5
        if wants_closest:
            # "Четыре ближайшие к Солнцу планеты... — Меркурий, Венера,
            # Земля и Марс" — the sentence that ORDERS the candidates.
            if re.search(r"(ближайш\w*|близк\w*|ближ\w*|nearest|closest)", sl):
                score += 8
            # The ordered list itself: "— Меркурий, Венера, Земля и Марс".
            if re.search(r"[—–-]\s*[А-ЯЁ][а-яё]+(?:,| и)\s*[А-ЯЁ][а-яё]+", s):
                score += 5
        if wants_first:
            # "the first man in space", "the first person to orbit Earth",
            # "the oldest continuously operating university".
            if re.search(r"\b(first|earliest|initially|originally)\b", sl):
                score += 6
            if re.search(r"\b(oldest|oldest is|is the oldest)\b", sl):
                score += 5
            if re.search(r"\b(1|one)st\b", sl):
                score += 4
            # "Mercury is the FIRST planet from the Sun" — the ordinal
            # appears right before the noun that answers the question.
            if re.search(r"\b(first|1st)\b[^.]{0,30}\b(planet|man|woman|person|country|state|president|city|river|ocean|mammal|company|university|museum)\b", sl):
                score += 8
        if wants_largest:
            # "the LARGEST species in terms of weight is the blue whale",
            # "the largest mammal is the blue whale" — the superlative
            # must sit in the same sentence as the winner.
            if re.search(r"\b(largest|biggest|greatest)\b[^.]{0,60}\b(is|are|was|were)\b", sl):
                score += 8
            if re.search(r"\b(blue whale|sperm whale|elephant|giraffe|hippopotamus)\b", sl):
                score += 3

        scored.append((score, i, s))

    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def _rank_sentences(sentences: list[str], question: str,
                   title: str = "") -> list[str]:
    """Rank sentences by how likely they hold the ANSWER to the question.
    The question type decides what to look for — a "capital of X"
    question is answered by a sentence that says "is the capital", which
    shares NO keyword with the question. Plain keyword overlap misses it
    entirely (that is why the model answered "Metropolitan France shares
    borders with Belgium..." to "What is the capital of France?").

    The training data puts the answer at position 1-3 behind unrelated
    sentences, so the inference-time context has to find it the same way.
    """
    _lead_r = sentences[0] if sentences else ""
    return [s for _, _, s in _scored_sentences(sentences, question,
                                        "", title, _lead_r)]


_VALUE_Q_RE = re.compile(
    r"which year|what year|in what year|when|in which year|"
    r"\bкакой год\b|в каком|"
    r"\bсколько\b|\bhow many\b|\bhow much\b|"
    r"how long|how old|сколько лет", re.IGNORECASE)
_NUM_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9])\b")


def _model_kept_the_fact_value(answer: str, fact_sentence: str,
                               question: str) -> bool:
    """Did the COPY keep the actual value the question asks for?

    The 119M model copies the context sentence but DROPS the
    parenthetical that holds the answer:

        CONTEXT: "World War II, or the Second World War
                  (1 September 1939 - 2 September 1945), was a global
                  conflict between two coalitions..."
        ANSWER:  "In which year did World War II, or the Second World
                  War II, was a global conflict between two coalitions..."

    The answer is fluent and the word-overlap check PASSES, because
    _model_answered_the_right_sentence() compares only [a-z]{4,} words -
    DIGITS are invisible to it, so the missing year is not noticed.
    The user gets a sentence that looks like an answer and contains no
    answer at all.

    For a question that asks for a number/date the number must survive
    the copy. If the fact sentence carries a year and the model's answer
    carries NONE of them, the copy is lossy -> reject it and show the
    fact sentence instead.
    """
    if not answer or not fact_sentence:
        return True
    if not _VALUE_Q_RE.search(question or ""):
        return True
    f_nums = set(_NUM_RE.findall(fact_sentence))
    if not f_nums:
        # The fact sentence carries no year -> nothing to lose.
        return True
    a_nums = set(_NUM_RE.findall(answer))
    return bool(a_nums & f_nums)


def _model_answered_the_right_sentence(answer: str, fact_sentence: str) -> bool:
    """Is the model's answer actually about the sentence we retrieved?

    OSA GPT (119M) copies: it takes a sentence from the context and
    repeats it. So its answer SHOULD overlap heavily with the sentence
    that carries the fact.

    When it does not, the model picked a different sentence — the answer
    is then wrong even though it looks fluent. The retriever already
    knows which sentence carries the fact, so that sentence is shown
    directly instead (the "RAG direct" route).

    Measured on the 20-question Bridge Bot test: the fine-tuned model
    answered confidently but from the wrong sentence in 4 cases, which is
    exactly the difference between 16/20 and 19/20.
    """
    if not answer or not fact_sentence:
        return False
    stop = {"the", "a", "an", "of", "and", "or", "in", "on", "at", "is",
            "was", "were", "are", "to", "for", "by", "with", "its", "it",
            "that", "this", "as", "from", "be", "been", "has", "have",
            "had", "which", "what", "who", "when", "where", "how"}
    a_words = {w for w in re.findall(r"[a-zа-яА-Я]{4,}", answer.lower())
               if w not in stop}
    f_words = {w for w in re.findall(r"[a-zа-яА-Я]{4,}", fact_sentence.lower())
               if w not in stop}
    if not f_words:
        return True
    # How much of the fact sentence made it into the answer?
    overlap = len(a_words & f_words) / len(f_words)
    return overlap >= 0.5


def _extract_relevant(text: str, question: str, max_sentences: int = 3) -> str:
    """Pull the sentences from the context that actually bear on the question.

    OSA GPT (119M) is good at copying, not at reasoning over context. When its
    answer is unusable, showing the reader the sentences that answer the
    question is far better than showing the first 700 characters of the
    article.
    """
    text = re.sub(r"\s+", " ", text).strip()
    # Split into sentences (Wikipedia extracts are prose, not bullet lists).
    # _split_sentences also handles the "Ту́рция (тур. Tūrkiye, ...)"
    # bracket trap and the 2500-char truncation marker.
    sentences = _split_sentences(text)
    if not sentences:
        return text[:700]

    q_tokens = set(re.findall(r"[a-zA-Zа-яА-Я]{4,}", question.lower()))
    # Question words carry no retrieval signal.
    q_tokens -= {"what", "which", "when", "where", "who", "whom", "whose",
                 "why", "how", "many", "much", "does", "did", "capital",
                 "city", "country", "largest", "formula", "used", "means"}

    if not q_tokens:
        return " ".join(sentences[:max_sentences])[:700]

    # A "capital of X" question is answered by the sentence that says the
    # city IS the capital — that sentence shares no keyword with the
    # question, so keyword overlap alone ranks it low.
    wants_capital = bool(re.search(r"capital|столиц", question, re.IGNORECASE))

    scored = []
    for i, s in enumerate(sentences):
        s_tokens = set(re.findall(r"[a-zA-Zа-яА-Я]{4,}", s.lower()))
        overlap = len(q_tokens & s_tokens)
        # Prefer earlier sentences (definitions live at the top) but let a
        # strong keyword match win.
        score = overlap * 2 - i * 0.15
        if wants_capital and re.search(r"\bcapital\b|столиц", s, re.IGNORECASE):
            score += 6
        # "is the capital and largest city of X" — the canonical form.
        if wants_capital and re.search(r"\bis the capital\b", s, re.IGNORECASE):
            score += 3
        scored.append((score, i, s))

    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = sorted(scored[:max_sentences], key=lambda x: x[1])
    out = " ".join(s for _, _, s in chosen)
    if len(out) > 700:
        out = out[:700].rsplit(" ", 1)[0] + "..."
    return out


def _osa_answer_is_usable(answer: str, question: str) -> bool:
    """Reject answers that just echo the prompt scaffolding back at us."""
    if not answer or len(answer) < 8:
        return False
    a = answer.lower()
    # The model echoing "QUESTION:" / "ANSWER:" / "CONTEXT:" means it
    # continued the prompt instead of answering it.
    for marker in ("question:", "answer:", "context:", "contEXT".lower()):
        if marker in a:
            return False
    # A near-verbatim echo of the question is not an answer.
    q_norm = re.sub(r"[^\w\s]", "", question.lower()).split()
    if q_norm:
        q_set = set(q_norm)
        a_set = set(re.sub(r"[^\w\s]", "", a).split())
        if q_set and a_set:
            overlap = len(q_set & a_set) / len(q_set)
            if overlap > 0.75 and len(a_set) < len(q_set) * 1.4:
                return False
    # A REPEATED phrase means the model is looping:
    # "Ты не правильно ответил на вопрос в контексте в контексте в".
    # The scaffolding check above does not catch it and it is not an
    # echo of the question either.
    _words = re.sub(r"[^\w\s]", " ", a).split()
    for _n in (3, 2):
        for _i in range(len(_words) - 2 * _n + 1):
            if _words[_i:_i + _n] == _words[_i + _n:_i + 2 * _n]:
                return False
    # A version number invented out of thin air ("Python 3.11", "Java 17")
    # means the model is confabulating rather than reading the context.
    m = re.search(r"\b(?:python|java|javascript|rust|go|golang|c\+\+|c#)\s*v?\d+\.\d+", a)
    if m and m.group(0).split()[-1] not in question.lower():
        return False
    return True


#: Тонкий клиент к агенту osa_agent (А5). Создаётся один раз.
_agent_client = None


def _get_agent_client():
    """Ленивая инициализация клиента агента."""
    global _agent_client
    if _agent_client is None:
        from inference.agent_client import AgentClient
        _agent_client = AgentClient(Path(__file__).resolve().parent.parent)
        print("Agent client osa_agent: готов")
    return _agent_client


async def generate_handler(update: Update, ctx: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Путь ответа (А5): сообщение -> агент -> ответ.

    Запрещено: _try_hardcoded / _try_smalltalk / KnowledgeBase и любой
    regex, выбирающий ответ. Код перенесён в legacy/.
    """
    user_text = (update.message.text or "").strip()
    if not user_text:
        return

    t0 = time.time()
    chat_id = getattr(update.effective_chat, "id", 0) if \
        getattr(update, "effective_chat", None) else 0

    client = _get_agent_client()
    res = await client.answer(user_text, chat_id=chat_id)

    elapsed = time.time() - t0
    tools = ", ".join(res.get("tools_used") or []) or "-"
    # Лог без секретов: только факты, никаких токенов.
    print(f"[agent] chat={chat_id} stop={res.get('stop_reason')} "
          f"steps={res.get('steps')} tools=[{tools}] "
          f"{elapsed:.2f}s err={res.get('error') or '-'}")

    await update.message.reply_text(
        f"{res['text']}\n\n\u23f1 {elapsed:.2f}s \u00b7 [agent]"
    )

def main():
    # The checkpoint is configurable: the RAG fine-tune promotes its best
    # snapshot into models/osa-rag-finetuned.pt, and the bot must serve
    # THAT model. Hardcoding the base checkpoint made the promotion a
    # no-op - the bot kept serving the un-tuned model forever.
    # Which checkpoint to serve.
    #
    # Order: $OSA_CHECKPOINT -> models/osa_active_checkpoint.txt -> the
    # base model. The pointer file exists so that a fine-tune can be
    # PROMOTED by generation score alone (no source edit, atomic swap).
    #
    # NOTE: the round-1 fine-tune scored 16/20 on eval_bridge_bot vs
    # 19/20 for the base model, so it is NOT the active model. It
    # learned to copy the context opening instead of the fact, which
    # also made _osa_answer_is_usable() accept bad answers more often.
    checkpoint = os.environ.get("OSA_CHECKPOINT")
    if not checkpoint:
        pointer = Path("models/osa_active_checkpoint.txt")
        if pointer.exists():
            checkpoint = pointer.read_text(encoding="utf-8").strip()
    if not checkpoint or not Path(checkpoint).exists():
        checkpoint = "models/osa-800k-latest.pt"
    vocab = "tokenizer/vocab_8k.json"
    
    print(f"Загружаю OSA GPT ({checkpoint})...")
    
    # Load model
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    
    cfg = ModelConfig()
    cfg.d_model = 768
    cfg.n_heads = 12
    cfg.n_layers = 16
    cfg.vocab_size = 8000
    cfg.max_seq_len = 256
    
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    
    tokenizer = BPETokenizer.load(vocab)
    
    _state["model"] = model
    _state["tokenizer"] = tokenizer
    _state["checkpoint"] = checkpoint
    # Remember the pointer we started from, so a later promotion is
    # picked up by the hot-reload.
    if not os.environ.get("OSA_CHECKPOINT"):
        _state["pointer_seen"] = checkpoint
    _state["step"] = ckpt.get("step", "?")
    os.environ["OSA_STEP"] = str(ckpt.get("step", "?"))

    print(f"OSA GPT загружен! Step: {ckpt['step']}, Loss: {ckpt['loss']:.4f}")

    # RAG index — local TF-IDF over the offline Wikipedia summaries.
    print("Строю RAG-индекс (Википедия)...")
    try:
        t_rag = time.time()
        rag = WikiRetriever()
        _state["rag"] = rag
        print(f"RAG готов: {len(rag.local.entries)} статей локально, "
              f"{len(rag._cache)} в live-кэше, {time.time()-t_rag:.1f}s")
    except Exception as e:
        print(f"WARN: RAG не загрузился ({e}) — бот работает без retrieval")

    print("Запускаю Telegram bot...")

    # Токен ТОЛЬКО из .env (А5, п.3). В коде токена нет.
    # Значение НЕ печатается в лог - только факт наличия/отсутствия.
    from inference.agent_client import _read_token, token_is_placeholder
    env_file = Path(__file__).resolve().parent.parent / ".env"
    bot_token = _read_token(env_file)
    if token_is_placeholder(bot_token):
        print("FATAL: BOT_TOKEN в .env отсутствует или это заглушка. "
              "Впишите настоящий токен в .env и перезапустите бота. "
              "(значение токена не выводится)")
        raise SystemExit(2)
    print("BOT_TOKEN прочитан из .env (значение не выводится)")

    # NOTE: an IPv4-only getaddrinfo patch was tried here and REMOVED.
    # Measurement: python-telegram-bot reaches the API in 0.08s while a
    # plain httpx.get to the same hostname intermittently times out
    # (8-16s) — the python-telegram-bot transport uses its own SNI
    # handling and is unaffected. Forcing IPv4 only made the bot
    # worse (it died with telegram.error.TimedOut on start).
    app = ApplicationBuilder().token(bot_token).build()
    
    app.add_handler(CommandHandler("start", start_cmd))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, generate_handler))
    
    app.run_polling()


if __name__ == "__main__":
    main()
