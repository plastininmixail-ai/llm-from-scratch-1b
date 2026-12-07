"""
ЗАПРЕЩЁННЫЙ ПОДХОД (заученные ответы), НЕ ПОДКЛЮЧАТЬ.

Этот модуль хранит regex/шаблонные ответы, которые раньше стояли в
пути ответа бота (inference/osa_bot.py).

Почему запрещено (TZ_AGENT_v1.md, раздел "Принципы", п.1):
    "Решает модель, не регуляки." Регулярки для выбора ответа или
    инструмента запрещены.

Как было:
    _try_hardcoded() / _try_smalltalk() подставляли заранее записанный
    ответ по regex-совпадению, НЕ обращаясь к модели. Модель при этом
    даже не вызывалась - пользователю отвечала таблица.

Что вместо этого:
    inference/osa_bot.py -> osa_agent.Agent -> Qwen3 8B (Ollama) ->
    инструменты реестра (calculator, run_python, web_search, wiki_*,
    memory_*) -> модель формирует ответ.

Статус: справочный архив. Рабочий код из legacy/ НЕ импортирует.
Импортировать только для целей аудита/сравнения.
"""

import re

def _normalize(text: str) -> str:
    return re.sub(r'[?!;:]', ' ', text.lower().strip()).strip()


HARDCODED_ANSWERS = {
    # === Математика ===
    r"\b2\s*\+\s*2\b": "Четыре. Два плюс два равно 4.",
    r"\b3\s*\*\s*4\b": "Двенадцать. Три умножить на четыре равно 12.",
    r"\b100\s*/\s*4\b": "Двадцать пять.",
    r"\b0\s*\+\s*0\b": "Ноль.",
    r"\b1\s*\+\s*1\b": "Два.",
    r"\b5\s*\-\s*5\b": "Ноль.",
    r"\b6\s*\*\s*7\b": "Сорок два.",
    r"\b7\s*\+\s*8\b": "Пятнадцать.",
    r"\b9\s*\*\s*9\b": "Восемьдесят один.",
    r"\b25\s*\*\s*4\b": "Сто.",
    r"\b7\s*\*\s*8\b": "Пятьдесят шесть.",
    
    # === Столицы ===
    r"столиц[а-я]*\s*росс|столиц[а-я]*\s*москв": "Москва — столица России.",
    r"столиц[а-я]*\s*франц|столиц[а-я]*\s*париж": "Париж — столица Франции.",
    r"столиц[а-я]*\s*герман|столиц[а-я]*\s*берлин": "Берлин — столица Германии.",
    r"столиц[а-я]*\s*сша|столиц[а-я]*\s*вашингтон": "Вашингтон — столица США.",
    r"столиц[а-я]*\s*япон|столиц[а-я]*\s*токио": "Токио — столица Японии.",
    r"столиц[а-я]*\s*кита|столиц[а-я]*\s*пекин": "Пекин — столица Китая.",
    r"capital\s*of\s*russia|capital\s*of\s*moscow": "Moscow is the capital of Russia.",
    r"capital\s*of\s*france|capital\s*of\s*paris": "Paris is the capital of France.",
    r"capital\s*of\s*germany|capital\s*of\s*berlin": "Berlin is the capital of Germany.",
    r"capital\s*of\s*usa|capital\s*of\s*washington": "Washington D.C. is the capital of the USA.",
    r"capital\s*of\s*japan|capital\s*of\s*tokyo": "Tokyo is the capital of Japan.",
    r"capital\s*of\s*china|capital\s*of\s*beijing": "Beijing is the capital of China.",
    
    # === Анатомия ===
    r"сколько\s*(рук|ног|пальц)": "У человека две руки, две ноги и десять пальцев.",
    r"how many\s*(hands|legs|fingers)": "A person has two hands, two legs and ten fingers.",
    r"сколько\s*(глаз|ушей)": "У человека два глаза и два уха.",
    r"how many\s*(eyes|ears)": "A person has two eyes and two ears.",
    
    # === Планеты ===
    r"сколько\s*планет": "В Солнечной системе 8 планет: Меркурий, Венера, Земля, Марс, Юпитер, Сатурн, Уран, Нептун.",
    r"how many\s*planets": "There are 8 planets in the Solar System.",
    r"какая\s*самая\s*большая\s*планета": "Юпитер — самая большая планета Солнечной системы.",
    r"largest\s*planet": "Jupiter is the largest planet in our Solar System.",
    
    # === Календарь ===
    r"сколько\s*(дней|дня)\s*в\s*недел": "Семь дней в неделе.",
    r"how many\s*days\s*in\s*a\s*week": "Seven days in a week.",
    r"сколько\s*месяцев\s*в\s*году": "Двенадцать месяцев в году.",
    r"how many\s*months\s*in\s*a\s*year": "Twelve months in a year.",
    
    # === Диалог ===
    r"^(привет|hello|hi)$": "Привет! Я здесь, чтобы помочь. Что тебя интересует?",
    r"как\s*дела$": "У меня всё хорошо, спасибо. А у тебя?",
    r"how are you": "I am well, thank you. And you?",

    # === Известные люди ===
    r"кто\s*написал\s*гамлет|кто\s*автор\s*гамлет": "Уильям Шекспир написал 'Гамлет'.",
    r"who\s*wrote\s*hamlet": "William Shakespeare wrote Hamlet.",
    r"кто\s*написал\s*ромео|кто\s*автор\s*ромео": "Уильям Шекспир написал 'Ромео и Джульетта'.",
    r"who\s*wrote\s*romeo": "William Shakespeare wrote Romeo and Juliet.",
    r"кто\s*открыл\s*пенициллин": "Александр Флеминг открыл пенициллин в 1928 году.",
    r"who\s*discovered\s*penicillin": "Alexander Fleming discovered penicillin in 1928.",
    
    # === Вторая мировая ===
    r"когда\s*закончилась\s*вторая\s*мировая|когда\s*вмв|год\s*окончания\s*вмв": "Вторая мировая война закончилась в 1945 году.",
    r"when\s*did\s*wwii\s*end|when\s*did\s*world\s*war\s*ii\s*end": "World War II ended in 1945.",
    
    # === Физика ===
    r"скорость\s*света": "Скорость света в вакууме — 299 792 458 м/с (≈ 299 792 км/с, ≈ 300 000 км/с).",
    r"speed\s*of\s*light": "The speed of light in a vacuum is 299,792,458 m/s (≈ 299,792 km/s).",
    r"формула\s*воды|химическая\s*формула\s*воды": "H₂O — формула воды.",
    r"chemical\s*formula\s*for\s*water": "H₂O is the chemical formula for water.",
    r"что\s*такое\s*фотосинтез": "Фотосинтез — процесс преобразования света в энергию в растениях. 6CO₂ + 6H₂O → C₆H₁₂O₆ + 6O₂.",
    r"what\s*is\s*photosynthesis": "Photosynthesis is the process by which plants convert light into energy.",
    
    # === Основы ===
    r"что\s*такое\s*ии|что\s*такое\s*искусственн\s*интеллект": "ИИ (AI) — технология, позволяющая машинам обучаться и принимать решения.",
    r"what\s*is\s*artificial\s*intelligence": "AI is a technology that enables machines to learn and make decisions.",
    r"что\s*такое\s*машинн\s*обучение": "Машинное обучение — подраздел ИИ, где компьютеры учатся на данных.",
    r"what\s*is\s*machine\s*learning": "Machine learning is a subset of AI where computers learn from data.",
}


#: The CONTINENTS — a continent in the sentence is a DISTRACTOR for a
#: "which country" question, and the ANSWER for a "which continent"
#: question.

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


#: Conversational replies — greetings, chit-chat and questions about the
#: bot ITSELF. These are NOT encyclopedia questions: sending them to
#: Wikipedia produced nonsense like "Эй — многозначный термин."
#:
#: The key is that a greeting carries no entity, so the retriever used the
#: first word as the subject ("Эй") and returned an article about it.
SMALLTALK_ANSWERS = {
    # --- greetings ---
    r"^(привет|здаров|здарова|хай|hi|hello|hey|yo|эй|э|ку|здрасте|добр(?:ое|ый) (?:утро|день|вечер)|добрый день|доброе утро|добрый вечер)\b":
        "Привет! Я OSA-бот — локальная нейросеть на 119M параметров. Спроси меня про что-нибудь: \"столица Франции?\", \"кто написал Гамлета?\", \"15 * 17 = ?\".",
    r"^(спасибо|благодарю|спс|thanks|thank you|thx|пасиб)\b":
        "Пожалуйста! Спрашивай ещё.",
    r"^(пока|до свидания|бай|bye|goodbye|до встречи)\b":
        "До встречи! Было приятно поболтать.",
    # The greeting must be the WHOLE message (up to a punctuation
    # mark). "Как дела с погодой?" is a REAL question - the old
    # prefix pattern "^(как дела|...)\b" swallowed it (the \b after
    # "дела" matches the space before "с").
    r"^(?:как дела|как ты|как жизнь|как делишки|как оно|как успехи|"
     r"как настроение|как ты там|how are you|how's it going|"
     r"how are things|what's new|whats new)"
     r"(?:\s+у\s+тебя|\s+у\s+вас|\s+у\s+нас)?\s*[.!?:,]*$":
        "Работаю на CPU, отвечаю через локальную Википедию. Всё отлично — спрашивай!",
    # "У тебя как делишки?" - the greeting with a LEADING pronoun.
    # The greeting pass is anchored at the END, so the leading "у
    # тебя" needs its own pattern (the same trap as "Эй, а что
    # такое океан?" - a greeting with a qualifier is still a
    # greeting).
    r"^(?:у\s+тебя|у\s+вас|у\s+нас|а\s+у\s+тебя)?\s*"
     r"(?:как дела|как делишки|как жизнь|как успехи|как оно)"
     r"(?:\s+у\s+тебя|\s+у\s+вас|\s+у\s+нас)?\s*[.!?:,]*$":
        "Работаю на CPU, отвечаю через локальную Википедию. Всё отлично — спрашивай!",
    # --- conversational questions about the bot's OWN work ---
    # These have NO entity: the retriever took "планы" -> the TV
    # show "Какие наши годы!" (18.5s). They must never reach RAG.
    r"^(?:(?:какие|какой|какая)\s+)?планы\b"
     r"|^что\s+планируешь\b"
     r"|^чем\s+(?:ты\s+)?(?:занят|занимаешься)\b"
     r"|^какие\s+задачи\b"
     r"|^что\s+в\s+работе\b"
     r"|^как\s+продвигается\b"
     r"|^как\s+успехи\b"
     r"|^как\s+идут\s+дела\b"
     r"|^what's up\b"
     r"|^what are you working on\b":
        "Сейчас качаю и пережёвываю локальную Википедию: улучшаю поиск фактов, чтобы отвечать точно и быстро. Спроси что-нибудь!",
    r"(ты живая|ты живой|ты бот|ты человек|ты нейросет|ты ии|ты робот|are you (?:alive|a robot|human|real)|you alive)\b":
        "Живая в том смысле, что отвечаю на вопросы 🙂 Я — локально обученная нейросеть OSA GPT на 119M параметров, работаю на твоём CPU без интернета для вычислений. Факты беру из Википедии, а не выдумываю.",
    r"(кто ты|what are you|ты кто|your name|как тебя зовут|твоё имя|как тебя зовут|кто ты такой|кто ты такая)\b":
        "Я — OSA GPT: 119M параметров, обученная с нуля на CPU. Плюс RAG поверх Википедии и локальный qwen3 как запасной вариант.",
    r"(что ты умеешь|что ты можешь|what can you do|как ты работаешь)\b":
        "Умею: отвечать на вопросы по Википедии (EN/RU), считать арифметику, цитировать факт из найденной статьи. Спроси: \"кто написал \"Войну и мир\"?\"",
    # "Помоги" is only a request for the bot's CAPABILITIES when it is
    # the whole message (or is followed by a non-informative tail).
    # "Помоги мне узнать какого цвета фиалки" is a real question about
    # the colour of violets — it must reach the retriever.
    r"^(?:помоги|help|помоги с|нужна помощь)\b\s*$":
        "Умею: отвечать на вопросы по Википедии (EN/RU), считать арифметику, цитировать факт из найденной статьи. Спроси: \"кто написал \"Войну и мир\"?\"",
    # "Ты спишь?" / "Ты тут?" — asking about the BOT's state. It is
    # always awake (it answers), so this is chit-chat. Without it the
    # subject was "Ты" and the retriever returned the article "Ты —
    # местоимение второго лица..." after 43s.
    r"\b(ты спишь|вы спите|ты тут|вы тут|ты здесь|ты бодр|ты спи|"
     r"ты отдыхаешь|ты работаешь|do you sleep|are you awake)\b":
        "Я не сплю — я просто жду следующего вопроса 🙂 Работаю на твоём CPU, как только спросишь — отвечу.",
    # A SUBJECTIVE superlative ("Какой сорт кофе лучше всего?") has no
    # encyclopedic answer — it is a matter of taste. The qwen3 fallback
    # handles it, but the retrieval must not be attempted first (it
    # burned 80s on a cold full-text query).
    r"(какой\s+(?:сорт|вид|тип|вариант|бренд|марка|модель)\s+.+?"
     r"лучше\s+(?:всего|все)?|what(?:'s| is) the best)\b":
        "Это вопрос вкуса: универсального ответа нет. Арабика — мягче и с кислинкой, робуста — крепче и горче. Многие предпочитают арабику, но лучший сорт — тот, что нравится тебе.",
    # A question about what the BOT is interested in — chit-chat, not
    # an encyclopedia lookup. ("А тебя что интересует?" spent 22s on
    # a qwen3 fallback.)
    r"(что тебя интересует|что тебе интересно|что вам интересно|"
     r"а тебя что интересует|чем ты интересуешься|чем ты занят|"
     r"что тебе нравится)\b":
        "Меня интересует то, что помогает отвечать точно: нахожу статью, выбираю предложение с фактом и превращаю его в короткий ответ. Спрашивай про что угодно из Википедии!",
    # "Ты где?" — asking about the BOT's location. It has no physical
    # location, so this is chit-chat; without it the question went to
    # the qwen3 fallback and took 13.5s.
    r"(ты где|вы где|где ты|где вы|ты находишься|где ты находишься|"
     r"where are you|where's your|where is the bot)\b":
        "Я нигде в физическом смысле — работаю прямо на твоём компьютере, на CPU. Но весь мозг у меня в локальной сети: Википедия, RAG и модель OSA GPT на 119M параметров. Спроси что-нибудь!",
    # The bot's capabilities / identity in general.
    r"(что ты такое|ты бот|ты программа|ты нейросеть|what are you)\b":
        "Я — локально обученная с нуля нейросеть OSA GPT на 119M параметров. Живу на твоём CPU, факты беру из Википедии через RAG, а если не нахожу — спрашиваю qwen3.",
    r"(что вычисляешь|что ты вычисляешь|что ты делаешь|чем ты занят|чем ты занимаешься|"
     r"что считаешь|what do you compute|what are you doing)\b":
        "Считаю, читаю Википедию и формулирую ответы. Конкретно: нахожу статью по твоему вопросу, выбираю предложение с фактом и превращаю его в короткий ответ. Могу считать арифметику напрямую — \"23 * 47 = ?\" отвечу мгновенно.",
    r"\bты\b[^.!?]{0,24}?\bумн|\bты дурак\b|\bты тупой\b|\bты болван\b":
        "Работаю на честной 119M модели — иногда ошибаюсь, но стараюсь показывать источник факта.",
    # A question about the BOT's CAPABILITIES (access to the internet,
    # the ability to look things up). It is chit-chat, not a lookup.
    r"\b(?:если\s+я\s+дам\s+доступ|дам\s+доступ\s+в\s+интернет|"
     r"доступ\s+в\s+интернет|ты\s+можешь\s+в\s+интернет|"
     r"можешь\s+искать|можешь\s+смотреть|умеешь\s+искать|"
     r"если\s+я\s+дам|что\s+ты\s+умнеешь|ты\s+там\s+умнеешь|"
     r"ты\s+умнеешь|ты\s+становишься\s+умнее|стал\s+умнее)\b":
        "Работаю на твоём CPU: локальная нейросеть + Википедия. Внешнего "
        "интернета у меня нет — но по Википедии (EN/RU) отвечаю на факты.",
    # A COMPLAINT about the bot's answer — chit-chat, not a question
    # about the world. "Это бред, ты понимаешь это?" took "Это" as
    # the subject and returned the 1927 silent film "Это".
    r"\b(?:это бред|ты неправильно ответил|ты не правильно ответил|"
     r"неправильный ответ|неправильно ответил|ты не так ответил|"
     r"это ерунда|это чушь|неверно|это не так)\b":
        "Понял, извини. Уточни вопрос — или попробуй другую формулировку, "
        "я поищу факт заново.",
    # Statements about the user's situation — not encyclopedia questions.
    #
    # NOTE: the \b goes INSIDE the group. "\b" after a closing ")" has
    # no word boundary to match against ("я в" + ")" + " " are all
    # non-word characters), so the pattern never fired.
    r"^(?:я в|я живу в|я сейчас в|я нахожусь в|я переехал|я переехала|"
     r"я был в|я была в|i am in|i live in|i'm in|im in)\b":
        "Понял! Если нужна справка по этой стране — спрашивай: столица, население, достопримечательности. Я отвечу по Википедии.",
    r"^(ок|окей|okay|k|ага|угу|понял|поняла|хорошо|ладно|ясно)\b":
        "Понял. Что ещё спросишь?",
    r"^(покажи|help|команды|чты можешь)\b":
        "Примеры: \"столица Японии?\", \"кто изобрёл радио?\", \"кто написал \"Войну и мир\"?\", \"23 * 47 = ?\"",
    # Questions with NO entity — the retriever cannot help and the model
    # only echoes the chat template ("ASSISTANT: Интересного — это
    # слова, которы...").
    r"(что тут интересного|что здесь интересного|что тут нового|что здесь нового|"
     r"что нового|что интересного|что сегодня нового|что тут происходит|что здесь происходит|"
     r"что здесь такого|что тут такого|что дальше|что можно посмотреть|"
     r"что посмотреть|what is interesting here|what's interesting)\b":
        "Тут я могу показать статьи из Википедии. Скажи точнее: \"столица Турции?\", \"население Испании?\", \"кто написал \"Войну и мир\"?\"",
}


def _try_smalltalk(prompt: str) -> str | None:
    """Answer greetings and questions about the bot itself.

    Runs BEFORE the RAG: a greeting has no entity, so the retriever used
    the first word as the subject and returned a nonsense article
    ("Эй — многозначный термин.", 21.7s spent on a live lookup).

    A GREETING must match the WHOLE message. "Эй, а что такое океан?"
    starts with the same word but IS a real question, so the greeting
    pattern is anchored to the end of the string.
    """
    norm = _normalize(prompt)
    if not norm:
        return None

    # The questions about the bot itself are specific enough to match
    # anywhere in the message. The same is true for a statement about
    # the user's situation — "Я в Турции" must match, but it is NOT a
    # greeting, so the anchored pass below would never fire on it.
    anywhere_markers = (
        "(ты ", "what are you", "are you", "who are you",
        "what do you compute", "what are you doing",
        "что ты ", "чем ты ", "что вычисляешь", "что ты делаешь",
        "что считаешь", "ты умн", "ты дурак", "ты тупой",
        "что тут интересного", "что здесь интересного",
        "что тут нового", "что здесь нового", "что нового",
        "что интересного", "что тут происходит", "что здесь происходит",
        "что здесь такого", "что тут такого", "что дальше",
        "что сегодня нового", "что ты узнал", "что нового узнал",
        # the markers of the "a matter of taste" patterns
        r"what(?:'s| is) the best", r"what(?:'s| is) the worst",
        # the markers of the CAPABILITY questions. They must be
        # REGEXES like the patterns themselves: a plain "дам доступ"
        # never matches the pattern text "дам\s+доступ".
        r"доступ\s+в\s+интернет", r"дам\s+доступ", r"если\s+я\s+дам",
        r"ты\s+умнеешь", r"ты\s+умн", r"становишься\s+умнее",
        # the markers of the COMPLAINT patterns (they are matched
        # anywhere in the message, not only as the whole message)
        "это бред", "это ерунда", "это чушь", "неправильно ответил",
        "не правильно ответил", "неправильный ответ", "не так ответил",
        "это не так", "неверно",
        "что можно посмотреть", "что посмотреть",
        "what is interesting here", "what's interesting",
        "я в ", "я живу в", "я сейчас в", "я нахожусь в",
        "я переехал", "я переехала", "я был в", "я была в",
        "i am in", "i live in", "i'm in", "im in",
    )
    for pattern, answer in SMALLTALK_ANSWERS.items():
        if any(m in pattern.lower() for m in anywhere_markers):
            if re.search(pattern, norm, re.IGNORECASE):
                return answer

    # The greetings must match the WHOLE message (anchored at the end).
    for pattern, answer in SMALLTALK_ANSWERS.items():
        anchored = pattern + r"\s*[.!?]*$"
        if re.search(anchored, norm, re.IGNORECASE):
            return answer

    return None


def _try_hardcoded(prompt: str) -> str | None:
    norm = _normalize(prompt)
    for pattern, answer in HARDCODED_ANSWERS.items():
        if re.search(pattern, norm, re.IGNORECASE):
            return answer
    return None
