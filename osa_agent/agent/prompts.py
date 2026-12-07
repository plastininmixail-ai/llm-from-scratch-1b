"""
Системный промпт агента (Ф, msg_029).

ДО ЭТОГОГО системного промпта не было вообще: AgentLoop.run() начинал
с пустого списка сообщений и передавал модели только текущий вопрос
пользователя. Отсюда две из трёх жалоб:
  - модель не знала про единицу угла по умолчанию (п.1);
  - модель не знала про язык ответа (п.2, иероглифы).

Правила здесь:
  - ЯЗЫК: отвечать на языке пользователя, без иероглифов.
  - ЕДИНИЦА УГЛА: если единица не указана - считать в градусах и
    ЯВНО сказать об этом в ответе. Радианы - только если сказано
    «радиан» или угол записан через pi.
  - КОНТЕКСТ: уточнения («в градусах», «а если 20?») относятся к
    предыдущему вопросу - нужно продолжать его, а не отвечать
    на слово буквально.
  - ИНСТРУМЕНТЫ: считать через calculator, не в уме.

ВАЖНО (как и с правилом про радианы в А6): подробные правила НЕ должны
попадать в описание ИНСТРУМЕНТА - у Qwen3 8B длинное описание
инструмента ломает native function calling. Здесь всё в system prompt,
это другой механизм.

Текст правил про единицу дублируется в описании параметра expression
(CALCULATOR_SCHEMA) - там он тоже нужен, потому что модель читает
описание параметра в момент выбора выражения.
"""
from typing import Any, Dict, List, Optional

# ---------- правило единицы угла (для system prompt) ----------
ANGLE_UNIT_RULE = (
    "ЕДИНИЦА УГЛА ПО УМОЛЧАНИЮ: если в вопросе единица угла не указана, "
    "считай, что это ГРАДУСЫ (это бытовая речь: «тангенс 15» = "
    "тангенс 15 градусов), и ЯВНО скажи в ответе, что считал в градусах "
    "(например «Тангенс 15 градусов равен…»). Радианы используй ТОЛЬКО "
    "если в вопросе прямо сказано «радиан», «в радианах» или угол "
    "записан через pi (например pi/3). "
    "Для градусов вызывай calculator с tan(radians(15)), а не tan(15)."
)

# ---------- правило языка ----------
LANGUAGE_RULE = (
    "ЯЗЫК ОТВЕТА: отвечай только на языке пользователя. Если вопрос на "
    "русском - отвечай по-русски. Никогда не используй китайские, "
    "японские или другие иероглифы, если пользователь сам их не "
    "использует. Никаких смешанных языков."
)

# ---------- правило контекста ----------
CONTEXT_RULE = (
    "КОНТЕКСТ ДИАЛОГА: короткое уточнение («в градусах», «а если 20?», "
    "«а для Германии?», «а в рублях?») - это продолжение твоего "
    "предыдущего вопроса, а не новый самостоятельный вопрос. Продолжи "
    "предыдущую тему: пересчитай или уточни ответ с учётом уточнения. "
    "Не объясняй, что такое «градусы», если речь о твоём же предыдущем "
    "расчёте - просто пересчитай в градусах."
)

# ---------- правило инструментов ----------
TOOLS_RULE = (
    "ИНСТРУМЕНТЫ: числовые вычисления (тригонометрия, арифметика, "
    "проценты) ВСЕГДА делай через инструмент calculator. Ты не считаешь "
    "сам - не выдумывай числа. Сначала вызови calculator, потом ответь "
    "по его результату. ВАЖНО: вызывай calculator ЗАНОВО даже если "
    "похожий вопрос уже был в диалоге и похожий ответ уже прозвучал - "
    "всегда пересчитывай через инструмент."
)

# ---------- правило памяти ----------
# Ф (msg_029): think=False убирает thinking-блок, и без него Qwen3 8B
# не додумывает необходимость обращения к памяти. Правило в промпте
# возвращает вызовы memory_save/memory_search/forget (замер A4/A5:
# без правила 0/3, с правилом 3/3).
#
# ВАЖНО: «вызывай ВСЕГДА, даже если факт уже известен из истории».
# История диалога и память - разные вещи: факт может быть в истории
# потому, что его говорили раньше, а в памяти его уже нет.
MEMORY_RULE = (
    "ПАМЯТЬ: инструменты памяти вызывай ВСЕГДА, когда речь о памяти: "
    "memory_save - когда просят запомнить; memory_search - когда "
    "спрашивают о сохранённом (предпочтения, факты обо мне, что ты "
    "знаешь обо мне); forget - когда просят забыть или удалить. "
    "Вызывай инструмент даже если нужный факт уже встречался в истории "
    "диалога: история - это не память, в памяти факта может уже не быть. "
    "Отвечать «я не знаю» или «не могу определить», не вызвав "
    "memory_search, неправильно."
)


def build_system_prompt(user_message: str = "") -> str:
    """Собирает системный промпт для агента."""
    parts = [
        "Ты — помощник ОСА. Отвечай по-русски, кратко и по делу.",
        LANGUAGE_RULE,
        ANGLE_UNIT_RULE,
        CONTEXT_RULE,
        TOOLS_RULE,
        MEMORY_RULE,
    ]
    return "\n\n".join(parts)


def system_message(user_message: str = "") -> Dict[str, Any]:
    """Системное сообщение в формате Ollama/OpenAI."""
    return {"role": "system", "content": build_system_prompt(user_message)}


# Сколько символов результата инструмента тащить в историю
MAX_HISTORY_TOOL_CHARS = 400


def _assistant_with_tools(content: str,
                          calls: List[Dict[str, Any]]
                          ) -> List[Dict[str, Any]]:
    """
    Восстанавливает ход агента СТРОГО в формате живого потока Ollama:

        assistant {content: "", tool_calls: [...]}   <- ответ с вызовом
        tool      {content: "результат"}
        assistant {content: "финальный текст"}       <- ответ после

    Почему именно так (замер 7 задач A6, одна сессия):
        assistant{content: "финал", tool_calls:[...]} + tool   -> 4/7
        assistant{content: "", tool_calls:[...]} + tool + final -> 7/7

    С непустым content у assistant'а с вызовом и БЕЗ отдельного
    финального assistant'а модель считала контекст некорректным и на
    следующих вопросах отвечала «по памяти» без вызова calculator
    (steps=0).
    """
    if not calls:
        return [{"role": "assistant", "content": content}]
    out = [{
        "role": "assistant",
        # content пустой - как в живом потоке, ответ с вызовом
        # не содержит текста.
        "content": "",
        "tool_calls": [{
            "id": c.get("id") or f"hist_{i}",
            "type": "function",
            "function": {
                "name": c.get("name") or "calculator",
                "arguments": c.get("arguments") or {},
            },
        } for i, c in enumerate(calls)],
    }]
    for i, c in enumerate(calls):
        res = str(c.get("result") or "")[:MAX_HISTORY_TOOL_CHARS]
        out.append({
            "role": "tool",
            "tool_call_id": c.get("id") or f"hist_{i}",
            "name": c.get("name") or "calculator",
            "content": res,
        })
    # отдельный финальный assistant - как в живом потоке
    if content:
        out.append({"role": "assistant", "content": content})
    return out


def build_history_messages(history: List[Dict[str, Any]],
                            max_turns: int = 10) -> List[Dict[str, Any]]:
    """
    Превращает историю диалога в сообщения для модели.

    history: список dict-ов с ключами role ('user'/'assistant'),
    content и (для assistant) meta['calls'] - список вызовов
    инструментов с их результатами.

    Возвращает сообщения с чередующимися ролями user/assistant, где
    ходы с инструментами развёрнуты в полную структуру
    (assistant с tool_calls + tool с результатом).
    """
    msgs: List[Dict[str, Any]] = []
    # последняя пара «вопрос -> ответ» - её всегда сохраняем, чтобы
    # не терять контекст темы (даже если ход был без инструментов)
    last_pair: List[Dict[str, Any]] = []
    pending_user: Optional[str] = None

    for h in history or []:
        role = h.get("role")
        content = (h.get("content") or "").strip()
        meta = h.get("meta")
        meta = meta if isinstance(meta, dict) else {}
        # «доверенная» запись: в meta есть ключ 'calls'. Так мы
        # отличаем новые записи (пишутся с Ф) от старых, сделанных
        # до починки. В СТАРЫХ записях только финальный текст, и
        # модель копирует из них образец «ответить, не вызывая
        # инструмент» - поэтому в контекст они не идут.
        trusted = "calls" in meta

        if role == "user":
            if content:
                pending_user = content
                last_pair = [{"role": "user", "content": content}]
            continue

        if role != "assistant":
            continue

        if not trusted:
            # старая запись без структуры хода - пропускаем
            continue

        calls = meta.get("calls") or []
        if calls:
            if pending_user:
                msgs.append({"role": "user", "content": pending_user})
                pending_user = None
            msgs.extend(_assistant_with_tools(content, calls))
            last_pair = []
        elif content:
            # доверенный ход без инструментов (обычная реплика) -
            # сохраняем как обычную пару, чтобы контекст был полным
            if pending_user:
                msgs.append({"role": "user", "content": pending_user})
                msgs.append({"role": "assistant", "content": content})
                last_pair = []
                pending_user = None
            else:
                msgs.append({"role": "assistant", "content": content})
                last_pair = [{"role": "assistant", "content": content}]

    # оставляем последние max_turns пар. Одна пара может дать до 4
    # сообщений (user + assistant с вызовом + tool + финальный
    # assistant), поэтому режем по четырёхкратному запасу.
    msgs = (msgs + last_pair)[-max_turns * 4:]
    if msgs and msgs[0]["role"] == "assistant":
        msgs = msgs[1:]
    return msgs


__all__ = ["build_system_prompt", "system_message", "build_history_messages",
           "ANGLE_UNIT_RULE", "LANGUAGE_RULE", "CONTEXT_RULE", "TOOLS_RULE",
           "MEMORY_RULE"]
