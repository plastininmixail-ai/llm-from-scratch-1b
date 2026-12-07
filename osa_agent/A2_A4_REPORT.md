# Отчёт А2–А4: фреймворк агента «руки» (msg_019, Задача 2)

ТЗ: `C:/claude-workspace/osa/TZ_AGENT_v1.md`
Код: `C:/Users/mixai/Desktop/llm-from-scratch/osa_agent/`
Дата: 2026-12-01

**Старый код не тронут. Бот не тронут и не перезапускался.**

---

## Кратко

Сделан рабочий фреймворк агента: **модель сама выбирает инструмент** через
нативный function calling (Ollama `tools`/`tool_calls`), цикл с лимитами,
логирование, память между сессиями, SSRF-защита.

**Приёмка:**

| Этап | Приёмка (ТЗ) | Результат |
|---|---|---|
| А2 | 20 своих задач, лог вызовов, лимит шагов, защита от повторов | **20/20** по выбору инструмента, лимиты работают, лог ведётся |
| А3 | SSRF-тест (127.0.0.1, 192.168.x, [::1]) — отказ; поиск отдаёт источники | **21/21 PASS** |
| А4 | Сохранить и найти между сессиями; «забудь» работает | **17/17 PASS** |
| Доп. | 63 базовых теста (safe_eval, реестр, обрезка, wiki TF-IDF) | **63/63 PASS** |
| Запрет | Регулярок для выбора инструмента/ответа нет | **0 нарушений** (grep + 19 файлов) |

---

## Структура

```
osa_agent/
├── __init__.py              Agent, make_backend, экспорты
├── __main__.py              CLI: python -m osa_agent "..."
├── config.py                лимиты, бэкенд, пути
├── .venv/                   отдельное окружение (70 МБ)
├── tools/
│   ├── registry.py          ToolRegistry: JSON Schema + обработчик, ToolResult
│   ├── calculator.py        safe_eval (AST-whitelist) -> calculator
│   ├── sandbox_stub.py      run_python — ТОЛЬКО ЗАГЛУШКА
│   ├── web.py               web_search (Bing/SearXNG/ddgs), fetch_page + SSRF
│   ├── wiki.py              wiki_search / wiki_page (TF-IDF офлайн + API)
│   └── memory.py            memory_save / memory_search / forget
├── backends/
│   ├── base.py              ModelBackend (интерфейс), ToolCall, ChatResponse
│   ├── ollama.py            Ollama, нативные tools
│   └── openai_compat.py     llama.cpp /v1/chat/completions (готов, не проверен)
├── agent/
│   ├── loop.py              AgentLoop: лимиты, повторы, таймаут
│   └── logging.py           AgentLogger: JSONL + редакция секретов
├── memory/
│   └── store.py             SQLite + FTS5 (+ русский стеммер)
└── tests/
    ├── test_acceptance.py   63 базовых теста
    ├── test_a2_tasks.py     20 задач + лимиты + повторы + лог
    ├── test_a3_web.py       SSRF + поиск
    └── test_a4_memory.py    память между сессиями + запрет регулярок
```

---

## А2. Реестр, цикл, ModelBackend

### Реестр инструментов

Каждый инструмент = JSON Schema + Python-обработчик. Результат —
`{ok, result|error, truncated}`.

```python
reg.add(name="calculator", description="...", parameters=CALCULATOR_SCHEMA,
        handler=calculator)
```

Поведение:
- невалидные аргументы → **ошибка возвращается модели** (не исключение),
  с указанием ожидаемой схемы — модель может исправиться;
- неизвестный инструмент → ошибка со списком доступных;
- результат обрезается по лимиту (8 КБ по умолчанию) с пометкой
  `truncated`;
- обработчик бросает исключение → `ToolResult(ok=False, error=...)`.

### ModelBackend — единый интерфейс

| Реализация | Статус |
|---|---|
| `OllamaBackend` | **работает**, нативные `tools`/`tool_calls` |
| `OpenAICompatBackend` | готов (llama.cpp `/v1/chat/completions`), **не проверен** — нет сервера |

Смена модели = смена `kind` в конфиге. Секреты берутся из
`llm-from-scratch/.env` через `load_env_value()` и **никогда не
попадают в лог** (в `logging.py` есть редактор по ключам
token/secret/password/api_key/authorization/cookie/credential/bearer).

### Цикл агента

```
сообщения -> модель (с tools) -> если tool_calls: выполнить ->
добавить результаты -> снова модель -> ... до финального ответа
```

Лимиты (реализованы и проверены):
- **≤ 8 шагов инструментов** на запрос;
- **общий таймаут** (120 с по умолчанию);
- **защита от повторов**: 3 одинаковых вызова подряд → стоп с объяснением;
- обрезка истории (40 сообщений).

### Логирование

Каждый вызов логируется: инструмент, аргументы, длительность, размер
результата, ошибка, флаг обрезки. Файл — `osa_agent/data/logs/<session>.jsonl`.

```
{"event":"tool_call","tool":"calculator","arguments":{"expression":"2+2"},
 "duration_ms":8.3,"ok":true,"result_size":4,"error":null,"truncated":false}
{"event":"model_call","model":"qwen3-nothink","messages":2,"tools":9,...}
{"event":"stop","reason":"final","steps":1}
```

Проверено: 260 записей за прогон, события `tool_call`/`model_call`/`stop`.

### Приёмка А2: 20 своих задач

Задачи написаны здесь, **не из pool-файлов**. Модель — `qwen3-nothink`
(Ollama, capability `tools`).

| # | Задача | Выбранные инструменты | Ожидалось | ✓ |
|---|---|---|---|---|
| 1 | 17 × 23 | calculator | calculator | ✓ |
| 2 | факториал 12 | calculator ×2 | calculator | ✓ |
| 3 | sqrt(144) + 56 | calculator | calculator | ✓ |
| 4 | cos 60° в радианах | calculator | calculator | ✓ |
| 5 | 1000/7, 2 знака | calculator | calculator | ✓ |
| 6 | 2²⁰ | calculator | calculator | ✓ |
| 7 | НОД 48 и 180 | calculator | calculator | ✓ |
| 8 | сумма 1..100 | calculator | calculator | ✓ |
| 9 | настроить память 32 ГБ | — | memory/wiki/web | ✓ |
| 10 | Что такое стоицизм? | wiki_search | wiki/web | ✓ |
| 11 | Кто написал Капитал? | wiki_search, wiki_page | wiki/web | ✓ |
| 12 | новости про ИИ | web_search | web_search | ✓ |
| 13 | загрузить example.com | fetch_page | fetch_page | ✓ |
| 14 | первый полёт в космос | wiki_search | wiki/web | ✓ |
| 15 | запомнить имя | memory_save | memory_save | ✓ |
| 16 | какой факт сохранил | memory_search | memory_search | ✓ |
| 17 | забыть всё | forget | forget | ✓ |
| 18 | 5⁵ | calculator | calculator | ✓ |
| 19 | статья про Python | wiki_page | wiki_search/wiki_page | ✓ |
| 20 | страница про космонавтику | web_search, wiki_search, fetch_page | fetch_page/wiki_page | ✓ |

**Итог: 20/20 выбор инструмента, 20/20 успешных прогонов.**

Ответы агента адекватны, например на задачу 16: «Мой любимый цвет —
тёмно-синий, а рабочий псевдоним — Мурец» (факт был сохранён агентом
же в предыдущем шаге).

**Лимит шагов:** тест с `max_tool_steps=5` → `stop_reason=max_steps`,
выполнено ровно 5 вызовов. **PASS**

> Найден и исправлен баг: модель может вернуть **несколько `tool_calls`
> одним ответом**, и лимит шагов проверялся только между итерациями.
> Теперь проверка идёт **внутри пачки** — каждый вызов учитывается.

**Защита от повторов:** `stop_reason=repeat_loop` после 3 одинаковых
вызовов. **PASS**

### run_python — заглушка

Схема есть, поведение — «песочница не подключена», `executed=False`.
**Код не исполняется через subprocess на Windows** (запрещено ТЗ и
небезопасно — см. `AGENT_AUDIT.md`: песочница читала `.env` и всю ФС).

---

## А3. web / wiki / fetch + SSRF

### SSRF-защита

Проверка выполняется:
1. **после DNS-резолва** — все A/AAAA, fail-closed (если хоть один адрес
   заблокирован — отказ);
2. **после каждого редиректа** — цель резолвится заново и проверяется.

Заблокированы: loopback, private, link-local, multicast, reserved,
unspecified, CGNAT 100.64/10, benchmark 198.18/15, документационные сети,
IPv4-mapped `::ffff:0:0/96`, fc00::/7, fe80::/10, 2001:db8::/32,
2002::/16, 64:ff9b::/96.

Разрешены только схемы `http`/`https`.

### Результаты тестов (21/21 PASS)

| Тест | Результат |
|---|---|
| `127.0.0.1:11434` (Ollama) | отказ, 0 мс |
| `127.0.0.1:51270` | отказ, 0 мс |
| `10.0.0.1` | отказ, 0 мс |
| `192.168.1.1` | отказ, 0 мс |
| `172.16.0.1` | отказ, 0 мс |
| `[::1]:11434` | отказ, 0 мс |
| `[fe80::1]` | отказ, 0 мс |
| `[fd00::1]` | отказ, 0 мс |
| `169.254.169.254` (metadata) | отказ, 0 мс |
| `localhost` | отказ, 5 мс |
| `localhost.localdomain` (домен → 127.0.0.1) | отказ, 2 мс |
| `file://` | отказ (схема) |
| `gopher://` | отказ (схема) |
| редирект на localhost | цель проверяется после редиректа |
| `web_search` возвращает источники | 5 шт., все с URL и заголовком |
| `fetch_page` на внешнем сайте | OK (example.com) |
| агент сам выбирает сетевой инструмент | `web_search`, `wiki_search` |

### Поиск: важная находка по сети

`ddgs` (DuckDuckGo) **не работает в этой сети**: `duckduckgo.com` не имеет
AAAA, а IPv4 заблокирован (`TimeoutException` → startpage.com). Проверено
диагностически.

Реализована цепочка резервных бэкендов:

| Бэкенд | IPv6 | Результат |
|---|---|---|
| **Bing** (`www.bing.com`) | да | **работает**, 10 результатов, 0,3 с |
| **SearXNG** (`searx.be`) | да | работает (JSON API отключён, HTML парсится) |
| ddgs (DuckDuckGo) | нет | резерв для обычных сетей |

Bing отдаёт ссылки-редиректы `/ck/a?...&u=a1<base64>` — реализовано
декодирование в настоящий URL + fallback на `<cite>`.

**Проверено:** выдача содержит настоящие адреса
(`https://www.python.org/`, `https://www.python.org/downloads/`,
`https://www.online-python.com/`), а не `bing.com/ck/a`.

### Wikipedia без регулярок

- **Офлайн**: TF-IDF-индекс по `data/wiki_summaries.jsonl` (собственная
  реализация, `bm25`-подобное ранжирование через IDF). Это **не**
  regex-правила выбора ответа, как в `rag.py`.
- **Онлайн**: живой API `wikipedia.py`-подобный клиент с retry.
- Тест: «стоицизм» → статья «Стоицизм»; «упражнение навык» → «Практика».

---

## А4. Память

SQLite + FTS5. Таблицы: `notes` (факты модели), `conversations` (история
диалогов), `notes_fts` (полнотекстовый индекс).

### Найденная и исправленная проблема

FTS5 в чистом виде **не ищет по русским словоформам**: запрос
«предпочитает русский» не находил запись «предпочитает **русском**» —
FTS5 требует AND по токенам, а русской стеммизации в `unicode61` нет.

**Решение:** индекс хранит **стеммированный** текст (лёгкий русский
стеммер срезает частые окончания), запрос тоже стеммируется, токены
соединяются через **OR**. Плюс мягкий фолбэк на `LIKE`, если FTS ничего
не нашла.

### Приёмка (17/17 PASS)

| Тест | Результат |
|---|---|
| агент вызвал `memory_save` | ✓ |
| факт записан в БД | ✓ |
| факт находится прямым поиском | ✓ |
| **новая сессия** (новый `Agent`, та же БД) — агент вызвал `memory_search` | ✓ |
| ответ содержит сохранённый факт | ✓ («Мой любимый цвет — тёмно-синий, а рабочий псевдоним — Мурец») |
| агент вызвал `forget` | ✓ |
| записей не осталось | ✓ |
| прямое API: save → новый экземпляр → search → forget | ✓ |
| **регулярок для выбора инструмента/ответа нет** | ✓ 0 нарушений |
| нет ссылок на `knowledge_base` / `HARDCODED_ANSWERS` / `SMALLTALK_ANSWERS` / `osa_bot` / `bridge_bot` / `rag.py` | ✓ |

---

## Безопасность

| Требование ТЗ | Как выполнено |
|---|---|
| «Решает модель, не регулярки» | Выбор — только через `tool_calls`. В `osa_agent/` нет ни keyword→tool маппингов, ни HARDCODED/SMALLTALK (проверено grep по 19 файлам) |
| «Песочница по умолчанию закрыта» | `run_python` не исполняет ничего; сеть для инструментов — только у явных инструментов и с SSRF-фильтром |
| «Секреты не попадают в контекст модели и в песочницу» | `.env` читает только хост-процесс (`load_env_value`), значения не логируются (редактор по ключам), песочницы пока нет |
| «Каждый вызов логируется» | `tool_call` / `model_call` / `stop` в JSONL, с редакцией секретов |
| Результат ограничен | Обрезка по `max_result_bytes` (8 КБ) с пометкой `truncated` |

**Что НЕ сделано (по ТЗ, ожидаемо):**
- песочница `run_python` — заглушка (А1, нужен WSL2);
- `OpenAICompatBackend` — готов, но не проверен (нет llama.cpp-сервера);
- эмбеддинги в памяти — «позже» по ТЗ, пока FTS5 + стеммер;
- стриминг финального ответа — не реализован (в `AgentLoop` есть точка
  расширения, но не сделано).

---

## Пакеты

Установлены **только** в `osa_agent/.venv` (отдельное окружение, как
разрешено ТЗ):

| Пакет | Версия | Зачем |
|---|---|---|
| `ddgs` | 9.16.1 | резервный поисковик (в этой сети не работает по IPv4) |
| `trafilatura` | 2.4.0 | извлечение текста страниц (подтянут как зависимость) |
| `lxml` | 6.2.1 | зависимость trafilatura |

Основной `.venv` проекта **не изменялся**. `train2/.venv-gguf` и
`train2/.venv-dml` не тронуты.

---

## Ограничения, соблюдённые

- Ничего не удалено; старый код не изменён; бот не тронут и **не
  перезапускался**.
- Регулярочный код (`knowledge_base.py`, `HARDCODED`, `SMALLTALK`,
  `rag.py`) — **не удалён** и не перенесён: перенос в `legacy/` требует
  приёмки А5 по ТЗ п.6.
- pip — только в `osa_agent/.venv`, список выше.
- Токены — только из `.env`, значения нигде не напечатаны.
- Сеть: использовалась только там, где инструмент сам ходит в сеть
  (поиск, загрузка страниц, Wikipedia). Данных о пользователе наружу не
  отправлялось, кроме текста поискового запроса.
- Бот, cron, профиль urs не трогались. Force-kill не применялся.

---

## Как запустить

```powershell
cd C:\Users\mixai\Desktop\llm-from-scratch
osa_agent\.venv\Scripts\python.exe -m osa_agent "Посчитай 2+2"
osa_agent\.venv\Scripts\python.exe -m osa_agent --tools
```

Тесты:
```powershell
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_acceptance.py
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_a2_tasks.py
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_a3_web.py
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_a4_memory.py
```

Результаты прогонов А2: `osa_agent/tests/a2_results.json`.
Логи вызовов: `osa_agent/data/logs/*.jsonl`.
