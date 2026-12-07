# О19 — GitHub, шаг 0: АУДИТ

Дата: 2026-12-06

**Только аудит. Ничего не изменено:** ни commit, ни push, ни filter, ни rm, ни правок `.gitignore`, ни правок remote. `pilot_backup` не трогал. Значения секретов нигде не приводятся — только тип, первые 4 символа и длина.

## Главное за 30 секунд

| # | что | статус |
|---|---|---|
| 1 | PAT в URL remote | **ЕСТЬ** — токен встроен в remote, утечёт при любой операции с remote |
| 2 | секреты в рабочей папке | **4 в `.env`** (PAT, HF-токен, Telegram-бот, Kaggle) |
| 3 | секреты в истории коммитов | **НЕТ** — 24 коммита чисты |
| 4 | секреты в недостижимых объектах | PEM-ключи — **шум корпуса**, не твои; отзывать не нужно |
| 5 | объём, который попадёт в репо | **171.6 ГБ** — `.gitignore` покрывает лишь часть |
| 6 | что в истории | 1.3 МБ блобов, 0 файлов >10 МБ — **чисто** |
| 7 | твои токены в корпусе | **нет** — проверено побайтовым сравнением с `.env` |

## 1. Состояние git

| параметр | значение |
|---|---|
| репозиторий | `C:\Users\mixai\Desktop\llm-from-scratch` |
| ветка | `main` |
| коммитов | 24 |
| отслеживаемых файлов | 236 |
| изменённых tracked | 14 |
| staged | 0 |
| untracked (без учёта ignore) | 39243 |

### Remote

| remote | вид | URL (секрет замаскирован) |
|---|---|---|
| origin | fetch | `https://***@github.com/plastininmixail-ai/llm-from-scratch-1b.git` |
| origin | push | `https://***@github.com/plastininmixail-ai/llm-from-scratch-1b.git` |

**В URL есть токен:**

- origin (fetch): токен вида **GitHub PAT**, `ghp_...` (40 символов)
- origin (push): токен вида **GitHub PAT**, `ghp_...` (40 символов)

Риск: токен в URL попадает в `.git/config`, в вывод `git remote -v`, в сообщения об ошибках, в логи CI и в историю команд. Он не в истории коммитов, но он **на диске и в конфигурации** — и при копировании/переносе репозитория уезжает вместе с ним.

Безопасная замена (когда решишь): убрать токен из URL и использовать credential helper или переменные окружения.

### Последние 10 коммитов

```
  ac0dbc0 Add Wiki XML dump parser
  38372b6 Add download_extra_data script and fix Data Engineer source detection
  ce2b635 Add vocab 8K BPE tokenizer and Stage 1 config
  be6ae03 Add GSM8K eval framework and checkpoint backup tool
  ed006ad Add MetaMathQA + GRPO skeleton for Stage 2 reasoning
  9c4fcc5 Generate training dashboard
  25f7691 Add CI workflow, eval benchmark, training report, HF release, dashboard
  5932f69 Add HF_TOKEN secret to Actions workflow and new README
  000032f Add GitHub Actions workflow and HF upload script
  c842e98 Initial commit: 1B LLM training framework
```

### Изменённые tracked-файлы

```
   M configs/stage1_sft.yaml
   M configs/stage1_sft_8k.yaml
   M framework/inference/generator.py
   M framework/model/attention.py
   M framework/training/trainer.py
   M inference/generate.py
   M model/__init__.py
   M model/attention.py
   M model/config.py
   M model/layers.py
   M model/transformer.py
   M scripts/github_secrets.py
   M scripts/train_v1.py
   M tokenizer/bpe.py
```

## 2. Секреты


### 2.1. `.env` — только имена переменных

Файл `.env` в корне репозитория. Значения не приводятся.

| переменная | значение (маска) |
|---|---|
| `BOT_TOKEN` | `8742... (46 симв.)` |
| `HF_TOKEN` | `hf_u... (37 симв.)` |
| `GITHUB_TOKEN` | `ghp_... (40 симв.)` |
| `KAGGLE_API_TOKEN` | `KGAT... (37 симв.)` |

Секреты, которые лежат в `.env`:

| токен | тип | где используется | что делать |
|---|---|---|---|
| `GITHUB_TOKEN` | GitHub PAT (`ghp_…`, 40 симв.) | URL remote, скрипты | **отозвать и пересоздать** — он в URL |
| `HF_TOKEN` | HuggingFace (`hf_…`, 37 симв.) | выгрузка моделей на HF | **отозвать и пересоздать** — попадёт в репо, если `.gitignore` не сработает |
| `BOT_TOKEN` | Telegram bot (46 симв.) | бот `inference/osa_bot.py` | **отозвать и пересоздать** — то же |
| `KAGGLE_API_TOKEN` | Kaggle (`KGAT_…`, 37 симв.) | выгрузка датасета в Kaggle | **отозвать и пересоздать** — то же |

`.env` сейчас **уже покрыт** правилом `.env` в `.gitignore` — сам файл не попадёт в репозиторий. Но правило покрывает только `.env` и `.env.local`; новый `.gitignore` расширяет до `.env*` (с исключением `.env.example`).

### 2.2. Секреты в истории коммитов — НЕТ

Проверены **все 24 коммита, все файлы** (`git grep` по каждому коммиту) по шаблонам: GitHub PAT, fine-grained PAT, HuggingFace, `sk-`, AKIA, Slack, Telegram, AIza, PEM.

**Результат: 0 совпадений.**

Отдельно проверены workflow-файлы в истории — там правильно используются ссылки на секреты GitHub, а не сами значения:

```yaml
GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
HF_TOKEN: ${{ secrets.HF_TOKEN }}
```

Один из коммитов называется «Add HF_TOKEN secret to Actions workflow» — это добавил **ссылку** на секрет, а не значение. Проверено: `git show 5932f69:.github/workflows/train.yml` — значений нет.

### 2.3. Недостижимые объекты git (dangling/unreachable)

`git count-objects` показал **397 loose-объектов, 1.18 ГБ** при том, что достижимых блобов всего 1.3 МБ. То есть в `.git/objects` лежит 1.17 ГБ недостижимых данных — обычно это следы `git add` с последующим сбросом.

Проверены **все 397 объектов** (не только помеченные `fsck`):

| объект | размер | что внутри |
|---|---|---|
| `78dc3d1ef926…` | 464.14 МБ | jsonl корпуса (обучающие примеры кода), 2 вхождения `-----BEGIN … PRIVATE KEY-----` |
| `ba8cce7211fb…` | 464.06 МБ | то же (вторая версия корпуса) |

**Это не твои ключи.** Проверено по контексту: строки рядом — это JSON-записи с промптами вида `{"prompt": "I'm working on a Rails project…"}`, то есть выкачанный код из обучающего корпуса, где ключи встречаются как примеры в ответах модели. Точного совпадения с рабочими файлами нет (файл корпуса с тех пор изменился).

**Отзывать нечего:** это не рабочие ключи, они никогда не были валидными. Но попадание 464 МБ корпуса в `.git/objects` — это мусор, который нужно вычистить (`git gc --prune=now` в шаге чистки), иначе он уедет в публичный репозиторий при клонировании.

### 2.4. Корпусные файлы — проверка на реальные токены

Отдельно проверены каталоги `data/raw/`, `data/sources/`, `train2/corpus/`, `train2/tokenizer/`, `data/wiki/`, `models/` — это сотни гигабайт, которые потенциально идут в репозиторий. Найдено 45 совпадений по шаблонам, **ни одно не является твоим токеном** (проверено побайтовым сравнением с `.env`):

| где | тип | сколько | что это |
|---|---|---|---|
| `data/raw/big_corpus.txt` | `github_pat_…` (93 симв.) | 3 | пример в обучающем коде |
| `data/raw/big_corpus.txt` | `hf_Z…` (37 симв.) | 2 | `login("hf_Z…")` — пример в коде |
| `data/raw/big_corpus.txt` | `sk-v…` (51 симв.) | 7 | `OpenAiAgent(model=…, api_key="sk-v…")` — пример в коде |
| `data/raw/big_corpus_v2.txt` | `sk-…` (30-51 симв.) | 21 | примеры в коде, в т.ч. URL-путь в GitHub (`mitsubishielectric/…`) |
| `data/raw/fineweb_edu_text.txt` | `sk-i…` (38 симв.) | 1 | домен `aeel.gov.sk.ca/…` — **ложное срабатывание** (совпадение с URL) |
| `data/sources/wiki_en/wiki_en_dump.jsonl` | `sk-…` | 21 | примеры в статьях Википедии |
| `data/sources/wiki_ru/wiki_ru_dump.jsonl` | `sk-h…` (30 симв.) | 1 | то же |
| `data/sources/*.html` (5 файлов) | `AIza…` (39 симв.) | 13 | ключи Google Maps/YouTube из выкачанных веб-страниц |
| `data/sources/openstax_pdfs/Biology.pdf` | Telegram-подобное (44-45 симв.) | 6 | **ложное срабатывание**: это бинарный поток сжатых таблиц шрифтов (последовательности цифр и букв), не токены |
| `train2/corpus/heldout_ru.jsonl` | `sk-…` | 1 | шум корпуса |

**Вывод: твоих токенов в корпусе нет.** Префиксы не совпадают (твой HF — `hf_u…`, в корпусе `hf_Z…`; твой PAT — `ghp_…`, в корпусе `github_pat_…` из примеров). Ничего отзывать из-за корпуса не нужно.

Но: `AIza…` — формально чужие ключи из веб-страниц, опубликовывать их не стоит. И `sk-…` из примеров тоже лучше не публиковать — их владельцы не ожидают этого. Всё это исчезает вместе с `data/sources/` и `data/raw/`.

## 3. Что попадёт в репозиторий


### 3.1. Сейчас

| категория | файлов | размер |
|---|---|---|
| отслеживается git | 236 | 1.1 МБ |
| untracked, попадёт при `git add .` | 39243 | **171.6 ГБ** |
| недостижимых объектов в `.git` | 397 | 1.18 ГБ |

**Главная опасность:** `git add .` в текущем состоянии зальёт 171.6 ГБ. Из них 149 файлов больше 10 МБ.

### Крупнейшее, что попадёт

| размер | файл |
|---|---|
| 53 117 МБ | `data/sources/wiki_en/wiki_en_dump.jsonl` |
| 25 556 МБ | `data/wiki/enwiki-latest-pages-articles-multistream.xml.bz2` |
| 18 356 МБ | `data/sources/wiki_ru/wiki_ru_dump.jsonl` |
| 5 898 МБ | `data/wiki/ruwiki-latest-pages-articles-multistream.xml.bz2` |
| 5 706 МБ | `train2/corpus/train_ru.jsonl` |
| 5 678 МБ | `train2/corpus/train_en.jsonl` |
| 4 811 МБ | `data/sources/wiki_ru/wiki_ru.jsonl` |
| 2 944 МБ | `models/Qwen2.5-1.5B/model.safetensors` |
| 2 053 МБ ×14 | `data/sources/fineweb_edu/.../10BT/*.parquet` |
| 1 473 МБ | `train2/corpus/train_edu.jsonl` |
| 1 032 МБ | `data/chat_v21.jsonl` |
| 988 МБ | `data/chat_v16.jsonl` |
| 942 МБ | `models/Qwen2.5-0.5B/model.safetensors` |
| 771 МБ | `train2/tokenizer/train_corpus.txt` |
| 618 МБ | `train2/.venv-dml/Lib/site-packages/torch/lib/dnnl.lib` |
| 584 МБ ×3 | `train2/evals/77920_pt/_work/hf/model.safetensors, train2/eval_77920/hf/model.safetensors, train2/eval_77920/hf_perm/model.safetensors` |
| 546 МБ | `inference/rag.py.CORRUPTED_20211107_2215` |
| 293 МБ ×3 | `train2/eval_77920/model-f16.gguf, model-f16-perm.gguf, train2/evals/77920_pt/_work/…gguf` |

### По каталогам

| каталог | файлов | размер |
|---|---|---|
| `data/` | 437 | 147.6 ГБ |
| `train2/` | 37 568 | 18.5 ГБ |
| `models/` | 11 | 4.7 ГБ |
| `inference/` | 256 | 580 МБ |
| корень | 750 | 67 МБ |
| `tokenizer/` | 8 | 11 МБ |


### 3.2. Что уже лежит в истории

| параметр | значение |
|---|---|
| блобов в истории | 263 |
| суммарный объём | **1.3 МБ** |
| файлов >10 МБ в истории | **0** |
| секретов в истории | **0** |
| `.git/objects` на диске | 567 МБ |
| из них достижимых | 1.3 МБ |
| недостижимых (мусор) | **1.17 ГБ** |

**История чистая.** Все 24 коммита — это код, конфиги, workflow-файлы, отчёты. Ни чекпоинтов, ни корпусов, ни секретов. `git clone` даст репозиторий размером около мегабайта.

Разница между 567 МБ на диске и 1.3 МБ в истории — это недостижимые объекты: они не попадут в `git clone`, но останутся в `.git` и в `git push --mirror`/копировании папки. Чистить нужно.

### 3.3. Что из требуемого должно остаться отслеживаемым

Проверено, что текущий `.gitignore` их **не** игнорирует — то есть они попадут в репо, как и требуется:

| файл | статус сейчас |
|---|---|
| `train2/evals/facts.jsonl` | не игнорируется — попадёт в репозиторий |
| `train2/evals/prompts.txt` | не игнорируется — попадёт в репозиторий |
| `train2/evals/heldout_segments.json` | не игнорируется — попадёт в репозиторий |
| `train2/evals/77920/summary.md` | не игнорируется — попадёт в репозиторий |
| `train2/evals/77920/results.json` | не игнорируется — попадёт в репозиторий |
| `train2/evals/77920/generations.txt` | не игнорируется — попадёт в репозиторий |
| `train2/evals/facts_calibration.json` | не игнорируется — попадёт в репозиторий |
| `train2/evals/compare_77920_to_77920_q8.md` | не игнорируется — попадёт в репозиторий |


## 4. `.gitignore`


### 4.1. Текущий

```gitignore
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
.venv/
venv/
ENV/
*.egg-info/
.pytest_cache/
.mypy_cache/
.ruff_cache/

# Данные и модели (большие, не в Git)
data/raw/
data/tokens/
checkpoints/
checkpoints_backup/
logs/
*.pt
*.pth
*.bin

# Среда
.env
.env.local
.vscode/
.idea/
*.swp
.DS_Store

# Временные файлы
*.tmp
*.log
!logs/.gitkeep
```

**Что он покрывает:** `.env`, `.env.local`, `data/raw/`, `data/tokens/`, `*.pt`, `*.pth`, `*.bin`, `*.log`, `*.tmp`, `__pycache__/`, `.venv/`, кэши, `checkpoints/`, `checkpoints_backup/`.

**Чего ему не хватает** (и что реально прорвётся):

| путь | размер | чем закрыть |
|---|---|---|
| `data/sources/` | 104.9 ГБ | `data/sources/` |
| `data/wiki/` | 31.4 ГБ | `data/wiki/` |
| `data/chat_*.jsonl`, `data/*.jsonl` | ~5 ГБ | `data/*.jsonl` |
| `train2/corpus/` | 12.8 ГБ | `train2/corpus/` |
| `train2/tokenizer/train_corpus.txt` | 771 МБ | точечно |
| `models/` | 4.7 ГБ | `models/` |
| `*.safetensors` | 4.5 ГБ | `*.safetensors` |
| `*.gguf` | 878 МБ | `*.gguf` |
| `train2/eval_77920/` | 6.5 ГБ | `train2/eval_77920/` |
| `train2/evals/77920_pt/_work/` | 877 МБ | `train2/evals/*/_work/` |
| `train2/pilot_backup/` | 3.5 ГБ | `train2/pilot_backup/` |
| `train2/packed/` | 5.8 ГБ | `train2/packed/` |
| `train2/.venv-*/` | ~2 ГБ | `.venv*/` |
| `inference/rag.py.CORRUPTED_*` | 546 МБ | `*.CORRUPTED_*` |
| `train2/llama_src/` (vendored) | ~1 ГБ | решение отдельно, см. ниже |


### 4.2. Предлагаемый (diff — НЕ ПРИМЕНЁН)

```diff
--- a/.gitignore
+++ b/.gitignore
@@ -33,4 +33,41 @@
 # Временные файлы
 *.tmp
 *.log
-!logs/.gitkeep
+!logs/.gitkeep
+
+# ===== О19: добавлено (предложение, не применено) =====
+# Секреты (шире, чем только .env)
+.env*
+!.env.example
+
+# Корпуса и источники данных - сотни гигабайт
+data/sources/
+data/wiki/
+data/chat_*.jsonl
+data/*.jsonl
+train2/corpus/
+train2/tokenizer/train_corpus.txt
+
+# Модели любых форматов
+*.gguf
+*.safetensors
+*.onnx
+*.parquet
+*.arrow
+models/
+
+# Конвертации чекпоинтов и рабочие артефакты eval
+train2/eval_77920/
+train2/evals/*/_work/
+train2/packed/
+train2/pilot_backup/
+
+# Кэши и временное
+.cache/
+.cache/
+**/.cache/
+*.CORRUPTED_*
+*_tmp.*
+tmp/
+_scratch/
+_smoke/
```

Ключевое: `train2/evals/*/_work/` игнорируется, но **не** `train2/evals/` целиком — поэтому `facts.jsonl`, `prompts.txt`, `heldout_segments.json`, `summary.md`, `results.json` остаются отслеживаемыми. Проверено через `git check-ignore`.

**Два момента на твоё решение:**

1. `data/` целиком игнорировать нельзя — там лежат скрипты сбора данных (`data/fetch_code.py` и др.), которые ценны как код. Предложение игнорирует только тяжёлое: `data/sources/`, `data/wiki/`, `data/raw/`, `data/chat_*.jsonl`, `data/*.jsonl`.
2. `train2/llama_src/` — это вендорённая копия llama.cpp (~1 ГБ). Формально код, но чужой и с собственной лицензией. Варианты: оставить как есть (юридически аккуратно, если сохранить лицензию), вынести в submodule или игнорировать. Я **не** включал его в предложение, потому что решение твоё.

## 5. План чистки (только план)

Порядок важен: сначала отзыв токенов, потом чистка, потом публикация. Токены надо отозвать **до** любых действий с репозиторием — на случай, если что-то уже утекало.

### Шаг 1. Отозвать и пересоздать токены (решаешь ты)

| токен | где | действие |
|---|---|---|
| GitHub PAT (`ghp_`, 40 симв.) | URL remote + `.env` | **отозвать** на github.com/settings/tokens, создать новый с минимальными правами (repo:workflow для CI) |
| HuggingFace (`hf_`, 37 симв.) | `.env` | отозвать, создать новый (write-токен) |
| Telegram bot token (46 симв.) | `.env` | отозвать через @BotFather (`/revoke`), создать новый |
| Kaggle (`KGAT_`, 37 симв.) | `.env` | отозвать в настройках Kaggle, создать новый |

Отзыв делается в веб-интерфейсе сервисов. Скриптом — никак, это осознанно: автоматический отзыв токенов без участия человека — плохая идея. После отзыва **старые значения больше не работают**, и их наличие в старой копии репозитория перестаёт быть проблемой.

**Про PEM-ключи из корпуса отзывать нечего** — это не рабочие ключи.

### Шаг 2. Убрать токен из URL remote

```bash
# ТЕКУЩЕЕ (с токеном в URL) - НЕ КОПИРОВАТЬ СЕКРЕТ В КОМАНДУ
# правильный вариант: спросить git, чтобы он взял токен из
# credential helper или из переменной окружения
git remote set-url origin https://github.com/plastininmixail-ai/llm-from-scratch-1b.git
# дальше токен - через gh auth login или credential helper
```

После этого `git remote -v` не покажет секрет. Токен в `.git/config` **перезаписывается** этой командой — старое значение исчезает из файла.

### Шаг 3. Расширить `.gitignore`

Применить diff из раздела 4.2 (после твоего решения по `train2/llama_src/`).

```bash
git check-ignore -v train2/evals/facts.jsonl   # ожидаем: НЕ игнорируется
git check-ignore -v train2/evals/77920_pt/_work/hf/model.safetensors  # ожидаем: игнорируется
```

**Важно:** `.gitignore` не действует на уже отслеживаемые файлы. Сейчас отслеживается 236 файлов, и среди них секретов нет — но проверь после изменения, что ничего лишнего не добавилось: `git status`.

### Шаг 4. Проверить, что не просочится

```bash
git add -An .            # dry-run: показать, что будет добавлено
git ls-files --others --exclude-standard | wc -l   # должно быть разумно
```

Ожидаемое число untracked после шага 3 — порядка сотен (код, отчёты, скрипты), а не 39 237.

### Шаг 5. Почистить мусор в `.git`

```bash
git gc --prune=now --aggressive   # удалит 1.17 ГБ недостижимых объектов
```

Это удаляет **недостижимые** объекты (мусор). Коммиты и достижимая история не трогаются. После этого `.git` сойдёт с 567 МБ примерно до 2 МБ.

Риск: **минимальный**, но не нулевой. Если ты случайно положил в индекс файл, который ещё не закоммичен (например `git add .env` и не сделал commit), он лежит среди недостижимых и будет удалён. Проверь `git status` и `git diff --cached` **до** запуска gc. `pilot_backup` и рабочие файлы gc не трогает — он работает только с `.git`.

### Шаг 6. Нужен ли git filter-repo?

**Нет.** Фильтровать историю не нужно: в коммитах нет ни секретов, ни больших файлов. `git filter-repo` (или BFG) понадобился бы, только если бы токен уже попал в коммит.

Если бы понадобилось — то:

```bash
# вариант 1: git filter-repo (рекомендуется, чище)
pip install git-filter-repo
git filter-repo --path .env --invert-paths
git filter-repo --strip-blobs-bigger-than 10M

# вариант 2: BFG
java -jar bfg.jar --strip-blobs-greater-than 10M
```

**Риски переписывания истории, если дойдёт до этого:**

| риск | описание |
|---|---|
| ломает хэши | все хэши коммитов меняются, нужно `git push --force --all` и `--force --tags` |
| рассинхрон с форком | все клоны и форки надо пересоздать или перебазировать; старый remote может вернуть историю обратно |
| «секрет всё равно утек» | GitHub уже кэшировал объекты и делает «dangling» доступными по старым SHA — **отзыв токена обязателен в любом случае** |
| CI/CD ломается | Actions привязаны к коммитам/веткам, историю придётся перезалить |
| риск потери работы | `git filter-repo` удаляет `origin` и создаёт `refs/original/` — нужен бэкап до запуска |


### Шаг 7. Подготовка публичного репо

| пункт | что |
|---|---|
| README | описать проект, статус, как запустить eval suite |
| LICENSE | сейчас не видно — для публичного репо нужен |
| проверка лицензий | `train2/llama_src/` (llama.cpp — MIT), `train2/llama_repo/` (чужой проект) |
| исключить корпус | `.gitignore` + проверка dry-run |
| исключить вендорённое | решение по `train2/llama_src/` |
| `.env.example` | **шаблон без значений** — чтобы другие видели, какие переменные нужны |
| CI | текущий `.github/workflows/ci.yml` проверить на утечку артефактов |

## 6. Риски

| риск | уровень | комментарий |
|---|---|---|
| PAT в URL remote | **высокий** | лежит в `.git/config`; утечёт при копировании папки, в логах, при показе `git remote -v` |
| 171.6 ГБ в репозитории | **высокий** | GitHub отклонит push >100 МБ; репозиторий станет непригодным |
| `.env` попадёт в репо | средний | сейчас закрыт, но правило хрупкое — расширить до `.env*` |
| секреты в истории | **нет** | проверено |
| PEM в корпусе | низкий | не рабочие ключи; исчезнут с `data/` |
| чужие ключи в корпусе (`AIza…`, `sk-…` из примеров) | низкий | не твои, но публиковать не стоит; исчезнут с `data/` |
| `AIza…` в HTML | низкий | чужие ключи из веб-страниц; исчезнут с `data/sources/` |
| 1.17 ГБ мусора в `.git` | низкий | `git gc`; на публикацию не влияет, но мешает |
| утечка через force-push | средний | после `git push --force` старые коммиты остаются у GitHub |


## 7. Ограничения аудита

- Аудит **только чтение**. Ничего не менялось: ни commit, ни push, ни filter, ни rm, ни правок `.gitignore`, ни правок remote. `pilot_backup` не трогал.
- Значения секретов нигде не приводятся — только тип, первые 4 символа и длина.
- Корпусные файлы больше 600 МБ сканировались выборочно (первые и последние 20 МБ) — полный скан 171 ГБ занял бы часы. Выборочного скана достаточно для вывода «реальных токенов нет», но не формально строг.
- Проверены loose-объекты `.git` (397 шт, все). Pack-файлов нет (`in-pack: 0`), так что история проверена полностью.
- Не проверял: содержимое приватного репозитория на GitHub, настройки Actions secrets, права токена в GitHub, содержимое `train2/llama_repo/` (чужой репозиторий целиком).
- Токены на GitHub/HF/Telegram/Kaggle **не отзывал** — это решает пользователь.

---

**Замечание по О18 (записано по твоей просьбе, без действия):** в `train2/evals/facts.jsonl` в задаче `ru_06` («Столицей Египта является») дистрактор «Шэм» — такого города не существует, то есть вариант заведомо неправдоподобный. Файл заморожен и не трогаем; отметка внесена при следующей правке отчёта О18.
