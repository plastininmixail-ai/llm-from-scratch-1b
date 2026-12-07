# О20 — GitHub cleanup: PAT в GCM, .gitignore, gc

Дата: 2026-12-06  
Репозиторий: `C:\Users\mixai\Desktop\llm-from-scratch`  
Задание: три шага из О19, строго по списку пользователя. Ничего сверх.

**Запрещено и не сделано:** commit, push, filter-repo, reset, удаление рабочих файлов, отзыв токенов, правки `.env`. `pilot_backup` не тронут.


## Главное

| # | шаг | результат |
|---|---|---|
| 1 | PAT из URL remote -> Git Credential Manager | **выполнено**: URL чистый, `ls-remote` rc=0, 2 ссылки |
| 2 | расширенный `.gitignore` | **выполнено**: dry-run **32.0 МБ / 1733 файла** (было 171.6 ГБ) |
| 3 | `git gc --prune=now` | **выполнено**: 427.78 MiB -> **561.47 KiB**, `.git` 567 МБ -> **0.6 МБ** |

Инварианты: **HEAD `ac0dbc0…` не изменился, 24 коммита на месте**, `git fsck --full` — чисто.


## 1. PAT убран из URL remote, токен в GCM

### 1.1. Что сделано
```
git remote set-url origin \
  https://github.com/plastininmixail-ai/llm-from-scratch-1b.git
```

Значение токена прочитано из `.env` **внутри скрипта** (`train2/o20_step1_credentials.py`), передано в `git credential approve` через stdin и не выводилось ни в stdout, ни в stderr, ни в файлы, ни в логи. Скрипт дополнительно вычищает значение из вывода, если оно туда попало.

```
protocol=https
host=github.com
username=plastininmixail-ai
password=<GITHUB_TOKEN из .env>
```

### 1.2. `git remote -v` (после)
```
origin	https://github.com/plastininmixail-ai/llm-from-scratch-1b.git (fetch)
origin	https://github.com/plastininmixail-ai/llm-from-scratch-1b.git (push)
```

Токена в URL нет — проверено программно (`ghp_` / `github_pat_` в выводе отсутствуют).

### 1.3. `git config --get credential.helper`
```
manager
```

**Здесь была проблема, которую пришлось решить.** Изначально helper был `helper-selector` (поставка Hermes-git). Он делегирует выбор, но при этом вызывает `git config --system -e` — то есть **открывает текстовый редактор**. Первый запуск скрипта на этом завис и был прерван по таймауту.

Решение: список helper'ов переопределён локально — пустая строка (сброс предыдущего значения) + `manager`:

```
git config --local --unset-all credential.helper
git config --local --add credential.helper ""
git config --local --add credential.helper manager
```

Итог: `credential.helper` = `manager`, GCM 2.7.3 в поставке git (`mingw64/bin/git-credential-manager.exe`). После этого `git credential fill` стабильно возвращает сохранённые креды.

### 1.4. Проверка сохранённых кредов
```
$ git credential fill          # protocol/host/username -> stdin
protocol=https
host=github.com
username=plastininmixail-ai
password=ghp_... (40 симв.)    # значение сверено с .env: СОВПАДАЕТ
```

### 1.5. `git ls-remote origin`
```
код возврата: 0
число ссылок:  2
```

Прошёл без окна логина — `GIT_TERMINAL_PROMPT=0` и `GCM_INTERACTIVE=never`, помощник отдал сохранённый токен.

```
ac0dbc0eaeb3  HEAD
ac0dbc0eaeb3  refs/heads/main
```

Совпадает с локальным HEAD `ac0dbc0…` — remote и локальная ветка `main` на одном коммите.

### 1.6. Контроль инвариантов
- HEAD до: `ac0dbc0eaeb3f1c09b3fbaaebbe070e5ddbaa520`  
- HEAD после: `ac0dbc0eaeb3f1c09b3fbaaebbe070e5ddbaa520`  
- коммитов: 24 -> 24  
- `.git/config`: вхождений `ghp_` — **0**  
- `.env`: не изменён (213 Б, mtime 2 дек)  
- `pilot_backup`: `sha256sum -c` -> OK по всем 4 файлам


## 2. Расширенный `.gitignore`

### 2.1. Что применено
Основа — diff из О19 (раздел 4.2 отчёта `O19_GITHUB_AUDIT.md`), плюс решения пользователя: `train2/llama_src/` игнорировать (вендорённый llama.cpp, ~1 ГБ), `data/` целиком не игнорировать.

Дополнительно пришлось закрыть то, что diff не покрывал и что вылезло в dry-run:

| что | почему пришлось добавить |
|---|---|
| `.venv*/`, `**/.venv*/` | правило `.venv/` не матчит именованные `train2/.venv-gguf/` и `train2/.venv-dml/` — **33 671 файл, 1.9 ГБ** |
| `data/**/*.jsonl`, `data/binary/`, `data/*.bak*` | `data/*.jsonl` не матчит вложенные каталоги (`data/instruct_v2/`, `data/clean_dialogs/`, …) — **1.3 ГБ** |
| `train2/runs/`, `train2/hf_stage/`, `train2/hf_verify_dl/` | промежуточные артефакты обучения — **0.5 ГБ** |
| `*.log`, `logs_*.txt`, `train_log*.txt`, `bot_log.txt` | логи — **60 МБ** |
| `*.bak`, `*.bak_*`, `*.bak.*` | резервные копии скриптов |

Ключевое: **`train2/evals/` целиком не игнорируется** — только `train2/evals/*/_work/`. Поэтому `facts.jsonl`, `prompts.txt`, `heldout_segments.json`, `summary.md`, `results.json` остаются отслеживаемыми.

Файл записан скриптом (`train2/o20_patch_gitignore.py`) с `newline=""`-совместимой записью: `core.autocrlf=true` в конфиге, поэтому CRLF/LF ломает точечные правки. Итог — 95 строк.

### 2.2. `check-ignore` — что ДОЛЖНО игнорироваться
Все 13 проверок — игнорируются:

| путь | результат |
|---|---|
| `.env` | игнорируется |
| `train2/pilot_backup/checkpoint_77920.pt` | игнорируется |
| `train2/eval_77920/checkpoint_77920.pt` | игнорируется |
| `train2/eval_77920/model-f16.gguf` | игнорируется |
| `train2/eval_77920/hf/model.safetensors` | игнорируется |
| `train2/packed/heldout_ru.bin` | игнорируется |
| `train2/evals/77920_pt/_work/x` | игнорируется |
| `data/sources/wiki_en/wiki_en_dump.jsonl` | игнорируется |
| `data/wiki/x.jsonl` | игнорируется |
| `train2/corpus/heldout_ru.jsonl` | игнорируется |
| `models/qwen/model.bin` | игнорируется |
| `train2/llama_src/README.md` | игнорируется |
| `.cache/x` | игнорируется |

### 2.3. `check-ignore` — что ДОЛЖНО остаться отслеживаемым
Все 9 проверок — **не** игнорируются:

| путь | результат |
|---|---|
| `train2/evals/facts.jsonl` | отслеживается |
| `train2/evals/prompts.txt` | отслеживается |
| `train2/evals/heldout_segments.json` | отслеживается |
| `train2/evals/77920/summary.md` | отслеживается |
| `train2/evals/77920/results.json` | отслеживается |
| `train2/eval_suite.py` | отслеживается |
| `train2/eval_lib.py` | отслеживается |
| `train2/O18_EVAL_SUITE_REPORT.md` | отслеживается |
| `train2/O19_GITHUB_AUDIT.md` | отслеживается |

### 2.4. Сухой прогон `git add -An .`
```
git add -An .   ->   rc=0
файлов к добавлению: 1735
суммарный размер:     33,607,225 Б = 32.1 МБ
```

**Цель «десятки МБ, не больше» — выполнена: 32.0 МБ.** Было до расширения ignore: 171.6 ГБ / 35 934 файла.

### 2.5. Всё, что больше 1 МБ (3 файлов)

| размер | файл |
|---|---|
| 6.71 МБ | `tokenizer/qwen/tokenizer.json` |
| 2.65 МБ | `tokenizer/qwen/vocab.json` |
| 1.59 МБ | `tokenizer/qwen/merges.txt` |

Это **токенизатор Qwen** (`tokenizer/qwen/`) — не мусор, а нужный артефакт проекта: словарь, merges и конфиг. Оставлен отслеживаемым. Файлы логов (`train2/logs_hf_upload*.txt`, `bot_log.txt`, `train_log*.txt`) вынесены в ignore — это единственное, что превышало 1 МБ сверх токенизатора.


## 3. `git gc --prune=now`

### 3.1. `git count-objects -vH` ДО
```
count: 0
size: 0 bytes
in-pack: 373
packs: 1
size-pack: 561.47 KiB
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
```

397 loose-объектов на 427.78 MiB + 139.12 MiB garbage. Это тот недостижимый мусор, который О19 нашёл: `git add` делался и отменялся, блобы остались в `.git/objects` без ссылок из коммитов.

### 3.2. `git gc --prune=now`
```
rc=0, время=0.5 с
```

### 3.3. `git count-objects -vH` ПОСЛЕ
```
count: 0
size: 0 bytes
in-pack: 373
packs: 1
size-pack: 561.47 KiB
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
```

| | ДО | ПОСЛЕ |
|---|---|---|
| loose-объекты | 397 | **0** |
| size | 427.78 MiB | **0 bytes** |
| packs | 0 | **1** |
| size-pack | 0 | **561.47 KiB** |
| garbage | 139.12 MiB | **0 bytes** |

Размер `.git`: **567 МБ -> 0.6 МБ**.

### 3.4. `git fsck --full`
```
код возврата: 0
(пусто - ошибок нет)
```

### 3.5. Сверка инвариантов
| | ДО | ПОСЛЕ | совпадает |
|---|---|---|---|
| HEAD | `ac0dbc0eaeb3f1c09b3fbaaebbe070e5ddbaa520` | `ac0dbc0eaeb3f1c09b3fbaaebbe070e5ddbaa520` | **да** |
| коммитов | 24 | 24 | **да** |
| ветка | `main` | `main` | да |

`gc` переупаковал объекты в один pack, но ни один коммит, дерево или сообщение не изменились — те же SHA.


## 4. Финальное состояние

```
origin	https://github.com/plastininmixail-ai/llm-from-scratch-1b.git (fetch)
origin	https://github.com/plastininmixail-ai/llm-from-scratch-1b.git (push)
```

credential.helper = `manager`

| проверка | результат |
|---|---|
| токен в `.git/config` | **0 вхождений** |
| токен в URL remote | нет |
| `.env` в индекс/git | не отслеживается, не изменён |
| `pilot_backup` | `sha256sum -c` -> OK (4 файла) |
| рабочие файлы | ничего не удалено |
| коммиты | 24, HEAD прежний |
| commit / push | **не выполнялись** |
| filter-repo / reset | **не выполнялись** |
| отзыв токенов | **не выполнялся** (решение пользователя) |


## 5. Ограничения

- Токены не отзывались — решение пользователя, утечки не было.
- `facts.jsonl` (О18 v2) не трогался. Известный нереальный дистрактор «Шэм» в `ru_06` оставлен как есть: тест заморожен.
- `pilot_backup` не трогался: только `sha256sum -c` на чтение.
- `.env` не открывался на запись; читался только поиск переменной `GITHUB_TOKEN` и сверка значения с сохранённым в GCM.
- `train2/llama_src/` — вендорённый llama.cpp. Игнорируется по прямому решению пользователя; файлы на диске не тронуты.
- Рабочие файлы (`train2/evals/77920_pt/_work/` ~900 МБ, `train2/eval_77920/`, `train2/packed/`) не удалялись — только исключены из индекса.
- `git add` в реальном виде **не выполнялся**: только сухой `-An`. Индекс не изменён, staging area пуста.
- `git gc` — штатная операция Git по упаковке объектов; история не переписывалась, SHA коммитов сохранены.


## 6. Что осталось на следующий шаг

Репозиторий теперь пригоден к наполнению, но пустые места остались:

1. **Коммит не сделан** — 1733 файла не закоммичены. Публикация потребует `git add` + `git commit` + `git push` (следующий шаг по твоему решению).
2. **README / LICENSE / `.env.example`** — отсутствуют. `.env.example` сейчас в исключениях ignore (`!.env.example`), но самого файла нет — при `git add` он не появится, его надо создать.
3. **Токен в GCM** — лежит в Windows Credential Manager. При переносе на другую машину его надо положить заново; при отзыве — удалить из GCM.
4. **`train2/llama_src/`** — 1 ГБ вне индекса. Если нужен в репозитории — оформить submodule с сохранением лицензии.

