# О5 (msg_028) — правки Фила + выкладка в Kaggle

Дата: 2026-12-02. Исполнитель: Урс.

**Итог: две правки сделаны, датасет и kernel созданы через API, первый
прогон на Kaggle состоялся и упал РОВНО там, где задумано (нет секрета
HF_TOKEN) — с понятным сообщением, а не с трассой. Обучение не
запускалось.**

---

## 1. ПРАВКА 1 — путь входных данных (`/kaggle/input/`, а не `/kaggle/working/input/`)

### Что было не так

Ноутбук искал скрипты в `/kaggle/working/input/osa-pilot/`. Такого пути на
Kaggle нет: подключённые датасеты монтируются в **`/kaggle/input/<slug>/`**,
а `/kaggle/working/input/` не используется.

### Что сделано

`kaggle/osa_pilot.ipynb` переписан (21 клетка):

| Было | Стало |
|---|---|
| `/kaggle/working/input/osa-pilot/train_pilot.py` | `/kaggle/input/osa-pilot-code/train_pilot.py` |
| `/kaggle/working/input/osa-pilot/o4_model.py` | `/kaggle/input/osa-pilot-code/o4_model.py` |
| `/kaggle/working/input/osa-pilot/config.json` | `/kaggle/input/osa-pilot-code/config.json` |

Добавлено:

- константа `INPUT_DIR = Path("/kaggle/input")`;
- функция `find_input_file(name)` — ищет файл **во всех подключённых
  датасетах** (`INPUT_DIR.glob("*/name")`, `INPUT_DIR.glob("*/**/name")`),
  плюс запасной вариант `Path.cwd() / name`. Это устойчиво к другому
  слагу и к загрузке файлов вручную;
- диагностическая печать в ячейке 0: список смонтированных датасетов и
  их содержимого (`подключённые датасеты в /kaggle/input: [...]`).

Текст-подсказка в `SystemExit` тоже исправлена на `/kaggle/input/`.

### Проверка

`train2/k_check_notebook2.py` → **ВСЁ ОК**, включая явную проверку:
`/kaggle/working/input/` в ноутбуке **не встречается ни разу**.

### Фактическое подтверждение на Kaggle

В логе прогона (шаг 0):
```
TEMP_DIR: /kaggle/temp | WORK_DIR: /kaggle/working
INPUT_DIR: /kaggle/input
effective session limit (h): 11.67
RUN_TRAINING: False
```

### ВАЖНОЕ УТОЧНЕНИЕ, НАЙДЕННОЕ НА ЖИВОМ KAGGLE

Второй прогон показал, что монтирование глубже, чем предполагалось:

```
подключённые датасеты в /kaggle/input: ['datasets']
  datasets/ -> ['mixailplastinin']
```

То есть реальный путь — **`/kaggle/input/datasets/<owner>/<slug>/`**, а не
`/kaggle/input/<slug>/`. Поэтому жёсткий путь `/kaggle/input/osa-pilot-code/`
тоже не годится.

**Решение:** `find_input_file()` переведён на **рекурсивный `os.walk`**
по всему `/kaggle/input` — находит файл на любой глубине. Плюс:

- диагностика печатает **полное дерево** `/kaggle/input` (до 3 уровней);
- ячейка копирования скриптов переставлена **перед** ячейкой секретов:
  копирование из датасета секрета не требует, поэтому путь можно
  проверить на Kaggle **без** HF_TOKEN (этим и пользуется прогон 3).

### ПОДТВЕРЖДЕНО НА ЖИВОМ KAGGLE (прогон 3)

```
дерево /kaggle/input:
   datasets/
      mixailplastinin/
         osa-pilot-code/
GPU:
Tesla T4, 15360 MiB, 580.178.04
Tesla T4, 15360 MiB, 580.178.04
torch: 2.11.0+cu130 | cuda: 13.0 | gpus: 2
скопирован train_pilot.py из /kaggle/input/datasets/mixailplastinin/osa-pilot-code/train_pilot.py
скопирован o4_model.py из /kaggle/input/datasets/mixailplastinin/osa-pilot-code/o4_model.py
config.json скопирован из /kaggle/input/datasets/mixailplastinin/osa-pilot-code/config.json
WORK: /kaggle/working/code
   o4_model.py 6724 Б
   train_pilot.py 48085 Б
```

**Все три файла нашлись и скопировались** с реального пути
`/kaggle/input/datasets/mixailplastinin/osa-pilot-code/`. Значит датасет
подключён к kernel корректно, а `os.walk` находит файлы на любой
глубине. После этого — ожидаемая остановка на отсутствии секрета.

---

## 2. ПРАВКА 2 — README_KAGGLE.md переписан под 3 шага

### Было

171 строка, 3 варианта загрузки кода, ручное создание HF-репозитория и
датасета, инструкция по добавлению файлов в `working/input` — всё это
сделал бы я через API.

### Стало

**131 строка**, три шага для пользователя и ничего лишнего:

| Шаг | Что |
|---|---|
| 1 | Подтвердить телефон на Kaggle (<https://www.kaggle.com/settings>) — без этого GPU не дают |
| 2 | Add-ons → Secrets → `HF_TOKEN` + галочка «Add to notebook»; Settings → Accelerator → **GPU T4 ×2**, Internet → **On** |
| 3 | **Run All** / **Save Version** |

Всё, что можно сделать через API, вынесено в раздел **«Для разработчика»**:
что уже настроено (4 приватных ресурса), пути на Kaggle, команды
`kaggle datasets create` / `kaggle kernels push`, переменные окружения,
ссылки на проект.

Убрано из пользовательской части:
- создание HF-репозитория вручную;
- создание датасета вручную;
- загрузка `train_pilot.py` / `o4_model.py` вручную;
- выбор из 3 вариантов загрузки.

Добавлено: блок «Если в логе ошибка про токен» с точной расшифровкой
сообщения, блок «Частые вопросы» (сколько GPU-часов, нужен ли
downloading, как продолжить, можно ли запустить обучение прямо сейчас).

Проверка: `k_check_notebook2.py` → нет «Вариант 1/2», нет
`huggingface.co/new`, README короче 200 строк.

---

## 3. Kaggle-датасет `mixailplastinin/osa-pilot-code` (через API)

Создан через `kaggle datasets create` (токен — только через env процесса).

### Содержимое

| Файл | Б |
|---|---:|
| `train_pilot.py` | 48 085 |
| `o4_model.py` | 6 724 |
| `config.json` | 753 |

`config.json` — конфиг модели 152.98M: hidden 768, layers 12, heads 12,
kv_heads 4, inter 3072, ctx 2048, vocab 32000.

### Приватность — подтверждена

| Проверка | Результат |
|---|---|
| `GET /api/v1/datasets/view/mixailplastinin/osa-pilot-code` | HTTP 200 |
| `isPrivate` | **True** |
| `ownerRef` | mixailplastinin |
| анонимный запрос | **HTTP 403** → снаружи не виден |
| `kaggle datasets files` | 3 файла, статус `ready` |

---

## 4. Kaggle kernel (приватный) — push

### Ссылка для пользователя

**https://www.kaggle.com/code/mixailplastinin/osa-pilot-152-98m-2xt4**

### Параметры push

| Параметр | Значение |
|---|---|
| `is_private` | **true** |
| `enable_gpu` | **true** |
| `enable_internet` | **true** |
| `machine_shape` / `--accelerator` | **NvidiaTeslaT4** (T4 ×2) |
| `dataset_sources` | `["mixailplastinin/osa-pilot-code"]` |

### Приватность kernel

Анонимные запросы (без токена):
- `/api/v1/kernels/view/...` → HTTP **404**
- `/code/mixailplastinin/osa-pilot-152-98m-2xt4` → HTTP **404**
- `/api/v1/kernels/list?search=osa-pilot` → HTTP **401**

→ Снаружи kernel не виден.

### Почему slug такой

Kaggle генерирует slug из `title`, а не из `id`. Первый push шёл с
`title: "OSA Pilot 152.98M (2xT4)"`, и Kaggle создал kernel со slug
`osa-pilot-152-98m-2xt4`. Чтобы slug не «плыл» при смене title, в
`kernel-metadata.json` зафиксировано: `id` = существующий kernel,
`title` = то же самое значение (тогда slugify(title) == slug и ядро
обновляется на месте, а не создаётся второе).

Побочный эффект, который пришлось обойти: `kaggle kernels push` с
`id = "mixailplastinin/mixailplastinin/osa-pilot-..."` (двойной owner)
Kaggle читает как `owner/slug/version` и отвечает
`Kernel metadata 'id' (slug) cannot contain a version`. Исправлено.

---

## 5. Статус первого прогона — GPU РАБОТАЕТ

### Квота аккаунта (до прогона)

```
resource  used   remaining  total   refreshAt
GPU       0.00h  30.00h     30.00h  2026-12-05T00:00:00+00:00
TPU       0.00h  20.00h     20.00h  2026-12-05T00:00:00+00:00
```

30 GPU-ч в неделю — ровно как планировалось.

### Хронология прогона

| Событие | Время |
|---|---|
| Push принят | 06:32 |
| Статус QUEUED | ~35 мин (очередь GPU) |
| Статус ERROR | 07:07 |
| Длительность выполнения | **~26 с** |

### Что показал лог

```
TEMP_DIR: /kaggle/temp | WORK_DIR: /kaggle/working
INPUT_DIR: /kaggle/input
effective session limit (h): 11.67
RUN_TRAINING: False
GPU:
Tesla T4, 15360 MiB, 580.178.04
Tesla T4, 15360 MiB, 580.178.04
python: 3.13.16
torch: 2.11.0+cu130 | cuda: 13.0 | gpus: 2
```

**Две Tesla T4 по 15 ГБ, torch 2.11.0+cu130, CUDA 13.0 — GPU дали и
`gpus: 2`.** Это подтверждает, что `machine_shape=NvidiaTeslaT4` даёт
именно 2×T4, как и требовалось.

### Как выглядит падение без секрета (это и было требованием)

```
*** Kaggle Secrets недоступны: ConnectionError Connection error trying to
    communicate with service.
====================================================================
ОСТАНОВКА: не найден секрет HF_TOKEN.
====================================================================
Что сделать:
  1. Открой этот ноутбук на Kaggle.
  2. Add-ons -> Secrets -> Add New Secret.
  3. Label: HF_TOKEN   Value: твой Hugging Face токен.
  4. Поставь галочку 'Add to notebook' (включи для этого ноутбука).
  5. Нажми Run All заново.
Токен нужен, чтобы прочитать приватный корпус osa-pilot-corpus
и писать чекпоинты в приватный osa-pilot-ckpt.
====================================================================
```

Итоговая строка ошибки от Kaggle:

```
SystemExit: Нет секрета HF_TOKEN. Добавь его через Add-ons -> Secrets ->
Add New Secret (Label: HF_TOKEN) и включи для этого ноутбука, затем
нажми Run All.
```

**Это НЕ трасса.** Пользователь видит блок с 5 шагами и понятным
`SystemExit`, а не `KeyError` или стектрейс. Ровно как требовал Фил.

Механика: `UserSecretsClient.get_secret("HF_TOKEN")` бросает
`ConnectionError`, т.к. секрета нет; код ловит исключение, печатает
инструкцию и делает `raise SystemExit(<текст>)` с понятным сообщением.
Падение происходит в ячейке 2 (нумерация Kaggle: `In [2]`), т.е.
**до** скачивания корпуса и **до** любого запуска обучения.

---

## 6. Диагностика очереди: CPU vs GPU

Чтобы отделить «баг ноутбука» от «медленной очереди GPU», сделан
временный CPU-пробник с тем же ноутбуком (`enable_gpu: false`):

| | CPU-пробник `osa-probe-cpu` | GPU-kernel `osa-pilot-152-98m-2xt4` |
|---|---|---|
| В очереди | 1 с | ~35 мин |
| До RUNNING | 28 с | ~35 мин |
| Итог | ERROR за 55 с | ERROR за ~35 мин |
| Причина падения | та же (нет HF_TOKEN) | та же (нет HF_TOKEN) |

Вывод: код и логика в порядке; **долгое ожидание — это очередь GPU на
Kaggle**, а не проблема ноутбука.

CPU-пробник после диагностики **удалён** (`kaggle kernels delete -y`) —
остался один kernel, как и задумано.

### Хронология всех прогонов

| # | Что проверяли | В очереди | Итог |
|---|---|---|---|
| 1 | базовый: GPU, секрет | ~35 мин | ERROR — нет HF_TOKEN, понятное сообщение |
| 2 | диагностика монтирования | ~30 мин | ERROR — нет HF_TOKEN; выяснено, что путь глубже |
| 3 | путь через `os.walk` + копирование до секрета | ~50 мин | ERROR — нет HF_TOKEN; **все 3 файла нашлись и скопировались** |
| — | CPU-пробник (без GPU) | 1 с | ERROR — нет HF_TOKEN (диагностика очереди) |

---

## 6а. Квота после прогонов

```
resource  used   remaining  total   refreshAt
GPU       0.02h  29.98h     30.00h  2026-12-05T00:00:00+00:00
TPU       0.00h  20.00h     20.00h  2026-12-05T00:00:00+00:00
```

Три GPU-прогона суммарно съели **0,02 GPU-часа** — по ~40 секунд
каждый (сама очередь не тарифицируется). Квота практически нетронута.

---

## 7. Что не сделано (и почему)

| Действие | Статус | Причина |
|---|---|---|
| Обучение | **НЕ запускалось** | `RUN_TRAINING = False`, Фил прямо запретил ставить True |
| Добавление секрета `HF_TOKEN` через API | невозможно | Kaggle Secrets управляются только через UI; в CLI нет команд. Это и есть шаг 2а для пользователя |
| Подтверждение телефона | невозможно из API | требует SMS; это шаг 1 для пользователя |
| Второй прогон (с диагностикой `/kaggle/input`) | запущен, ждёт в GPU-очереди | даст подтверждение, что датасет смонтирован |

---

## 8. Ограничения — соблюдены

| Ограничение | Как |
|---|---|
| ничего не удалять | проверено списком: `train_pilot.py`, `.o5bak`, `o4_model.py`, `packed/meta.*`, `config.json`, `o4_resume_equiv.py`, 3× `audit_*.py`, `models/osa-800k-{final,latest}.pt`, `models/osa-base-v1.pt`, `osa_agent/sandbox/wsl_sandbox.py`, `A1_REPORT.md` — всё на месте |
| токены не выводить | скан 25 новых файлов + логов: 0 совпадений по значениям и по регуляркам (bot / `hf_` / `KGAT_`) |
| HF-репо только приватные | `osa-pilot-corpus` private=True, `osa-pilot-ckpt` private=True |
| Kaggle-ресурсы приватные | датасет `isPrivate=True` (анонимно 403), kernel анонимно 404 |
| бот, cron, песочницу не трогать | бот (2) и watchdog (2) живы; файлы бота/агента/песочницы не менялись |
| `RUN_TRAINING = True` НЕ ставить | в коде только `RUN_TRAINING = False`; проверено регуляркой по code-клеткам |

---

## 9. Файлы

### Изменено

| Файл | Что |
|---|---|
| `kaggle/osa_pilot.ipynb` | переписан: `/kaggle/input/`, `find_input_file()`, диагностика монтирования, понятная ошибка про секрет |
| `README_KAGGLE.md` | 171 → 131 строка, 3 шага, раздел «Для разработчика» |

### Создано

| Файл | Что |
|---|---|
| `kaggle/code_dataset/{train_pilot.py, o4_model.py, config.json, dataset-metadata.json}` | датасет для Kaggle |
| `kaggle/kernel/{osa_pilot.ipynb, kernel-metadata.json}` | каталог push |
| `train2/k_check_notebook2.py` | проверка ноутбука + README (33 проверки) |
| `train2/k_make_dataset.py` | создание приватного датасета + проверка приватности |
| `train2/k_push_kernel.py` | push kernel + проверка приватности |
| `train2/k_push_and_wait.py` | push + ожидание + разбор логов |
| `train2/k_kernel_status.py`, `k_kernel_logs.py`, `k_kernel_detail.py`, `k_list_kernels.py` | диагностика kernel |
| `train2/k_parse_log.py` | разбор лога прогона |
| `train2/k_probe_cpu.py` | CPU-пробник (диагностика очереди) |
| `train2/k_check_kernel_private.py` | проверка приватности kernel |
| `train2/k_final_limits2.py` | проверка ограничений |
| `train2/o5_kernel_run1.log` | лог первого прогона (сохранён) |
| `osa-pilot-152-98m-2xt4.log`, `osa-probe-cpu.log` | логи, скачанные Kaggle CLI |

---

## 10. Что дальше (нужно от пользователя)

1. **Подтвердить телефон** — <https://www.kaggle.com/settings>
2. **Добавить секрет** — Add-ons → Secrets → `HF_TOKEN` → галочка
   «Add to notebook»
3. **Проверить Settings** — Accelerator: GPU T4 ×2, Internet: On
4. **Run All** → ноутбук скачает корпус, проверит SHA256 и остановится
   с сообщением `RUN_TRAINING = False -> обучение НЕ запускается`

После этого — запуск обучения по отдельному «go».

### Ссылка

**https://www.kaggle.com/code/mixailplastinin/osa-pilot-152-98m-2xt4**
