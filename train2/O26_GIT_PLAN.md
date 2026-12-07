# О26 — план коммитов-вех для публичного репо

Дата: 2026-12-07  
Этап A — **подготовка. Коммитов не сделано, пушей не было.**

Репозиторий: `plastininmixail-ai/llm-from-scratch-1b` (публичный)  
Правообладатель (git config user.name): `Mikhail`  
Лицензия: MIT (подтверждена пользователем, msg 745)


## 0. Что сделано на этом этапе


1. `.gitignore` расширен (см. раздел 2).
2. Созданы `LICENSE` (MIT), `.env.example` (только имена переменных), `README.md` (EN), `README_RU.md`.
3. Посчитаны вехи: список файлов, размеры, секрет-скан.
4. **Ничего не закоммичено, ничего не запушено.**


## 1. Состояние репозитория сейчас


| | |
|---|---|
| ветка | `main` |
| коммитов в HEAD | 24 (`ac0dbc0` Add Wiki XML dump parser) |
| файлов в HEAD | 236 |
| untracked всего | 849 путей |
| кандидатов после нового ignore | 1188 |
| remote | `https://github.com/plastininmixail-ai/llm-from-scratch-1b.git` (без PAT в URL) |
| `.env` | в ignore, в коммитах его нет |
| токен-скан по истории | 0 совпадений |

Важно: **в HEAD уже 24 коммита** со старой историей (Stage 0, 800k-эксперименты). Ниже — план новых вех **поверх** существующей истории, а не переписывание. Если нужно переписать историю — это отдельное решение (этап B).


## 2. Расширенный `.gitignore`


Что добавлено (сверх того, что было в О19/О20):

| блок | что закрывает |
|---|---|
| `*.bak_*`, `*.bak.*`, `*.bak`, `*.orig`, `*.rej`, `*.old`, `*~` | резервные копии (в `inference/` их было 12+ файлов `osa_bot.py.bak_*`) |
| `refs/reasoning-from-scratch/`, `train2/llama_repo/` | вложенные git-репозитории — `git add` на них ругался |
| `train2/_*.py`, `train2/f_*.py`, `train2/k_*.py`, `train2/a[0-9]_*.py` … | одноразовые диагностические скрипты |
| `train2/*_progress*.json`, `train2/o21_leak_progress*.json` | прогресс-файлы прогонов |
| `train2/*.txt`, `train2/*.log` | логи и выгрузки в `train2/` |
| `/train_rag_v*_log.txt`, `/when_eval*.txt`, `/watch_promote_v*_log.txt`, `/ab_fast*.txt`, `/_ab_*.txt`, `/_mem_block*.txt`, `/DELETED_*.txt` | A/B-логи и диагностика в корне (**435 файлов `*.txt` в корне**) |
| `/*.txt` + исключения `!README.md`, `!LICENSE` и т.д. | «грязные» тексты в корне; осмысленные документы оставлены |
| `osa_agent/data/`, `*.sqlite3` | локальная база памяти агента |
| `*.html`, `/*.xml`, `train2/*.html`, `train2/*.xml` | скачанные HTML/XML-артефакты разведки |
| `models/`, `checkpoints/`, `checkpoints_backup/`, `/results/` | веса и артефакты прогонов |
| `tokenizer/qwen/` | `tokenizer.json` 7,0 МБ — вес модели, не код |
| `kaggle/*.bak_*`, `kaggle/_probe_cpu/`, `kaggle/code_dataset/`, `kaggle/mem_probe*` | рабочие копии ноутбуков Kaggle |

Что **не** закрыто (и почему):

- `agents/`, `framework/`, `model/`, `configs/`, `docs/` — это отслеживаемый код проекта (Stage 0 pipeline), а не мусор; первую версию ignore я закрыл их, потом вернул;
- `osa_agent/tests/`, `osa_agent/*_REPORT.md` — это ценные тесты и отчёты;
- `train2/O*.md` — отчёты измерений, их и хотим в репо.


## 3. Вехи: список файлов, размер, проверки



### c0 — chore: repo hygiene — .gitignore, .env.example, LICENSE, README


**Файлов: 6** · суммарно **37,793 Б** (0.04 МБ)

- файлов >5 МБ: **0**
- секрет-скан: **0 совпадений**

<details><summary>Список файлов</summary>

- `.env.example` — 442 Б
- `.gitignore` — 3,617 Б
- `LICENSE` — 1,064 Б
- `README.md` — 13,156 Б
- `README_RU.md` — 19,426 Б
- `requirements.txt` — 88 Б

</details>


### c1 — feat(v0.1-agent): agent system — tools, WSL2+bwrap sandbox, tests


**Файлов: 69** · суммарно **920,988 Б** (0.88 МБ)

- файлов >5 МБ: **0**
- секрет-скан: **0 совпадений**

<details><summary>Список файлов</summary>

- `inference/agent_client.py` — 8,334 Б
- `inference/knowledge_base.py` — 2,919 Б
- `inference/osa_bot.py` — 279,204 Б
- `inference/rag.py` — 203,967 Б
- `osa_agent/A1_REPORT.md` — 20,612 Б
- `osa_agent/A2_A4_REPORT.md` — 18,589 Б
- `osa_agent/A5_REPORT.md` — 21,239 Б
- `osa_agent/F_REPORT.md` — 19,808 Б
- `osa_agent/__init__.py` — 7,522 Б
- `osa_agent/__main__.py` — 1,792 Б
- `osa_agent/agent/__init__.py` — 24 Б
- `osa_agent/agent/logging.py` — 3,616 Б
- `osa_agent/agent/loop.py` — 11,126 Б
- `osa_agent/agent/prompts.py` — 13,233 Б
- `osa_agent/backends/__init__.py` — 27 Б
- `osa_agent/backends/base.py` — 2,509 Б
- `osa_agent/backends/ollama.py` — 4,823 Б
- `osa_agent/backends/openai_compat.py` — 4,083 Б
- `osa_agent/config.py` — 4,163 Б
- `osa_agent/memory/__init__.py` — 25 Б
- `osa_agent/memory/store.py` — 11,251 Б
- `osa_agent/sandbox/__init__.py` — 295 Б
- `osa_agent/sandbox/_wsl/_check_detail.py` — 1,467 Б
- `osa_agent/sandbox/_wsl/_check_limits.py` — 2,080 Б
- `osa_agent/sandbox/_wsl/_check_orphans.py` — 1,694 Б
- `osa_agent/sandbox/_wsl/_diag_avail.py` — 2,613 Б
- `osa_agent/sandbox/_wsl/_diag_cgroup.py` — 3,358 Б
- `osa_agent/sandbox/_wsl/_diag_cmp.py` — 3,218 Б
- `osa_agent/sandbox/_wsl/_diag_fix.py` — 5,076 Б
- `osa_agent/sandbox/_wsl/_diag_interop.py` — 2,311 Б
- `osa_agent/sandbox/_wsl/_diag_limits.py` — 2,892 Б
- `osa_agent/sandbox/_wsl/_diag_ns.py` — 4,428 Б
- `osa_agent/sandbox/_wsl/_diag_opts.py` — 3,873 Б
- `osa_agent/sandbox/_wsl/_smoke.py` — 505 Б
- `osa_agent/sandbox/_wsl/deploy.py` — 2,768 Б
- `osa_agent/sandbox/_wsl/runner.py` — 5,522 Б
- `osa_agent/sandbox/_wsl/sandboxd.py` — 6,226 Б
- `osa_agent/sandbox/wsl_sandbox.py` — 8,075 Б
- `osa_agent/tests/_agent_sandbox_check.py` — 1,320 Б
- `osa_agent/tests/_check_deps.py` — 867 Б
- `osa_agent/tests/_diag_bing_url.py` — 2,089 Б
- `osa_agent/tests/_diag_fts.py` — 2,307 Б
- `osa_agent/tests/_diag_html_parse.py` — 3,655 Б
- `osa_agent/tests/_diag_log.py` — 1,389 Б
- `osa_agent/tests/_diag_repro.py` — 1,459 Б
- `osa_agent/tests/_diag_search.py` — 3,035 Б
- `osa_agent/tests/_diag_search2.py` — 3,000 Б
- `osa_agent/tests/_diag_searx.py` — 3,368 Б
- `osa_agent/tests/_diag_store.py` — 1,936 Б
- `osa_agent/tests/a1_results.json` — 22,829 Б
- `osa_agent/tests/a2_results.json` — 10,934 Б
- `osa_agent/tests/a5_results.json` — 3,525 Б
- `osa_agent/tests/a6_trig_results.json` — 8,086 Б
- `osa_agent/tests/f_repro.py` — 7,510 Б
- `osa_agent/tests/test_a1_sandbox.py` — 20,935 Б
- `osa_agent/tests/test_a2_tasks.py` — 9,803 Б
- `osa_agent/tests/test_a3_web.py` — 5,955 Б
- `osa_agent/tests/test_a4_memory.py` — 6,158 Б
- `osa_agent/tests/test_a5_bot.py` — 15,827 Б
- `osa_agent/tests/test_a6_trig.py` — 8,356 Б
- `osa_agent/tests/test_acceptance.py` — 9,807 Б
- `osa_agent/tests/test_f_quality.py` — 13,373 Б
- `osa_agent/tools/__init__.py` — 5,522 Б
- `osa_agent/tools/calculator.py` — 9,426 Б
- `osa_agent/tools/memory.py` — 3,887 Б
- `osa_agent/tools/registry.py` — 6,316 Б
- `osa_agent/tools/run_python_tool.py` — 7,018 Б
- `osa_agent/tools/web.py` — 14,505 Б
- `osa_agent/tools/wiki.py` — 11,524 Б

</details>


### c1b — chore(legacy): tried-and-dropped regex routing, kept as archive


**Файлов: 3** · суммарно **30,277 Б** (0.03 МБ)

- файлов >5 МБ: **0**
- секрет-скан: **0 совпадений**

<details><summary>Список файлов</summary>

- `legacy/__init__.py` — 957 Б
- `legacy/knowledge_base.py` — 2,723 Б
- `legacy/legacy_regex.py` — 26,597 Б

</details>


### c2 — feat(v0.2-train-pipeline): corpus packing, training loop, eval suite, reports


**Файлов: 55** · суммарно **2,602,950 Б** (2.48 МБ)

- файлов >5 МБ: **0**
- секрет-скан: **0 совпадений**

<details><summary>Список файлов</summary>

- `kaggle/osa_pilot.ipynb` — 35,670 Б
- `train2/O10_SCALER_REPORT.md` — 15,518 Б
- `train2/O11_REPO_ID_REPORT.md` — 18,800 Б
- `train2/O12_RANK_SYNC_REPORT.md` — 21,082 Б
- `train2/O13_UPLOAD_REPORT.md` — 16,802 Б
- `train2/O14_INTERSESSION_REPORT.md` — 26,780 Б
- `train2/O15_HF_QUOTA_REPORT.md` — 13,813 Б
- `train2/O16_CKPT2_REPORT.md` — 16,544 Б
- `train2/O17_FIRST_LOOK_REPORT.md` — 67,000 Б
- `train2/O18_EVAL_SUITE_REPORT.md` — 33,065 Б
- `train2/O19_GITHUB_AUDIT.md` — 29,908 Б
- `train2/O1_O3_REPORT.md` — 34,931 Б
- `train2/O20_GITHUB_CLEANUP.md` — 13,763 Б
- `train2/O21_MEASUREMENT_CHECK.md` — 55,430 Б
- `train2/O24_COLD_STORAGE_REPORT.md` — 17,885 Б
- `train2/O25_HELDOUT_LEAK_MARK.md` — 13,277 Б
- `train2/O26_GIT_PLAN.md` — 19,552 Б
- `train2/O4_PREP_REPORT.md` — 34,410 Б
- `train2/O5_KAGGLE_REPORT.md` — 19,209 Б
- `train2/O6_KAGGLE_RUN_REPORT.md` — 23,989 Б
- `train2/O7_AUTOSTART_REPORT.md` — 15,155 Б
- `train2/O8_OOM_REPORT.md` — 15,323 Б
- `train2/O9_PROFILE_REPORT.md` — 15,311 Б
- `train2/eval_lib.py` — 26,908 Б
- `train2/eval_suite.py` — 30,104 Б
- `train2/evals/77920/generations.txt` — 30,945 Б
- `train2/evals/77920/results.json` — 105,004 Б
- `train2/evals/77920/summary.md` — 1,757 Б
- `train2/evals/77920_pt/generations.txt` — 30,945 Б
- `train2/evals/77920_pt/results.json` — 105,077 Б
- `train2/evals/77920_pt/summary.md` — 1,765 Б
- `train2/evals/77920_q8/generations.txt` — 29,572 Б
- `train2/evals/77920_q8/results.json` — 103,651 Б
- `train2/evals/77920_q8/summary.md` — 1,761 Б
- `train2/evals/compare_77920_to_77920_q8.md` — 3,032 Б
- `train2/evals/facts.jsonl` — 15,418 Б
- `train2/evals/facts_calibration.json` — 1,633 Б
- `train2/evals/heldout_segments.json` — 5,835 Б
- `train2/evals/prompts.txt` — 2,949 Б
- `train2/o17_ppl_exact.py` — 17,091 Б
- `train2/o17_reference.py` — 5,150 Б
- `train2/o21_leak_stream.py` — 8,326 Б
- `train2/o26_build_report.py` — 21,894 Б
- `train2/o26_inventory.py` — 2,877 Б
- `train2/o26_plan.py` — 3,614 Б
- `train2/o26_verify_commits.py` — 3,532 Б
- `train2/o3_model.py` — 9,449 Б
- `train2/o4_model.py` — 6,724 Б
- `train2/o4_pack.py` — 7,987 Б
- `train2/o4_pack_all.py` — 3,904 Б
- `train2/o4_verify_pack.py` — 5,184 Б
- `train2/tokenizer/osa-tokenizer-32k.model` — 658,197 Б
- `train2/tokenizer/osa-tokenizer-32k.vocab` — 645,044 Б
- `train2/tokenizer/tokenizer_info.json` — 244 Б
- `train2/train_pilot.py` — 134,160 Б

</details>


## 4. Секрет-скан: паттерны и метод


Проверялось **по каждому файлу каждой вехи** (то есть по тому, что попадёт в коммиты), а не по рабочей папке:

| паттерн | что ищет |
|---|---|
| `hf_[A-Za-z0-9]{20,}` | токен Hugging Face |
| `gh[pousr]_[A-Za-z0-9]{20,}` | GitHub PAT |
| `github_pat_[A-Za-z0-9_]{20,}` | GitHub fine-grained PAT |
| `KGAT_[A-Za-z0-9]{20,}` | токен Kaggle |
| `\d{9,10}:[A-Za-z0-9_-]{35}` | токен Telegram-бота |
| `AKIA[0-9A-Z]{16}` | ключ AWS |
| `sk-[A-Za-z0-9]{20,}` | ключ OpenAI-совместимый |

**Результат: 0 совпадений по всем четырём вехам.** Файлы >4 МБ пропускались (это бинарники/веса, их нет в вехах).

Отдельно: `.env` содержит только имена переменных `BOT_TOKEN`, `HF_TOKEN`, `GITHUB_TOKEN`, `KAGGLE_API_TOKEN` — значения не читались и не печатались. `.env.example` содержит те же имена с пустыми значениями.


## 5. README — источники каждой цифры


| цифра в README | значение | источник (файл) |
|---|---|---|
| PPL ru 7.7530 / en 4.4682 / edu 20.8511 | базовые числа eval suite | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |
| loss 2.04808 / 1.49699 / 3.03741 | там же | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |
| top-1 61.3% / 69.2% / 41.7% | там же | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |
| 32 768 токенов / 128 отрезков на бакет | там же | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |
| утечка en 5,4% (111/2057), макс 1766 токенов | измерение | `train2/O21_MEASUREMENT_CHECK.md`, `train2/O25_HELDOUT_LEAK_MARK.md` |
| факт-тест 43,9% (29/66) | наш чекпоинт | `train2/O18_EVAL_SUITE_REPORT.md` §4 |
| контроль Qwen 80,3% (53/66), среднее 75,8% | калибровка | `train2/O18_EVAL_SUITE_REPORT.md` §4 |
| детерминизм: 5 загрузок → 43,9%, разброс 0,0 п.п. | проверка | `train2/O18_EVAL_SUITE_REPORT.md` §4 |
| GGUF f16 291,82 MiB / 199,42 т/с; q8_0 155,07 MiB / 373,88 т/с | бенчмарк | `train2/O17_FIRST_LOOK_REPORT.md` (таблица бенча) |
| 36/36 генераций побайтово, PPL до 6 знаков | сверка .pt ↔ GGUF | `train2/O17_FIRST_LOOK_REPORT.md`, `train2/O18_EVAL_SUITE_REPORT.md` |
| параметры 152 980 224, 12 слоёв / 768, 12/4 GQA, vocab 32 000, ctx 2048 | конфиг модели | `train2/O17_FIRST_LOOK_REPORT.md` (шапка), `train2/O13_UPLOAD_REPORT.md` |
| корпус 2,96 млрд: ru 901 585 588 / en 1 652 098 686 / edu 405 718 330 / code 3 938 865 | manifest | `train2/packed/meta.json` |
| held-out: ru 3 492 / en 2 057 / edu 28 док. | manifest | `train2/packed/meta.json` |
| 91 000 шагов, 32 768 ток/шаг (bs8×seq512×accum4×2) | конфиг прогона | `kaggle/osa_pilot.ipynb` (BATCH/SEQ/ACCUM), `train2/train_pilot.py` |
| ≈15 900 т/с суммарно (7 950 на ранг), MFU 11,2% | **измерение из лога** | `train2/O12_RANK_SYNC_REPORT.md` §(пример лога) |
| шаг 77 920 из 91 000 | последний чекпоинт | `train2/O16_CKPT2_REPORT.md` |
| bug autocast (`device == "cuda"`) | профилирование + разбор | `train2/O9_PROFILE_REPORT.md` (3,19 TFLOP/s = 39% от fp32-пика T4; после правки 3 477 → 7 863 т/с на ранг). О10 — другой баг (GradScaler device) |
| bug DDP (2 GPU = 2 модели), 63,81 vs 64,27 / 56,49 vs 56,49 | замер | `train2/O11_REPO_ID_REPORT.md` |
| bug рангов на чекпоинте (в реальном прогоне loss упал вдвое 5,2315 → 2,6597, строки `[rank 1]` пропали с шага 877) | измерение в живом логе | `train2/O12_RANK_SYNC_REPORT.md` |
| bug RoPE (10/24 пустых генераций, top-1 100%, |Δ logp| 0,002) | измерение | `train2/O17_FIRST_LOOK_REPORT.md` |
| лимиты агента: 8 шагов, 3 одинаковых, 120 с, 8 КБ | конфиг | `osa_agent/config.py` |
| Qwen 8B / `qwen3-nothink`, think=False: ответ бота 21,62 с → 2,9–3,9 с | **измерение** (think_len 615–1759 с system prompt, 0 без) | `osa_agent/F_REPORT.md` §7 (в `bot_log.txt` до перезапуска 21,62 с, после 2,9–3,9 с) |
| bwrap --unshare-all --die-with-parent | песочница | `osa_agent/sandbox/_wsl/*.py` |
| legacy: 56 шаблонов HARDCODED, 23 SMALLTALK | перенос | `osa_agent/A5_REPORT.md` |
| следующая модель по плану — 500M параметров (~10 млрд токенов) | план | `C:\claude-workspace\osa\PLAN_TRAINING_v1.md`, раздел О5 |
| факт-тест: 66 задач мало, ru-разница со шансом незначима (p ≈ 0,10), расширение до 400–600 | внешнее ревью + план | `train2/O18_EVAL_SUITE_REPORT.md` §7 (доверительный интервал ±11 п.п.) |
| max_position_embeddings 2 048, обучение seq 512 | конфиг | `train2/O17_FIRST_LOOK_REPORT.md` (шапка), `kaggle/osa_pilot.ipynb` (SEQ) |
| сэмплирование окон с возвращением, `step_rng(seed, step, rank)` | код | `train2/train_pilot.py` |
| чекпоинт не публикуется (веса в приватном HF) | факт | `train2/O13_UPLOAD_REPORT.md`, `train2/O16_CKPT2_REPORT.md` |
| dead regex-код в `inference/osa_bot.py` (5 265 строк, 413 `re.*`), в путь ответа не входит | аудит | `osa_agent/A5_REPORT.md` |


## 6. Расхождения со спецификацией — РЕШЕНЫ Филом (07.12.2026)


**(а) «inference/osa_bot.py как тонкий клиент»** — Фил выбрал вариант 1: **оставить**, но сноска обязательна. Сноска добавлена в `README.md` и `README_RU.md` в блоке про агента: файл содержит мёртвый regex-код старой версии, в путь ответа он не входит, вычистка запланирована.

**(б) Скорость ~16k tok/s** — подтверждено: измеренное **15 900** (сумма по рангам) верно, в README так и стоит, со ссылкой на `train2/O12_RANK_SYNC_REPORT.md`. Проекция 42 300 из О6 в README не используется.

**(в) code отдельной строкой** — подтверждено, так и сделано (code 3 938 865 токенов, 0,13%, сумма 2 963 341 469).

Дополнительно (ошибки по фактам, найденные Филом и исправленные в README + RU):

| № | было | стало |
|---|---|---|
| 1 | «Only 44% of the run is done» | **85,6%** (77 920 / 91 000) |
| 2 | «1B target», «Scale the pilot toward 1B» | **500M параметров** (~10 млрд токенов); имя репо `-1b` пояснено одной фразой как историческое |
| 3 | «Deduplication before the 500M-token stage» | **500M-параметровой** модели, не токенов |
| 4 | «one epoch over the corpus» | токенный бюджет ≈ эпоха; данные сэмплируются **окнами с возвращением** (`step_rng(seed, step, rank)`) |
| 5 | «context 2,048» | max_position_embeddings **2 048**, обучение на seq **512** |
| 6 | «The released checkpoint» | «the current checkpoint (**weights not published** — private HF repo)» |
| 7 | think=False «0,3 с → 13 с» (источник `config.py` — не замер) | **измерено**: ответ бота **21,62 с → 2,9–3,9 с** (`osa_agent/F_REPORT.md`) |
| 8 | ранги: «one rank printed 0 steps» (синтетика) | реальный прогон: loss упал вдвое **5,2315 → 2,6597** после первого чекпоинта, строки `[rank 1]` пропали с шага 877 |
| 9 | факт-тест без оговорки | добавлена: **66 вопросов мало**, для ru разница со шансом **не значима (p ≈ 0,10)**, расширение до **400–600** + непрерывная метрика |
| 10 | «no canned regex answers in the request path» | оставлено, добавлена сноска из п.(а) |
| 11 | баг autocast: источник `O10_SCALER_REPORT.md` | **О9** (`O9_PROFILE_REPORT.md`) — это баг autocast; О10 — другой баг (GradScaler `device=`) |

Все 11 правок внесены **одинаково** в `README.md` и `README_RU.md`.

Дополнительно: «eval suite» в ТЗ назван отчётом, а я трактую его как **постоянный инструмент** (`train2/eval_suite.py` + замороженные фикстуры) — именно так он и работает, по О18.


## 7. Чего этап A не делает


- не коммитит;
- не пушит;
- не тегирует;
- не меняет историю существующих 24 коммитов;
- не удаляет ни одного рабочего файла (`.gitignore` только исключает из индекса — файлы на диске целы);
- не трогает `train2/pilot_backup`, `D:\`, токены.

Этап B (коммиты / пуш / теги) — отдельным сообщением, после твоей проверки.


## 8. Новые файлы этого этапа


| файл | что |
|---|---|
| `LICENSE` | MIT, правообладатель — `Mikhail` (по `git config user.name`) |
| `.env.example` | 4 имени переменных, значения пустые |
| `README.md` | EN, основной |
| `README_RU.md` | RU |
| `.gitignore` | расширен (раздел 2) |
| `train2/o26_inventory.py` | инвентаризация кандидатов + секрет-скан |
| `train2/o26_plan.py` | разбивка кандидатов по вехам |
| `train2/o26_build_report.py` | генератор этого отчёта |
| `train2/o26_verify_commits.py` | проверка будущих коммитов (для этапа B) |
| `train2/O26_GIT_PLAN.md` | этот отчёт |

