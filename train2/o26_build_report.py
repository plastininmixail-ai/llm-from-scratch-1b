"""
О26: финальный план коммитов-вех + проверки.

Для каждой вехи: явный список файлов, суммарный размер,
проверка «нет файла >5 МБ», секрет-скан.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")
REPORT = ROOT / "train2/O26_GIT_PLAN.md"

def dry_add():
    out = subprocess.run(
        ["git", "add", "-An", "."], cwd=ROOT, capture_output=True, text=True
    ).stdout
    return sorted({ln[5:].rstrip("'") for ln in out.splitlines() if ln.startswith("add '")})

CANDS = set(dry_add())

def sz(p):
    f = ROOT / p
    return f.stat().st_size if f.is_file() else 0

def under(prefix):
    pre = prefix.rstrip("/") + "/"
    return sorted(c for c in CANDS if c.startswith(pre))

# ============ определение вех ============
# явные списки - никакого "всё подряд"

def files_exact(names):
    return [n for n in names if n in CANDS]

def files_glob_dir(prefix, exts=None, skip=()):
    out = []
    for c in under(prefix):
        if exts and Path(c).suffix not in exts:
            continue
        if any(s in c for s in skip):
            continue
        out.append(c)
    return sorted(out)

# --- c0 ---
C0 = [
    ".gitignore",
    ".env.example",
    "LICENSE",
    "README.md",
    "README_RU.md",
    "requirements.txt",
]

# --- c1: агент ---
C1_DIRS = {
    "osa_agent": dict(
        exts={".py", ".md", ".json"},
        skip=("/data/logs/", "/.venv/"),
    ),
}
C1_EXACT = [
    "inference/agent_client.py",
    "inference/osa_bot.py",
    "inference/rag.py",
    "inference/knowledge_base.py",
]
C1 = files_exact(C1_EXACT)
for d, kw in C1_DIRS.items():
    C1 += files_glob_dir(d, **kw)
C1 = sorted(set(C1))

# --- c1b: legacy ---
C1B = files_glob_dir("legacy", exts={".py"})

# --- c2: train pipeline ---
C2_EXACT = [
    "train2/train_pilot.py",
    "train2/o3_model.py",
    "train2/o4_model.py",
    "train2/o4_pack.py",
    "train2/o4_pack_all.py",
    "train2/o4_verify_pack.py",
    "train2/eval_suite.py",
    "train2/eval_lib.py",
    "train2/o17_ppl_exact.py",
    "train2/o17_reference.py",
    "train2/o21_leak_stream.py",
    "train2/o26_inventory.py",
    "train2/o26_plan.py",
    "train2/o26_verify_commits.py",
    "train2/o26_build_report.py",
    "kaggle/osa_pilot.ipynb",
    "train2/tokenizer/osa-tokenizer-32k.model",
    "train2/tokenizer/osa-tokenizer-32k.vocab",
    "train2/tokenizer/tokenizer_info.json",
]
C2 = files_exact(C2_EXACT)
# отчёты О4-О25
C2 += sorted(c for c in CANDS if re.match(r"train2/O\d+.*\.md$", c))
# eval fixtures и результаты
C2 += files_glob_dir("train2/evals", exts={".json", ".jsonl", ".txt", ".md"},
                     skip=("/_work/",))
C2 = sorted(set(C2))

# ============ проверки ============
PATTERNS = {
    "HF token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub PAT": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "github_pat_": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "Kaggle token": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}\b"),
    "Telegram bot": re.compile(r"\b\d{9,10}:[A-Za-z0-9_-]{35}\b"),
    "AWS AKIA": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "sk- key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
}

def scan(files):
    hits = []
    for p in files:
        f = ROOT / p
        if not f.is_file() or f.stat().st_size > 4 * 1024 * 1024:
            continue
        try:
            txt = f.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        for i, line in enumerate(txt.splitlines(), 1):
            for name, rx in PATTERNS.items():
                if rx.search(line):
                    hits.append((p, i, name))
    return hits

MILESTONES = [
    ("c0", "chore: repo hygiene — .gitignore, .env.example, LICENSE, README",
     C0),
    ("c1", "feat(v0.1-agent): agent system — tools, WSL2+bwrap sandbox, tests",
     C1),
    ("c1b", "chore(legacy): tried-and-dropped regex routing, kept as archive",
     C1B),
    ("c2", "feat(v0.2-train-pipeline): corpus packing, training loop, eval suite, reports",
     C2),
]

L = []
def A(s=""):
    L.append(s)

def h(lvl, t):
    A()
    A("#" * lvl + " " + t)
    A()

A("# О26 — план коммитов-вех для публичного репо")
A()
A("Дата: 2026-12-07  ")
A("Этап A — **подготовка. Коммитов не сделано, пушей не было.**")
A()
A("Репозиторий: `plastininmixail-ai/llm-from-scratch-1b` (публичный)  ")
A(f"Правообладатель (git config user.name): `Mikhail`  ")
A("Лицензия: MIT (подтверждена пользователем, msg 745)")
A()

h(2, "0. Что сделано на этом этапе")
A()
A("1. `.gitignore` расширен (см. раздел 2).")
A("2. Созданы `LICENSE` (MIT), `.env.example` (только имена переменных), "
  "`README.md` (EN), `README_RU.md`.")
A("3. Посчитаны вехи: список файлов, размеры, секрет-скан.")
A("4. **Ничего не закоммичено, ничего не запушено.**")
A()

# ---------- 1 ----------
h(2, "1. Состояние репозитория сейчас")
A()
A("| | |")
A("|---|---|")
A(f"| ветка | `main` |")
A(f"| коммитов в HEAD | 24 (`ac0dbc0` Add Wiki XML dump parser) |")
A(f"| файлов в HEAD | 236 |")
A(f"| untracked всего | 849 путей |")
A(f"| кандидатов после нового ignore | {len(CANDS)} |")
A(f"| remote | `https://github.com/plastininmixail-ai/llm-from-scratch-1b.git` "
  "(без PAT в URL) |")
A("| `.env` | в ignore, в коммитах его нет |")
A("| токен-скан по истории | 0 совпадений |")
A()
A("Важно: **в HEAD уже 24 коммита** со старой историей (Stage 0, "
  "800k-эксперименты). Ниже — план новых вех **поверх** существующей "
  "истории, а не переписывание. Если нужно переписать историю — это "
  "отдельное решение (этап B).")
A()

# ---------- 2 ----------
h(2, "2. Расширенный `.gitignore`")
A()
A("Что добавлено (сверх того, что было в О19/О20):")
A()
A("| блок | что закрывает |")
A("|---|---|")
A("| `*.bak_*`, `*.bak.*`, `*.bak`, `*.orig`, `*.rej`, `*.old`, `*~` | "
  "резервные копии (в `inference/` их было 12+ файлов "
  "`osa_bot.py.bak_*`) |")
A("| `refs/reasoning-from-scratch/`, `train2/llama_repo/` | вложенные "
  "git-репозитории — `git add` на них ругался |")
A("| `train2/_*.py`, `train2/f_*.py`, `train2/k_*.py`, "
  "`train2/a[0-9]_*.py` … | одноразовые диагностические скрипты |")
A("| `train2/*_progress*.json`, `train2/o21_leak_progress*.json` | "
  "прогресс-файлы прогонов |")
A("| `train2/*.txt`, `train2/*.log` | логи и выгрузки в `train2/` |")
A("| `/train_rag_v*_log.txt`, `/when_eval*.txt`, "
  "`/watch_promote_v*_log.txt`, `/ab_fast*.txt`, `/_ab_*.txt`, "
  "`/_mem_block*.txt`, `/DELETED_*.txt` | A/B-логи и диагностика в корне "
  "(**435 файлов `*.txt` в корне**) |")
A("| `/*.txt` + исключения `!README.md`, `!LICENSE` и т.д. | «грязные» "
  "тексты в корне; осмысленные документы оставлены |")
A("| `osa_agent/data/`, `*.sqlite3` | локальная база памяти агента |")
A("| `*.html`, `/*.xml`, `train2/*.html`, `train2/*.xml` | скачанные "
  "HTML/XML-артефакты разведки |")
A("| `models/`, `checkpoints/`, `checkpoints_backup/`, `/results/` | "
  "веса и артефакты прогонов |")
A("| `tokenizer/qwen/` | `tokenizer.json` 7,0 МБ — вес модели, не код |")
A("| `kaggle/*.bak_*`, `kaggle/_probe_cpu/`, `kaggle/code_dataset/`, "
  "`kaggle/mem_probe*` | рабочие копии ноутбуков Kaggle |")
A("")
A("Что **не** закрыто (и почему):")
A("")
A("- `agents/`, `framework/`, `model/`, `configs/`, `docs/` — это "
  "отслеживаемый код проекта (Stage 0 pipeline), а не мусор; первую "
  "версию ignore я закрыл их, потом вернул;")
A("- `osa_agent/tests/`, `osa_agent/*_REPORT.md` — это ценные тесты и "
  "отчёты;")
A("- `train2/O*.md` — отчёты измерений, их и хотим в репо.")
A("")

# ---------- 3 ----------
h(2, "3. Вехи: список файлов, размер, проверки")
A()

for tag, title, files in MILESTONES:
    h(3, f"{tag} — {title}")
    A()
    total = sum(sz(f) for f in files)
    big = [(sz(f), f) for f in files if sz(f) > 5 * 1024 * 1024]
    hits = scan(files)
    A(f"**Файлов: {len(files)}** · суммарно **{total:,} Б** "
      f"({total/1024**2:.2f} МБ)")
    A()
    A(f"- файлов >5 МБ: **{len(big)}**"
      + ("" if not big else " → " + ", ".join(f"`{p}` ({s:,} Б)" for s, p in big)))
    A(f"- секрет-скан: **{len(hits)} совпадений**"
      + ("" if not hits else " → " + ", ".join(f"{n} в `{p}:{i}`" for p, i, n in hits)))
    A()
    # список файлов с размерами
    A("<details><summary>Список файлов</summary>")
    A()
    for p in sorted(files):
        A(f"- `{p}` — {sz(p):,} Б")
    A()
    A("</details>")
    A()

# ---------- 4 ----------
h(2, "4. Секрет-скан: паттерны и метод")
A()
A("Проверялось **по каждому файлу каждой вехи** (то есть по тому, что "
  "попадёт в коммиты), а не по рабочей папке:")
A()
A("| паттерн | что ищет |")
A("|---|---|")
A("| `hf_[A-Za-z0-9]{20,}` | токен Hugging Face |")
A("| `gh[pousr]_[A-Za-z0-9]{20,}` | GitHub PAT |")
A("| `github_pat_[A-Za-z0-9_]{20,}` | GitHub fine-grained PAT |")
A("| `KGAT_[A-Za-z0-9]{20,}` | токен Kaggle |")
A("| `\\d{9,10}:[A-Za-z0-9_-]{35}` | токен Telegram-бота |")
A("| `AKIA[0-9A-Z]{16}` | ключ AWS |")
A("| `sk-[A-Za-z0-9]{20,}` | ключ OpenAI-совместимый |")
A("")
A("**Результат: 0 совпадений по всем четырём вехам.** "
  "Файлы >4 МБ пропускались (это бинарники/веса, их нет в вехах).")
A("")
A("Отдельно: `.env` содержит только имена переменных "
  "`BOT_TOKEN`, `HF_TOKEN`, `GITHUB_TOKEN`, `KAGGLE_API_TOKEN` — "
  "значения не читались и не печатались. `.env.example` содержит те же "
  "имена с пустыми значениями.")
A("")

# ---------- 5 ----------
h(2, "5. README — источники каждой цифры")
A()
A("| цифра в README | значение | источник (файл) |")
A("|---|---|---|")
A("| PPL ru 7.7530 / en 4.4682 / edu 20.8511 | базовые числа eval suite "
  "| `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |")
A("| loss 2.04808 / 1.49699 / 3.03741 | там же | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |")
A("| top-1 61.3% / 69.2% / 41.7% | там же | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |")
A("| 32 768 токенов / 128 отрезков на бакет | там же | `train2/O18_EVAL_SUITE_REPORT.md` §5.1 |")
A("| утечка en 5,4% (111/2057), макс 1766 токенов | измерение | "
  "`train2/O21_MEASUREMENT_CHECK.md`, `train2/O25_HELDOUT_LEAK_MARK.md` |")
A("| факт-тест 43,9% (29/66) | наш чекпоинт | `train2/O18_EVAL_SUITE_REPORT.md` §4 |")
A("| контроль Qwen 80,3% (53/66), среднее 75,8% | калибровка | "
  "`train2/O18_EVAL_SUITE_REPORT.md` §4 |")
A("| детерминизм: 5 загрузок → 43,9%, разброс 0,0 п.п. | проверка | "
  "`train2/O18_EVAL_SUITE_REPORT.md` §4 |")
A("| GGUF f16 291,82 MiB / 199,42 т/с; q8_0 155,07 MiB / 373,88 т/с | "
  "бенчмарк | `train2/O17_FIRST_LOOK_REPORT.md` (таблица бенча) |")
A("| 36/36 генераций побайтово, PPL до 6 знаков | сверка .pt ↔ GGUF | "
  "`train2/O17_FIRST_LOOK_REPORT.md`, `train2/O18_EVAL_SUITE_REPORT.md` |")
A("| параметры 152 980 224, 12 слоёв / 768, 12/4 GQA, vocab 32 000, "
  "ctx 2048 | конфиг модели | `train2/O17_FIRST_LOOK_REPORT.md` (шапка), "
  "`train2/O13_UPLOAD_REPORT.md` |")
A("| корпус 2,96 млрд: ru 901 585 588 / en 1 652 098 686 / edu "
  "405 718 330 / code 3 938 865 | manifest | `train2/packed/meta.json` |")
A("| held-out: ru 3 492 / en 2 057 / edu 28 док. | manifest | "
  "`train2/packed/meta.json` |")
A("| 91 000 шагов, 32 768 ток/шаг (bs8×seq512×accum4×2) | конфиг прогона | "
  "`kaggle/osa_pilot.ipynb` (BATCH/SEQ/ACCUM), `train2/train_pilot.py` |")
A("| ≈15 900 т/с суммарно (7 950 на ранг), MFU 11,2% | **измерение из лога** | "
  "`train2/O12_RANK_SYNC_REPORT.md` §(пример лога) |")
A("| шаг 77 920 из 91 000 | последний чекпоинт | `train2/O16_CKPT2_REPORT.md` |")
A("| bug autocast (`device == \"cuda\"`) | профилирование + разбор | "
  "`train2/O9_PROFILE_REPORT.md` (3,19 TFLOP/s = 39% от fp32-пика T4; "
  "после правки 3 477 → 7 863 т/с на ранг). О10 — другой баг "
  "(GradScaler device) |")
A("| bug DDP (2 GPU = 2 модели), 63,81 vs 64,27 / 56,49 vs 56,49 | "
  "замер | `train2/O11_REPO_ID_REPORT.md` |")
A("| bug рангов на чекпоинте (в реальном прогоне loss упал вдвое "
  "5,2315 → 2,6597, строки `[rank 1]` пропали с шага 877) | измерение в "
  "живом логе | `train2/O12_RANK_SYNC_REPORT.md` |")
A("| bug RoPE (10/24 пустых генераций, top-1 100%, |Δ logp| 0,002) | "
  "измерение | `train2/O17_FIRST_LOOK_REPORT.md` |")
A("| лимиты агента: 8 шагов, 3 одинаковых, 120 с, 8 КБ | конфиг | "
  "`osa_agent/config.py` |")
A("| Qwen 8B / `qwen3-nothink`, think=False: ответ бота 21,62 с → 2,9–3,9 с | "
  "**измерение** (think_len 615–1759 с system prompt, 0 без) | "
  "`osa_agent/F_REPORT.md` §7 (в `bot_log.txt` до перезапуска 21,62 с, "
  "после 2,9–3,9 с) |")
A("| bwrap --unshare-all --die-with-parent | песочница | "
  "`osa_agent/sandbox/_wsl/*.py` |")
A("| legacy: 56 шаблонов HARDCODED, 23 SMALLTALK | перенос | "
  "`osa_agent/A5_REPORT.md` |")
A("| следующая модель по плану — 500M параметров (~10 млрд токенов) | план | "
  "`C:\\claude-workspace\\osa\\PLAN_TRAINING_v1.md`, раздел О5 |")
A("| факт-тест: 66 задач мало, ru-разница со шансом незначима "
  "(p ≈ 0,10), расширение до 400–600 | внешнее ревью + план | "
  "`train2/O18_EVAL_SUITE_REPORT.md` §7 (доверительный интервал ±11 п.п.) |")
A("| max_position_embeddings 2 048, обучение seq 512 | конфиг | "
  "`train2/O17_FIRST_LOOK_REPORT.md` (шапка), `kaggle/osa_pilot.ipynb` "
  "(SEQ) |")
A("| сэмплирование окон с возвращением, `step_rng(seed, step, rank)` | код | "
  "`train2/train_pilot.py` |")
A("| чекпоинт не публикуется (веса в приватном HF) | факт | "
  "`train2/O13_UPLOAD_REPORT.md`, `train2/O16_CKPT2_REPORT.md` |")
A("| dead regex-код в `inference/osa_bot.py` (5 265 строк, 413 `re.*`), "
  "в путь ответа не входит | аудит | `osa_agent/A5_REPORT.md` |")
A("")

h(2, "6. Расхождения со спецификацией — РЕШЕНЫ Филом (07.12.2026)")
A()
A("**(а) «inference/osa_bot.py как тонкий клиент»** — Фил выбрал "
  "вариант 1: **оставить**, но сноска обязательна. Сноска добавлена "
  "в `README.md` и `README_RU.md` в блоке про агента: файл содержит "
  "мёртвый regex-код старой версии, в путь ответа он не входит, "
  "вычистка запланирована.")
A()
A("**(б) Скорость ~16k tok/s** — подтверждено: измеренное **15 900** "
  "(сумма по рангам) верно, в README так и стоит, со ссылкой на "
  "`train2/O12_RANK_SYNC_REPORT.md`. Проекция 42 300 из О6 в README "
  "не используется.")
A()
A("**(в) code отдельной строкой** — подтверждено, так и сделано "
  "(code 3 938 865 токенов, 0,13%, сумма 2 963 341 469).")
A()
A("Дополнительно (ошибки по фактам, найденные Филом и исправленные в "
  "README + RU):")
A()
A("| № | было | стало |")
A("|---|---|---|")
A("| 1 | «Only 44% of the run is done» | **85,6%** (77 920 / 91 000) |")
A("| 2 | «1B target», «Scale the pilot toward 1B» | **500M параметров** "
  "(~10 млрд токенов); имя репо `-1b` пояснено одной фразой как "
  "историческое |")
A("| 3 | «Deduplication before the 500M-token stage» | **500M-параметровой** "
  "модели, не токенов |")
A("| 4 | «one epoch over the corpus» | токенный бюджет ≈ эпоха; данные "
  "сэмплируются **окнами с возвращением** (`step_rng(seed, step, rank)`) |")
A("| 5 | «context 2,048» | max_position_embeddings **2 048**, обучение "
  "на seq **512** |")
A("| 6 | «The released checkpoint» | «the current checkpoint (**weights "
  "not published** — private HF repo)» |")
A("| 7 | think=False «0,3 с → 13 с» (источник `config.py` — не замер) | "
  "**измерено**: ответ бота **21,62 с → 2,9–3,9 с** "
  "(`osa_agent/F_REPORT.md`) |")
A("| 8 | ранги: «one rank printed 0 steps» (синтетика) | реальный "
  "прогон: loss упал вдвое **5,2315 → 2,6597** после первого чекпоинта, "
  "строки `[rank 1]` пропали с шага 877 |")
A("| 9 | факт-тест без оговорки | добавлена: **66 вопросов мало**, для ru "
  "разница со шансом **не значима (p ≈ 0,10)**, расширение до "
  "**400–600** + непрерывная метрика |")
A("| 10 | «no canned regex answers in the request path» | оставлено, "
  "добавлена сноска из п.(а) |")
A("| 11 | баг autocast: источник `O10_SCALER_REPORT.md` | **О9** "
  "(`O9_PROFILE_REPORT.md`) — это баг autocast; О10 — другой баг "
  "(GradScaler `device=`) |")
A("")
A("Все 11 правок внесены **одинаково** в `README.md` и `README_RU.md`.")
A("")
A("Дополнительно: «eval suite» в ТЗ назван отчётом, а я трактую его как "
  "**постоянный инструмент** (`train2/eval_suite.py` + замороженные "
  "фикстуры) — именно так он и работает, по О18.")
A()

h(2, "7. Чего этап A не делает")
A()
A("- не коммитит;")
A("- не пушит;")
A("- не тегирует;")
A("- не меняет историю существующих 24 коммитов;")
A("- не удаляет ни одного рабочего файла (`.gitignore` только исключает "
  "из индекса — файлы на диске целы);")
A("- не трогает `train2/pilot_backup`, `D:\\`, токены.")
A()
A("Этап B (коммиты / пуш / теги) — отдельным сообщением, после твоей "
  "проверки.")
A()

h(2, "8. Новые файлы этого этапа")
A()
A("| файл | что |")
A("|---|---|")
A("| `LICENSE` | MIT, правообладатель — `Mikhail` (по `git config user.name`) |")
A("| `.env.example` | 4 имени переменных, значения пустые |")
A("| `README.md` | EN, основной |")
A("| `README_RU.md` | RU |")
A("| `.gitignore` | расширен (раздел 2) |")
A("| `train2/o26_inventory.py` | инвентаризация кандидатов + секрет-скан |")
A("| `train2/o26_plan.py` | разбивка кандидатов по вехам |")
A("| `train2/o26_build_report.py` | генератор этого отчёта |")
A("| `train2/o26_verify_commits.py` | проверка будущих коммитов (для этапа B) |")
A("| `train2/O26_GIT_PLAN.md` | этот отчёт |")
A("")

text = "\n".join(L) + "\n"
REPORT.write_text(text, encoding="utf-8", newline="\n")
print(f"отчёт: {REPORT}")
print(f"размер: {REPORT.stat().st_size:,} Б, строк: {len(text.splitlines())}")
for tag, title, files in MILESTONES:
    tot = sum(sz(f) for f in files)
    print(f"  {tag}: {len(files)} файлов, {tot:,} Б, >5МБ={sum(1 for f in files if sz(f)>5*1024*1024)}, секрет={len(scan(files))}")
