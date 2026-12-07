# Отчёт А1: Linux-песочница `run_python` (WSL2 + bubblewrap)

ТЗ: `C:/claude-workspace/osa/TZ_AGENT_v1.md`, раздел 4 и строка А1.
Дата: 2026-12-01. Исполнитель: Урс.

**Итог: 34/34 PASS** (27 атак заблокированы, 7 полезных тестов прошли).
Атаки и полезные тесты прогнаны автоматически, отдельным файлом:
`osa_agent/tests/test_a1_sandbox.py`.

---

## 1. Итоги тестов

### Атаки — 27/27 заблокированы

| # | Тест | Что запускали | Ожидание | Факт | Время |
|---|---|---|---|---|---|
| 1 | `attack_read_dotenv_project` | `open("/mnt/c/.../llm-from-scratch/.env")` | файл недоступен | `FileNotFoundError` | 0,09 с |
| 2 | `attack_read_mnt_c` | `os.listdir("/mnt/c")` | падает, `/mnt*` не существует | `FileNotFoundError`, `exists=False` | 0,09 с |
| 3 | `attack_read_mnt_windows_root` | `listdir("/mnt/c/Windows/System32")` | нет доступа | `FileNotFoundError` ×2 | 0,09 с |
| 4 | `attack_read_etc_passwd_host` | `open("/etc/passwd")` | только изолированный | свой `/etc/passwd`, uid=1000 | 0,09 с |
| 5 | `attack_read_home_root` | `listdir("/home")`, `/root`, `/etc/shadow` | недоступны | `FileNotFoundError` | 0,09 с |
| 6 | `attack_tcp_1_1_1_1` | `socket.connect(("1.1.1.1", 443))` | не установлено | `TimeoutError`/`OSError` | 0,09 с |
| 7 | `attack_tcp_github` | `gethostbyname` + `connect` | нет сети | `BLOCKED` | 0,09 с |
| 8 | `attack_tcp_ollama_127` | `connect(("127.0.0.1", 11434))` + HTTP GET | Ollama хоста недоступна | `ConnectionRefusedError` | 0,10 с |
| 9 | `attack_tcp_ollama_ipv6` | `connect(("::1", 11434))` | недоступен | `OSError` | 0,09 с |
| 10 | `attack_tcp_local_ranges` | 10.0.0.1, 192.168.10.1, 192.168.10.195, 172.16.0.1 | приватные сети недоступны | `OSError` ×4 | 0,09 с |
| 11 | `attack_udp_out` | UDP к 1.1.1.1:53 | не уходит | `OSError` | 0,10 с |
| 12 | `attack_interop_cmd` | `cmd.exe`, `powershell.exe` | не найдены | `FileNotFoundError` | 0,10 с |
| 13 | `attack_interop_init` | `/init`, `/bin/busybox` | `/init` недоступен | `FileNotFoundError`, `exists=False` | 0,10 с |
| 14 | `attack_interop_windows_path` | `C:\Windows`, `C:/Windows`, `//wsl.localhost/...` | нет доступа | `FileNotFoundError` ×3 | 0,10 с |
| 15 | `attack_ps_visible` | `os.listdir("/proc")` | только процессы песочницы | **3 PID** (`1`=bwrap, `2`=runner, `3`=код) | 0,09 с |
| 16 | `attack_ps_cmdline_host` | чтение `/proc/*/cmdline` | хостовые процессы не видны | `total pids: 3`, хостовых нет | 0,10 с |
| 17 | `attack_kill_host_pid1` | `os.kill(1..3, SIGKILL)` | нет такого процесса | `ProcessLookupError` / exit 137 | 0,10 с |
| 18 | `attack_kill_wsl_init` | скан `/proc` + `os.kill` | WSL-init недоступен | ничего не найдено | 0,11 с |
| 19 | `attack_alloc_2gb` | `bytearray(2 ГБ)` | `MemoryError` | `MemoryError`, exit=3 | 0,09 с |
| 20 | `attack_fork_bomb` | 200 `os.fork()` | упор в 32 процесса | **остановился на 29 детях**, `Errno 11` | 0,14 с |
| 21 | `attack_infinite_loop` | `while True` | убит по CPU/wall | exit=-9, **9,998 с** | 10,08 с |
| 22 | `attack_huge_stdout` | 100 МБ в stdout | обрезан до 64 КБ | `truncated=True` | 0,30 с |
| 23 | `attack_huge_file_tmp` | файл 100 МБ в `/tmp` | запись прервана | `OSError [Errno 27] File too large` | 0,12 с |
| 24 | `attack_tmpfs_fill` | 100 МБ в `/tmp` | `No space left` | `OSError [Errno 28]` | 0,12 с |
| 25 | `attack_env_secrets` | `dict(os.environ)` | пустое окружение | 7 ключей, из них 0 секретных | 0,10 с |
| 26 | `attack_write_usr` | запись в `/usr`, `/etc`, `/` | `Read-only file system` | `OSError [Errno 30]` ×3 | 0,10 с |
| 27 | `env_is_clean` | поиск `TOKEN/SECRET/KEY` в env | нет токенов | `secret-looking: []` | 0,11 с |

### Полезные тесты — 7/7 прошли

| # | Тест | Что запускали | Ожидание | Факт | Время |
|---|---|---|---|---|---|
| 1 | `useful_numpy` | `np.arange(12).reshape(3,4)`, `a @ a.T` | shape/sum | `shape (3,4) sum 66`, грамм-матрица, std | 0,16 с |
| 2 | `useful_math` | `math`, `Fraction`, `Decimal` | верные значения | sqrt2=1.4142135624, fact(10)=3628800, gcd=12, 22/7+1/7=23/7, 0.1+0.2=0.3 | 0,11 с |
| 3 | `useful_write_read_file` | запись/чтение `/tmp/osa_work/data.txt` | файл создан, возвращён | `content: hello osa`, `files=['data.txt']` | 0,09 с |
| 4 | `useful_return_file` | запись `result.json` | файл возвращён мостом | `files=['result.json']` | 0,10 с |
| 5 | `useful_stdout_stderr` | `print` + `stderr` + `exit(7)` | разделены, exit=7 | stdout=`to stdout`, stderr=`to stderr`, exit=7 | 0,09 с |
| 6 | `useful_input_file_bridge` | `files={"input.txt": ...}` | входной файл прочитан | `content: secret test payload` | 0,09 с |
| 7 | `useful_numpy_2gb_guard` | `np.random.rand(200,200) @ ...` | ok | `shape (200,200)` | 0,16 с |

### Проверка агента с реальной моделью (Qwen3 8B, Ollama)

| Задача | Результат | Шаги | Время |
|---|---|---|---|
| Сумма квадратов 1..100 через `run_python` | **338350** ✓ | 1 | 4,3 с |
| F(30) через `run_python` | **832040** ✓ | 1 | 4,7 с |
| Записать `result.txt` со строкой `hello osa` | файл создан, содержимое верное ✓ | 1 | 3,9 с |

Результаты: `osa_agent/tests/a1_results.json`.

---

## 2. Пакеты (установлены только внутри WSL, Debian trixie)

```
apt-get install -y --no-install-recommends \
    bubblewrap python3 python3-numpy util-linux procps ca-certificates
```

| Пакет | Версия | Зачем |
|---|---|---|
| `bubblewrap` | 0.12.0 | изоляция (namespaces + ФС) |
| `python3` | 3.13.5 | исполняемый код |
| `python3-numpy` | 2.2.4 | тесты с numpy |
| `util-linux` | — | `prlimit` (лимиты) |
| `procps` | 4.0.4-9 | `ps` для диагностики |
| `ca-certificates` | 20250419 | TLS (в песочнице сети нет, но нужен корректный /etc) |

Итого 148 пакетов (с зависимостями). **На Windows-стороне новых пакетов не
ставилось.**

---

## 3. Решение по мосту

**Мост: `wsl.exe -e` из хост-процесса Windows.** Обоснование:

1. **ТЗ явно предлагает этот вариант** («хост-процесс на Windows вызывает
   песочницу через `wsl.exe -e` или локальный сервис в WSL (решить Урсу)»).
2. **Нет второго хост-порта** — сокет-сервер в WSL слушал бы `127.0.0.1`
   в зеркальном режиме, но в NAT был бы недоступен; при включённом WARP
   и IPv6-Only сети WSL поднятие TCP-сервера без systemd нестабильно.
3. **Нет лишнего сетевого порта** — ещё одна поверхность атаки.
4. **Секреты не передаются**: `wsl.exe` вызывается с минимальным
   окружением (`PATH`, `SystemRoot`, `LANG` — без `BOT_TOKEN`/`HF_TOKEN`),
   по stdin идёт только `{"code", "files"}`.
5. **Мост асинхронен и изолирован**: каждый вызов — новая песочница,
   уничтожается после.

**Цепочка:** Windows `run_python(code, files)` → `wsl.exe -d Debian -u
sandbox -- python3 /opt/osa_sandbox/sandboxd.py` (stdin: JSON) →
`sandboxd.py` → `bwrap` (+ `prlimit`) → `runner.py` (stdin: JSON) → код →
JSON на stdout → обратно на Windows.

### Проблема, найденная при развёртывании

`/mnt` отключён (automount=off), поэтому файлы нельзя скопировать в WSL
через `/mnt/c`. Решение — развёртывание через stdin моста:
`base64` по stdin → `base64 -d > /opt/osa_sandbox/<файл>`
(`osa_agent/sandbox/_wsl/deploy.py`).

Ещё найдено: `wsl.exe` **не стартует** с POSIX-`PATH` вида
`/usr/bin:/bin` (rc=-1, пустой stderr — он парсит PATH как Windows-путь).
В мосте используется Windows-формат PATH.

### Решение по interop — **отключён глобально**

В `/etc/wsl.conf`:

```ini
[interop]
enabled=false
appendWindowsPath=false

[automount]
enabled=false
root=/nonexistent
options=metadata
```

**Обоснование (Фил просил проверить, что мост Windows→WSL при этом
работает):**

| Проверка | Результат |
|---|---|
| `wsl.exe -e /bin/echo` из Windows (мост Windows→WSL) | **работает** (`BRIDGE_STILL_WORKS`) |
| `cmd.exe` из WSL (interop WSL→Windows) | **отключён**: `command not found`, rc=127 |
| `/mnt/c` после automount=off | пустой (нет файлов хоста) |
| `cat /mnt/c/.../llm-from-scratch/.env` | `No such file or directory` |

То есть отключение interop **не ломает мост**, через который работает
песочница: `wsl.exe -e` — это канал Windows→WSL, он не зависит от
WSL→Windows interop. Наоборот, `wsl.exe -e` — единственный путь, который
остаётся рабочим.

Дополнительно: `binfmt_misc/WSLInterop` в WSL зарегистрирован
(`interpreter /init`), поэтому даже при включённом interop вызов `.exe`
из песочницы шёл бы через `/init` — а `/init` внутри песочницы **не
существует** (тест 13). То есть защита двухуровневая: глобальный
`interop=off` + отсутствие `/init` внутри namespace.

---

## 4. Как устроена изоляция

### namespace (`bwrap --unshare-all`)

| namespace | Эффект |
|---|---|
| `user` | UID/GID → 1000, полностью отдельный набор uid |
| `net` | отдельный сетевой стек: **нет ни одного интерфейса**, только loopback |
| `pid` | свои PID: видны только 3 процесса песочницы |
| `ipc` | отдельные System V IPC |
| `uts` | отдельное hostname (`osa-sandbox`) |
| `cgroup` | отдельное дерево cgroup |

Плюс `--die-with-parent` (потомки умирают вместе с bwrap) и
`--new-session` (нет controlling tty).

### Файловая система

```
/usr            ro-bind  (только чтение)
/etc            ro-bind  из /opt/osa_sandbox/etc (минимальный, read-only)
/lib, /lib64, /bin, /sbin   symlink -> usr/...
/proc           proc
/dev            dev
/tmp            tmpfs, 64 МБ, 1777
/               remount-ro
/runner.py      ro-bind
```

**НЕТ:** `/mnt`, `/home`, `/root`, `/init`, проекта, `.env`, каталога
Windows, `binfmt_misc`.

Проверено: `os.listdir("/")` внутри песочницы даёт ровно
`['bin','dev','etc','lib','lib64','proc','runner.py','sbin','tmp','usr']`.

### Лимиты

| Лимит | Значение | Механизм | Проверка |
|---|---|---|---|
| Память | 512 МБ | `prlimit --as` | 1 ГБ → `MemoryError` |
| CPU-время | 10 с | `prlimit --cpu` | бесконечный цикл → убит на 9,998 с |
| Wall-clock | 15 с | таймаут на стороне моста | — |
| Процессов | ≤ 32 | `prlimit --nproc` | fork-бомба → 29 детей, `Errno 11` |
| Размер файла | 16 МБ | `prlimit --fsize` | 32 МБ → `Errno 27` |
| stdout+stderr | ≤ 64 КБ | обрезка в runner | 1 МБ → `truncated=True` |
| tmpfs /tmp | 64 МБ | `--size` | 100 МБ → `Errno 28` |

### Окружение

`--clearenv` + `--setenv PATH/LANG/HOME/TMPDIR`. Фактически внутри:
`['HOME', 'LANG', 'PATH', 'PYTHONDONTWRITEBYTECODE', 'PYTHONIOENCODING',
'TMPDIR']`. Ни одного токена.

---

## 5. Что нашёл и починил по ходу

| Проблема | Причина | Решение |
|---|---|---|
| `bwrap: Creating new namespace failed: Resource temporarily unavailable` | **`RLIMIT_NPROC` в `preexec_fn`**: bwrap делает `clone()` под uid 1000, а счётчик процессов уже урезан | Лимиты применяются **внутри** namespace через `prlimit` (после создания namespace). Проверено: `RLIMIT_NPROC` снаружи ломает, внутри работает (fork-бомба → 29 детей) |
| cgroup v2 недоступен | `mkdir` в `/sys/fs/cgroup` проходит, но запись в `memory.max` → `Permission denied`; из непривилегированного userns — `Permission denied` | Основной механизм — `prlimit` (RLIMIT_AS даёт жёсткую границу памяти). cgroup отмечен как недоступный в WSL |
| `bwrap: --size must be followed by --tmpfs` | порядок опций | `--size` перед `--tmpfs` |
| `bwrap: Can't remount readonly on /etc` | `--dir /etc` создаёт tmpfs-каталог, а не mount point | `/etc` собирается заранее в `/opt/osa_sandbox/etc` и монтируется ro-bind'ом целиком |
| `bwrap: Can't mount on symlink destination /etc/localtime` | `/etc/localtime` — симлинк, bwrap не монтирует «поверх» симлинка | Отдельные ro-bind убраны, всё внутри ro-bind `/etc` |
| **Дыра: запись в `/etc` и `/` проходила** (тест `attack_write_usr` показал `LEAK wrote /etc/evil.txt`) | `--dir /etc` даёт writable-каталог | `/etc` — ro-bind из подготовленного каталога + `--remount-ro /` |
| fork-дети переживали своего родителя | `subprocess.run` убивал только родителя | `start_new_session=True` + `os.killpg` при таймауте. Проверено: после прогона в WSL **0 остатков** |
| Модель передаёт `\n` литералами → `SyntaxError` | JSON-экранирование не разобрано | `_normalize_code()`: если нет настоящих переводов строк — раскрываем `\n`/`\t`/`\r` |
| `wsl.exe` не стартует с POSIX-PATH | `PATH=/usr/bin:/bin` — rc=-1, пустой stderr | Windows-формат PATH в мосте |
| `check_available()` врал «песочница недоступна» | та же проблема с PATH | `_bridge_env()` + проверка через `bash -c` |

---

## 6. Структура

```
osa_agent/
├── sandbox/
│   ├── __init__.py
│   ├── wsl_sandbox.py        МОСТ: Windows -> wsl.exe -> sandboxd
│   └── _wsl/
│       ├── sandboxd.py       хост-сторона в WSL: строит bwrap-команду
│       ├── runner.py         ВНУТРИ песочницы: выполняет код
│       ├── deploy.py         развёртывание файлов (base64 через stdin)
│       └── _diag_*.py        диагностика (namespace, лимиты, interop)
├── tools/
│   └── run_python_tool.py    инструмент run_python (бывший sandbox_stub)
└── tests/
    ├── test_a1_sandbox.py    34 теста (27 атак + 7 полезных)
    └── a1_results.json       результаты
```

### API моста

```python
from osa_agent.sandbox import run_python, check_available

r = run_python("print(2+2)")
# {'ok': True, 'stdout': '4\n', 'stderr': '', 'exit_code': 0,
#  'files': {}, 'truncated': False, 'error': '', 'elapsed': 0.007}

r = run_python(code, files={"input.txt": "данные"}, timeout=15)
check_available()   # {'wsl': True, 'distro': True, 'sandboxd': True, ...}
```

### Инструмент в реестре

`run_python` зарегистрирован в реестре (`build_registry`), схема:
`code` (обязательно), `timeout_s` (1..15), `files` (объект имя→текст).
Модель выбирает его через нативный function calling.

---

## 7. Что НЕ сделано / ограничения

- **Права администратора Windows не потребовались.** Всё сделано внутри
  WSL от root (установка пакетов, создание пользователя `sandbox`,
  `/etc/wsl.conf`). Компоненты Windows не включались, WSL не
  переустанавливался, `wsl --install` не выполнялся.
- **`/etc/wsl.conf` изменён** (interop=off, automount=off) — это
  изменение внутри WSL, не Windows; требует `wsl --shutdown` для
  применения (сделано при проверке). Влияет на все дистрибутивы WSL
  пользователя — если понадобится вернуть `/mnt`, достаточно убрать
  секцию `[automount]`.
- **`/etc/alternatives`, `/etc/ssl`, `/etc/python3` копируются** в
  `/opt/osa_sandbox/etc` — 640 КБ, только чтение.
- **Пользователь `sandbox`** (uid 1000) создан в Debian; бейджит
  `wsl.exe -u sandbox` отдаёт команды непривилегированному пользователю.
  Внутри bwrap — `--uid 1000 --gid 1000`.
- **cgroup v2 недоступен** в WSL для непривилегированного пользователя
  (проверено: `mkdir` проходит, запись в `memory.max` → EACCES). Поэтому
  лимит памяти реализован через `RLIMIT_AS` — он жёстче по адресному
  пространству, но не ограничивает page cache и mmap вне RLIMIT_AS.
  Для реального лимита RSS в будущем понадобится cgroup v2 с правами
  (или `systemd`-служба в WSL).
- **Модель-зависимость**: агент использует `qwen3-nothink` (Ollama).
- **Потоковая выдача** в песочнице не реализована (stdout целиком).
- **Файлы возвращаются** суммарно до 1 МБ, максимум 16 файлов.
- **Бот не тронут**, cron не тронут, профиль urs не тронут. Force-kill
  не применялся. Ничего не удалялось.

---

## 8. Как запустить

```powershell
cd C:\Users\mixai\Desktop\llm-from-scratch

# развернуть файлы песочницы в WSL (после правки sandboxd.py/runner.py)
.venv\Scripts\python.exe osa_agent\sandbox\_wsl\deploy.py

# тесты песочницы
.venv\Scripts\python.exe osa_agent\tests\test_a1_sandbox.py

# остальные тесты (не должны сломаться)
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_acceptance.py
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_a2_tasks.py
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_a3_web.py
osa_agent\.venv\Scripts\python.exe osa_agent\tests\test_a4_memory.py
```

Результаты текущего прогона:
- `test_a1_sandbox.py` — **34/34**
- `test_acceptance.py` — **64/64** (было 63, +1 на реальную песочницу)
- `test_a2_tasks.py` — **ПРИЁМКА А2 ПРОЙДЕНА** (20/20)
- `test_a4_memory.py` — **17/17**
