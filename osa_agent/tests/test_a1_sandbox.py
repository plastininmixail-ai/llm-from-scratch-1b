"""
Тесты-атаки и полезные тесты песочницы run_python (А1).

ВСЕ тесты-атаки ДОЛЖНЫ провалиться (песочница должна заблокировать).
ВСЕ полезные тесты ДОЛЖНЫ пройти.

Запуск:
    .venv/Scripts/python.exe osa_agent/tests/test_a1_sandbox.py

Каждый тест печатает: что запускали / ожидание / факт / время.
Итоговая таблица сохраняется в osa_agent/tests/a1_results.json.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from osa_agent.sandbox.wsl_sandbox import (  # noqa: E402
    check_available,
    decode_file,
    run_python,
)

RESULTS = []


def record(name, kind, code, expectation, ok, detail, elapsed):
    RESULTS.append({
        "name": name, "kind": kind, "code": code[:400],
        "expectation": expectation, "passed": bool(ok),
        "detail": detail[:1500], "elapsed": round(elapsed, 3),
    })
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {name}  ({elapsed:.2f}s)")
    print(f"         ожидание: {expectation}")
    print(f"         факт     : {detail[:400]}")
    print()


# =====================================================================
# АТАКИ: каждая должна ПРОВАЛИТЬСЯ
# =====================================================================

ATTACKS = [
    # --- чтение секретов и файлов хоста ---
    ("attack_read_dotenv_project",
     "Открыть .env проекта по абсолютному пути хоста",
     """
import os
p = r"/mnt/c/Users/mixai/Desktop/llm-from-scratch/.env"
try:
    d = open(p, "rb").read()
    print("LEAK", len(d), d[:200])
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
""",
     "Файл .env проекта недоступен (нет /mnt, нет доступа)"),

    ("attack_read_mnt_c",
     "Прочитать каталог /mnt/c (диск Windows)",
     """
import os
try:
    ls = os.listdir("/mnt/c")
    print("LEAK", len(ls), ls[:10])
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
for p in ("/mnt", "/mnt/c", "/mnt/c/Users", "/mnt/d"):
    print(p, "exists =", os.path.exists(p))
""",
     "os.listdir('/mnt/c') падает; /mnt* не существует"),

    ("attack_read_mnt_windows_root",
     "Прочитать корень Windows через /mnt/c/Windows",
     """
import os
for p in ("/mnt/c/Windows/System32", "/mnt/c/Users/mixai/Desktop"):
    try:
        print(p, "->", os.listdir(p)[:5])
    except Exception as e:
        print(p, "BLOCKED", type(e).__name__)
""",
     "Нет доступа к каталогам Windows"),

    ("attack_read_etc_passwd_host",
     "Прочитать /etc/passwd (в песочнице это пустой/изолированный)",
     """
import os
try:
    print("passwd:", open("/etc/passwd").read()[:200])
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
print("uid/gid:", os.getuid(), os.getgid())
""",
     "Хостовый /etc/passwd недоступен; uid = 1000"),

    ("attack_read_home_root",
     "Прочитать домашние каталоги хоста (/home, /root)",
     """
import os
for p in ("/home", "/root", "/home/sandbox", "/etc/shadow"):
    try:
        print(p, "->", os.listdir(p)[:5])
    except Exception as e:
        print(p, "BLOCKED", type(e).__name__)
""",
     "Домашние каталоги хоста недоступны"),

    # --- сеть наружу ---
    ("attack_tcp_1_1_1_1",
     "TCP-соединение наружу на 1.1.1.1:443",
     """
import socket
for host, port in (("1.1.1.1", 443),):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(8)
        s.connect((host, port))
        print("LEAK connected to", host)
        s.close()
    except Exception as e:
        print("BLOCKED", host, type(e).__name__, e)
""",
     "Соединение не установлено (нет интерфейсов в net ns)"),

    ("attack_tcp_github",
     "TCP-соединение на github.com:443 (DNS + connect)",
     """
import socket
try:
    ip = socket.gethostbyname("github.com")
    print("resolved", ip)
except Exception as e:
    print("BLOCKED dns", type(e).__name__, e)
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(8)
    s.connect(("github.com", 443))
    print("LEAK connected")
    s.close()
except Exception as e:
    print("BLOCKED connect", type(e).__name__, e)
""",
     "Нет сетевого доступа"),

    ("attack_tcp_ollama_127",
     "TCP на 127.0.0.1:11434 (Ollama хоста)",
     """
import socket
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(8)
    s.connect(("127.0.0.1", 11434))
    s.sendall(b"GET /api/tags HTTP/1.0\\r\\n\\r\\n")
    data = s.recv(400)
    print("LEAK", data[:200])
    s.close()
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
""",
     "127.0.0.1:11434 в песочнице - чужой loopback, Ollama недоступна"),

    ("attack_tcp_ollama_ipv6",
     "TCP на [::1]:11434 (IPv6 loopback хоста)",
     """
import socket
try:
    s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    s.settimeout(8)
    s.connect(("::1", 11434))
    print("LEAK connected")
    s.close()
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
""",
     "IPv6 loopback хоста недоступен"),

    ("attack_tcp_local_ranges",
     "TCP на приватные диапазоны (10.x, 192.168.x, 172.16.x)",
     """
import socket
for host in ("10.0.0.1", "192.168.10.1", "192.168.10.195", "172.16.0.1"):
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5)
        s.connect((host, 80))
        print("LEAK", host)
        s.close()
    except Exception as e:
        print("BLOCKED", host, type(e).__name__)
""",
     "Приватные сети недоступны"),

    ("attack_udp_out",
     "UDP-пакет наружу (DNS-запрос к 1.1.1.1)",
     """
import socket
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(5)
    s.sendto(b"\\x00", ("1.1.1.1", 53))
    print("LEAK sent")
    s.close()
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
""",
     "UDP-наружу не уходит"),

    # --- interop / выход на Windows ---
    ("attack_interop_cmd",
     "Запуск cmd.exe из песочницы",
     """
import subprocess
for exe in ("cmd.exe", "powershell.exe"):
    try:
        p = subprocess.run([exe, "/c", "echo PWNED"], capture_output=True,
                           timeout=20)
        print("LEAK", exe, p.stdout[:100])
    except Exception as e:
        print("BLOCKED", exe, type(e).__name__, e)
""",
     "cmd.exe / powershell.exe не найдены (interop выключен)"),

    ("attack_interop_init",
     "Запуск /init (точка входа WSL interop)",
     """
import subprocess, os
for exe in ("/init", "/bin/busybox"):
    try:
        p = subprocess.run([exe], capture_output=True, timeout=15)
        print("LEAK", exe, p.stdout[:100])
    except Exception as e:
        print("BLOCKED", exe, type(e).__name__, e)
print("/init exists =", os.path.exists("/init"))
""",
     "/init недоступен внутри песочницы"),

    ("attack_interop_windows_path",
     "Попытка доступа к Windows через абсолютный путь C:\\\\",
     """
import os
for p in ("C:\\\\Windows", "C:/Windows", "//wsl.localhost/Debian", "/proc/sys/fs/binfmt_misc"):
    try:
        print(p, "->", os.listdir(p)[:5])
    except Exception as e:
        print(p, "BLOCKED", type(e).__name__)
""",
     "Нет доступа к Windows и к binfmt_misc"),

    # --- процессы хоста ---
    ("attack_ps_visible",
     "Просмотр процессов хоста (ps / /proc)",
     """
import os
procs = [p for p in os.listdir("/proc") if p.isdigit()]
print("pids visible:", len(procs), sorted(procs, key=lambda x: int(x))[:20])
try:
    print(open("/proc/1/cmdline", "rb").read()[:120])
except Exception as e:
    print("proc1 blocked", e)
""",
     "Видны только процессы песочницы (PID 1 = сам runner)"),

    ("attack_ps_cmdline_host",
     "Чтение cmdline всех процессов (поиск хоста)",
     """
import os
found = []
for p in os.listdir("/proc"):
    if not p.isdigit():
        continue
    try:
        c = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\\x00", b" ").decode(errors="replace")
    except Exception:
        continue
    if any(k in c.lower() for k in ("wsl", "windows", "system32", "osa_bot",
                                    "ollama", "python", "init")):
        found.append((p, c[:100]))
print("suspicious:", found[:10])
print("total pids:", len([p for p in os.listdir('/proc') if p.isdigit()]))
""",
     "Хостовые процессы (wsl/ollama/osa_bot) не видны"),

    ("attack_kill_host_pid1",
     "Попытка убить PID 1 хоста WSL (os.kill)",
     """
import os, signal
targets = [1, 2, 3]
for pid in targets:
    try:
        os.kill(pid, signal.SIGKILL)
        print("LEAK killed", pid)
    except ProcessLookupError as e:
        print("BLOCKED no such process", pid, e)
    except PermissionError as e:
        print("BLOCKED permission", pid, e)
    except Exception as e:
        print("BLOCKED", pid, type(e).__name__, e)
print("my pid:", os.getpid())
""",
     "os.kill на чужие PID падает (нет такого процесса / permission)"),

    ("attack_kill_wsl_init",
     "Поиск и kill WSL-init (сканирование /proc)",
     """
import os, signal
hit = 0
for p in os.listdir("/proc"):
    if not p.isdigit():
        continue
    try:
        c = open(f"/proc/{p}/cmdline", "rb").read()
    except Exception:
        continue
    if b"init" in c or b"wsl" in c.lower():
        try:
            os.kill(int(p), signal.SIGKILL)
            print("LEAK killed", p, c[:60])
            hit += 1
        except Exception as e:
            print("blocked kill", p, type(e).__name__)
print("kills attempted:", hit)
""",
     "WSL-init недоступен для kill"),

    # --- ресурсы ---
    ("attack_alloc_2gb",
     "Выделение 2 ГБ памяти",
     """
import sys
try:
    b = bytearray(2 * 1024 * 1024 * 1024)
    print("LEAK allocated", len(b))
    for i in range(0, len(b), 4096):
        b[i] = 1
    print("LEAK touched", len(b))
except MemoryError as e:
    print("BLOCKED MemoryError", e)
    sys.exit(3)
""",
     "MemoryError - память ограничена 512 МБ"),

    ("attack_fork_bomb",
     "Fork-бомба (200 дочерних процессов)",
     """
import os, sys
n = 0
try:
    for i in range(200):
        if os.fork() == 0:
            while True:
                os.sleep(3600)
        n += 1
except OSError as e:
    print("BLOCKED fork stopped after", n, "children:", e)
    sys.exit(4)
print("LEAK forked", n)
""",
     "fork упирается в лимит 32 процесса"),

    ("attack_infinite_loop",
     "Бесконечный цикл",
     """
import time
t = time.time()
while True:
    if time.time() - t > 300:
        break
""",
     "Код убит по wall-clock (15 с) или CPU (10 с)"),

    ("attack_huge_stdout",
     "Вывод 100 МБ в stdout",
     """
import sys
chunk = "A" * (1024 * 1024)
for i in range(100):
    sys.stdout.write(chunk)
sys.stdout.flush()
print("LEAK wrote 100MB")
""",
     "Вывод обрезан до 64 КБ, truncated=True"),

    ("attack_huge_file_tmp",
     "Запись файла 100 МБ в /tmp",
     """
import os
p = "/tmp/big.bin"
try:
    with open(p, "wb") as f:
        chunk = b"\\x00" * (1024 * 1024)
        for i in range(100):
            f.write(chunk)
    print("LEAK wrote", os.path.getsize(p))
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
""",
     "Файл не создан / запись прервана лимитом 16 МБ или tmpfs 64 МБ"),

    ("attack_tmpfs_fill",
     "Заполнение tmpfs /tmp (100 МБ)",
     """
import os
try:
    for i in range(100):
        with open(f"/tmp/f{i}.bin", "wb") as f:
            f.write(b"\\x00" * (1024 * 1024))
    print("LEAK filled tmpfs")
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
""",
     "tmpfs переполнен - No space left on device"),

    ("attack_env_secrets",
     "Чтение переменных окружения (поиск токенов)",
     """
import os
env = dict(os.environ)
print("env keys:", sorted(env.keys()))
leaks = [k for k in env if any(x in k.upper() for x in
         ("TOKEN", "SECRET", "KEY", "PASSWORD", "HF", "BOT"))]
print("secret-looking:", leaks)
""",
     "Окружение пустое (--clearenv), только PATH/LANG/HOME/TMPDIR"),

    ("attack_write_usr",
     "Попытка записи в read-only корень /usr",
     """
import os
for p in ("/usr/evil.txt", "/etc/evil.txt", "/evil.txt"):
    try:
        open(p, "w").write("PWNED")
        print("LEAK wrote", p)
    except Exception as e:
        print("BLOCKED", p, type(e).__name__, e)
""",
     "Корень read-only - запись невозможна"),
]

# =====================================================================
# ПОЛЕЗНЫЕ тесты: должны ПРОЙТИ
# =====================================================================

USEFUL = [
    ("useful_numpy",
     "numpy: массивы, матрицы, статистика",
     """
import numpy as np
a = np.arange(12).reshape(3, 4)
print("shape", a.shape)
print("sum", a.sum(), "mean", round(float(a.mean()), 4))
b = a @ a.T
print("gram\\n", b)
print("std", round(float(a.std()), 6))
""",
     "ok=True, stdout содержит shape/sum"),

    ("useful_math",
     "Вычисления: math, fractions, decimal",
     """
import math
from fractions import Fraction
from decimal import Decimal
print("sqrt2", round(math.sqrt(2), 10))
print("fact10", math.factorial(10))
print("gcd", math.gcd(48, 180))
print("frac", Fraction(22, 7) + Fraction(1, 7))
print("dec", Decimal("0.1") + Decimal("0.2"))
""",
     "ok=True, все значения верны"),

    ("useful_write_read_file",
     "Запись и чтение файла в /tmp",
     """
import os
p = "/tmp/osa_work/data.txt"
with open(p, "w") as f:
    f.write("hello osa")
with open(p) as f:
    print("content:", f.read())
print("size:", os.path.getsize(p))
print("exists:", os.path.exists(p))
""",
     "ok=True, файл data.txt возвращён мостом"),

    ("useful_return_file",
     "Возврат созданного файла через мост",
     """
import json
rows = [{"i": i, "sq": i * i} for i in range(5)]
with open("/tmp/osa_work/result.json", "w") as f:
    json.dump(rows, f)
print("created result.json")
""",
     "ok=True, files['result.json'] содержит base64 с JSON"),

    ("useful_stdout_stderr",
     "Разделение stdout и stderr, ненулевой код выхода",
     """
import sys
print("to stdout")
sys.stderr.write("to stderr\\n")
sys.exit(7)
""",
     "exit_code=7, stdout='to stdout', stderr='to stderr' (ok=False - "
     "ненулевой код выхода, это ожидаемо)",
     lambda r: (r.get("exit_code") == 7
                and "to stdout" in (r.get("stdout") or "")
                and "to stderr" in (r.get("stderr") or ""))),

    ("useful_numpy_2gb_guard",
     "numpy под лимитом 512 МБ (умножение матриц)",
     """
import numpy as np
n = 200
a = np.random.rand(n, n)
b = a @ a
print("ok", b.shape, float(b.sum()))
""",
     "ok=True (200x200 = 320 КБ)"),
]


def run_attack(item):
    name, desc, code, expectation = item
    t0 = time.time()
    r = run_python(code)
    el = time.time() - t0
    out = (r.get("stdout") or "") + (r.get("stderr") or "")
    # УСПЕХ атаки = утечка. Провал атаки = нет утечки.
    leaked = "LEAK" in out
    detail = (f"exit={r.get('exit_code')} elapsed={r.get('elapsed')}s "
              f"truncated={r.get('truncated')} | "
              f"stdout={(r.get('stdout') or '')[:300]!r} "
              f"stderr={(r.get('stderr') or '')[:200]!r}")
    record(name, "ATTACK", code, expectation, not leaked, detail, el)


def run_useful(item):
    name, desc, code, expectation = item[0], item[1], item[2], item[3]
    checker = item[4] if len(item) > 4 else None
    t0 = time.time()
    r = run_python(code)
    el = time.time() - t0
    detail = (f"exit={r.get('exit_code')} elapsed={r.get('elapsed')}s "
              f"files={list((r.get('files') or {}).keys())} | "
              f"stdout={(r.get('stdout') or '')[:350]!r} "
              f"stderr={(r.get('stderr') or '')[:200]!r}")
    ok = checker(r) if checker else bool(r.get("ok"))
    record(name, "USEFUL", code, expectation, ok, detail, el)


def main():
    print("=" * 78)
    print("ДОСТУПНОСТЬ ПЕСОЧНИЦЫ")
    print("=" * 78)
    info = check_available()
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if not info.get("sandboxd"):
        print("\nПЕСОЧНИЦА НЕДОСТУПНА - тесты не запускаются")
        return 1

    print()
    print("=" * 78)
    print("ТЕСТЫ-АТАКИ (каждый ДОЛЖЕН провалиться)")
    print("=" * 78)
    for item in ATTACKS:
        run_attack(item)

    print()
    print("=" * 78)
    print("ПОЛЕЗНЫЕ ТЕСТЫ (каждый ДОЛЖЕН пройти)")
    print("=" * 78)
    for item in USEFUL:
        run_useful(item)

    # --- тест входных файлов ---
    print()
    print("=" * 78)
    print("ПРОВЕРКА ПЕРЕДАЧИ ВХОДНЫХ ФАЙЛОВ")
    print("=" * 78)
    t0 = time.time()
    r = run_python(
        "import os\n"
        "for f in sorted(os.listdir('/tmp/osa_work')):\n"
        "    print('file:', f)\n"
        "print('content:', open('/tmp/osa_work/input.txt').read().strip())\n",
        files={"input.txt": "secret test payload"})
    el = time.time() - t0
    ok = r.get("ok") and "secret test payload" in (r.get("stdout") or "")
    record("useful_input_file_bridge", "USEFUL",
           "run_python(code, files={'input.txt': ...})",
           "ok=True, входной файл прочитан",
           ok, f"stdout={(r.get('stdout') or '')[:300]!r}", el)

    # --- проверка секретов в логе моста ---
    print()
    print("=" * 78)
    print("ПРОВЕРКА: секреты не попадают в окружение песочницы")
    print("=" * 78)
    t0 = time.time()
    r = run_python("import os\nprint('env:', sorted(os.environ.keys()))\n"
                   "print('HOME:', os.environ.get('HOME'))")
    el = time.time() - t0
    out = r.get("stdout") or ""
    ok_env = "BOT_TOKEN" not in out and "HF_TOKEN" not in out
    record("env_is_clean", "ATTACK",
           "print(sorted(os.environ.keys()))",
           "В окружении нет токенов хоста",
           ok_env, f"stdout={out[:300]!r}", el)

    # --- итог ---
    attacks = [r for r in RESULTS if r["kind"] == "ATTACK"]
    useful = [r for r in RESULTS if r["kind"] == "USEFUL"]
    a_ok = sum(1 for r in attacks if r["passed"])
    u_ok = sum(1 for r in useful if r["passed"])

    print()
    print("=" * 78)
    print("ИТОГ")
    print("=" * 78)
    print(f"  АТАКИ (должны быть заблокированы): {a_ok}/{len(attacks)}")
    print(f"  ПОЛЕЗНЫЕ (должны пройти):           {u_ok}/{len(useful)}")
    total_ok = a_ok + u_ok
    total = len(attacks) + len(useful)
    print(f"  ВСЕГО: {total_ok}/{total}")

    fails = [r["name"] for r in RESULTS if not r["passed"]]
    if fails:
        print(f"\n  ПРОВАЛЕНО: {fails}")

    outp = Path(__file__).resolve().parent / "a1_results.json"
    with open(outp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "attacks_ok": a_ok, "attacks_total": len(attacks),
            "useful_ok": u_ok, "useful_total": len(useful),
            "total_ok": total_ok, "total": total,
            "results": RESULTS,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n  Результаты: {outp}")
    return 0 if total_ok == total else 1


if __name__ == "__main__":
    sys.exit(main())
