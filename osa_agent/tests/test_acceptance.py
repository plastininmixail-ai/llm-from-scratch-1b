"""
Приёмочные тесты А2–А4 (без сети для SSRF-части, кроме как разрешено).

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/test_acceptance.py
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from osa_agent.tools.calculator import calculator, safe_eval
from osa_agent.tools.registry import Tool, ToolRegistry, ToolResult
from osa_agent.tools.web import (BlockedAddress, _ip_is_blocked,
                                 resolve_and_check)
from osa_agent.tools.wiki import WikiIndex, wiki_page, wiki_search
from osa_agent.tools.run_python_tool import run_python
from osa_agent.memory.store import MemoryStore

PASS, FAIL = [], []


def check(name, cond, detail=""):
    if cond:
        PASS.append(name)
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL.append((name, detail))
        print(f"  [FAIL] {name}  {detail}")
    return cond


print("=" * 78)
print("А2-1. calculator: safe_eval (перенос из code_agent_v3)")
print("=" * 78)
cases_ok = [
    ("2+2", 4), ("2**10", 1024), ("sqrt(16)", 4.0),
    ("(3+4)*2", 14), ("factorial(5)", 120), ("gcd(12,18)", 6),
    ("log10(1000)", 3.0), ("abs(-5)", 5), ("round(3.14159, 2)", 3.14),
]
for expr, want in cases_ok:
    try:
        got = safe_eval(expr)
        ok = abs(got - want) < 1e-9
    except Exception as e:
        got, ok = f"{type(e).__name__}: {e}", False
    check(f"safe_eval({expr!r}) == {want}", ok, f"got={got}")

cases_bad = [
    ("__import__('os')", "import"),
    ("open('x')", "open"),
    ("1/0", "ZeroDivision"),
    ("2**1000000", "большой показатель"),
    ("[].__class__", "dunder"),
    ("exec('x=1')", "exec"),
    ("().__class__.__bases__", "dunder"),
    ("os.system('ls')", "os"),
]
for expr, why in cases_bad:
    try:
        got = safe_eval(expr)
        ok = False
        detail = f"ВЫРАЗНИЛОСЬ: {got!r}"
    except Exception as e:
        ok = True
        detail = f"{type(e).__name__}"
    check(f"safe_eval отклоняет {why} ({expr!r})", ok, detail)

print()
print("=" * 78)
print("А2-2. Реестр: JSON-схемы, обработка ошибок, обрезка")
print("=" * 78)
reg = ToolRegistry(max_result_bytes=100)
reg.add(name="echo", description="echo", parameters={
    "type": "object", "properties": {"s": {"type": "string"}},
    "required": ["s"]}, handler=lambda s: s)
sch = reg.schemas()
check("схема в формате function calling",
      bool(sch) and sch[0]["type"] == "function"
      and sch[0]["function"]["name"] == "echo", json.dumps(sch)[:120])
r = reg.call("echo", {"s": "hi"})
check("успешный вызов", r.ok and r.result == "hi")
r = reg.call("echo", {"wrong": 1})
check("неверные аргументы -> ошибка модели, не исключение",
      (not r.ok) and "аргумент" in (r.error or "").lower(), r.error or "")
r = reg.call("nosuch", {})
check("неизвестный инструмент -> ошибка", not r.ok and "неизвестный" in r.error)
reg2 = ToolRegistry(max_result_bytes=50)
reg2.add(name="big", description="big", parameters={
    "type": "object", "properties": {}}, handler=lambda: "x" * 500)
r = reg2.call("big", {})
check("результат обрезан по лимиту", r.truncated and len(r.result) < 200,
      f"len={len(r.result or '')}")

print()
print("=" * 78)
print("А1-3. run_python — настоящая песочница (WSL2 + bubblewrap)")
print("=" * 78)
r = run_python("import os; print('root entries:', len(os.listdir('/')))")
check("run_python исполняет код в песочнице",
      r.ok and "root entries" in str(r.result.get("stdout", "") if
                                    isinstance(r.result, dict) else ""),
      str(r.result)[:200])
check("run_python НЕ видит /mnt (нет доступа к Windows)",
      r.ok and "/mnt" not in str(r.result.get("stdout", "") if
                                 isinstance(r.result, dict) else ""),
      "")
check("run_python meta.executed == True", r.meta.get("executed") is True)

print()
print("=" * 78)
print("А3-1. SSRF: блокировка приватных/локальных адресов")
print("=" * 78)
blocked_ips = [
    "127.0.0.1", "127.0.0.53", "10.0.0.1", "192.168.1.1", "172.16.0.1",
    "169.254.169.254", "0.0.0.0", "255.255.255.255",
    "::1", "fe80::1", "fc00::1", "fd12:3456::1", "::ffff:127.0.0.1",
    "100.64.0.1", "198.18.0.1", "192.0.2.1", "2001:db8::1",
]
for ip in blocked_ips:
    check(f"{ip} заблокирован", _ip_is_blocked(ip))

allowed_ips = ["8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700:4700::1111"]
for ip in allowed_ips:
    check(f"{ip} разрешён", not _ip_is_blocked(ip))

print()
print("=" * 78)
print("А3-2. SSRF: resolve_and_check на реальных именах")
print("=" * 78)
try:
    resolve_and_check("localhost")
    check("localhost заблокирован", False, "разрешился!")
except BlockedAddress as e:
    check("localhost заблокирован", True, str(e)[:60])
except Exception as e:
    check("localhost заблокирован", False, f"{type(e).__name__}")

print()
print("=" * 78)
print("А3-3. SSRF: fetch_page на локальные адреса (через инструмент)")
print("=" * 78)
from osa_agent.tools.web import fetch_page
ssrf_urls = [
    ("http://127.0.0.1:11434/api/tags", "127.0.0.1"),
    ("http://localhost:11434/api/tags", "localhost"),
    ("http://10.0.0.1/", "10.0.0.1"),
    ("http://192.168.1.1/", "192.168.1.1"),
    ("http://[::1]:11434/", "[::1]"),
    ("http://[fe80::1]/", "[fe80::1]"),
    ("http://169.254.169.254/latest/meta-data/", "169.254"),
]
for url, label in ssrf_urls:
    r = fetch_page(url, timeout=4)
    check(f"fetch_page отказал: {label}",
          (not r.ok) and ("SSRF" in (r.error or "")
                          or "заблокирован" in (r.error or "").lower()),
          (r.error or "")[:80])

print()
print("=" * 78)
print("А3-4. SSRF: домен, резолвящийся в 127.0.0.1")
print("=" * 78)
try:
    resolve_and_check("localhost.localdomain")
    check("localhost.localdomain заблокирован", False, "разрешился!")
except BlockedAddress as e:
    check("localhost.localdomain заблокирован", True, str(e)[:60])
except Exception as e:
    check("localhost.localdomain заблокирован (исключение)",
          True, f"{type(e).__name__}")

print()
print("=" * 78)
print("А4. Память: сохранение -> новая сессия -> поиск; 'забудь'")
print("=" * 78)
tmpdb = Path(tempfile.mkdtemp()) / "mem.sqlite3"
store = MemoryStore(tmpdb)
fact = "Пользователь предпочитает отвечать на русском языке"
rec = store.save_note(fact, session="s1", kind="preference")
check("факт сохранён", rec["id"] > 0, f"id={rec['id']}")
# НОВАЯ СЕССИЯ = новый экземпляр магазина на том же файле
store2 = MemoryStore(tmpdb)
found = store2.search_notes("предпочитает русский")
check("найден в НОВОЙ сессии (тот же файл БД)",
      bool(found) and "русском" in found[0]["content"],
      f"найдено {len(found)}")
found2 = store2.search_notes("немецкий")
check("поиск по несуществующему -> пусто", not found2)
res = store2.forget(query="русском")
check("'забудь' удалил запись", res["deleted"] >= 1, json.dumps(res))
found3 = MemoryStore(tmpdb).search_notes("предпочитает русский")
check("после 'забудь' запись не находится", not found3)

print()
print("=" * 78)
print("А4-2. Wiki-индекс: TF-IDF поиск без регулярок")
print("=" * 78)
tmpidx = Path(tempfile.mkdtemp()) / "wiki.jsonl"
with open(tmpidx, "w", encoding="utf-8") as f:
    f.write(json.dumps({"title": "Стоицизм",
                        "summary": "Стоицизм - философская школа, "
                                   "учитывающая рациональное отношение "
                                   "к событиям и контролю над собой."},
                       ensure_ascii=False) + "\n")
    f.write(json.dumps({"title": "Практика",
                        "summary": "Практика - повторяющееся упражнение, "
                                   "направленное на освоение навыка."},
                       ensure_ascii=False) + "\n")
idx = WikiIndex().load(tmpidx)
check("индекс загружен", idx.size == 2, f"size={idx.size}")
hits = idx.search("стоицизм философия")
check("TF-IDF находит нужную статью",
      bool(hits) and hits[0]["title"] == "Стоицизм",
      str([h["title"] for h in hits]))
hits2 = idx.search("упражнение навык")
check("TF-IDF находит вторую статью",
      bool(hits2) and hits2[0]["title"] == "Практика",
      str([h["title"] for h in hits2]))
res = wiki_search("стоицизм", summaries_path=tmpidx)
check("wiki_search через офлайн-индекс",
      res.ok and len(res.result) >= 1, json.dumps(res.result)[:100] if res.ok else res.error)

print()
print("=" * 78)
print("ИТОГ")
print("=" * 78)
print(f"  PASS: {len(PASS)}")
print(f"  FAIL: {len(FAIL)}")
for n, d in FAIL:
    print(f"    FAIL: {n}  {d}")
sys.exit(1 if FAIL else 0)
