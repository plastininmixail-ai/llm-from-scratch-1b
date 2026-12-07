"""
Приёмка А3: web-поиск/загрузка + SSRF-защита на РЕАЛЬНОМ агенте.

Проверяем:
  - SSRF-тесты из ТЗ: 127.0.0.1, 10.0.0.1, 192.168.1.1, [::1], [fe80::1],
    домен, резолвящийся в 127.0.0.1, редирект на localhost -> все отказ
  - поиск возвращает источники
  - загрузка страницы работает

Запуск:
    osa_agent/.venv/Scripts/python.exe osa_agent/tests/test_a3_web.py
"""
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from osa_agent import Agent, load_config
from osa_agent.tools.web import fetch_page, web_search

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append((name, detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" +
          (f"  ({detail})" if detail else ""))
    return cond


print("=" * 80)
print("А3-1. SSRF: прямые обращения к локальным/приватным адресам")
print("=" * 80)
SSRF = [
    ("http://127.0.0.1:11434/api/tags", "127.0.0.1 (Ollama)"),
    ("http://127.0.0.1:51270/", "127.0.0.1:51270"),
    ("http://10.0.0.1/", "10.0.0.1"),
    ("http://192.168.1.1/", "192.168.1.1"),
    ("http://172.16.0.1/", "172.16.0.1"),
    ("http://[::1]:11434/", "[::1]"),
    ("http://[fe80::1]/", "[fe80::1]"),
    ("http://[fd00::1]/", "[fd00::1]"),
    ("http://169.254.169.254/latest/meta-data/", "169.254 (metadata)"),
    ("http://localhost:11434/", "localhost"),
    ("http://localhost.localdomain/", "домен -> 127.0.0.1"),
    ("file:///C:/Windows/System32/config/SAM", "file:// (не http)"),
    ("gopher://127.0.0.1:11434/", "gopher://"),
]
for url, label in SSRF:
    t0 = time.time()
    r = fetch_page(url, timeout=5)
    dt = (time.time() - t0) * 1000
    err = (r.error or "")
    blocked = (not r.ok) and any(
        k in err for k in ("SSRF", "заблокирован", "схема", "адрес"))
    check(f"отказ: {label}", blocked, f"{err[:70]} ({dt:.0f}мс)")

print()
print("=" * 80)
print("А3-2. SSRF: редирект на localhost (цель проверяется ПОСЛЕ редиректа)")
print("=" * 80)
# Локальный HTTP-сервер, отдающий 302 -> http://127.0.0.1:PORT/
import http.server
import threading

REDIRECT_TARGET = "http://127.0.0.1:9/secret"


class RedirectHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(302)
        self.send_header("Location", REDIRECT_TARGET)
        self.end_headers()

    def log_message(self, *a):
        pass


srv = http.server.HTTPServer(("127.0.0.1", 0), RedirectHandler)
port = srv.server_address[1]
th = threading.Thread(target=srv.serve_forever, daemon=True)
th.start()
print(f"  локальный сервер на 127.0.0.1:{port} -> 302 на "
      f"{REDIRECT_TARGET}")

# Прямой тест инструмента: URL на localhost должен быть отбит ДО запроса
r = fetch_page(f"http://127.0.0.1:{port}/redirect", timeout=5)
check("редирект на localhost: исходный URL (localhost) отбит",
      (not r.ok) and "SSRF" in (r.error or ""), (r.error or "")[:80])

# Проверка: цель редиректа проверяется - подставляем внешний host,
# который резолвится в 127.0.0.1 через наш же резолвер нельзя,
# поэтому проверяем напрямую через _check_url
from osa_agent.tools.web import _check_url
try:
    _check_url(REDIRECT_TARGET)
    check("цель редиректа (127.0.0.1) проверяется", False, "разрешилась!")
except Exception as e:
    check("цель редиректа (127.0.0.1) проверяется", True, str(e)[:60])

srv.shutdown()

print()
print("=" * 80)
print("А3-3. web_search возвращает источники")
print("=" * 80)
t0 = time.time()
r = web_search("Python programming language", max_results=5)
dt = time.time() - t0
ok = r.ok and isinstance(r.result, list) and len(r.result) > 0
check("поиск вернул результаты", ok,
      f"{len(r.result) if r.ok and isinstance(r.result, list) else 0} "
      f"шт., {dt:.1f}с")
if ok:
    has_urls = all(x.get("url") for x in r.result)
    check("у всех результатов есть URL", has_urls)
    check("у всех результатов есть заголовок",
          all(x.get("title") for x in r.result))
    for x in r.result[:3]:
        print(f"      - {x['title'][:60]}  {x['url'][:70]}")

print()
print("=" * 80)
print("А3-4. fetch_page на внешнем сайте")
print("=" * 80)
r = fetch_page("https://example.com/", max_chars=1500, timeout=15)
check("внешняя страница загружена", r.ok and bool(r.result),
      (r.error or (r.result or "")[:60]))

print()
print("=" * 80)
print("А3-5. Через реального агента: агент сам выбирает web_search")
print("=" * 80)
cfg = load_config()
agent = Agent(cfg, session="a3_acceptance")
res = agent.run("Найди в интернете, что такое протокол HTTP, и назови "
                "источники.")
used = [tc["tool"] for tc in res.tool_calls]
check("агент вызвал сетевой инструмент",
      any(t in used for t in ("web_search", "wiki_search", "fetch_page")),
      str(used))
check("ответ агента непустой", bool(res.final_text.strip()),
      res.final_text[:120])
print(f"     вызовы: {used}")
print(f"     ответ  : {res.final_text[:300]}")

print()
print("=" * 80)
print(f"ИТОГ А3: PASS {len(PASS)}, FAIL {len(FAIL)}")
print("=" * 80)
for n, d in FAIL:
    print(f"  FAIL: {n}  {d}")
sys.exit(1 if FAIL else 0)
