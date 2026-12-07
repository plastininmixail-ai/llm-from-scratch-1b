"""Диагностика web_search: почему DuckDuckGo не отдаёт результаты."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

print("=== 1. прямой вызов ddgs ===")
try:
    from ddgs import DDGS
    t0 = time.time()
    with DDGS(timeout=20) as d:
        rows = list(d.text("Python programming language", max_results=5))
    print(f"  результатов: {len(rows)} за {time.time()-t0:.1f}с")
    for r in rows[:3]:
        print("   -", str(r.get("title"))[:60], "|", str(r.get("href"))[:60])
except Exception as e:
    print(f"  FAIL {type(e).__name__}: {e}")

print()
print("=== 2. duckduckgo_search (старый API) ===")
try:
    from duckduckgo_search import DDGS as DDGS2
    t0 = time.time()
    with DDGS2(timeout=20) as d:
        rows = list(d.text("Python programming language", max_results=5))
    print(f"  результатов: {len(rows)} за {time.time()-t0:.1f}с")
except Exception as e:
    print(f"  FAIL {type(e).__name__}: {e}")

print()
print("=== 3. что реально доступно в сети ===")
import socket
for host in ["duckduckgo.com", "html.duckduckgo.com", "lite.duckduckgo.com",
             "api.duckduckgo.com", "bing.com", "www.bing.com",
             "search.brave.com", "www.google.com"]:
    try:
        a = socket.getaddrinfo(host, 443, socket.AF_INET6, socket.SOCK_STREAM)
        ips = sorted({i[4][0] for i in a})
        print(f"  {host:<26} AAAA={ips[:1]}")
    except Exception as e:
        print(f"  {host:<26} AAAA нет")

print()
print("=== 4. прямой HTTPS к lite.duckduckgo.com по IPv6 ===")
import ssl
import urllib.request
for host, path in [("lite.duckduckgo.com", "/lite/?q=python+programming"),
                   ("html.duckduckgo.com", "/html/?q=python+programming")]:
    try:
        res = socket.getaddrinfo(host, 443, socket.AF_INET6, socket.SOCK_STREAM)
        ip = res[0][4][0]
        ctx = ssl.create_default_context()
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.settimeout(20)
        s.connect((ip, 443, 0, 0))
        w = ctx.wrap_socket(s, server_hostname=host)
        w.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n"
                  f"User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64)\r\n"
                  f"Accept: text/html\r\nConnection: close\r\n\r\n".encode())
        buf = b""
        while len(buf) < 200000:
            try:
                c = w.recv(65536)
            except socket.timeout:
                break
            if not c:
                break
            buf += c
        w.close()
        head, _, body = buf.partition(b"\r\n\r\n")
        st = head.decode("latin-1", "replace").split("\r\n")[0]
        txt = body.decode("utf-8", "replace")
        print(f"  {host}: {st}  {len(body)} Б  "
              f"'result-link' x{txt.count('result-link')}")
    except Exception as e:
        print(f"  {host}: FAIL {type(e).__name__}: {str(e)[:60]}")
