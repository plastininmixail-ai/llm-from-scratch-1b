"""Проверка резервных поисковиков по IPv6: Bing, Brave, Mojeek, Startpage."""
import re
import socket
import ssl
import urllib.parse

CAND = [
    ("www.bing.com", "/search?q={q}&count=10",
     r'<h2><a href="([^"]+)"[^>]*>(.*?)</a>'),
    ("search.brave.com", "/search?q={q}",
     r'<a[^>]+href="(https?://[^"]+)"[^>]*class="[^"]*result-header[^"]*"'),
    ("www.mojeek.com", "/search?q={q}", r'<a[^>]+class="ob"[^>]+href="([^"]+)"'),
    ("search.marcia.cc", "/", r'x'),
    ("www.startpage.com", "/sp/search?query={q}", r'x'),
    ("searx.be", "/search?q={q}&format=json", r'x'),
    ("priv.au", "/search?q={q}", r'x'),
    ("baresearch.org", "/search?q={q}", r'x'),
]


def get(host, path, timeout=25):
    try:
        res = socket.getaddrinfo(host, 443, socket.AF_INET6, socket.SOCK_STREAM)
        ip = res[0][4][0]
    except Exception as e:
        return f"нет AAAA", b""
    try:
        ctx = ssl.create_default_context()
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((ip, 443, 0, 0))
        w = ctx.wrap_socket(s, server_hostname=host)
        w.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n"
                  f"User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  f"AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 "
                  f"Safari/537.36\r\nAccept: text/html,*/*\r\n"
                  f"Accept-Language: en-US,en;q=0.9\r\n"
                  f"Connection: close\r\n\r\n".encode())
        buf = b""
        while len(buf) < 800000:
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
        if b"chunked" in head.lower():
            out = b""
            rest = body
            while True:
                line, _, rest = rest.partition(b"\r\n")
                try:
                    n = int(line.strip().split(b";")[0], 16)
                except Exception:
                    break
                if n == 0:
                    break
                out += rest[:n]
                rest = rest[n + 2:]
            body = out
        return st, body
    except Exception as e:
        return f"FAIL {type(e).__name__}: {str(e)[:50]}", b""


q = urllib.parse.quote("python programming language")
for host, tmpl, pat in CAND:
    path = tmpl.replace("{q}", q)
    st, body = get(host, path)
    txt = body.decode("utf-8", "replace") if isinstance(body, bytes) else ""
    n = len(re.findall(pat, txt))
    print(f"  {host:<24} {st:<24} {len(body):>8} Б  совпадений={n}")
    if n:
        for m in list(re.finditer(pat, txt))[:3]:
            grp = m.groups()
            print(f"       -> {grp[1][:70] if len(grp)>1 else ''} | "
                  f"{grp[0][:80]}")
