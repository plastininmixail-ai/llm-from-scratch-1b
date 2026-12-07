"""Разбор HTML SearXNG и Bing по IPv6 - определить рабочий парсер."""
import re
import socket
import ssl
import urllib.parse


def get(host, path, timeout=25, maxb=600000):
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
                  f"Accept-Language: ru-RU,ru;q=0.9,en-US;q=0.8\r\n"
                  f"Connection: close\r\n\r\n".encode())
        buf = b""
        while len(buf) < maxb:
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
        return f"FAIL {type(e).__name__}", b""


q = urllib.parse.quote("python programming language")

print("=" * 88)
print("A. SearXNG HTML: структура результатов")
print("=" * 88)
st, body = get("searx.be", f"/search?q={q}&language=ru")
txt = body.decode("utf-8", "replace")
print("  status:", st, len(body), "Б")
# типичная разметка SearXNG: <article class="result">
arts = re.findall(r'<article class="result[^"]*">(.*?)</article>', txt, re.S)
print("  <article class=result>:", len(arts))
if arts:
    print("  --- фрагмент первой статьи ---")
    frag = re.sub(r"\s+", " ", arts[0])[:1200]
    print("  ", frag)
else:
    # ищем любые article
    any_art = re.findall(r"<article[^>]*>(.{0,400})", txt, re.S)
    print("  любых <article>:", len(any_art))
    for a in any_art[:2]:
        print("  ", re.sub(r"\s+", " ", a)[:400])

print()
print("=" * 88)
print("B. Bing HTML: что приходит")
print("=" * 88)
st, body = get("www.bing.com", f"/search?q={q}&count=10&setlang=ru")
btxt = body.decode("utf-8", "replace")
print("  status:", st, len(body), "Б")
for pat, name in [(r'<li class="b_algo"', "b_algo"),
                   (r'<h2><a', "h2>a"),
                   (r'class="b_title', "b_title"),
                   (r'captcha|Captcha|CAPTCHA', "captcha"),
                   (r'/search\?q=', "поисковая выдача")]:
    print(f"  {name:<20} {len(re.findall(pat, btxt))}")
m = re.search(r'<ol id="b_results".{0,1500}', btxt, re.S)
if m:
    print("  --- начало b_results ---")
    print("  ", re.sub(r"\s+", " ", m.group())[:1200])
else:
    print("  b_results не найден; первые 600 символов:")
    print("  ", re.sub(r"\s+", " ", btxt[:600]))
