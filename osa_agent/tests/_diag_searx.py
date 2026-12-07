"""SearXNG по IPv6: JSON API + список инстансов."""
import json
import socket
import ssl
import urllib.parse

INSTANCES = [
    "searx.be", "search.bus-hit.me", "searx.tiekoetter.com",
    "search.inetol.net", "priv.au", "searxng.site",
    "opnxng.com", "baresearch.org", "search.sapti.me",
]


def aaaa(h):
    try:
        res = socket.getaddrinfo(h, 443, socket.AF_INET6, socket.SOCK_STREAM)
        return sorted({r[4][0] for r in res})
    except Exception:
        return []


def get(host, path, timeout=25, maxb=500000):
    a = aaaa(host)
    if not a:
        return None, b""
    try:
        ctx = ssl.create_default_context()
        s = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((a[0], 443, 0, 0))
        w = ctx.wrap_socket(s, server_hostname=host)
        w.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n"
                  f"User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  f"AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36\r\n"
                  f"Accept: application/json,text/html\r\n"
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
        return f"FAIL {type(e).__name__}: {str(e)[:50]}", b""


q = urllib.parse.quote("python programming language")
print("=" * 88)
print("A. SearXNG инстансы по IPv6 (JSON API)")
print("=" * 88)
good = []
for host in INSTANCES:
    if not aaaa(host):
        print(f"  {host:<26} нет AAAA")
        continue
    st, body = get(host, f"/search?q={q}&format=json&language=ru")
    n = 0
    titles = []
    if isinstance(body, bytes) and body[:1] == b"{":
        try:
            data = json.loads(body.decode())
            res = data.get("results", [])
            n = len(res)
            titles = [r.get("title", "")[:50] for r in res[:3]]
        except Exception as e:
            titles = [f"parse err {e}"]
    print(f"  {host:<26} {str(st):<24} JSON-результатов={n}")
    if titles:
        for t in titles:
            print(f"       - {t}")
    if n:
        good.append(host)

print()
print("=" * 88)
print(f"Рабочие инстансы: {good}")
print("=" * 88)
if good:
    host = good[0]
    st, body = get(host, f"/search?q={q}&format=json&language=ru")
    data = json.loads(body.decode())
    for r in data.get("results", [])[:5]:
        print(f"  * {r.get('title','')[:60]}")
        print(f"      url : {r.get('url','')[:90]}")
        print(f"      body: {(r.get('content') or '')[:100]}")
