"""Диагностика: декодирование Bing-редиректов bing.com/ck/a в реальный URL."""
import base64
import re
import urllib.parse

# типичный вид: https://www.bing.com/ck/a?!&&p=...&u=a1aHR0cHM6Ly8vcHl0aG9uLm9yZy8
SAMPLE = ("https://www.bing.com/ck/a?!&&p=28cacd8e509b5fb794efe70d47e76449"
          "c8dbe1a3f7c8e0e2b8f0e2b8f0e2b8f0e2b8f0e2b8f0e2b8f0e2b8f0e2b8f0"
          "&ntb=1&u=a1aHR0cHM6Ly93d3cucHl0aG9uLm9yZy8")


def decode_bing(u: str):
    p = urllib.parse.urlsplit(u)
    qs = urllib.parse.parse_qs(p.query)
    raw = qs.get("u", [""])[0]
    if not raw:
        return None
    if raw.startswith("a1"):
        raw = raw[2:]
    raw = urllib.parse.unquote(raw)
    pad = "=" * (-len(raw) % 4)
    try:
        dec = base64.urlsafe_b64decode(raw + pad)
        s = dec.decode("utf-8", "replace")
        if s.startswith("http"):
            return s
    except Exception as e:
        return f"ERR {e}"
    return None


print("=== 1. синтетический пример ===")
print("  ", decode_bing(SAMPLE))

print()
print("=== 2. реальные ссылки из Bing ===")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from osa_agent.tools.web import _http_get, USER_AGENT

err, raw, _ = _http_get(
    "https://www.bing.com/search?q=python+programming&count=10",
    12, {"User-Agent": USER_AGENT, "Accept": "text/html,*/*"})
print("  status:", err)
doc = raw.decode("utf-8", "replace")
n = 0
for block in re.findall(r'<li class="b_algo".*?</li>', doc, re.S):
    m = re.search(r'<h2>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
    if not m:
        continue
    href = m.group(1)
    dec = decode_bing(href)
    n += 1
    print(f"  [{n}] raw   : {href[:110]}")
    print(f"      decoded: {dec}")
    # ищем cite-элемент с реальным URL
    cite = re.search(r'<cite[^>]*>(.*?)</cite>', block, re.S)
    if cite:
        print(f"      cite   : {re.sub(r'<[^>]+>','',cite.group(1)).strip()[:90]}")
    if n >= 5:
        break
