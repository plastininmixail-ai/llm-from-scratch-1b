"""
web_search / fetch_page (А3) с SSRF-защитой.

Основа: inference/web_agent_v4.py. Переписано как инструменты;
в запрос уходит ТОЛЬКО текст поиска.

SSRF-защита (TZ_AGENT_v1 п.3): запрет loopback / частных / link-local
адресов для IPv4 И IPv6. Проверка выполняется:
  1) после DNS-резолва (все A/AAAA),
  2) ПОСЛЕ каждого редиректа (цель резолвится заново и проверяется).

Поисковые бэкенды (в порядке предпочтения):
  1. Bing  - доступен по IPv6, отдаёт нормальную выдачу
  2. SearXNG (searx.be) - доступен по IPv6
  3. ddgs (DuckDuckGo) - требует IPv4, в этой сети не работает,
     оставлен как резерв для обычных сетей

Никаких регулярок для выбора инструмента - выбор делает модель.
"""
import base64
import html as html_mod
import ipaddress
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .registry import ToolResult

USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
              "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 "
              "Safari/537.36")
DEFAULT_TIMEOUT = 12.0
MAX_PAGE_CHARS = 8000
MAX_SEARCH_RESULTS = 8


class BlockedAddress(Exception):
    """Адрес заблокирован политикой SSRF."""


def _ip_is_blocked(ip_str: str) -> bool:
    """Проверка одного IP-адреса против политики SSRF."""
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return True
    if ip.is_multicast or ip.is_reserved or ip.is_unspecified:
        return True
    if ip.version == 4:
        for net in ("100.64.0.0/10", "192.0.0.0/24", "198.18.0.0/15",
                    "192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24",
                    "169.254.0.0/16", "240.0.0.0/4"):
            if ip in ipaddress.ip_network(net):
                return True
    else:
        for net in ("fc00::/7", "fe80::/10", "::ffff:0:0/96",
                    "2001:db8::/32", "2002::/16", "64:ff9b::/96"):
            if ip in ipaddress.ip_network(net):
                return True
    return False


def resolve_and_check(host: str, port: int = 443) -> List[str]:
    """
    Резолв хоста и проверка ВСЕХ полученных адресов (fail-closed).
    """
    if not host:
        raise BlockedAddress("пустой хост")
    try:
        ipaddress.ip_address(host)
        addrs = [host]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
        except socket.gaierror as e:
            raise BlockedAddress(f"не удалось разрешить хост {host}: {e}")
        addrs = sorted({i[4][0] for i in infos})
    if not addrs:
        raise BlockedAddress(f"хост {host} не разрешился")
    for a in addrs:
        if _ip_is_blocked(a):
            raise BlockedAddress(
                f"адрес {a} (хост {host}) заблокирован политикой SSRF")
    return addrs


def _check_url(url: str) -> Tuple[str, int]:
    """Проверка URL: схема + хост (резолв + SSRF)."""
    p = urllib.parse.urlsplit(url)
    if p.scheme not in ("http", "https"):
        raise BlockedAddress(
            f"разрешена только схема http/https, получено: {p.scheme!r}")
    host = p.hostname
    if not host:
        raise BlockedAddress("в URL нет хоста")
    port = p.port or (443 if p.scheme == "https" else 80)
    resolve_and_check(host, port)
    return host, port


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Запрещаем автоматические редиректы - проверяем каждый вручную."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _http_get(url: str, timeout: float, headers: Dict[str, str],
              max_bytes: int = 600000) -> Tuple[Optional[str], bytes, Dict]:
    """GET с ручным следованием редиректам и SSRF-проверкой каждого."""
    current = url
    opener = urllib.request.build_opener(_NoRedirect)
    for _ in range(6):
        try:
            _check_url(current)
        except BlockedAddress as e:
            return f"SSRF: {e}", b"", {}
        try:
            req = urllib.request.Request(current, headers=headers)
            try:
                with opener.open(req, timeout=timeout) as r:
                    raw = r.read(max_bytes)
                    charset = r.headers.get_content_charset() or "utf-8"
                    return None, raw, {"status": r.status, "charset": charset,
                                       "url": current}
            except urllib.error.HTTPError as e:
                if e.code in (301, 302, 303, 307, 308):
                    loc = e.headers.get("Location")
                    if not loc:
                        return f"HTTP {e.code} (редирект без Location)", b"", {}
                    current = urllib.parse.urljoin(current, loc)
                    continue
                return f"HTTP {e.code}", b"", {}
        except Exception as e:
            return f"{type(e).__name__}: {e}", b"", {}
    return "слишком много редиректов", b"", {}


def _strip_html(doc: str) -> str:
    doc = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", doc)
    doc = re.sub(r"(?s)<!--.*?-->", " ", doc)
    doc = re.sub(r"(?s)<[^>]+>", " ", doc)
    doc = (doc.replace("&nbsp;", " ").replace("&amp;", "&")
           .replace("&lt;", "<").replace("&gt;", ">")
           .replace("&quot;", '"').replace("&#39;", "'")
           .replace("&laquo;", "\u00ab").replace("&raquo;", "\u00bb"))
    return re.sub(r"[ \t\r\f\v]+", " ", doc)


# ---------------------------------------------------------------- поиск
def _decode_bing_url(url: str) -> Optional[str]:
    """
    Bing отдаёт ссылки-редиректы вида /ck/a?...&u=a1<base64url>.
    Декодируем в настоящий URL. Если не получилось - берём <cite>.
    """
    if "/ck/a" not in url:
        return url
    try:
        qs = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        raw = (qs.get("u") or [""])[0]
        if not raw:
            return None
        if raw.startswith("a1"):
            raw = raw[2:]
        raw = urllib.parse.unquote(raw)
        pad = "=" * (-len(raw) % 4)
        dec = base64.urlsafe_b64decode(raw + pad).decode("utf-8", "replace")
        if dec.startswith("http"):
            return dec
    except Exception:
        pass
    return None


def _search_bing(query: str, max_results: int,
                 timeout: float) -> List[Dict[str, Any]]:
    """Bing: работает по IPv6."""
    url = ("https://www.bing.com/search?q=" + urllib.parse.quote(query) +
           f"&count={max_results * 2}")
    err, raw, _ = _http_get(url, timeout, {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,*/*",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8",
    })
    if err:
        raise RuntimeError(err)
    doc = raw.decode("utf-8", "replace")
    out = []
    for block in re.findall(r'<li class="b_algo".*?</li>', doc, re.S):
        m = re.search(r'<h2>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not m:
            continue
        href = html_mod.unescape(m.group(1))
        title = _strip_html(m.group(2)).strip()
        if not title:
            continue
        # 1) декодируем редирект Bing
        real = _decode_bing_url(href)
        # 2) иначе берём <cite>
        if not real:
            cite = re.search(r"<cite[^>]*>(.*?)</cite>", block, re.S)
            if cite:
                real = _strip_html(cite.group(1)).strip()
                real = re.sub(r"\s*›\s*.*$", "", real).strip()
        if not real or not real.startswith("http"):
            continue
        sn = re.search(r'<p[^>]*>(.*?)</p>', block, re.S)
        snippet = _strip_html(sn.group(1)).strip()[:400] if sn else ""
        out.append({"title": title, "url": real, "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


def _search_searxng(query: str, max_results: int,
                    timeout: float) -> List[Dict[str, Any]]:
    """SearXNG (searx.be) - работает по IPv6."""
    url = ("https://searx.be/search?q=" + urllib.parse.quote(query) +
           f"&language=ru&safesearch=0")
    err, raw, _ = _http_get(url, timeout, {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,*/*",
    })
    if err:
        raise RuntimeError(err)
    doc = raw.decode("utf-8", "replace")
    out = []
    for block in re.findall(r'<article class="result[^"]*">(.*?)</article>',
                            doc, re.S):
        m = re.search(r'<a[^>]+href="(https?://[^"]+)"[^>]*>(.*?)</a>',
                      block, re.S)
        if not m:
            continue
        title = _strip_html(m.group(2)).strip()
        sn = re.search(r'<p[^>]*class="content"[^>]*>(.*?)</p>', block, re.S)
        snippet = _strip_html(sn.group(1)).strip()[:400] if sn else ""
        out.append({"title": title, "url": html_mod.unescape(m.group(1)),
                    "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


def _search_ddgs(query: str, max_results: int,
                 timeout: float) -> List[Dict[str, Any]]:
    """DuckDuckGo через ddgs (требует IPv4 - резерв для обычных сетей)."""
    try:
        from ddgs import DDGS
    except Exception:
        from duckduckgo_search import DDGS  # type: ignore
    with DDGS(timeout=int(timeout)) as ddgs:
        rows = list(ddgs.text(query, max_results=max_results))
    out = []
    for r in rows:
        out.append({"title": r.get("title", ""),
                    "url": r.get("href", "") or r.get("url", ""),
                    "snippet": (r.get("body", "") or "")[:400]})
    return out[:max_results]


_SEARCH_BACKENDS = [
    ("bing", _search_bing),
    ("searxng", _search_searxng),
    ("ddgs", _search_ddgs),
]


def web_search(query: str, max_results: int = 5) -> ToolResult:
    """
    Поиск в интернете. В запрос уходит ТОЛЬКО текст поиска.
    Возвращает список источников (title, url, snippet).
    """
    if not isinstance(query, str) or not query.strip():
        return ToolResult(ok=False, error="пустой запрос")
    query = query.strip()
    if len(query) > 500:
        return ToolResult(ok=False, error="запрос слишком длинный (лимит 500)")
    max_results = max(1, min(int(max_results or 5), 15))

    errors = []
    for name, fn in _SEARCH_BACKENDS:
        try:
            t0 = time.time()
            results = fn(query, max_results, DEFAULT_TIMEOUT)
            if results:
                return ToolResult(ok=True, result=results,
                                  meta={"query": query, "backend": name,
                                        "count": len(results),
                                        "duration_ms":
                                            round((time.time() - t0) * 1000)})
            errors.append(f"{name}: пусто")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}")
    return ToolResult(ok=False,
                      error="поиск не удался. " + " | ".join(errors[:3]),
                      meta={"query": query})


def fetch_page(url: str, max_chars: int = 4000,
               timeout: float = DEFAULT_TIMEOUT) -> ToolResult:
    """
    Загрузить страницу и вернуть её текст.
    Каждый редирект проверяется на SSRF заново.
    """
    if not isinstance(url, str) or not url.strip():
        return ToolResult(ok=False, error="пустой url")
    url = url.strip()
    if len(url) > 2000:
        return ToolResult(ok=False, error="url слишком длинный")
    err, raw, meta = _http_get(url, timeout, {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,text/plain,*/*",
        "Accept-Encoding": "identity",
    })
    if err:
        return ToolResult(ok=False, error=err,
                          meta={"url": url})
    charset = meta.get("charset", "utf-8")
    text = _strip_html(raw.decode(charset, errors="replace")).strip()
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]
    return ToolResult(ok=True, result=text, truncated=truncated,
                      meta={"url": meta.get("url", url),
                            "status": meta.get("status")})


WEB_SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Поисковый запрос на естественном языке.",
        },
        "max_results": {
            "type": "integer",
            "description": "Сколько результатов вернуть (1..15).",
            "minimum": 1, "maximum": 15, "default": 5,
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

FETCH_PAGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "url": {
            "type": "string",
            "description": ("URL страницы для загрузки. Только http/https, "
                            "адреса внутренней сети запрещены."),
        },
        "max_chars": {
            "type": "integer",
            "description": "Сколько символов текста вернуть (500..20000).",
            "minimum": 500, "maximum": 20000, "default": 4000,
        },
    },
    "required": ["url"],
    "additionalProperties": False,
}
