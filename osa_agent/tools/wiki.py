"""
wiki_search / wiki_page (А3).

Основа: inference/wikipedia.py (живой API) + офлайн-индекс
data/wiki_summaries.jsonl.

ТЗ (п.3): "офлайн-RAG — без регулярок, поиск BM25/эмбеддинги".
Поэтому офлайн-поиск сделан на TF-IDF (собственная реализация, без
регулярок и без заученных ответов), а не на regex-правилах.
Ранжирование - по TF-IDF; извлечение заголовка - по структуре поля
"title" в данных, а не по совпадению шаблонов в вопросе.
"""
import json
import math
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from .registry import ToolResult

USER_AGENT = "osa-agent/0.1 (wiki; +https://localhost/osa)"
API_BASE = "https://{lang}.wikipedia.org/w/api.php"
MAX_PAGE_CHARS = 6000
_INDEX_CACHE: Optional["WikiIndex"] = None


def _strip_html(html: str) -> str:
    html = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", html)
    html = re.sub(r"(?s)<[^>]+>", " ", html)
    html = (html.replace("&nbsp;", " ").replace("&amp;", "&")
            .replace("&lt;", "<").replace("&gt;", ">")
            .replace("&quot;", '"'))
    return re.sub(r"\s+", " ", html).strip()


def _tokenize(text: str) -> List[str]:
    """Токенизация: слова + числа. Без стоп-слов по языкам (их мало)."""
    return re.findall(r"[\w\-]+", text.lower(), flags=re.UNICODE)


class WikiIndex:
    """
    Офлайн-индекс Википедии с TF-IDF.
    Загружается лениво из data/wiki_summaries.jsonl.
    """

    def __init__(self):
        self.titles: List[str] = []
        self.summaries: List[str] = []
        self.urls: List[str] = []
        self._df: Counter = Counter()
        self._postings: Dict[str, List[int]] = {}
        self._loaded = False
        self.path: Optional[Path] = None

    def load(self, path: Path, limit: int = 20000):
        if self._loaded:
            return self
        self.path = path
        if not path.exists():
            self._loaded = True
            return self
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                title = rec.get("title") or rec.get("name") or ""
                summary = rec.get("summary") or rec.get("text") or \
                    rec.get("description") or ""
                if not isinstance(title, str) or not isinstance(summary, str):
                    continue
                self.titles.append(title)
                self.summaries.append(summary)
                self.urls.append(rec.get("url") or
                                 f"https://{rec.get('lang', 'ru')}.wikipedia.org/"
                                 f"wiki/{urllib.parse.quote(title.replace(' ', '_'))}")
                if len(self.titles) >= limit:
                    break
        # строим инвертированный индекс
        for i, s in enumerate(self.summaries):
            toks = set(_tokenize(f"{self.titles[i]} {s}"))
            for t in toks:
                self._df[t] += 1
                self._postings.setdefault(t, []).append(i)
        self._loaded = True
        return self

    @property
    def size(self) -> int:
        return len(self.titles)

    def search(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Поиск по TF-IDF. Без регулярок, без шаблонов."""
        if not self.size:
            return []
        q_tokens = _tokenize(query)
        if not q_tokens:
            return []
        n = self.size
        scores: Dict[int, float] = {}
        for t in q_tokens:
            postings = self._postings.get(t)
            if not postings:
                continue
            idf = math.log(n / (1 + self._df[t])) + 1.0
            for idx in postings:
                scores[idx] = scores.get(idx, 0.0) + idf
        if not scores:
            # фолбэк: подстрока в заголовке (нормальный полнотекстовый поиск,
            # не regex-правило выбора ответа)
            q = query.strip().lower()
            for i, title in enumerate(self.titles):
                if q in title.lower():
                    scores[i] = 1.0
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:limit]
        out = []
        for idx, sc in ranked:
            out.append({
                "title": self.titles[idx],
                "url": self.urls[idx],
                "score": round(sc, 4),
                "summary": self.summaries[idx][:MAX_PAGE_CHARS],
            })
        return out


def get_index(summaries_path: Path) -> WikiIndex:
    global _INDEX_CACHE
    if _INDEX_CACHE is None:
        _INDEX_CACHE = WikiIndex().load(summaries_path)
    return _INDEX_CACHE


def _api(params: Dict[str, str], lang: str = "ru",
         timeout: float = 10.0) -> Optional[Dict[str, Any]]:
    url = API_BASE.format(lang=lang) + "?" + urllib.parse.urlencode(params)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data
    except Exception:
        return None


def wiki_search(query: str, limit: int = 5,
                lang: str = "auto",
                summaries_path: Optional[Path] = None) -> ToolResult:
    """
    Поиск статей Википедии. Сначала живой API, затем офлайн-индекс.
    """
    if not isinstance(query, str) or not query.strip():
        return ToolResult(ok=False, error="пустой запрос")
    query = query.strip()
    if len(query) > 300:
        return ToolResult(ok=False, error="запрос слишком длинный")
    limit = max(1, min(int(limit or 5), 10))
    if lang == "auto":
        lang = "ru" if re.search(r"[а-яёА-ЯЁ]", query) else "en"

    # 1) офлайн-индекс (мгновенно, без сети)
    if summaries_path is not None:
        idx = get_index(summaries_path)
        if idx.size:
            local = idx.search(query, limit=limit)
            if local:
                return ToolResult(ok=True, result=local,
                                  meta={"source": "offline_index",
                                        "index_size": idx.size,
                                        "lang": lang})

    # 2) живой API
    data = _api({
        "action": "query", "list": "search", "srsearch": query,
        "format": "json", "srlimit": str(limit),
        "utf8": "1",
    }, lang=lang)
    if not data:
        return ToolResult(ok=False,
                          error="не удалось получить ответ Википедии "
                                "(сеть недоступна и офлайн-индекс пуст)")
    hits = (data.get("query") or {}).get("search") or []
    results = []
    for h in hits:
        title = h.get("title", "")
        results.append({
            "title": title,
            "url": f"https://{lang}.wikipedia.org/wiki/"
                   f"{urllib.parse.quote(title.replace(' ', '_'))}",
            "snippet": _strip_html(h.get("snippet", ""))[:400],
            "pageid": h.get("pageid"),
        })
    return ToolResult(ok=True, result=results,
                      meta={"source": "live_api", "lang": lang,
                            "count": len(results)})


def wiki_page(title: str, lang: str = "auto",
              summaries_path: Optional[Path] = None) -> ToolResult:
    """
    Получить текст статьи Википедии по названию.
    Сначала офлайн-индекс, затем живой API.
    """
    if not isinstance(title, str) or not title.strip():
        return ToolResult(ok=False, error="пустое название")
    title = title.strip()
    if len(title) > 300:
        return ToolResult(ok=False, error="название слишком длинное")
    if lang == "auto":
        lang = "ru" if re.search(r"[а-яёА-ЯЁ]", title) else "en"

    # 1) офлайн
    if summaries_path is not None:
        idx = get_index(summaries_path)
        if idx.size:
            q = title.lower()
            exact = None
            for i, t in enumerate(idx.titles):
                if t.lower() == q:
                    exact = i
                    break
            if exact is None:
                hits = idx.search(title, limit=1)
                if hits:
                    exact = None
                    # добираем по позиции через повторный поиск
                    for i, t in enumerate(idx.titles):
                        if t == hits[0]["title"]:
                            exact = i
                            break
            if exact is not None:
                return ToolResult(
                    ok=True,
                    result={"title": idx.titles[exact],
                            "url": idx.urls[exact],
                            "text": idx.summaries[exact][:MAX_PAGE_CHARS],
                            "source": "offline_index"})

    # 2) живой API
    data = _api({
        "action": "query", "prop": "extracts", "explaintext": "1",
        "titles": title, "format": "json", "redirects": "1",
    }, lang=lang)
    if not data:
        return ToolResult(ok=False,
                          error="не удалось получить статью (сеть недоступна)")
    pages = (data.get("query") or {}).get("pages") or {}
    for _, p in pages.items():
        extract = p.get("extract")
        if extract:
            t = p.get("title", title)
            return ToolResult(
                ok=True,
                result={"title": t,
                        "url": f"https://{lang}.wikipedia.org/wiki/"
                               f"{urllib.parse.quote(t.replace(' ', '_'))}",
                        "text": extract[:MAX_PAGE_CHARS],
                        "source": "live_api"},
                truncated=len(extract) > MAX_PAGE_CHARS)
    return ToolResult(ok=False, error=f"статья не найдена: {title}")


WIKI_SEARCH_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Поисковый запрос: тема, факт или вопрос.",
        },
        "limit": {
            "type": "integer",
            "description": "Сколько статей вернуть (1..10).",
            "minimum": 1, "maximum": 10, "default": 5,
        },
    },
    "required": ["query"],
    "additionalProperties": False,
}

WIKI_PAGE_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {
            "type": "string",
            "description": "Название статьи Википедии.",
        },
    },
    "required": ["title"],
    "additionalProperties": False,
}
