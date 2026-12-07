"""
Память (А4): SQLite + FTS5.

Хранимое:
  - notes: факты, которые модель сохраняет сама через memory_save
  - conversations: история диалогов по чату

Требования ТЗ (п.5):
  - полнотекстовый поиск (FTS5); эмбеддинги - позже
  - память не содержит секретов
  - есть команда пользователя "забудь"

Реализация поиска:
  - в FTS5 индексируется СТЕММИРОВАННЫЙ текст (лёгкий русский стеммер)
  - запрос тоже стеммируется, токены соединяются через OR
    (FTS5 по умолчанию делает AND, что ломает русские словоформы:
     "русский" != "русском")
  - если FTS ничего не нашла - мягкий фолбэк на LIKE по оригиналу
"""
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_lock = threading.RLock()

# Частые русские окончания (от длинных к коротким)
_SUFFIXES = (
    "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими",
    "ах", "ях", "ой", "ей", "ый", "ий", "ая", "яя", "ое", "ее", "ые",
    "ие", "ам", "ям", "ом", "ем", "ум", "юм", "ешь", "ете", "ишь",
    "ите", "ла", "ло", "ли", "ны", "ть", "ся", "сь", "ет", "ют", "ут",
    "ит", "ат", "ят", "ешь", "ем", "им", "ым", "го", "ов", "ев", "ью",
    "ие", "ия", "ой", "ем", "ий", "ый",
)


def _stem(word: str) -> str:
    """Лёгкий русский стеммер: срезает частые окончания."""
    w = word.lower()
    if len(w) <= 4:
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def _stem_text(text: str) -> str:
    toks = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
    return " ".join(_stem(t) for t in toks)


def _fts_query(text: str) -> str:
    """Строит FTS5-запрос: токены через OR, каждый в кавычках."""
    toks = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
    seen = []
    for t in toks:
        s = _stem(t)
        if s and s not in seen:
            seen.append(s)
    if not seen:
        return ""
    return " OR ".join(f'"{s}"' for s in seen[:16])


SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    created   REAL NOT NULL,
    session   TEXT,
    kind      TEXT NOT NULL DEFAULT 'fact',
    content   TEXT NOT NULL,
    meta      TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
    stemmed,
    tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS conversations (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    session   TEXT NOT NULL,
    ts        REAL NOT NULL,
    role      TEXT NOT NULL,
    content   TEXT NOT NULL,
    meta      TEXT
);

CREATE INDEX IF NOT EXISTS conv_session ON conversations(session, ts);
"""


class MemoryStore:
    """Хранилище памяти агента."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    def _conn(self):
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # ---------- заметки ----------
    def save_note(self, content: str, session: Optional[str] = None,
                  kind: str = "fact",
                  meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise ValueError("пустой факт")
        if len(content) > 8000:
            content = content[:8000]
        ts = time.time()
        with _lock, self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO notes(created, session, kind, content, meta) "
                "VALUES (?,?,?,?,?)",
                (ts, session, kind, content,
                 json.dumps(meta or {}, ensure_ascii=False)))
            note_id = cur.lastrowid
            conn.execute(
                "INSERT INTO notes_fts(rowid, stemmed) VALUES (?,?)",
                (note_id, _stem_text(content)))
        return {"id": note_id, "content": content, "kind": kind,
                "session": session, "created": ts}

    def update_note(self, note_id: int, content: str) -> Dict[str, Any]:
        content = (content or "").strip()
        if not content:
            raise ValueError("пустой факт")
        with _lock, self._conn() as conn:
            conn.execute("UPDATE notes SET content=? WHERE id=?",
                         (content, int(note_id)))
            conn.execute("DELETE FROM notes_fts WHERE rowid=?", (int(note_id),))
            conn.execute("INSERT INTO notes_fts(rowid, stemmed) VALUES (?,?)",
                         (int(note_id), _stem_text(content)))
        return {"id": int(note_id), "content": content}

    def search_notes(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        limit = max(1, min(int(limit or 5), 50))
        match = _fts_query(query)
        rows = []
        if match:
            try:
                with _lock, self._conn() as conn:
                    rows = conn.execute(
                        "SELECT n.id, n.content, n.kind, n.session, n.created, "
                        "       bm25(notes_fts) AS score "
                        "FROM notes_fts f JOIN notes n ON n.id = f.rowid "
                        "WHERE notes_fts MATCH ? "
                        "ORDER BY score LIMIT ?",
                        (match, limit)).fetchall()
            except sqlite3.OperationalError:
                rows = []
        if not rows:
            # фолбэк: подстрока по оригиналу (по любому токену запроса)
            toks = [t for t in re.findall(r"[\w]+", query.lower()) if len(t) > 2]
            if toks:
                where = " OR ".join("content LIKE ?" for _ in toks)
                params = [f"%{t}%" for t in toks] + [limit]
                with _lock, self._conn() as conn:
                    rows = conn.execute(
                        f"SELECT id, content, kind, session, created, "
                        f"0 AS score FROM notes WHERE {where} "
                        f"ORDER BY created DESC LIMIT ?", params).fetchall()
        return [dict(r) for r in rows]

    def forget(self, note_id: Optional[int] = None,
               query: Optional[str] = None) -> Dict[str, Any]:
        """
        «Забудь»: удалить по id или по текстовому запросу.

        query="*" (или "всё"/"all") означает «удалить все записи» -
        модель часто формулирует «забудь всё» именно так. Без этой
        обработки запрос разбирался на пустые токены и удалял 0 записей,
        то есть «забудь» молча не срабатывал.
        """
        q = (query or "").strip()
        if q.lower() in ("*", "all", "всё", "все", "everything", "*.*"):
            query = None
        with _lock, self._conn() as conn:
            if note_id is not None:
                ids = [int(note_id)]
            elif query:
                toks = [t for t in re.findall(r"[\w]+", query.lower())
                        if len(t) > 2]
                if toks:
                    where = " OR ".join("content LIKE ?" for _ in toks)
                    ids = [r[0] for r in conn.execute(
                        f"SELECT id FROM notes WHERE {where}",
                        [f"%{t}%" for t in toks]).fetchall()]
                else:
                    ids = []
                if not ids:
                    return {"deleted": 0, "by": "query"}
            else:
                ids = [r[0] for r in conn.execute(
                    "SELECT id FROM notes").fetchall()]
            deleted = 0
            for i in ids:
                cur = conn.execute("DELETE FROM notes WHERE id=?", (i,))
                deleted += cur.rowcount
                conn.execute("DELETE FROM notes_fts WHERE rowid=?", (i,))
            return {"deleted": deleted, "by": "id" if note_id is not None
                    else ("query" if query else "all")}

    def list_notes(self, limit: int = 50) -> List[Dict[str, Any]]:
        with _lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT id, content, kind, session, created FROM notes "
                "ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with _lock, self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]

    # ---------- диалоги ----------
    def add_message(self, session: str, role: str, content: str,
                    meta: Optional[Dict[str, Any]] = None):
        with _lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO conversations(session, ts, role, content, meta) "
                "VALUES (?,?,?,?,?)",
                (session, time.time(), role, content,
                 json.dumps(meta or {}, ensure_ascii=False)))

    def history(self, session: str, limit: int = 50) -> List[Dict[str, Any]]:
        """
        История диалога по сессии.

        Ф (msg_029): возвращается и meta - там лежат вызовы
        инструментов с результатами, чтобы модель видела в истории
        полную структуру хода (а не только финальный текст).
        """
        with _lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT ts, role, content, meta FROM conversations "
                "WHERE session = ? ORDER BY ts LIMIT ?",
                (session, limit)).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            raw = item.get("meta")
            meta = {}
            if raw:
                try:
                    meta = json.loads(raw)
                except (ValueError, TypeError):
                    meta = {}
            item["meta"] = meta if isinstance(meta, dict) else {}
            out.append(item)
        return out

    def sessions(self) -> List[str]:
        with _lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT DISTINCT session FROM conversations "
                "ORDER BY session").fetchall()
        return [r[0] for r in rows]
