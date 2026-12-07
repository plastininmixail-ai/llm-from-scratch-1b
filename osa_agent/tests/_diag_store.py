"""Диагностика MemoryStore: коммит и FTS."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from osa_agent.memory.store import MemoryStore

db = Path(tempfile.mkdtemp()) / "m.sqlite3"
st = MemoryStore(db)
rec = st.save_note("Пользователь предпочитает русский язык", session="s")
print("save ->", rec)

import sqlite3
c = sqlite3.connect(str(db))
c.row_factory = sqlite3.Row
print("notes      :", c.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
try:
    print("notes_fts  :", c.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0])
except Exception as e:
    print("notes_fts err:", e)
try:
    rows = c.execute("SELECT rowid, content FROM notes_fts").fetchall()
    print("fts rows   :", [dict(r) for r in rows])
except Exception as e:
    print("fts rows err:", e)
try:
    r = c.execute("SELECT COUNT(*) FROM notes_fts WHERE notes_fts MATCH ?",
                  ("предпочитает",)).fetchone()[0]
    print("MATCH предпочитает:", r)
except Exception as e:
    print("MATCH err:", type(e).__name__, e)

print("\nsearch_notes ->", st.search_notes("предпочитает"))
print("search_notes (2 слова) ->", st.search_notes("предпочитает русский"))

# проверяем транзакцию в save_note
print("\n--- прямая проверка conn ---")
with st._conn() as conn:
    conn.execute("INSERT INTO notes(created,session,kind,content,meta) "
                 "VALUES (?,?,?,?,?)",
                 (1.0, "s2", "fact", "Проверка записи два", "{}"))
c2 = sqlite3.connect(str(db))
print("notes после прямой вставки:",
      c2.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
print("fts после прямой вставки:",
      c2.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0])
