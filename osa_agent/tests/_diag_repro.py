"""Точный репро сценария теста А4."""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from osa_agent.memory.store import MemoryStore

tmpdb = Path(tempfile.mkdtemp()) / "mem.sqlite3"
print("db:", tmpdb)
store = MemoryStore(tmpdb)
fact = "Пользователь предпочитает отвечать на русском языке"
rec = store.save_note(fact, session="s1", kind="preference")
print("save ->", rec)

store2 = MemoryStore(tmpdb)
print("count store2:", store2.count())
for q in ["предпочитает русский", "предпочитает", "русском",
          "отвечать на русском"]:
    rows = store2.search_notes(q)
    print(f"  search {q!r} -> {len(rows)}")

import sqlite3
c = sqlite3.connect(str(tmpdb))
print("notes:", c.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
print("fts  :", c.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0])
print("rows :", c.execute("SELECT rowid, content FROM notes_fts").fetchall())
try:
    print("MATCH:", c.execute(
        "SELECT COUNT(*) FROM notes_fts WHERE notes_fts MATCH ?",
        ("предпочитает русский",)).fetchone()[0])
except Exception as e:
    print("MATCH err:", e)
print("LIKE :", c.execute(
    "SELECT COUNT(*) FROM notes WHERE content LIKE ?",
    ("%предпочитает русский%",)).fetchone()[0])
