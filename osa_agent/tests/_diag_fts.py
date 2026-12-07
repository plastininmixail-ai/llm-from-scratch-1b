"""Диагностика FTS5 в MemoryStore."""
import sqlite3
import tempfile
from pathlib import Path

p = Path(tempfile.mkdtemp()) / "m.sqlite3"
conn = sqlite3.connect(str(p))
conn.row_factory = sqlite3.Row
conn.executescript("""
CREATE TABLE notes (id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL,
 session TEXT, kind TEXT, content TEXT, meta TEXT);
CREATE VIRTUAL TABLE notes_fts USING fts5(content, content='notes',
 content_rowid='id', tokenize='unicode61');
CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
 INSERT INTO notes_fts(rowid, content) VALUES (new.id, new.content); END;
""")
conn.execute("INSERT INTO notes(created,session,kind,content,meta) "
             "VALUES (?,?,?,?,?)",
             (1.0, "s", "fact", "Пользователь предпочитает русский язык", "{}"))
conn.commit()
print("notes:", conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
print("notes_fts:", conn.execute("SELECT COUNT(*) FROM notes_fts").fetchone()[0])
print("fts rows:", [dict(r) for r in conn.execute(
    "SELECT rowid, content FROM notes_fts").fetchall()])
q = "предпочитает русский"
for q2 in [q, "предпочитает", '"предпочитает"']:
    try:
        rows = conn.execute(
            "SELECT n.id FROM notes_fts f JOIN notes n ON n.id=f.rowid "
            "WHERE notes_fts MATCH ?", (q2,)).fetchall()
        print(f"MATCH {q2!r}: {len(rows)}")
    except Exception as e:
        print(f"MATCH {q2!r}: ERROR {e}")
print("unicode61 токенизация русского:", conn.execute(
    "SELECT count(*) FROM notes_fts WHERE notes_fts MATCH 'предпочитает'"
).fetchone())

# вариант: porter + remove_diacritics, или ascii
conn2 = sqlite3.connect(":memory:")
conn2.executescript("""
CREATE VIRTUAL TABLE t USING fts5(x, tokenize='unicode61 remove_diacritics 2');
INSERT INTO t VALUES ('Пользователь предпочитает русский язык');
""")
for q3 in ["предпочитает", "русский", "пользователь"]:
    try:
        n = conn2.execute("SELECT count(*) FROM t WHERE t MATCH ?",
                          (q3,)).fetchone()[0]
        print(f"unicode61 remove_diacritics 2: {q3!r} -> {n}")
    except Exception as e:
        print(f"  err {e}")
