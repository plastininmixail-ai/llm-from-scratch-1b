"""
О26 этап A: инвентаризация кандидатов на коммит.

- список файлов, которые попадут в индекс (git add -An)
- размеры: >5 МБ отдельно
- секрет-скан по PATTERN'ам (HF/GitHub/Kaggle/Telegram)
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")

# ---- кандидаты (dry-run add) ----
out = subprocess.run(
    ["git", "add", "-An", "."], cwd=ROOT, capture_output=True, text=True
).stdout
cands = []
for line in out.splitlines():
    if line.startswith("add '"):
        p = line[5:].rstrip("'")
        cands.append(p)
print(f"кандидатов (dry-add): {len(cands)}")

# ---- уникальные, без служебных ----
uniq = sorted(set(cands))
print(f"уникальных: {len(uniq)}")

# ---- размеры ----
big = []
total = 0
for p in uniq:
    f = ROOT / p
    if f.is_file():
        s = f.stat().st_size
        total += s
        if s > 5 * 1024 * 1024:
            big.append((s, p))
print(f"суммарный размер кандидатов: {total:,} Б = {total/1024**2:.1f} МБ")
print(f"файлов >5 МБ: {len(big)}")
for s, p in sorted(big, reverse=True):
    print(f"   {s:>12,} Б  {p}")

# ---- секрет-скан ----
PATTERNS = {
    "HF token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub PAT": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "github_pat_": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "Kaggle token": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}\b"),
    "Telegram bot": re.compile(r"\b\d{9,10}:[A-Za-z0-9_-]{35}\b"),
    "AWS AKIA": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "sk- key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
}
TEXT_EXT = {
    ".py", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml", ".toml", ".cfg",
    ".ini", ".sh", ".ipynb", ".html", ".xml", ".csv", ".txt", ".env", ".example",
    ".ps1", ".cmd", ".bat", "",
}
hits = []
for p in uniq:
    f = ROOT / p
    if not f.is_file():
        continue
    if f.stat().st_size > 4 * 1024 * 1024:
        continue
    try:
        txt = f.read_text(encoding="utf-8", errors="replace")
    except Exception:
        continue
    for i, line in enumerate(txt.splitlines(), 1):
        for name, rx in PATTERNS.items():
            if rx.search(line):
                hits.append((p, i, name))
print(f"\nсекрет-скан: совпадений {len(hits)}")
for h in hits[:40]:
    print("   ", h)

# ---- классы мусора, которые ещё не под ignore ----
JUNK = re.compile(
    r"(^|/)(_|\.|f_|k_|o\d+_|temp|tmp|scratch|smoke|debug|diag)",
    re.I,
)
junk = [p for p in uniq if JUNK.search(Path(p).name)]
print(f"\nкандидатов с 'мусорным' именем: {len(junk)}")
for p in sorted(junk)[:40]:
    print("   ", p)
