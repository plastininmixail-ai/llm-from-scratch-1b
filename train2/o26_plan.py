"""
О26 этап A: построить план коммитов-вех.

Для каждой вехи — список файлов (явный, не «всё подряд»),
размер, проверка «нет файла >5 МБ» и секрет-скан.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")

def dry_add():
    out = subprocess.run(
        ["git", "add", "-An", "."], cwd=ROOT, capture_output=True, text=True
    ).stdout
    return sorted({ln[5:].rstrip("'") for ln in out.splitlines() if ln.startswith("add '")})

CANDS = dry_add()
print(f"кандидатов после ignore: {len(CANDS)}")

def has(p):
    return any(c == p or c.startswith(p.rstrip("/") + "/") for c in CANDS)

def files_under(prefix):
    out = []
    for c in CANDS:
        if c.startswith(prefix.rstrip("/") + "/"):
            out.append(c)
    return sorted(out)

# ---------- классификация ----------
WATCH = """
kaggle/osa_pilot.ipynb
train2/train_pilot.py
train2/o3_model.py
train2/o4_pack.py
train2/o4_pack_all.py
train2/o4_verify_pack.py
train2/eval_suite.py
train2/eval_lib.py
train2/o17_ppl_exact.py
train2/o17_reference.py
train2/o21_leak_stream.py
train2/o26_inventory.py
train2/o16_ckpt2.py
""".split()

def size(p):
    f = ROOT / p
    return f.stat().st_size if f.is_file() else 0

for w in WATCH:
    print(f"  {'OK ' if has(w) else 'НЕТ'} {w}  {size(w):,}")

print()
print("=== train2/*.py всего:", len([c for c in CANDS if c.startswith("train2/") and c.endswith(".py")]))
print("=== train2/*.md:", len([c for c in CANDS if c.startswith("train2/") and c.endswith(".md")]))
print("=== train2/*.json:", len([c for c in CANDS if c.startswith("train2/") and c.endswith(".json")]))
print("=== osa_agent:", len(files_under("osa_agent")))
print("=== inference:", len(files_under("inference")))
print("=== legacy:", len(files_under("legacy")))
print("=== scripts:", len(files_under("scripts")))
print("=== tokenizer:", len(files_under("tokenizer")))
print("=== model:", len(files_under("model")))
print("=== framework:", len(files_under("framework")))
print("=== agents:", len(files_under("agents")))
print("=== kaggle:", len(files_under("kaggle")))
print("=== evals:", len(files_under("train2/evals")))

# ---------- секрет-скан по кандидатам ----------
PATTERNS = {
    "HF token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub PAT": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "github_pat_": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "Kaggle token": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}\b"),
    "Telegram bot": re.compile(r"\b\d{9,10}:[A-Za-z0-9_-]{35}\b"),
    "AWS AKIA": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "sk- key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
}
print("\n=== СЕКРЕТ-СКАН по всем кандидатам ===")
hits = 0
for c in CANDS:
    f = ROOT / c
    if not f.is_file() or f.stat().st_size > 4 * 1024 * 1024:
        continue
    try:
        txt = f.read_text(encoding="utf-8", errors="replace")
    except Exception:
        continue
    for i, line in enumerate(txt.splitlines(), 1):
        for name, rx in PATTERNS.items():
            if rx.search(line):
                print(f"  HIT {name}: {c}:{i}")
                hits += 1
print(f"  всего совпадений: {hits}")

# ---------- >5 МБ ----------
print("\n=== ФАЙЛЫ >5 МБ ===")
big = [(size(c), c) for c in CANDS if size(c) > 5 * 1024 * 1024]
for s, p in sorted(big, reverse=True):
    print(f"  {s:>12,}  {p}")
print(f"  всего: {len(big)}")
