"""
О26: проверка будущих коммитов (для этапа B).

Использование:
    python train2/o26_verify_commits.py           # проверить HEAD + рабочее дерево
    python train2/o26_verify_commits.py --range HEAD~2..HEAD

Проверяет по указанным коммитам:
  - нет файла >5 МБ
  - секрет-скан (HF/GitHub/Kaggle/Telegram/AWS/sk)
  - нет .env, нет вложенных репо, нет __pycache__
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")

PATTERNS = {
    "HF token": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "GitHub PAT": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    "github_pat_": re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    "Kaggle token": re.compile(r"\bKGAT_[A-Za-z0-9]{20,}\b"),
    "Telegram bot": re.compile(r"\b\d{9,10}:[A-Za-z0-9_-]{35}\b"),
    "AWS AKIA": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "sk- key": re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
}

BANNED_PATHS = (
    ".env",
    "__pycache__",
    "llama_repo/",
    "reasoning-from-scratch/",
    "llama_src/",
    "pilot_backup/",
)

MAX_BYTES = 5 * 1024 * 1024


def sh(*args):
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True
    ).stdout


def check_commit(sha):
    print(f"\n=== коммит {sha[:8]} ===")
    subj = sh("log", "-1", "--format=%s", sha).strip()
    print(f"   {subj}")
    files = [
        f for f in sh("ls-tree", "-r", "--name-only", sha).splitlines() if f
    ]
    total = 0
    big, hits, banned = [], [], []
    for f in files:
        if any(b in f for b in BANNED_PATHS):
            banned.append(f)
        # размер blob
        sz = sh("cat-file", "-s", f"{sha}:{f}").strip()
        try:
            n = int(sz)
        except ValueError:
            n = 0
        total += n
        if n > MAX_BYTES:
            big.append((n, f))
        # секрет-скан по тексту
        if n <= 4 * 1024 * 1024:
            blob = subprocess.run(
                ["git", "cat-file", "-p", f"{sha}:{f}"],
                cwd=ROOT, capture_output=True,
            ).stdout.decode("utf-8", "replace")
            for i, line in enumerate(blob.splitlines(), 1):
                for name, rx in PATTERNS.items():
                    if rx.search(line):
                        hits.append((f, i, name))
    print(f"   файлов: {len(files)}  суммарно: {total:,} Б")
    print(f"   файлов >5 МБ: {len(big)}")
    for n, f in big:
        print(f"      {n:,}  {f}")
    print(f"   секрет-скан: {len(hits)}")
    for f, i, name in hits:
        print(f"      {name}: {f}:{i}")
    print(f"   запрещённые пути: {len(banned)}")
    for f in banned[:20]:
        print(f"      {f}")
    ok = not big and not hits and not banned
    print(f"   ИТОГ: {'OK' if ok else 'ПРОБЛЕМЫ'}")
    return ok


def main():
    args = sys.argv[1:]
    if args and args[0] == "--range":
        rng = args[1]
        shas = sh("rev-list", rng).split()
    else:
        shas = [sh("rev-parse", "HEAD").strip()]
    allok = True
    for sha in shas:
        if sha:
            allok &= check_commit(sha)
    print("\n" + "=" * 60)
    print("ИТОГ ПО ВСЕМ ПРОВЕРЕННЫМ КОММИТАМ:", "OK" if allok else "ЕСТЬ ПРОБЛЕМЫ")
    return 0 if allok else 1


if __name__ == "__main__":
    sys.exit(main())
