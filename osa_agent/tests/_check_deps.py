"""Проверка наличия зависимостей в venv osa_agent и основном venv."""
import importlib.util
import subprocess
import sys

MODS = ["ddgs", "duckduckgo_search", "trafilatura", "httpx", "requests",
        "lxml", "bs4", "aiosqlite"]

for label, py in [("osa_agent/.venv", r"C:\Users\mixai\Desktop\llm-from-scratch"
                                 r"\osa_agent\.venv\Scripts\python.exe"),
                  ("основной .venv", r"C:\Users\mixai\Desktop\llm-from-scratch"
                                     r"\.venv\Scripts\python.exe")]:
    code = ("import importlib.util as u;"
            "print({m: bool(u.find_spec(m)) for m in " + repr(MODS) + "})")
    p = subprocess.run([py, "-c", code], capture_output=True, timeout=90)
    print(f"{label}:")
    print("   ", p.stdout.decode().strip() or p.stderr.decode()[:200])
