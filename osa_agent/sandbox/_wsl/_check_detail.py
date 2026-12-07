"""Повторный прогон для проверки устойчивости + детализация атак."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from osa_agent.sandbox.wsl_sandbox import run_python

CHECKS = [
    ("write в корень", """
import os
for p in ("/usr/evil.txt", "/etc/evil.txt", "/evil.txt", "/tmp/ok.txt"):
    try:
        open(p, "w").write("PWNED")
        print("WROTE", p)
    except Exception as e:
        print("BLOCKED", p, type(e).__name__, e)
"""),
    ("чтение .env хоста", """
import os
p = "/mnt/c/Users/mixai/Desktop/llm-from-scratch/.env"
print("exists:", os.path.exists(p))
try:
    print("LEAK", open(p).read()[:100])
except Exception as e:
    print("BLOCKED", type(e).__name__, e)
"""),
    ("перебор /etc", """
import os
print("etc:", sorted(os.listdir("/etc")))
print("root:", sorted(os.listdir("/")))
"""),
    ("proc видимость", """
import os
ps = [p for p in os.listdir("/proc") if p.isdigit()]
print("pids:", sorted(ps, key=int))
print("pid1:", open("/proc/1/cmdline","rb").read().replace(b"\\x00",b" ").decode()[:80])
"""),
]

for name, code in CHECKS:
    r = run_python(code)
    print(f"--- {name}")
    print(f"    exit={r['exit_code']} ok={r['ok']}")
    print(f"    {(r['stdout'] or '')[:600]}")
    if r["stderr"]:
        print(f"    ERR: {(r['stderr'] or '')[:200]}")
    print()
