"""Разбор лога: почему run_python вернул ok=False."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LOG = ROOT / "osa_agent" / "data" / "logs" / "a2_acceptance.jsonl"

# найдём последний лог с run_python
logs = sorted((ROOT / "osa_agent" / "data" / "logs").glob("*.jsonl"),
               key=lambda p: p.stat().st_mtime)
print("логи:", [p.name for p in logs])
print()

target = None
for p in reversed(logs):
    txt = p.read_text(encoding="utf-8", errors="replace")
    if "run_python" in txt:
        target = p
        break

print(f"=== {target} ===")
lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
shown = 0
for ln in lines[-120:]:
    try:
        d = json.loads(ln)
    except Exception:
        continue
    if d.get("event") == "tool_call" and d.get("tool") == "run_python":
        print()
        print("--- run_python ---")
        print("  ok:", d.get("ok"), "error:", d.get("error"))
        print("  args:", str(d.get("arguments"))[:400])
        print("  result_size:", d.get("result_size"),
              "truncated:", d.get("truncated"),
              "duration_ms:", d.get("duration_ms"))
        res = d.get("result")
        if res:
            print("  result:", str(res)[:800])
        shown += 1
        if shown >= 6:
            break
