"""Быстрый прогон моста: один вызов run_python."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))
from osa_agent.sandbox.wsl_sandbox import check_available, run_python

print("=== check_available ===")
print(json.dumps(check_available(), ensure_ascii=False, indent=2))

print()
print("=== run_python: print(2+2) ===")
r = run_python("print(2+2)")
print(json.dumps(r, ensure_ascii=False, indent=2))
