"""Агент с реальной моделью: использует run_python (песочница)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from osa_agent import Agent, load_config  # noqa: E402
from osa_agent.tools import build_registry  # noqa: E402

TASKS = [
    "Вычисли в Python сумму квадратов чисел от 1 до 100 и напиши результат. "
    "Используй инструмент run_python.",
    "С помощью run_python посчитай число Фибоначчи F(30) и выведи его.",
    "Напиши на Python файл result.txt в рабочей папке со строкой 'hello osa' "
    "через run_python и сообщи содержимое.",
]

cfg = load_config()
agent = Agent(cfg)
reg = build_registry(cfg)
print("Инструменты:", sorted(reg.names()))
print()

for t in TASKS:
    print("=" * 78)
    print("ЗАДАЧА:", t)
    print("=" * 78)
    r = agent.run(t)
    print(f"stop={r.stop_reason} steps={r.steps} "
          f"duration={r.duration_ms:.0f}ms")
    print("вызовы:", [(c.get("name"), c.get("ok")) for c in r.tool_calls])
    print("ответ:", (r.final_text or "")[:600])
    print()
