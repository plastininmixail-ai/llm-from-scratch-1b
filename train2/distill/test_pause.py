"""
О29: проверка ЛОГИКИ паузы (без живого бота).

Живое доказательство паузы требует ночного прогона, когда бот
реально загрузит qwen3:8b (днём запускать 8B рядом с 35B нельзя —
8 ГБ VRAM). Здесь проверяем саму логику: при занятом Ollama и при
нехватке commit генератор обязан встать на паузу.

Запуск:
    python test_pause.py
"""
import io
import sys
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_distill as R  # noqa: E402

fails = []


def chk(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {name}"
          f"{(' — ' + detail) if detail else ''}")
    if not cond:
        fails.append(name)


def run_should_pause():
    """Вызвать should_pause, вернуть (paused, текст лога)."""
    buf = io.StringIO()
    paused = R.should_pause(buf)
    return paused, buf.getvalue()


STOP = R.STOP_FILE
assert not STOP.exists(), "для теста STOP-файла быть не должно"

print("=== 1. ПАУЗА, КОГДА OLLAMA ДЕРЖИТ МОДЕЛЬ (бот главнее) ===")
with mock.patch.object(R.mem_probe, "ollama_loaded",
                       return_value={"loaded": True,
                                     "lines": ["qwen3:8b  5.6 GB"]}), \
     mock.patch.object(R.mem_probe, "commit_free_gb", return_value=20.0):
    paused, txt = run_should_pause()
    chk("бот загрузил модель -> пауза", paused is True)
    chk("причина названа", "Ollama" in txt, txt.strip()[:80])

print()
print("=== 2. ПАУЗА ПРИ НЕХВАТКЕ ПАМЯТИ ===")
with mock.patch.object(R.mem_probe, "ollama_loaded",
                       return_value={"loaded": False, "lines": []}), \
     mock.patch.object(R.mem_probe, "commit_free_gb", return_value=3.9):
    paused, txt = run_should_pause()
    chk("commit 3.9 ГБ < 4 -> пауза", paused is True)
    chk("причина названа", "commit" in txt, txt.strip()[:80])

with mock.patch.object(R.mem_probe, "ollama_loaded",
                       return_value={"loaded": False, "lines": []}), \
     mock.patch.object(R.mem_probe, "commit_free_gb", return_value=13.3):
    paused, _ = run_should_pause()
    chk("commit 13.3 ГБ -> работаем", paused is False)

print()
print("=== 3. STOP-ФАЙЛ -> ШТАТНАЯ ОСТАНОВКА ===")
STOP.write_text("test", encoding="utf-8")
try:
    with mock.patch.object(R.mem_probe, "ollama_loaded",
                           return_value={"loaded": False, "lines": []}):
        try:
            run_should_pause()
            chk("stop-файл поднимает Stop", False, "исключения не было")
        except R.Stop as e:
            chk("stop-файл поднимает Stop", True, str(e))
finally:
    STOP.unlink(missing_ok=True)

print()
print("=== 4. OLLAMA ПУСТО + ПАМЯТИ ХВАТАЕТ -> РАБОТАЕМ ===")
with mock.patch.object(R.mem_probe, "ollama_loaded",
                       return_value={"loaded": False, "lines": []}), \
     mock.patch.object(R.mem_probe, "commit_free_gb", return_value=15.0):
    paused, _ = run_should_pause()
    chk("всё чисто -> работаем", paused is False)

print()
print("=== 5. ОТКАТ, ЕСЛИ GetPerformanceInfo НЕДОСТУПЕН ===")
with mock.patch.object(R.mem_probe, "ollama_loaded",
                       return_value={"loaded": False, "lines": []}), \
     mock.patch.object(R.mem_probe, "commit_free_gb", return_value=None), \
     mock.patch.object(R.mem_probe, "ram",
                       return_value={"avail_gb": 2.0, "total_gb": 31.1}):
    paused, txt = run_should_pause()
    chk("нет commit -> откат на физическую память", paused is True)
    chk("метрика названа", "физически" in txt, txt.strip()[:80])

print()
print("=== 6. STOP-ФАЙЛ НЕ ОСТАЛСЯ ПОСЛЕ ТЕСТА ===")
chk("STOP удалён", not STOP.exists())

print()
print("=" * 56)
print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if not fails else "ПРОВАЛЫ: " + ", ".join(fails))
print("=" * 56)
sys.exit(1 if fails else 0)
