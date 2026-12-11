"""
О29: заполнение gold для семейства code.

Эталон «что напечатает код» получаем ИСПОЛНЕНИЕМ в песочнице A1
(wsl -> sandboxd -> bwrap). Никакого exec на Windows-хосте.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sandbox_exec  # noqa: E402


def fill_code_gold(tasks, timeout=40):
    """
    tasks: список задач с полем code и gold=None.
    Возвращает (tasks, n_errors). Проставляет gold = stdout.rstrip.
    """
    todo = [t for t in tasks if t.get("checker") == "codeout"
            and t.get("gold") is None]
    if not todo:
        return tasks, 0

    items = [{"id": t["id"], "code": t["code"]} for t in todo]
    res = sandbox_exec.run_many(items, timeout=timeout)

    errs = 0
    for t in todo:
        r = res.get(t["id"])
        if r is None or not r.get("ok"):
            errs += 1
            t["gold"] = None
            t["gold_error"] = (r or {}).get("err", "нет ответа песочницы")
            continue
        out = (r.get("stdout") or "").rstrip("\n")
        if not out.strip():
            errs += 1
            t["gold"] = None
            t["gold_error"] = "пустой вывод"
            continue
        t["gold"] = out
        t.pop("gold_error", None)
    return tasks, errs


if __name__ == "__main__":
    import gen_tasks
    ts = gen_tasks.make_batch(1000, 16, ["code"])
    ts, e = fill_code_gold(ts)
    for t in ts:
        print(f"{t['id']}: gold={t['gold']!r} err={t.get('gold_error', '')}")
    print("ошибок:", e)
