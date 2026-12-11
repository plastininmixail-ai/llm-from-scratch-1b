"""
О29: пакетное исполнение кода в песочнице A1 (wsl -> sandboxd -> bwrap).

Код учителя исполняется ТОЛЬКО здесь. Никакого exec на Windows-хосте.

Пакетный режим: все сниппеты уходят ОДНИМ вызовом песочницы, каждый
в своём пространстве имён со своим перехватом stdout. Это в десятки
раз быстрее, чем поднимать WSL на каждый сниппет.
"""
import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from osa_agent.sandbox import wsl_sandbox as ws  # noqa: E402

# Программа-обёртка. Принимает список сниппетов (base64+json),
# исполняет каждый отдельно, печатает JSON-результат последней строкой.
_RUNNER = r'''
import json, io, contextlib, base64

payload = json.loads(base64.b64decode("__PAYLOAD__").decode("utf-8"))
out = []
for item in payload:
    code = item["code"]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<task>", "exec"), {"__name__": "__main__"})
        out.append({"id": item["id"], "ok": True, "stdout": buf.getvalue()})
    except BaseException as e:
        out.append({"id": item["id"], "ok": False,
                    "err": "%s: %s" % (type(e).__name__, e),
                    "stdout": buf.getvalue()})
print(json.dumps(out))
'''


class SandboxError(RuntimeError):
    pass


def available() -> bool:
    info = ws.check_available()
    return bool(info.get("wsl") and info.get("distro")
                and info.get("sandboxd"))


def run_many(items, timeout=40):
    """
    items: [{"id": str, "code": str}, ...]
    Возвращает {id: {"ok": bool, "stdout": str, "err": str}}.

    Бросает SandboxError, если песочница недоступна или ответ не
    разобран: молча вернуть пустые ответы нельзя, иначе эталон
    "что напечатает код" станет фиктивным.
    """
    if not items:
        return {}
    if not available():
        raise SandboxError("песочница A1 недоступна: "
                           + str(ws.check_available().get("error")))

    payload = base64.b64encode(
        json.dumps(items, ensure_ascii=False).encode("utf-8")
    ).decode("ascii")
    code = _RUNNER.replace("__PAYLOAD__", payload)

    res = ws.run_python(code, timeout=timeout)
    if not res.get("ok"):
        raise SandboxError(
            f"песочница вернула ошибку: error={res.get('error')!r} "
            f"stderr={(res.get('stderr') or '')[:300]!r}")

    lines = [ln for ln in (res.get("stdout") or "").splitlines()
             if ln.strip()]
    for ln in reversed(lines):
        try:
            arr = json.loads(ln)
        except Exception:
            continue
        if isinstance(arr, list):
            return {r["id"]: {"ok": r.get("ok", False),
                              "stdout": r.get("stdout", ""),
                              "err": r.get("err", "")}
                    for r in arr}
    raise SandboxError("не нашёл JSON-ответ песочницы в stdout: "
                       + (res.get("stdout") or "")[:300])


def run_one(code, timeout=20):
    r = run_many([{"id": "0", "code": code}], timeout=timeout)["0"]
    if not r["ok"]:
        raise SandboxError(r["err"])
    return r["stdout"]


if __name__ == "__main__":
    print("песочница доступна:", available())
    print(run_many([
        {"id": "a", "code": "print(2**10)"},
        {"id": "b", "code": "print(sum(range(1, 11)))"},
        {"id": "c", "code": "print(1/0)"},
    ]))
