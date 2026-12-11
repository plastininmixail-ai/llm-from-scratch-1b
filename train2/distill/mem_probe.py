"""
О29: замер RAM и VRAM процесса llama-server.

RAM — через Win32 API (GlobalMemoryStatusEx) + WorkingSet процесса.
VRAM — через vulkaninfo, если доступен; иначе из лога llama-server.
"""
import ctypes
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def ram():
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    GB = 1024 ** 3
    return {"total_gb": m.ullTotalPhys / GB, "avail_gb": m.ullAvailPhys / GB,
            "load_pct": m.dwMemoryLoad}


def proc_mem(name="llama-server"):
    """WorkingSet/PrivateBytes процесса по имени (без psutil)."""
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            if name.lower() not in (p.info["name"] or "").lower():
                continue
            mi = p.memory_info()
            out.append({"pid": p.info["pid"], "name": p.info["name"],
                        "rss_gb": mi.rss / 1024 ** 3,
                        "vms_gb": mi.vms / 1024 ** 3})
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def ollama_loaded():
    """Что держит Ollama прямо сейчас (для паузы генератора)."""
    try:
        r = subprocess.run(["ollama", "ps"], capture_output=True, timeout=30)
        txt = r.stdout.decode("utf-8", "replace").replace("\x00", "")
        lines = [ln for ln in txt.splitlines() if ln.strip()]
        # первая строка — заголовок; если есть ещё — модель загружена
        return {"raw": txt, "loaded": len(lines) > 1, "lines": lines[1:]}
    except Exception as e:
        return {"raw": "", "loaded": None, "error": f"{type(e).__name__}: {e}"}


def vram():
    """VRAM через vulkaninfo (может отсутствовать)."""
    exe = shutil.which("vulkaninfo")
    if not exe:
        return {"available": False, "note": "vulkaninfo не в PATH"}
    try:
        r = subprocess.run([exe, "--summary"], capture_output=True, timeout=60)
        txt = (r.stdout.decode("utf-8", "replace") +
               r.stderr.decode("utf-8", "replace"))
        return {"available": True, "summary": txt[:3000]}
    except Exception as e:
        return {"available": False, "note": f"{type(e).__name__}: {e}"}


def vram_usage():
    """
    Текущее потребление VRAM через счётчики Windows (typeperf).

    Возвращает {"available": bool, "dedicated_max_gb": float,
                "dedicated_sum_gb": float, "instances": int}.

    Счётчик \\GPU Adapter Memory(*)\\Dedicated Usage есть в Windows
    11 и отдаёт байты по каждому адаптеру (проверено: 607854592,
    0, 2027520 на трёх инстансах).
    """
    import re
    import shutil
    import subprocess
    tp = shutil.which("typeperf")
    if not tp:
        return {"available": False, "note": "typeperf не найден"}
    try:
        r = subprocess.run(
            [tp, r"\GPU Adapter Memory(*)\Dedicated Usage", "-sc", "1"],
            capture_output=True, timeout=60)
    except Exception as e:
        return {"available": False, "note": f"{type(e).__name__}: {e}"}
    if r.returncode != 0:
        return {"available": False, "note": f"rc={r.returncode}"}

    txt = r.stdout.decode("utf-8", "replace")
    vals = []
    for ln in txt.splitlines():
        ln = ln.strip()
        if not ln.startswith('"') or "," not in ln:
            continue
        # строка данных: "дата","v1","v2",...
        parts = re.findall(r'"([^"]*)"', ln)
        if len(parts) < 2:
            continue
        if not re.match(r"^\d{1,2}/\d{1,2}/\d{4}", parts[0]):
            continue
        for p in parts[1:]:
            try:
                vals.append(float(p))
            except ValueError:
                pass
    if not vals:
        return {"available": False, "note": "не разобрал строку данных"}
    GB = 1024 ** 3
    return {"available": True,
            "dedicated_max_gb": max(vals) / GB,
            "dedicated_sum_gb": sum(vals) / GB,
            "instances": len(vals)}


def commit_free_gb():
    """
    Сколько памяти РЕАЛЬНО можно выделить без свопа (commit limit − total).

    GetPerformanceInfo отдаёт значения В СТРАНИЦАХ — умножаем на PageSize.

    Почему не «физически свободно»: llama-server держит модель через
    mmap, её страницы (файл 32,9 ГБ) постепенно заполняют RAM. При
    RSS 20,2 ГБ GlobalMemoryStatusEx показывал «свободно 3,9 ГБ», хотя
    commit давал запас 13,3 ГБ — ложная пауза.
    """
    import ctypes as _c

    class _PI(_c.Structure):
        _fields_ = [("cb", _c.c_ulong),
                    ("CommitTotal", _c.c_size_t),
                    ("CommitLimit", _c.c_size_t),
                    ("CommitPeak", _c.c_size_t),
                    ("PhysicalTotal", _c.c_size_t),
                    ("PhysicalAvailable", _c.c_size_t),
                    ("SystemCache", _c.c_size_t),
                    ("KernelTotal", _c.c_size_t),
                    ("KernelPaged", _c.c_size_t),
                    ("KernelNonpaged", _c.c_size_t),
                    ("PageSize", _c.c_size_t),
                    ("HandleCount", _c.c_ulong),
                    ("ProcessCount", _c.c_ulong),
                    ("ThreadCount", _c.c_ulong)]

    pi = _PI()
    pi.cb = _c.sizeof(pi)
    if not _c.windll.psapi.GetPerformanceInfo(_c.byref(pi), pi.cb):
        return None
    ps = pi.PageSize or 4096
    return (pi.CommitLimit - pi.CommitTotal) * ps / 1024 ** 3


def snapshot():
    return {"ram": ram(), "llama": proc_mem(), "ollama": ollama_loaded(),
            "vram_usage": vram_usage()}


if __name__ == "__main__":
    s = snapshot()
    print(json.dumps(s, ensure_ascii=False, indent=1)[:4000])
