"""
О21 п.2(б): утечка held-out -> train, для en и edu (ru уже сделан).

ЖЁСТКО ПО ПАМЯТИ (прошлый раз ПК упал):
  - train читается ПОТОКОМ через np.memmap, блоками, без загрузки
    целиком;
  - в памяти держим ТОЛЬКО множество хэшей окон held-out (маленькое);
  - train-окна НЕ хешируются заранее: сигнатуры считаются на лету,
    кандидаты проверяются точным сравнением байт;
  - один процесс, без multiprocessing;
  - RAM проверяется перед стартом и после каждого блока:
      < 6 ГБ -> пауза 60 с
      < 4 ГБ -> стоп с записью точки остановки (резюмируемо);
  - прогресс: train2/o21_leak_progress.json (бакет, смещение, найдено).

Метод (как для ru): 64-токенные окна.
  - из held-out берём N окон (random, seed) -> полные 64 токена
    (точные кандидаты, сравниваются побайтово);
  - по train ищем: 64-токенное окно, совпадающее с окном held-out.
  Сигнатура-фильтр: (сумма токенов, сумма квадратов) - обе считаются
  через cumsum, векторно. Кандидаты проверяются точным сравнением.
"""
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")
PACKED = ROOT / "train2/packed"
PROGRESS = ROOT / "train2/o21_leak_progress.json"

WIN = 64
N_WINDOWS = 5000
SEED = 1234
BLOCK = 8_000_000        # токенов в блоке (граница прогресса и RAM)
OVERLAP = WIN - 1        # перекрытие между блоками
RAM_PAUSE = 6.0          # ГБ: ниже - пауза 60 с
RAM_STOP = 4.0           # ГБ: ниже - остановка


def available_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:
        return 99.0


def wait_ram(tag, state):
    """Пауза при < 6 ГБ, стоп при < 4 ГБ."""
    waited = 0
    while True:
        av = available_gb()
        if av >= RAM_PAUSE:
            return av, waited
        if av < RAM_STOP:
            print(f"    [{tag}] RAM {av:.1f} ГБ < {RAM_STOP} ГБ - "
                  f"ОСТАНОВКА")
            state["stopped_at"] = {"bucket": state["bucket"],
                                   "offset": state["offset"],
                                   "ram_gb": av}
            save(state)
            sys.exit(3)
        print(f"    [{tag}] RAM {av:.1f} ГБ < {RAM_PAUSE} ГБ - пауза 60 с")
        time.sleep(60)
        waited += 60
        if waited > 7200:
            print(f"    [{tag}] ждём > 2 ч, продолжаю")
            return av, waited


def save(state):
    PROGRESS.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                        encoding="utf-8")


def windows_from(arr, n, count, rng):
    """Случайные окна длины n из массива (выборка, дедуп)."""
    if len(arr) < n:
        return []
    seen = set()
    out = []
    tries = 0
    hi = len(arr) - n + 1
    while len(out) < count and tries < count * 20:
        tries += 1
        s = int(rng.integers(0, hi))
        if s in seen:
            continue
        seen.add(s)
        out.append((s, arr[s:s + n].copy()))
    return out


def scan_bucket(bucket, state):
    ho_p = PACKED / f"heldout_{bucket}.bin"
    tr_p = PACKED / f"train_{bucket}.bin"
    ho = np.memmap(ho_p, dtype=np.uint16, mode="r")
    tr = np.memmap(tr_p, dtype=np.uint16, mode="r")

    rng = np.random.default_rng(SEED)
    hw = windows_from(ho, WIN, N_WINDOWS, rng)
    # уникальные по содержимому
    uniq = {}
    for s, w in hw:
        h = hashlib.sha256(w.tobytes()).hexdigest()
        if h not in uniq:
            uniq[h] = (s, w)
    print(f"\n[{bucket}] окон held-out взято: {len(hw)}, "
          f"уникальных по содержимому: {len(uniq)}")
    print(f"    held-out токенов: {len(ho):,}, train токенов: {len(tr):,}")

    # подписи held-out
    ho_sums = np.array([int(w.sum()) for _, w in uniq.values()],
                       dtype=np.int64)
    ho_sq = np.array([int((w.astype(np.int64) ** 2).sum())
                      for _, w in uniq.values()], dtype=np.int64)
    ho_vals = list(uniq.values())

    found = []
    n_tr = len(tr)
    start = state.get("offset", 0)
    if start >= WIN - 1:
        start = WIN - 1
    state["bucket"] = bucket
    state["offset"] = start
    state["found"] = found
    save(state)

    av, _ = wait_ram(f"{bucket} старт", state)
    t0 = time.time()
    blocks = 0
    pos = start
    while pos < n_tr - WIN:
        end = min(pos + BLOCK + OVERLAP, n_tr)
        seg = np.asarray(tr[pos:end], dtype=np.uint16)
        m = len(seg) - WIN + 1
        if m <= 0:
            break
        seg64 = seg.astype(np.int64)
        cs = np.cumsum(seg64, dtype=np.int64)
        cs2 = np.cumsum(seg64 * seg64, dtype=np.int64)
        w_sum = cs[WIN - 1:] - np.concatenate(([0], cs[:-WIN]))[:m]
        w_sq = cs2[WIN - 1:] - np.concatenate(([0], cs2[:-WIN]))[:m]
        del cs, cs2, seg64
        # кандидаты по подписи
        cand = np.where(np.isin(w_sum, ho_sums) & np.isin(w_sq, ho_sq))[0]
        for ci in cand:
            ci = int(ci)
            w = seg[ci:ci + WIN]
            for h, (s0, hw_) in uniq.items():
                if np.array_equal(w, hw_):
                    found.append({"heldout_offset": int(s0),
                                  "train_offset": pos + ci,
                                  "bucket": bucket,
                                  "sha256": h})
                    print(f"    *** НАЙДЕНО: held-out@{s0} == train@"
                          f"{pos+ci} ({bucket})")
        del seg, w_sum, w_sq
        pos = end - OVERLAP
        state["offset"] = pos
        save(state)
        blocks += 1
        av, _ = wait_ram(f"{bucket} блок {blocks}", state)
        if blocks % 5 == 0 or pos >= n_tr - WIN:
            el = time.time() - t0
            print(f"    {bucket}: блок {blocks}, позиция {pos:,}/"
                  f"{n_tr:,}, найдено {len(found)}, RAM {av:.1f} ГБ, "
                  f"{el/60:.1f} мин")

    state["bucket"] = bucket
    state["offset"] = n_tr
    state["found"] = found
    state["done_buckets"] = sorted(set(state.get("done_buckets", [])
                                       + [bucket]))
    save(state)
    print(f"\n[{bucket}] ГОТОВО: найдено {len(found)} из "
          f"{len(uniq)} окон held-out")
    return {"bucket": bucket,
            "n_windows_taken": len(hw),
            "n_unique": len(uniq),
            "n_found": len(found),
            "examples": found[:5]}


def main():
    buckets = sys.argv[1:] or ["en", "edu"]
    state = {}
    if PROGRESS.exists():
        state = json.loads(PROGRESS.read_text(encoding="utf-8"))
    state.setdefault("bucket", buckets[0])
    state.setdefault("offset", 0)
    state.setdefault("found", [])
    state.setdefault("done_buckets", [])

    results = []
    for b in buckets:
        if b in state.get("done_buckets", []):
            print(f"[{b}] уже проверен - пропускаю")
            continue
        r = scan_bucket(b, state)
        results.append(r)

    print("\n" + "=" * 74)
    print("ИТОГ")
    print("=" * 74)
    for r in results:
        print(f"  {r['bucket']}: окон held-out {r['n_windows_taken']} "
              f"(уникальных {r['n_unique']}), найдено в train "
              f"**{r['n_found']}**")
        for e in r["examples"][:5]:
            print(f"      held-out@{e['heldout_offset']} == "
                  f"train@{e['train_offset']}")
    print(f"\nпрогресс: {PROGRESS}")


if __name__ == "__main__":
    main()
