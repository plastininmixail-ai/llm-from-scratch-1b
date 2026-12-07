"""
О4.1 — упаковка всех бакетов + запись meta.json.

    python o4_pack_all.py
"""
import hashlib
import json
import time
from pathlib import Path

from o4_pack import pack, PACKED, T2

BUCKETS = ["ru", "en", "edu", "code"]
SPLITS = ["train", "heldout"]

# Целевые веса смеси (Фил): ru 30 / en 55 / edu 15 / code — сколько есть
TARGET_WEIGHTS = {"ru": 0.30, "en": 0.55, "edu": 0.15}


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    PACKED.mkdir(parents=True, exist_ok=True)
    results = {}
    t0 = time.time()
    for split in SPLITS:
        for b in BUCKETS:
            print(f"[{split}/{b}]", flush=True)
            r = pack(b, split, workers=6)
            if r:
                results[f"{split}_{b}"] = r
    # ---- meta.json ----
    files = []
    for split in SPLITS:
        for b in BUCKETS:
            name = f"{split}_{b}"
            bp = PACKED / f"{name}.bin"
            if not bp.exists():
                continue
            st = json.loads((PACKED / f"state_{name}.json")
                            .read_text(encoding="utf-8"))
            files.append({
                "file": f"{name}.bin",
                "bucket": b,
                "split": split,
                "role": "train" if split == "train" else "heldout",
                "documents": st["docs"],
                "tokens": st["tokens"],
                "bytes": bp.stat().st_size,
                "dtype": "uint16",
                "sha256": sha256_file(bp),
                "index_file": f"{name}.idx",
            })
            print(f"  {name}: {st['docs']:,} docs, {st['tokens']:,} tok, "
                  f"{bp.stat().st_size/1e9:.3f} GB", flush=True)

    train_tokens = {f["bucket"]: f["tokens"] for f in files
                    if f["split"] == "train"}
    total_train = sum(train_tokens.values())
    # веса: целевые для ru/en/edu, code — доля от факта
    weights = {}
    for b in BUCKETS:
        tok = train_tokens.get(b, 0)
        if b == "code":
            weights[b] = tok / total_train if total_train else 0.0
        else:
            weights[b] = TARGET_WEIGHTS[b]
    # нормировка: code добавляется, остальные сжимаются пропорционально
    if weights.get("code", 0) > 0:
        rest = 1.0 - weights["code"]
        base = sum(weights[b] for b in ("ru", "en", "edu"))
        for b in ("ru", "en", "edu"):
            weights[b] = weights[b] / base * rest

    meta = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tokenizer": "osa-tokenizer-32k (sentencepiece BPE, byte_fallback)",
        "dtype": "uint16",
        "layout": "docs separated by EOS; BOS at the start of each doc",
        "files": files,
        "mix_weights": weights,
        "mix_weights_target": TARGET_WEIGHTS,
        "totals": {
            "train_tokens": total_train,
            "train_bytes": sum(f["bytes"] for f in files
                               if f["split"] == "train"),
            "heldout_tokens": sum(f["tokens"] for f in files
                                  if f["split"] == "heldout"),
            "train_gb": round(sum(f["bytes"] for f in files
                                  if f["split"] == "train") / 1e9, 3),
        },
    }
    (PACKED / "meta.json").write_text(json.dumps(meta, indent=1),
                                      encoding="utf-8")
    print("\nmeta.json written:", PACKED / "meta.json")
    print("train tokens:", f"{total_train:,}")
    print("weights:", {k: round(v, 4) for k, v in weights.items()})
    print(f"elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
