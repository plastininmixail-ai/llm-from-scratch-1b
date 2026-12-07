"""
О4.1 — проверка упаковки: декод 3 случайных кусков из каждого .bin
совпадает с исходным текстом.

Как проверяется:
  * из .idx берётся случайный документ (tok_start, n_tok, src_byte
    offset, sha1 текста);
  * токены этого документа декодируются из .bin через SPM;
  * исходный текст восстанавливается из исходного jsonl по
    src_byte offset (ближайшая строка с этим смещением) — и
    сверяется: (а) sha1 совпадает, (б) нормализованный декод равен
    нормализованному исходнику.

Нормализация: SPM добавляет ▁ (пробел) в начало фрагмента и может
склеивать пробелы — сравниваем по «схлопнутой» последовательности
непробельных символов.

    python o4_verify_pack.py
"""
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

import numpy as np

T2 = Path(r"C:/Users/mixai/Desktop/llm-from-scratch/train2")
CORPUS = T2 / "corpus"
PACKED = T2 / "packed"
SPM_MODEL = T2 / "tokenizer" / "osa-tokenizer-32k.model"
REC = struct.Struct("<qqqq16s")


def norm(s):
    return "".join(s.split())


def main():
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=str(SPM_MODEL))
    meta = json.loads((PACKED / "meta.json").read_text(encoding="utf-8"))
    all_ok = True
    results = []
    rng = random.Random(4242)
    for entry in meta["files"]:
        name = Path(entry["file"]).stem
        bin_path = PACKED / entry["file"]
        idx_path = PACKED / entry["index_file"]
        src_path = CORPUS / f"{entry['split']}_{entry['bucket']}.jsonl"
        n_docs = entry["documents"]
        if n_docs == 0:
            continue
        idx = np.memmap(idx_path, dtype=np.dtype([("off", "<i8"),
                                                  ("line", "<i8"),
                                                  ("tok", "<i8"),
                                                  ("ntok", "<i8"),
                                                  ("sha", "S16")]),
                        mode="r")
        data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        # выбираем 3 случайных документа
        picks = sorted(rng.sample(range(n_docs), min(3, n_docs)))
        # читаем исходный jsonl и строим индекс смещение->строка
        by_off = {}
        with open(src_path, "rb") as f:
            off = 0
            for line in f:
                by_off[off] = line
                off += len(line)
        for p in picks:
            rec = idx[p]
            toks = np.asarray(data[rec["tok"]:rec["tok"] + rec["ntok"]],
                              dtype=np.int64)
            ids = [int(t) for t in toks]
            # убираем BOS/EOS по краям
            body = ids[1:-1] if ids and ids[0] == 1 else ids
            if body and body[-1] == 2:
                body = body[:-1]
            dec = sp.decode(body)
            raw_line = by_off.get(int(rec["off"]))
            ok = False
            detail = ""
            if raw_line is not None:
                try:
                    orig = json.loads(raw_line.decode("utf-8")).get("text", "")
                except Exception:
                    orig = ""
                sha = hashlib.sha1(orig.encode("utf-8")).digest()[:16]
                # numpy S16 отбрасывает конечные нулевые байты, поэтому
                # сравниваем по префиксу той длины, что реально записано
                stored = bytes(rec["sha"])
                sha_match = (stored == sha[:len(stored)])
                txt_match = (norm(dec) == norm(orig))
                ok = sha_match and txt_match
                detail = (f"sha={'OK' if sha_match else 'FAIL'} "
                          f"text={'OK' if txt_match else 'FAIL'} "
                          f"orig={len(orig)}ch dec={len(dec)}ch")
            else:
                detail = "source line not found"
            results.append({"file": entry["file"], "doc": p, "ok": ok,
                            "n_tok": int(rec["ntok"]), "detail": detail})
            if not ok:
                all_ok = False
            print(f"  {entry['file']} doc#{p}: "
                  f"{'OK' if ok else 'FAIL'} ({detail})", flush=True)
    print("\n=== ИТОГ ===")
    n_ok = sum(1 for r in results if r["ok"])
    print(f"проверено {len(results)} кусков, совпало {n_ok}")
    print("ВЕРДИКТ:", "PASS" if all_ok and results else "FAIL")
    (T2 / "o4_pack_verify.json").write_text(json.dumps(
        {"results": results, "pass": bool(all_ok and results)},
        indent=1, ensure_ascii=False), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
