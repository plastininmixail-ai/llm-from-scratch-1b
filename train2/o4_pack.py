"""
О4.1 — упаковка корпуса в uint16 .bin + сайдкар .idx + meta.json.

Формат: каждый документ = [BOS] + токены + [EOS]; EOS стоит МЕЖДУ
документами (в начале файла — BOS). Vocab 32000 < 65536, поэтому
uint16 достаточен (2 байта на токен).

Устойчивость к обрыву (выключили свет):
  * state_<name>.json — номер исходной строки, байтовое смещение в
    исходном файле, число записанных токенов и документов;
  * при перезапуске .bin обрезается до tok_written*2 байт, .idx — до
    n_docs*REC, исходник читается с сохранённого смещения;
  * состояние пишется атомарно: temp + os.replace.

Сайдкар .idx — фиксированная запись 48 байт на документ:
    src_byte_offset, src_line_no, tok_start, n_tok, sha1(text)[:16]
Нужен для проверки «декод 3 случайных кусков совпадает с исходным
текстом»: по src_byte_offset восстанавливаем оригинальную строку.

    python o4_pack.py --bucket ru --split train
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import struct
import time
from pathlib import Path

import numpy as np

T2 = Path(r"C:/Users/mixai/Desktop/llm-from-scratch/train2")
CORPUS = T2 / "corpus"
PACKED = T2 / "packed"
SPM_MODEL = T2 / "tokenizer" / "osa-tokenizer-32k.model"

BOS_ID = 1
EOS_ID = 2
REC = struct.Struct("<qqqq16s")   # 48 bytes per document


# ----------------------------------------------------------------- workers
_SP = None


def _init_worker():
    global _SP
    import sentencepiece as spm
    _SP = spm.SentencePieceProcessor(model_file=str(SPM_MODEL))


def _encode_batch(batch):
    """batch: list[str] -> list[list[int]] (без BOS/EOS)"""
    return [_SP.encode(t, out_type=int) for t in batch]


# ------------------------------------------------------------------- state
def save_state(state_path, st):
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    os.replace(tmp, state_path)


def load_state(state_path):
    if state_path.exists():
        try:
            return json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def read_batches(path, start_offset, batch_chars=250_000):
    """Yields (list[(byte_offset, text)], line_no).

    ВАЖНО: для каждого документа сохраняется СМЕЩЕНИЕ ЕГО НАЧАЛА в
    исходном файле. Первая версия писала смещение конца батча — по
    нему нельзя восстановить конкретный документ (это и вскрыла
    проверка декода: sha не совпал).
    """
    with open(path, "rb") as f:
        if start_offset:
            f.seek(start_offset)
        line_no = 0
        buf = []
        buf_chars = 0
        while True:
            off = f.tell()
            raw = f.readline()
            if not raw or not raw.endswith(b"\n"):
                break
            line_no += 1
            try:
                text = json.loads(raw.decode("utf-8")).get("text", "")
            except Exception:
                text = ""
            if text:
                buf.append((off, text))
                buf_chars += len(text)
            if buf_chars >= batch_chars:
                yield buf, line_no, f.tell()
                buf = []
                buf_chars = 0
        if buf:
            yield buf, line_no, f.tell()


# -------------------------------------------------------------------- pack
def pack(bucket, split, workers=6, ckpt_docs=20000, ckpt_secs=30.0):
    src = CORPUS / f"{split}_{bucket}.jsonl"
    if not src.exists():
        print(f"  {split}_{bucket}.jsonl: MISSING, skipped", flush=True)
        return None
    name = f"{split}_{bucket}"
    PACKED.mkdir(parents=True, exist_ok=True)
    bin_path = PACKED / f"{name}.bin"
    idx_path = PACKED / f"{name}.idx"
    state_path = PACKED / f"state_{name}.json"

    st = load_state(state_path)
    if st and st.get("done"):
        print(f"  {name}: already done ({st['tokens']:,} tok), skipped",
              flush=True)
        return st
    if st:
        start_offset = st["src_offset"]
        tok_written = st["tokens"]
        n_docs = st["docs"]
        with open(bin_path, "r+b") as f:
            f.truncate(tok_written * 2)
        with open(idx_path, "r+b") as f:
            f.truncate(n_docs * REC.size)
        print(f"  {name}: RESUME from byte {start_offset:,}, "
              f"{tok_written:,} tok, {n_docs:,} docs", flush=True)
    else:
        start_offset = 0
        tok_written = 0
        n_docs = 0
        bin_path.write_bytes(b"")
        idx_path.write_bytes(b"")

    t0 = time.time()
    last_ckpt = time.time()
    fout = open(bin_path, "r+b")
    fout.seek(tok_written * 2)
    fidx = open(idx_path, "r+b")
    fidx.seek(n_docs * REC.size)

    def do_checkpoint(src_off):
        nonlocal last_ckpt
        fout.flush()
        os.fsync(fout.fileno())
        fidx.flush()
        os.fsync(fidx.fileno())
        save_state(state_path, {
            "src_offset": src_off,
            "tokens": tok_written,
            "docs": n_docs,
            "bytes": tok_written * 2,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        last_ckpt = time.time()

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(workers, initializer=_init_worker)
    src_off = start_offset
    try:
        for items, line_no, next_off in read_batches(src, start_offset):
            texts = [t for _, t in items]
            res = pool.map(_encode_batch, [texts])
            encoded = res[0]
            np_flat = []
            recs = []
            tok_cursor = tok_written
            for (off, text), ids in zip(items, encoded):
                toks = [BOS_ID] + ids + [EOS_ID]
                np_flat.extend(toks)
                sha = hashlib.sha1(text.encode("utf-8")).digest()[:16]
                recs.append(REC.pack(off, line_no, tok_cursor, len(toks), sha))
                tok_cursor += len(toks)
            fout.write(np.asarray(np_flat, dtype=np.uint16).tobytes())
            fidx.write(b"".join(recs))
            tok_written = tok_cursor
            n_docs += len(items)
            src_off = next_off
            if time.time() - last_ckpt > ckpt_secs or \
                    n_docs % ckpt_docs < len(items):
                do_checkpoint(src_off)
                print(f"    {name}: {n_docs:,} docs, {tok_written:,} tok, "
                      f"{time.time()-t0:.0f}s", flush=True)
        # final checkpoint BEFORE closing the files
        do_checkpoint(src_off)
        save_state(state_path, {
            "src_offset": src_off,
            "tokens": tok_written,
            "docs": n_docs,
            "bytes": tok_written * 2,
            "done": True,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
    finally:
        pool.close()
        pool.join()
        fout.close()
        fidx.close()

    dt = time.time() - t0
    print(f"  {name}: DONE {n_docs:,} docs, {tok_written:,} tok, "
          f"{tok_written*2/1e9:.2f} GB, {dt:.0f}s "
          f"({tok_written/dt/1e3:.1f} ktok/s)", flush=True)
    return {"docs": n_docs, "tokens": tok_written, "seconds": dt}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="ru")
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    pack(a.bucket, a.split, workers=a.workers)
