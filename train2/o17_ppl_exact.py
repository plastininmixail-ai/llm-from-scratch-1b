"""
О17 п.3: ЧЕСТНОЕ СРАВНЕНИЕ ЭТАЛОН vs GGUF НА ОДНИХ И ТЕХ ЖЕ TOKEN ID.

ПОЧЕМУ НЕ llama-perplexity.exe:
  Он токенизирует ТЕКСТ сам (common_tokenize) - то есть id в GGUF
  и id в PyTorch разойдутся после decode->encode. А Фил требует
  сравнения на ОДНИХ и тех же id. Поэтому работаем через прямой
  API llama.dll (ctypes) и подаём готовые id из heldout_*.bin.

ПРОТОКОЛ (воспроизведён из tools/perplexity/perplexity.cpp, b12855):
  - chunk = tokens[i*n_ctx : (i+1)*n_ctx], БЕЗ перекрытия
  - первый токен каждого chunk заменяется на BOS (j==0)
  - RoPE-позиции внутри chunk: 0..n_ctx-1
  - logits запрашиваются только для pos >= first, где first = n_ctx/2
  - логит на позиции p предсказывает токен p+1
  - PPL = exp(сумма NLL / число оценённых токенов)

ЭТАЛОН (п.2): transformers LlamaForCausalLM, исходные веса,
RoPE split-half - ровно схема обучения.
"""
import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")
T2 = ROOT / "train2"
WORK = T2 / "eval_77920"
PACKED = T2 / "packed"
HIVE = Path(r"C:/Users/mixai/Desktop/hive/llama.cpp")
sys.path.insert(0, str(T2))

from o4_model import build_config, build_model  # noqa: E402

N_CTX = 512
N_BUCKETS = ("ru", "en", "edu")
N_SEG = 12          # отрезков по 513 токенов на бакет
VOCAB = 32000

# --------------------------------------------------------------------------
# ctypes-обвязка llama.dll
# --------------------------------------------------------------------------
LLAMA_TOKEN = ctypes.c_int32
LLAMA_POS = ctypes.c_int32
LLAMA_SEQ_ID = ctypes.c_int32


class LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(LLAMA_TOKEN)),
        ("embd", ctypes.c_void_p),
        ("pos", ctypes.POINTER(LLAMA_POS)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(LLAMA_SEQ_ID))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.c_void_p),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
    ]


class Llama:
    def __init__(self, gguf_path, n_ctx, n_threads=8):
        os_dir = str(HIVE)
        if os_dir not in _os.environ["PATH"]:
            _os.environ["PATH"] = os_dir + ";" + _os.environ["PATH"]
        self.lib = ctypes.CDLL(str(HIVE / "llama.dll"))
        # ggml-бэкенды грузим отдельно (llama.dll их не тянет сам)
        self.ggml = ctypes.CDLL(str(HIVE / "ggml.dll"))
        self.ggml.ggml_backend_load_all_from_path.restype = None
        self.ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        self.ggml.ggml_backend_load_all_from_path(str(HIVE).encode("utf-8"))
        self.ggml.ggml_backend_load_all.restype = None
        self.ggml.ggml_backend_load_all.argtypes = []
        self.ggml.ggml_backend_load_all()
        L = self.lib
        L.llama_backend_init()
        # глушим подробный лог llama.cpp (он идёт в stderr)
        try:
            L.llama_log_set.restype = None
            L.llama_log_set.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            L.llama_log_set(None, None)
        except Exception:
            pass
        L.llama_model_default_params.restype = LlamaModelParams
        L.llama_model_default_params.argtypes = []
        L.llama_context_default_params.restype = LlamaContextParams
        L.llama_context_default_params.argtypes = []
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 0
        L.llama_model_load_from_file.restype = ctypes.c_void_p
        L.llama_model_load_from_file.argtypes = [ctypes.c_char_p,
                                                 ctypes.POINTER(LlamaModelParams)]
        self.model = L.llama_model_load_from_file(
            str(gguf_path).encode("utf-8"), ctypes.byref(mp))
        if not self.model:
            raise RuntimeError(f"не загрузилась модель {gguf_path}")
        cp = L.llama_context_default_params()
        cp.n_ctx = n_ctx
        cp.n_batch = n_ctx
        cp.n_ubatch = n_ctx
        cp.n_seq_max = 1
        cp.n_threads = n_threads
        cp.n_threads_batch = n_threads
        cp.embeddings = False
        L.llama_init_from_model.restype = ctypes.c_void_p
        L.llama_init_from_model.argtypes = [ctypes.c_void_p,
                                           ctypes.POINTER(LlamaContextParams)]
        self.ctx = L.llama_init_from_model(self.model, ctypes.byref(cp))
        if not self.ctx:
            raise RuntimeError("не создался контекст")
        L.llama_model_get_vocab.restype = ctypes.c_void_p
        L.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        self.vocab = L.llama_model_get_vocab(self.model)
        L.llama_vocab_n_tokens.restype = ctypes.c_int32
        L.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
        self.n_vocab = L.llama_vocab_n_tokens(self.vocab)
        L.llama_vocab_bos.restype = LLAMA_TOKEN
        L.llama_vocab_bos.argtypes = [ctypes.c_void_p]
        self.bos = L.llama_vocab_bos(self.vocab)
        L.llama_vocab_get_add_bos.restype = ctypes.c_bool
        L.llama_vocab_get_add_bos.argtypes = [ctypes.c_void_p]
        self.add_bos = bool(L.llama_vocab_get_add_bos(self.vocab))
        L.llama_get_memory.restype = ctypes.c_void_p
        L.llama_get_memory.argtypes = [ctypes.c_void_p]
        L.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        L.llama_decode.restype = ctypes.c_int32
        L.llama_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(LlamaBatch)]
        L.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)
        L.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]

    def free(self):
        L = self.lib
        L.llama_free.argtypes = [ctypes.c_void_p]
        L.llama_model_free.argtypes = [ctypes.c_void_p]
        L.llama_backend_free()
        try:
            L.llama_free(self.ctx)
            L.llama_model_free(self.model)
        except Exception:
            pass


import os as _os  # noqa: E402


def llama_nll_and_top1(ll, ids):
    """
    Прогоняет ОДИН chunk (512 токенов) по протоколу llama-perplexity:
      - первый токен -> BOS
      - logits берём для pos >= n_ctx/2
    ids: 513 токенов = 512 в окне + 1 цель для последней позиции.
    """
    L = ll.lib
    n_ctx = N_CTX
    first = n_ctx // 2
    toks = list(ids[:n_ctx])
    if ll.add_bos:
        toks[0] = ll.bos

    # батч: все токены chunk, logits нужны только с pos >= first
    n = n_ctx
    tok_arr = (LLAMA_TOKEN * n)(*toks)
    pos_arr = (LLAMA_POS * n)(*range(n))
    nseq_arr = (ctypes.c_int32 * n)(*([1] * n))
    seq_arr = (ctypes.POINTER(LLAMA_SEQ_ID) * n)()
    seq_one = (LLAMA_SEQ_ID * 1)(0)
    for i in range(n):
        seq_arr[i] = seq_one
    log_arr = (ctypes.c_int8 * n)(*([1 if p >= first else 0 for p in range(n)]))

    batch = LlamaBatch()
    batch.n_tokens = n
    batch.token = tok_arr
    batch.embd = None
    batch.pos = pos_arr
    batch.n_seq_id = nseq_arr
    batch.seq_id = seq_arr
    batch.logits = log_arr

    L.llama_memory_clear(L.llama_get_memory(ll.ctx), True)
    rc = L.llama_decode(ll.ctx, ctypes.byref(batch))
    if rc != 0:
        raise RuntimeError(f"llama_decode вернул {rc}")

    # логиты: llama_get_logits_ith(ctx, i) - i это ИНДЕКС ТОКЕНА В БАТЧЕ
    # (output_resolve_row переводит его в строку выхода через output_ids)
    logits = []
    for p in range(first, n):
        ptr = L.llama_get_logits_ith(ll.ctx, p)
        if not ptr:
            raise RuntimeError(f"нет логитов для p={p}")
        logits.append(np.ctypeslib.as_array(ptr, shape=(ll.n_vocab,)))
    Lg = np.stack(logits)  # (n_ctx-first, n_vocab)

    # цели: токен p+1 для каждой оценённой позиции p
    tgt = np.array(list(ids[first + 1:n_ctx + 1]), dtype=np.int64)
    assert len(tgt) == Lg.shape[0]
    # log-softmax
    m = Lg.max(axis=1, keepdims=True)
    lse = m[:, 0] + np.log(np.exp(Lg - m).sum(axis=1))
    logp = Lg[np.arange(len(tgt)), tgt] - lse
    nll = -logp
    top1 = (Lg.argmax(axis=1) == tgt).mean()
    return float(nll.sum()), int(len(tgt)), float(top1), Lg, tgt, logp


# --------------------------------------------------------------------------
# Эталон PyTorch
# --------------------------------------------------------------------------
print("=" * 76)
print("О17 п.3: PPL - эталон (PyTorch, схема обучения) vs GGUF, ОДНИ И ТЕХ ЖЕ id")
print("=" * 76)

ck = torch.load(str(WORK / "checkpoint_77920.pt"), map_location="cpu",
                 weights_only=False)
meta = ck.get("meta") or {}
cfgd = meta.get("config") or {}
cfg = build_config(
    hidden=cfgd["hidden_size"], layers=cfgd["num_hidden_layers"],
    heads=cfgd["num_attention_heads"],
    kv_heads=cfgd.get("num_key_value_heads", cfgd["num_attention_heads"]),
    vocab=cfgd["vocab_size"], inter=cfgd["intermediate_size"],
)
ref = build_model(cfg)
sd = ck.get("model") or ck.get("model_state")
ref.load_state_dict(sd, strict=True)
ref.eval()
print(f"  эталон: {type(ref).__name__}, {sum(p.numel() for p in ref.parameters()):,} парам.")
print(f"  веса - исходные из checkpoint (без permute), RoPE split-half")


@torch.no_grad()
def torch_nll(ids):
    """Тот же протокол на эталоне: BOS в начало, оценка со 2-й половины.

    ids: 513 токенов = 512 в окне + 1 цель для последней позиции.
    """
    n_ctx = N_CTX
    first = n_ctx // 2
    t = list(ids[:n_ctx])
    t[0] = 1  # BOS (add_bos=True у GGUF, проверено)
    inp = torch.tensor([t], dtype=torch.long)
    logits = ref(input_ids=inp).logits[0].float()
    Lg = logits[first:n_ctx]        # позиции first..n_ctx-1 (256 шт)
    tgt = torch.tensor(list(ids[first + 1:n_ctx + 1]), dtype=torch.long)
    lp = torch.log_softmax(Lg, dim=-1)
    nll = -lp[torch.arange(len(tgt)), tgt]
    top1 = (Lg.argmax(-1) == tgt).float().mean().item()
    return (float(nll.sum()), int(len(tgt)), float(top1), Lg.numpy(),
            tgt.numpy(), lp[torch.arange(len(tgt)), tgt].numpy())


# --------------------------------------------------------------------------
# Данные: отрезки из heldout_*.bin
# --------------------------------------------------------------------------
print()
print(f"  данные: {PACKED}/heldout_<bucket>.bin, по {N_SEG} отрезков "
      f"x {N_CTX} токенов, n_ctx={N_CTX}")
segs = {}
for bucket in N_BUCKETS:
    raw = np.fromfile(str(PACKED / f"heldout_{bucket}.bin"), dtype=np.uint16)
    n = len(raw)
    starts = [int(i * (n - N_CTX - 1) / N_SEG) for i in range(N_SEG)]
    segs[bucket] = [raw[s:s + N_CTX + 1].astype(np.int64) for s in starts]
    print(f"    {bucket}: heldout {n:,} токенов, взято {len(segs[bucket])} отрезков")

results = {}
for gguf_name in ("model-f16.gguf", "model-q8_0.gguf"):
    gpath = WORK / gguf_name
    if not gpath.exists():
        print(f"\n### {gguf_name}: НЕТ ФАЙЛА - пропускаю")
        continue
    print()
    print("=" * 76)
    print(f"### {gguf_name}")
    print("=" * 76)
    ll = Llama(gpath, N_CTX)
    print(f"  загружена: n_vocab={ll.n_vocab} add_bos={ll.add_bos} bos={ll.bos}")
    per_bucket = {}
    t0 = time.time()
    for bucket in N_BUCKETS:
        tot_t = tot_l = 0.0
        tot_c = 0
        top1_gguf_sum = 0.0
        top1_ref_sum = 0.0
        d_logp_max = 0.0
        d_logp_sum = 0.0
        d_logp_n = 0
        for ids in segs[bucket]:
            s_l, n_t, top1, Lg, tgt, logp = llama_nll_and_top1(ll, ids)
            s_t, n_t2, top1t, Lg_t, tgt_t, logp_t = torch_nll(ids)
            assert n_t == n_t2
            # сверка: те же цели?
            assert (tgt == tgt_t).all(), "цели разошлись!"
            d = np.abs(logp - logp_t)
            d_logp_max = max(d_logp_max, float(d.max()))
            d_logp_sum += float(d.sum())
            d_logp_n += len(d)
            top1_gguf_sum += top1
            top1_ref_sum += top1t
            tot_t += s_t
            tot_l += s_l
            tot_c += n_t
        loss_t = tot_t / tot_c
        loss_l = tot_l / tot_c
        ppl_t = math.exp(min(20.0, loss_t))
        ppl_l = math.exp(min(20.0, loss_l))
        rel = abs(ppl_l - ppl_t) / ppl_t * 100.0
        rel_loss = abs(loss_l - loss_t) / loss_t * 100.0
        per_bucket[bucket] = {
            "ppl_reference": ppl_t, "ppl_gguf": ppl_l,
            "loss_reference": loss_t, "loss_gguf": loss_l,
            "rel_ppl_pct": rel, "rel_loss_pct": rel_loss,
            "n_tokens": tot_c,
            "mean_abs_delta_logp": d_logp_sum / max(1, d_logp_n),
            "max_abs_delta_logp": d_logp_max,
            "top1_reference": top1_ref_sum / len(segs[bucket]),
            "top1_gguf": top1_gguf_sum / len(segs[bucket]),
        }
        print(f"  {bucket}: эталон ppl={ppl_t:10.4f}  GGUF ppl={ppl_l:10.4f}  "
              f"Δ={rel:6.2f}%   (loss {loss_t:.5f} / {loss_l:.5f}, Δ {rel_loss:.2f}%)")
        print(f"        top1: эталон {top1_ref_sum/len(segs[bucket])*100:.1f}% "
              f"vs GGUF {top1_gguf_sum/len(segs[bucket])*100:.1f}%;  "
              f"mean|Δ logp|={d_logp_sum/max(1,d_logp_n):.4f}, "
              f"max={d_logp_max:.4f}")
    ll.free()
    results[gguf_name] = per_bucket
    print(f"  время: {time.time()-t0:.0f} с")

out = {
    "protocol": "llama-perplexity (BOS-замена, оценка 2-й половины окна)",
    "n_ctx": N_CTX,
    "n_segments_per_bucket": N_SEG,
    "tokens_per_bucket": N_CTX * N_SEG,
    "source": "train2/packed/heldout_<bucket>.bin (одни и те же id для обеих сторон)",
    "reference": "transformers LlamaForCausalLM 5.24.1, исходные веса, RoPE split-half",
    "results": results,
}
(WORK / "ppl_exact_ids.json").write_text(
    json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"\n  сохранено: {WORK/'ppl_exact_ids.json'}")
