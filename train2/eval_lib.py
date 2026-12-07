"""
О18: общая библиотека eval suite.

Бэкенд ОДИН - llama.cpp через прямой API (llama.dll, ctypes).
Почему один, а не два (PyTorch + GGUF):
  - в О17 показано, что GGUF f16 и эталон PyTorch дают РЕЗУЛЬТАТЫ
    с расхождением <=0.003% (f16) и top-1 100%. Различия не в самой
    модели, а в f16-шуме представления.
  - llama.cpp на CPU в 5-10 раз быстрее PyTorch для той же работы.
  - для --compare нужно, чтобы ОБЕ модели считались ОДНИМ кодом.
  - .pt на входе автоконвертируется в GGUF (тот же путь, что в О17),
    поэтому "одинаковые числа" получаются автоматически.

Протокол PPL - ровно как в О17 (см. o17_ppl_exact.py):
  - chunk = 512 токенов, БЕЗ перекрытия
  - первый токен chunk заменяется на BOS
  - logits берём для pos >= n_ctx/2 (вторая половина окна)
  - логит на позиции p предсказывает токен p+1
  - PPL = exp(сумма NLL / число оценённых токенов)
"""
import ctypes
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")
T2 = ROOT / "train2"
HIVE = Path(r"C:/Users/mixai/Desktop/hive/llama.cpp")
PACKED = T2 / "packed"

N_CTX = 512
BUCKETS = ("ru", "en", "edu")
VOCAB = 32000
EOS_ID = 2
BOS_ID = 1


# ===========================================================================
# ctypes-обвязка llama.dll
# ===========================================================================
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


class LlamaSamplerChainParams(ctypes.Structure):
    _fields_ = [("no_perf", ctypes.c_bool)]


class LlamaTokenData(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int32),
        ("logit", ctypes.c_float),
        ("p", ctypes.c_float),
    ]


class LlamaTokenDataArray(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.POINTER(LlamaTokenData)),
        ("size", ctypes.c_size_t),
        ("selected", ctypes.c_int64),
        ("sorted", ctypes.c_bool),
    ]


class Llama:
    """Обёртка над llama.dll: загрузка, декод, логиты, токенизация."""

    def __init__(self, gguf_path, n_ctx=N_CTX, n_threads=8, verbose=False):
        os_dir = str(HIVE)
        if os_dir not in os.environ["PATH"]:
            os.environ["PATH"] = os_dir + ";" + os.environ["PATH"]
        self.gguf_path = Path(gguf_path)
        self.n_ctx = n_ctx
        self.verbose = verbose
        self.lib = ctypes.CDLL(str(HIVE / "llama.dll"))
        self.ggml = ctypes.CDLL(str(HIVE / "ggml.dll"))
        self.ggml.ggml_backend_load_all_from_path.restype = None
        self.ggml.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        self.ggml.ggml_backend_load_all_from_path(str(HIVE).encode("utf-8"))
        self.ggml.ggml_backend_load_all.restype = None
        self.ggml.ggml_backend_load_all.argtypes = []
        self.ggml.ggml_backend_load_all()
        L = self.lib
        L.llama_backend_init()
        if not verbose:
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
            str(self.gguf_path).encode("utf-8"), ctypes.byref(mp))
        if not self.model:
            raise RuntimeError(f"не загрузилась модель {self.gguf_path}")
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
        L.llama_vocab_eos.restype = LLAMA_TOKEN
        L.llama_vocab_eos.argtypes = [ctypes.c_void_p]
        self.eos = L.llama_vocab_eos(self.vocab)
        L.llama_vocab_get_add_bos.restype = ctypes.c_bool
        L.llama_vocab_get_add_bos.argtypes = [ctypes.c_void_p]
        self.add_bos = bool(L.llama_vocab_get_add_bos(self.vocab))
        # декод
        L.llama_get_memory.restype = ctypes.c_void_p
        L.llama_get_memory.argtypes = [ctypes.c_void_p]
        L.llama_memory_clear.restype = None
        L.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        L.llama_decode.restype = ctypes.c_int32
        L.llama_decode.argtypes = [ctypes.c_void_p, ctypes.POINTER(LlamaBatch)]
        L.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)
        L.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        # токенизация
        L.llama_tokenize.restype = ctypes.c_int32
        L.llama_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(LLAMA_TOKEN), ctypes.c_int32,
            ctypes.c_bool, ctypes.c_bool]
        L.llama_token_to_piece.restype = ctypes.c_int32
        L.llama_token_to_piece.argtypes = [
            ctypes.c_void_p, LLAMA_TOKEN, ctypes.c_char_p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_bool]
        L.llama_detokenize.restype = ctypes.c_int32
        L.llama_detokenize.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(LLAMA_TOKEN), ctypes.c_int32,
            ctypes.c_char_p, ctypes.c_int32, ctypes.c_bool, ctypes.c_bool]
        # сэмплеры
        L.llama_sampler_chain_init.restype = ctypes.c_void_p
        L.llama_sampler_chain_init.argtypes = [LlamaSamplerChainParams]
        L.llama_sampler_chain_add.restype = None
        L.llama_sampler_chain_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.llama_sampler_init_greedy.restype = ctypes.c_void_p
        L.llama_sampler_init_greedy.argtypes = []
        L.llama_sampler_init_top_k.restype = ctypes.c_void_p
        L.llama_sampler_init_top_k.argtypes = [ctypes.c_int32]
        L.llama_sampler_init_top_p.restype = ctypes.c_void_p
        L.llama_sampler_init_top_p.argtypes = [ctypes.c_float, ctypes.c_size_t]
        L.llama_sampler_init_min_p.restype = ctypes.c_void_p
        L.llama_sampler_init_min_p.argtypes = [ctypes.c_float, ctypes.c_size_t]
        L.llama_sampler_init_temp.restype = ctypes.c_void_p
        L.llama_sampler_init_temp.argtypes = [ctypes.c_float]
        L.llama_sampler_init_dist.restype = ctypes.c_void_p
        L.llama_sampler_init_dist.argtypes = [ctypes.c_uint32]
        L.llama_sampler_sample.restype = LLAMA_TOKEN
        L.llama_sampler_sample.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int32]
        L.llama_sampler_accept.restype = None
        L.llama_sampler_accept.argtypes = [ctypes.c_void_p, LLAMA_TOKEN]
        L.llama_sampler_free.restype = None
        L.llama_sampler_free.argtypes = [ctypes.c_void_p]
        L.llama_sampler_apply.restype = None
        L.llama_sampler_apply.argtypes = [ctypes.c_void_p,
                                          ctypes.POINTER(LlamaTokenDataArray)]
        L.llama_sampler_init_penalties.restype = ctypes.c_void_p
        L.llama_sampler_init_penalties.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ctypes.c_float, ctypes.c_float]
        # logits -> token_data (для sampler chain)
        L.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)

    # -- освобождение -----------------------------------------------------
    def free(self):
        L = self.lib
        try:
            L.llama_free.argtypes = [ctypes.c_void_p]
            L.llama_model_free.argtypes = [ctypes.c_void_p]
            L.llama_free(self.ctx)
            L.llama_model_free(self.model)
        except Exception:
            pass
        try:
            L.llama_backend_free()
        except Exception:
            pass

    # -- токенизация ------------------------------------------------------
    def tokenize(self, text, add_special=True):
        """Текст -> список id (как llama.cpp: add_special по add_bos)."""
        raw = text.encode("utf-8")
        n = len(raw) + 16
        buf = (LLAMA_TOKEN * n)()
        rc = self.lib.llama_tokenize(
            self.vocab, raw, len(raw), buf, n,
            ctypes.c_bool(add_special), ctypes.c_bool(False))
        if rc < 0:
            raise RuntimeError(f"llama_tokenize вернул {rc} для {text[:40]!r}")
        return list(buf[:rc])

    def detokenize(self, ids, remove_special=True):
        n = len(ids)
        if n == 0:
            return ""
        arr = (LLAMA_TOKEN * n)(*ids)
        size = max(64, n * 16)
        buf = ctypes.create_string_buffer(size)
        rc = self.lib.llama_detokenize(
            self.vocab, arr, n, buf, size,
            ctypes.c_bool(remove_special), ctypes.c_bool(False))
        if rc < 0:
            buf = ctypes.create_string_buffer(-rc + 16)
            self.lib.llama_detokenize(
                self.vocab, arr, n, buf, len(buf),
                ctypes.c_bool(remove_special), ctypes.c_bool(False))
        return buf.value.decode("utf-8", errors="replace")

    # -- декод батча -------------------------------------------------------
    def _decode_batch(self, tokens, want_logits_from=None):
        """Декодирует один батч (последовательность) с нулевой позиции.

        tokens: список id. Если want_logits_from = None -> логиты для всех.
        Возвращает (logits_array | None, n_tokens).
        """
        L = self.lib
        n = len(tokens)
        tok_arr = (LLAMA_TOKEN * n)(*tokens)
        pos_arr = (LLAMA_POS * n)(*range(n))
        nseq_arr = (ctypes.c_int32 * n)(*([1] * n))
        seq_arr = (ctypes.POINTER(LLAMA_SEQ_ID) * n)()
        seq_one = (LLAMA_SEQ_ID * 1)(0)
        for i in range(n):
            seq_arr[i] = seq_one
        if want_logits_from is None:
            flags = [1] * n
        else:
            flags = [1 if p >= want_logits_from else 0 for p in range(n)]
        log_arr = (ctypes.c_int8 * n)(*flags)
        batch = LlamaBatch()
        batch.n_tokens = n
        batch.token = tok_arr
        batch.embd = None
        batch.pos = pos_arr
        batch.n_seq_id = nseq_arr
        batch.seq_id = seq_arr
        batch.logits = log_arr
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        rc = L.llama_decode(self.ctx, ctypes.byref(batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode вернул {rc}")
        if want_logits_from is None:
            return None, n
        rows = []
        for p in range(want_logits_from, n):
            ptr = L.llama_get_logits_ith(self.ctx, p)
            if not ptr:
                raise RuntimeError(f"нет логитов для p={p}")
            rows.append(np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)))
        return np.stack(rows), n

    def logits_all(self, tokens):
        """Логиты для каждой позиции (len(tokens) x n_vocab)."""
        L = self.lib
        n = len(tokens)
        tok_arr = (LLAMA_TOKEN * n)(*tokens)
        pos_arr = (LLAMA_POS * n)(*range(n))
        nseq_arr = (ctypes.c_int32 * n)(*([1] * n))
        seq_arr = (ctypes.POINTER(LLAMA_SEQ_ID) * n)()
        seq_one = (LLAMA_SEQ_ID * 1)(0)
        for i in range(n):
            seq_arr[i] = seq_one
        log_arr = (ctypes.c_int8 * n)(*([1] * n))
        batch = LlamaBatch()
        batch.n_tokens = n
        batch.token = tok_arr
        batch.embd = None
        batch.pos = pos_arr
        batch.n_seq_id = nseq_arr
        batch.seq_id = seq_arr
        batch.logits = log_arr
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        rc = L.llama_decode(self.ctx, ctypes.byref(batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode вернул {rc}")
        rows = []
        for p in range(n):
            ptr = L.llama_get_logits_ith(self.ctx, p)
            if not ptr:
                raise RuntimeError(f"нет логитов для p={p}")
            rows.append(np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)))
        return np.stack(rows)

    # -- PPL по протоколу О17 ---------------------------------------------
    def nll_chunk(self, ids):
        """
        Один chunk по протоколу llama-perplexity.
        ids: 513 токенов = 512 в окне + 1 цель для последней позиции.
        Возвращает (sum_nll, n_scored, top1_rate).
        """
        n_ctx = N_CTX
        first = n_ctx // 2
        toks = list(ids[:n_ctx])
        if self.add_bos:
            toks[0] = self.bos
        Lg, _ = self._decode_batch(toks, want_logits_from=first)
        tgt = np.asarray(list(ids[first + 1:n_ctx + 1]), dtype=np.int64)
        assert len(tgt) == Lg.shape[0]
        m = Lg.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(Lg - m).sum(axis=1))
        logp = Lg[np.arange(len(tgt)), tgt] - lse
        nll = -logp
        top1 = float((Lg.argmax(axis=1) == tgt).mean())
        return float(nll.sum()), int(len(tgt)), top1

    # -- генерация --------------------------------------------------------
    def generate(self, prompt_ids, n_predict=80, mode="greedy",
                 seed=42, temp=0.8, top_p=0.95, top_k=40, min_p=0.05,
                 repeat_penalty=1.0, penalty_last_n=64):
        """
        Генерирует продолжение через ШТАТНЫЙ sampler API llama.cpp
        (llama_sampler_apply) - поэтому repeat_penalty и RNG точно
        такие же, как у llama-completion.exe.

        mode:
          'greedy'   - жадный (sampler_init_greedy)
          'sampling' - top_k -> top_p -> min_p -> temp -> dist(seed)
          'greedy_rp'- жадный + repeat_penalty (штатный параметр
                       декодирования, НЕ фильтр вывода)

        Возвращает (list_of_ids, hit_eos).
        """
        L = self.lib
        chain_p = LlamaSamplerChainParams(no_perf=True)
        chain = L.llama_sampler_chain_init(chain_p)
        if repeat_penalty != 1.0:
            pen = L.llama_sampler_init_penalties(
                self.n_vocab, penalty_last_n, repeat_penalty, 0.0, 0.0)
            L.llama_sampler_chain_add(chain, pen)
        if mode == "greedy" or mode == "greedy_rp":
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_greedy())
        elif mode == "sampling":
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_top_k(top_k))
            L.llama_sampler_chain_add(chain,
                                     L.llama_sampler_init_top_p(top_p, 1))
            L.llama_sampler_chain_add(chain,
                                     L.llama_sampler_init_min_p(min_p, 1))
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_temp(temp))
            L.llama_sampler_chain_add(chain, L.llama_sampler_init_dist(seed))
        else:
            raise ValueError(f"неизвестный режим {mode}")

        toks = list(prompt_ids)
        out = []
        hit_eos = False
        # декодируем prompt целиком, получая логиты последней позиции
        row = self._decode_prompt_logits(toks)
        for _ in range(n_predict):
            tid = self._sampler_pick(chain, row)
            out.append(tid)
            if tid == self.eos:
                hit_eos = True
                break
            L.llama_sampler_accept(chain, tid)
            row = self._decode_one(tid, len(toks))
            toks.append(tid)
        L.llama_sampler_free(chain)
        return out, hit_eos

    def _sampler_pick(self, chain, row):
        """Прогоняет цепочку сэмплеров по массиву логитов."""
        L = self.lib
        n = self.n_vocab
        arr = (LlamaTokenData * n)()
        for i in range(n):
            arr[i].id = i
            arr[i].logit = float(row[i])
            arr[i].p = 0.0
        tda = LlamaTokenDataArray()
        tda.data = arr
        tda.size = n
        tda.selected = -1
        tda.sorted = False
        L.llama_sampler_apply(chain, ctypes.byref(tda))
        if tda.selected < 0:
            return int(np.argmax(row))
        return int(tda.data[tda.selected].id)

    def _decode_prompt_logits(self, tokens):
        """Декодирует prompt (одним батчем) и возвращает логиты последней позиции."""
        L = self.lib
        n = len(tokens)
        tok_arr = (LLAMA_TOKEN * n)(*tokens)
        pos_arr = (LLAMA_POS * n)(*range(n))
        nseq_arr = (ctypes.c_int32 * n)(*([1] * n))
        seq_arr = (ctypes.POINTER(LLAMA_SEQ_ID) * n)()
        seq_one = (LLAMA_SEQ_ID * 1)(0)
        for i in range(n):
            seq_arr[i] = seq_one
        log_arr = (ctypes.c_int8 * n)(*([1] * n))
        batch = LlamaBatch()
        batch.n_tokens = n
        batch.token = tok_arr
        batch.embd = None
        batch.pos = pos_arr
        batch.n_seq_id = nseq_arr
        batch.seq_id = seq_arr
        batch.logits = log_arr
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        rc = L.llama_decode(self.ctx, ctypes.byref(batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode вернул {rc}")
        ptr = L.llama_get_logits_ith(self.ctx, n - 1)
        if not ptr:
            raise RuntimeError("нет логитов для последнего токена prompt")
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()

    def _decode_one(self, token, pos):
        """Инкрементальный декод одного токена (KV-кэш используется)."""
        L = self.lib
        tok_arr = (LLAMA_TOKEN * 1)(token)
        pos_arr = (LLAMA_POS * 1)(pos)
        nseq_arr = (ctypes.c_int32 * 1)(1)
        seq_arr = (ctypes.POINTER(LLAMA_SEQ_ID) * 1)()
        seq_one = (LLAMA_SEQ_ID * 1)(0)
        seq_arr[0] = seq_one
        log_arr = (ctypes.c_int8 * 1)(1)
        batch = LlamaBatch()
        batch.n_tokens = 1
        batch.token = tok_arr
        batch.embd = None
        batch.pos = pos_arr
        batch.n_seq_id = nseq_arr
        batch.seq_id = seq_arr
        batch.logits = log_arr
        rc = L.llama_decode(self.ctx, ctypes.byref(batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode вернул {rc}")
        ptr = L.llama_get_logits_ith(self.ctx, 0)
        if not ptr:
            raise RuntimeError("нет логитов после инкрементального декода")
        return np.ctypeslib.as_array(ptr, shape=(self.n_vocab,)).copy()


# ===========================================================================
# Авто-метрики генераций (без хардкод-оценок смысла)
# ===========================================================================
def distinct_n(tokens, n):
    """Доля уникальных n-грамм (слов) среди всех n-грамм."""
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


def repeat_4gram_fraction(tokens):
    """Доля 4-грамм (слов), встречающихся более одного раза."""
    if len(tokens) < 4:
        return 0.0
    grams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 4 + 1)]
    from collections import Counter
    c = Counter(grams)
    return sum(v - 1 for v in c.values()) / len(grams)


def generation_metrics(text, n_tokens=None, hit_eos=False):
    """Авто-метрики одного вывода. Без оценок смысла."""
    words = text.split()
    toks = words
    m = {
        "n_words": len(words),
        "n_chars": len(text),
        "distinct_1": distinct_n(toks, 1),
        "distinct_2": distinct_n(toks, 2),
        "repeat_4gram_frac": repeat_4gram_fraction(toks),
        "empty": len(text.strip()) == 0,
        "hit_eos": bool(hit_eos),
        "early_eos": bool(hit_eos and len(words) < 5),
    }
    if n_tokens is not None:
        m["n_tokens"] = int(n_tokens)
    return m


# ===========================================================================
# Скоринг продолжений (факт-тест): средний logprob продолжения
# ===========================================================================
def score_continuations(ll, prefix, continuations, add_bos=True):
    """
    Для каждого продолжения считает средний logprob его токенов
    при условии prefix+continuation (teacher forcing).

    Возвращает список (continuation, mean_logprob, sum_logprob, n_tokens).
    """
    pre = ll.tokenize(prefix, add_special=add_bos)
    out = []
    for cont in continuations:
        full = ll.tokenize(prefix + cont, add_special=add_bos)
        if len(full) <= len(pre):
            # продолжение не добавило токенов - пропускаем
            out.append((cont, float("-inf"), float("-inf"), 0))
            continue
        # выравниваем: префикс должен совпасть
        if full[:len(pre)] != pre:
            # токенизация не аддитивна - ищем общий префикс и
            # считаем logprob только по хвосту, контекст = full
            k = 0
            while k < min(len(pre), len(full)) and pre[k] == full[k]:
                k += 1
        else:
            k = len(pre)
        Lg = ll.logits_all(full)
        # позиция p предсказывает токен p+1; оцениваем токены k..len(full)-1
        start = max(1, k)
        lp = []
        for p in range(start, len(full)):
            row = Lg[p - 1]
            m = row.max()
            lse = m + math.log(float(np.exp(row - m).sum()))
            lp.append(float(row[full[p]] - lse))
        if not lp:
            out.append((cont, float("-inf"), float("-inf"), 0))
            continue
        out.append((cont, float(np.mean(lp)), float(np.sum(lp)), len(lp)))
    return out
