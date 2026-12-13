"""
О4.3 — train_pilot.py: обучение пилота 150M (Llama-совместимого).

Что делает:
  * сэмплирование по весам смеси (ru 30 / en 55 / edu 15 / code — по
    факту) из упакованных uint16 .bin (train2/packed/);
  * AdamW (betas 0.9/0.95, weight decay 0.1, grad clip 1.0);
  * warmup + cosine decay;
  * чекпоинт каждые ~15 мин И по штатной остановке: модель,
    оптимизатор, шедулер, позиция данных, RNG-состояния.
    Атомарно (temp + os.replace);
  * --resume продолжает ровно с того места (номер шага, состояние
    оптимизатора/шедулера/RNG, поток данных);
  * лог: train loss, токены/с; каждые N шагов — val loss и perplexity
    ОТДЕЛЬНО по ru / en / edu на held-out;
  * в конце: save_pretrained -> GGUF -> llama-cli.

ВАЖНО про LR: LambdaLR(base_lr) УМНОЖАЕТ base_lr на результат
лямбды. Поэтому лямбда обязана возвращать ФАКТОР (0..1), а не
абсолютный lr. Первая версия возвращала абсолютный — получалось
3e-4 * 3e-4 = 9e-8, обучение почти не шло. Микро-тест это вскрыл.

Штатная остановка:
  * на Linux (аренда) — SIGTERM обрабатывается, чекпоинт пишется;
  * на Windows os.kill(pid, SIGTERM) вызывает TerminateProcess, и
    Python-обработчик НЕ выполняется. Поэтому дополнительно:
      - ловится SIGBREAK (Ctrl+Break, работает при
        CREATE_NEW_PROCESS_GROUP);
      - и есть --stop-file: появление файла просит обучение
        остановиться штатно (кроссплатформенно).
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import shutil
import signal
import tempfile
import threading
import time
from pathlib import Path

# О5 (Kaggle) — DDP. torch.distributed доступен всегда, но инициализируется
# только когда скрипт запущен через torchrun.
import torch.distributed as dist

# Число потоков OpenMP/MKL должно быть задано ДО импорта torch:
# иначе MKL внутри свёрток собирает команду потоков по-своему, и
# fp32-суммы различаются между двумя запусками с одинаковым seed.
_DEFAULT_THREADS = os.environ.get("OSA_THREADS", "1")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = _DEFAULT_THREADS

import numpy as np
import torch
import torch.nn.functional as F

# Каталог скрипта — чтобы работать на любой машине (в т.ч. на аренде
# с Linux), без жёстких путей.
T2 = Path(__file__).resolve().parent
PACKED = T2 / "packed"


# ---- О27: ЗАЩИТА ОТ ДВОЙНОГО ЗАПУСКА ----
# 05.12 два прогона Kaggle шли одновременно в один HF-репо чекпоинтов
# (застрявший в очереди #22 + перезапуск #23): сожгли всю квоту GPU и
# раздули хранилище HF. Модуль o27_run_lock даёт run_id, лок на
# репозиторий (run_lock.json) и сторож хранилища.
try:
    import o27_run_lock as O27
    _O27_AVAILABLE = True
except Exception as _o27_err:  # noqa: BLE001
    O27 = None
    _O27_AVAILABLE = False
    _O27_ERR = f"{type(_o27_err).__name__}: {_o27_err}"

# Ящики для обмена между функциями и main()
_o27_step_box = [0]
_o27_run_id_box = [None]
_o27_lock_box = [None]
_o27_parent_run_id_box = [None]
_o27_stop_reason = [None]

# Длина буфера для broadcast run_id между рангами
_O27_RID_LEN = 96
STOP = False
_SIG = {"name": None}

# ---- О5: DDP-окружение ----
# rank 0 — "главный": только он пишет логи и чекпоинты и выгружает их в HF.
# Остальные ранки молча работают и ждут барьера.
DDP = {"enabled": False, "rank": 0, "world_size": 1, "local_rank": 0}

# О5 (тестовая точка): если True, GradScaler создаётся даже на CPU.
# Нужно, чтобы проверить ПОРЯДОК вызовов scaler на машине без CUDA.
# По умолчанию False - обычное обучение не меняется.
USE_SCALER_FORCE = False


def ddp_info():
    """(rank, world_size, local_rank) из переменных torchrun."""
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world, local


def is_main():
    """True только у rank 0: логи, чекпоинты, выгрузка."""
    return not DDP["enabled"] or DDP["rank"] == 0


def log_print(*args, **kw):
    """print только с rank 0 (остальные ранки молчат)."""
    if is_main():
        print(*args, **kw)


def barrier():
    """Синхронизация ранков. На одном процессе - no-op."""
    if DDP["enabled"] and dist.is_initialized():
        dist.barrier()


def all_reduce_mean(value):
    """Усреднить скаляр по всем ранкам (для честного loss в логе)."""
    if not (DDP["enabled"] and dist.is_initialized()):
        return float(value)
    t = torch.tensor([float(value)], dtype=torch.float64)
    if torch.cuda.is_available():
        t = t.cuda(DDP["local_rank"])
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / DDP["world_size"]).item()


def sync_decisions(need_ck_local, stop_local, reason=0):
    """О12: согласовать решения между рангами ОДНИМ коллективом.

    Возвращает (need_ck, stop, reason) - одинаковые у ВСЕХ рангов.
    reason: 0 = не останавливаемся, 1 = stop-файл, 2 = сигнал,
            3 = лимит сессии.

    КРИТИЧНО. Раньше решения «чекпоинт / стоп / валидация / лог по
    времени» принимались КАЖДЫМ ранком НЕЗАВИСИМО:
        need_ck = ... (time.time() - last_ckpt) > a.ckpt_every_sec ...
    а last_ckpt обновлялся ТОЛЬКО в if is_main(). В итоге на rank1
    last_ckpt оставался стартовым, rank1 начинал считать need_ck=True
    на каждом шаге и вызывал barrier() там, где rank0 вызывал
    all_reduce(loss) - коллективы сопоставлялись НЕ ТЕ.

    Здесь all_reduce с MAX: если ХОТЬ ОДИН ранг хочет остановиться
    или сохранить чекпоинт - решение становится общим. Так сигнал
    (SIGTERM) на одном ранге останавливает все ранги, и никто не
    остаётся висеть в barrier.

    Один коллектив на шаг, все флаги - одним тензором.
    """
    if not (DDP["enabled"] and dist.is_initialized()):
        return bool(need_ck_local), bool(stop_local), int(reason)
    t = torch.tensor([1 if need_ck_local else 0,
                      1 if stop_local else 0,
                      int(reason)], dtype=torch.int64)
    if torch.cuda.is_available():
        t = t.cuda(DDP["local_rank"])
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return (bool(t[0].item()), bool(t[1].item()), int(t[2].item()))


def all_gather_steps(step):
    """О12: собрать номер шага со всех рангов и проверить рассинхрон.

    Возвращает (ok, список шагов). ok=False -> ранги разошлись.
    """
    if not (DDP["enabled"] and dist.is_initialized()):
        return True, [int(step)]
    t = torch.tensor([int(step)], dtype=torch.int64)
    if torch.cuda.is_available():
        t = t.cuda(DDP["local_rank"])
    out = [torch.zeros_like(t) for _ in range(DDP["world_size"])]
    dist.all_gather(out, t)
    steps = [int(x.item()) for x in out]
    return (len(set(steps)) == 1), steps


def check_rank_sync(step):
    """О12: самопроверка - раз в N шагов собрать шаги всех рангов.

    Если ранги разошлись - СТОП с понятной ошибкой. Иначе прогон
    молча считает неправильные градиенты (как в О11 с all-reduce).
    """
    if not (DDP["enabled"] and dist.is_initialized()):
        return True
    ok, steps = all_gather_steps(step)
    if not ok:
        print(f"*** ОШИБКА: РАНГИ РАСОШЛИСЬ ПО ШАГУ! rank={DDP['rank']} "
              f"шаг={step}, шаги всех рангов={steps}", flush=True)
        print("*** Это значит, что коллективы (all_reduce / barrier) "
              "вызываются в разном порядке на разных рангах. "
              "Обучение остановлено - иначе градиенты считаются "
              "неправильно.", flush=True)
        try:
            dist.destroy_process_group()
        except Exception:
            pass
        raise SystemExit(3)
    return True


def _on_signal(signum, frame):
    global STOP
    STOP = True
    try:
        _SIG["name"] = signal.Signals(signum).name
    except Exception:
        _SIG["name"] = str(signum)
    # ФЛАГ ставится у ВСЕХ ранков (иначе один сохранит чекпоинт, а
    # остальные упадут по таймауту), печатает только rank 0.
    if is_main():
        print(f"\n>>> {signal.Signals(signum).name}: сохраняю чекпоинт и "
              f"выхожу...", flush=True)


# --------------------------------------------------------------- данные
class PackedBucket:
    """Один .bin с uint16 токенами (mmap — память не тратится)."""

    def __init__(self, path, name):
        self.path = Path(path)
        self.name = name
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        self.n = len(self.data)

    def tokens(self, start, count):
        out = np.empty(count, dtype=np.uint16)
        pos = start % self.n
        got = 0
        while got < count:
            chunk = self.data[pos:pos + (count - got)]
            if len(chunk) == 0:
                pos = 0
                continue
            out[got:got + len(chunk)] = chunk
            got += len(chunk)
            pos += len(chunk)
            if pos >= self.n:
                pos = 0
        return out


class SyntheticMixture:
    """
    О8: СИНТЕТИЧЕСКИЕ данные - случайные id в диапазоне словаря.

    Нужны, чтобы замерить память и скорость на настоящих T4, не
    скачивая 5.9 ГБ корпуса. Последовательность детерминирована по
    (seed, step, rank) - ровно как у настоящего Mixture, поэтому
    измерение памяти соответствует боевому прогону.

    Последовательность id выбирается из небольшого окна вокруг
    позиции (как в настоящем корпусе, где соседние токены связаны),
    чтобы градиенты не были вырожденными.
    """

    VOCAB = 32000

    def __init__(self, seq_len=512, batch_size=16, window=64):
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.window = window
        self.names = ["synthetic"]
        self.probs = {"synthetic": 1.0}

    def sample_batch(self, batch_size, seq_len, rng, step=None, rank=0):
        rows = []
        picks = []
        for _ in range(batch_size):
            base = rng.randrange(5, self.VOCAB - self.window)
            picks.append(("synthetic", base))
            # окно из window последовательных id -> связная последовательность
            ids = np.arange(base, base + seq_len + 1,
                            dtype=np.int64) % self.VOCAB
            rows.append(ids)
        arr = np.stack(rows)
        inp = torch.from_numpy(arr[:, :-1])
        tgt = torch.from_numpy(arr[:, 1:])
        return inp, tgt, picks


class Prefetcher:
    """
    О9: предвыборка батчей в фоновом потоке.

    Зачем: sample_batch() читает из memmap (CPU) и блокировал GPU на
    всё время чтения. Здесь батч готовится заранее, в отдельном
    потоке, пока GPU считает предыдущий.

    ДЕТЕРМИНИЗМ: submit() получает ТОТ ЖЕ rng-объект, что и обычный
    вызов, и вызывает sample_batch() в том же порядке - поэтому
    последовательность данных не меняется ни на бит.

    pin_memory=True: тензоры готовятся в pinned-оперативной памяти,
    поэтому .to(device, non_blocking=True) реально асинхронный.
    """

    def __init__(self, pin=False):
        self.pin = pin
        self._jobs = None
        self._done = None
        self._t = None
        self._lock = None

    def _ensure(self):
        if self._jobs is None:
            import queue
            import threading
            # ДВЕ очереди: задания и готовые результаты. Одна очередь
            # не годится - get() мог бы забрать задание вместо
            # результата (гонка), и распаковка упала бы с
            # "too many values to unpack".
            self._jobs = queue.Queue(maxsize=2)
            self._done = queue.Queue(maxsize=2)
            self._t = threading.Thread(target=self._worker, daemon=True)
            self._t.start()
            self._lock = threading.Lock()

    def _worker(self):
        while True:
            item = self._jobs.get()
            if item is None:
                return
            mix, bs, seq, rng = item
            inp, tgt, picks = mix.sample_batch(bs, seq, rng)
            # ---- О31: CUDA В ФОНОВОМ ПОТОКЕ ЗАПРЕЩЕНА ----
            # Раньше здесь был inp.pin_memory() - вызов CUDA API
            # (cudaHostAlloc) из НЕ главного потока. Такой поток держит
            # GIL внутри CUDA-вызова, и если в этот момент главный
            # поток стоит в коллективе NCCL, сторож ProcessGroupNCCL не
            # может получить GIL и роняет прогон:
            #   "watchdog got stuck ... another thread holding the GIL
            #    inside a CUDA api"
            # Пины делает ГЛАВНЫЙ поток в get().
            self._done.put((inp, tgt, picks))

    def submit(self, mix, batch_size, seq_len, rng):
        self._ensure()
        with self._lock:
            self._jobs.put((mix, batch_size, seq_len, rng))

    def get(self):
        self._ensure()
        inp, tgt, picks = self._done.get()
        # ---- О31: pin_memory делает ГЛАВНЫЙ поток (см. _worker) ----
        if self.pin and torch.cuda.is_available():
            try:
                inp = inp.pin_memory()
                tgt = tgt.pin_memory()
            except Exception:
                pass
        return inp, tgt, picks


class Mixture:
    """Сэмплирование бакета по весу + отдача батчей."""

    def __init__(self, packed_dir=PACKED, weights=None, buckets=None):
        pdir = Path(packed_dir)
        meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
        w = weights or meta["mix_weights"]
        self.buckets = {}
        for b, weight in w.items():
            if weight <= 0:
                continue
            if buckets and b not in buckets:
                continue
            p = pdir / f"train_{b}.bin"
            if not p.exists() or p.stat().st_size == 0:
                continue
            self.buckets[b] = PackedBucket(p, b)
        total = sum(w[b] for b in self.buckets)
        self.probs = {b: w[b] / total for b in self.buckets}
        self.names = sorted(self.buckets)
        if not self.names:
            raise RuntimeError("нет ни одного бакета в " + str(pdir))
        print("mixture:", {b: round(self.probs[b], 4)
                           for b in self.names}, flush=True)

    def sample_batch(self, batch_size, seq_len, rng, step=None, rank=0):
        """Возвращает (input_ids [B,T], targets [B,T], позиции).

        targets[i] = tokens[pos+1 .. pos+T], input_ids[i] = tokens[pos ..
        pos+T-1].  Сдвиг сделан на CPU (numpy), до переноса на GPU —
        так же, как в О3, где int64-индексация ломала DirectML.

        О5: если задан step, выбор данных ДЕТЕРМИНИРОВАН - выводится из
        (seed, step, rank) через hash-PRNG. Тогда:
          * два ранка получают РАЗНЫЕ данные (rank входит в seed);
          * после resume (даже на другой машине) тот же step даёт ту же
            последовательность данных - эквивалентность не зависит от
            восстановления RNG-состояний;
          * воспроизводимость: прогон можно повторить побайтово.
        """
        picks = []
        for _ in range(batch_size):
            b = rng.choices(self.names,
                            weights=[self.probs[n] for n in self.names])[0]
            n = self.buckets[b].n
            start = rng.randrange(0, max(1, n - seq_len - 1))
            picks.append((b, start))
        rows = []
        for b, start in picks:
            toks = self.buckets[b].tokens(start, seq_len + 1)
            rows.append(toks.astype(np.int64))
        arr = np.stack(rows)                      # (B, T+1)
        inp = torch.from_numpy(arr[:, :-1])
        tgt = torch.from_numpy(arr[:, 1:])
        return inp, tgt, picks


# ------------------------------------------------------------- чекпоинт
def atomic_save(obj, path):
    """Атомарно: пишем во временный файл (+fsync), затем os.replace.

    os.replace атомарен на одном томе, поэтому читатель никогда не
    увидит наполовину записанный чекпоинт.
    """
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(path, model, opt, sched, step, data_state, meta, rng,
                    scaler=None, model_obj=None, keep=2, out_dir=None):
    """
    Сохранить чекпоинт.

    О5: добавлено состояние GradScaler (fp16) - без него после resume
    масштаб градиентов теряется, и первые шаги после возобновления
    уходят в inf/NaN.

    Храним последние `keep` исторических копий в <out>/checkpoints/
    плюс всегда свежий файл по фиксированному пути (checkpoint.pt).
    """
    ck = {
        "step": step,
        "model": (model_obj.state_dict() if model_obj is not None
                  else model.state_dict()),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "data_state": data_state,
        "meta": meta,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "python_rng": rng.getstate(),
        "cuda_rng": (torch.cuda.get_rng_state_all()
                     if torch.cuda.is_available() else None),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if scaler is not None:
        ck["scaler"] = scaler.state_dict()
    atomic_save(ck, path)

    # ---- rotating: последние keep исторических копий ----
    if out_dir is not None and keep and keep > 0:
        hist = Path(out_dir) / "checkpoints"
        hist.mkdir(parents=True, exist_ok=True)
        snap = hist / f"ckpt_{step:08d}.pt"
        import shutil
        try:
            shutil.copy2(str(path), str(snap))   # копия (исходник остаётся)
        except OSError:
            pass
        snaps = sorted(hist.glob("ckpt_*.pt"))
        for old in snaps[:-keep]:
            try:
                old.unlink()
            except OSError:
                pass
    return ck


# ------------------------------------------- выгрузка в HF (model-репо)
def normalize_repo_id(repo, owner=None):
    """
    О11: привести id репозитория к виду "owner/name".

    ПРИЧИНА: раньше id собирался как f"{whoami}/{repo}", а ноутбук
    передаёт --hf-repo "mixailplastinin/osa-pilot-ckpt" (уже с
    владельцем). Получалось
        "mixailplastinin/mixailplastinin/osa-pilot-ckpt"
    -> create_repo падал с HFValidationError, сообщение не содержало
    "already exists" -> return 3 -> обучение МОЛЧА продолжалось без
    выгрузки (в osa-pilot-ckpt за 70 минут не появилось ни файла).

    Правило:
      "name"            -> "owner/name"
      "owner/name"      -> "owner/name"   (идемпотентно)
      "owner/name/sub"  -> как есть (вложенные репо допустимы)
    """
    if repo is None:
        raise ValueError("repo id не задан")
    repo = str(repo).strip().strip("/")
    if not repo:
        raise ValueError("repo id пуст")
    # уже полный id? (есть хотя бы одна косая черта)
    if "/" in repo:
        return repo
    if not owner:
        raise ValueError(f"для репозитория {repo!r} не указан владелец")
    return f"{owner}/{repo}"


def hf_repo_id(repo):
    """Полный id репозитория: <владелец>/<repo>.

    О11: использует normalize_repo_id - корректно работает и с
    "name", и с "owner/name" (не получится двойной владелец).
    """
    from huggingface_hub import HfApi
    api = HfApi(token=hf_token())
    owner = api.whoami()["name"]
    return normalize_repo_id(repo, owner)


def hf_token():
    """Токен из переменной окружения (на Kaggle - из Secrets).

    Значение НИКОГДА не печатается и не попадает в исключение.
    """
    name = os.environ.get("OSA_HF_TOKEN_ENV", "HF_TOKEN")
    tok = os.environ.get(name)
    if not tok:
        raise RuntimeError(f"нет переменной окружения {name} с HF-токеном")
    return tok


# ---- О15: БЕЛЫЙ СПИСОК репозиториев, где МОЖЕН squash ----
# super_squash_history УДАЛЯЕТ всю историю git и оставляет один коммит.
# Это освобождает квоту приватного хранилища (LFS-объекты из старых
# коммитов ПРОДОЛЖАЮТ занимать место, пока история не сжата).
#
# ВАЖНО: squash применим ТОЛЬКО к репозиторию чекпоинтов.
# Для osa-pilot-corpus (датасет с корпусом) squash НЕЛЬЗЯ:
# там другая природа данных и другая учётная запись квоты.
# Поэтому - ЖЁСТКИЙ БЕЛЫЙ СПИСОК, а не "если имя содержит ckpt".
CKPT_REPOS = ("osa-pilot-ckpt2",)


def may_squash(repo_id):
    """
    Разрешено ли сжимать историю этого репозитория.

    О16: сравнение ТОЧНОЕ. Раньше было endswith, и из-за этого
    "osa-pilot-ckpt" матчил ещё и "osa-pilot-ckpt2" (и наоборот
    любое имя, оканчивающееся на "osa-pilot-ckpt").

    Теперь имя репозитория (последний сегмент после owner) должно
    РАВНЯТЬСЯ одному из имён в белом списке.
    """
    name = repo_id.rstrip("/").split("/")[-1]
    return name in CKPT_REPOS


def upload_ckpt_to_hf(repo, ckpt_path, step, tokens_seen, progress=None,
                       ckpt_keep=2, lock=None):
    """
    Выгрузить чекпоинт в ПРИВАТНЫЙ HF model-репозиторий.

    Порядок (как с датасетом в О4):
      1. create_repo(private=True) - exist_ok;
      2. GET /api/models/<id> -> проверяем, что поле private == True;
      3. только потом upload_file.

    Если private не подтверждён - НИЧЕГО не заливаем (код возврата 3).

    О10: рядом с чекпоинтом кладём progress.json - маленький файл с
    метриками прогона, чтобы за прогоном можно было следить БЕЗ
    лога Kaggle (живой лог через API недоступен). В нём НЕТ токенов
    и НЕТ путей.

    О13: ЗАМЕР ВРЕМЕНИ ЗАЛИВКИ - печатается в лог (сколько секунд
    заняла загрузка 1,8 ГБ). Это нужно, чтобы понимать, успеет ли
    rank0 уложиться, пока rank1 ждёт его в all_reduce.
    """
    import shutil
    import tempfile
    t_start = time.time()
    try:
        tok = hf_token()
    except RuntimeError as e:
        print(f"HF-выгрузка пропущена: {e}", flush=True)
        return 3

    try:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        # О11: нормализация id - "name" и "owner/name" дают одно и то же
        owner = api.whoami()["name"]
        rid = normalize_repo_id(repo, owner)
        try:
            api.create_repo(repo_id=rid, repo_type="model", private=True,
                            exist_ok=True)
        except Exception as e:
            msg = str(e)
            if "already exists" not in msg.lower():
                print(f"create_repo: {type(e).__name__}: {msg[:200]}",
                      flush=True)
                return 3

        # --- ПРОВЕРКА ПРИВАТНОСТИ ДО ЗАГРУЗКИ ---
        import json as _json
        import urllib.request
        req = urllib.request.Request(
            f"https://huggingface.co/api/models/{rid}",
            headers={"Authorization": f"Bearer {tok}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = _json.loads(r.read().decode("utf-8"))
        except Exception as e:
            print(f"проверка private: {type(e).__name__}: {e}", flush=True)
            return 3
        if data.get("private") is not True:
            print(f"*** СТОП: репозиторий {rid} не подтверждён как "
                  f"приватный (private={data.get('private')!r}). "
                  f"НЕ ЗАЛИВАЮ.", flush=True)
            return 3

        # ---- О27: ПЕРЕД загрузкой - лок и хранилище ----
        # Вторая линия защиты (первая - в цикле обучения). Здесь
        # проверяем непосредственно перед upload_folder: если лок
        # перехвачен - НЕ грузим и НЕ удаляем ничего.
        if lock is not None:
            lock.check_before_upload(step=step)
            _ok, _used, _lower, _msg = lock.check_storage(step=step)
            if not _ok:
                print(f"HF STORAGE GUARD: загрузка запрещена ({_msg})",
                      flush=True)
                raise O27.StorageGuardError(_msg)
        # --- загрузка: только сам чекпоинт + маленький json ---
        tmp = Path(tempfile.mkdtemp())
        try:
            # ВАЖНО: имя файла содержит НОМЕР ШАГА - по нему
            # find_latest_ckpt_in_hf() находит последний чекпоинт.
            fname = f"checkpoint_{step}.pt"
            shutil.copy2(str(ckpt_path), str(tmp / fname))
            # ---- О27: run_id в метаданных чекпоинта ----
            _ck_meta = {
                "step": step, "tokens_seen": tokens_seen,
                "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            if _o27_run_id_box[0]:
                _ck_meta["run_id"] = _o27_run_id_box[0]
                _ck_meta["parent_run_id"] = _o27_parent_run_id_box[0]
            (tmp / "ckpt_meta.json").write_text(
                _json.dumps(_ck_meta, indent=1), encoding="utf-8")
            # ---- О10: progress.json - чтобы следить за прогоном без
            # лога Kaggle. Маленький файл, перезаписывается при каждой
            # выгрузке чекпоинта. БЕЗ токенов и БЕЗ путей. ----
            if progress:
                prog = dict(progress)
                prog["step"] = step
                prog["tokens_seen"] = tokens_seen
                prog["saved_at_utc"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                # Страховка от утечки СЕКРЕТОВ. Фильтруем ПО ЗНАЧЕНИЮ,
                # а не по имени ключа: "tokens_seen" - это счётчик
                # токенов модели, его скрывать нельзя (ради него файл и
                # делается). Секрет выглядит как "hf_..." или как длинная
                # hex/base64 строка без пробелов.
                def _looks_secret(v):
                    if not isinstance(v, str):
                        return False
                    s = v.strip()
                    if not s or len(s) < 20:
                        return False
                    if s.startswith("hf_") or s.startswith("sk-"):
                        return True
                    if ("/" in s or "\\" in s) and len(s) > 12:
                        # похоже на путь
                        return True
                    if len(s) >= 32 and " " not in s and s.isalnum():
                        return True
                    return False

                for _k, _v in list(prog.items()):
                    if _looks_secret(_v):
                        prog[_k] = "<скрыто>"
                    elif isinstance(_v, dict):
                        prog[_k] = {kk: ("<скрыто>" if _looks_secret(vv) else vv)
                                    for kk, vv in _v.items()}
                (tmp / "progress.json").write_text(
                    _json.dumps(prog, indent=1, ensure_ascii=False),
                    encoding="utf-8")
            # ---- О27: run_lock.json ЕДЕТ В ТОМ ЖЕ КОММИТЕ ----
            # Экономия rate limit: HF даёт 128 коммитов/час. Загрузка
            # чекпоинта и так создаёт коммит - кладём в него
            # свежий лок. Тогда отдельный heartbeat-коммит не нужен.
            if lock is not None:
                _lp = lock.lock_payload(step)
                (tmp / "run_lock.json").write_text(
                    json.dumps(_lp, indent=1, ensure_ascii=False),
                    encoding="utf-8")
                lock._last_upload = time.time()
            # ---- О27: МЬЮТЕК на запись в репозиторий ----
            # Загрузка чекпоинта и запись лока (heartbeat) - это
            # git-операции в ОДНОМ репозитории HF. Если они идут
            # одновременно, вторая зависает на .git-lock НАВСЕГДА
            # (наблюдалось: воркер загрузки висел, ранги расходились).
            # Один мьютекс на все записи - зависания нет.
            _repo_mtx = (lock.repo_write_lock()
                         if lock is not None else _NullMtx())
            with _repo_mtx:
                api.upload_folder(
                    folder_path=str(tmp), repo_id=rid, repo_type="model",
                    token=tok, allow_patterns=["*"],
                    commit_message=f"О5: чекпоинт шага {step}")
            # ---- О13: ЗАМЕР ВРЕМЕНИ ЗАЛИВКИ ----
            dt = time.time() - t_start
            mb = (Path(ckpt_path).stat().st_size / (1024 ** 2)
                  if Path(ckpt_path).exists() else 0)
            print(f"HF-выгрузка выполнена: {rid} ({fname}) "
                  f"[{dt:.1f} с, {mb:.0f} МБ]", flush=True)
            # --- чистим старые чекпоинты в репозитории ---
            # О14 (п.2): в репозитории должно остаться РОВНО keep_n
            # последних чекпоинтов по шагу.
            # БЫЛО (сломано): keep_n = 2 (константа, не a.ckpt_keep) и
            #   "оставляем keep_n последних ИЗ СТАРЫХ" - новые чекпоинты
            #   (включая текущий) при этом тоже занимали места, поэтому
            #   в репо оказывалось keep_n + (число новых) файлов.
            #   При ckpt-keep=2 сессия 1 дала 3 файла: 8855, 9704, 19650.
            # ТЕПЕРЬ:
            #   1) keep_n из аргумента --ckpt-keep;
            #   2) в репо остаётся ровно keep_n последних по шагу;
            #   3) удаляются ТОЛЬКО файлы СТАРШЕ текущего шага (чужие и
            #      "будущие" не трогаем - вдруг кто-то залил вручную);
            #   4) если в репо уже <= keep_n файлов - ничего не удаляем.
            try:
                # ---- О27: перед УДАЛЕНИЕМ старых чекпоинтов ----
                # Если лок перехвачен - не удаляем чужое.
                if lock is not None:
                    lock.check_before_upload(step=step)
                keep_n = max(1, int(ckpt_keep))
                cur_step = int(step)
                cks_all = [(int(f.split("_")[-1].split(".")[0]), f)
                           for f in api.list_repo_files(repo_id=rid,
                                                       repo_type="model")
                           if f.startswith("checkpoint_") and f.endswith(".pt")]
                cks_all.sort()
                # последние keep_n по шагу - те, что должны остаться
                keep_set = {f for _s, f in cks_all[-keep_n:]}
                # удаляем только те, что старше текущего и не в keep_set
                to_del = [f for s, f in cks_all
                          if s < cur_step and f not in keep_set]
                deleted_any = False
                for old in to_del:
                    if delete_hf_file(api, rid, old):
                        deleted_any = True
                        print(f"  удалён старый чекпоинт: {old} "
                              f"(keep={keep_n})", flush=True)
                left = [f for _s, f in cks_all if f not in to_del]
                print(f"  чекпоинтов в репозитории: было {len(cks_all)}, "
                      f"удалено {len(to_del)}, осталось {len(left)} "
                      f"(keep={keep_n}): {sorted(left)}", flush=True)
            except Exception as e:
                print(f"  чистка старых чекпоинтов: {type(e).__name__}: "
                      f"{str(e)[:150]}", flush=True)
            # ---- О15 (п.2): СЖИМАЕМ ИСТОРИЮ ----
            # Удаление файлов коммитом НЕ освобождает квоту: LFS-объекты
            # остаются в истории. Без squash квота приватного хранилища
            # (~100 ГБ) забьётся лишними чекпоинтами и выгрузки начнут
            # падать с 403.
            if deleted_any:
                # ---- О27: перед SQUASH - лок всё ещё наш? ----
                if lock is not None:
                    lock.check_before_upload(step=step)
                squash_hf_history(api, rid)
            else:
                print("  squash не нужен (старые чекпоинты не удалялись)",
                      flush=True)
            return 0
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    except Exception as e:
        # ---- О31 (Фил): перехват лока / переполнение -> штатный стоп ----
        if O27 is not None and isinstance(
                e, (O27.RunLockError, O27.StorageGuardError)):
            _o27_stop_reason[0] = str(e)
            print(f"О27 [фон]: загрузка запрещена, прогон остановится "
                  f"штатно: {str(e)[:300]}", flush=True)
            return 5
        # ---- О15 (п.3): ГРОМКИЙ СИГНАЛ КВОТЫ ----
        # 403 "Private storage limit reached" - это НЕ обычная ошибка
        # выгрузки: она повторяется на КАЖДОМ чекпоинте и тикает в
        # логе, а прогоны молча остаются без чекпоинтов в HF.
        if is_quota_error(e):
            print(f"HF QUOTA FULL: {type(e).__name__}: {str(e)[:300]}",
                  flush=True)
            print(f"  >>> КВОТА ПРИВАТНОГО ХРАНИЛИЩА ИСЧЕРПАНА. "
                  f"Выгрузка чекпоинта в HF невозможна. "
                  f"Нужно освободить место (super_squash_history) или "
                  f"удалить старые чекпоинты из репозитория. "
                  f"Обучение продолжается, чекпоинт остаётся на диске.",
                  flush=True)
            return 4
        print(f"HF-выгрузка не удалась: {type(e).__name__}: {str(e)[:300]}",
              flush=True)
        return 3


class BackgroundUploader:
    """
    О13: ФОНОВАЯ выгрузка чекпоинта в HF.

    ПРОБЛЕМА, которую это решает:
      rank0 после чекпоинта СИНХРОННО заливал в HF ~1,8 ГБ (модель +
      AdamW). rank1 в это время уже шёл на следующий шаг и ЖДАЛ rank0
      в all_reduce градиентов. Если заливка дольше таймаута NCCL
      (дефолт 10 минут), rank1 падал по таймауту и ронял прогон.

      В боевом прогоне v11 это не проявлялось: заливка падала
      МГНОВЕННО (баг с двойным владельцем в id репозитория), то есть
      блокирующего времени не было. В probe заливки не было вообще.
      То есть риск был НЕПОКРЫТ ни одним тестом.

    РЕШЕНИЕ:
      1. Копия файла чекпоинта делается в ОТДЕЛЬНЫЙ каталог (в потоке
         выгрузки), чтобы исходный файл не блокировался и следующая
         заливка могла делать свою копию, не мешая предыдущей.
      2. Сама загрузка идёт в ФОНОВОМ потоке. rank0 НЕ ждёт её и
         сразу идёт к следующему шагу -> rank1 не простаивает.
      3. Следующая заливка ЖДЁТ окончания предыдущей (иначе две
         загрузки в один репозиторий конфликтуют по git-локу).
      4. Ошибки -> громкий лог, счётчик неудач, обучение продолжается.
      5. При остановке сессии - join потока, чтобы ПОСЛЕДНЯЯ заливка
         успела завершиться (иначе потеряем последний чекпоинт).

    Таймаут NCCL дополнительно увеличен (см. init_process_group).
    """

    def __init__(self, repo, ckpt_keep=2, lock=None):
        self.repo = repo
        self.ckpt_keep = ckpt_keep
        # ---- О27: лок на репозиторий (проверка перед каждой загрузкой) ----
        # ВНИМАНИЕ: поле называется run_lock, а не lock - ниже self.lock
        # это threading.Lock (защита очереди), он уже занят.
        self.run_lock = lock
        self.thread = None
        self.lock = threading.Lock()
        self._pending = []          # готовые к загрузке каталоги
        self._last_result = None
        self.fail_streak = 0
        self.total_uploads = 0
        self.last_error = None
        # ---- О15: тип последней ошибки ("quota" | "error" | None) ----
        self.last_error_kind = None
        self.uploaded = []          # (step, seconds, mb)

    # ---------------------------------------------------------- submit
    def submit(self, ckpt_path, step, tokens_seen, progress=None):
        """
        Поставить чекпоинт в очередь на выгрузку. НЕ блокирует.

        О31: РАНЬШЕ submit() блокировал ГЛАВНЫЙ поток rank0:
          * _wait_prev() - join() фонового потока до 3600 с;
          * shutil.copy2() - копия ~1,8 ГБ.
        Пока rank0 стоял в submit(), rank1 ждал его в barrier()/all_reduce,
        то есть в коллективе NCCL. Это и есть зависание после
        "checkpoint saved at step N".

        ТЕПЕРЬ submit() только кладёт запись в очередь (микросекунды).
        Копию файла и ожидание предыдущей загрузки делает ФОНОВЫЙ
        поток. Очередь обрабатывается ОДНИМ потоком последовательно,
        поэтому две загрузки в один репозиторий по-прежнему не
        пересекаются (git-лок HF не нужен).
        """
        try:
            ckpt_path = str(ckpt_path)
            if not Path(ckpt_path).exists():
                print(f"!!! фоновая выгрузка: файл не найден "
                      f"{Path(ckpt_path).name}", flush=True)
                return False
            size_mb = (Path(ckpt_path).stat().st_size / (1024 ** 2))
            with self.lock:
                # О31 (Фил): кортеж обязан совпадать с распаковкой в
                # _worker (src, snap, step, ...); snap=None -> копия src.
                self._pending.append((ckpt_path, None, step, tokens_seen,
                                      progress or {}, size_mb))
            self._start_worker()
            print(f"  фоновая выгрузка поставлена в очередь: шаг {step} "
                  f"({size_mb:.0f} МБ)", flush=True)
            return True
        except Exception as e:
            print(f"!!! фоновая выгрузка: ошибка постановки в очередь: "
                  f"{type(e).__name__}: {str(e)[:200]}", flush=True)
            return False

    def _wait_prev(self):
        """О31: больше НЕ вызывается из главного потока (см. submit)."""
        return

    def _start_worker(self):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                return
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()

    # ---------------------------------------------------------- worker
    def _worker(self):
        while True:
            with self.lock:
                if not self._pending:
                    self.thread = None
                    return
                (src, snap, step, tokens_seen, progress,
                 size_mb) = self._pending.pop(0)
            # ---- О31: копия файла - ЗДЕСЬ, в фоновом потоке ----
            # Раньше shutil.copy2(~1,8 ГБ) делал ГЛАВНЫЙ поток rank0,
            # и rank1 в это время стоял в коллективе NCCL.
            tmp = None
            try:
                if snap and Path(snap).exists():
                    src_to_copy = str(snap)
                else:
                    src_to_copy = str(src)
                tmp = Path(tempfile.mkdtemp(prefix="osa_up_"))
                shutil.copy2(src_to_copy,
                             str(tmp / f"checkpoint_{step}.pt"))
            except Exception as e:
                self.fail_streak += 1
                self.last_error = f"копия чекпоинта: {type(e).__name__}: " \
                                  f"{str(e)[:200]}"
                _HF_UPLOAD_STATE["status"] = "error"
                print(f"!!! [фон] не удалось скопировать чекпоинт шага "
                      f"{step}: {self.last_error}", flush=True)
                if tmp is not None:
                    shutil.rmtree(str(tmp), ignore_errors=True)
                continue
            t0 = time.time()
            _HF_UPLOAD_STATE["status"] = "pending"
            try:
                rc = upload_ckpt_to_hf(self.repo, tmp / f"checkpoint_{step}.pt",
                                       step, tokens_seen, progress=progress,
                                       ckpt_keep=self.ckpt_keep,
                                       lock=self.run_lock)
                dt = time.time() - t0
                if rc == 0:
                    self.fail_streak = 0
                    self.last_error_kind = None
                    _HF_UPLOAD_STATE["status"] = "ok"
                    self.total_uploads += 1
                    self.uploaded.append((step, round(dt, 1), round(size_mb)))
                    self.last_result = (step, dt, size_mb, True)
                    self._last_result = self.last_result
                    print(f"  [фон] HF-выгрузка шага {step} завершена "
                          f"за {dt:.1f} с ({size_mb:.0f} МБ)", flush=True)
                elif rc == 4:
                    # ---- О15: КВОТА ПРИВАТНОГО ХРАНИЛИЩА ----
                    self.fail_streak += 1
                    self.last_error = f"шаг {step}: HF QUOTA FULL (rc=4)"
                    self.last_error_kind = "quota"
                    _HF_UPLOAD_STATE["status"] = "quota_full"
                    self.last_result = (step, dt, size_mb, False)
                    self._last_result = self.last_result
                    print(f"!!! HF QUOTA FULL [фон]: квота приватного "
                          f"хранилища исчерпана, чекпоинт шага {step} "
                          f"НЕ залит в HF ({self.fail_streak} подряд). "
                          f"Локальный чекпоинт сохранён, обучение "
                          f"продолжается.", flush=True)
                else:
                    self.fail_streak += 1
                    self.last_error = f"шаг {step}: rc={rc}"
                    self.last_error_kind = "error"
                    _HF_UPLOAD_STATE["status"] = "error"
                    self.last_result = (step, dt, size_mb, False)
                    self._last_result = self.last_result
                    print(f"!!! [фон] HF-ВЫГРУЗКА НЕ УДАЛАСЬ "
                          f"({self.fail_streak} подряд), шаг {step}: "
                          f"rc={rc}. Локальный чекпоинт сохранён. "
                          f"Обучение продолжается.", flush=True)
                    if self.fail_streak == 3:
                        print("!!! ТРИ НЕУДАЧИ ПОДРЯД. Проверь id "
                              "репозитория (--hf-repo) и доступ к HF.",
                              flush=True)
            except Exception as e:
                self.fail_streak += 1
                self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
                if is_quota_error(e):
                    self.last_error_kind = "quota"
                    _HF_UPLOAD_STATE["status"] = "quota_full"
                    print(f"!!! HF QUOTA FULL [фон]: {type(e).__name__}: "
                          f"{str(e)[:200]}. Чекпоинт шага {step} НЕ залит "
                          f"в HF. Обучение продолжается.", flush=True)
                else:
                    self.last_error_kind = "error"
                    _HF_UPLOAD_STATE["status"] = "error"
                    print(f"!!! [фон] HF-ВЫГРУЗКА шага {step} упала: "
                          f"{type(e).__name__}: {str(e)[:200]}. Обучение "
                          f"продолжается.", flush=True)
            finally:
                shutil.rmtree(str(tmp), ignore_errors=True)

    # ---------------------------------------------------------- finish
    def finish(self, timeout=1200):
        """
        Дождаться завершения ВСЕХ загрузок (в т.ч. последней).

        Вызывается при остановке сессии - иначе последний чекпоинт
        не успеет залиться и будет потерян.
        """
        t = self.thread
        if t is None:
            with self.lock:
                if not self._pending:
                    return True
            t = self.thread
        if t is None:
            return True
        print(f"  жду завершения фоновой выгрузки в HF "
              f"(до {timeout} с)...", flush=True)
        t.join(timeout=timeout)
        alive = t.is_alive()
        if alive:
            print("!!! фоновая выгрузка не завершилась за отведённое "
                  "время - чекпоинт мог не попасть в HF", flush=True)
        else:
            print(f"  фоновая выгрузка завершена "
                  f"(загрузок: {self.total_uploads}, "
                  f"неудач подряд: {self.fail_streak})", flush=True)
        return not alive

    def status(self):
        return {"uploads": self.total_uploads,
                "fail_streak": self.fail_streak,
                "pending": len(self._pending),
                "running": bool(self.thread and self.thread.is_alive()),
                "last": self._last_result,
                "last_error": self.last_error,
                "last_error_kind": self.last_error_kind}


def squash_hf_history(api, repo_id):
    """
    О15 (п.2): сжать историю репозитория в ОДИН коммит.

    После удаления старых чекпоинтов их LFS-объекты остаются в
    истории git и продолжают занимать квоту приватного хранилища
    (~100 ГБ бесплатно). Именно из-за этого выгрузки падали с
    403 "Private storage limit reached".

    super_squash_history делает ровно то, что нужно: оставляет
    текущие файлы в одном коммите, старую историю выбрасывает.

    Вызывается ТОЛЬКО для репозитория чекпоинтов (см. may_squash).
    Ошибки - громко в лог, но обучение не роняем.
    """
    if not may_squash(repo_id):
        print(f"  squash пропущен (репозиторий не в белом списке): "
              f"{repo_id}", flush=True)
        return False
    try:
        api.super_squash_history(repo_id=repo_id, repo_type="model")
        print(f"  >>> история {repo_id} сжата в 1 коммит "
              f"(свободно место в квоте приватного хранилища)", flush=True)
        return True
    except Exception as e:
        msg = str(e)
        if "super_squash" not in msg and "squash" not in msg.lower():
            # на случай, если метод не поддерживается версией
            print(f"  squash не удался: {type(e).__name__}: {msg[:200]}",
                  flush=True)
        else:
            print(f"  squash не удался: {type(e).__name__}: {msg[:200]}",
                  flush=True)
        return False


def is_quota_error(e):
    """403 / quota / storage limit -> True."""
    msg = (str(e) or "").lower()
    if "403" in msg:
        return True
    for marker in ("storage limit", "quota", "private storage",
                   "too large", "413"):
        if marker in msg:
            return True
    # ВНИМАНИЕ: маркер "exceeded" НЕЛЬЗЯ использовать -
    # "Max retries exceeded" (сетевая ошибка) не имеет ничего
    # общего с квотой. Проверено юнит-тестом
    # o15_quota_unit_test.py.
    resp = getattr(e, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if code in (403, 413):
            return True
    return False


_HF_UPLOAD_STATE = {"status": "none"}


def _hf_status():
    """Текущий статус выгрузки в HF для progress.json."""
    return _HF_UPLOAD_STATE.get("status", "none")


def delete_hf_file(api, repo_id, path_in_repo):
    """
    Удалить файл из репозитория.

    huggingface_hub 2.5.0: delete_file(path_in_repo=..., repo_id=...)
    более новые:          delete_file(filename=..., repo_id=...)
    Пробуем оба - иначе чистка старых чекпоинтов молча падает.
    """
    try:
        api.delete_file(path_in_repo=path_in_repo, repo_id=repo_id,
                        repo_type="model")
        return True
    except TypeError:
        pass
    except Exception:
        return False
    try:
        api.delete_file(filename=path_in_repo, repo_id=repo_id,
                        repo_type="model")
        return True
    except Exception:
        return False


def find_latest_ckpt_in_hf(repo):
    """
    Найти последний чекпоинт в HF-репозитории (для --resume-from-hf).

    Возвращает (step, скачанный путь) или (None, None).
    """
    try:
        tok = hf_token()
    except RuntimeError as e:
        print(f"поиск чекпоинта в HF пропущен: {e}", flush=True)
        return None, None
    try:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        # О11: нормализация id (см. normalize_repo_id)
        owner = api.whoami()["name"]
        rid = normalize_repo_id(repo, owner)
        files = api.list_repo_files(repo_id=rid, repo_type="model")
        cks = [f for f in files
               if f.startswith("checkpoint_") and f.endswith(".pt")]
        if not cks:
            # старый формат: единый "checkpoint.pt" без номера шага
            legacy = [f for f in files if f == "checkpoint.pt"]
            if legacy:
                print(f"в {rid} найден legacy-чекпоинт (без номера шага)",
                      flush=True)
                import tempfile as _tf
                dst = Path(_tf.mkdtemp()) / "checkpoint.pt"
                api.hf_hub_download(repo_id=rid, filename="checkpoint.pt",
                                    repo_type="model",
                                    local_dir=str(dst.parent), token=tok)
                got = dst.parent / "checkpoint.pt"
                if got.exists() and got != dst:
                    shutil_move(got, dst)
                return None, str(dst)
            print(f"в {rid} нет чекпоинтов", flush=True)
            return None, None
        best = max(cks, key=lambda f: int(f.split("_")[-1].split(".")[0]))
        step = int(best.split("_")[-1].split(".")[0])
        import tempfile
        dst = Path(tempfile.mkdtemp()) / "checkpoint.pt"
        api.hf_hub_download(repo_id=rid, filename=best, repo_type="model",
                            local_dir=str(dst.parent))
        got = dst.parent / best
        if got.exists() and got != dst:
            shutil_move(got, dst)
        print(f"найден последний чекпоинт в HF: шаг {step}", flush=True)
        return step, str(dst)
    except Exception as e:
        print(f"поиск чекпоинта в HF не удался: {type(e).__name__}: "
              f"{str(e)[:200]}", flush=True)
        return None, None


def shutil_move(src, dst):
    import shutil
    shutil.move(str(src), str(dst))


# ------------------------------------------------ детерминированный RNG
def step_rng(seed, step, rank):
    """
    RNG для шага `step` на ранке `rank`.

    Берём sha256 от строки (seed, step, rank) и используем его как
    seed random.Random. Свойства:
      * один и тот же (seed, step, rank) -> одна и та же последовательность
        на любой машине и в любом процессе;
      * разные ранки -> разные данные;
      * не нужно сохранять состояние RNG в чекпоинт (resume точён).
    """
    key = f"{seed}:{step}:{rank}".encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# ------------------------------------------------------------------ main
def _o27_token(a):
    """Токен HF для операций с локом. Значение НЕ печатается."""
    name = getattr(a, "hf_token_env", "HF_TOKEN") or "HF_TOKEN"
    tok = os.environ.get(name)
    if not tok:
        try:
            tok = hf_token()
        except Exception:
            tok = None
    return tok


def o27_broadcast_decision(local_ok, local_msg):
    """
    О27: рассылить решение «можно ли начинать» ВСЕМ рангам.

    all_reduce с MIN по флагу: если хотя бы один ранг не смог
    захватить лок - останавливаются ВСЕ. Иначе rank1 пошёл бы учиться
    и писать в репозиторий, куда пишет чужой прогон.

    ВАЖНО: все ранги должны иметь ОДИН И ТОТ ЖЕ run_id. Иначе rank1
    проверит лок и увидит "не мой run_id" - то есть сам себя
    заблокирует. Поэтому run_id рассылается через broadcast
    (значение rank0 побеждает).
    """
    if not (DDP["enabled"] and dist.is_initialized()):
        return bool(local_ok), (local_msg or "")
    # ---- КРИТИЧНЫЙ БАГ (исправлен): операция была MIN ----
    # Флаг "плохо" = 1, флаг "хорошо" = 0. При MIN любой ранг с
    # флагом 0 (то есть НОРМАЛЬНЫЙ) делал итог 0 -> все ранги
    # решали "можно начинать", даже если rank0 честно упал с
    # "RUN LOCK HELD". То есть в DDP-режиме (ровно тот случай,
    # где защита нужна - две Kaggle-сессии) блокировка НЕ
    # срабатывала. Нужен MAX: итог 1 = "хоть кто-то не смог".
    t = torch.tensor([0 if local_ok else 1], dtype=torch.int64)
    if torch.cuda.is_available():
        t = t.cuda(DDP["local_rank"])
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    ok = bool(t[0].item() == 0)
    # ---- СООБЩЕНИЕ: рангам нужен текст отказа ----
    # Раньше текст знал только rank0; остальные получали пустую
    # строку и не понимали причину остановки.
    msg = local_msg if (not ok and local_msg) else ""
    _msgs = [None] * DDP["world_size"]
    try:
        dist.all_gather_object(_msgs, msg)
    except Exception:
        _msgs = [msg]
    if not ok:
        msg = next((m for m in _msgs if m), msg or "лок занят")
    # ---- broadcast run_id от rank0 ко всем ----
    # rank0 - единственный, кто знает run_id (он его сгенерировал).
    # Остальные ранги получают его через broadcast байтов.
    _chars = torch.zeros(_O27_RID_LEN, dtype=torch.int64)
    if torch.cuda.is_available():
        _chars = _chars.cuda(DDP["local_rank"])
    if is_main():
        _src = list((_o27_run_id_box[0] or "").encode("utf-8")[:_O27_RID_LEN])
        for _i, _b in enumerate(_src):
            _chars[_i] = _b
    dist.broadcast(_chars, src=0)
    if not is_main():
        try:
            _o27_run_id_box[0] = bytes(
                [int(x) for x in _chars.tolist()]
            ).decode("utf-8").rstrip(chr(0)).strip()
        except Exception:
            pass
    return ok, msg


def o27_setup(a, resume_ck):
    """
    О27: подготовить run_id и лок на репозиторий чекпоинтов.

    Возвращает (run_id, lock) либо (run_id, None), если лок выключен
    или модуль недоступен.

    Лок захватывает ТОЛЬКО rank0, но решение рассылается всем рангам
    (через o27_broadcast_decision): если лок занят - падают ВСЕ ранги.
    """
    if not _O27_AVAILABLE:
        # ---- П.1: БОЕВОЙ РЕЖИМ - ПАДАЕМ, А НЕ ПРОДОЛЖАЕМ ----
        # Тихий провал ("защита ВЫКЛЮЧЕНА" и идём дальше) - это ровно
        # тот отказ, от которого мы защищаемся: прогон пошёл бы писать
        # в репозиторий чекпоинтов, куда пишет другой прогон.
        # Поэтому: если задан репозиторий для чекпоинтов (боевой
        # режим) и модуль недоступен - ГРОМКО падаем ДО обучения.
        # Обход - ТОЛЬКО явным флагом --no-run-lock.
        if getattr(a, "hf_repo", None) and not getattr(a, "no_run_lock", False):
            msg = (f"*** СТОП: модуль o27_run_lock недоступен ({_O27_ERR}). "
                   f"Задан репозиторий чекпоинтов ({a.hf_repo}), значит "
                   f"это боевой режим - защита от двойного запуска "
                   f"ОБЯЗАТЕЛЬНА. Без неё два прогона могут писать в "
                   f"один репозиторий (инцидент 05.12: сожжена квота "
                   f"GPU + раздуто хранилище HF). НЕ НАЧИНАЮ обучение. "
                   f"Чтобы обойти осознанно - укажи --no-run-lock.")
            print(msg, flush=True)
            raise SystemExit(msg)
        print("*** ВНИМАНИЕ: модуль o27_run_lock недоступен "
              f"({_O27_ERR}). Защита от двойного запуска ВЫКЛЮЧЕНА "
              f"(явный --no-run-lock или репозиторий не задан).",
              flush=True)
        return (a.run_id or "no-lock"), None

    # ---- пороги: CLI-аргументы важнее env-переменных ----
    # env нужен для ТЕСТОВ (подставить маленький порог), CLI - для
    # боевого прогона с явными значениями.
    if getattr(a, "lock_stale_min", None) is not None:
        O27.STALE_MIN = float(a.lock_stale_min)
    if getattr(a, "lock_wait_s", None) is not None:
        O27.LOCK_WAIT_S = float(a.lock_wait_s)
    if getattr(a, "lock_hb_every_s", None) is not None:
        O27.HB_EVERY_S = float(a.lock_hb_every_s)
    if getattr(a, "hf_warn_gb", None) is not None:
        O27.WARN_GB = float(a.hf_warn_gb)
    if getattr(a, "hf_stop_gb", None) is not None:
        O27.STOP_GB = float(a.hf_stop_gb)
    print(f"О27: пороги stale={O27.STALE_MIN:.0f} мин wait={O27.LOCK_WAIT_S:.0f} с "
          f"hb={O27.HB_EVERY_S:.0f} с warn={O27.WARN_GB:.0f} ГБ "
          f"stop={O27.STOP_GB:.0f} ГБ", flush=True)

    run_id = a.run_id or O27.make_run_id()
    parent_run_id = None
    if resume_ck is not None:
        parent_run_id = (resume_ck.get("meta", {}) or {}).get("run_id")
    _o27_parent_run_id_box[0] = parent_run_id
    # ВАЖНО: run_id генерирует ТОЛЬКО rank0 (main). Остальные ранги
    # получат его через broadcast в o27_broadcast_decision - иначе
    # у каждого ранга будет свой run_id, и rank1 увидит в локе
    # "чужой" run_id, то есть сам себя заблокирует.
    if not is_main():
        run_id = "(pending)"

    print(f"О27 RUN_ID: {run_id}", flush=True)
    print(f"О27 RUN_ID: host={O27.host_name()} utc={O27._utc_now()} "
          f"kernel_run_type="
          f"{os.environ.get('KAGGLE_KERNEL_RUN_TYPE', '-')}", flush=True)
    # ВАЖНО: run_id кладём в общий ящик ДО broadcast - иначе rank0
    # отправит в коллектив пустой буфер, и остальные ранги не узнают
    # свой run_id (останется "(pending)").
    _o27_run_id_box[0] = run_id
    if parent_run_id:
        print(f"О27 PARENT_RUN_ID: {parent_run_id} (resume из чекпоинта)",
              flush=True)

    if not a.hf_repo or a.no_run_lock:
        print("О27: лок выключен (нет --hf-repo или --no-run-lock)",
              flush=True)
        return run_id, None

    lock = O27.RunLock(repo_id=a.hf_repo, run_id=run_id, enabled=True,
                       token=_o27_token(a))
    local_ok = True
    local_msg = ""
    if is_main():
        try:
            lock.acquire()
        except O27.RunLockError as e:
            local_ok = False
            local_msg = str(e)
        except Exception as e:
            local_ok = False
            local_msg = f"{type(e).__name__}: {str(e)[:300]}"
    ok_all, msg_all = o27_broadcast_decision(local_ok, local_msg)
    if not ok_all:
        # ---- ГРОМКОЕ ПАДЕНИЕ ДО ОБУЧЕНИЯ ----
        # Требование ТЗ: "RUN LOCK HELD by <run_id>, heartbeat N min
        # ago" и никакой записи в репозиторий.
        _why = msg_all or "лок занят другим прогоном"
        print(f"*** СТОП: {_why}", flush=True)
        print("*** Прогон НЕ начинает обучение и НИЧЕГО не пишет "
              "в репозиторий чекпоинтов.", flush=True)
        raise SystemExit("О27 RUN LOCK: " + _why)
    if is_main():
        lock.start_heartbeat(step_getter=lambda: _o27_step_box[0])
    return run_id, lock


class _NullMtx:
    """Заглушка контекст-менеджера (когда лок выключен)."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def o27_before_upload(lock, step):
    """
    О27: проверки ПЕРЕД загрузкой чекпоинта.

    1) лок всё ещё наш? (иначе - НЕ грузим, НЕ удаляем, стоп)
    2) хранилище не переполнено? (иначе - стоп)

    Бросает O27.RunLockError / O27.StorageGuardError.
    """
    if lock is None:
        return True
    lock.check_before_upload(step=step)
    ok, _used, _lower, msg = lock.check_storage(step=step)
    if not ok:
        raise O27.StorageGuardError(msg)
    return True


def o27_release(lock):
    """Снять лок при штатном завершении."""
    if lock is None:
        return True
    try:
        return lock.release()
    except Exception as e:
        print(f"О27: не удалось снять лок: {type(e).__name__}: "
              f"{str(e)[:200]}", flush=True)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(T2 / "checkpoints" / "pilot150m"))
    ap.add_argument("--out", default=str(T2 / "runs" / "pilot"))
    ap.add_argument("--packed", default=str(PACKED))
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16",
                    choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--ckpt-every-sec", type=float, default=900.0)
    ap.add_argument("--ckpt-every-steps", type=int, default=1000)
    # ---- О12: как часто проверять, что ранги не разошлись ----
    ap.add_argument("--sync-check-every", type=int, default=50,
                    help="раз в N шагов собирать номер шага со всех "
                         "рангов (all_gather) и проверять рассинхрон")
    # ---- О13: таймаут коллективов DDP (дефолт PyTorch = 10 мин) ----
    ap.add_argument("--ddp-timeout-min", type=int, default=60,
                    help="таймаут init_process_group в минутах")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-batches", type=int, default=8)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--stop-file", default=None)
    # --- О5: DDP и fp16 ---
    ap.add_argument("--ddp", action="store_true",
                    help="включить DDP (обычно не нужно: torchrun "
                         "сам выставляет RANK/WORLD_SIZE)")
    ap.add_argument("--backend", default="auto",
                    choices=["auto", "nccl", "gloo"],
                    help="backend DDP: nccl для CUDA, gloo для CPU")
    ap.add_argument("--init-method", default=None,
                    help="rendezvous-метод DDP, например file://<path>. "
                         "Нужен на Windows, где TCPStore требует libuv "
                         "(в сборке torch его нет). На Kaggle - стандартный "
                         "torchrun, этот аргумент не передаётся.")
    ap.add_argument("--master-port", type=int, default=None,
                    help="порт TCPStore для rendezvous (Kaggle/Linux)")
    ap.add_argument("--ckpt-keep", type=int, default=2,
                    help="сколько последних чекпоинтов хранить")
    ap.add_argument("--hf-repo", default=None,
                    help="приватный HF model-репозиторий для выгрузки "
                         "чекпоинтов (например osa-pilot-ckpt)")
    ap.add_argument("--hf-upload-every-ckpt", action="store_true",
                    help="выгружать последний чекпоинт в HF после "
                         "каждого сохранения")
    ap.add_argument("--hf-token-env", default="HF_TOKEN",
                    help="переменная окружения с HF-токеном")
    ap.add_argument("--resume-from-hf", action="store_true",
                    help="если --resume не задан, найти последний "
                         "чекпоинт в HF-репозитории и продолжить с него")
    ap.add_argument("--max-session-hours", type=float, default=None,
                    help="мягкий лимит сессии: остановиться заранее с "
                         "сохранением (например 11.6 ч при лимите 12 ч)")
    # ---- О8: экономия памяти на T4 ----
    # ---- О27: защита от двойного запуска ----
    ap.add_argument("--run-id", default=None,
                    help="идентификатор прогона (по умолчанию: uuid4 + "
                         "kernel run type + UTC)")
    ap.add_argument("--no-run-lock", action="store_true",
                    help="отключить лок на репозиторий чекпоинтов "
                         "(только для тестов; в бою лок обязателен)")
    ap.add_argument("--lock-stale-min", type=float, default=None,
                    help="возраст брошенного лока, после которого его можно "
                         "забрать (минут; по умолчанию 30)")
    ap.add_argument("--lock-wait-s", type=float, default=None,
                    help="ожидание после захвата лока перед проверкой "
                         "(секунд; по умолчанию 60) - защита от гонки")
    ap.add_argument("--lock-hb-every-s", type=float, default=None,
                    help="период heartbeat лока (секунд; по умолчанию 600)")
    ap.add_argument("--hf-warn-gb", type=float, default=None,
                    help="порог предупреждения о заполнении хранилища HF "
                         "(ГБ; по умолчанию 80)")
    ap.add_argument("--hf-stop-gb", type=float, default=None,
                    help="порог остановки загрузок из-за хранилища HF "
                         "(ГБ; по умолчанию 92)")
    ap.add_argument("--loss-chunk", type=int, default=1024,
                    help="сколько токенов обрабатывать за раз при "
                         "подсчёте потери (0 = без чанкинга). Чанки "
                         "считаются отдельно, поэтому в памяти лежат "
                         "логиты только одного чанка, а не всех "
                         "[B*T, 32000].")
    ap.add_argument("--no-kv-cache", action="store_true",
                    help="не считать KV-кэш при forward (при обучении "
                         "он не нужен, но занимает ~100 MiB на ранг)")
    ap.add_argument("--synthetic", action="store_true",
                    help="СИНТЕТИЧЕСКИЕ данные: случайные id вместо "
                         "чтения корпуса. Для замера памяти/скорости на "
                         "T4 без скачивания корпуса. По умолчанию ВЫКЛЮЧЕН - "
                         "боевой прогон читает настоящий корпус.")
    ap.add_argument("--export-gguf", action="store_true")
    ap.add_argument("--max-hours", type=float, default=None)
    # размер модели (для smoke-теста — крошечный конфиг)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--kv-heads", type=int, default=None)
    ap.add_argument("--inter", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--model-seed", type=int, default=1234)
    ap.add_argument("--threads", type=int, default=1,
                    help="число потоков CPU. 1 = полный детерминизм "
                         "(иначе OpenMP может собрать команду потоков "
                         "по-разному и fp32-суммы разойдутся)")
    ap.add_argument("--deterministic", action="store_true",
                    help="включить torch.use_deterministic_algorithms")
    # ---- О9 ----
    ap.add_argument("--pin-memory", action="store_true",
                    help="готовить батчи в pinned-памяти (асинхронный "
                         "перенос на GPU)")
    ap.add_argument("--profile", type=int, default=0,
                    help="профилировать N шагов после прогрева: "
                         "data/forward/backward/all-reduce/optimizer "
                         "через torch.cuda.Event")
    ap.add_argument("--profile-warmup", type=int, default=20,
                    help="сколько шагов прогрева перед профилем (О9)")
    ap.add_argument("--compile", action="store_true",
                    help="torch.compile модель (О9, включает только если "
                         "даёт прирост и не ломает резюм)")
    ap.add_argument("--no-ddp", action="store_true",
                    help="О9: НЕ включать DDP даже если запущено через "
                         "torchrun (нужно для базы 1 GPU без связи)")
    a = ap.parse_args()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, _on_signal)

    # ---- О5: инициализация процесса-группы DDP ----
    # torchrun выставляет RANK/WORLD_SIZE/LOCAL_RANK. Если их нет -
    # работаем как обычный одиночный процесс (world_size=1).
    rank, world_size, local_rank = ddp_info()
    # ---- О9: --no-ddp отключает обёртку (база "1 GPU без связи") ----
    # Важно: torchrun всё равно ставит RANK/WORLD_SIZE, но обёртки DDP
    # быть не должно - иначе это не "одна GPU", а DDP с заблокированным
    # вторым рангом.
    if a.no_ddp:
        world_size = 1
        rank = 0
        local_rank = 0
        print("DDP ОТКЛЮЧЁН флагом --no-ddp (база 1 GPU)", flush=True)
    use_ddp = (a.ddp or world_size > 1) and not a.no_ddp
    if use_ddp:
        backend = a.backend
        if backend == "auto":
            backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl" and not torch.cuda.is_available():
            backend = "gloo"
        init_kwargs = {}
        if a.init_method:
            init_kwargs["init_method"] = a.init_method
        if a.master_port:
            init_kwargs["rank"] = rank
            init_kwargs["world_size"] = world_size
        # ---- О13: ТАЙМАУТ КОЛЛЕКТИВОВ ----
        # Дефолт PyTorch = 10 минут (600 с). ЭТО МАЛО: после чекпоинта
        # rank0 может заливать в HF ~1,8 ГБ, а rank1 в это время
        # ждёт его в all_reduce градиентов. Если заливка дольше
        # таймаута - rank1 падает и роняет прогон.
        # Ставим 60 минут + фоновую выгрузку (BackgroundUploader),
        # чтобы rank0 вообще не блокировался на заливке.
        try:
            from datetime import timedelta as _timedelta
            init_kwargs["timeout"] = _timedelta(minutes=a.ddp_timeout_min)
        except Exception:
            pass
        try:
            dist.init_process_group(backend=backend, rank=rank,
                                    world_size=world_size, **init_kwargs)
            DDP.update({"enabled": True, "rank": rank,
                        "world_size": world_size, "local_rank": local_rank})
            log_print(f"DDP: backend={backend} rank={rank}/{world_size} "
                      f"local_rank={local_rank} "
                      f"timeout={a.ddp_timeout_min} мин", flush=True)
        except Exception as e:
            print(f"*** DDP init failed: {type(e).__name__}: {e}",
                  flush=True)
            if world_size > 1:
                raise
    else:
        log_print("DDP выключен (world_size=1)", flush=True)

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "checkpoint.pt"
    log_path = out_dir / "train_log.jsonl"
    stop_file = Path(a.stop_file) if a.stop_file else (out_dir / "STOP")

    device = a.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # ---- О10: тип device меняется по ходу кода ----
    # Здесь device - СТРОКА ("cuda"/"cpu"), потому что a.device приходит
    # из argparse как строка. Поэтому здесь сравнение со строкой
    # корректно.
    # Но ниже (строка ~751) device становится torch.device("cuda", N) -
    # и тогда сравнение device == "cuda" уже даёт False.
    # Поэтому дальше по коду device ВСЕГДА приводится к torch.device,
    # а сравнения идут по device.type.
    device = torch.device(device)
    # При DDP каждый ранк работает на своей GPU.
    # О10: было `device == "cuda"` - здесь ещё строка, но чтобы не
    # путаться, сравниваем по device.type.
    if DDP["enabled"] and device.type == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda", DDP["local_rank"])
        torch.cuda.set_device(DDP["local_rank"])
    print(f"device={device} (type={device.type}) dtype={a.dtype}", flush=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(max(1, a.threads))
    try:
        import mkl
        mkl.set_num_threads(max(1, a.threads))
    except Exception:
        pass
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    print(f"threads={torch.get_num_threads()} "
          f"OMP={os.environ.get('OMP_NUM_THREADS')}", flush=True)

    from transformers import LlamaConfig, LlamaForCausalLM
    from o4_model import build_config, count_params

    # ---- модель ----
    resume_ck = None
    resume_path = a.resume

    # ---- О5: --resume-from-hf ----
    # Если --resume не задан, но стоит --resume-from-hf, ищем последний
    # чекпоинт в приватном HF-репозитории сами.
    if (not resume_path or not Path(resume_path).exists()) \
            and a.resume_from_hf and a.hf_repo:
        log_print(f"ищу последний чекпоинт в HF-репозитории {a.hf_repo} ...",
                  flush=True)
        _step, _path = find_latest_ckpt_in_hf(a.hf_repo)
        if _path:
            resume_path = _path
            log_print(f"продолжаю с чекпоинта из HF: {_path}", flush=True)
        else:
            log_print("чекпоинт в HF не найден - начинаю с нуля", flush=True)

    if resume_path and Path(resume_path).exists():
        resume_ck = torch.load(resume_path, map_location="cpu",
                               weights_only=False)
        saved_args = resume_ck.get("meta", {}).get("args", {})
        cfg = build_config(
            ctx=a.ctx or saved_args.get("ctx") or
            resume_ck["meta"]["config"].get("max_position_embeddings"),
            hidden=a.hidden or saved_args.get("hidden") or
            resume_ck["meta"]["config"]["hidden_size"],
            layers=a.layers or saved_args.get("layers") or
            resume_ck["meta"]["config"]["num_hidden_layers"],
            heads=a.heads or saved_args.get("heads") or
            resume_ck["meta"]["config"]["num_attention_heads"],
            kv_heads=a.kv_heads or saved_args.get("kv_heads") or
            resume_ck["meta"]["config"]["num_key_value_heads"],
            inter=a.inter or saved_args.get("inter") or
            resume_ck["meta"]["config"]["intermediate_size"])
        model = LlamaForCausalLM(cfg)
        # ---- О5: проверка, что чекпоинт ОТ ТОЙ ЖЕ модели ----
        # Без этого чужой чекпоинт (например, оставшийся в HF-репо от
        # другой модели) даёт cryptic RuntimeError про missing keys.
        saved_cfg = resume_ck.get("meta", {}).get("config", {}) or {}
        want = {
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_hidden_layers,
            "num_attention_heads": cfg.num_attention_heads,
            "num_key_value_heads": cfg.num_key_value_heads,
            "intermediate_size": cfg.intermediate_size,
            "max_position_embeddings": cfg.max_position_embeddings,
            "vocab_size": cfg.vocab_size,
        }
        got = {k: saved_cfg.get(k) for k in want}
        mism = {k: (got[k], want[k]) for k in want
                if got[k] is not None and got[k] != want[k]}
        if mism:
            print("*** ЧЕКПОИНТ ОТ ДРУГОЙ МОДЕЛИ - несовпадение конфигурации:",
                  flush=True)
            for k, (g, w) in mism.items():
                print(f"    {k}: в чекпоинте {g}, текущая {w}", flush=True)
            print("    Возможно, в HF-репозитории лежит старый чекпоинт "
                  "от другого прогона. Удалите его или укажите --resume "
                  "вручную.", flush=True)
            raise SystemExit(4)
        model.load_state_dict(resume_ck["model"])
        print(f"RESUMED from {resume_path} at step {resume_ck['step']}, "
              f"params {count_params(model):,}", flush=True)
    else:
        cfg = build_config(
            ctx=a.ctx or 2048, hidden=a.hidden or 768,
            layers=a.layers or 12, heads=a.heads or 12,
            kv_heads=a.kv_heads or 4, inter=a.inter or 3072)
        torch.manual_seed(a.model_seed)
        model = LlamaForCausalLM(cfg)
        print(f"params: {count_params(model):,}", flush=True)

    model.to(device)
    model.train()

    # ---- О5: оборачиваем модель в DDP ----
    # ВАЖНО: обёртка делается ПОСЛЕ resume-load_state_dict, иначе
    # load_state_dict попадёт в DDP-обёртку и не найдёт ключи.
    if DDP["enabled"]:
        from torch.nn.parallel import DistributedDataParallel as DDPMod
        # find_unused_parameters=False - все параметры используются
        ddp_model = DDPMod(model, device_ids=[DDP["local_rank"]]
                           if torch.cuda.is_available() else None,
                           output_device=DDP["local_rank"]
                           if torch.cuda.is_available() else None,
                           broadcast_buffers=False)
        log_print("DDP wrapper applied", flush=True)
    else:
        ddp_model = model
    # веса остаются fp32 (master weights), bf16 включается через
    # autocast на forward — так AdamW работает корректно.
    amp_dtype = {"bfloat16": torch.bfloat16,
                  "float16": torch.float16,
                  "float32": None}[a.dtype]

    def autocast_ctx():
        # ---- О9: КРИТИЧЕСКИЙ БАГ ----
        # Раньше было: device_type="cuda" if device == "cuda" else "cpu"
        # Но device - это torch.device("cuda") или torch.device("cuda", 0),
        # а сравнение torch.device("cuda") == "cuda" даёт False!
        # В итоге autocast ВСЕГДА был device_type="cpu" -> CUDA-граф
        # считался БЕЗ autocast -> веса fp32 -> matmul в fp32 на T4.
        # Это и было причиной 7-кратного отставания (3477 ток/с вместо
        # ~15-25 тыс. ток/с).
        # Правильно - сравнивать device.type, а не device.
        # device может быть и строкой ("cuda"/"cpu"), и torch.device -
        # поэтому берём .type через getattr с запасным вариантом.
        if amp_dtype is None:
            return torch.autocast(device_type="cpu", enabled=False)
        dev_type = getattr(device, "type", None) or str(device).split(":")[0]
        return torch.autocast(device_type=dev_type, dtype=amp_dtype)

    # ---- О8: ПОТЕРЯ БЕЗ ЛИШНИХ КОПИЙ ЛОГИТОВ ----
    # Проблема (Kaggle-прогон v8, CUDA OOM на первом шаге):
    #   logits = model(...).logits          -> [B,T,V] fp16 = 500 MiB
    #   logits.float()                      -> копия fp32 = 1000 MiB
    #   log_softmax внутри cross_entropy    -> ещё 1000 MiB
    # Итого ~2.4 GiB только на потерю, при том что backward всё
    # равно пересчитывает lm_head.
    #
    # Решение: считаем потерю по ЧАНКАМ скрытых состояний.
    # Скрытые состояния [B,T,H] (12 MiB) сохраняются, а логиты
    # пересчитываются в backward по одному чанку - тогда в памяти
    # лежит только logits чанка, а не все 32000 колонок сразу.
    def _lm_head(hidden):
        return model.lm_head(hidden)

    def _backbone(model_obj):
        """Вернуть ТОЛЬКО трансформер (без lm_head).

        ВАЖНО: model_obj - это DDP-обёртка, у неё нет атрибута
        '.model' (есть '.module'). Наивный model_obj.model(...) падает:
          AttributeError: 'DistributedDataParallel' object has no
          attribute 'model'
        """
        inner = getattr(model_obj, "module", model_obj)
        return inner.model

    def forward_loss(model_obj, inp, tgt):
        """Потеря с чанковым подсчётом логитов (экономия ~1.7 ГиБ).

        О11: forward здесь идёт НАПРЯМУЮ через inner.model, а НЕ через
        DDP-обёртку - и это было ОШИБКОЙ.

        Почему нельзя через ddp_model(...):
          DDP запускает all-reduce градиентов только если forward прошёл
          ЧЕРЕЗ обёртку (тогда Reducer ставит prepare_for_backward).
          При обходе обёртки all-reduce НЕ ВЫПОЛНЯЕТСЯ - проверено
          замером (train2/o11_allreduce_test2.py):
              forward через ddp.module.model: сумма|grad| rank0=63.81,
                                                 rank1=64.27  (РАЗНЫЕ)
              forward через ddp(...):        сумма|grad| rank0=56.49,
                                                 rank1=56.49  (ОДИНАКОВЫ)
          А через ddp_model(...) вернулись бы ПОЛНЫЕ логиты [B,T,V] -
          это ровно та память, ради которой придуман чанковый подсчёт.

        Поэтому: forward идёт напрямую (экономия памяти), а
        синхронизация градиентов делается ВРУЧНУЮ в _all_reduce_grads()
        - ровно один раз за шаг, после последнего микрошага.
        """
        with autocast_ctx():
            hidden = _backbone(model_obj)(input_ids=inp)[0]
        hidden = hidden.reshape(-1, hidden.size(-1))
        tgt_flat = tgt.reshape(-1)
        n = hidden.size(0)
        if n <= a.loss_chunk or a.loss_chunk <= 0:
            # мелкий батч - считаем целиком
            with autocast_ctx():
                logits = _lm_head(hidden)
            return F.cross_entropy(logits.float(), tgt_flat)
        total = None
        for s in range(0, n, a.loss_chunk):
            h = hidden[s:s + a.loss_chunk]
            with autocast_ctx():
                logits = _lm_head(h)
            l = F.cross_entropy(logits.float(), tgt_flat[s:s + a.loss_chunk],
                                reduction="sum")
            total = l if total is None else total + l
        return total / n

    def _all_reduce_grads():
        """О11: ручной all-reduce градиентов (замена DDP-обёртки).

        DDP не может сделать это сам, потому что его forward обойдён
        (см. forward_loss). Делаем ровно то, что делает DDP:
          1) складываем все градиенты в один плоский буфер
             (_flatten_dense_tensors) - это даёт ОДИН all-reduce
             вместо сотни мелких, и совпадает с бакетами DDP;
          2) all_reduce(SUM);
          3) делим на world_size (DDP усредняет, а не суммирует);
          4) разворачиваем обратно в p.grad.

        Вызывается ОДИН раз за шаг - после последнего микрошага.
        """
        if not (DDP["enabled"] and dist.is_initialized()):
            return
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads:
            return
        flat = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat /= DDP["world_size"]
        for g, f in zip(grads,
                        torch._utils._unflatten_dense_tensors(flat, grads)):
            g.copy_(f)

    # ---- О5: GradScaler для fp16 ----
    # bf16 динамического масштабирования НЕ требует (диапазон значений
    # как у fp32). fp32 - тоже. Только fp16 без scaler даёт inf/NaN.
    #
    # О10: device теперь ВСЕГДА torch.device (приводим в строке выше),
    # поэтому сравнение device != "cpu" больше не работает (оно всегда
    # даёт True - torch.device("cuda", 0) != "cpu" истина даже для CPU).
    # Раньше из-за этого use_scaler был True и для CPU, а GradScaler
    # создавался с device="cpu" при CUDA-градиентах.
    use_scaler = (a.dtype == "float16"
                  and (device.type != "cpu" or USE_SCALER_FORCE))
    scaler = None
    if use_scaler:
        scaler = torch.amp.GradScaler(device=device.type, enabled=True)
        log_print(f"GradScaler: on (device={device.type}, "
                  f"grads on {device})", flush=True)
    elif a.dtype == "float16":
        log_print("GradScaler: выключен (fp16 на CPU численно нестабилен; "
                  "на T4 scaler обязателен)", flush=True)

    # ---- данные ----
    if a.synthetic:
        # О8: СИНТЕТИЧЕСКИЕ данные (для замера памяти/скорости на T4
        # без скачивания корпуса). Последовательность id детерминирована
        # по (seed, step, rank) - как и настоящая.
        log_print("SYNTHETIC DATA: случайные id вместо корпуса "
                  "(корпус не читается)", flush=True)
        mix = SyntheticMixture(a.seq, a.batch_size)
    else:
        mix = Mixture(a.packed)
    rng = random.Random(a.seed)

    # ---- оптимизатор ----
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": a.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, a.beta2), eps=1e-8)

    total_steps = a.steps

    def lr_factor(step):
        """ФАКТОР (0..1), а не абсолютный lr: LambdaLR умножает на
        него base_lr. Зависит от total_steps — поэтому при resume
        должен совпадать total_steps с исходным прогоном."""
        if step < a.warmup:
            return (step + 1) / max(1, a.warmup)
        prog = (step - a.warmup) / max(1, total_steps - a.warmup)
        prog = min(1.0, max(0.0, prog))
        cos = 0.5 * (1 + math.cos(math.pi * prog))
        return a.min_lr_ratio + (1 - a.min_lr_ratio) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    start_step = 0
    # ---- О16: tokens_seen - ПРОИЗВОДНАЯ ОТ ШАГА ----
    # БЫЛО (О14): накопительный счётчик. При резюме он инициализировался
    # ГЛОБАЛЬНЫМ значением, к нему добавлялись локальные токены, и на
    # каждом сохранении all_reduce SUM складывал ГЛОБАЛЬНОЕ значение по
    # рангам ещё раз -> счётчик УДВАИВАЛСЯ при каждом сохранении.
    # За 4 сессии раздулся в 7,32 раза (18,7B вместо 2,56B).
    #
    # ТЕПЕРЬ: tokens_seen = step * tokens_per_step. Счётчик выводится
    # из шага, поэтому не может разойтись ни при каком числе резюмов.
    #
    # tokens_per_step = batch_size * seq * accum * world_size
    # (последний множитель - сумма по рангам).
    TOKENS_PER_STEP = (a.batch_size * a.seq * a.accum
                       * DDP["world_size"])
    tok_seen = 0
    tok_seen_local = 0
    last_positions = []
    if resume_ck is not None:
        opt.load_state_dict(resume_ck["opt"])
        sched.load_state_dict(resume_ck["sched"])
        # О5: восстанавливаем масштаб градиентов fp16. Без этого после
        # resume первые шаги уходят в inf/NaN (scaler начинает со
        # стандартного 65536 и не знает текущего масштаба).
        if scaler is not None and resume_ck.get("scaler"):
            try:
                scaler.load_state_dict(resume_ck["scaler"])
                log_print("GradScaler state restored from checkpoint",
                          flush=True)
            except Exception as e:
                log_print(f"GradScaler state NOT restored: "
                          f"{type(e).__name__}: {e}", flush=True)
        elif scaler is not None:
            log_print("в чекпоинте нет состояния scaler - "
                      "начинаем со стандартного масштаба", flush=True)
        torch.set_rng_state(resume_ck["torch_rng"])
        np.random.set_state(resume_ck["numpy_rng"])
        rng.setstate(resume_ck["python_rng"])
        if resume_ck.get("cuda_rng") and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(resume_ck["cuda_rng"])
        start_step = int(resume_ck["step"])
        # ---- О14: tokens_seen в чекпоинте ----
        # НОВЫЕ чекпоинты (после О14) хранят ГЛОБАЛЬНЫЙ счётчик
        # (сумму по рангам). Старые (сессия 1) хранили PER-RANK -
        # то есть вдвое меньше. Чтобы счётчик продолжался ПРАВИЛЬНО,
        # определяем по метаданным, что записано, и приводим к
        # глобальному.
        # ---- О16: счётчик ПЕРЕСЧИТЫВАЕТСЯ по шагу ----
        # Никакой "пересчёт per_rank -> global": значение выводится
        # из шага, поэтому раздутый счётчик прошлых сессий просто
        # игнорируется. Но мы показываем ФАКТ, чтобы в логе было видно
        # расхождение.
        _prev_tokens = int(resume_ck.get("meta", {}).get("tokens_seen", 0))
        _scope = resume_ck.get("meta", {}).get("tokens_scope", "per_rank")
        _derived = start_step * TOKENS_PER_STEP
        if _prev_tokens and _prev_tokens != _derived:
            print(f"внимание: счётчик токенов в чекпоинте "
                  f"({_prev_tokens:,}, scope={_scope}) не совпадает с "
                  f"step*tokens_per_step ({_derived:,}) - "
                  f"использую ПРОИЗВОДНОЕ значение", flush=True)
        tok_seen = _derived
        tok_seen_local = 0
        last_positions = resume_ck.get("data_state", {}).get("positions", [])
        # Шедулер: в обычном ходе на шаге N печатается lr = factor(N),
        # то есть last_epoch == N в момент старта шага N. Поэтому при
        # восстановлении last_epoch = start_step, а lr ставится вручную
        # (он был посчитан при старом total_steps, а он мог измениться).
        sched.last_epoch = start_step
        for g in opt.param_groups:
            g["lr"] = a.lr * lr_factor(start_step)
        sched._last_lr = [g["lr"] for g in opt.param_groups]
        print(f"optimizer/scheduler/RNG/data-position restored, "
              f"step={start_step}, tokens={tok_seen:,}, "
              f"lr={opt.param_groups[0]['lr']:.3e}", flush=True)

    cfg_meta = dict(cfg.to_dict())
    cfg_meta["rope_theta"] = 10000.0
    # ---- О8: при обучении KV-кэш не нужен ----
    # LlamaConfig по умолчанию use_cache=True, и тогда forward
    # возвращает KV-кэш (на bs16x512 это ~96 MiB на ранг) и держит
    # его в графе до backward. В обучении он бесполезен.
    if a.no_kv_cache:
        cfg.use_cache = False
        if hasattr(model, "config"):
            model.config.use_cache = False
        log_print("use_cache=False (KV-кэш при обучении не нужен)",
                  flush=True)

    # ---- валидация ----
    @torch.no_grad()
    def evaluate(bucket, n_batches, seq_len):
        # ---- О14: ГРОМКИЙ WARN вместо молчаливого None ----
        # БЫЛО: p = PACKED / f"heldout_{bucket}.bin"
        #   где PACKED - ГЛОБАЛЬНАЯ переменная (train2/packed, рядом со
        #   скриптом). Но ноутбук передаёт --packed (каталог корпуса в
        #   /kaggle/temp) - и held-out лежит ИМЕННО ТАМ. Из-за этого
        #   evaluate() молча возвращала None, val не считался НИ РАЗУ,
        #   а в progress.json val = {} без единого предупреждения.
        # ТЕПЕРЬ: ищем в a.packed (тот же каталог, что и у обучения),
        # и если файла нет - ГРОМКОЕ сообщение + val_status="missing".
        p = Path(a.packed) / f"heldout_{bucket}.bin"
        if not p.exists():
            msg = (f"*** ВНИМАНИЕ: held-out для бакета '{bucket}' НЕ "
                   f"НАЙДЕН ({p}). Валидация не будет посчитана. "
                   f"Ищем в --packed={a.packed}. "
                   f"Проверь, что в датасете есть packed/heldout_{bucket}.bin")
            print(msg, flush=True)
            VAL_MISSING.append(bucket)
            return None
        pb = PackedBucket(p, f"heldout_{bucket}")
        if pb.n < seq_len + 2:
            print(f"*** ВНИМАНИЕ: held-out '{bucket}' слишком короткий "
                  f"({pb.n} токенов < {seq_len + 2}) - валидация "
                  f"пропущена", flush=True)
            VAL_MISSING.append(bucket)
            return None
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        r = random.Random(999)
        for _ in range(n_batches):
            start = r.randrange(0, max(1, pb.n - seq_len - 1))
            toks = pb.tokens(start, seq_len + 1).astype(np.int64)
            inp = torch.from_numpy(toks[:-1]).unsqueeze(0).to(device)
            tgt = torch.from_numpy(toks[1:]).unsqueeze(0).to(device)
            # О8: валидация тоже не должна создавать полные логиты -
            # считаем по чанкам, как в forward_loss, но без backward.
            with autocast_ctx():
                hidden = model.model(input_ids=inp)[0]
            hidden = hidden.reshape(-1, hidden.size(-1))
            tgt_flat = tgt.reshape(-1)
            n = hidden.size(0)
            chunk = a.loss_chunk if a.loss_chunk > 0 else n
            total = None
            for s in range(0, n, chunk):
                with autocast_ctx():
                    logits = _lm_head(hidden[s:s + chunk])
                l = F.cross_entropy(logits.float(),
                                    tgt_flat[s:s + chunk], reduction="sum")
                total = l if total is None else total + l
            loss = total / n
            tot_loss += loss.item() * tgt.numel()
            tot_tok += tgt.numel()
        model.train()
        mean = tot_loss / max(1, tot_tok)
        return {"loss": mean, "ppl": math.exp(min(20.0, mean))}

    # ---- цикл обучения ----
    t_start = time.time()
    last_ckpt = time.time()
    logf = open(log_path, "a", encoding="utf-8")
    step = start_step - 1
    stopped_by = None
    # ---- О9: предвыборщик данных ----
    _prefetch = Prefetcher(pin=bool(a.pin_memory))
    # скорость считаем по интервалу, а не от начала сессии: после
    # resume tok_seen уже большой, и деление на полное время дало бы
    # бессмысленное число
    win_tok = 0
    win_t0 = time.time()
    # ---- О12: начало окна скорости (для правильного ETA) ----
    win_start_step = 0
    # ---- О10: накопление метрик для progress.json ----
    # ---- О14: буфер скользящего среднего по ШАГАМ ----
    # loss_avg_100 = среднее loss по последним 100 ШАГАМ (не по
    # записям лога). Буфер на GPU, читается только при логировании.
    LOSS_AVG_WINDOW = 100
    loss_buf = None
    loss_buf_n = 0
    loss_buf_pos = 0
    loss_last = None
    # О31 (Фил): loss_avg100 задаётся только при логировании шага
    # (step % log_every == 0). После resume с шага не кратного
    # log_every (77920) чекпоинт 78000 наступал раньше первого лога ->
    # UnboundLocalError у rank0 при сборке progress.json, rank1 ждал в
    # barrier -> NCCL watchdog. Это и было "зависание" сессии 5.
    loss_avg100 = None
    last_val = {}           # последний val loss по бакетам
    # ---- О14: какие бакеты валидации не удалось посчитать ----
    # Если список не пуст - в progress.json пишем val_status="missing"
    # и перечисляем проблемные бакеты. Молчаливый пустой val больше
    # НЕ ДОПУСКАЕТСЯ.
    VAL_MISSING = []
    val_status = "not_run_yet"
    last_val_all = None
    last_tps = 0.0
    last_mfu = 0.0
    last_peak_mb = 0.0
    # ---- О11: счётчик неудачных выгрузок подряд ----
    # Причина: в боевом прогоне create_repo падал из-за двойного
    # владельца в id, ошибка печаталась в одну строку и обучение
    # МОЛЧА продолжалось без выгрузки (в репо за 70 минут не появилось
    # ни одного файла). Теперь о неудаче сообщаем ГРОМКО и при каждом
    # логировании шага.
    hf_fail_streak = 0
    # ---- О13: ФОНОВАЯ выгрузка чекпоинтов в HF ----
    # rank0 больше не блокируется на заливке ~1,8 ГБ - она идёт в
    # отдельном потоке, а rank1 не простаивает в ожидании.
    uploader = (BackgroundUploader(a.hf_repo, ckpt_keep=a.ckpt_keep)
                if a.hf_repo else None)

    # ---- О27: run_id + лок на репозиторий чекпоинтов ----
    # ДЕЛАЕМ ДО обучения: если лок занят другим прогоном, падаем
    # сейчас, не потратив ни минуты GPU-квоты.
    _run_id, _lock = o27_setup(a, resume_ck)
    _o27_run_id_box[0] = _run_id
    _o27_lock_box[0] = _lock
    # загрузчику нужен лок: он проверяет его перед КАЖДОЙ загрузкой
    if uploader is not None:
        uploader.run_lock = _lock
    print(f"О27: run_id={_run_id} lock="
          f"{'включён' if _lock else 'выключен'}", flush=True)
    # ---- О6: MFU и память GPU в логе ----
    # FLOPS на токен для transformer без dropout: C = 6N.
    # У dropout было бы 8N, но в конфиге dropout нет (проверено).
    N_PARAMS = count_params(model)
    FLOPS_PER_TOKEN = 6.0 * N_PARAMS
    # пик fp16 tensor-core на T4 (65 TFLOPS на GPU)
    PEAK_PER_GPU = 65e12
    n_gpu = max(1, DDP["world_size"] if DDP["enabled"]
                else (torch.cuda.device_count()
                      if torch.cuda.is_available() else 1))
    PEAK_TOTAL = PEAK_PER_GPU * n_gpu
    log_print(f"MFU-база: params={N_PARAMS:,} "
              f"C=6N={FLOPS_PER_TOKEN/1e9:.2f} GFLOP/токен, "
              f"GPU={n_gpu}, пик={PEAK_TOTAL/1e12:.0f} TFLOP/s", flush=True)

    # ---- О6: оценка времени до конца эпохи ----
    # Печатаем ДО обучения: пользователь должен сразу видеть, сколько
    # это займёт и в скольких сессиях.
    def print_eta():
        if start_step <= 0:
            # первый запуск: считаем по корпусу
            try:
                meta_j = json.loads(
                    (Path(a.packed) / "meta.json").read_text(encoding="utf-8"))
                total_tok = meta_j["totals"]["train_tokens"]
            except Exception:
                total_tok = 0
            if total_tok:
                steps_needed = int(math.ceil(total_tok /
                                             (a.batch_size * a.seq * a.accum
                                              * n_gpu)))
                print(f"ЦЕЛЬ: {steps_needed:,} шагов на 1 эпоху "
                      f"({total_tok/1e9:.2f} млрд токенов, "
                      f"{a.batch_size * a.seq * a.accum * n_gpu:,} ток/шаг)",
                      flush=True)
        else:
            steps_needed = total_steps - start_step
            print(f"ПРОДОЛЖЕНИЕ: со шага {start_step:,} "
                  f"осталось {steps_needed:,} шагов", flush=True)

    print_eta()

    # ---- О9: профилирование шага ----
    # Разбиваем шаг на data / forward / backward / all-reduce /
    # optimizer. Меряем через torch.cuda.Event (чистое GPU-время),
    # а data - через wall-clock (это CPU-работа, в GPU-графе её нет).
    # События создаются НОВЫМИ на каждый микрошаг: переиспользовать одни
    # и те же нельзя - record() перезапишет начало, и мы потеряем все
    # микрошаги кроме последнего.
    PROF = {"forward": 0.0, "backward": 0.0, "optimizer": 0.0,
            "data_wall": 0.0, "steps": 0, "micro": 0,
            "_ev": [], "_sync": False}
    prof_start = int(a.profile_warmup) if a.profile else 10 ** 9
    prof_until = prof_start + int(a.profile) if a.profile else 0

    def _new_ev():
        """Новая пара событий (start/stop) для одного участка."""
        if not torch.cuda.is_available():
            return None, None
        return (torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True))

    def _profile_report():
        n = max(1, PROF["steps"])
        print()
        print("=" * 68)
        print(f"ПРОФИЛЬ ШАГА (усреднение по {PROF['steps']} шагам, "
              f"{PROF['micro']} микрошагов)")
        print("=" * 68)
        gpu_tot = 0.0
        for k, label in (("forward", "forward"),
                         ("backward", "backward*"),
                         ("optimizer", "optimizer")):
            ms = PROF[k] / n
            gpu_tot += ms
            print(f"  {label:<12} {ms:>8.2f} мс/шаг  "
                  f"{ms / max(gpu_tot + PROF['data_wall'] / n, 1e-9) * 100:>5.1f}%")
        data_ms = PROF["data_wall"] / n
        print(f"  {'ИТОГО GPU':<12} {gpu_tot:>8.2f} мс/шаг")
        print(f"  {'data(CPU)':<12} {data_ms:>8.2f} мс/шаг "
              f"(wall-clock, ожидание батча)")
        print(f"  {'шаг всего':<12} {gpu_tot + data_ms:>8.2f} мс/шаг")
        print("  * backward включает all-reduce градиентов DDP "
              "(изолировать его нельзя - он внутри backward)")
        return gpu_tot

    # ---- О31 (Фил): СТЕКИ ПРИ ЗАВИСАНИИ ----
    # Если шаг не завершился за OSA_STACKDUMP_S секунд (по умолчанию 420,
    # раньше сторожа NCCL в 480 с), faulthandler из C-потока (без GIL)
    # печатает стеки ВСЕХ потоков в stderr. Прогон не прерывается.
    # 0 - выключено. Перевзводится в начале каждого шага.
    import faulthandler as _o31_fh
    import sys as _o31_sys
    _o31_dump_s = int(os.environ.get("OSA_STACKDUMP_S", "420"))

    def _o31_arm():
        if _o31_dump_s > 0:
            try:
                _o31_fh.dump_traceback_later(_o31_dump_s, repeat=False,
                                             file=_o31_sys.stderr, exit=False)
            except Exception:
                pass

    for step in range(start_step, total_steps):
        _o31_arm()
        lr = opt.param_groups[0]["lr"]
        opt.zero_grad(set_to_none=True)
        # ---- О9: loss держим ТЕНЗОРОМ на устройстве ----
        # .item() на каждом микрошаге синхронизировал GPU. Читаем
        # значение один раз - при логировании.
        step_loss = torch.zeros((), device=device, dtype=torch.float32)
        bucket_used = {}
        # ---- О5: данные детерминированы по (seed, step, rank) ----
        # Поэтому resume продолжает ровно с того же места, и два ранка
        # получают РАЗНЫЕ данные (rank входит в seed).
        step_rng_ = step_rng(a.seed, step, DDP["rank"])
        # ---- О9: первый батч шага заказываем ДО цикла ----
        _prefetch.submit(mix, a.batch_size, a.seq, step_rng_)
        prof_this = prof_start <= step < prof_until
        for micro in range(a.accum):
            # ---- О9: предвыборка батча в отдельном потоке ----
            # sample_batch() читает из memmap на CPU и раньше блокировал
            # GPU на всё время чтения. Теперь батч готовится в фоновом
            # потоке, пока GPU считает предыдущий.
            # ДЕТЕРМИНИЗМ СОХРАНЁН: все батчи шага заказываются с тем же
            # step_rng_ в том же порядке, и предвыборка НЕ пересекает
            # границу шага (у следующего шага другой rng).
            t_data_wall = time.perf_counter()
            inp, tgt, picks = _prefetch.get()
            if prof_this:
                PROF["data_wall"] += time.perf_counter() - t_data_wall
            last_positions = picks
            inp = inp.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            # ---- О9: события профиля ----
            # События НОВЫЕ на каждый микрошаг (переиспользовать нельзя:
            # record() перезапишет начало). Значения читаем ОДИН раз в
            # конце шага - после одной synchronize. Раньше я синхронизировал
            # на каждом микрошаге, это и ломало скорость, и давало ошибку
            # "Both events must be completed before calculating elapsed time".
            f0 = f1 = b0 = b1 = None
            if prof_this:
                f0, f1 = _new_ev()
                b0, b1 = _new_ev()
                f0.record()
            loss = forward_loss(ddp_model, inp, tgt)
            if prof_this:
                f1.record()
                b0.record()
            # ---- О9: DDP no_sync на первых accum-1 микрошагах ----
            # Без этого all-reduce градиентов (153M параметров, ~0.6 ГБ
            # в fp32) делался на КАЖДЫЙ микрошаг (4 раза за шаг) вместо
            # одного. Между T4 в Kaggle только PCIe - лишние 3
            # all-reduce стоили заметную долю времени.
            sync_now = (micro == a.accum - 1)
            # ---- О11: синхронизация градиентов делается ВРУЧНЮЮ ----
            # Раньше здесь стоял ddp_model.no_sync() - но DDP и так не
            # синхронизировал градиенты (forward обходит обёртку), так
            # что no_sync был бесполезен. Теперь на последнем
            # микрошаге явно делаем all-reduce (см. _all_reduce_grads).
            with contextlib.nullcontext():
                # ---- О5: fp16 -> масштабируем перед backward ----
                if scaler is not None:
                    scaler.scale(loss / a.accum).backward()
                else:
                    (loss / a.accum).backward()
            if sync_now:
                # О11: ОДИН all-reduce за шаг (все 153M параметров
                # одним плоским буфером - как бакеты DDP)
                _all_reduce_grads()
            if prof_this:
                b1.record()
                # накапливаем пары событий; прочитаем в конце шага
                PROF["_ev"].append(("fwd", f0, f1))
                PROF["_ev"].append(("bwd", b0, b1))
                PROF["_sync"] = sync_now
            # ---- О9: НЕ вызываем .item() на каждом микрошаге ----
            step_loss = step_loss + loss.detach() / a.accum
            for b, _s in picks:
                bucket_used[b] = bucket_used.get(b, 0) + 1
            # ---- О16: токены НЕ накапливаются ----
            # tokens_seen выводится из шага (step * tokens_per_step),
            # поэтому накапливать тут нечего. tok_seen_local больше
            # не используется для счётчика - только для win_tok
            # (скорость ток/с).
            win_tok += tgt.numel()
            # ---- О9: заказать следующий батч (в фоне) ----
            # Только ВНУТРИ шага: у следующего шага другой rng.
            if micro < a.accum - 1:
                _prefetch.submit(mix, a.batch_size, a.seq, step_rng_)
        if prof_this:
            # ---- О9: читаем события один раз, после synchronize ----
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            try:
                fwd_ms = bwd_ms = 0.0
                for kind, e0, e1 in PROF["_ev"]:
                    ms = e0.elapsed_time(e1)
                    if kind == "fwd":
                        fwd_ms += ms
                    else:
                        bwd_ms += ms
                PROF["forward"] += fwd_ms
                # all-reduce - это разница между последним микрошагом
                # (где DDP синхронизирует градиенты) и средним остальных.
                # Изолировать его иначе нельзя: он ВНУТРИ backward.
                PROF["backward"] += bwd_ms
                PROF["_ev"] = []
                PROF["micro"] += 4 if a.accum == 4 else a.accum
            except Exception as e:
                print(f"profile event error: {type(e).__name__}: {e}",
                      flush=True)
                PROF["_ev"] = []
            PROF["steps"] += 1

        # ---- O14: накопление loss ПО ШАГАМ (для loss_avg_100) ----
        # БЫЛО: loss_hist.append() делалось ТОЛЬКО при логировании
        # (раз в log_every=100 шагов), поэтому "loss_avg_100" на
        # самом деле было средним по 100 ЗАПИСЯМ ЛОГА = по 10 000
        # шагов. Имя вводило в заблуждение.
        # ТЕПЕРЬ: скользящее окно по последним 100 ШАГАМ. Значение
        # копируется в GPU-буфер на каждом шаге (без .item(), то есть
        # без синхронизации), а среднее читается только при логировании.
        if loss_buf is None:
            loss_buf = torch.zeros(LOSS_AVG_WINDOW, device=device,
                                   dtype=torch.float32)
            loss_buf_n = 0
            loss_buf_pos = 0
        if DDP["rank"] == 0:
            loss_buf[loss_buf_pos] = step_loss.detach().to(
                device, non_blocking=True).float()
        loss_buf_pos = (loss_buf_pos + 1) % LOSS_AVG_WINDOW
        loss_buf_n = min(loss_buf_n + 1, LOSS_AVG_WINDOW)

        # ---- О5: unscale_ ПЕРЕД clip_grad_norm_ ----
        # Порядок обязателен: клиппить масштабированные градиенты нельзя.
        # ВАЖНО: unscale_() принимает ОПТИМИЗАТОР (он сам берёт
        # param_groups), а не итератор параметров. С параметрами
        # падает: "AttributeError: 'generator' object has no attribute
        # 'param_groups'" - на T4 это уронило бы первый же fp16-шаг.
        o0 = o1 = None
        if prof_this:
            o0, o1 = _new_ev()
            o0.record()
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), a.grad_clip)
        if scaler is not None:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        if prof_this:
            o1.record()
            try:
                # ---- О9: synchronize ПЕРЕД elapsed_time ----
                # Без синхронизации событие может быть ещё не завершено:
                #   RuntimeError: Both events must be completed before
                #   calculating elapsed time.
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                PROF["optimizer"] += o0.elapsed_time(o1)
            except Exception as e:
                print(f"profile optimizer error: {type(e).__name__}: {e}",
                      flush=True)

        if step % a.log_every == 0 or step == total_steps - 1:
            now = time.time()
            win_dt = max(1e-9, now - win_t0)
            tps = win_tok / win_dt
            # ---- О5: усредняем loss по ранкам (иначе в логе потери
            # разных ранков смешаны) ----
            # О9: читаем значение ОДИН раз, только здесь (при логировании).
            step_loss_avg = all_reduce_mean(step_loss.item())
            # ---- О6: MFU и память GPU ----
            # MFU = (FLOPS реальные) / (пик). Реальные FLOPS за окно =
            # токены * C(6N).
            # ВАЖНО (О8): win_tok считается ТОЛЬКО для этого ранга, а
            # пик берётся на одну GPU -> считаем MFU относительно пика
            # ОДНОЙ GPU (PEAK_PER_GPU), иначе MFU занижается в
            # world_size раз. На 2 рангах это давало 2.5% вместо ~5%.
            win_flo = win_tok * FLOPS_PER_TOKEN
            mfu = win_flo / (win_dt * PEAK_PER_GPU) if PEAK_PER_GPU else 0.0
            gpu_mem = ""
            if torch.cuda.is_available():
                try:
                    mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                    res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
                    gpu_mem = (f" gpu_mem {mem_mb:.0f}/{res_mb:.0f}MB")
                except Exception:
                    gpu_mem = ""
            # ---- О8: пик памяти на ранг (allocated = реально занято) ----
            peak_mb = 0.0
            if torch.cuda.is_available():
                try:
                    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                except Exception:
                    peak_mb = 0.0
            # ---- О6: ETA до конца по текущей скорости ----
            # О12: БЫЛО: steps_left * win_tok / tps.
            # win_tok - токены за ОКНО (log_every шагов), а не за шаг,
            # поэтому ETA был завышен в log_every раз (100 раз!).
            # ПРАВИЛЬНО: время одного шага = win_dt / шагов_в_окне,
            # и ETA = steps_left * время_шага.
            steps_left = max(0, total_steps - step - 1)
            steps_in_window = max(1, (step - win_start_step) + 1)
            sec_per_step = win_dt / steps_in_window
            eta_h = (steps_left * sec_per_step) / 3600.0 \
                if sec_per_step > 0 else 0.0
            # ---- О12: tok/s - на ранг; сумма по рангам тоже ----
            # tps считается по win_tok этого ранга -> это скорость
            # ОДНОГО ранга. Суммарная = tps * world_size.
            tps_total = tps * max(1, DDP["world_size"])
            rec = {"step": step, "loss": round(step_loss_avg, 5),
                   "lr": round(lr, 9), "tps": round(tps, 1),
                   "tps_total": round(tps_total, 1),
                   "tokens": tok_seen, "buckets": bucket_used,
                   "mfu": round(mfu, 4),
                   "eta_h": round(eta_h, 3),
                   "rank": DDP["rank"],
                   "peak_mem_mb": round(peak_mb, 1),
                   "scale": (float(scaler.get_scale())
                             if scaler is not None else None),
                   "elapsed_s": round(now - t_start, 1)}
            # ---- О10: скользящее среднее loss за последние 100 шагов --
            # для progress.json (следить за прогоном без лога Kaggle). ----
            # ---- О14: loss_avg_100 - ЧЕСТНО ПО ШАГАМ ----
            # loss_buf заполняется на КАЖДОМ шаге (см. выше).
            # Здесь только ЧИТАЕМ среднее - синхронизация одна,
            # в момент логирования.
            if loss_buf is not None and loss_buf_n > 0:
                loss_avg100 = round(
                    float(loss_buf[:loss_buf_n].mean().item()), 5)
            else:
                loss_avg100 = None
            loss_last = (round(step_loss_avg, 5)
                         if loss_buf is not None else None)
            last_tps = tps
            last_mfu = mfu
            last_peak_mb = peak_mb
            if is_main():
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"step {step}/{total_steps} loss {step_loss_avg:.4f} "
                      f"lr {lr:.3e} {tps:.0f} tok/s/rank "
                      f"({tps_total:.0f} сумма) "
                      f"MFU {mfu*100:.1f}%{gpu_mem} "
                      f"peak {peak_mb:.0f}MB "
                      f"scale {rec['scale'] if rec['scale'] else '-'} "
                      f"ETA {eta_h:.1f} ч", flush=True)
                # ---- О11: при неудачной выгрузке напоминаем на КАЖДОМ
                # логировании шага - иначе проблема теряется в логе. ----
                if hf_fail_streak:
                    print(f"!!! ВНИМАНИЕ: HF-ВЫГРУЗКА НЕ УДАЁТСЯ "
                          f"({hf_fail_streak} подряд) - чекпоинты НЕ "
                          f"попадают в HF. Проверь --hf-repo и доступ.",
                          flush=True)
            elif peak_mb:
                # ранг не 0 тоже печатает свой пик (для probe)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"[rank {DDP['rank']}] step {step} peak_mem "
                      f"{peak_mb:.0f} MB", flush=True)
            elif DDP["enabled"] and DDP["rank"] != 0:
                # ---- О12: ранг != 0 печатает СВОЙ прогресс ----
                # Раньше на CPU (peak_mb == 0) rank1 не печатал НИЧЕГО -
                # поэтому в боевом логе исчезновение строк rank1 было
                # единственным признаком рассинхрона. Теперь каждый
                # ранг печатает свой шаг - расхождение видно сразу.
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                print(f"[rank {DDP['rank']}] step {step}/{total_steps} "
                      f"loss {step_loss_avg:.4f} {tps:.0f} tok/s/rank",
                      flush=True)
            # ---- О9: сбрасываем окно скорости ----
            # Раньше win_tok/win_t0 НИКОГДА не сбрасывались, поэтому
            # tps всегда было средним С НАЧАЛА сессии - вместе с
            # прогревом (cuBLAS autotune, аллокатор, первые шаги,
            # которые GradScaler пропускает). На коротком пробнике это
            # занижало скорость заметно. Теперь окно = последние
            # a.log_every шагов.
            win_tok = 0
            win_t0 = time.time()
            # ---- О12: начало окна - нужно для правильного ETA ----
            win_start_step = step + 1

        # ---- валидация по бакетам ----
        if ((step + 1) % a.val_every == 0 or step == total_steps - 1) \
                and is_main():
            # ---- О5: валидацию делает только rank 0 (иначе все ранки
            # тратят GPU на одно и то же) ----
            vals = {}
            VAL_MISSING.clear()
            for b in ("ru", "en", "edu"):
                r = evaluate(b, a.val_batches, a.seq)
                if r:
                    vals[b] = {"loss": round(r["loss"], 5),
                               "ppl": round(r["ppl"], 3)}
            # ---- О14: статус валидации (молчаливый пустой val запрещён) --
            if VAL_MISSING:
                val_status = "missing"
                print(f"*** ВНИМАНИЕ: ВАЛИДАЦИЯ НЕ ПОЛНАЯ - "
                      f"не удалось посчитать бакеты: "
                      f"{', '.join(VAL_MISSING)}. "
                      f"Посчитано: {len(vals)} из 3.", flush=True)
            elif vals:
                val_status = "ok"
            else:
                val_status = "empty"
            logf.write(json.dumps({"step": step, "val": vals,
                                   "val_status": val_status,
                                   "val_missing": VAL_MISSING}) + "\n")
            logf.flush()
            # ---- О10: запоминаем val для progress.json ----
            last_val = {b: {"loss": v["loss"], "ppl": v["ppl"]}
                        for b, v in vals.items()}
            # ---- О14: ОБЩИЙ val loss (среднее по бакетам) ----
            last_val_all = (round(sum(v["loss"] for v in vals.values())
                                   / len(vals), 5) if vals else None)
            if vals:
                s = "  ".join(f"{b}: loss {v['loss']:.4f} ppl {v['ppl']:.1f}"
                              for b, v in vals.items())
                print(f"  VAL step {step}: {s} "
                      f"(общий {last_val_all:.4f})", flush=True)
            else:
                print(f"  VAL step {step}: НИ ОДНОГО бакета не посчитано! "
                      f"status={val_status}", flush=True)
        if (step + 1) % a.val_every == 0 or step == total_steps - 1:
            barrier()

        # ---- остановка / чекпоинт ----
        # О12: РЕШЕНИЯ ПРИНИМАЮТСЯ СОГЛАСОВАННО НА ВСЕХ РАНГАХ.
        # Раньше каждый ранк решал сам, а last_ckpt обновлялся только
        # в if is_main() -> rank1 считал need_ck=True на каждом шаге и
        # вызывал barrier() там, где rank0 вызывал all_reduce(loss).
        # Коллективы сопоставлялись НЕ ТЕ -> зависание или мусор в loss.
        if stop_file.exists():
            stopped_by = f"stop-file {stop_file}"
            print(f">>> {stopped_by}", flush=True)
        # Решение по ШАГУ одинаково у всех рангов (шаг у них общий).
        step_decided = ((step + 1) % a.ckpt_every_steps == 0 or
                        step == total_steps - 1)
        # Решения по ВРЕМЕНИ / СТОПУ - разные у рангов, согласуем.
        # ВАЖНО: лимиты сессии тоже входят сюда, иначе один ранг
        # выйдет из цикла, а другой останется в barrier.
        local_stop = bool(stopped_by or STOP)
        limit_hit = None
        if a.max_hours and (time.time() - t_start) > a.max_hours * 3600:
            limit_hit = "max-hours"
        elif (a.max_session_hours and
              (time.time() - t_start) > a.max_session_hours * 3600):
            limit_hit = "max-session-hours"
        # Причина остановки - тоже через коллектив, иначе ранги выйдут
        # из цикла с РАЗНЫМИ причинами (а значит разные строки в логе).
        local_reason = 0
        if stopped_by:
            local_reason = 1
        elif STOP:
            local_reason = 2
        elif limit_hit == "max-hours":
            local_reason = 3
        elif limit_hit == "max-session-hours":
            local_reason = 4
        # О12: лимит сессии тоже входит в решение - иначе один ранг
        # выйдет из цикла, а другой останется висеть в barrier.
        local_need_ck = (local_stop or (limit_hit is not None) or
                         (time.time() - last_ckpt) > a.ckpt_every_sec)
        # ---- О27: проверка лока и хранилища ПЕРЕД сохранением/загрузкой ----
        # Делаем ДО sync_decisions: тогда local_stop/local_reason попадут
        # в коллектив и остановка разнесётся ВСЕМ рангам. Иначе rank1
        # продолжил бы учиться и писать в репозиторий, куда пишет чужой
        # прогон.
        # Проверяем только когда шаг потенциально требует чекпоинта,
        # иначе каждый шаг делал бы 1-2 HTTP-запроса.
        _will_ck = bool(step_decided or local_need_ck)
        if _o27_stop_reason[0] is not None:
            # остановка уже объявлена в прошлом шаге - не продолжаем
            local_stop = True
            local_reason = 5
        # О31 (Фил): сетевые проверки HF (лок/хранилище) БОЛЬШЕ НЕ
        # делаются в главном потоке. Все 3 зависания сессии 5 начинались
        # сразу после "checkpoint saved", когда rank0 в главном потоке
        # ходил в HF, а rank1 стоял в коллективе. Проверка теперь только
        # в фоновом загрузчике (upload_ckpt_to_hf); при перехвате лока
        # или переполнении он ставит _o27_stop_reason, и остановка
        # расходится всем рангам через sync_decisions на следующем шаге.
        # ---- О12: ОДИН коллектив согласует все решения ----
        need_ck, stop_agreed, stop_reason = sync_decisions(
            local_need_ck, local_stop, local_reason)
        need_ck = bool(need_ck or step_decided)
        # ВАЖНО: если стоп пришёл ОДНОМУ рангу (например SIGTERM),
        # то need_ck у другого ранга может быть False - тогда он не
        # дойдёт до break (break стоит внутри if need_ck). Поэтому
        # при stop_agreed чекпоинт сохраняем ВСЕГДА, иначе ранги
        # разойдутся: один выйдет, другой останется.
        if stop_agreed:
            need_ck = True
        if stop_reason == 3:
            limit_hit = "max-hours"
            stop_agreed = True
        elif stop_reason == 4:
            limit_hit = "max-session-hours"
            stop_agreed = True
        elif stop_reason == 1:
            stopped_by = stopped_by or "stop-file"
        elif stop_reason == 2:
            stop_agreed = True
        elif stop_reason == 5:
            # ---- О27: лок перехвачен или хранилище переполнено ----
            stop_agreed = True
            stopped_by = stopped_by or "o27-guard"
        if need_ck:
            # ---- О5: каждый ранк сохраняет СВОЙ чекпоинт (в свои
            # каталоги), иначе resume не восстановит оптимизатор ранка.
            # На диске один общий чекпоинт пишет только rank 0.
            rank_out = out_dir if DDP["rank"] == 0 else \
                (out_dir / f"rank{DDP['rank']}")
            rank_out.mkdir(parents=True, exist_ok=True)
            rank_ckpt = rank_out / "checkpoint.pt"
            # ---- О16: tokens_seen - ПРОИЗВОДНАЯ ОТ ШАГА ----
            # Никакого all_reduce: значение выводится из номера шага,
            # оно ОДИНАКОВО на всех рангах по построению.
            # Это устраняет и раздувание счётчика, и лишний
            # коллектив на каждом чекпоинте.
            tok_seen_global = int((step + 1) * TOKENS_PER_STEP)
            tok_seen = tok_seen_global
            save_checkpoint(rank_ckpt, model, opt, sched, step + 1,
                            {"positions": last_positions},
                            {"config": cfg_meta, "args": vars(a),
                             "tokens_seen": tok_seen_global,
                             # ---- О16: метка области счётчика ----
                             # "global_derived" = значение выведено из
                             # шага (step * tokens_per_step). Такой
                             # счётчик не может разойтись.
                             "tokens_scope": "global_derived",
                             "tokens_per_step": TOKENS_PER_STEP,
                             "mixture_probs": mix.probs,
                             "rank": DDP["rank"],
                             "world_size": DDP["world_size"]},
                            rng, scaler=scaler, model_obj=model,
                            keep=a.ckpt_keep, out_dir=rank_out)
            # ---- барьер: никто не идёт дальше, пока не сохранено ----
            barrier()
            # ---- О12: last_ckpt обновляется НА ВСЕХ РАНГАХ ----
            # (раньше только у rank0 -> rank1 «отставал» по времени)
            last_ckpt = time.time()
            if is_main():
                print(f"  checkpoint saved at step {step+1}", flush=True)
                # ---- выгрузка в приватный HF-репозиторий ----
                if a.hf_repo and (a.hf_upload_every_ckpt or stopped_by
                                  or STOP):
                    # ---- О10: progress.json рядом с чекпоинтом ----
                    # Чтобы следить за прогоном без лога Kaggle.
                    progress = {
                        "loss_avg_100": (round(loss_avg100, 5)
                                         if loss_avg100 is not None else None),
                        # ---- O14: loss_last - последний шаг ----
                        "loss_last": loss_last,
                        # ---- O14: loss_avg_100 теперь честно по ШАГАМ ----
                        # (раньше это было среднее по 100 записям лога,
                        #  то есть по 10 000 шагов)
                        "loss_avg_100_scope": "last_100_steps",
                        "val": last_val,
                        # ---- O14: статус валидации ----
                        # "ok" - все бакеты посчитаны;
                        # "missing" - часть бакетов недоступна;
                        # "empty" - не посчитан ни один бакет;
                        # "not_run_yet" - валидация ещё не выполнялась.
                        # Молчаливый пустой val ЗАПРЕЩЁН.
                        "val_status": val_status,
                        "val_missing": list(VAL_MISSING),
                        # ---- О15: статус выгрузки в HF ----
                        # Раньше ошибка 403 "Private storage limit reached"
                        # тонула в логе и в progress.json её не было
                        # видно. Теперь - явное поле.
                        "hf_upload_status": _hf_status(),
                        # ---- O14: общий val loss (среднее по бакетам) ----
                        "val_loss_all": last_val_all,
                        "lr": round(lr, 9),
                        "tok_per_s": round(last_tps, 1),
                        "mfu": round(last_mfu, 4),
                        "peak_mem_mb": round(last_peak_mb, 1),
                        "scale": (float(scaler.get_scale())
                                  if scaler is not None else None),
                        "elapsed_session_s": round(time.time() - t_start, 1),
                        "total_steps": total_steps,
                        "world_size": DDP["world_size"],
                        "accum": a.accum,
                        "batch_size": a.batch_size,
                        "seq": a.seq,
                        "tokens_per_step": TOKENS_PER_STEP,
                        # ---- О16: токены глобальные, выведены из шага ----
                        "tokens_scope": "global_derived",
                        # ---- О27: идентификация прогона ----
                        "run_id": _o27_run_id_box[0],
                        "parent_run_id": _o27_parent_run_id_box[0],
                        "run_lock_held": bool(_o27_lock_box[0]),
                    }
                    # ---- О13: ФОНОВАЯ выгрузка в HF ----
                    # Раньше заливка шла СИНХРОННО прямо здесь: rank0
                    # блокировался на ~1,8 ГБ, а rank1 уже шёл на
                    # следующий шаг и ЖДАЛ rank0 в all_reduce градиентов.
                    # Если заливка дольше таймаута NCCL - rank1 падал и
                    # ронял весь прогон. Теперь заливка идёт в фоновом
                    # потоке: rank0 сразу идёт дальше, rank1 не ждёт.
                    # ---- О27: перед загрузкой - лок и хранилище ----
                    # Лок перехвачен или хранилище переполнено:
                    # НЕ грузим, НЕ удаляем, останавливаемся ШТАТНО.
                    # О31 (Фил): проверка лока/хранилища - в фоне
                    # (см. upload_ckpt_to_hf), не в главном потоке.
                    if _o27_stop_reason[0] is None:
                        uploader.submit(rank_ckpt, step + 1, tok_seen,
                                        progress=progress)
            barrier()
            if stopped_by or STOP or stop_agreed:
                stopped_by = (stopped_by or limit_hit or
                              f"signal {_SIG['name']}")
                break

        # ---- О12: самопроверка рассинхрона рангов ----
        # Раз в N шагов собираем номер шага со всех рангов. Если ранги
        # разошлись - СТОП с понятной ошибкой (иначе прогон молча
        # считает мусор, как в боевом прогоне v11).
        if DDP["enabled"] and dist.is_initialized():
            if step % a.sync_check_every == 0:
                check_rank_sync(step)

        # О12: лимиты сессии обработаны ВЫШЕ (limit_hit -> stop_agreed),
        # решение о выходе принимается согласованно на всех рангах.
        # Локальных break по лимитам больше НЕТ - они разводили ранги
        # (один выходил, другой висел в barrier).

    # ---- О13: ДОЖДАТЬСЯ ФОНОВОЙ ЗАГРУЗКИ ПРИ ОСТАНОВКЕ ----
    # При остановке сессии последняя заливка ОБЯЗАНА завершиться,
    # иначе потеряем последний чекпоинт сессии (он остался бы
    # только на диске Kaggle, который исчезнет вместе с сессией).
    # Запас: 20 минут до лимита Kaggle (max_session_hours ставится
    # с запасом), ждём до 20 минут.
    if uploader is not None:
        print()
        print("=" * 70)
        print("ЗАВЕРШЕНИЕ ФОНОВОЙ ЗАГРУЗКИ В HF")
        print("=" * 70)
        st = uploader.status()
        print(f"  загрузок успешных: {st['uploads']}, "
              f"в очереди: {st['pending']}, идёт: {st['running']}")
        # ---- О14: запас 40 мин (загрузка 1,84 ГБ занимала
        # до 30,3 мин - при 20-минутном ожидании последний
        # чекпоинт сессии терялся бы) ----
        ok = uploader.finish(timeout=2400)
        print(f"  итог: {'все загрузки завершены' if ok else 'НЕ ВСЕ ЗАВЕРШЕНЫ'}")
        if st["uploads"]:
            print(f"  загруженные чекпоинты (шаг, секунды, МБ): "
                  f"{uploader.uploaded}")

    if is_main():
        logf.close()
    # ---- О9: отчёт профиля ----
    if a.profile and PROF["steps"]:
        _profile_report()
    print(f"\nDONE. last_step={step+1} tokens={tok_seen:,} "
          f"time={(time.time()-t_start)/60:.1f} min "
          f"stopped_by={stopped_by or 'steps'}", flush=True)

    # ---- финальное сохранение HF (только rank 0) ----
    barrier()
    if is_main():
        model.save_pretrained(str(out_dir / "hf"))
        print("HF saved:", out_dir / "hf", flush=True)
    barrier()

    # ---- О27: снять лок при штатном завершении ----
    o27_release(_o27_lock_box[0])

    if a.export_gguf:
        from o4_export_gguf import export_model
        export_model(model, out_dir)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    finally:
        # О5: корректно гасим процесс-группу - иначе torchrun ждёт
        # вечно на выходе, а остальные ранки висят.
        if DDP["enabled"] and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
    raise SystemExit(rc)
