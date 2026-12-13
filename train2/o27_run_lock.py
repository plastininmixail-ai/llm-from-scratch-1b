"""
О27: ЗАЩИТА ПРОГОНА ОТ ДВОЙНОГО ЗАПУСКА.

ЗАЧЕМ (05.12.2025, инцидент #22 + #23):
  два прогона Kaggle шли ОДНОВРЕМЕННО в один HF-репозиторий
  чекпоинтов (osa-pilot-ckpt2). Один застрял в очереди, другой
  перезапустился - и оба писали в один репозиторий. Результат:
  - вся квота GPU сожжена (двойной расход, ~23 GPU-часа);
  - хранилище HF раздуто (лишние чекпоинты от обоих прогонов);
  - "keep_n последних по шагу" чистил файлы, которые загружал ДРУГОЙ
    прогон - то есть удалял чужое.

  Требование: сделать это НЕВОЗМОЖНЫМ, а не "маловероятным".

ЧТО ЗДЕСЬ:
  1. run_id - идентификатор прогона (uuid4 + kernel run type + UTC).
     Пишется в каждый чекпоинт, в progress.json и в лог первой строкой.
     При resume сохраняется parent_run_id (из чекпоинта, от которого
     продолжили).
  2. run_lock.json в репозитории чекпоинтов - "замок" на прогон.
     Правила:
       а) лок есть и чужой run_id с heartbeat моложе STALE_MIN ->
          ГРОМКО упасть ДО обучения, ничего не писать в репо;
       б) иначе записать свой лок, подождать LOCK_WAIT_S, перечитать;
          если там не наш run_id -> падение (гонка двух стартов);
       в) лок старше STALE_MIN - считается брошенным, забираем, но
          громко пишем в лог.
     Heartbeat обновляется в фоновом потоке каждые HB_EVERY_S.
     Перед КАЖДОЙ загрузкой чекпоинта и перед squash/удалением лок
     перечитывается: если run_id не наш - НЕ загружать, НЕ удалять,
     остановить обучение штатно.
     При штатном завершении лок снимается.
  3. Сторож хранилища HF: перед каждой загрузкой узнаём usedStorage
     репозитория. > WARN_GB -> громкое предупреждение в лог и
     progress.json; > STOP_GB -> загрузки прекращаются, обучение
     останавливается штатно с локальным чекпоинтом.

Пороги настраиваются env-переменными (нужно для тестов):
  OSA_LOCK_STALE_MIN   - возраст брошенного лока, минут (30)
  OSA_LOCK_WAIT_S      - ожидание при захвате лока, секунд (60)
  OSA_LOCK_HB_EVERY_S  - период heartbeat, секунд (600)
  OSA_HF_WARN_GB       - порог предупреждения, ГБ (80)
  OSA_HF_STOP_GB       - порог остановки, ГБ (92)

Модуль самодостаточный: не импортирует train_pilot (иначе получится
циклическая зависимость), использует только huggingface_hub + urllib.
"""
import json
import os
import socket
import threading
import time
import uuid
from datetime import datetime, timezone

# ---------------------------------------------------------------- пороги
STALE_MIN = float(os.environ.get("OSA_LOCK_STALE_MIN", "30"))
LOCK_WAIT_S = float(os.environ.get("OSA_LOCK_WAIT_S", "60"))
HB_EVERY_S = float(os.environ.get("OSA_LOCK_HB_EVERY_S", "600"))
WARN_GB = float(os.environ.get("OSA_HF_WARN_GB", "80"))
STOP_GB = float(os.environ.get("OSA_HF_STOP_GB", "92"))

LOCK_FILE = "run_lock.json"
GB = 1024 ** 3


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_ts(s):
    """ISO-8601 UTC -> datetime с timezone. None при ошибке."""
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except Exception:
        return None


# ============================================================ 1. run_id
def make_run_id(kernel_info=None):
    """
    Идентификатор прогона.

    Формат: <8 hex uuid4>-<kernel_run_type>-<YYYYMMDD-HHMMSS>

    kernel_run_type берётся из окружения Kaggle
    (KAGGLE_KERNEL_RUN_TYPE / KAGGLE_KERNEL_RUN_VERSION), если есть.
    Вне Kaggle остаётся пустым - идентификатор всё равно уникален.
    """
    short = uuid.uuid4().hex[:8]
    ktype = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip()
    kver = os.environ.get("KAGGLE_KERNEL_RUN_VERSION", "").strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    parts = [short]
    if ktype:
        parts.append(f"{ktype}-{kver}" if kver else ktype)
    parts.append(stamp)
    return "-".join(parts)


def host_name():
    try:
        return socket.gethostname()
    except Exception:
        return "unknown"


# ================================================== 2. run_lock.json
def _is_rate_limit(e):
    """429 - лимит частоты коммитов на HF (128/час на аккаунт)."""
    msg = str(e).lower()
    return "429" in msg or "too many requests" in msg


def _hf_retry(fn, tries=4, delay=20.0, label=""):
    """
    Выполнить операцию HF с повтором при 429.

    ЗАЧЕМ: HF ограничивает создание коммитов - 128 в час на аккаунт.
    Боевой прогон: захват лока (1) + heartbeat каждые 10 мин (~66 за
    сессию 11 ч) + загрузки чекпоинтов (~44) + снятие лока (1) = ~112
    коммитов за сессию, это впритык к лимиту. Любой посторонний коммит
    (ручная выгрузка, другая сессия) может выбить загрузку из лимита.

    Поэтому: при 429 ждём и повторяем. Ошибки сети НЕ роняют прогон -
    логируются.
    """
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            last = e
            if not _is_rate_limit(e):
                raise
            wait = delay * (i + 1)
            print(f"О27: HF rate limit (429), повтор через {wait:.0f} с "
                  f"[{label}]", flush=True)
            time.sleep(wait)
    raise last


class RunLockError(RuntimeError):
    """Лок занят другим прогоном - обучение обязано упасть."""


class StorageGuardError(RuntimeError):
    """Хранилище HF переполнено - загрузки прекращаются."""


class RunLock:
    """
    Замок на репозиторий чекпоинтов.

    Использование:
        lock = RunLock(repo_id="owner/name", run_id=..., enabled=True)
        lock.acquire()          # может бросить RunLockError
        lock.start_heartbeat()  # фоновый поток
        ...
        lock.check_before_upload()   # бросит, если лок чужой
        lock.release()          # снять лок
    """

    def __init__(self, repo_id, run_id, enabled=True, api=None,
                 token=None, repo_type="model"):
        self.repo_id = repo_id
        self.run_id = run_id
        self.enabled = bool(enabled and repo_id)
        self.repo_type = repo_type
        self._api = api
        self._token = token
        self._hb_thread = None
        self._hb_stop = threading.Event()
        self._lock = threading.Lock()
        self.acquired = False
        self.heartbeats = 0
        self.last_error = None
        self.stolen_from = None      # run_id, чей лок мы забрали
        self.storage_bytes = None    # последний замер usedStorage
        self.storage_warned = False
        self.storage_stopped = False
        self._last_hb = None
        self._last_upload = None
        # ---- МЬЮТЕК ЗАПИСИ В РЕПОЗИТОРИЙ ----
        # КРИТИЧНО: HF upload_folder и загрузка чекпоинта, и запись
        # лока делают git-операции в ОДНОМ репозитории. Если они
        # идут одновременно, вторая ждёт .git-lock первой - НАВСЕГДА
        # (это и было причиной зависания воркера загрузки: heartbeat
        # писал лок в момент, когда грузился чекпоинт).
        # Один мьютекс на все записи в репозиторий - зависания нет.
        self._repo_mutex = threading.RLock()

    # -------------------------------------------------- низкий уровень
    def _get_api(self):
        if self._api is None:
            from huggingface_hub import HfApi
            self._api = HfApi(token=self._token)
        return self._api

    def _read_lock(self):
        """Прочитать run_lock.json. None - файла нет."""
        try:
            api = self._get_api()
            path = api.hf_hub_download(
                repo_id=self.repo_id, filename=LOCK_FILE,
                repo_type=self.repo_type, token=self._token)
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            # файла нет - это нормальный случай (первый запуск)
            if isinstance(e, FileNotFoundError):
                return None
            msg = str(e).lower()
            if "404" in msg or "not found" in msg or "entry not found" in msg:
                return None
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            return None

    def _write_lock(self, data):
        import tempfile
        from pathlib import Path
        tmp = Path(tempfile.mkdtemp(prefix="osa_lock_"))
        try:
            (tmp / LOCK_FILE).write_text(
                json.dumps(data, indent=1, ensure_ascii=False),
                encoding="utf-8")

            def _up():
                api = self._get_api()
                # ---- МЬЮТЕК: одна запись в репозиторий за раз ----
                # Иначе запись лока и загрузка чекпоинта конфликтуют
                # за .git-lock HF и второй ждёт бесконечно.
                with self._repo_mutex:
                    api.upload_folder(
                        folder_path=str(tmp), repo_id=self.repo_id,
                        repo_type=self.repo_type, token=self._token,
                        allow_patterns=[LOCK_FILE],
                        commit_message=f"О27: run lock {data.get('run_id')}")
            _hf_retry(_up, label="write lock")
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def repo_write_lock(self):
        """
        Контекст-менеджер для записи в репозиторий чекпоинтов.

        ВСЕ записи в репозиторий (лок, чекпоинт, удаление) идут под
        этим мьютексом: HF не допускает двух одновременных git-операций
        в одном репозитории - вторая зависает на .git-lock.
        """
        return self._repo_mutex

    def _delete_lock(self):
        """
        Снять лок: удалить файл из репозитория.

        ВНИМАНИЕ: api.delete_file() в huggingface_hub 2.5.0 даёт
        RepositoryNotFoundError 404 на приватных model-репозиториях.
        Рабочий способ - create_commit с CommitOperationDelete.
        """
        try:
            api = self._get_api()
            from huggingface_hub import CommitOperationDelete
            op = CommitOperationDelete(path_in_repo=LOCK_FILE)

            def _del():
                api.create_commit(self.repo_id, operations=[op],
                                  repo_type=self.repo_type,
                                  token=self._token,
                                  commit_message=f"О27: снять лок "
                                                 f"{self.run_id}")
            _hf_retry(_del, label="delete lock")
            return True
        except Exception as e:
            msg = str(e).lower()
            if "404" in msg or "not found" in msg:
                return True          # уже нет - тоже ок
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            return False

    # --------------------------------------------------- захват лока
    def acquire(self, wait_s=None):
        """
        Захватить лок. Бросает RunLockError, если лок занят живым прогоном.

        ШАГ а): читаем лок. Если чужой run_id и heartbeat свежий -
                ГРОМКО падаем (до обучения, до любой записи в репо).
        ШАГ б): пишем свой лок, ждём LOCK_WAIT_S, перечитываем. Если там
                не наш run_id - падаем (гонка двух стартов).
        ШАГ в): лок старше STALE_MIN - брошенный, забираем с громкой
                строкой в лог.
        """
        if not self.enabled:
            return True
        wait_s = LOCK_WAIT_S if wait_s is None else wait_s
        now = datetime.now(timezone.utc)

        cur = self._read_lock()
        if cur:
            other = cur.get("run_id")
            hb = _parse_ts(cur.get("heartbeat_at"))
            age_min = ((now - hb).total_seconds() / 60.0) if hb else None
            if other and other != self.run_id and (
                    age_min is None or age_min < STALE_MIN):
                age_txt = (f"{age_min:.1f} min ago" if age_min is not None
                           else "unknown")
                raise RunLockError(
                    f"RUN LOCK HELD by {other}, heartbeat {age_txt}. "
                    f"This run is {self.run_id}. Refusing to start - "
                    f"another run is already writing to {self.repo_id}.")

        if cur:
            age_txt = (f"{(now - _parse_ts(cur.get('heartbeat_at'))).total_seconds()/60:.1f} min"
                       if _parse_ts(cur.get("heartbeat_at")) else "unknown")
            print(f"*** STALE RUN LOCK: беру брошенный лок (run_id="
                  f"{cur.get('run_id')}, heartbeat {age_txt} назад, "
                  f"порог {STALE_MIN:.0f} мин)", flush=True)
            self.stolen_from = cur.get("run_id")

        data = {
            "run_id": self.run_id,
            "started_at": _utc_now(),
            "heartbeat_at": _utc_now(),
            "step": 0,
            "host": host_name(),
            "parent_run_id": cur.get("parent_run_id") if cur else None,
            "kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", ""),
            "kernel_run_version": os.environ.get(
                "KAGGLE_KERNEL_RUN_VERSION", ""),
        }
        self._write_lock(data)
        # ---- ЭКОНОМИЯ RATE LIMIT: только что записали лок ----
        # Запись лока = коммит. Если сразу после этого разрешить
        # heartbeat'у писать лок ещё раз, получим два коммита
        # "О27: run lock" подряд (видно в истории репозитория).
        # Поэтому считаем, что лок только что обновлён.
        self._last_hb = time.time()
        self._last_upload = self._last_hb
        print(f"О27 RUN LOCK: acquired {self.repo_id} run_id={self.run_id}",
              flush=True)

        # ---- шаг б): ждём и перечитываем (защита от гонки стартов) ----
        if wait_s > 0:
            time.sleep(wait_s)
            again = self._read_lock()
            if again and again.get("run_id") != self.run_id:
                raise RunLockError(
                    f"RUN LOCK RACE LOST: after {wait_s:.0f}s the lock in "
                    f"{self.repo_id} is held by {again.get('run_id')}, "
                    f"not by {self.run_id}. Refusing to start.")

        self.acquired = True
        return True

    # ------------------------------------------------------- heartbeat
    def lock_payload(self, step=0):
        """Текущее содержимое run_lock.json (для вложения в загрузку)."""
        return {
            "run_id": self.run_id,
            "started_at": self._started_at or _utc_now(),
            "heartbeat_at": _utc_now(),
            "step": int(step),
            "host": host_name(),
        }

    def _heartbeat_once(self, step=0):
        """
        Обновить heartbeat.

        ВАЖНО ПРО RATE LIMIT: каждая запись в репозиторий - это
        коммит, а HF даёт 128 коммитов в час на аккаунт. Боевой
        прогон: захват лока (1) + heartbeat + загрузки чекпоинтов
        (каждые ~15 мин = ~44 за сессию) + снятие лока (1).

        Поэтому heartbeat по умолчанию 10 мин (как в ТЗ), но с
        защитой от дублирования: если с прошлого heartbeat прошло
        меньше порога, heartbeat НЕ пишется. Это не даёт съесть
        лимит, когда шаги идут чаще.

        Если лимит всё равно исчерпан - запись не проходит, прогон
        продолжается (ошибка только логируется).
        """
        now = time.time()
        with self._lock:
            # ---- ЭКОНОМИЯ RATE LIMIT ----
            # Если только что была загрузка чекпоинта (она несёт
            # СВЕЖИЙ run_lock.json в том же коммите) - heartbeat не
            # нужен, отдельный коммит был бы впустую.
            if (self._last_upload is not None
                    and (now - self._last_upload) < HB_EVERY_S):
                return False
            if (self._last_hb is not None
                    and (now - self._last_hb) < HB_EVERY_S * 0.5):
                return False
            self._last_hb = now
        data = self.lock_payload(step)
        try:
            self._write_lock(data)
            self.heartbeats += 1
        except Exception as e:
            # сетевые ошибки НЕ валят прогон - только логируются
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            print(f"О27: heartbeat не удался (прогон продолжается): "
                  f"{self.last_error}", flush=True)
        return True

    _started_at = None

    def start_heartbeat(self, step_getter=None):
        """Фоновый поток: обновляет heartbeat каждые HB_EVERY_S."""
        if not self.enabled or self._hb_thread is not None:
            return
        self._started_at = _utc_now()

        def _worker():
            while not self._hb_stop.wait(HB_EVERY_S):
                step = 0
                if step_getter is not None:
                    try:
                        step = int(step_getter())
                    except Exception:
                        step = 0
                self._heartbeat_once(step)

        self._hb_thread = threading.Thread(target=_worker, daemon=True,
                                           name="osa-lock-heartbeat")
        self._hb_thread.start()
        print(f"О27: heartbeat запущен (каждые {HB_EVERY_S:.0f} с)", flush=True)

    def stop_heartbeat(self):
        self._hb_stop.set()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=10)
            self._hb_thread = None

    # --------------------------------------- проверка перед действием
    def check_before_upload(self, step=0):
        """
        Вызывается ПЕРЕД каждой загрузкой чекпоинта и перед удалением.

        Если лок в репозитории принадлежит НЕ нашему прогону - лок
        ПЕРЕХВАЧЕН: громко падаем. Загрузка и удаление не выполняются.
        """
        if not self.enabled:
            return True
        cur = self._read_lock()
        if not cur:
            # лока нет (например, кто-то удалил) - наш прогон остаётся
            # единственным писателем, но фиксируем это в логе
            print("О27: лок отсутствует перед загрузкой (продолжаю как "
                  "единственный писатель)", flush=True)
            return True
        other = cur.get("run_id")
        if other != self.run_id:
            raise RunLockError(
                f"RUN LOCK HIJACKED: lock in {self.repo_id} is now held by "
                f"{other}, but this run is {self.run_id}. NOT uploading, "
                f"NOT deleting. Stopping cleanly.")
        # ---- О27: НЕ пишем heartbeat отдельным коммитом ----
        # Лок только что ехал В СОМ ЖЕ коммите, что и чекпоинт
        # (см. upload_ckpt_to_hf). Отдельный коммит здесь съедал бы
        # rate limit HF (128/час) без всякой пользы.
        # Если же загрузки долго не было - обновляем heartbeat, но
        # не чаще, чем раз в HB_EVERY_S.
        now = time.time()
        if (self._last_upload is None
                or (now - self._last_upload) >= HB_EVERY_S):
            self._heartbeat_once(step)
        return True

    # ------------------------------------------------ снятие лока
    def release(self):
        """Снять лок (штатное завершение прогона)."""
        self.stop_heartbeat()
        if not self.enabled:
            return True
        cur = self._read_lock()
        if cur and cur.get("run_id") != self.run_id:
            print(f"О27: лок принадлежит {cur.get('run_id')}, не нам - "
                  f"НЕ снимаю", flush=True)
            return False
        ok = self._delete_lock()
        print(f"О27 RUN LOCK: released {self.repo_id} "
              f"(run_id={self.run_id})", flush=True)
        self.acquired = False
        return ok

    # ------------------------------------------ 3. сторож хранилища
    def repo_used_storage(self):
        """
        usedStorage репозитория в байтах.

        Основной путь - поле usedStorage в API /api/models/<id>.
        Если поля нет - считаем сумму размеров файлов (siblings.size)
        и помечаем это как НИЖНЮЮ ОЦЕНКУ (не учитывает историю).
        """
        import json as _json
        import urllib.request
        try:
            api = self._get_api()
            url = (f"https://huggingface.co/api/models/{self.repo_id}"
                   f"?blobs=true")
            req = urllib.request.Request(
                url, headers={"Authorization": f"Bearer {self._token}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = _json.loads(r.read().decode("utf-8"))
            used = data.get("usedStorage")
            if used is not None:
                return int(used), False
            total = 0
            for s in (data.get("siblings") or []):
                if s.get("size") is not None:
                    total += int(s["size"])
            return total, True
        except Exception as e:
            self.last_error = f"{type(e).__name__}: {str(e)[:200]}"
            return None, True

    def check_storage(self, step=0):
        """
        Проверить заполненность хранилища.

        Возвращает (ok, bytes, lower_bound, message).
        ok=False -> загрузки надо прекращать (StorageGuardError).
        """
        if not self.enabled:
            return True, None, False, ""
        used, lower = self.repo_used_storage()
        self.storage_bytes = used
        if used is None:
            print("О27: usedStorage недоступен - проверка хранилища "
                  "пропущена", flush=True)
            return True, None, lower, ""
        gb = used / GB
        if gb > STOP_GB:
            self.storage_stopped = True
            msg = (f"HF STORAGE GUARD: {self.repo_id} uses {gb:.1f} GB "
                   f"(> {STOP_GB:.0f} GB limit). Uploads stopped, training "
                   f"will stop cleanly with a local checkpoint.")
            print(msg, flush=True)
            return False, used, lower, msg
        if gb > WARN_GB:
            self.storage_warned = True
            msg = (f"О27 HF STORAGE WARNING: {self.repo_id} uses {gb:.1f} GB "
                   f"(> {WARN_GB:.0f} GB warning threshold).")
            print(msg, flush=True)
            return True, used, lower, msg
        return True, used, lower, ""
