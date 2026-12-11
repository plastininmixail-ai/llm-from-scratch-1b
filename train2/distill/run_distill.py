"""
О29: основной генератор дистилляции (пилот).

Требования ТЗ:
  * окно работы задаётся параметром (сегодня до 20:00 местного);
  * бот главнее: перед стартом и во время работы проверяем `ollama ps`;
    если Ollama держит модель — пауза, а не борьба за память;
  * свободная RAM < 4 ГБ -> пауза;
  * остановка только штатно: stop-файл и ожидание;
  * возобновляемость: jsonl с дозаписью + курсор seed; после отключения
    света продолжает с места;
  * сохраняем: question, solution (без thinking), final, gold, ok,
    teacher_tokens, our_tokens, seed, model_sha, llama_build,
    sampling-параметры;
  * ничего не удалять, загрузок на HF нет.

Запуск:
    python run_distill.py --n 1000 --seed 1000 --until 20:00
    python run_distill.py --n 1000 --seed 1000 --until 20:00 --resume
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import code_gold  # noqa: E402
import gen_tasks  # noqa: E402
import llm_client  # noqa: E402
import mem_probe  # noqa: E402
from filters import Filters, strip_thinking  # noqa: E402

ROOT = HERE.parents[1]
MODEL_DIR = Path(r"C:/Users/mixai/Desktop/osa_materials/models/qwen4-35b-a3b")
MODEL_NAME = "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
LLAMA_BUILD = "b13132-vulkan"
LLAMA_EXE = (r"C:/Users/mixai/Desktop/osa_materials/llama.cpp/"
             r"b13132-vulkan/llama-server.exe")

# --- параметры sampling (фиксированы, пишутся в каждую запись) ---
SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 40,
            "repeat_penalty": 1.0, "max_tokens": 320}
CHAT_KWARGS = {"chat_template_kwargs": {"enable_thinking": False}}

MIN_FREE_RAM_GB = 4.0
STOP_FILE = HERE / "STOP"
PAUSE_CHECK_SEC = 20

PROMPT_RU = (
    "Реши задачу. Дай краткое рассуждение (не больше 3 строк), затем "
    "последней строкой напиши ровно «Ответ: <значение>». Пиши только "
    "по-русски, без markdown.\n\nЗадача: {q}"
)
PROMPT_EN = (
    "Solve the task. Give a brief reasoning (no more than 3 lines), then "
    "on the last line write exactly \"Answer: <value>\". Write only in "
    "English, no markdown.\n\nTask: {q}"
)


def log(msg, fp=None):
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if fp:
        fp.write(line + "\n")
        fp.flush()


def model_sha():
    """
    sha256 первого шарда. Файл 32.9 ГБ — считаем потоком, один раз,
    и кэшируем в файл (повторный запуск не пересчитывает).
    """
    cache = HERE / "model_sha256.txt"
    p = MODEL_DIR / MODEL_NAME
    if cache.exists():
        cached = cache.read_text(encoding="utf-8").split()
        if len(cached) == 2 and cached[1] == str(p.stat().st_size):
            return cached[0]
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    sha = h.hexdigest()
    cache.write_text(f"{sha} {p.stat().st_size}\n", encoding="utf-8")
    return sha


def llama_build_sha():
    try:
        return hashlib.sha256(Path(LLAMA_EXE).read_bytes()).hexdigest()[:16]
    except Exception:
        return ""


def parse_until(s):
    """'20:00' -> datetime сегодня (или завтра, если уже прошло)."""
    hh, mm = (int(x) for x in s.split(":"))
    now = dt.datetime.now()
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if t <= now:
        t += dt.timedelta(days=1)
    return t


class Pause(Exception):
    """Пауза: бот загрузил модель или мало RAM. Ждём, не боремся."""


class Stop(Exception):
    """Штатная остановка: stop-файл или конец окна."""


def should_pause(fp=None):
    """
    True, если надо встать на паузу.

    Проверяем ДО КАЖДОЙ задачи: бот главнее.

    О ПАМЯТИ. Модель грузится через mmap: её страницы (32,9 ГБ файла)
    постепенно заполняют RAM, и GlobalMemoryStatusEx показывает
    «свободно 3,9 ГБ» при llama RSS 20,2 ГБ — хотя реально выделить
    ещё можно 13,3 ГБ (commit 22,2 / 35,5). На таком ложном срабатывании
    пилот встал на 81-й задаче.

    Поэтому условие паузы — COMMIT (сколько реально можно выделить
    без свопа), а не «физически свободно». Порог тот же, 4 ГБ.
    """
    if STOP_FILE.exists():
        raise Stop("stop-файл")
    o = mem_probe.ollama_loaded()
    if o.get("loaded"):
        log("ПАУЗА: Ollama держит модель — "
            f"{' | '.join(o.get('lines', []))[:120]}", fp)
        return True

    free = mem_probe.commit_free_gb()
    if free is None:
        # GetPerformanceInfo недоступен — откат на старую метрику
        r = mem_probe.ram()
        free = r["avail_gb"]
        metric = "физически свободно"
    else:
        metric = "commit свободно"
    if free < MIN_FREE_RAM_GB:
        log(f"ПАУЗА: {metric} {free:.1f} ГБ < {MIN_FREE_RAM_GB}", fp)
        return True
    return False


def wait_pause(until, fp=None):
    """Ждать, пока условия паузы не снимутся (или конец окна/stop)."""
    while True:
        if STOP_FILE.exists():
            raise Stop("stop-файл во время паузы")
        if dt.datetime.now() >= until:
            raise Stop("окно работы закрыто во время паузы")
        time.sleep(PAUSE_CHECK_SEC)
        if not should_pause(fp):
            log("ПАУЗА снята, продолжаю", fp)
            return


def load_cursor(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_cursor(path, cur):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(path)


def done_ids(out_path, long_path=None):
    """id уже обработанных задач — для возобновления (оба файла)."""
    done = set()
    for p in (out_path, long_path):
        if p is None or not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            if "id" in o:
                done.add(o["id"])
    return done


def seen_questions(out_path, long_path=None):
    """
    Нормализованные вопросы из прошлых запусков.

    Без этого после возобновления фильтр дедупа забывал бы всё,
    что уже принято, и в набор могли попасть дубли.
    """
    from filters import norm_q
    seen = set()
    for p in (out_path, long_path):
        if p is None or not p.exists():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            q = o.get("question")
            if isinstance(q, str):
                seen.add(norm_q(q))
    return seen


class MemMonitor:
    """
    Замер RAM/VRAM раз в минуту + пики.

    Пишет в лог строку раз в MEM_LOG_SEC, а пики обновляет
    постоянно (дёшево: RAM — Win32 API, VRAM — typeperf раз в минуту).
    """

    MEM_LOG_SEC = 60

    def __init__(self, fp):
        self.fp = fp
        self.peak_ram_used = 0.0
        self.peak_llama = 0.0
        self.peak_vram = 0.0
        self.last_log = 0.0
        self.vram_ok = False

    def tick(self, force=False):
        r = mem_probe.ram()
        used = r["total_gb"] - r["avail_gb"]
        self.peak_ram_used = max(self.peak_ram_used, used)
        lm = mem_probe.proc_mem()
        if lm:
            self.peak_llama = max(self.peak_llama, lm[0]["rss_gb"])

        now = time.time()
        if not force and now - self.last_log < self.MEM_LOG_SEC:
            return
        self.last_log = now

        v = mem_probe.vram_usage()
        if v.get("available"):
            self.vram_ok = True
            self.peak_vram = max(self.peak_vram, v["dedicated_max_gb"])
            vtxt = (f"VRAM выделено {v['dedicated_max_gb']:.2f} ГБ "
                    f"(сумма {v['dedicated_sum_gb']:.2f}, "
                    f"инстансов {v['instances']})")
        else:
            vtxt = f"VRAM: {v.get('note', 'недоступно')}"

        cf = mem_probe.commit_free_gb()
        ctxt = (f"commit свободно {cf:.1f} ГБ" if cf is not None
                else "commit: н/д")

        o = mem_probe.ollama_loaded()
        log(f"ПАМЯТЬ: RAM занято {used:.1f}/{r['total_gb']:.1f} ГБ "
            f"(свободно {r['avail_gb']:.1f}), {ctxt}, "
            f"llama {self.peak_llama:.1f} ГБ пик; {vtxt}; "
            f"Ollama: {'ЗАГРУЖЕНА' if o.get('loaded') else 'пусто'}", self.fp)

    def summary(self):
        return {"peak_ram_used_gb": round(self.peak_ram_used, 2),
                "peak_llama_rss_gb": round(self.peak_llama, 2),
                "peak_vram_gb": round(self.peak_vram, 2),
                "vram_measured": self.vram_ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--until", default="20:00")
    ap.add_argument("--out", default=str(HERE / "pilot.jsonl"))
    ap.add_argument("--long-out", default=str(HERE / "pilot_long.jsonl"))
    ap.add_argument("--log", default=str(HERE / "pilot_log.txt"))
    ap.add_argument("--max-tasks", type=int, default=0,
                    help="ограничить число задач за этот запуск (0 = все)")
    ap.add_argument("--stop-server", action="store_true",
                    help="погасить llama-server после окончания работы "
                         "(штатно, CTRL_BREAK — без force-kill)")
    a = ap.parse_args()

    until = parse_until(a.until)
    out_path = Path(a.out)
    long_path = Path(a.long_out)
    log_path = Path(a.log)
    cursor_path = out_path.with_suffix(".cursor.json")

    fp = open(log_path, "a", encoding="utf-8")
    log(f"=== старт: n={a.n} seed={a.seed} until={until:%d.%m %H:%M} ===", fp)

    # --- бот главнее: проверка ДО старта ---
    if should_pause(fp):
        wait_pause(until, fp)

    if llm_client.health() != 200:
        log(f"!!! llama-server не отвечает: {llm_client.health()}", fp)
        return 2

    sha = model_sha()
    build_sha = llama_build_sha()
    log(f"model_sha={sha[:16]}… llama_build={LLAMA_BUILD} "
        f"({build_sha})", fp)

    # --- задачи ---
    n_generated = a.n
    tasks = gen_tasks.make_batch(a.seed, a.n)
    tasks, errs = code_gold.fill_code_gold(tasks)
    if errs:
        log(f"!!! песочница: {errs} задач без gold — пропущены", fp)
    tasks = [t for t in tasks if t.get("gold")]

    filt = Filters()
    done = done_ids(out_path, long_path)
    # восстановить дедуп по прошлым запускам
    prev_seen = seen_questions(out_path, long_path)
    filt.seen |= prev_seen

    # --- ОТСЕЧЬ ДО УЧИТЕЛЯ всё, что заведомо не пройдёт фильтр ---
    # Экономит токены и время: вопрос, совпавший с замороженным test
    # или eval, учителю не отправляем. Засчитываем в отбраковку.
    from filters import norm_q
    n_leak = n_dup = 0
    clean = []
    for t in tasks:
        k = norm_q(t["question"])
        if k in filt.test_keys:
            n_leak += 1
            continue
        if k in filt.eval_keys:
            n_leak += 1
            continue
        if k in filt.seen:
            n_dup += 1
            continue
        clean.append(t)
    log(f"отсечено до учителя: утечка test/eval {n_leak}, дубль {n_dup}",
        fp)
    tasks = clean

    log(f"задач: {len(tasks)}, уже сделано: {len(done)}, "
        f"вопросов в дедупе: {len(prev_seen)}, "
        f"test-ключей: {len(filt.test_keys)}, eval-ключей: {len(filt.eval_keys)}",
        fp)

    cur = load_cursor(cursor_path)
    stats = cur.get("stats", {"done": 0, "ok": 0, "rejected": 0,
                              "pauses": 0, "long": 0})
    mon = MemMonitor(fp)
    mon.peak_ram_used = cur.get("peak_ram_gb", 0.0)
    mon.peak_llama = cur.get("peak_llama_gb", 0.0)
    mon.peak_vram = cur.get("peak_vram_gb", 0.0)
    t_start = time.time()
    n_this_run = 0
    finish_reason = "не завершился (исключение вне try)"

    out_fp = open(out_path, "a", encoding="utf-8")
    long_fp = open(long_path, "a", encoding="utf-8")

    # стартовый замер — сразу в лог
    mon.tick(force=True)

    try:
        for i, t in enumerate(tasks):
            if t["id"] in done:
                continue
            if a.max_tasks and n_this_run >= a.max_tasks:
                log(f"лимит --max-tasks {a.max_tasks} достигнут", fp)
                break
            if dt.datetime.now() >= until:
                raise Stop("окно работы закрыто")

            # --- пауза перед каждой задачей ---
            if should_pause(fp):
                stats["pauses"] += 1
                save_cursor(cursor_path, {"stats": stats, "cursor": i,
                                          "seed": a.seed, **mon.summary()})
                wait_pause(until, fp)

            # --- память: раз в минуту в лог ---
            mon.tick()

            tpl = PROMPT_RU if t["lang"] == "ru" else PROMPT_EN
            payload = {"model": "local",
                       "messages": [{"role": "user",
                                     "content": tpl.format(q=t["question"])}],
                       "stream": False, **SAMPLING, **CHAT_KWARGS}
            t0 = time.time()
            try:
                r = llm_client.post("/v1/chat/completions", payload)
            except Exception as e:
                log(f"!!! запрос упал ({t['id']}): {type(e).__name__}: {e}",
                    fp)
                continue
            el = time.time() - t0

            raw = r["choices"][0]["message"]["content"]
            u = r.get("usage", {})
            j = filt.judge(t, raw)

            rec = {
                "id": t["id"], "family": t["family"], "lang": t["lang"],
                "difficulty": t["difficulty"], "seed": t["seed"],
                "question": t["question"],
                "solution": j["solution"],
                "final": j["final"], "gold": t["gold"],
                "checker": t["checker"],
                "ok": j["ok"], "reject": j["reject"],
                "keep_long": j["keep_long"],
                "teacher_tokens": u.get("completion_tokens"),
                "prompt_tokens": u.get("prompt_tokens"),
                "our_tokens": j["our_tokens"],
                "elapsed": round(el, 2),
                "model_sha": sha,
                "llama_build": LLAMA_BUILD,
                "llama_build_sha": build_sha,
                "sampling": SAMPLING,
                "chat_kwargs": CHAT_KWARGS,
                "ts": dt.datetime.now().isoformat(timespec="seconds"),
            }

            # --- дозапись (append) ---
            target = long_fp if j["keep_long"] else out_fp
            target.write(json.dumps(rec, ensure_ascii=False) + "\n")
            target.flush()
            os.fsync(target.fileno())

            stats["done"] += 1
            n_this_run += 1
            if j["ok"]:
                stats["ok"] += 1
            else:
                stats["rejected"] += 1
            if j["keep_long"]:
                stats["long"] += 1

            # --- пик памяти ---
            mon.tick()

            # --- курсор после каждой задачи ---
            save_cursor(cursor_path, {
                "stats": stats, "cursor": i, "seed": a.seed,
                **mon.summary(),
                "last_id": t["id"],
                "updated": dt.datetime.now().isoformat(timespec="seconds"),
            })

            if n_this_run % 25 == 0:
                el_tot = time.time() - t_start
                # СЧЁТЧИК СКОРОСТИ: делим число задач ЭТОГО запуска на
                # время ЭТОГО запуска. Раньше делился накопленный
                # stats["done"] (в т.ч. с прошлых запусков) на время
                # текущего — отсюда завышение в разы после возобновления.
                rate = n_this_run / (el_tot / 3600) if el_tot else 0
                log(f"{stats['done']}/{len(tasks)} ok={stats['ok']} "
                    f"rej={stats['rejected']} long={stats['long']} "
                    f"пауз={stats['pauses']} "
                    f"(за этот запуск {n_this_run}, ~{rate:.0f} задач/ч)", fp)

    except Stop as e:
        log(f"ШТАТНАЯ ОСТАНОВКА: {e}", fp)
        finish_reason = f"stop: {e}"
    except KeyboardInterrupt:
        log("прервано пользователем (Ctrl+C)", fp)
        finish_reason = "прервано пользователем (Ctrl+C)"
    else:
        finish_reason = "список задач обработан полностью"
    finally:
        out_fp.close()
        long_fp.close()
        mon.tick(force=True)
        el_tot = time.time() - t_start
        # --- ЯВНАЯ ПРИЧИНА ЗАВЕРШЕНИЯ (требование Фила) ---
        log(f"=== ПРИЧИНА ЗАВЕРШЕНИЯ ===", fp)
        log(f"    {finish_reason}", fp)
        log(f"    задач сгенерировано: {n_generated}", fp)
        log(f"    отсечено до учителя: утечка test/eval {n_leak}, "
            f"дубль {n_dup}", fp)
        log(f"    дошло до учителя: {len(tasks)}", fp)
        log(f"    обработано за этот запуск: {n_this_run}", fp)
        # ВНИМАНИЕ: len(tasks) — это список ПОСЛЕ отсева «уже сделано»
        # (такие задачи убираются из tasks как дубль вопроса). Поэтому
        # из len(tasks) нельзя ещё раз вычитать len(done) — иначе
        # получалось «не обработано: -81». Считаем остаток честно.
        log(f"    не обработано в этом запуске: "
            f"{max(0, len(tasks) - n_this_run)}", fp)
        log(f"=== итог запуска: {n_this_run} задач за "
            f"{el_tot/60:.1f} мин "
            f"({n_this_run/(el_tot/3600):.0f} задач/ч) ===", fp)
        log(f"    всего накоплено: done={stats['done']} ok={stats['ok']} "
            f"rej={stats['rejected']} long={stats['long']} "
            f"пауз={stats['pauses']}", fp)
        s = mon.summary()
        log(f"    пики: RAM занято {s['peak_ram_used_gb']:.1f} ГБ, "
            f"llama-server {s['peak_llama_rss_gb']:.1f} ГБ, "
            f"VRAM {s['peak_vram_gb']:.2f} ГБ "
            f"({'измерено' if s['vram_measured'] else 'НЕ измерено'})", fp)
        log(f"    причины отбраковки: {filt.report()}", fp)
        fp.close()

    # --- гашение llama-server (только по флагу, штатно) ---
    if a.stop_server:
        log("гашу llama-server штатно (CTRL_BREAK)...", None)
        try:
            import stop_server
            pids_file = HERE / "pids.json"
            if pids_file.exists():
                pid = int(json.loads(pids_file.read_text(encoding="utf-8"))
                          ["llama_server_pid"])
                stop_server.stop(pid, wait=90,
                                 log=lambda m: log(m, None))
            else:
                log("нет pids.json — сервер не гашу", None)
        except Exception as e:
            log(f"!!! не удалось погасить сервер: "
                f"{type(e).__name__}: {e}", None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
