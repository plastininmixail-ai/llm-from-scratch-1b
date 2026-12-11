"""
О29: собрать и ЗАМОРОЗИТЬ тестовый набор test_tasks.jsonl.

Состав (ТЗ п.4):
  * 400 задач из тех же генераторов, но с ОТДЕЛЬНЫМ диапазоном seed;
  * 50 задач «другого вида» (OOD): числа вне диапазона обучения —
    контроль переобучения на шаблоны.

ПОРЯДОК ВАЖЕН: test замораживается ПЕРВЫМ, train-генератор потом
отсекает вопросы, совпавшие с test (см. build_train_set.py).
Так «пересечений с train 0» гарантировано по построению.

Проверки при сборке:
  * дедуп по нормализованному тексту вопроса внутри набора;
  * утечка: ни один вопрос не совпадает дословно с eval-наборами
    (facts*.jsonl, prompts.txt).

Генерируем с запасом и добираем до ровно 400 + 50 уникальных.

Запуск:
    python build_test_set.py
Пишет test_tasks.jsonl + test_tasks.sha256.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import code_gold  # noqa: E402
import gen_tasks  # noqa: E402

ROOT = HERE.parents[1]
EVALS = ROOT / "train2" / "evals"

TRAIN_SEED_BASE = 1000          # обучающий диапазон: 1000..99999
TEST_SEED_BASE = 900000         # тестовый: 900000+
OOD_SEED_BASE = 950000          # OOD: 950000+

N_MAIN = 400
N_OOD = 50


def norm_q(q):
    """Нормализация текста вопроса для дедупа и проверки утечки."""
    s = re.sub(r"\s+", " ", q.strip().lower())
    s = re.sub(r"[^\w\s]", "", s, flags=re.UNICODE)
    return s


def eval_texts():
    """Тексты из eval-наборов — для проверки утечки."""
    out = set()
    for p in sorted(EVALS.glob("facts*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                o = json.loads(ln)
            except Exception:
                continue
            for k in ("question", "q", "prompt", "text"):
                if isinstance(o.get(k), str):
                    out.add(norm_q(o[k]))
    p = EVALS / "prompts.txt"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                out.add(norm_q(ln))
    return out


def collect(seed_base, n_needed, ood, ev, taken, max_tries=20):
    """
    Набрать n_needed уникальных задач, расширяя idx.

    Причина «с запасом»: генераторы могут выдать одинаковый вопрос
    (например divmod/divisors сводит n к простому), поэтому сразу
    400 уникальных не набирается.
    """
    got = []
    batch = n_needed
    idx_off = 0
    tries = 0
    while len(got) < n_needed and tries < max_tries:
        tasks = gen_tasks.make_batch(seed_base + tries, batch, ood=ood)
        for t in tasks:
            k = norm_q(t["question"])
            if k in taken or k in ev:
                continue
            taken.add(k)
            got.append(t)
            if len(got) >= n_needed:
                break
        tries += 1
        idx_off += batch
    return got


def main():
    print("=== сборка тестового набора ===")
    ev = eval_texts()
    print(f"  текстов в eval-наборах: {len(ev)}")

    taken = set()
    main_tasks = collect(TEST_SEED_BASE, N_MAIN, False, ev, taken)
    ood_tasks = collect(OOD_SEED_BASE, N_OOD, True, ev, taken)

    if len(main_tasks) != N_MAIN or len(ood_tasks) != N_OOD:
        print(f"!!! не набрали: main {len(main_tasks)}/{N_MAIN}, "
              f"ood {len(ood_tasks)}/{N_OOD}")
        raise SystemExit(1)

    # gold для code — исполнением в песочнице A1
    all_tasks = main_tasks + ood_tasks
    all_tasks, errs = code_gold.fill_code_gold(all_tasks)
    if errs:
        print(f"!!! песочница не дала gold для {errs} задач")
        raise SystemExit(1)

    # --- все поля на месте, gold непустой ---
    for t in all_tasks:
        for k in ("id", "family", "lang", "difficulty", "question",
                  "gold", "checker", "seed"):
            assert k in t, f"{t.get('id')}: нет поля {k}"
        assert t["gold"], f"{t['id']}: пустой gold"
        assert 1 <= t["difficulty"] <= 3

    # --- финальная проверка: дублей нет ---
    keys = [norm_q(t["question"]) for t in all_tasks]
    assert len(keys) == len(set(keys)), "дубли в тестовом наборе"

    out = HERE / "test_tasks.jsonl"
    body = "\n".join(json.dumps(t, ensure_ascii=False) for t in all_tasks) + "\n"
    out.write_text(body, encoding="utf-8")

    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    (HERE / "test_tasks.sha256").write_text(f"{sha}  test_tasks.jsonl\n",
                                            encoding="utf-8")

    per = {}
    langs = {}
    for t in all_tasks:
        per[t["family"]] = per.get(t["family"], 0) + 1
        langs[t["lang"]] = langs.get(t["lang"], 0) + 1

    print()
    print(f"  ЗАПИСАНО: {len(all_tasks)} задач "
          f"(основных {len(main_tasks)}, OOD {len(ood_tasks)})")
    print(f"  по семействам: {per}")
    print(f"  по языкам: {langs}")
    print(f"  уникальных вопросов: {len(set(keys))}")
    print(f"  sha256: {sha}")
    print(f"  файл: {out}  ({out.stat().st_size:,} Б)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
