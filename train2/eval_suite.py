#!/usr/bin/env python
"""
О18: ПОСТОЯННЫЙ EVAL SUITE.

Прогоняется на каждом чекпоинте. Результат - папка
train2/evals/<имя>/ с results.json и summary.md.

ЗАПУСК:
  # одиночный прогон
  python train2/eval_suite.py --model train2/eval_77920/model-f16.gguf \
                               --name 77920
  # из .pt (конвертируется в GGUF автоматически, во временную папку)
  python train2/eval_suite.py --model train2/eval_77920/checkpoint_77920.pt \
                               --name 77920_pt
  # сравнение двух прогонов
  python train2/eval_suite.py --compare 77920 91000

ЧТО МЕРЯЕТ:
  a) PPL ru/en/edu - протокол О17 (n_ctx=512, BOS-замена, оценка 2-й
     половины окна), отрезки ВСЕГДА из train2/evals/heldout_segments.json
  b) генерации: 12 затравок x 3 режима (greedy / sampling / greedy+rp1.1),
     по 80 токенов, тексты сохраняются полностью
  c) авто-метрики генераций: distinct-1/2, доля повторяющихся 4-грамм,
     пустые выходы, ранний EOS
  d) факт-тест: train2/evals/facts.jsonl, счёт по наибольшему среднему
     logprob продолжения, случайный уровень 25%

БЭКЕНД ОДИН - llama.cpp (прямой API llama.dll). Обоснование в eval_lib.py.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

# torch тянет libiomp5md.dll, llama.cpp - libomp.dll. Две копии OpenMP в
# одном процессе - фатальная ошибка (#15). Разные счётные ядра при этом
# не мешают друг другу: torch считает на своих тредах, llama.cpp - на своих.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")
T2 = ROOT / "train2"
EVALS = T2 / "evals"
sys.path.insert(0, str(T2))

import eval_lib  # noqa: E402
from eval_lib import (BUCKETS, N_CTX, Llama, generation_metrics,  # noqa: E402
                      score_continuations)

SEGMENTS_JSON = EVALS / "heldout_segments.json"
PROMPTS_TXT = EVALS / "prompts.txt"
FACTS_JSONL = EVALS / "facts.jsonl"

N_PREDICT = 80
SEED = 42
TEMP = 0.8
TOP_P = 0.95
TOP_K = 40
MIN_P = 0.05
REPEAT_PENALTY = 1.1

MODES = ("greedy", "sampling", "greedy_rp")
MODE_LABELS = {
    "greedy": "greedy",
    "sampling": f"sampling (temp {TEMP}, top_p {TOP_P}, seed {SEED})",
    "greedy_rp": f"greedy + repeat_penalty {REPEAT_PENALTY}",
}


# --------------------------------------------------------------------------
# утилиты
# --------------------------------------------------------------------------
def parse_prompts(path):
    """Читает prompts.txt -> список (id, lang, category, text)."""
    out = []
    cur = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip("\n")
        if line.startswith("#") and " " in line[1:]:
            head = line[1:].strip()
            parts = head.split(None, 2)
            if len(parts) >= 3 and parts[0].isdigit():
                if cur:
                    out.append(cur)
                cur = {"id": int(parts[0]), "lang": parts[1],
                       "category": parts[2], "text": []}
                continue
        if line.startswith("#"):
            continue  # комментарий
        if cur is not None:
            cur["text"].append(line)
    if cur:
        out.append(cur)
    for p in out:
        # убираем пустые строки по краям, внутренние сохраняем
        while p["text"] and not p["text"][0].strip():
            p["text"].pop(0)
        while p["text"] and not p["text"][-1].strip():
            p["text"].pop()
        p["text"] = "\n".join(p["text"])
    return out


def load_segments():
    doc = json.loads(SEGMENTS_JSON.read_text(encoding="utf-8"))
    segs = {}
    for bucket in doc["buckets"]:
        raw = np.fromfile(str(T2 / "packed" / f"heldout_{bucket}.bin"),
                          dtype=np.uint16)
        starts = doc["offsets"][bucket]["starts"]
        segs[bucket] = [raw[s:s + N_CTX + 1].astype(np.int64) for s in starts]
    return doc, segs


def load_facts():
    recs = []
    with FACTS_JSONL.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


# --------------------------------------------------------------------------
# .pt -> GGUF (тот же путь, что в О17)
# --------------------------------------------------------------------------
def ensure_gguf(model_path, workdir):
    """Если на входе .pt - конвертирует в GGUF (в рабочую папку)."""
    model_path = Path(model_path)
    if model_path.suffix.lower() == ".gguf":
        return model_path, None
    if model_path.suffix.lower() != ".pt":
        raise SystemExit(f"не поддерживается тип модели: {model_path}")

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    gguf = workdir / (model_path.stem + ".gguf")
    hf_dir = workdir / "hf"
    if gguf.exists() and hf_dir.exists():
        return gguf, hf_dir

    print(f"  .pt -> GGUF: {model_path.name}")
    import torch
    sys.path.insert(0, str(T2))
    from o4_model import build_config, build_model

    ck = torch.load(str(model_path), map_location="cpu", weights_only=False)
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

    from safetensors.torch import save_file
    hf_dir.mkdir(parents=True, exist_ok=True)
    sd_cpu = {k: v.contiguous() for k, v in ref.state_dict().items()}
    save_file(sd_cpu, str(hf_dir / "model.safetensors"))

    # токенизатор: конвертеру он обязателен (SentencePiece .model).
    # Берём из эталонной папки hf/, собранной в О17.
    tok_src = T2 / "eval_77920" / "hf"
    for fn in ("tokenizer.model", "tokenizer_config.json"):
        src = tok_src / fn
        if src.exists():
            shutil.copyfile(src, hf_dir / fn)
            print(f"    токенизатор: {fn}")
        else:
            raise SystemExit(
                f"не найден {src}. Без токенизатора конвертация в GGUF "
                f"невозможна (llama.cpp требует vocab).")

    cfg_full = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": cfgd["hidden_size"],
        "intermediate_size": cfgd["intermediate_size"],
        "num_hidden_layers": cfgd["num_hidden_layers"],
        "num_attention_heads": cfgd["num_attention_heads"],
        "num_key_value_heads": cfgd.get("num_key_value_heads",
                                         cfgd["num_attention_heads"]),
        "vocab_size": cfgd["vocab_size"],
        "rms_norm_eps": cfgd.get("rms_norm_eps", 1e-6),
        "max_position_embeddings": cfgd.get("max_position_embeddings", 2048),
        "rope_theta": (getattr(cfg, "rope_parameters", None) or {}).get(
            "rope_theta", 10000.0),
        "hidden_act": "silu",
        "torch_dtype": "float16",
        "tie_word_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 3,
    }
    (hf_dir / "config.json").write_text(
        json.dumps(cfg_full, indent=1), encoding="utf-8")

    conv = str(T2 / "llama_src" / "convert_hf_to_gguf.py")
    res = subprocess.run(
        [sys.executable, conv, str(hf_dir), "--outfile", str(gguf),
         "--outtype", "f16"],
        capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:])
        print(res.stderr[-3000:])
        raise SystemExit("конвертация .pt -> GGUF упала")
    print(f"  готово: {gguf}")
    return gguf, hf_dir


# --------------------------------------------------------------------------
# секции прогона
# --------------------------------------------------------------------------
def run_ppl(ll, segs, doc):
    print("\n  [a] PPL (протокол О17)")
    out = {}
    for bucket in doc["buckets"]:
        t0 = time.time()
        tot_nll = 0.0
        tot_n = 0
        top1_sum = 0.0
        for ids in segs[bucket]:
            s, n, top1 = ll.nll_chunk(ids)
            tot_nll += s
            tot_n += n
            top1_sum += top1
        loss = tot_nll / tot_n
        ppl = math.exp(min(20.0, loss))
        out[bucket] = {
            "ppl": ppl,
            "loss": loss,
            "n_tokens_scored": tot_n,
            "n_segments": len(segs[bucket]),
            "top1": top1_sum / len(segs[bucket]),
        }
        print(f"      {bucket}: ppl={ppl:10.4f}  loss={loss:.5f}  "
              f"top1={out[bucket]['top1']*100:.1f}%  "
              f"({tot_n:,} токенов, {time.time()-t0:.1f} с)")
    return out


def run_generations(ll, prompts):
    print("\n  [b,c] генерации: 12 затравок x 3 режима")
    results = {}
    for mode in MODES:
        rows = []
        t0 = time.time()
        for p in prompts:
            ids = ll.tokenize(p["text"], add_special=True)
            out_ids, hit_eos = ll.generate(
                ids, n_predict=N_PREDICT, mode=mode, seed=SEED,
                temp=TEMP, top_p=TOP_P, top_k=TOP_K, min_p=MIN_P,
                repeat_penalty=REPEAT_PENALTY if mode == "greedy_rp" else 1.0)
            text = ll.detokenize(out_ids, remove_special=True)
            m = generation_metrics(text, n_tokens=len(out_ids),
                                    hit_eos=hit_eos)
            rows.append({
                "prompt_id": p["id"], "lang": p["lang"],
                "category": p["category"], "prompt": p["text"],
                "generation": text, "metrics": m,
            })
        # агрегаты
        agg = {}
        for key in ("distinct_1", "distinct_2", "repeat_4gram_frac",
                    "empty", "hit_eos", "early_eos", "n_words"):
            vals = [r["metrics"][key] for r in rows]
            agg[key] = float(np.mean(vals)) if key in ("n_words",) else \
                float(np.mean([float(v) for v in vals]))
        agg["n_empty"] = sum(1 for r in rows if r["metrics"]["empty"])
        agg["n_early_eos"] = sum(1 for r in rows if r["metrics"]["early_eos"])
        agg["n_hit_eos"] = sum(1 for r in rows if r["metrics"]["hit_eos"])
        results[mode] = {"rows": rows, "aggregate": agg}
        print(f"      {MODE_LABELS[mode]}: "
              f"distinct-1={agg['distinct_1']:.3f} "
              f"distinct-2={agg['distinct_2']:.3f} "
              f"rep4={agg['repeat_4gram_frac']:.3f} "
              f"пустых={agg['n_empty']} раннийEOS={agg['n_early_eos']} "
              f"({time.time()-t0:.1f} с)")
    return results


def run_facts(ll, facts):
    print("\n  [d] факт-тест (выбор ответа по среднему logprob)")
    rows = []
    t0 = time.time()
    for r in facts:
        scored = score_continuations(ll, r["prefix"], r["options"])
        # КАНОН (выбран калибровкой, см. o18_calibrate_facts.py):
        # правильное продолжение имеет наибольшую СУММУ logprob.
        # На контрольной модели Qwen2.5-1.5B это даёт 80.3%
        # (критерий приёмки >= 75%), против 75.8% по среднему.
        by_sum = sorted(scored, key=lambda x: -x[2])
        win = by_sum[0][0] == r["options"][r["correct"]]
        # диагностическая метрика: наибольший средний logprob
        by_mean = sorted(scored, key=lambda x: -x[1])
        win_mean = by_mean[0][0] == r["options"][r["correct"]]
        best_mean = None
        for cont, mean, tot, n in scored:
            if cont == r["options"][r["correct"]]:
                best_mean = mean
        wrong_means = [m for c, m, _, _ in scored
                       if c != r["options"][r["correct"]]]
        margin = best_mean - max(wrong_means) if wrong_means else 0.0
        rows.append({
            "id": r["id"], "lang": r["lang"], "category": r["category"],
            "prefix": r["prefix"],
            "correct_option": r["options"][r["correct"]],
            "scored": [{"option": c, "mean_logprob": m, "sum_logprob": s,
                        "n_tokens": n} for c, m, s, n in scored],
            "correct_mean_logprob": best_mean,
            "margin": margin,
            "is_correct": bool(win),
            "is_correct_by_mean": bool(win_mean),
        })
    n_ok = sum(1 for r in rows if r["is_correct"])
    acc = n_ok / len(rows)
    n_ok_mean = sum(1 for r in rows if r["is_correct_by_mean"])
    acc_mean = n_ok_mean / len(rows)
    by_lang = {}
    for lang in ("ru", "en"):
        sub = [r for r in rows if r["lang"] == lang]
        if sub:
            by_lang[lang] = {
                "accuracy": sum(1 for r in sub if r["is_correct"]) / len(sub),
                "n": len(sub),
            }
    by_cat = {}
    for cat in sorted({r["category"] for r in rows}):
        sub = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "accuracy": sum(1 for r in sub if r["is_correct"]) / len(sub),
            "n": len(sub),
        }
    print(f"      точность (канон: сумма logprob): {acc*100:.1f}% "
          f"({n_ok}/{len(rows)}), случайный уровень 25%")
    print(f"      [диагностика] по среднему logprob: {acc_mean*100:.1f}% "
          f"({n_ok_mean}/{len(rows)})")
    for lang, v in by_lang.items():
        print(f"        {lang}: {v['accuracy']*100:.1f}% ({v['n']} задач)")
    print(f"      ({time.time()-t0:.1f} с)")
    return {
        "accuracy": acc, "n_correct": n_ok, "n_total": len(rows),
        "random_baseline": 0.25,
        "scoring": "сумма logprob (канон, выбран калибровкой на "
                   "Qwen2.5-1.5B: 80.3% против 75.8% по среднему)",
        "accuracy_by_mean_logprob": acc_mean,
        "n_correct_by_mean_logprob": n_ok_mean,
        "by_language": by_lang, "by_category": by_cat, "rows": rows,
    }


# --------------------------------------------------------------------------
# МЕТКА УТЕЧКИ HELD-OUT -> TRAIN (О21 ночь)
#
# Только метаданные. Логику PPL НЕ меняем: базовые числа остаются
# как есть, меняется только их интерпретация.
# Источник: train2/O21_MEASUREMENT_CHECK.md, раздел «Ночь».
# --------------------------------------------------------------------------
HELDOUT_LEAK = {
    "measured": "2026-12-06 (О21, ночь)",
    "method": "64-токенные окна held-out, поиск побайтовых совпадений "
              "в train (потоковый скрипт train2/o21_leak_stream.py)",
    "en": {
        "leak": True,
        "share": "5.4%",
        "n_docs_leaked": 111,
        "n_docs_total": 2057,
        "max_continuous_match_tokens": 1766,
        "note": "целые абзацы статей Википедии из held-out дословно "
                "есть в train",
    },
    "ru": {
        "leak": "partial",
        "n_unique_windows": 19,
        "max_continuous_match_tokens": 327,
        "note": "1 абзац (323 токена) + HTML-шаблоны wiki-разметки "
                "и перечни полей населённых пунктов",
    },
    "edu": {
        "leak": False,
        "n_unique_windows": 17,
        "max_continuous_match_tokens": 241,
        "note": "только шаблонные юридические формулировки, "
                "естественно повторяющиеся в разных учебниках",
    },
    "implication": "en-PPL занижен (модель видит 5.4% held-out "
                   "документов в train) - это ОПТИМИСТИЧНАЯ оценка "
                   "обобщения. Для сравнения чекпоинтов между собой "
                   "смещение постоянно и не мешает.",
    "reference": "train2/O21_MEASUREMENT_CHECK.md",
    "action": "held-out НЕ пересобирается; базовые числа не "
              "меняются. Дедупликация корпуса - план на 500M, "
              "см. C:/claude-workspace/osa/PLAN_TRAINING_v1.md",
}


def leak_line():
    """Строка пометки для summary.md."""
    e, r, u = HELDOUT_LEAK["en"], HELDOUT_LEAK["ru"], HELDOUT_LEAK["edu"]
    return (f"**УТЕЧКА HELD-OUT -> TRAIN (измерено {HELDOUT_LEAK['measured']}):** "
            f"en — {e['share']} документов "
            f"({e['n_docs_leaked']}/{e['n_docs_total']}) дословно "
            f"есть в train (до {e['max_continuous_match_tokens']} токенов "
            f"подряд); ru — 1 абзац + шаблоны "
            f"(до {r['max_continuous_match_tokens']} токенов); "
            f"edu — только шаблоны. "
            f"**en-PPL занижен** — это оптимистичная оценка "
            f"обобщения; для сравнения чекпоинтов смещение постоянно. "
            f"Подробнее: `{HELDOUT_LEAK['reference']}`")


# --------------------------------------------------------------------------
# summary.md
# --------------------------------------------------------------------------
def write_summary(outdir, res):
    name = res["name"]
    L = []
    A = L.append
    A(f"# Eval suite — {name}")
    A("")
    A(f"- модель: `{res['model']}`")
    A(f"- бэкенд: {res['backend']}")
    A(f"- время прогона: {res['elapsed_sec']:.1f} с "
      f"({res['elapsed_sec']/60:.1f} мин)")
    A(f"- дата: {res['timestamp']}")
    A("")
    A("## PPL (протокол О17: n_ctx=512, BOS-замена, 2-я половина окна)")
    A("")
    A("| бакет | ppl | loss | top-1 | токенов | отрезков |")
    A("|---|---|---|---|---|---|")
    for b, v in res["ppl"].items():
        A(f"| {b} | {v['ppl']:.4f} | {v['loss']:.5f} | "
          f"{v['top1']*100:.1f}% | {v['n_tokens_scored']:,} | "
          f"{v['n_segments']} |")
    all_tok = sum(v["n_tokens_scored"] for v in res["ppl"].values())
    A("")
    A(f"Всего оценено токенов: {all_tok:,}")
    A("")
    A("> [!WARNING]")
    A("> " + leak_line())
    A("")
    A("## Генерации — агрегаты")
    A("")
    A("| режим | distinct-1 | distinct-2 | доля повтор. 4-грамм | "
      "пустых | ранний EOS | ср. слов |")
    A("|---|---|---|---|---|---|---|")
    for mode in MODES:
        a = res["generations"][mode]["aggregate"]
        A(f"| {MODE_LABELS[mode]} | {a['distinct_1']:.3f} | "
          f"{a['distinct_2']:.3f} | {a['repeat_4gram_frac']:.3f} | "
          f"{a['n_empty']} | {a['n_early_eos']} | {a['n_words']:.1f} |")
    A("")
    A("## Факт-тест")
    A("")
    f = res["facts"]
    A(f"- точность: **{f['accuracy']*100:.1f}%** "
      f"({f['n_correct']}/{f['n_total']})")
    A(f"- случайный уровень: **{f['random_baseline']*100:.0f}%**")
    if "accuracy_by_mean_logprob" in f:
        A(f"- диагностика (счёт по среднему logprob, не канонический): "
          f"{f['accuracy_by_mean_logprob']*100:.1f}%")
    for lang, v in f["by_language"].items():
        A(f"- {lang}: {v['accuracy']*100:.1f}% ({v['n']} задач)")
    A("")
    A("| категория | точность | задач |")
    A("|---|---|---|")
    for cat, v in f["by_category"].items():
        A(f"| {cat} | {v['accuracy']*100:.1f}% | {v['n']} |")
    A("")
    A("## Время по секциям")
    A("")
    A("| секция | секунд |")
    A("|---|---|")
    for k, v in res["timings"].items():
        A(f"| {k} | {v:.1f} |")
    A("")
    (outdir / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# сравнение
# --------------------------------------------------------------------------
def compare(a_name, b_name):
    a_dir = EVALS / a_name
    b_dir = EVALS / b_name
    A = json.loads((a_dir / "results.json").read_text(encoding="utf-8"))
    B = json.loads((b_dir / "results.json").read_text(encoding="utf-8"))
    L = []
    P = L.append
    P(f"# Сравнение: {a_name} -> {b_name}")
    P("")
    P(f"- A: {A['model']} ({A['timestamp']})")
    P(f"- B: {B['model']} ({B['timestamp']})")
    P("")
    P("## PPL")
    P("")
    P("| бакет | A ppl | B ppl | Δ абс | Δ % |")
    P("|---|---|---|---|---|")
    for bk in BUCKETS:
        if bk not in A["ppl"] or bk not in B["ppl"]:
            continue
        pa, pb = A["ppl"][bk]["ppl"], B["ppl"][bk]["ppl"]
        d = pb - pa
        rel = d / pa * 100 if pa else 0.0
        P(f"| {bk} | {pa:.4f} | {pb:.4f} | {d:+.4f} | {rel:+.2f}% |")
    P("")
    P("> [!WARNING]")
    P("> " + leak_line())
    P("")
    P("## top-1 (PPL)")
    P("")
    P("| бакет | A | B | Δ п.п. |")
    P("|---|---|---|---|")
    for bk in BUCKETS:
        if bk not in A["ppl"] or bk not in B["ppl"]:
            continue
        ta = A["ppl"][bk]["top1"] * 100
        tb = B["ppl"][bk]["top1"] * 100
        P(f"| {bk} | {ta:.1f}% | {tb:.1f}% | {tb-ta:+.1f} |")
    P("")
    P("## Генерации — агрегаты")
    P("")
    P("| режим | метрика | A | B | Δ |")
    P("|---|---|---|---|---|")
    for mode in MODES:
        aa = A["generations"][mode]["aggregate"]
        ba = B["generations"][mode]["aggregate"]
        for key, label in (("distinct_1", "distinct-1"),
                           ("distinct_2", "distinct-2"),
                           ("repeat_4gram_frac", "доля повтор. 4-грамм"),
                           ("n_words", "ср. слов")):
            P(f"| {MODE_LABELS[mode]} | {label} | {aa[key]:.4f} | "
              f"{ba[key]:.4f} | {ba[key]-aa[key]:+.4f} |")
        for key, label in (("n_empty", "пустых"), ("n_early_eos", "ранний EOS")):
            P(f"| {MODE_LABELS[mode]} | {label} | {aa[key]} | {ba[key]} | "
              f"{ba[key]-aa[key]:+d} |")
    P("")
    P("## Факт-тест")
    P("")
    fa, fb = A["facts"], B["facts"]
    P(f"- A: {fa['accuracy']*100:.1f}% ({fa['n_correct']}/{fa['n_total']})")
    P(f"- B: {fb['accuracy']*100:.1f}% ({fb['n_correct']}/{fb['n_total']})")
    P(f"- Δ: {(fb['accuracy']-fa['accuracy'])*100:+.1f} п.п. "
      f"(случайный уровень 25%)")
    if ("accuracy_by_mean_logprob" in fa and
            "accuracy_by_mean_logprob" in fb):
        P(f"- диагностика по среднему logprob: A "
          f"{fa['accuracy_by_mean_logprob']*100:.1f}% -> B "
          f"{fb['accuracy_by_mean_logprob']*100:.1f}%")
    P("")
    P("| язык | A | B | Δ п.п. |")
    P("|---|---|---|---|")
    for lang in ("ru", "en"):
        if lang in fa["by_language"] and lang in fb["by_language"]:
            a_ = fa["by_language"][lang]["accuracy"] * 100
            b_ = fb["by_language"][lang]["accuracy"] * 100
            P(f"| {lang} | {a_:.1f}% | {b_:.1f}% | {b_-a_:+.1f} |")
    P("")
    P("## Изменившиеся ответы по фактам")
    P("")
    a_rows = {r["id"]: r for r in fa["rows"]}
    b_rows = {r["id"]: r for r in fb["rows"]}
    changed = [i for i in a_rows if i in b_rows
               and a_rows[i]["is_correct"] != b_rows[i]["is_correct"]]
    if changed:
        P("| id | prefix | A | B |")
        P("|---|---|---|---|")
        for i in sorted(changed):
            P(f"| {i} | {a_rows[i]['prefix']} | "
              f"{'верно' if a_rows[i]['is_correct'] else 'неверно'} | "
              f"{'верно' if b_rows[i]['is_correct'] else 'неверно'} |")
    else:
        P("Ответы не изменились.")
    P("")
    txt = "\n".join(L) + "\n"
    (EVALS / f"compare_{a_name}_to_{b_name}.md").write_text(
        txt, encoding="utf-8")
    print(txt)
    print(f"сохранено: {EVALS}/compare_{a_name}_to_{b_name}.md")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="О18: постоянный eval suite")
    ap.add_argument("--model", help="путь к GGUF или .pt (копия, не pilot_backup)")
    ap.add_argument("--name", help="имя прогона -> train2/evals/<имя>/")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="сравнить два прогона")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    if args.compare:
        compare(*args.compare)
        return 0

    if not args.model:
        ap.error("нужен --model (или --compare A B)")
    if not args.name:
        ap.error("нужен --name")

    model_path = Path(args.model)
    if "pilot_backup" in str(model_path):
        raise SystemExit(
            "ОТКАЗ: pilot_backup не трогаем. Скопируй чекпоинт в "
            "train2/eval_77920/ и укажи копию.")

    outdir = Path(args.out_dir) if args.out_dir else EVALS / args.name
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print(f"О18 eval suite: {args.name}")
    print("=" * 74)
    t_start = time.time()

    timings = {}
    t0 = time.time()
    gguf, _ = ensure_gguf(model_path, outdir / "_work")
    timings["convert"] = time.time() - t0

    doc, segs = load_segments()
    prompts = parse_prompts(PROMPTS_TXT)
    facts = load_facts()
    print(f"  отрезков/бакет: {doc['n_segments_per_bucket']}, "
          f"n_ctx={doc['n_ctx']}")
    print(f"  затравок: {len(prompts)}, фактов: {len(facts)}")

    t0 = time.time()
    ll = Llama(gguf, n_ctx=N_CTX, n_threads=args.threads)
    timings["load"] = time.time() - t0
    print(f"  модель загружена: n_vocab={ll.n_vocab}, add_bos={ll.add_bos}")

    t0 = time.time()
    ppl = run_ppl(ll, segs, doc)
    timings["ppl"] = time.time() - t0

    t0 = time.time()
    gens = run_generations(ll, prompts)
    timings["generations"] = time.time() - t0

    t0 = time.time()
    fac = run_facts(ll, facts)
    timings["facts"] = time.time() - t0

    ll.free()

    elapsed = time.time() - t_start
    res = {
        "name": args.name,
        "model": str(model_path),
        "gguf_used": str(gguf),
        "backend": ("llama.cpp (прямой API llama.dll, ctypes); "
                    "тот же бэкенд для всех прогонов"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "protocol": {
            "ppl": "llama-perplexity: n_ctx=512, BOS-замена, оценка 2-й "
                   "половины окна, отрезки из heldout_segments.json",
            "n_ctx": N_CTX,
            "n_segments_per_bucket": doc["n_segments_per_bucket"],
            "generations": f"12 затравок x 3 режима, {N_PREDICT} токенов",
            "sampling": f"temp {TEMP}, top_p {TOP_P}, top_k {TOP_K}, "
                        f"min_p {MIN_P}, seed {SEED}",
            "repeat_penalty": REPEAT_PENALTY,
            "facts": "счёт по наибольшей сумме logprob продолжения "
                     "(канон выбран калибровкой на Qwen2.5-1.5B)",
            "random_baseline": 0.25,
        },
        "ppl": ppl,
        "generations": gens,
        "facts": fac,
        "timings": timings,
        "heldout_leak": HELDOUT_LEAK,
    }
    (outdir / "results.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_summary(outdir, res)

    # тексты генераций - отдельным читаемым файлом
    gl = []
    for mode in MODES:
        gl.append(f"===== {MODE_LABELS[mode]} =====")
        for r in gens[mode]["rows"]:
            gl.append("")
            gl.append(f"--- #{r['prompt_id']} {r['lang']} {r['category']} ---")
            gl.append("PROMPT:")
            gl.append(r["prompt"])
            gl.append("GENERATION:")
            gl.append(r["generation"])
            gl.append(f"[metrics] {json.dumps(r['metrics'], ensure_ascii=False)}")
    (outdir / "generations.txt").write_text("\n".join(gl) + "\n",
                                             encoding="utf-8")

    print()
    print(f"  ИТОГО: {elapsed:.1f} с ({elapsed/60:.1f} мин)")
    print(f"  сохранено: {outdir}/results.json")
    print(f"  сохранено: {outdir}/summary.md")
    print(f"  сохранено: {outdir}/generations.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
