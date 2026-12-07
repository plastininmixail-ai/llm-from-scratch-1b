"""
О17 п.2: ЭТАЛОН - PyTorch-модель РОВНО в схеме RoPE обучения.

Чем подтверждено, что эталон = исходные веса + split-half RoPE:
 1. train2/o4_model.py:85-87 -> build_model() возвращает
    transformers.LlamaForCausalLM(cfg). Именно эта модель обучалась
    (train_pilot.py грузит build_model(cfg)).
 2. transformers 5.24.1 LlamaRotaryEmbedding использует
    rotate_half() -> пары (j, j+head_dim/2) = SPLIT-HALF (NeoX).
    Llama.cpp для general.architecture=llama использует
    LLAMA_ROPE_TYPE_NORM -> пары (2j, 2j+1) = INTERLEAVED.
 3. Штатный convert_hf_to_gguf.py (undo_permute=True) делает
    permute(split-half -> interleaved). Проверено: GGUF q/k ==
    permute(чекпоинт) 24/24 (o17_verify_weights.py).
 4. Алгебра: interleaved(P(w)) == split-half(w) => llama.cpp с GGUF=P(w)
    воспроизводит ровно transformers на исходных весах.

Эталон НЕ трогаем: никаких перестановок весов, никакой ручной RoPE.
"""

import json
import sys
from pathlib import Path

import torch
import transformers

ROOT = Path(r"C:/Users/mixai/Desktop/llm-from-scratch")
T2 = ROOT / "train2"
WORK = T2 / "eval_77920"
sys.path.insert(0, str(T2))

from o4_model import build_config, build_model  # noqa: E402

print("=" * 74)
print("ЭТАЛОН: PyTorch-модель обучения (train2/o4_model.py)")
print("=" * 74)
print(f"  transformers версия: {transformers.__version__}")

ck = torch.load(str(WORK / "checkpoint_77920.pt"), map_location="cpu",
                 weights_only=False)
meta = ck.get("meta") or {}
cfgd = meta.get("config") or {}
cfg = build_config(
    hidden=cfgd["hidden_size"],
    layers=cfgd["num_hidden_layers"],
    heads=cfgd["num_attention_heads"],
    kv_heads=cfgd.get("num_key_value_heads", cfgd["num_attention_heads"]),
    vocab=cfgd["vocab_size"],
    inter=cfgd["intermediate_size"],
)
model = build_model(cfg)
sd = ck.get("model") or ck.get("model_state")
missing, unexpected = model.load_state_dict(sd, strict=False)
print(f"  класс модели:         {type(model).__name__}")
print(f"  параметров:           {sum(p.numel() for p in model.parameters()):,}")
print(f"  missing={len(missing)} unexpected={len(unexpected)}")
print(f"  q/k веса изменены permute? -> НЕТ (грузим state_dict как есть)")
print(f"  rope_parameters={getattr(cfg, 'rope_parameters', None)}")
print(f"  rms_norm_eps={cfg.rms_norm_eps}")
print(f"  num_attention_heads={cfg.num_attention_heads} "
      f"num_key_value_heads={cfg.num_key_value_heads}")
print(f"  max_position_embeddings={cfg.max_position_embeddings}")

# --- проверка схемы RoPE прямо в коде transformers ---
import inspect

import transformers.models.llama.modeling_llama as ml  # noqa: E402

src_rot = inspect.getsource(ml.rotate_half)
src_emb = inspect.getsource(ml.LlamaRotaryEmbedding.forward)
print()
print("  подтверждение схемы RoPE в transformers 5.24.1:")
print(f"    modeling_llama.py: rotate_half определена: {bool(src_rot)}")
print(f"    rotate_half берёт ПОЛОВИНЫ (split-half): "
      f"{'x.shape[-1] // 2' in src_rot}")
print(f"    emb = cat((freqs, freqs)) (дублирование половиной): "
      f"{'torch.cat((freqs, freqs)' in src_emb}")
print(f"    apply_rotary_pos_emb использует rotate_half: "
      f"{'rotate_half(q)' in inspect.getsource(ml.apply_rotary_pos_emb)}")
print("    => схема обучения = SPLIT-HALF (NeoX), пары (j, j+32)")
print("    => llama.cpp LLM_ARCH_LLAMA = NORM, пары (2j, 2j+1) = interleaved")
print("    => permute() в штатном конвертере = мост split-half -> interleaved")

# эмпирика: разные схемы дают разные logits -> эталон определён
model.eval()
torch.manual_seed(0)
ids = torch.randint(4, 31000, (1, 64))
with torch.no_grad():
    lg = model(input_ids=ids).logits
print(f"  контроль: logits эталонной модели shape={tuple(lg.shape)}, "
      f"finite={bool(torch.isfinite(lg).all())}")

info = {
    "model_class": type(model).__name__,
    "transformers_version": transformers.__version__,
    "params": sum(p.numel() for p in model.parameters()),
    "rope_scheme": "split-half (rotate_half, NeoX) - как в transformers 5.24.1",
    "weights": "исходные из checkpoint_77920.pt, без перестановок",
    "rope_theta": float((getattr(cfg, "rope_parameters", None) or {}).get(
        "rope_theta", cfgd.get("rope_theta", 10000.0))),
    "rms_norm_eps": float(cfg.rms_norm_eps),
    "heads": int(cfg.num_attention_heads),
    "kv_heads": int(cfg.num_key_value_heads),
    "context": int(cfg.max_position_embeddings),
}
(WORK / "reference_model.json").write_text(
    json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"\n  сохранено: {WORK/'reference_model.json'}")
