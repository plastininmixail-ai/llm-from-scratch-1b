"""
О4.2 — модель пилота 150M в формате HF LlamaConfig.

Решение по архитектуре (обоснование):

  * РЕАЛИЗУЕМ ЧЕРЕЗ transformers.LlamaForCausalLM, а не свой класс.
    Причина: Фил требует, чтобы экспорт в GGUF шёл ШТАТНЫМ
    convert_hf_to_gguf.py, без своего кода. Свой nn.Module даёт
    нестандартные имена тензоров и требует самописного конвертера.
    Стандартный LlamaForCausalLM даёт ровно те имена, которые ждёт
    конвертер: model.embed_tokens.weight, model.layers.N.self_attn.*,
    model.layers.N.mlp.*, model.norm.weight, lm_head.weight.

  * RMSNorm, RoPE, SwiGLU, GQA — встроены в HF Llama. Выбор:
      - RMSNorm вместо LayerNorm — стандарт llama, нормировка по
        квадрату, дешевле и стабильнее;
      - RoPE — обязателен для контекста 2048 и переносимости в GGUF;
      - SwiGLU (gate/up/down) — стандарт llama;
      - GQA: 12 query-голов / 4 KV-голов — KV-кэш в 3 раза меньше,
        что важно для улья (модель живёт в памяти узлов);
      - attention_bias=false, mlp_bias=false — как в llama.

  * tie_word_embeddings = False. Обоснование: при tie=True конвертер
    llama.cpp для архитектуры llama в этой версии (b12855) не
    принимает отдельный lm_head, и HF-стиль save_pretrained с
    tied-весами даёт рассинхрон между state_dict и GGUF. С
    untied-весами конвертация штатная и проверенная (О2: 5/5 строк
    совпали). Лишние параметры: 32000*768 = 24,6M — при 153M это
    +19%, но зато экспорт работает без своего кода. Экономия 24,6M
    параметров не окупает риск нештатного экспорта.

  * Контекст 2048: max_position_embeddings=2048, rope_theta=10000.

  * Параметры: 152,980,224 (hidden 768, 12 слоёв, inter 3072,
    12 голов, 4 KV-голов, vocab 32000) — ровно как требуется.

    python o4_model.py --out ../checkpoints/pilot150m
"""
import argparse
import json
from pathlib import Path

T2 = Path(r"C:/Users/mixai/Desktop/llm-from-scratch/train2")

VOCAB = 32000
HIDDEN = 768
LAYERS = 12
HEADS = 12
KV_HEADS = 4
INTER = 3072
CTX = 2048
ROPE_THETA = 10000.0
RMS_EPS = 1e-6


def build_config(ctx=CTX, hidden=HIDDEN, layers=LAYERS, heads=HEADS,
                 kv_heads=KV_HEADS, inter=INTER, vocab=VOCAB,
                 tie=False):
    from transformers import LlamaConfig
    return LlamaConfig(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        max_position_embeddings=ctx,
        rms_norm_eps=RMS_EPS,
        rope_theta=ROPE_THETA,
        tie_word_embeddings=tie,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        use_cache=True,
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def build_model(cfg):
    from transformers import LlamaForCausalLM
    return LlamaForCausalLM(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(T2 / "checkpoints" / "pilot150m"))
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--heads", type=int, default=HEADS)
    ap.add_argument("--kv-heads", type=int, default=KV_HEADS)
    ap.add_argument("--inter", type=int, default=INTER)
    ap.add_argument("--tie", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--init-only", action="store_true",
                    help="только конфиг + подсчёт параметров")
    a = ap.parse_args()

    import torch
    torch.manual_seed(a.seed)

    cfg = build_config(ctx=a.ctx, hidden=a.hidden, layers=a.layers,
                       heads=a.heads, kv_heads=a.kv_heads, inter=a.inter,
                       tie=a.tie)
    model = build_model(cfg)
    n = count_params(model)

    print("=== КОНФИГ МОДЕЛИ (pilot 150M) ===")
    print(json.dumps({
        "model_type": cfg.model_type,
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "rope_theta": a.ROPE_THETA if False else ROPE_THETA,
        "rope_type": "default",
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "hidden_act": cfg.hidden_act,
        "attention_bias": cfg.attention_bias,
        "mlp_bias": cfg.mlp_bias,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.eos_token_id,
        "pad_token_id": cfg.pad_token_id,
    }, indent=1, ensure_ascii=False))
    print(f"\nПАРАМЕТРЫ: {n:,} ({n/1e6:.2f} M)")
    print(f"  из них embedding: {cfg.vocab_size*cfg.hidden_size:,}")
    print(f"  из них lm_head:   {cfg.vocab_size*cfg.hidden_size:,}")

    if a.init_only:
        return 0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    # токенизатор для конвертера: SPM-модель + config
    import shutil
    shutil.copy2(T2 / "tokenizer" / "osa-tokenizer-32k.model",
                 out / "tokenizer.model")
    (out / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizer",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "pad_token": "<pad>",
        "model_max_length": 100000,
    }, indent=1), encoding="utf-8")
    print("\nсохранено в", out)
    print("файлы:", sorted(p.name for p in out.iterdir()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
