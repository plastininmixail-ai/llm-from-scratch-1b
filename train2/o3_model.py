"""
О3: Llama-совместимая модель 150M (RMSNorm, RoPE, SwiGLU, GQA) —
чистый PyTorch, без внешних зависимостей.

Конфиг 150M:
  hidden 768, слоёв 12, голов 12, KV-голов 4 (GQA), промежуточный 2048,
  vocab 32000, seq 1024, RoPE theta 10000, RMSNorm eps 1e-6.

Параметры: считаются точно (в отчёте).
Совместимость с llama.cpp: имена тензоров в порядке llama (tok_emb, blk.N.*,
output), RoPE — в стиле llama (GGML_ROPE_TYPE_NEOX / "normal" rot_dim).
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LlamaConfig:
    vocab_size: int = 32000
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    max_position_embeddings: int = 1024
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        var = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        return (self.weight.float() * x).to(dt)


def build_rope_cache(head_dim, max_pos, theta, device, dtype=torch.float32):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2,
                                             device=device,
                                             dtype=torch.float32) / head_dim))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)           # (T, head_dim/2)
    emb = torch.cat((freqs, freqs), dim=-1)     # (T, head_dim)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x, cos, sin, start_pos=0):
    """NeoX-style rope: split the head dim in half.

    x: (B, H, T, D); cos/sin: (T, D)
    """
    T = x.size(-2)
    cos = cos[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
    sin = sin[start_pos:start_pos + T].unsqueeze(0).unsqueeze(0)
    d = x.size(-1) // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    rot = torch.cat((-x2, x1), dim=-1)
    return x * cos + rot * sin


class Attention(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.rep = self.nh // self.nkv
        self.q_proj = nn.Linear(cfg.hidden_size, self.nh * self.hd, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.nkv * self.hd, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.nkv * self.hd, bias=False)
        self.o_proj = nn.Linear(self.nh * self.hd, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, start_pos, attn_mask, cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.nkv, self.hd).transpose(1, 2)

        q = apply_rope(q, cos, sin, start_pos)
        k = apply_rope(k, cos, sin, start_pos)

        if cache is not None:
            pk, pv = cache
            if pk is not None:
                k = torch.cat([pk, k], dim=2)
                v = torch.cat([pv, v], dim=2)
            cache[0], cache[1] = k, v

        if self.rep > 1:
            # NOTE: repeat_interleave is NOT supported by torch-directml.
            # Use expand + reshape instead (same result, no kernel).
            B, _, T, D = k.shape
            k = k[:, :, None, :, :].expand(B, self.nkv, self.rep, T, D)
            k = k.reshape(B, self.nh, T, D)
            v = v[:, :, None, :, :].expand(B, self.nkv, self.rep, T, D)
            v = v.reshape(B, self.nh, T, D)

        # causal mask: additive bias (T, T) with a large negative value.
        # -inf is avoided on purpose: it breaks some DirectML kernels.
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hd)
        if attn_mask is not None:
            scores = scores + attn_mask
        scores = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(scores, v)
        out = out.transpose(1, 2).contiguous().view(B, T, self.nh * self.hd)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size,
                                   bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size,
                                 bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size,
                                   bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size,
                                                cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, start_pos, attn_mask, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, start_pos,
                               attn_mask, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class LlamaModel(nn.Module):
    """RMSNorm + RoPE + SwiGLU + GQA, llama-like."""

    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Block(cfg)
                                      for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self._rope = None

    def rope(self, device, dtype):
        if self._rope is None or self._rope[0].device != device:
            self._rope = build_rope_cache(self.cfg.head_dim,
                                          self.cfg.max_position_embeddings,
                                          self.cfg.rope_theta, device, dtype)
        return self._rope

    def forward(self, input_ids, targets=None, attn_mask=None, start_pos=0):
        """targets must be PRE-ALIGNED (targets[t] is the label for
        position t), i.e. the shift by one is done OUTSIDE, on the CPU.

        Why: torch-directml (torch 2.4.1) fails on any advanced indexing
        of an int64 tensor on the device (both `x[:, 1:]` and
        `x.narrow(...)` raise UnicodeDecodeError from inside a DirectML
        kernel). Shifting on the CPU before the transfer removes the
        problem entirely.
        """
        B, T = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope(x.device, torch.float32)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, start_pos, attn_mask)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            shift_logits = logits.reshape(-1, logits.size(-1)).float()
            shift_labels = targets.reshape(-1)
            loss = F.cross_entropy(shift_logits, shift_labels,
                                   ignore_index=-100)
        return logits, loss


def causal_mask(T, device, value=-1e9):
    """Additive causal bias (T, T): 0 on/below the diagonal, `value` above.

    Built WITHOUT boolean masked_fill and without -inf, because both
    break on torch-directml (torch 2.4.1 + torch-directml 0.2.5):
    -inf produced a UnicodeDecodeError inside a DirectML kernel, and
    masked_fill on a bool mask failed the same way.

    The mask is a plain float tensor: rows are built from torch.arange.
    """
    idx = torch.arange(T, device=device, dtype=torch.float32)
    above = idx.unsqueeze(1) < idx.unsqueeze(0)   # (T, T), True above diag
    mask = torch.zeros((T, T), device=device, dtype=torch.float32)
    mask = torch.where(above, torch.full_like(mask, value),
                       torch.zeros_like(mask))
    return mask


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def build(cfg: LlamaConfig):
    return LlamaModel(cfg)


if __name__ == "__main__":
    cfg = LlamaConfig()
    m = build(cfg)
    n = count_params(m)
    print("config:", asdict(cfg))
    print(f"params: {n:,} ({n / 1e6:.1f} M)")
    for name, mod in [("embed_tokens", m.embed_tokens),
                      ("lm_head", m.lm_head)]:
        print(f"  {name}: {sum(p.numel() for p in mod.parameters()):,}")
    blk = m.layers[0]
    for nm, sub in blk.named_children():
        print(f"  layers.0.{nm}: {sum(p.numel() for p in sub.parameters()):,}")
