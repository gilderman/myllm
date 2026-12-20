"""Grouped-query attention, split into the operations the picture walks through."""

import math

import torch
import torch.nn as nn

from mini_llm.config import Config
from mini_llm.modules.cache import KVCache, record_cache
from mini_llm.modules.linear import Linear
from mini_llm.modules.residual import add
from mini_llm.modules.rmsnorm import RMSNorm
from mini_llm.modules.rope import apply_rope
from mini_llm.trace import Trace


def repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return x
    batch, heads, seq, dim = x.shape
    x = x[:, :, None, :, :].expand(batch, heads, repeats, seq, dim)
    return x.reshape(batch, heads * repeats, seq, dim)


def causal_mask(query_len: int, key_len: int, device: torch.device) -> torch.Tensor:
    # Query i sits at absolute position (key_len - query_len + i) and may read keys up to there.
    query_pos = torch.arange(key_len - query_len, key_len, device=device)
    key_pos = torch.arange(key_len, device=device)
    allowed = key_pos[None, :] <= query_pos[:, None]
    mask = torch.zeros(query_len, key_len, device=device)
    return mask.masked_fill(~allowed, float("-inf"))


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.cfg = cfg
        prefix = f"block.{layer}.attn"
        self.prefix = prefix
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps, f"{prefix}.rmsnorm")
        self.q = Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, f"{prefix}.q")
        self.k = Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, f"{prefix}.k")
        self.v = Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, f"{prefix}.v")
        self.out = Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, f"{prefix}.out")

    def forward(
        self,
        x: torch.Tensor,
        trace: Trace,
        positions: torch.Tensor,
        cache: KVCache | None,
        labels: list[str],
    ) -> torch.Tensor:
        cfg = self.cfg
        hidden = self.norm(x, trace)
        batch, seq, _ = hidden.shape

        q = self.q(hidden, trace).view(batch, seq, cfg.n_heads, cfg.head_dim).transpose(1, 2)
        k = self.k(hidden, trace).view(batch, seq, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)
        v = self.v(hidden, trace).view(batch, seq, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, positions, cfg.rope_theta, f"{self.prefix}.rope", trace)

        if cache is None:
            k_all, v_all, before = k, v, 0
            key_labels = list(labels)
        else:
            k_all, v_all, before = cache.update(k, v, labels)
            key_labels = list(cache.labels)
        record_cache(k_all, v_all, key_labels, before, f"{self.prefix}.cache", trace)

        repeats = cfg.n_heads // cfg.n_kv_heads
        k_rep = repeat_kv(k_all, repeats)
        v_rep = repeat_kv(v_all, repeats)
        trace.record(
            f"{self.prefix}.repeat",
            {
                "k_in": (k_all, "activation"),
                "v_in": (v_all, "activation"),
                "k_out": (k_rep, "activation"),
                "v_out": (v_rep, "activation"),
            },
            meta={"key_tokens": key_labels, "query_heads": cfg.n_heads, "kv_heads": cfg.n_kv_heads},
        )

        scale = 1.0 / math.sqrt(cfg.head_dim)
        scores = (q @ k_rep.transpose(-2, -1)) * scale
        trace.record(
            f"{self.prefix}.scores",
            {"q": (q, "activation"), "k": (k_rep, "activation"), "scores": (scores, "activation")},
            meta={
                "query_tokens": labels,
                "key_tokens": key_labels,
                "scale": scale,
                "head_dim": cfg.head_dim,
            },
        )

        mask = causal_mask(seq, k_rep.shape[2], x.device)
        masked = scores + mask
        trace.record(
            f"{self.prefix}.mask",
            {"inp": (scores, "activation"), "mask": (mask, "mask"), "out": (masked, "activation")},
            meta={"query_tokens": labels, "key_tokens": key_labels},
        )

        weights = torch.softmax(masked, dim=-1)
        trace.record(
            f"{self.prefix}.softmax",
            {"inp": (masked, "activation"), "out": (weights, "activation")},
            meta={"query_tokens": labels, "key_tokens": key_labels},
        )

        mixed = weights @ v_rep
        trace.record(
            f"{self.prefix}.mix",
            {"weights": (weights, "activation"), "v": (v_rep, "activation"), "out": (mixed, "activation")},
            meta={"query_tokens": labels, "key_tokens": key_labels},
        )

        flat = mixed.transpose(1, 2).contiguous().view(batch, seq, cfg.n_heads * cfg.head_dim)
        delta = self.out(flat, trace)
        return add(x, delta, f"{self.prefix}.residual", trace)
