"""One decoder-only transformer. Widths come from Config. The parts stay the same."""

import torch
import torch.nn as nn

from mini_llm.config import Config
from mini_llm.modules.attention import Attention
from mini_llm.modules.cache import CacheStack
from mini_llm.modules.embed import Embedding
from mini_llm.modules.head import lm_head
from mini_llm.modules.rmsnorm import RMSNorm
from mini_llm.modules.swiglu import MLP
from mini_llm.trace import Trace


class Block(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        self.attn = Attention(cfg, layer)
        self.mlp = MLP(cfg, layer)

    def forward(
        self,
        x: torch.Tensor,
        trace: Trace,
        positions: torch.Tensor,
        cache,
        labels: list[str],
    ) -> torch.Tensor:
        x = self.attn(x, trace, positions, cache, labels)
        return self.mlp(x, trace)


class MiniLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg, layer) for layer in range(cfg.n_layers))
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_eps, "final.rmsnorm")
        count = sum(parameter.numel() for parameter in self.parameters())
        if count != cfg.param_count():
            raise RuntimeError(f"{count} parameters, expected {cfg.param_count()}")

    def forward(
        self,
        tokens: torch.Tensor,
        trace: Trace,
        labels: list[str],
        cache: CacheStack | None = None,
    ) -> torch.Tensor:
        batch, seq = tokens.shape
        past = 0 if cache is None else cache.layers[0].length
        positions = torch.arange(past, past + seq, device=tokens.device)
        hidden = self.embed(tokens, trace, labels)
        for layer, block in enumerate(self.blocks):
            layer_cache = None if cache is None else cache.layers[layer]
            hidden = block(hidden, trace, positions, layer_cache, labels)
        hidden = self.final_norm(hidden, trace)
        return lm_head(hidden, self.embed.weight, trace, labels)

    def weight_report(self) -> list[dict]:
        """Parameter inventory in pipeline order. The LM head adds no new weights."""
        rows: list[dict] = []
        seen: set[int] = set()

        def add(name: str, param: torch.Tensor) -> None:
            tied = id(param) in seen
            seen.add(id(param))
            rows.append(
                {
                    "name": name,
                    "params": 0 if tied else param.numel(),
                    "shape": list(param.shape),
                    "tied": tied,
                }
            )

        add("Token embed, tied to the LM head", self.embed.weight)
        for layer, block in enumerate(self.blocks):
            tag = "" if self.cfg.n_layers == 1 else f"block {layer} "
            attn = block.attn
            add(f"{tag}Attention RMSNorm", attn.norm.weight)
            add(f"{tag}Query", attn.q.weight)
            add(f"{tag}Key", attn.k.weight)
            add(f"{tag}Value", attn.v.weight)
            add(f"{tag}Output projection", attn.out.weight)
            mlp = block.mlp
            add(f"{tag}Feed-forward RMSNorm", mlp.norm.weight)
            add(f"{tag}Gate", mlp.gate.weight)
            add(f"{tag}Up", mlp.up.weight)
            add(f"{tag}Down", mlp.down.weight)
        add("Final RMSNorm", self.final_norm.weight)
        add("LM head (same table as the embedding)", self.embed.weight)
        return rows
