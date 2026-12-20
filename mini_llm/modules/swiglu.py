"""SwiGLU feed-forward: a gate, a candidate, SiLU, a multiply, and a projection back."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.config import Config
from mini_llm.modules.linear import Linear
from mini_llm.modules.residual import add
from mini_llm.modules.rmsnorm import RMSNorm
from mini_llm.trace import Trace


def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


class MLP(nn.Module):
    def __init__(self, cfg: Config, layer: int):
        super().__init__()
        prefix = f"block.{layer}.mlp"
        self.norm = RMSNorm(cfg.d_model, cfg.rms_eps, f"{prefix}.rmsnorm")
        self.gate = Linear(cfg.d_model, cfg.d_ff, f"{prefix}.gate")
        self.up = Linear(cfg.d_model, cfg.d_ff, f"{prefix}.up")
        self.down = Linear(cfg.d_ff, cfg.d_model, f"{prefix}.down")
        self.silu_id = f"{prefix}.silu"
        self.mul_id = f"{prefix}.mul"
        self.residual_id = f"{prefix}.residual"

    def forward(self, x: torch.Tensor, trace: Trace) -> torch.Tensor:
        hidden = self.norm(x, trace)
        gate_pre = self.gate(hidden, trace)
        up = self.up(hidden, trace)
        gate = silu(gate_pre)
        trace.record(self.silu_id, {"inp": (gate_pre, "activation"), "out": (gate, "activation")})
        mixed = gate * up
        trace.record(
            self.mul_id,
            {
                "gate": (gate, "activation"),
                "up": (up, "activation"),
                "out": (mixed, "activation"),
            },
        )
        delta = self.down(mixed, trace)
        return add(x, delta, self.residual_id, trace)
