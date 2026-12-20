"""Root-mean-square normalization. One learned gain per axis, no bias."""

import torch
import torch.nn as nn

from mini_llm.trace import Trace


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # RMS is the root of the mean square, so the vector's length is reset and its direction stays.
    squared = x.float().pow(2).mean(dim=-1, keepdim=True)
    rms = torch.sqrt(squared + eps)
    normed = x / rms
    out = normed * weight
    return out, rms, normed


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float, module: str):
        super().__init__()
        self.eps = eps
        self.module = module
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor, trace: Trace) -> torch.Tensor:
        out, rms, normed = rms_norm(x, self.weight, self.eps)
        trace.record(
            self.module,
            {
                "inp": (x, "activation"),
                "rms": (rms, "activation"),
                "normed": (normed, "activation"),
                "weight": (self.weight, "weight"),
                "out": (out, "activation"),
            },
            meta={"eps": self.eps},
        )
        return out
