"""A bias-free linear map. y_i = sum_j W[i, j] * x[j]."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.trace import Trace


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, module: str):
        super().__init__()
        self.module = module
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor, trace: Trace) -> torch.Tensor:
        y = F.linear(x, self.weight)
        trace.record(
            self.module,
            {
                "inp": (x, "activation"),
                "weight": (self.weight, "weight"),
                "out": (y, "activation"),
            },
        )
        return y
