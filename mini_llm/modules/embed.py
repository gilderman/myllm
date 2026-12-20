"""Token embedding. The same table is the LM head."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_llm.trace import Trace
from mini_llm.vocab import LABELS


class Embedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.weight, std=0.6)

    def forward(self, ids: torch.Tensor, trace: Trace, labels: list[str]) -> torch.Tensor:
        out = F.embedding(ids, self.weight)
        trace.record(
            "embed",
            {
                "ids": (ids, "activation"),
                "table": (self.weight, "weight"),
                "out": (out, "activation"),
            },
            meta={"tokens": labels, "vocab": LABELS},
        )
        return out
