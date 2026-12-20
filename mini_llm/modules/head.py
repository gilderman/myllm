"""Tied LM head. Logits are dots between the hidden state and every embedding row."""

import torch
import torch.nn.functional as F

from mini_llm.trace import Trace
from mini_llm.vocab import LABELS


def lm_head(hidden: torch.Tensor, table: torch.Tensor, trace: Trace, labels: list[str]) -> torch.Tensor:
    logits = F.linear(hidden, table)
    trace.record(
        "lm_head",
        {
            "hidden": (hidden, "activation"),
            "table": (table, "weight"),
            "logits": (logits, "activation"),
        },
        meta={"tokens": labels, "vocab": LABELS},
    )
    return logits
