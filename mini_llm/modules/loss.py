"""Next-token cross-entropy. Logits at position t are scored against token t+1."""

import torch
import torch.nn.functional as F

from mini_llm.trace import Trace
from mini_llm.vocab import LABELS


def token_loss(logits: torch.Tensor, tokens: torch.Tensor, trace: Trace, labels: list[str]) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_targets = tokens[:, 1:]
    nll = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_targets.reshape(-1),
        reduction="none",
    ).view(shift_targets.shape)
    loss = nll.mean()
    trace.record(
        "loss",
        {
            "logits": (logits, "activation"),
            "nll": (nll, "activation"),
            "targets": (shift_targets, "activation"),
        },
        meta={
            "tokens": labels,
            "vocab": LABELS,
            "loss": float(loss.detach()),
            "target_ids": shift_targets[0].tolist(),
            "nll": [round(float(value), 4) for value in nll[0].tolist()],
            "note": "Position t is scored against the token at t+1. A tall bar on the outlined token means a small loss.",
        },
    )
    return loss
