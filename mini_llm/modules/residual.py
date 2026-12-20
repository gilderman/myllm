"""The residual stream. The sublayer proposes a delta. The stream keeps its previous value."""

import torch

from mini_llm.trace import Trace


def add(stream: torch.Tensor, delta: torch.Tensor, module: str, trace: Trace) -> torch.Tensor:
    out = stream + delta
    trace.record(
        module,
        {
            "stream": (stream, "activation"),
            "delta": (delta, "activation"),
            "out": (out, "activation"),
        },
    )
    return out
