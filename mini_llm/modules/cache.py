"""Per-layer key/value cache. Generation appends one row. Training computes the whole sequence."""

from __future__ import annotations

import torch

from mini_llm.trace import Trace


class KVCache:
    def __init__(self) -> None:
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self.labels: list[str] = []

    @property
    def length(self) -> int:
        return 0 if self.k is None else int(self.k.shape[2])

    def update(self, k: torch.Tensor, v: torch.Tensor, labels: list[str]) -> tuple[torch.Tensor, torch.Tensor, int]:
        before = self.length
        if self.k is None:
            self.k = k
            self.v = v
            self.labels = list(labels)
        else:
            self.k = torch.cat([self.k, k], dim=2)
            self.v = torch.cat([self.v, v], dim=2)
            self.labels = self.labels + list(labels)
        assert self.v is not None
        return self.k, self.v, before


class CacheStack:
    def __init__(self, n_layers: int) -> None:
        self.layers = [KVCache() for _ in range(n_layers)]


def record_cache(
    k: torch.Tensor,
    v: torch.Tensor,
    labels: list[str],
    cached_before: int,
    module: str,
    trace: Trace,
) -> None:
    if cached_before == 0 and k.shape[2] > 1:
        note = "Every row was computed in this pass. During generation, earlier rows are reused and one row is appended."
    elif cached_before > 0:
        note = f"{cached_before} rows were already stored. The highlighted row is the new token."
    else:
        note = "This row is the first key and value stored for the sequence."
    trace.record(
        module,
        {"k": (k, "cache"), "v": (v, "cache")},
        meta={"key_tokens": labels, "cached_before": cached_before, "note": note},
    )
