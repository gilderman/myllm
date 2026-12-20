"""A trace is the only thing the visualizer consumes: one event per module."""

from __future__ import annotations

import math
from typing import Any

import torch

from mini_llm.catalog import Spec


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return round(value, 6)
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    raise TypeError(f"cannot pack {type(value).__name__}")


def pack(tensor: torch.Tensor, kind: str) -> dict[str, Any]:
    detached = tensor.detach().cpu()
    if detached.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
        values: Any = detached.tolist()
    else:
        values = _clean(detached.float().tolist())
    return {"kind": kind, "shape": list(detached.shape), "values": values}


class Trace:
    def __init__(self, mode: str, specs: dict[str, Spec], run_id: str, labels: list[str] | None = None):
        self.mode = mode
        self.specs = specs
        self.run_id = run_id
        self.labels = labels or []
        self.events: list[dict[str, Any]] = []
        self._held: list[tuple[int, str, torch.Tensor, str]] = []

    def record(
        self,
        module: str,
        tensors: dict[str, tuple[torch.Tensor, str]],
        meta: dict[str, Any] | None = None,
    ) -> None:
        spec = self.specs[module]
        packed: dict[str, Any] = {}
        index = len(self.events)
        for name, (tensor, kind) in tensors.items():
            packed[name] = pack(tensor, kind)
            self._keep(index, name, tensor, kind)
        merged: dict[str, Any] = {}
        if self.labels:
            merged["tokens"] = self.labels
        if meta:
            merged.update(meta)
        self.events.append(
            {
                "order": index,
                "module": spec.module,
                "title": spec.title,
                "group": spec.group,
                "visual": spec.visual,
                "role": spec.role,
                "formula": spec.formula,
                "why": spec.why,
                "points": list(spec.points),
                "real_model": spec.real_model,
                "real_model_href": spec.real_model_href,
                "icon": spec.icon,
                "tensors": packed,
                "meta": _clean(merged),
            }
        )

    def _keep(self, index: int, name: str, tensor: torch.Tensor, kind: str) -> None:
        if not tensor.requires_grad:
            return
        if tensor.is_leaf:
            if kind == "weight":
                self._held.append((index, name, tensor, kind))
            return
        try:
            tensor.retain_grad()
        except RuntimeError:
            return
        self._held.append((index, name, tensor, kind))

    def collect_grads(self) -> None:
        for index, name, tensor, _kind in self._held:
            if tensor.grad is None:
                continue
            self.events[index]["tensors"][f"{name}_grad"] = pack(tensor.grad, "grad")

    def collect_updates(self) -> None:
        for index, name, tensor, kind in self._held:
            if kind != "weight":
                continue
            self.events[index]["tensors"][f"{name}_updated"] = pack(tensor, "weight")

    def release(self) -> None:
        self._held.clear()

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "mode": self.mode, "events": self.events}
