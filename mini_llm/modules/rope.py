"""Rotary position encoding. With head_dim 2 there is one angle per position: position radians."""

import math

import torch

from mini_llm.trace import Trace


def rotate(x: torch.Tensor, positions: torch.Tensor, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    half = x.shape[-1] // 2
    index = torch.arange(half, device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (index / half))
    angles = positions.float()[:, None] * inv_freq[None, :]
    cos = angles.cos()[None, None, :, :]
    sin = angles.sin()[None, None, :, :]
    even = x[..., 0::2].float()
    odd = x[..., 1::2].float()
    turned = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    return turned.flatten(-2).to(dtype=x.dtype), angles


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    theta: float,
    module: str,
    trace: Trace,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out, angles = rotate(q, positions, theta)
    k_out, _ = rotate(k, positions, theta)
    degrees = (angles[:, 0] * (180.0 / math.pi)).tolist()
    if angles.shape[1] == 1:
        note = "Head width is 2, so each position is one rotation. Position p turns the arrow by p radians."
    else:
        note = "Each pair of axes rotates by its own angle. Later positions rotate farther."
    trace.record(
        module,
        {
            "q_in": (q, "activation"),
            "q_out": (q_out, "activation"),
            "k_in": (k, "activation"),
            "k_out": (k_out, "activation"),
            "angles": (angles, "activation"),
        },
        meta={"angle_deg": [round(value, 2) for value in degrees], "note": note},
    )
    return q_out, k_out
