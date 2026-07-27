"""Exact offline fusion rules for row-major activations and PyTorch linears."""

from __future__ import annotations

import torch


@torch.no_grad()
def fuse_input_rotation(weight: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """Return the weight used after an explicit ``x @ rotation`` input rotation.

    With PyTorch's ``F.linear(x, weight)``, this preserves
    ``F.linear(x @ R, W_fused) == F.linear(x, W)`` for orthogonal ``R``.
    """
    if weight.ndim != 2 or rotation.shape != (weight.shape[1], weight.shape[1]):
        raise ValueError("Input rotation shape is incompatible with linear weight.")
    return weight @ rotation


@torch.no_grad()
def fuse_output_rotation(
    weight: torch.Tensor, bias: torch.Tensor | None, rotation: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Rotate linear outputs: ``F.linear(x, W, b) @ R``."""
    if weight.ndim != 2 or rotation.shape != (weight.shape[0], weight.shape[0]):
        raise ValueError("Output rotation shape is incompatible with linear weight.")
    fused_bias = None if bias is None else bias @ rotation
    return rotation.T @ weight, fused_bias

