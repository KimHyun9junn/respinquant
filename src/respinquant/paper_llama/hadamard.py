"""Structured normalized Hadamard transforms used on LLaMA attention heads."""

from __future__ import annotations

import math

import torch
from torch import nn


def fast_hadamard(values: torch.Tensor) -> torch.Tensor:
    """Apply a normalized Walsh-Hadamard transform on the final dimension."""
    width = values.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError(f"Fast Hadamard requires a power-of-two width, got {width}.")
    result = values
    block = 1
    while block < width:
        result = result.reshape(*result.shape[:-1], -1, 2 * block)
        left, right = result[..., :block], result[..., block:]
        result = torch.cat((left + right, left - right), dim=-1)
        result = result.flatten(start_dim=-2)
        block *= 2
    return result / math.sqrt(width)


class HadamardAttentionTransform(nn.Module):
    """A parameter-free per-head R4/R5 transform."""

    def __init__(self, head_dim: int):
        super().__init__()
        if head_dim < 1 or head_dim & (head_dim - 1):
            raise ValueError("Attention head dimension must be a power of two for R4/R5.")
        self.head_dim = head_dim

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.shape[-1] != self.head_dim:
            raise ValueError("Input's final dimension does not match the attention head dimension.")
        return fast_hadamard(values)
