"""Orthogonal rotations used during ReSpinQuant calibration."""

from __future__ import annotations

import math

import torch
from torch import nn


def hadamard_matrix(dim: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Return a normalized Walsh-Hadamard matrix for a power-of-two dimension."""
    if dim < 1 or dim & (dim - 1):
        raise ValueError(f"Hadamard initialization requires a power-of-two dimension, got {dim}.")
    matrix = torch.ones((1, 1), device=device, dtype=dtype)
    while matrix.shape[0] < dim:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)), dim=0
        )
    return matrix / math.sqrt(dim)


def common_orthogonal_initializer(dim: int, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Use Hadamard when possible; otherwise use a deterministic QR basis.

    EXAONE's hidden size is 5120, so a full Hadamard does not exist.  The QR
    fallback preserves the important ReSpinQuant invariant: rotations compared
    at a residual edge start from the *same* orthogonal basis.
    """
    if dim & (dim - 1) == 0:
        return hadamard_matrix(dim, device=device, dtype=dtype)
    generator = torch.Generator(device=device)
    generator.manual_seed(dim)
    seed = torch.randn((dim, dim), generator=generator, device=device, dtype=dtype)
    q, r = torch.linalg.qr(seed)
    return q * torch.sign(torch.diagonal(r)).unsqueeze(0)


class LearnableOrthogonalRotation(nn.Module):
    """Cayley-parameterized dense orthogonal rotation.

    The module is intentionally dense because ReSpinQuant's training-time
    expressivity comes from full layer-wise rotations.  Call :meth:`matrix`
    only during calibration/export; inference uses fused weights plus the
    low-rank residual approximation.
    """

    def __init__(self, dim: int, *, initial: torch.Tensor | None = None):
        super().__init__()
        if dim < 1:
            raise ValueError("Rotation dimension must be positive.")
        self.dim = dim
        base = initial if initial is not None else common_orthogonal_initializer(dim)
        if base.shape != (dim, dim):
            raise ValueError(f"Expected initial rotation {(dim, dim)}, got {tuple(base.shape)}.")
        # Cayley retraction requires stable linear algebra that is unavailable
        # for CPU BF16.  Keep the trainable manifold in FP32 even when the
        # checkpoint's activations and weights are BF16.
        base = base.to(dtype=torch.float32)
        linear = nn.Linear(dim, dim, bias=False, device=base.device, dtype=base.dtype)
        linear.weight.data.copy_(base)
        self.linear = nn.utils.parametrizations.orthogonal(
            linear, orthogonal_map="cayley", use_trivialization=False
        )

    def matrix(self) -> torch.Tensor:
        return self.linear.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.matrix().to(device=x.device, dtype=x.dtype)
