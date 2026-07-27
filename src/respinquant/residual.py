"""Low-rank approximation of layer-wise residual basis transitions."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ResidualApproximation:
    """Serializable factors for ``I + Q @ delta @ Q.T``."""

    basis: torch.Tensor
    delta: torch.Tensor
    transition_error_fro: float
    retained_energy: float

    @property
    def rank(self) -> int:
        return self.basis.shape[1]


def _polar_orthogonal(matrix: torch.Tensor) -> torch.Tensor:
    left, _, right_t = torch.linalg.svd(matrix, full_matrices=False)
    return left @ right_t


@torch.no_grad()
def approximate_residual_transition(
    rotation_in: torch.Tensor, rotation_out: torch.Tensor, rank: int
) -> ResidualApproximation:
    """Approximate the row-vector residual transition in a rank-``r`` subspace.

    The paper uses column vectors and writes ``R_out @ R_in.T``.  Activations
    here are row-major, therefore the equivalent right-multiplied transition is
    ``R_in @ R_out.T``.
    """
    if rotation_in.ndim != 2 or rotation_in.shape != rotation_out.shape:
        raise ValueError("rotation_in and rotation_out must be equally sized square matrices.")
    dim = rotation_in.shape[0]
    if rotation_in.shape[1] != dim or not 0 <= rank <= dim:
        raise ValueError(f"Rank must be in [0, {dim}], got {rank}.")
    output_dtype = rotation_in.dtype
    # SVD and polar decomposition are offline operations.  Run them in FP32
    # for BF16/FP16 checkpoints, then restore the runtime factor dtype.
    if rotation_in.dtype in (torch.float16, torch.bfloat16):
        rotation_in = rotation_in.float()
        rotation_out = rotation_out.float()
    transition = rotation_in @ rotation_out.T
    identity = torch.eye(dim, device=transition.device, dtype=transition.dtype)
    deviation = transition - identity
    total_energy = torch.linalg.matrix_norm(deviation, ord="fro").square()
    if rank == 0:
        return ResidualApproximation(
            basis=transition.new_empty((dim, 0), dtype=output_dtype),
            delta=transition.new_empty((0, 0), dtype=output_dtype),
            transition_error_fro=float(torch.linalg.matrix_norm(deviation, ord="fro")),
            retained_energy=0.0,
        )
    basis, singular_values, _ = torch.linalg.svd(deviation, full_matrices=False)
    basis = basis[:, :rank]
    sub_rotation = _polar_orthogonal(basis.T @ transition @ basis)
    delta = sub_rotation - torch.eye(rank, device=transition.device, dtype=transition.dtype)
    approximation = identity + basis @ delta @ basis.T
    retained_energy = singular_values[:rank].square().sum() / total_energy.clamp_min(1e-12)
    return ResidualApproximation(
        basis=basis.to(dtype=output_dtype),
        delta=delta.to(dtype=output_dtype),
        transition_error_fro=float(torch.linalg.matrix_norm(transition - approximation, ord="fro")),
        retained_energy=float(retained_energy),
    )


class LowRankResidualRotation(nn.Module):
    """Inference module for ``x + (xQ) delta Q.T`` without a dense transition."""

    def __init__(self, approximation: ResidualApproximation):
        super().__init__()
        self.register_buffer("basis", approximation.basis)
        self.register_buffer("delta", approximation.delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.basis.numel() == 0:
            return x
        projected = x @ self.basis
        return x + (projected @ self.delta) @ self.basis.T
