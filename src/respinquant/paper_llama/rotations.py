"""Common-Hadamard Cayley rotations used by the paper reference path."""

from __future__ import annotations

import math

import torch
from torch import nn

from ..rotations import hadamard_matrix


def cosine_learning_rate(step: int, total_steps: int, peak_lr: float) -> float:
    if total_steps <= 0 or peak_lr < 0 or not 0 <= step <= total_steps:
        raise ValueError("step must be in [0, total_steps], with positive total_steps and lr.")
    return peak_lr * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))


class CayleySGD(torch.optim.SGD):
    """SGD over skew coordinates whose matrix map is always orthogonal."""


class _CayleyRotation(nn.Module):
    def __init__(self, initial: torch.Tensor):
        super().__init__()
        self.register_buffer("initial", initial)
        self.coordinates = nn.Parameter(torch.zeros_like(initial))

    def matrix(self) -> torch.Tensor:
        skew = self.coordinates - self.coordinates.T
        identity = torch.eye(skew.shape[0], device=skew.device, dtype=skew.dtype)
        cayley = torch.linalg.solve(identity - 0.5 * skew, identity + 0.5 * skew)
        return self.initial @ cayley


class PaperRotationState(nn.Module):
    def __init__(self, hidden_size: int, *, device: torch.device):
        super().__init__()
        initial = hadamard_matrix(hidden_size, device=device, dtype=torch.float32)
        self.r1 = _CayleyRotation(initial)
        self.r2 = _CayleyRotation(initial.clone())
        self.r3 = _CayleyRotation(initial.clone())

    def r1_matrix(self) -> torch.Tensor:
        return self.r1.matrix()

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.r1.matrix(), self.r2.matrix(), self.r3.matrix()
