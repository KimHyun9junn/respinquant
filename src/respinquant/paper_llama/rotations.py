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


class CayleySGD(torch.optim.Optimizer):
    """Gradient descent on the skew-symmetric Cayley tangent coordinates.

    ``_CayleyRotation.matrix`` retracts these coordinates onto the orthogonal
    group.  Projecting every gradient keeps the optimizer state itself in the
    tangent space, rather than relying on the matrix map to ignore an
    accidentally accumulated symmetric component.
    """

    def __init__(self, params, lr: float):
        if lr <= 0:
            raise ValueError("CayleySGD requires a positive learning rate.")
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            learning_rate = group["lr"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.ndim != 2 or gradient.shape[0] != gradient.shape[1]:
                    raise ValueError("CayleySGD parameters must be square matrices.")
                tangent = 0.5 * (gradient - gradient.T)
                parameter.add_(tangent, alpha=-learning_rate)
        return loss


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
    def __init__(self, hidden_size: int, *, device: torch.device, attention_head_dim: int | None = None):
        super().__init__()
        initial = hadamard_matrix(hidden_size, device=device, dtype=torch.float32)
        r3_dim = hidden_size if attention_head_dim is None else attention_head_dim
        r3_initial = hadamard_matrix(r3_dim, device=device, dtype=torch.float32)
        self.r1 = _CayleyRotation(initial)
        self.r2 = _CayleyRotation(initial.clone())
        self.r3 = _CayleyRotation(r3_initial)

    def r1_matrix(self) -> torch.Tensor:
        return self.r1.matrix()

    def matrices(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.r1.matrix(), self.r2.matrix(), self.r3.matrix()
