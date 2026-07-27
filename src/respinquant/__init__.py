"""Core primitives for ReSpinQuant-style post-training quantization."""

from .residual import LowRankResidualRotation, ResidualApproximation, approximate_residual_transition
from .rotations import LearnableOrthogonalRotation, hadamard_matrix

__all__ = [
    "LearnableOrthogonalRotation",
    "LowRankResidualRotation",
    "ResidualApproximation",
    "approximate_residual_transition",
    "hadamard_matrix",
]

