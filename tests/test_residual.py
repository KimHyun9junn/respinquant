import torch

from respinquant.residual import LowRankResidualRotation, approximate_residual_transition


def orthogonal(dim: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(dim, dim)).Q


def test_full_rank_residual_approximation_matches_transition():
    dim = 16
    rotation_in, rotation_out = orthogonal(dim), orthogonal(dim)
    approximation = approximate_residual_transition(rotation_in, rotation_out, rank=dim)
    module = LowRankResidualRotation(approximation)
    x = torch.randn(4, dim)
    expected = x @ (rotation_in @ rotation_out.T)
    torch.testing.assert_close(module(x), expected, atol=1e-5, rtol=1e-5)


def test_rank_zero_is_identity():
    approximation = approximate_residual_transition(torch.eye(8), torch.eye(8), rank=0)
    x = torch.randn(2, 8)
    torch.testing.assert_close(LowRankResidualRotation(approximation)(x), x)


def test_bfloat16_residual_approximation_uses_float32_factorization():
    """Offline SVD must work for BF16 checkpoints while runtime stays in BF16."""
    rotation = torch.eye(8, dtype=torch.bfloat16)
    approximation = approximate_residual_transition(rotation, rotation, rank=4)
    x = torch.randn(2, 8, dtype=torch.bfloat16)

    output = LowRankResidualRotation(approximation)(x)
    assert approximation.basis.dtype is torch.bfloat16
    assert approximation.delta.dtype is torch.bfloat16
    assert output.dtype is torch.bfloat16
    torch.testing.assert_close(output, x)
