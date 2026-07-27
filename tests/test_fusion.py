import torch
import torch.nn.functional as functional

from respinquant.fusion import fuse_input_rotation, fuse_output_rotation


def orthogonal(dim: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(dim, dim)).Q


def test_input_fusion_preserves_linear_output():
    x, weight = torch.randn(3, 7), torch.randn(5, 7)
    rotation = orthogonal(7)
    fused = fuse_input_rotation(weight, rotation)
    torch.testing.assert_close(functional.linear(x @ rotation, fused), functional.linear(x, weight))


def test_output_fusion_preserves_linear_output():
    x, weight, bias = torch.randn(3, 7), torch.randn(5, 7), torch.randn(5)
    rotation = orthogonal(5)
    fused_weight, fused_bias = fuse_output_rotation(weight, bias, rotation)
    torch.testing.assert_close(functional.linear(x, fused_weight, fused_bias), functional.linear(x, weight, bias) @ rotation)

