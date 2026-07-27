"""End-to-end materialization of a calibrated ReSpinQuant LLaMA baseline."""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from torch import nn

from .llama import transform_llama_for_respinquant
from .quantization import quantize_weight_rtn


def _basis_factory_from_matrices(
    matrices: Sequence[torch.Tensor], hidden_size: int
):
    expected = 1 + 2 * ((len(matrices) - 1) // 2)
    if len(matrices) != expected:
        raise ValueError("Expected one embedding basis and two bases per decoder layer.")

    def factory(dim: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if dim != hidden_size or not 1 <= seed <= len(matrices):
            raise ValueError("Calibration rotations do not match this LLaMA model.")
        return matrices[seed - 1].to(device=device, dtype=dtype)

    return factory


@torch.no_grad()
def materialize_llama_w4(
    reference_model: nn.Module,
    rotations: Sequence[torch.Tensor],
    *,
    rank: int,
) -> nn.Module:
    """Create an offline-merged LLaMA model with RTN W4-dequantized linears.

    The returned model is a correctness/reference runtime: weights are stored
    densely after a W4 round trip so regular PyTorch can execute it. A later
    packed-int4 exporter uses the same transformed state for deployment.
    """
    model = copy.deepcopy(reference_model).eval()
    hidden_size = model.config.hidden_size
    transform_llama_for_respinquant(
        model,
        rank,
        basis_factory=_basis_factory_from_matrices(rotations, hidden_size),
    )
    for module in model.modules():
        if isinstance(module, nn.Linear):
            quantized = quantize_weight_rtn(module.weight.float(), bits=4)
            module.weight.copy_(quantized.dequantize().to(dtype=module.weight.dtype))
    model.respinquant_weight_bits = 4
    return model
