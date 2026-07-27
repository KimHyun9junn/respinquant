"""Paper-path LLaMA transform with explicit per-layer rotation state."""

from __future__ import annotations

import torch
from torch import nn

from ..llama import transform_llama_for_respinquant
from .rotations import PaperRotationState


@torch.no_grad()
def transform_paper_llama(
    model: nn.Module, rotations: list[PaperRotationState], *, residual_rank: int
) -> nn.Module:
    """Apply the paper-path residual bases to a LLaMA model in place.

    ``R1`` is the layer input/FFN-output basis and ``R2`` is the
    MHSA-output/FFN-input basis.  The attention-internal ``R3`` state is kept
    with the layer state for the subsequent attention-specific fusion pass.
    """
    if len(rotations) != model.config.num_hidden_layers:
        raise ValueError("Expected one PaperRotationState per LLaMA decoder layer.")

    def factory(dim: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        layer_index = min((seed - 1) // 2, len(rotations) - 1)
        state = rotations[layer_index]
        matrix = state.r1_matrix() if seed % 2 else state.r2.matrix()
        return matrix.to(device=device, dtype=dtype)

    transformed = transform_llama_for_respinquant(model, residual_rank, basis_factory=factory)
    # The base transform has already fused R1 into V's input and R2 into O's
    # output.  Insert R3 on the value feature axis and cancel it at O:
    # V' = R3 Wv R1.T, O' = R2 Wo R3.T (row-major weight storage).
    for layer, state in zip(transformed.model.layers, rotations, strict=True):
        r3 = state.r3.matrix().to(device=layer.self_attn.v_proj.weight.device,
                                   dtype=layer.self_attn.v_proj.weight.dtype)
        layer.self_attn.v_proj.weight.copy_(r3 @ layer.self_attn.v_proj.weight)
        layer.self_attn.o_proj.weight.copy_(layer.self_attn.o_proj.weight @ r3.T)
    return transformed
