"""Reference W4 symmetric quantization used before a packed-kernel exporter."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class QuantizedWeight:
    values: torch.Tensor
    scales: torch.Tensor
    bits: int

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        result = self.values.to(self.scales.dtype) * self.scales
        return result if dtype is None else result.to(dtype)


@torch.no_grad()
def quantize_weight_rtn(weight: torch.Tensor, bits: int = 4) -> QuantizedWeight:
    """Symmetric, per-output-channel RTN quantization of a 2-D linear weight."""
    if weight.ndim != 2 or not 2 <= bits <= 8:
        raise ValueError("Expected a 2-D weight and bit width in [2, 8].")
    maxq = 2 ** (bits - 1) - 1
    scales = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / maxq
    values = torch.clamp(torch.round(weight / scales), -maxq - 1, maxq).to(torch.int8)
    return QuantizedWeight(values=values, scales=scales, bits=bits)

