"""Correctness-first fixed-clipping GPTQ and uint4 tensor quantizers."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SymmetricQuantizedTensor:
    values: torch.Tensor
    scales: torch.Tensor
    bits: int

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        values = self.values.to(self.scales.dtype) * self.scales
        return values if dtype is None else values.to(dtype)


@dataclass(frozen=True)
class AsymmetricQuantizedTensor:
    values: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor
    bits: int

    def dequantize(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        values = (self.values.to(self.scale.dtype) - self.zero_point) * self.scale
        return values if dtype is None else values.to(dtype)


class FixedClipGPTQ:
    """Sequential W4 GPTQ reference quantizer with a fixed absolute clip."""

    def __init__(self, *, bits: int = 4, group_size: int = 128, clipping: float = 1.0, damping: float = 1e-4):
        if not 2 <= bits <= 8 or group_size < 1 or clipping <= 0 or damping <= 0:
            raise ValueError("bits, group_size, clipping, and damping must be positive valid values.")
        self.bits, self.group_size, self.clipping, self.damping = bits, group_size, clipping, damping
        self._hessian: torch.Tensor | None = None

    @torch.no_grad()
    def collect(self, inputs: torch.Tensor) -> None:
        """Accumulate the input Gram matrix used for GPTQ error compensation."""
        rows = inputs.detach().float().reshape(-1, inputs.shape[-1])
        gram = rows.T @ rows
        self._hessian = gram if self._hessian is None else self._hessian.to(gram) + gram

    def quantize(self, weight: torch.Tensor) -> SymmetricQuantizedTensor:
        if weight.ndim != 2:
            raise ValueError("GPTQ expects a two-dimensional linear weight.")
        clipped = weight.float().clamp(-self.clipping, self.clipping)
        maxq = 2 ** (self.bits - 1) - 1
        result = clipped.clone()
        scales = torch.empty_like(clipped)
        hessian = self._hessian
        if hessian is None:
            hessian = torch.eye(weight.shape[1], device=weight.device, dtype=torch.float32)
        else:
            hessian = hessian.to(device=weight.device, dtype=torch.float32)
        hessian = hessian + torch.eye(hessian.shape[0], device=hessian.device) * (
            self.damping * hessian.diagonal().mean().clamp_min(1.0)
        )
        inverse_hessian = torch.linalg.inv(hessian)
        for start in range(0, weight.shape[1], self.group_size):
            stop = min(start + self.group_size, weight.shape[1])
            group = result[:, start:stop]
            scale = group.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / maxq
            for column in range(start, stop):
                quantized = torch.clamp(torch.round(result[:, column] / scale[:, 0]), -maxq - 1, maxq)
                error = (result[:, column] - quantized * scale[:, 0]) / inverse_hessian[column, column]
                result[:, column] = quantized * scale[:, 0]
                if column + 1 < stop:
                    result[:, column + 1:stop] -= error.unsqueeze(1) * inverse_hessian[column, column + 1:stop]
            scales[:, start:stop] = scale
        values = torch.clamp(torch.round(result / scales), -maxq - 1, maxq).to(torch.int8)
        return SymmetricQuantizedTensor(values, scales, self.bits)


class AsymmetricTensorQuantizer:
    """Per-tensor affine fake/reference quantizer for A4 and KV4 tensors."""

    def __init__(self, *, bits: int = 4):
        if not 2 <= bits <= 8:
            raise ValueError("bits must be in [2, 8].")
        self.bits = bits

    def quantize(self, values: torch.Tensor) -> AsymmetricQuantizedTensor:
        minimum, maximum = values.float().amin(), values.float().amax()
        maxq = 2**self.bits - 1
        scale = ((maximum - minimum) / maxq).clamp_min(1e-8)
        zero_point = torch.round(-minimum / scale).clamp(0, maxq)
        quantized = torch.clamp(torch.round(values.float() / scale + zero_point), 0, maxq).to(torch.uint8)
        return AsymmetricQuantizedTensor(quantized, scale, zero_point, self.bits)

    def quantize_dequantize(self, values: torch.Tensor) -> torch.Tensor:
        return self.quantize(values).dequantize(dtype=values.dtype)
