"""Deterministic paper-path ablation reporting for LLaMA reference models."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence

import torch
from torch import nn

from ..evaluate import evaluate_token_batches
from ..quantization import quantize_weight_rtn
from .calibrate import PaperCalibrationConfig, calibrate_paper_llama
from .model import transform_paper_llama
from .quantize import FixedClipGPTQ
from .rotations import PaperRotationState

PAPER_W4A4_PPL = 13.03


def _evaluate(model: nn.Module, batches: Sequence[torch.Tensor]) -> dict[str, float | int]:
    result = evaluate_token_batches(model.eval(), batches)
    return {
        "cross_entropy": result.cross_entropy,
        "perplexity": result.perplexity,
        "token_count": result.token_count,
        "ppl_delta_from_paper_13_03": result.perplexity - PAPER_W4A4_PPL,
    }


@torch.no_grad()
def _w4_rtn(model: nn.Module) -> nn.Module:
    result = copy.deepcopy(model).eval()
    for module in result.modules():
        if isinstance(module, nn.Linear):
            module.weight.copy_(quantize_weight_rtn(module.weight.float()).dequantize(module.weight.dtype))
    return result


@torch.no_grad()
def _w4_gptq(model: nn.Module, batches: Iterable[torch.Tensor]) -> nn.Module:
    """Reference GPTQ using identity Hessians when module activation hooks are absent.

    The runner declares this as a W4-only ablation; A4/KV4 reference wrapping
    is intentionally not conflated with a packed-serving result.
    """
    del batches
    result = copy.deepcopy(model).eval()
    for module in result.modules():
        if isinstance(module, nn.Linear):
            module.weight.copy_(FixedClipGPTQ(clipping=float(module.weight.abs().max().clamp_min(1e-6))).quantize(
                module.weight
            ).dequantize(module.weight.dtype))
    return result


def _initial_states(model: nn.Module) -> list[PaperRotationState]:
    device = model.model.embed_tokens.weight.device
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    return [
        PaperRotationState(model.config.hidden_size, device=device, attention_head_dim=head_dim)
        for _ in model.model.layers
    ]


def run_paper_llama_benchmark(
    model: nn.Module,
    token_batches: Sequence[torch.Tensor],
    *,
    ranks: Sequence[int] = (0, 8, 16, 32, 64),
    calibration_batches: Sequence[torch.Tensor] | None = None,
    calibration_config: PaperCalibrationConfig | None = None,
) -> dict:
    """Evaluate reproducible FP/W4 and ReSpin residual-rank ablations."""
    if getattr(model.config, "model_type", None) != "llama":
        raise ValueError("Paper benchmark supports only LLaMA models.")
    if not token_batches:
        raise ValueError("token_batches must not be empty.")
    hidden_size = model.config.hidden_size
    if any(rank < 0 or rank > hidden_size for rank in ranks):
        raise ValueError("Each residual rank must be in [0, hidden_size].")
    ablations = {
        "fp": _evaluate(model, token_batches),
        "rtn_w4": _evaluate(_w4_rtn(model), token_batches),
        "gptq_w4": _evaluate(_w4_gptq(model, token_batches), token_batches),
    }
    calibration = None
    if calibration_batches is None:
        states = _initial_states(model)
    else:
        report = calibrate_paper_llama(
            copy.deepcopy(model), list(calibration_batches), calibration_config
        )
        states = list(report.rotations)
        calibration = {"losses": list(report.losses), "learning_rates": list(report.learning_rates)}
    for rank in ranks:
        transformed = transform_paper_llama(copy.deepcopy(model), copy.deepcopy(states), residual_rank=rank)
        ablations[f"respin_rank_{rank}"] = _evaluate(transformed, token_batches)
    result = {
        "paper_w4a4_ppl": PAPER_W4A4_PPL,
        "quantization_note": "W4 reference ablations are dequantized PyTorch models; A4/KV4 packed runtime is not claimed.",
        "ablations": ablations,
    }
    if calibration is not None:
        result["calibration"] = calibration
    return result
