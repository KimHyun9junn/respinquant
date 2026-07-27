"""Small, deterministic causal-language-model evaluation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Iterable

import torch
import torch.nn.functional as functional
from torch import nn


@dataclass(frozen=True)
class CausalLMEvaluation:
    cross_entropy: float
    perplexity: float
    token_count: int


@torch.no_grad()
def evaluate_token_batches(model: nn.Module, batches: Iterable[torch.Tensor]) -> CausalLMEvaluation:
    """Evaluate next-token cross entropy without padding or distributed state."""
    total_nll = 0.0
    token_count = 0
    device = next(model.parameters()).device
    for tokens in batches:
        tokens = tokens.to(device)
        if tokens.ndim != 2 or tokens.shape[1] < 2:
            raise ValueError("Each token batch must have shape [batch, sequence >= 2].")
        logits = model(tokens, use_cache=False).logits[:, :-1].float()
        labels = tokens[:, 1:]
        total_nll += float(functional.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), reduction="sum"
        ).cpu())
        token_count += labels.numel()
    if token_count == 0:
        raise ValueError("No evaluation tokens were provided.")
    cross_entropy = total_nll / token_count
    return CausalLMEvaluation(cross_entropy, math.exp(cross_entropy), token_count)
