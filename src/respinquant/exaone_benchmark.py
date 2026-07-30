"""Streaming-ready diagnostics for EXAONE post-norm ReSpin edge admission."""

from __future__ import annotations

from collections.abc import Mapping

import torch

from .exaone_adapter import ExaoneEdgeState, profile_post_norm_edge


def representative_layers(num_hidden_layers: int) -> tuple[int, ...]:
    """Return deterministic first/middle/last layers for a bridge feasibility pass."""
    if num_hidden_layers < 1:
        raise ValueError("num_hidden_layers must be positive.")
    candidates = (0, num_hidden_layers // 4, num_hidden_layers // 2, num_hidden_layers - 1)
    return tuple(dict.fromkeys(candidates))


def _json_diagnostic(diagnostic) -> dict[str, float | int | bool]:
    return {
        "residual_rank": diagnostic.residual_rank,
        "bridge_rank": diagnostic.bridge_rank,
        "total_rank": diagnostic.total_rank,
        "admitted": diagnostic.admitted,
        "bridge_energy": diagnostic.bridge_energy,
    }


def summarize_edge_profiles(
    states: Mapping[int, ExaoneEdgeState],
    gammas: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
    *,
    residual_rank: int = 32,
    latency_rank_budget: int = 32,
) -> dict:
    """Make a JSON-safe admission report for representative EXAONE layers."""
    layers = {}
    for index, state in states.items():
        attention_gamma, mlp_gamma = gammas[index]
        attention = profile_post_norm_edge(
            state.attention_branch_rotation, state.attention_basis, attention_gamma,
            residual_rank=residual_rank, latency_rank_budget=latency_rank_budget,
        )
        mlp = profile_post_norm_edge(
            state.mlp_branch_rotation, state.output_basis, mlp_gamma,
            residual_rank=residual_rank, latency_rank_budget=latency_rank_budget,
        )
        layers[str(index)] = {"attention": _json_diagnostic(attention), "mlp": _json_diagnostic(mlp)}
    return {"residual_rank": residual_rank, "latency_rank_budget": latency_rank_budget, "layers": layers}
