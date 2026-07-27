"""EXAONE-4.5-specific ReSpinQuant planning metadata.

This module intentionally does not mutate a Hugging Face model yet.  It makes
the architectural contract explicit before the calibration loop is introduced:
each decoder layer has an attention residual transition and an MLP residual
transition, while the four W4 target projections keep vLLM-compatible names.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


TARGET_PROJECTIONS = ("qkv_proj", "o_proj", "gate_up_proj", "down_proj")


@dataclass(frozen=True)
class ResidualEdge:
    layer: int
    branch: str
    input_basis: str
    output_basis: str


@dataclass(frozen=True)
class ExaoneReSpinPlan:
    hidden_size: int
    num_hidden_layers: int
    residual_rank: int
    edges: tuple[ResidualEdge, ...]

    def export_metadata(self) -> dict:
        return {
            "format_version": 1,
            "quant_method": "respinquant",
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "residual_rank": self.residual_rank,
            "target_projections": list(TARGET_PROJECTIONS),
            "residual_edges": [asdict(edge) for edge in self.edges],
        }


def build_exaone_plan(hidden_size: int, num_hidden_layers: int, residual_rank: int) -> ExaoneReSpinPlan:
    if hidden_size <= 0 or num_hidden_layers <= 0:
        raise ValueError("EXAONE dimensions must be positive.")
    if not 0 <= residual_rank <= hidden_size:
        raise ValueError("residual_rank must be in [0, hidden_size].")
    edges = []
    for layer in range(num_hidden_layers):
        edges.extend(
            (
                ResidualEdge(layer, "attention", f"layer{layer}.attn_in", f"layer{layer}.attn_out"),
                ResidualEdge(layer, "mlp", f"layer{layer}.mlp_in", f"layer{layer}.mlp_out"),
            )
        )
    return ExaoneReSpinPlan(hidden_size, num_hidden_layers, residual_rank, tuple(edges))

