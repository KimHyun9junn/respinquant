"""Differentiable paper-path LLaMA rotation calibration."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional

from .rotations import CayleySGD, PaperRotationState, cosine_learning_rate


def _unit_rms_norm(values: torch.Tensor, epsilon: float) -> torch.Tensor:
    variance = values.float().square().mean(dim=-1, keepdim=True)
    return values * torch.rsqrt(variance + epsilon).to(values.dtype)


def _matrix(rotation, reference: torch.Tensor) -> torch.Tensor:
    return rotation.matrix().to(device=reference.device, dtype=reference.dtype)


def _input_weight(weight: torch.Tensor, gamma: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return (weight * gamma.unsqueeze(0)) @ basis.T


def _output_weight(weight: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return basis @ weight


def _per_head_rotation(rotation: torch.Tensor, head_count: int) -> torch.Tensor:
    return torch.kron(torch.eye(head_count, device=rotation.device, dtype=rotation.dtype), rotation)


class _RotatedEmbedding(nn.Module):
    def __init__(self, embedding: nn.Embedding, state: PaperRotationState):
        super().__init__()
        self.embedding = embedding
        self.state = state

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        values = self.embedding(input_ids)
        return values @ _matrix(self.state.r1, values).T


class _DynamicPaperLayer(nn.Module):
    def __init__(
        self, layer: nn.Module, state: PaperRotationState, mlp_output_state: PaperRotationState
    ):
        super().__init__()
        self.layer = layer
        self.state = state
        self.mlp_output_state = mlp_output_state
        self.register_buffer("input_gamma", layer.input_layernorm.weight.detach().clone())
        self.register_buffer("post_gamma", layer.post_attention_layernorm.weight.detach().clone())
        self.input_epsilon = layer.input_layernorm.variance_epsilon
        self.post_epsilon = layer.post_attention_layernorm.variance_epsilon

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        r1 = _matrix(self.state.r1, hidden_states)
        r2 = _matrix(self.state.r2, hidden_states)
        mlp_output_basis = _matrix(self.mlp_output_state.r1, hidden_states)
        r3 = _matrix(self.state.r3, hidden_states)
        normalized = _unit_rms_norm(hidden_states, self.input_epsilon)
        attention = self.layer.self_attn
        value_rotation = _per_head_rotation(r3, attention.v_proj.out_features // r3.shape[0])
        output_rotation = _per_head_rotation(r3, attention.o_proj.in_features // r3.shape[0])
        parameters = {
            "q_proj.weight": _input_weight(attention.q_proj.weight, self.input_gamma, r1),
            "k_proj.weight": _input_weight(attention.k_proj.weight, self.input_gamma, r1),
            "v_proj.weight": value_rotation @ _input_weight(attention.v_proj.weight, self.input_gamma, r1),
            "o_proj.weight": _output_weight(attention.o_proj.weight @ output_rotation.T, r2),
        }
        if attention.o_proj.bias is not None:
            parameters["o_proj.bias"] = r2 @ attention.o_proj.bias
        attention_output, _ = functional_call(
            attention, parameters, (), {"hidden_states": normalized, **kwargs}, strict=False
        )
        hidden_states = hidden_states @ r1 @ r2.T + attention_output

        normalized = _unit_rms_norm(hidden_states, self.post_epsilon)
        mlp = self.layer.mlp
        parameters = {
            "gate_proj.weight": _input_weight(mlp.gate_proj.weight, self.post_gamma, r2),
            "up_proj.weight": _input_weight(mlp.up_proj.weight, self.post_gamma, r2),
            "down_proj.weight": _output_weight(mlp.down_proj.weight, mlp_output_basis),
        }
        if mlp.down_proj.bias is not None:
            parameters["down_proj.bias"] = mlp_output_basis @ mlp.down_proj.bias
        mlp_output = functional_call(mlp, parameters, (normalized,), strict=False)
        return hidden_states @ r2 @ mlp_output_basis.T + mlp_output


class _UnitNorm(nn.Module):
    def __init__(self, epsilon: float):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return _unit_rms_norm(values, self.epsilon)


class _DynamicLMHead(nn.Module):
    def __init__(self, head: nn.Linear, gamma: torch.Tensor, state: PaperRotationState):
        super().__init__()
        self.head, self.state = head, state
        self.register_buffer("gamma", gamma.detach().clone())

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        basis = _matrix(self.state.r1, values)
        return functional.linear(values, _input_weight(self.head.weight, self.gamma, basis), self.head.bias)


@dataclass(frozen=True)
class PaperCalibrationConfig:
    steps: int = 100
    learning_rate: float = 15.0
    seed: int = 0


@dataclass(frozen=True)
class PaperCalibrationReport:
    losses: tuple[float, ...]
    rotations: tuple[PaperRotationState, ...]
    learning_rates: tuple[float, ...]


def _prepare_student(model: nn.Module) -> tuple[nn.Module, tuple[PaperRotationState, ...]]:
    if getattr(model.config, "model_type", None) != "llama":
        raise ValueError("Paper calibration supports only LLaMA models.")
    device = model.model.embed_tokens.weight.device
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    states = tuple(
        PaperRotationState(model.config.hidden_size, device=device, attention_head_dim=head_dim)
        for _ in model.model.layers
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.model.embed_tokens = _RotatedEmbedding(model.model.embed_tokens, states[0])
    model.model.layers = nn.ModuleList(
        _DynamicPaperLayer(layer, state, states[min(index + 1, len(states) - 1)])
        for index, (layer, state) in enumerate(zip(model.model.layers, states, strict=True))
    )
    final_norm = model.model.norm
    model.model.norm = _UnitNorm(final_norm.variance_epsilon)
    model.lm_head = _DynamicLMHead(model.lm_head, final_norm.weight.detach().clone(), states[-1])
    return model, states


def calibrate_paper_llama(
    model: nn.Module, token_batches: list[torch.Tensor], config: PaperCalibrationConfig | None = None
) -> PaperCalibrationReport:
    """Optimize R1/R2/R3 through per-forward functional fused weights using CE."""
    config = PaperCalibrationConfig() if config is None else config
    if not token_batches or config.steps < 1 or config.learning_rate <= 0:
        raise ValueError("token_batches must be non-empty; steps and learning_rate must be positive.")
    student, states = _prepare_student(model.eval())
    optimizer = CayleySGD([p for state in states for p in state.parameters()], lr=config.learning_rate)
    device = next(student.parameters()).device
    losses, learning_rates = [], []
    for step in range(config.steps):
        learning_rate = cosine_learning_rate(step, config.steps, config.learning_rate)
        optimizer.param_groups[0]["lr"] = learning_rate
        tokens = token_batches[(step + config.seed) % len(token_batches)].to(device)
        with torch.no_grad():
            labels = tokens[:, 1:]
        logits = student(tokens, use_cache=False).logits[:, :-1].float()
        loss = functional.cross_entropy(logits.flatten(0, 1), labels.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        learning_rates.append(learning_rate)
    return PaperCalibrationReport(tuple(losses), states, tuple(learning_rates))
