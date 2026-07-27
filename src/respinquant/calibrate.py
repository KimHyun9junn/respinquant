"""Differentiable fake-W4 calibration for the LLaMA ReSpinQuant baseline."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional

from .rotations import LearnableOrthogonalRotation, common_orthogonal_initializer


def _basis_like(basis: LearnableOrthogonalRotation, reference: torch.Tensor) -> torch.Tensor:
    """Evaluate FP32 rotation parameters in the surrounding model's dtype."""
    return basis.matrix().to(device=reference.device, dtype=reference.dtype)


def _unit_rms_norm(x: torch.Tensor, epsilon: float) -> torch.Tensor:
    variance = x.float().square().mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + epsilon).to(x.dtype)


def _fake_w4(weight: torch.Tensor) -> torch.Tensor:
    maxq = 7
    scale = weight.detach().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / maxq
    scaled = weight / scale
    rounded = (torch.round(scaled) - scaled).detach() + scaled
    clamped = torch.clamp(rounded, -8, 7)
    return clamped * scale


def _input_fused_weight(weight: torch.Tensor, gamma: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return _fake_w4((weight * gamma.unsqueeze(0)) @ basis.T)


def _output_fused_weight(weight: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return _fake_w4(basis @ weight)


class _RotatedEmbedding(nn.Module):
    def __init__(self, embedding: nn.Embedding, basis: LearnableOrthogonalRotation):
        super().__init__()
        self.embedding, self.basis = embedding, basis

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(input_ids)
        return embeddings @ _basis_like(self.basis, embeddings).T


class _UnitRMSNorm(nn.Module):
    def __init__(self, epsilon: float):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return _unit_rms_norm(hidden_states, self.epsilon)


class _DynamicLlamaLayer(nn.Module):
    def __init__(
        self,
        layer: nn.Module,
        basis_in: LearnableOrthogonalRotation,
        basis_attention: LearnableOrthogonalRotation,
        basis_mlp: LearnableOrthogonalRotation,
    ):
        super().__init__()
        self.layer = layer
        self.basis_in = basis_in
        self.basis_attention = basis_attention
        self.basis_mlp = basis_mlp
        self.register_buffer("input_gamma", layer.input_layernorm.weight.detach().clone())
        self.register_buffer("post_attention_gamma", layer.post_attention_layernorm.weight.detach().clone())
        self.input_epsilon = layer.input_layernorm.variance_epsilon
        self.post_attention_epsilon = layer.post_attention_layernorm.variance_epsilon

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values=None,
        use_cache: bool | None = False,
        position_embeddings=None,
        **kwargs,
    ) -> torch.Tensor:
        input_basis = _basis_like(self.basis_in, hidden_states)
        attention_basis = _basis_like(self.basis_attention, hidden_states)
        mlp_basis = _basis_like(self.basis_mlp, hidden_states)

        normalized = _unit_rms_norm(hidden_states, self.input_epsilon)
        attn_params = {
            "q_proj.weight": _input_fused_weight(self.layer.self_attn.q_proj.weight, self.input_gamma, input_basis),
            "k_proj.weight": _input_fused_weight(self.layer.self_attn.k_proj.weight, self.input_gamma, input_basis),
            "v_proj.weight": _input_fused_weight(self.layer.self_attn.v_proj.weight, self.input_gamma, input_basis),
            "o_proj.weight": _output_fused_weight(self.layer.self_attn.o_proj.weight, attention_basis),
        }
        if self.layer.self_attn.o_proj.bias is not None:
            attn_params["o_proj.bias"] = attention_basis @ self.layer.self_attn.o_proj.bias
        attention_output, _ = functional_call(
            self.layer.self_attn,
            attn_params,
            (),
            {
                "hidden_states": normalized,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "position_embeddings": position_embeddings,
                **kwargs,
            },
            strict=False,
        )
        hidden_states = hidden_states @ input_basis @ attention_basis.T + attention_output

        normalized = _unit_rms_norm(hidden_states, self.post_attention_epsilon)
        mlp_params = {
            "gate_proj.weight": _input_fused_weight(self.layer.mlp.gate_proj.weight, self.post_attention_gamma, attention_basis),
            "up_proj.weight": _input_fused_weight(self.layer.mlp.up_proj.weight, self.post_attention_gamma, attention_basis),
            "down_proj.weight": _output_fused_weight(self.layer.mlp.down_proj.weight, mlp_basis),
        }
        if self.layer.mlp.down_proj.bias is not None:
            mlp_params["down_proj.bias"] = mlp_basis @ self.layer.mlp.down_proj.bias
        mlp_output = functional_call(self.layer.mlp, mlp_params, (normalized,), strict=False)
        return hidden_states @ attention_basis @ mlp_basis.T + mlp_output


class _DynamicLMHead(nn.Module):
    def __init__(self, head: nn.Linear, gamma: torch.Tensor, basis: LearnableOrthogonalRotation):
        super().__init__()
        self.head, self.basis = head, basis
        self.register_buffer("gamma", gamma.detach().clone())

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        basis = _basis_like(self.basis, self.head.weight)
        weight = _input_fused_weight(self.head.weight, self.gamma, basis)
        return functional.linear(hidden_states, weight, self.head.bias)


@dataclass(frozen=True)
class CalibrationReport:
    losses: tuple[float, ...]
    rotation_matrices: tuple[torch.Tensor, ...]
    model: nn.Module


def _prepare_student(model: nn.Module) -> tuple[nn.Module, tuple[LearnableOrthogonalRotation, ...]]:
    if getattr(model.config, "model_type", None) != "llama":
        raise ValueError("Calibration baseline supports only LLaMA models.")
    hidden_size = model.config.hidden_size
    device = model.model.embed_tokens.weight.device
    initial = common_orthogonal_initializer(hidden_size, device=device, dtype=torch.float32)
    bases: list[LearnableOrthogonalRotation] = [
        LearnableOrthogonalRotation(hidden_size, initial=initial.clone())
        for _ in range(1 + 2 * len(model.model.layers))
    ]
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.model.embed_tokens = _RotatedEmbedding(model.model.embed_tokens, bases[0])
    dynamic_layers = []
    for index, layer in enumerate(model.model.layers):
        dynamic_layers.append(_DynamicLlamaLayer(layer, bases[2 * index], bases[2 * index + 1], bases[2 * index + 2]))
    model.model.layers = nn.ModuleList(dynamic_layers)
    final_gamma = model.model.norm.weight.detach().clone()
    final_epsilon = model.model.norm.variance_epsilon
    model.model.norm = _UnitRMSNorm(final_epsilon)
    model.lm_head = _DynamicLMHead(model.lm_head, final_gamma, bases[-1])
    return model, tuple(bases)


def calibrate_llama_rotations(
    model: nn.Module,
    token_batches: list[torch.Tensor],
    *,
    rank: int,
    steps: int,
    learning_rate: float,
) -> CalibrationReport:
    """Optimize dense LLaMA bases with teacher-logit KL and fake W4 projections.

    ``rank`` is validated here but applied during the later offline export. The
    calibration graph keeps exact dense residual transitions so gradients are
    not corrupted by an SVD/polar projection at every optimization step.
    """
    if not token_batches or steps < 1 or learning_rate <= 0:
        raise ValueError("token_batches must be non-empty; steps and learning_rate must be positive.")
    if not 0 <= rank <= model.config.hidden_size:
        raise ValueError("rank must be in [0, hidden_size].")
    teacher = copy.deepcopy(model).eval()
    student, bases = _prepare_student(model.eval())
    optimizer = torch.optim.AdamW([parameter for basis in bases for parameter in basis.parameters()], lr=learning_rate)
    losses = []
    for step in range(steps):
        tokens = token_batches[step % len(token_batches)].to(next(student.parameters()).device)
        with torch.no_grad():
            teacher_logits = teacher(tokens, use_cache=False).logits
        student_logits = student(tokens, use_cache=False).logits
        loss = functional.kl_div(
            functional.log_softmax(student_logits, dim=-1),
            functional.softmax(teacher_logits, dim=-1),
            reduction="batchmean",
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return CalibrationReport(
        losses=tuple(losses),
        rotation_matrices=tuple(basis.matrix().detach().clone() for basis in bases),
        model=student,
    )
