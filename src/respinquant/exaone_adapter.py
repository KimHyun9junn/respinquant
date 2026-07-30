"""Post-norm bridge primitives for the EXAONE-4.5 ReSpinQuant adapter."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional

from .paper_llama.quantize import AsymmetricTensorQuantizer, FixedClipGPTQ
from .rotations import LearnableOrthogonalRotation, common_orthogonal_initializer


def unit_rms(values: torch.Tensor, epsilon: float = 1e-5) -> torch.Tensor:
    """RMS normalization without EXAONE's learned per-channel scale."""
    variance = values.float().square().mean(dim=-1, keepdim=True)
    return values * torch.rsqrt(variance + epsilon).to(values.dtype)


@dataclass(frozen=True)
class PostNormBridge:
    """Training-time dense map restoring a scaled post-norm output basis."""

    matrix: torch.Tensor

    @classmethod
    def from_rotations(
        cls, gamma: torch.Tensor, branch_rotation: torch.Tensor, output_basis: torch.Tensor
    ) -> PostNormBridge:
        if gamma.ndim != 1:
            raise ValueError("gamma must be one-dimensional.")
        dim = gamma.numel()
        if branch_rotation.shape != (dim, dim) or output_basis.shape != (dim, dim):
            raise ValueError("Rotations must match gamma's hidden dimension.")
        if not torch.all(gamma != 0):
            raise ValueError("Post-norm bridge requires nonzero RMSNorm scales.")
        gamma = gamma.to(device=branch_rotation.device, dtype=branch_rotation.dtype)
        output_basis = output_basis.to(device=branch_rotation.device, dtype=branch_rotation.dtype)
        return cls(branch_rotation @ torch.diag(gamma) @ output_basis.T)

    def __call__(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self.matrix.to(device=values.device, dtype=values.dtype)


class PostNormBridgeModule(nn.Module):
    """Module wrapper used by later decoder-layer adapters."""

    def __init__(self, bridge: PostNormBridge):
        super().__init__()
        self.register_buffer("matrix", bridge.matrix)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values @ self.matrix.to(dtype=values.dtype)


@dataclass(frozen=True)
class ExaoneEdgeState:
    input_basis: torch.Tensor
    attention_basis: torch.Tensor
    output_basis: torch.Tensor
    attention_branch_rotation: torch.Tensor
    mlp_branch_rotation: torch.Tensor


@dataclass(frozen=True)
class PostNormEdgeDiagnostics:
    residual_rank: int
    bridge_rank: int
    total_rank: int
    admitted: bool
    bridge_energy: float


@torch.no_grad()
def profile_post_norm_edge(
    branch_rotation: torch.Tensor,
    output_basis: torch.Tensor,
    gamma: torch.Tensor,
    *,
    residual_rank: int,
    latency_rank_budget: int = 32,
    tolerance: float = 1e-6,
) -> PostNormEdgeDiagnostics:
    """Measure the non-diagonal bridge needed after EXAONE's native RMS scale.

    The existing diagonal ``gamma`` scale remains in RMSNorm.  Only
    ``D^-1 R D B.T - I`` needs a new low-rank runtime correction.
    """
    dim = gamma.numel()
    if branch_rotation.shape != (dim, dim) or output_basis.shape != (dim, dim):
        raise ValueError("Bridge rotations must match gamma.")
    if not 0 <= residual_rank <= latency_rank_budget or torch.any(gamma == 0):
        raise ValueError("Invalid residual rank, latency budget, or RMSNorm scale.")
    diagonal = torch.diag(gamma.float())
    bridge = torch.linalg.solve(diagonal, branch_rotation.float() @ diagonal @ output_basis.float().T)
    singular_values = torch.linalg.svdvals(bridge - torch.eye(dim, device=bridge.device))
    bridge_rank = int((singular_values > tolerance * singular_values[:1].clamp_min(1.0)).sum())
    total_rank = residual_rank + bridge_rank
    return PostNormEdgeDiagnostics(
        residual_rank, bridge_rank, total_rank, total_rank <= latency_rank_budget,
        float(singular_values.square().sum()),
    )


def _input_fused(weight: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    return weight @ basis.to(device=weight.device, dtype=weight.dtype).T


@torch.no_grad()
def fuse_exaone_attention_internal_rotation(attention: nn.Module, rotation: torch.Tensor) -> nn.Module:
    """Fuse a per-head V→O rotation without touching EXAONE residual bases."""
    result = copy.deepcopy(attention)
    head_dim = result.head_dim
    if rotation.shape != (head_dim, head_dim):
        raise ValueError("Internal rotation must match EXAONE attention head dimension.")
    rotation = rotation.to(device=result.v_proj.weight.device, dtype=result.v_proj.weight.dtype).contiguous()
    value_rotation = torch.kron(
        torch.eye(result.v_proj.out_features // head_dim, device=rotation.device, dtype=rotation.dtype), rotation
    )
    output_rotation = torch.kron(
        torch.eye(result.o_proj.in_features // head_dim, device=rotation.device, dtype=rotation.dtype), rotation
    )
    result.v_proj.weight.copy_(value_rotation @ result.v_proj.weight)
    result.o_proj.weight.copy_(result.o_proj.weight @ output_rotation.T)
    return result


@torch.no_grad()
def quantize_exaone_layer_w4a4(layer: nn.Module, *, clipping: float = 1.0) -> nn.Module:
    """Return a dequantized W4A4 reference layer for correctness/PPL runs."""
    result = copy.deepcopy(layer).eval()
    for module in result.modules():
        if isinstance(module, nn.Linear):
            quantized = FixedClipGPTQ(clipping=max(clipping, float(module.weight.abs().max()))).quantize(module.weight)
            module.weight.copy_(quantized.dequantize(module.weight.dtype))
    quantizer = AsymmetricTensorQuantizer(bits=4)
    for module in result.modules():
        if isinstance(module, nn.Linear):
            original = module.forward
            module.forward = lambda values, _original=original: _original(quantizer.quantize_dequantize(values))
    return result


class ReSpinExaoneDecoderLayer(nn.Module):
    """Exact full-rank post-norm EXAONE adapter used before rank admission."""

    def __init__(self, layer: nn.Module, state: ExaoneEdgeState):
        super().__init__()
        self.layer = layer
        self.state = state
        self.register_buffer("attention_gamma", layer.post_attention_layernorm.weight.detach().clone())
        self.register_buffer("mlp_gamma", layer.post_feedforward_layernorm.weight.detach().clone())
        self.attention_epsilon = layer.post_attention_layernorm.variance_epsilon
        self.mlp_epsilon = layer.post_feedforward_layernorm.variance_epsilon

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        state = self.state
        attention = self.layer.self_attn
        attn_params = {
            "q_proj.weight": _input_fused(attention.q_proj.weight, state.input_basis),
            "k_proj.weight": _input_fused(attention.k_proj.weight, state.input_basis),
            "v_proj.weight": _input_fused(attention.v_proj.weight, state.input_basis),
            "o_proj.weight": state.attention_branch_rotation.to(
                device=attention.o_proj.weight.device, dtype=attention.o_proj.weight.dtype
            ) @ attention.o_proj.weight,
        }
        attention_output, _ = functional_call(
            attention, attn_params, (), {"hidden_states": hidden_states, **kwargs}, strict=False
        )
        attention_bridge = PostNormBridge.from_rotations(
            self.attention_gamma, state.attention_branch_rotation, state.attention_basis
        )
        attention_output = attention_bridge(unit_rms(attention_output, self.attention_epsilon))
        input_basis = state.input_basis.to(device=hidden_states.device, dtype=hidden_states.dtype)
        attention_basis = state.attention_basis.to(device=hidden_states.device, dtype=hidden_states.dtype)
        residual = hidden_states @ input_basis @ attention_basis.T
        hidden_states = residual + attention_output

        mlp = self.layer.mlp
        mlp_params = {
            "gate_proj.weight": _input_fused(mlp.gate_proj.weight, state.attention_basis),
            "up_proj.weight": _input_fused(mlp.up_proj.weight, state.attention_basis),
            "down_proj.weight": state.mlp_branch_rotation.to(
                device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype
            ) @ mlp.down_proj.weight,
        }
        mlp_output = functional_call(mlp, mlp_params, (hidden_states,), strict=False)
        mlp_bridge = PostNormBridge.from_rotations(
            self.mlp_gamma, state.mlp_branch_rotation, state.output_basis
        )
        mlp_output = mlp_bridge(unit_rms(mlp_output, self.mlp_epsilon))
        output_basis = state.output_basis.to(device=hidden_states.device, dtype=hidden_states.dtype)
        residual = hidden_states @ attention_basis @ output_basis.T
        return residual + mlp_output


@dataclass(frozen=True)
class ExaoneLayerCalibrationConfig:
    steps: int = 100
    learning_rate: float = 5e-3


@dataclass(frozen=True)
class ExaoneLayerCalibrationReport:
    losses: tuple[float, ...]
    state: ExaoneEdgeState


class _TrainableExaoneLayer(nn.Module):
    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        dim = layer.self_attn.q_proj.in_features
        initial = common_orthogonal_initializer(dim, device=layer.self_attn.q_proj.weight.device)
        self.input = LearnableOrthogonalRotation(dim, initial=initial.clone())
        self.attention = LearnableOrthogonalRotation(dim, initial=initial.clone())
        self.output = LearnableOrthogonalRotation(dim, initial=initial.clone())
        self.attention_branch = LearnableOrthogonalRotation(dim, initial=initial.clone())
        self.mlp_branch = LearnableOrthogonalRotation(dim, initial=initial.clone())

    def state(self) -> ExaoneEdgeState:
        return ExaoneEdgeState(
            self.input.matrix(), self.attention.matrix(), self.output.matrix(),
            self.attention_branch.matrix(), self.mlp_branch.matrix(),
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return ReSpinExaoneDecoderLayer(self.layer, self.state())(hidden_states, **kwargs)


def calibrate_exaone_decoder_layer(
    layer: nn.Module,
    calibration_batches: list[tuple[torch.Tensor, dict]],
    config: ExaoneLayerCalibrationConfig,
) -> ExaoneLayerCalibrationReport:
    """Optimize one EXAONE layer at a time against its frozen FP output."""
    if not calibration_batches or config.steps < 1 or config.learning_rate <= 0:
        raise ValueError("Calibration batches, steps, and learning rate must be positive.")
    teacher = copy.deepcopy(layer).eval()
    for parameter in layer.parameters():
        parameter.requires_grad_(False)
    student = _TrainableExaoneLayer(layer.eval())
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)
    losses = []
    for step in range(config.steps):
        hidden_states, kwargs = calibration_batches[step % len(calibration_batches)]
        with torch.no_grad():
            target = teacher(hidden_states, **kwargs)
        input_basis = student.input.matrix().to(hidden_states)
        output_basis = student.output.matrix().to(hidden_states)
        prediction = student(hidden_states @ input_basis.T, **kwargs)
        loss = functional.mse_loss(prediction @ output_basis, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    state = student.state()
    frozen = ExaoneEdgeState(*(tensor.detach().clone() for tensor in state.__dict__.values()))
    return ExaoneLayerCalibrationReport(tuple(losses), frozen)
