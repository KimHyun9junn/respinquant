"""Exact full-rank ReSpinQuant reparameterization for LLaMA pre-norm decoders."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch
from torch import nn

from .residual import LowRankResidualRotation, approximate_residual_transition


def _orthogonal(dim: int, *, device: torch.device, dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    matrix = torch.randn((dim, dim), generator=generator, device=device, dtype=torch.float32)
    basis, _ = torch.linalg.qr(matrix)
    return basis.to(dtype)


def _require_bias_free_or_transformable(linear: nn.Linear) -> None:
    if not isinstance(linear, nn.Linear):
        raise TypeError(f"Expected nn.Linear, got {type(linear).__name__}.")


@torch.no_grad()
def _fuse_norm_input(linear: nn.Linear, norm_weight: torch.Tensor, basis: torch.Tensor) -> None:
    """Fold ``RMSNorm(gamma)`` and an inverse hidden basis into a projection."""
    _require_bias_free_or_transformable(linear)
    linear.weight.copy_((linear.weight * norm_weight.unsqueeze(0)) @ basis.T)


@torch.no_grad()
def _fuse_output_basis(linear: nn.Linear, basis: torch.Tensor) -> None:
    """Express a linear output in the row-major basis ``x @ basis.T``."""
    _require_bias_free_or_transformable(linear)
    linear.weight.copy_(basis @ linear.weight)
    if linear.bias is not None:
        linear.bias.copy_(basis @ linear.bias)


class ReSpinLlamaDecoderLayer(nn.Module):
    """LLaMA decoder layer whose residual paths use low-rank basis transitions."""

    def __init__(
        self,
        layer: nn.Module,
        attention_transition: LowRankResidualRotation,
        mlp_transition: LowRankResidualRotation,
    ):
        super().__init__()
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.attention_transition = attention_transition
        self.mlp_transition = mlp_transition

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
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.attention_transition(residual) + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return self.mlp_transition(residual) + hidden_states


def _validate_llama(model: nn.Module) -> tuple[nn.Module, int]:
    if getattr(getattr(model, "config", None), "model_type", None) != "llama":
        raise ValueError("This baseline supports only Transformers LLaMA pre-norm models.")
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise ValueError("Expected a LlamaForCausalLM-compatible model layout.")
    hidden_size = model.config.hidden_size
    if not hasattr(model.model, "embed_tokens") or not hasattr(model, "lm_head"):
        raise ValueError("Expected LLaMA embedding and lm_head modules.")
    return model.model, hidden_size


@torch.no_grad()
def _untie_lm_head_for_basis_fusion(model: nn.Module, backbone: nn.Module) -> None:
    """Separate tied input/output weights before their distinct offline fusions.

    The embedding and lm-head start from identical values in tied LLaMA
    checkpoints, but receive different basis/norm fusions.  Sharing their
    parameter after that point would overwrite one of the two transforms.
    """
    if model.lm_head.weight.data_ptr() == backbone.embed_tokens.weight.data_ptr():
        model.lm_head = copy.deepcopy(model.lm_head)
    if hasattr(model, "config"):
        model.config.tie_word_embeddings = False


@torch.no_grad()
def transform_llama_for_respinquant(
    model: nn.Module,
    rank: int,
    *,
    basis_factory: Callable[[int, int, torch.device, torch.dtype], torch.Tensor] | None = None,
) -> nn.Module:
    """Transform a LLaMA model in place into a ReSpinQuant residual-basis model.

    A rank equal to hidden size is an exact reparameterization. Smaller ranks
    activate the paper's residual transition approximation and are intentionally
    approximate before W4 quantization is introduced.
    """
    backbone, hidden_size = _validate_llama(model)
    if not 0 <= rank <= hidden_size:
        raise ValueError(f"rank must be in [0, {hidden_size}], got {rank}.")
    _untie_lm_head_for_basis_fusion(model, backbone)
    embed_weight = backbone.embed_tokens.weight
    device, dtype = embed_weight.device, embed_weight.dtype
    if basis_factory is None:
        basis_factory = lambda dim, seed, dev, data_type: _orthogonal(
            dim, device=dev, dtype=data_type, seed=seed
        )

    def next_basis(seed: int) -> torch.Tensor:
        basis = basis_factory(hidden_size, seed, device, dtype)
        if basis.shape != (hidden_size, hidden_size):
            raise ValueError("basis_factory returned an incompatible matrix.")
        return basis

    current_basis = next_basis(1)
    backbone.embed_tokens.weight.copy_(backbone.embed_tokens.weight @ current_basis.T)

    for index, layer in enumerate(backbone.layers):
        attention_output_basis = next_basis(2 * index + 2)
        mlp_output_basis = next_basis(2 * index + 3)
        norm_weight = layer.input_layernorm.weight.detach().clone()
        for projection in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
            _fuse_norm_input(projection, norm_weight, current_basis)
        layer.input_layernorm.weight.fill_(1)
        _fuse_output_basis(layer.self_attn.o_proj, attention_output_basis)

        post_norm_weight = layer.post_attention_layernorm.weight.detach().clone()
        for projection in (layer.mlp.gate_proj, layer.mlp.up_proj):
            _fuse_norm_input(projection, post_norm_weight, attention_output_basis)
        layer.post_attention_layernorm.weight.fill_(1)
        _fuse_output_basis(layer.mlp.down_proj, mlp_output_basis)

        attention_transition = LowRankResidualRotation(
            approximate_residual_transition(current_basis, attention_output_basis, rank)
        )
        mlp_transition = LowRankResidualRotation(
            approximate_residual_transition(attention_output_basis, mlp_output_basis, rank)
        )
        backbone.layers[index] = ReSpinLlamaDecoderLayer(layer, attention_transition, mlp_transition)
        current_basis = mlp_output_basis

    final_norm_weight = backbone.norm.weight.detach().clone()
    _fuse_norm_input(model.lm_head, final_norm_weight, current_basis)
    backbone.norm.weight.fill_(1)
    model.respinquant_residual_rank = rank
    return model
