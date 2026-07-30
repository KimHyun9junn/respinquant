"""Streaming capture and calibration for EXAONE-4.5 text decoder layers."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch.nn import functional
from transformers import AutoConfig, AutoTokenizer
from transformers.models.exaone4.modeling_exaone4 import Exaone4DecoderLayer, Exaone4RotaryEmbedding

from .exaone_adapter import (
    ExaoneLayerCalibrationConfig,
    calibrate_exaone_decoder_layer,
    fuse_exaone_attention_internal_rotation,
    quantize_exaone_layer_w4a4,
)
from .exaone_benchmark import representative_layers, summarize_edge_profiles
from .rotations import hadamard_matrix


def _snapshot_file(repo: str, name: str) -> Path:
    return Path(hf_hub_download(repo, name))


def _load_prefixed_state(repo: str, index: dict, prefix: str) -> dict[str, torch.Tensor]:
    selected = {key: shard for key, shard in index["weight_map"].items() if key.startswith(prefix)}
    state = {}
    for key, shard in selected.items():
        with safe_open(_snapshot_file(repo, shard), framework="pt", device="cpu") as handle:
            state[key.removeprefix(prefix)] = handle.get_tensor(key)
    return state


def run_exaone_representative_profile(
    repo: str,
    *,
    text: str,
    sequence_length: int = 256,
    steps: int = 1,
    learning_rate: float = 5e-3,
    residual_rank: int = 16,
    latency_rank_budget: int = 32,
    device: str = "cuda",
) -> dict:
    """Capture selected-layer inputs and calibrate one EXAONE layer at a time."""
    config = AutoConfig.from_pretrained(repo)
    text_config = config.text_config
    index = json.loads(_snapshot_file(repo, "model.safetensors.index.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(repo)
    tokens = tokenizer(text, return_tensors="pt").input_ids[:, :sequence_length]
    embedding = torch.nn.Embedding(text_config.vocab_size, text_config.hidden_size)
    embedding.load_state_dict(_load_prefixed_state(repo, index, "model.language_model.embed_tokens."))
    hidden = embedding(tokens).to(device=device, dtype=torch.bfloat16)
    positions = Exaone4RotaryEmbedding(text_config, device=device)(hidden, torch.arange(hidden.shape[1], device=device).unsqueeze(0))
    selected = set(representative_layers(text_config.num_hidden_layers))
    states, gammas = {}, {}
    for layer_index in range(text_config.num_hidden_layers):
        layer = Exaone4DecoderLayer(text_config, layer_index).to(device=device, dtype=torch.bfloat16).eval()
        layer.load_state_dict(_load_prefixed_state(repo, index, f"model.language_model.layers.{layer_index}."))
        if layer_index in selected:
            report = calibrate_exaone_decoder_layer(
                layer, [(hidden.detach(), {"position_embeddings": positions, "use_cache": False})],
                ExaoneLayerCalibrationConfig(steps=steps, learning_rate=learning_rate),
            )
            states[layer_index] = report.state
            gammas[layer_index] = (
                layer.post_attention_layernorm.weight.detach(), layer.post_feedforward_layernorm.weight.detach()
            )
        with torch.no_grad():
            hidden = layer(hidden, position_embeddings=positions, use_cache=False)
        del layer
        torch.cuda.empty_cache()
    report = summarize_edge_profiles(states, gammas, residual_rank=residual_rank,
                                     latency_rank_budget=latency_rank_budget)
    report.update({"repo": repo, "sequence_length": sequence_length, "steps": steps})
    return report


@torch.no_grad()
def _evaluate_exaone_streaming(
    repo: str,
    token_batches: list[torch.Tensor],
    *,
    device: str = "cuda",
    internal_rotation: bool = False,
    quantized: bool = False,
) -> dict:
    """Evaluate EXAONE text decoder one materialized layer at a time."""
    config = AutoConfig.from_pretrained(repo)
    text_config = config.text_config
    index = json.loads(_snapshot_file(repo, "model.safetensors.index.json").read_text())
    embedding = torch.nn.Embedding(text_config.vocab_size, text_config.hidden_size)
    embedding.load_state_dict(_load_prefixed_state(repo, index, "model.language_model.embed_tokens."))
    norm = torch.nn.Module()
    # Load the actual EXAONE RMSNorm instance through the text model's public class.
    from transformers.models.exaone4.modeling_exaone4 import Exaone4RMSNorm
    norm = Exaone4RMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)
    norm.load_state_dict(_load_prefixed_state(repo, index, "model.language_model.norm."))
    head = torch.nn.Linear(text_config.hidden_size, text_config.vocab_size, bias=False)
    head.load_state_dict(_load_prefixed_state(repo, index, "lm_head."))
    total_nll = 0.0
    total_tokens = 0
    for token_batch in token_batches:
        hidden = embedding(token_batch).to(device=device, dtype=torch.bfloat16)
        positions = Exaone4RotaryEmbedding(text_config, device=device)(
            hidden, torch.arange(hidden.shape[1], device=device).unsqueeze(0)
        )
        for layer_index in range(text_config.num_hidden_layers):
            layer = Exaone4DecoderLayer(text_config, layer_index).to(device=device, dtype=torch.bfloat16).eval()
            layer.load_state_dict(_load_prefixed_state(repo, index, f"model.language_model.layers.{layer_index}."))
            if internal_rotation:
                rotation = hadamard_matrix(layer.self_attn.head_dim, device=device, dtype=torch.bfloat16)
                layer.self_attn = fuse_exaone_attention_internal_rotation(layer.self_attn, rotation)
            if quantized:
                layer = quantize_exaone_layer_w4a4(layer)
            layer = layer.to(device=device, dtype=torch.bfloat16)
            hidden = layer(hidden, position_embeddings=positions, use_cache=False)
            del layer
            torch.cuda.empty_cache()
        logits = head.to(device=device, dtype=torch.bfloat16)(norm.to(device=device, dtype=torch.bfloat16)(hidden))[:, :-1].float()
        labels = token_batch[:, 1:].to(device)
        total_nll += float(functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="sum").cpu())
        total_tokens += labels.numel()
    return {"cross_entropy": total_nll / total_tokens, "perplexity": float(torch.exp(torch.tensor(total_nll / total_tokens))), "token_count": total_tokens}


def evaluate_exaone_streaming_fp(
    repo: str, token_batches: list[torch.Tensor], *, device: str = "cuda"
) -> dict:
    """Streaming BF16 reference evaluator for a direct W4A4 PPL comparison."""
    return _evaluate_exaone_streaming(repo, token_batches, device=device)


def evaluate_exaone_streaming_w4a4(
    repo: str, token_batches: list[torch.Tensor], *, device: str = "cuda", internal_rotation: bool = True
) -> dict:
    """Evaluate the safe attention-internal rotation with fake W4A4 weights/activations."""
    return _evaluate_exaone_streaming(
        repo, token_batches, device=device, internal_rotation=internal_rotation, quantized=True
    )
