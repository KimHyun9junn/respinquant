"""Streaming W4 checkpoint export.

The exporter is deliberately model-load-free: EXAONE-4.5-33B is too large to
materialize alongside a second model copy.  It processes one safetensors shard
at a time and produces a self-describing, packed signed-INT4 artifact.

At this milestone ``rotation_mode=identity`` is exact and operational.  A
non-identity ReSpinQuant state is intentionally rejected for EXAONE until the
post-norm residual bridge is implemented; silently emitting incorrectly merged
weights would be worse than refusing the export.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .quantization import quantize_weight_rtn


TARGET_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def _pack_signed_int4(values: torch.Tensor) -> torch.Tensor:
    if values.ndim != 2 or values.shape[1] % 2:
        raise ValueError("INT4 packing requires a 2-D tensor with an even input dimension.")
    if not torch.all((values >= -8) & (values <= 7)):
        raise ValueError("INT4 values must be in [-8, 7].")
    unsigned = torch.where(values < 0, values + 16, values).to(torch.uint8)
    return unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)


def _is_target(key: str) -> bool:
    return key.endswith(TARGET_SUFFIXES)


def _packed_key(key: str) -> str:
    return key.removesuffix(".weight") + ".weight_packed"


def _scale_key(key: str) -> str:
    return "quantizer." + key.removesuffix(".weight") + ".weight_scale"


def _copy_auxiliary_files(source: Path, output: Path, generated: set[str]) -> None:
    for path in source.iterdir():
        if path.name in generated or not path.is_file() or path.suffix == ".safetensors":
            continue
        shutil.copy2(path, output / path.name)


def export_w4_rtn_checkpoint(
    source: str | Path, output: str | Path, *, max_shard_size: int = 2 * 1024**3
) -> Path:
    """Export text-decoder projection weights to packed W4 RTN safetensors.

    ``source`` must be a local Hugging Face safetensors snapshot.  The output
    format is a ReSpinQuant reference artifact; it is not advertised as a
    Transformers/vLLM-loadable model until its matching runtime is installed.
    """
    source, output = Path(source), Path(output)
    index_path = source / "model.safetensors.index.json"
    config_path = source / "config.json"
    if not index_path.exists() or not config_path.exists():
        raise FileNotFoundError("source must contain config.json and model.safetensors.index.json")
    if max_shard_size <= 0:
        raise ValueError("max_shard_size must be positive.")
    output.mkdir(parents=True, exist_ok=True)
    existing_shards = list(output.glob("model-*.safetensors"))
    if existing_shards:
        raise FileExistsError(f"Output already contains model shards: {output}")
    index = json.loads(index_path.read_text())
    source_config = json.loads(config_path.read_text())
    shards = sorted(set(index["weight_map"].values()))
    new_map: dict[str, str] = {}
    total_size = 0
    quantized_count = 0
    pending: dict[str, torch.Tensor] = {}
    pending_size = 0
    temporary_shards: list[Path] = []

    def flush_pending() -> None:
        nonlocal pending, pending_size
        if not pending:
            return
        shard_path = output / f".respinquant-{len(temporary_shards) + 1:05d}.safetensors"
        save_file(pending, shard_path, metadata={"format": "pt"})
        temporary_shards.append(shard_path)
        pending = {}
        pending_size = 0

    def append_tensors(tensors: dict[str, torch.Tensor]) -> None:
        nonlocal pending_size, total_size
        payload_size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
        if pending and pending_size + payload_size > max_shard_size:
            flush_pending()
        pending.update(tensors)
        pending_size += payload_size
        total_size += payload_size

    for shard_name in shards:
        with safe_open(source / shard_name, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                if _is_target(key):
                    quantized = quantize_weight_rtn(tensor.float(), bits=4)
                    packed_key, scale_key = _packed_key(key), _scale_key(key)
                    append_tensors(
                        {
                            packed_key: _pack_signed_int4(quantized.values),
                            scale_key: quantized.scales.to(torch.bfloat16),
                            packed_key.removesuffix("_packed") + "_shape": torch.tensor(
                                tensor.shape, dtype=torch.int64
                            ),
                        }
                    )
                    quantized_count += 1
                else:
                    append_tensors({key: tensor})
    flush_pending()
    for index_number, temporary_path in enumerate(temporary_shards, 1):
        final_name = f"model-{index_number:05d}-of-{len(temporary_shards):05d}.safetensors"
        final_path = output / final_name
        temporary_path.rename(final_path)
        with safe_open(final_path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                new_map[key] = final_name

    generated = {"model.safetensors.index.json", "config.json", *shards}
    _copy_auxiliary_files(source, output, generated)
    source_config["quantization_config"] = {
        "format_version": 1,
        "quant_method": "respinquant",
        "format": "packed_int4",
        "weight_bits": 4,
        "activation_bits": 16,
        "weight_scheme": "symmetric_per_output_channel_rtn",
        "rotation_mode": "identity",
        "runtime_required": "respinquant",
        "target_suffixes": list(TARGET_SUFFIXES),
    }
    (output / "config.json").write_text(json.dumps(source_config, indent=2) + "\n")
    (output / "respinquant_config.json").write_text(
        json.dumps(source_config["quantization_config"], indent=2) + "\n"
    )
    (output / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_map}, indent=2) + "\n"
    )
    if quantized_count == 0:
        raise RuntimeError("No target projection weights were found; refusing empty quantization export.")
    return output
