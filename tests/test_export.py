import json

import torch
from safetensors.torch import save_file

from respinquant.export import export_w4_rtn_checkpoint


def test_streaming_export_quantizes_targets_and_keeps_other_weights(tmp_path):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(4, 8),
        "model.layers.0.mlp.down_proj.weight": torch.randn(6, 8),
        "model.embed_tokens.weight": torch.randn(3, 8),
    }
    save_file(weights, source / "model-00001-of-00001.safetensors")
    (source / "config.json").write_text(json.dumps({"model_type": "exaone4_5"}))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model-00001-of-00001.safetensors" for key in weights}})
    )
    export_w4_rtn_checkpoint(source, output)
    from safetensors import safe_open

    with safe_open(output / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as handle:
        assert "model.layers.0.self_attn.q_proj.weight_packed" in handle.keys()
        assert "quantizer.model.layers.0.self_attn.q_proj.weight_scale" in handle.keys()
        assert "model.embed_tokens.weight" in handle.keys()
        assert "model.layers.0.self_attn.q_proj.weight" not in handle.keys()
    metadata = json.loads((output / "respinquant_config.json").read_text())
    assert metadata["rotation_mode"] == "identity"


def test_export_flushes_payload_into_bounded_output_shards(tmp_path):
    """Regression: 33B source shards must not be accumulated in one RAM-sized dict."""
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8),
        "model.layers.0.mlp.down_proj.weight": torch.arange(64, 128, dtype=torch.float32).reshape(8, 8),
        "model.embed_tokens.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8),
    }
    save_file(weights, source / "model-00001-of-00001.safetensors")
    (source / "config.json").write_text(json.dumps({"model_type": "exaone4_5"}))
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {key: "model-00001-of-00001.safetensors" for key in weights}})
    )

    export_w4_rtn_checkpoint(source, output, max_shard_size=200)

    output_index = json.loads((output / "model.safetensors.index.json").read_text())
    output_shards = set(output_index["weight_map"].values())
    assert len(output_shards) >= 2
    assert all((output / name).is_file() for name in output_shards)
    assert "model.layers.0.self_attn.q_proj.weight_packed" in output_index["weight_map"]
