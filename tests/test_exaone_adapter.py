import torch
from transformers.models.exaone4.configuration_exaone4 import Exaone4Config
from transformers.models.exaone4.modeling_exaone4 import Exaone4DecoderLayer, Exaone4RotaryEmbedding

from respinquant.exaone_adapter import (
    ExaoneEdgeState,
    ExaoneLayerCalibrationConfig,
    PostNormBridge,
    ReSpinExaoneDecoderLayer,
    calibrate_exaone_decoder_layer,
    fuse_exaone_attention_internal_rotation,
    profile_post_norm_edge,
    quantize_exaone_layer_w4a4,
    unit_rms,
)


def test_post_norm_bridge_preserves_nonuniform_rms_scale_across_rotations():
    torch.manual_seed(0)
    values = torch.randn(2, 3, 8)
    gamma = torch.tensor([0.5, 1.0, 1.5, 2.0, 0.75, 1.25, 1.75, 0.25])
    rotation, _ = torch.linalg.qr(torch.randn(8, 8))
    output_basis, _ = torch.linalg.qr(torch.randn(8, 8))
    bridge = PostNormBridge.from_rotations(gamma, rotation, output_basis)

    actual = bridge(unit_rms(values @ rotation.T))
    expected = (unit_rms(values) * gamma) @ output_basis.T

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_full_rank_post_norm_adapter_preserves_exaone_decoder_layer_output():
    torch.manual_seed(1)
    config = Exaone4Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                           num_attention_heads=4, num_key_value_heads=2, layer_types=["full_attention"])
    layer = Exaone4DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 4, 16)
    position_ids = torch.arange(4).unsqueeze(0)
    positions = Exaone4RotaryEmbedding(config)(hidden, position_ids)
    reference = layer(hidden, position_embeddings=positions, use_cache=False)
    bases = [torch.linalg.qr(torch.randn(16, 16))[0] for _ in range(3)]
    state = ExaoneEdgeState(*bases, attention_branch_rotation=bases[1], mlp_branch_rotation=bases[2])
    adapted = ReSpinExaoneDecoderLayer(layer, state)

    actual = adapted(hidden @ bases[0].T, position_embeddings=positions, use_cache=False) @ bases[2]

    torch.testing.assert_close(actual, reference, atol=2e-4, rtol=2e-4)


def test_edge_profiler_rejects_bridge_when_total_rank_exceeds_latency_budget():
    gamma = torch.tensor([1.0, 2.0, 3.0, 4.0])
    identity = torch.eye(4)
    rotation = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])

    diagnostic = profile_post_norm_edge(identity, rotation, gamma, residual_rank=2, latency_rank_budget=2)

    assert diagnostic.bridge_rank > 0
    assert not diagnostic.admitted


def test_exaone_layer_calibration_returns_edge_state_for_streaming_profile():
    torch.manual_seed(2)
    config = Exaone4Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=1, layer_types=["full_attention"])
    layer = Exaone4DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 4, 8)
    positions = Exaone4RotaryEmbedding(config)(hidden, torch.arange(4).unsqueeze(0))

    report = calibrate_exaone_decoder_layer(
        layer, [(hidden, {"position_embeddings": positions, "use_cache": False})],
        ExaoneLayerCalibrationConfig(steps=1, learning_rate=1e-2),
    )

    assert len(report.losses) == 1
    assert report.state.input_basis.shape == (8, 8)


def test_per_head_v_o_rotation_preserves_grouped_query_attention_output():
    torch.manual_seed(3)
    config = Exaone4Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                           num_attention_heads=4, num_key_value_heads=2, layer_types=["full_attention"])
    layer = Exaone4DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 4, 16)
    positions = Exaone4RotaryEmbedding(config)(hidden, torch.arange(4).unsqueeze(0))
    reference, _ = layer.self_attn(hidden, position_embeddings=positions, use_cache=False)
    rotation, _ = torch.linalg.qr(torch.randn(4, 4))

    fused = fuse_exaone_attention_internal_rotation(layer.self_attn, rotation)
    actual, _ = fused(hidden, position_embeddings=positions, use_cache=False)

    torch.testing.assert_close(actual, reference, atol=2e-4, rtol=2e-4)


def test_w4a4_reference_exaone_layer_runs():
    config = Exaone4Config(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                           num_attention_heads=2, num_key_value_heads=1, layer_types=["full_attention"])
    layer = Exaone4DecoderLayer(config, 0).eval()
    hidden = torch.randn(1, 4, 8)
    positions = Exaone4RotaryEmbedding(config)(hidden, torch.arange(4).unsqueeze(0))
    actual = quantize_exaone_layer_w4a4(layer)(hidden, position_embeddings=positions, use_cache=False)
    assert actual.shape == hidden.shape
    assert torch.isfinite(actual).all()
