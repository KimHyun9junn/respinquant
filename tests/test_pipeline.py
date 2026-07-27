import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.calibrate import calibrate_llama_rotations
from respinquant.pipeline import materialize_llama_w4


def _tiny_llama() -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=32,
            tie_word_embeddings=False,
        )
    ).eval()


def test_materialized_w4_llama_runs_after_calibration():
    torch.manual_seed(0)
    reference = _tiny_llama()
    calibration_model = copy.deepcopy(reference)
    tokens = torch.tensor([[1, 5, 9, 3]])
    report = calibrate_llama_rotations(
        calibration_model, [tokens], rank=4, steps=1, learning_rate=1e-2
    )

    quantized = materialize_llama_w4(reference, report.rotation_matrices, rank=4)
    logits = quantized(tokens, use_cache=False).logits

    assert logits.shape == (1, 4, 32)
    assert torch.isfinite(logits).all()
    assert getattr(quantized, "respinquant_residual_rank") == 4
