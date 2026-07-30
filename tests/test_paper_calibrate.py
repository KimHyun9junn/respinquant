import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.paper_llama.calibrate import PaperCalibrationConfig, calibrate_paper_llama
from respinquant.paper_llama.model import transform_paper_llama


def test_paper_calibration_returns_ce_losses_and_rotation_states():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, tie_word_embeddings=False)).eval()
    report = calibrate_paper_llama(model, [torch.tensor([[1, 2, 3, 4]])],
                                   PaperCalibrationConfig(steps=2, learning_rate=0.1))
    assert len(report.losses) == 2
    assert torch.isfinite(torch.tensor(report.losses)).all()
    assert len(report.rotations) == 1


def test_paper_calibration_supports_grouped_query_attention_value_width():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=4,
                                         num_key_value_heads=2, tie_word_embeddings=False)).eval()

    report = calibrate_paper_llama(
        model, [torch.tensor([[1, 2, 3, 4]])], PaperCalibrationConfig(steps=1, learning_rate=0.1)
    )

    assert len(report.losses) == 1


def test_full_rank_materialization_matches_dynamic_calibration_graph_after_update():
    torch.manual_seed(6)
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    source = LlamaForCausalLM(config).eval()
    student = LlamaForCausalLM(config).eval()
    student.load_state_dict(source.state_dict())
    tokens = torch.tensor([[1, 2, 3, 4]])

    report = calibrate_paper_llama(student, [tokens], PaperCalibrationConfig(steps=1, learning_rate=0.01))
    materialized = transform_paper_llama(source, list(report.rotations), residual_rank=config.hidden_size).eval()

    torch.testing.assert_close(materialized(tokens).logits, student(tokens).logits, atol=1e-3, rtol=1e-3)
