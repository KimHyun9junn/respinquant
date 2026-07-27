import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.calibrate import calibrate_llama_rotations


def test_one_calibration_step_has_finite_loss_and_orthogonal_bases():
    torch.manual_seed(11)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
    )
    model = LlamaForCausalLM(config).eval()
    report = calibrate_llama_rotations(
        model,
        [torch.tensor([[1, 5, 9, 3]])],
        rank=4,
        steps=1,
        learning_rate=1e-2,
    )
    assert len(report.losses) == 1
    assert torch.isfinite(torch.tensor(report.losses)).all()
    for matrix in report.rotation_matrices:
        torch.testing.assert_close(matrix.T @ matrix, torch.eye(config.hidden_size), atol=1e-4, rtol=1e-4)


def test_calibration_accepts_tied_llama_embeddings():
    """Llama-3.2-style tied checkpoints must calibrate without altering shared teacher weights."""
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    report = calibrate_llama_rotations(
        LlamaForCausalLM(config).eval(),
        [torch.tensor([[2, 7, 11, 4]])],
        rank=4,
        steps=1,
        learning_rate=1e-2,
    )

    assert len(report.losses) == 1
    assert torch.isfinite(torch.tensor(report.losses)).all()
