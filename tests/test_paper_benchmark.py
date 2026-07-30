import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.paper_llama.benchmark import PAPER_W4A4_PPL, run_paper_llama_benchmark
from respinquant.paper_llama.calibrate import PaperCalibrationConfig


def test_paper_benchmark_emits_fixed_schema_and_paper_delta():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, tie_word_embeddings=False)).eval()
    result = run_paper_llama_benchmark(model, [torch.tensor([[1, 2, 3, 4]])], ranks=(0, 8))

    assert result["paper_w4a4_ppl"] == PAPER_W4A4_PPL
    assert {"fp", "rtn_w4", "gptq_w4", "respin_rank_0", "respin_rank_8"} <= result["ablations"].keys()
    for entry in result["ablations"].values():
        assert entry["ppl_delta_from_paper_13_03"] == entry["perplexity"] - PAPER_W4A4_PPL


def test_paper_benchmark_records_calibration_when_batches_are_supplied():
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=16,
                                         num_hidden_layers=1, num_attention_heads=2,
                                         num_key_value_heads=2, tie_word_embeddings=False)).eval()
    batches = [torch.tensor([[1, 2, 3, 4]])]

    result = run_paper_llama_benchmark(
        model, batches, calibration_batches=batches,
        calibration_config=PaperCalibrationConfig(steps=1, learning_rate=0.1), ranks=(8,)
    )

    assert len(result["calibration"]["losses"]) == 1
