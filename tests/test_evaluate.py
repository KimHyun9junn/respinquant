import math

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.evaluate import evaluate_token_batches


def test_evaluate_token_batches_reports_finite_perplexity():
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            tie_word_embeddings=False,
        )
    ).eval()
    result = evaluate_token_batches(model, [torch.tensor([[1, 2, 3, 4]])])

    assert result.token_count == 3
    assert math.isfinite(result.cross_entropy)
    assert math.isfinite(result.perplexity)
