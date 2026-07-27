import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.llama import transform_llama_for_respinquant


def test_full_rank_transform_preserves_logits():
    """A dense residual transition must be an exact LLaMA reparameterization."""
    torch.manual_seed(7)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
    )
    reference = LlamaForCausalLM(config).eval()
    transformed = transform_llama_for_respinquant(copy.deepcopy(reference), rank=config.hidden_size).eval()
    tokens = torch.tensor([[1, 5, 9, 3]])
    with torch.no_grad():
        expected = reference(tokens).logits
        actual = transformed(tokens).logits
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_full_rank_transform_preserves_logits_with_tied_embeddings():
    """A tied LLaMA checkpoint must be safely untied before separate basis fusion."""
    torch.manual_seed(17)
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
    reference = LlamaForCausalLM(config).eval()
    transformed = transform_llama_for_respinquant(
        copy.deepcopy(reference), rank=config.hidden_size
    ).eval()
    tokens = torch.tensor([[2, 7, 11, 4]])
    with torch.no_grad():
        expected = reference(tokens).logits
        actual = transformed(tokens).logits

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert transformed.lm_head.weight.data_ptr() != transformed.model.embed_tokens.weight.data_ptr()
