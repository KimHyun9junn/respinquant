import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.paper_llama.hadamard import fast_hadamard
from respinquant.paper_llama.model import transform_paper_llama
from respinquant.paper_llama.rotations import PaperRotationState


def test_full_rank_paper_transform_preserves_tiny_llama_logits():
    torch.manual_seed(3)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True)
    reference = LlamaForCausalLM(config).eval()
    rotations = [PaperRotationState(
        config.hidden_size, device=torch.device("cpu"), attention_head_dim=config.hidden_size // config.num_attention_heads
    )]
    transformed = transform_paper_llama(copy.deepcopy(reference), rotations, residual_rank=16).eval()
    tokens = torch.tensor([[1, 4, 7, 3]])
    torch.testing.assert_close(transformed(tokens).logits, reference(tokens).logits, atol=1e-3, rtol=1e-3)


def test_fast_hadamard_is_orthogonal_and_self_inverse():
    values = torch.tensor([[1.0, -2.0, 3.0, 0.5]])
    transformed = fast_hadamard(values)

    torch.testing.assert_close(fast_hadamard(transformed), values)
    torch.testing.assert_close(transformed.square().sum(), values.square().sum())


def test_full_rank_paper_transform_preserves_grouped_query_attention_logits():
    torch.manual_seed(4)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    reference = LlamaForCausalLM(config).eval()
    rotations = [PaperRotationState(
        config.hidden_size, device=torch.device("cpu"), attention_head_dim=config.hidden_size // config.num_attention_heads
    )]

    transformed = transform_paper_llama(copy.deepcopy(reference), rotations, residual_rank=16).eval()

    torch.testing.assert_close(transformed(torch.tensor([[1, 4, 7, 3]])).logits,
                               reference(torch.tensor([[1, 4, 7, 3]])).logits, atol=1e-3, rtol=1e-3)


def test_full_rank_paper_transform_preserves_two_layer_logits():
    torch.manual_seed(5)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    reference = LlamaForCausalLM(config).eval()
    rotations = [PaperRotationState(
        config.hidden_size, device=torch.device("cpu"), attention_head_dim=config.hidden_size // config.num_attention_heads
    ) for _ in range(config.num_hidden_layers)]

    transformed = transform_paper_llama(copy.deepcopy(reference), rotations, residual_rank=16).eval()

    torch.testing.assert_close(transformed(torch.tensor([[1, 4, 7, 3]])).logits,
                               reference(torch.tensor([[1, 4, 7, 3]])).logits, atol=1e-3, rtol=1e-3)
