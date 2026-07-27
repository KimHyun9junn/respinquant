import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from respinquant.paper_llama.model import transform_paper_llama
from respinquant.paper_llama.rotations import PaperRotationState


def test_full_rank_paper_transform_preserves_tiny_llama_logits():
    torch.manual_seed(3)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=4, tie_word_embeddings=True)
    reference = LlamaForCausalLM(config).eval()
    rotations = [PaperRotationState(config.hidden_size, device=torch.device("cpu"))]
    transformed = transform_paper_llama(copy.deepcopy(reference), rotations, residual_rank=16).eval()
    tokens = torch.tensor([[1, 4, 7, 3]])
    torch.testing.assert_close(transformed(tokens).logits, reference(tokens).logits, atol=1e-3, rtol=1e-3)
