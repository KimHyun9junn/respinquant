import torch

from respinquant.exaone_adapter import ExaoneEdgeState
from respinquant.exaone_benchmark import representative_layers, summarize_edge_profiles


def test_representative_layers_cover_first_middle_and_last_decoder_layers():
    assert representative_layers(64) == (0, 16, 32, 63)
    assert representative_layers(2) == (0, 1)


def test_edge_profile_summary_records_rejected_edges():
    identity = torch.eye(4)
    swap = torch.tensor([[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    state = ExaoneEdgeState(identity, swap, identity, swap, swap)
    report = summarize_edge_profiles({0: state}, {0: (torch.tensor([1.0, 2.0, 3.0, 4.0]),
                                                     torch.tensor([1.0, 2.0, 3.0, 4.0]))},
                                     residual_rank=2, latency_rank_budget=2)

    assert report["layers"]["0"]["attention"]["admitted"] is False
    assert report["layers"]["0"]["mlp"]["admitted"] is False
