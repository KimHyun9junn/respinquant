import torch

from respinquant.paper_llama.quantize import AsymmetricTensorQuantizer, FixedClipGPTQ


def test_fixed_clip_gptq_enforces_int4_range_and_clipping_bound():
    weight = torch.tensor([[4.0, -3.0, 0.5, -0.5]])
    quantizer = FixedClipGPTQ(bits=4, group_size=4, clipping=1.0)

    result = quantizer.quantize(weight)

    assert int(result.values.min()) >= -8
    assert int(result.values.max()) <= 7
    assert result.dequantize().abs().max() <= 1.0 + 1e-6


def test_asymmetric_a4_and_kv4_have_uint4_range_and_round_trip_bounds():
    quantizer = AsymmetricTensorQuantizer(bits=4)
    values = torch.tensor([-2.0, -0.5, 0.0, 3.0])

    result = quantizer.quantize(values)

    assert int(result.values.min()) >= 0
    assert int(result.values.max()) <= 15
    torch.testing.assert_close(result.dequantize()[[0, -1]], values[[0, -1]])
