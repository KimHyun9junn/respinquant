import torch

from respinquant.quantization import quantize_weight_rtn


def test_w4_quantization_has_int4_range_and_per_row_scales():
    weight = torch.tensor([[1.0, -0.5], [3.0, -2.0]])
    quantized = quantize_weight_rtn(weight, bits=4)
    assert quantized.values.dtype == torch.int8
    assert int(quantized.values.min()) >= -8
    assert int(quantized.values.max()) <= 7
    assert quantized.scales.shape == (2, 1)
    assert torch.max((quantized.dequantize() - weight).abs()) <= quantized.scales.max()

