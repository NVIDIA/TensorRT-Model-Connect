# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the CogView3-Plus denoiser."""

from dataclasses import replace
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt
import torch

from families.cogview3_plus import calibrate_fp8_scales, quantization as q

PUBLISHED = SimpleNamespace(num_attention_heads=64, attention_head_dim=40, num_layers=30)


def test_weight_round_trip_is_close_and_scale_is_bf16_exact():
    weight = np.random.default_rng(0).standard_normal((8, 32)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == float(np.float32(ml_dtypes.bfloat16(scale)))
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 of each value plus the scale.
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16 + scale


def test_zero_weight_uses_the_scale_floor():
    packed, scale = q.quantize_fp8_weight(np.zeros((2, 16), np.float32))
    assert scale > 0 and not packed.any()


def test_non_finite_weight_is_rejected():
    with pytest.raises(ValueError):
        q.quantize_fp8_weight(np.full((2, 16), np.inf, np.float32))


def test_committed_scales_cover_every_projection_of_the_published_model():
    scales = q.load_activation_scales(PUBLISHED)
    assert len(scales) == 30 * len(q.PROJECTIONS) == 150
    assert all(np.isfinite(v) and v > 0 for v in scales.values())
    assert "transformer_blocks.0.attn1.to_out.0" not in scales


def test_unknown_model_config_names_the_calibration_tool():
    other = SimpleNamespace(num_attention_heads=8, attention_head_dim=40, num_layers=30)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(other)


def test_incomplete_table_is_rejected(tmp_path):
    table = {q.scale_key(PUBLISHED): {"transformer_blocks.0.attn1.to_q": 0.1}}
    path = tmp_path / "scales.json"
    path.write_text(__import__("json").dumps(table))
    with pytest.raises(ValueError, match="does not match"):
        q.load_activation_scales(PUBLISHED, path)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = torch.nn.Module()
        self.attn1.to_q = torch.nn.Linear(16, 8)


class _Transformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_Block()])


def _network(name):
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = network.add_input("x", trt.bfloat16, (1, 4, 16))
    data = np.zeros((1, 16, 8), dtype=ml_dtypes.bfloat16)
    w = network.add_constant(data.shape, trt.Weights(trt.bfloat16, data.ctypes.data, data.size))
    product = network.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.NONE
    )
    product.name = name
    network.mark_output(product.get_output(0))
    return builder, network, product, data


def test_rewrite_turns_the_named_product_into_fp8():
    _builder, network, product, _data = _network("/model/transformer_blocks.0/attn1/to_q/MatMul")
    rewrite = q.Fp8Rewrite(_Transformer(), {"transformer_blocks.0.attn1.to_q": 0.25})
    rewrite(network)
    assert rewrite.quantized == ["transformer_blocks.0.attn1.to_q"]
    assert product.op1 == trt.MatrixOperation.TRANSPOSE
    assert tuple(product.get_input(1).shape) == (1, 8, 16)
    kinds = [network.get_layer(i).type for i in range(network.num_layers)]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1
    assert kinds.count(trt.LayerType.DEQUANTIZE) == 2


def test_rewrite_fails_loudly_when_a_projection_is_not_found():
    _builder, network, _product, _data = _network("/model/transformer_blocks.0/attn1/to_k/MatMul")
    rewrite = q.Fp8Rewrite(_Transformer(), {"transformer_blocks.0.attn1.to_q": 0.25})
    with pytest.raises(RuntimeError, match="no denoiser product"):
        rewrite(network)


def test_fp8_needs_a_bf16_build(tmp_path):
    from tensorrt_model_connect import BuildRequest
    from families.cogview3_plus.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="cogview3_plus",
        task="text_to_image",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="bf16"):
        build(request, None)
    with pytest.raises(NotImplementedError):
        build(replace(request, precision="bf16", quantization="nvfp4"), None)


def test_calibration_hooks_keep_the_input_maximum():
    model = _Transformer()
    maxima, handles = calibrate_fp8_scales.record_maxima(model, ["transformer_blocks.0.attn1.to_q"])
    for value in (1.0, -3.0, 2.0):
        model.transformer_blocks[0].attn1.to_q(torch.full((1, 16), value))
    for handle in handles:
        handle.remove()
    assert maxima == {"transformer_blocks.0.attn1.to_q": 3.0}
    with pytest.raises(KeyError):
        calibrate_fp8_scales.record_maxima(model, ["transformer_blocks.0.attn1.to_k"])
