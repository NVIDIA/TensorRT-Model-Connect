# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the DreamLite UNet feed-forward products."""

from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt
import torch

from families.dreamlite import quantization as q

FIRST = "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.0.proj"
SECOND = "down_blocks.0.attentions.0.transformer_blocks.0.ff.net.2"


def test_weight_round_trip_is_close_and_scale_is_fp16_exact():
    weight = np.random.default_rng(0).standard_normal((8, 32)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == float(np.float32(np.float16(scale)))
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 2**-4 of each value plus the scale.
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16 + scale


def test_zero_weight_uses_the_scale_floor():
    packed, scale = q.quantize_fp8_weight(np.zeros((2, 16), np.float32))
    assert scale > 0 and not packed.any()


def test_non_finite_weight_is_rejected():
    with pytest.raises(ValueError):
        q.quantize_fp8_weight(np.full((2, 16), np.inf, np.float32))


class _FeedForward(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.ModuleList(
            [torch.nn.Module(), torch.nn.Identity(), torch.nn.Linear(8, 16)]
        )
        self.net[0].proj = torch.nn.Linear(16, 8)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ff = _FeedForward()


class _Attention(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_Block()])


class _Stage(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attentions = torch.nn.ModuleList([_Attention()])


class _Unet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down_blocks = torch.nn.ModuleList([_Stage()])
        self.up_blocks = torch.nn.ModuleList([_Stage()])


def test_recipe_takes_both_feed_forward_products_of_the_down_blocks_only():
    assert q.projections(_Unet()) == [FIRST, SECOND]


def test_a_unet_without_down_block_feed_forward_is_rejected():
    unet = _Unet()
    unet.down_blocks = torch.nn.ModuleList()
    with pytest.raises(ValueError, match="no complete"):
        q.projections(unet)


def test_calibration_hooks_keep_the_input_maximum():
    model = _Unet()
    maxima, handles = q.record_maxima(model, [FIRST])
    for value in (1.0, -3.0, 2.0):
        model.down_blocks[0].attentions[0].transformer_blocks[0].ff.net[0].proj(
            torch.full((1, 16), value)
        )
    for handle in handles:
        handle.remove()
    assert maxima == {FIRST: 3.0}
    with pytest.raises(KeyError):
        q.record_maxima(model, ["down_blocks.0.missing"])


def test_calibration_prompts_are_fixed_and_distinct():
    assert len(q.CALIBRATION_PROMPTS) == len(set(q.CALIBRATION_PROMPTS)) == 8
    assert q.scale_of(448.0) == 1.0 and q.scale_of(0.0) > 0


def _network(name):
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x = network.add_input("x", trt.float16, (1, 4, 16))
    data = np.zeros((1, 16, 8), dtype=np.float16)
    w = network.add_constant(data.shape, trt.Weights(trt.float16, data.ctypes.data, data.size))
    product = network.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, w.get_output(0), trt.MatrixOperation.NONE
    )
    product.name = name
    network.mark_output(product.get_output(0))
    return builder, network, product, data


def test_rewrite_turns_the_named_product_into_fp8():
    _builder, network, product, _data = _network(
        "/model/down_blocks.0/attentions.0/transformer_blocks.0/ff/net.0/proj/MatMul"
    )
    rewrite = q.Fp8Rewrite(_Unet(), {FIRST: 0.25})
    rewrite(network)
    assert rewrite.quantized == [FIRST]
    assert product.op1 == trt.MatrixOperation.TRANSPOSE
    assert tuple(product.get_input(1).shape) == (1, 8, 16)
    kinds = [network.get_layer(i).type for i in range(network.num_layers)]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1
    assert kinds.count(trt.LayerType.DEQUANTIZE) == 2


def test_rewrite_fails_loudly_when_a_projection_is_not_found():
    _builder, network, _product, _data = _network(
        "/model/up_blocks.0/attentions.0/transformer_blocks.0/ff/net.0/proj/MatMul"
    )
    rewrite = q.Fp8Rewrite(_Unet(), {FIRST: 0.25})
    with pytest.raises(RuntimeError, match="no denoiser product"):
        rewrite(network)


def test_rewrite_rejects_a_bad_scale_and_a_quantized_checkpoint():
    with pytest.raises(ValueError, match="finite and positive"):
        q.Fp8Rewrite(_Unet(), {FIRST: 0.0})
    unet = _Unet()
    unet.register_buffer("weight_scale", torch.ones(1))
    with pytest.raises(ValueError, match="already quantized"):
        q.Fp8Rewrite(unet, {FIRST: 0.25})


def test_fp8_needs_an_fp16_build(tmp_path):
    from tensorrt_model_connect import BuildRequest
    from families.dreamlite.model import build

    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "model.bundle",
        family="dreamlite",
        task="text_to_image",
        precision="fp32",
        quantization="fp8",
    )
    with pytest.raises(NotImplementedError, match="fp16"):
        build(request, None)
    with pytest.raises(NotImplementedError):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)
    # Validation passes for fp16 FP8; the build then stops at the missing pipeline index.
    with pytest.raises(FileNotFoundError):
        build(replace(request, precision="fp16"), None)
