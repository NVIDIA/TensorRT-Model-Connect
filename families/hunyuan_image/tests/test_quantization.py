# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the HunyuanImage 2.1 denoiser."""

import json

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt
import torch

from families.hunyuan_image import calibrate_fp8_scales, quantization as q
from families.hunyuan_image import trt_ops as ops
from families.hunyuan_image.denoiser import Denoiser

PUBLISHED = {
    "num_attention_heads": 28,
    "attention_head_dim": 128,
    "num_layers": 20,
    "num_single_layers": 40,
    "rope_axes_dim": [64, 64],
    "rope_theta": 256.0,
    "mlp_ratio": 4.0,
}


def test_weight_round_trip_is_close_and_scale_is_bf16_exact():
    weight = np.random.default_rng(0).standard_normal((8, 32)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == float(np.float32(ml_dtypes.bfloat16(scale)))
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16 + scale


def test_zero_and_non_finite_weights():
    packed, scale = q.quantize_fp8_weight(np.zeros((2, 16), np.float32))
    assert scale > 0 and not packed.any()
    with pytest.raises(ValueError):
        q.quantize_fp8_weight(np.full((2, 16), np.nan, np.float32))


def test_committed_scales_cover_every_projection_of_the_published_model():
    table = q.load_activation_scales(PUBLISHED)
    names = q.projections(PUBLISHED)
    assert set(table) == set(names)
    assert len(names) == 20 * len(q.DUAL_PROJECTIONS) + 40 * len(q.SINGLE_PROJECTIONS)
    assert all(v is None or (np.isfinite(v) and v > 0) for v in table.values())
    assert not any(name.endswith(("to_out.0", "to_add_out", ".linear")) for name in names)


def test_unknown_model_config_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales({**PUBLISHED, "num_layers": 2})


def test_context_rejects_a_table_that_does_not_match(monkeypatch):
    monkeypatch.setattr(q, "load_activation_scales", lambda config: {"x": 0.1})
    with pytest.raises(ValueError, match="does not match"):
        q.make_quant_context({}, PUBLISHED)


def _tiny_config():
    return {**PUBLISHED, "num_layers": 1, "num_single_layers": 1}


def test_context_rejects_an_already_quantized_checkpoint(monkeypatch):
    config = _tiny_config()
    monkeypatch.setattr(q, "load_activation_scales", lambda c: dict.fromkeys(q.projections(c), 0.1))
    with pytest.raises(ValueError, match="already quantized"):
        q.make_quant_context({"proj_out.weight_scale": np.ones(1)}, config)


def test_null_scales_stay_bf16(monkeypatch):
    config = _tiny_config()
    names = q.projections(config)
    table = dict.fromkeys(names, 0.1) | {names[0]: None}
    monkeypatch.setattr(q, "load_activation_scales", lambda c: table)
    weights = {f"{name}.weight": np.ones((2, 2), np.float32) for name in names}
    context = q.make_quant_context(weights, config)
    assert names[0] not in context.input_scales
    assert len(context.input_scales) == len(names) - 1


def test_quantized_linear_is_an_fp8_product():
    graph = ops.create_graph(verbose=False, workspace_bytes=1 << 20, optimization_level=0)
    weights = {
        "p.weight": np.ones((8, 16), np.float32),
        "p.bias": np.zeros(8, np.float32),
    }
    model = Denoiser.__new__(Denoiser)
    model.g, model.weights = graph, weights
    model.quant = q.QuantContext({"p": 0.25})
    x = graph.network.add_input("x", ops.BF16, (4, 16))
    y = model.linear(x, "p", 8)
    assert y.dtype == ops.BF16 and tuple(y.shape) == (4, 8)
    kinds = [graph.network.get_layer(i).type for i in range(graph.network.num_layers)]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1
    assert kinds.count(trt.LayerType.DEQUANTIZE) == 2
    # A projection the context does not name stays a BF16 product.
    model.quant = q.QuantContext({})
    model.linear(x, "p", 8)
    kinds = [graph.network.get_layer(i).type for i in range(graph.network.num_layers)]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1


def test_calibration_keeps_maxima_and_drops_outliers():
    model = torch.nn.Module()
    model.a = torch.nn.Linear(4, 4)
    maxima, handles = calibrate_fp8_scales.record_maxima(model, ["a"])
    for value in (1.0, -5.0):
        model.a(torch.full((1, 4), value))
    for handle in handles:
        handle.remove()
    assert maxima == {"a": 5.0}
    blocks = {f"transformer_blocks.{i}.ff.net.2": 1.0 for i in range(5)}
    blocks["transformer_blocks.4.ff.net.2"] = 100.0
    scales = calibrate_fp8_scales.drop_outliers(blocks)
    assert scales["transformer_blocks.4.ff.net.2"] is None
    assert scales["transformer_blocks.0.ff.net.2"] == pytest.approx(1 / 448)
    assert json.dumps(scales)


def test_build_accepts_fp8_and_rejects_other_quantization(tmp_path):
    from tensorrt_model_connect import BuildRequest

    from families.hunyuan_image.model import build

    def request(quantization):
        return BuildRequest(
            tmp_path,
            tmp_path / "image.bundle",
            "hunyuan_image",
            "text_to_image",
            "bf16",
            quantization=quantization,
        )

    with pytest.raises(ValueError, match="unsupported"):
        build(request("nvfp4"), None)
    # Validation passes; the build then stops at the missing pipeline index.
    with pytest.raises(FileNotFoundError):
        build(request("fp8"), None)
