# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FP8 self-quantization of the Hunyuan Video transformer."""

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
import tensorrt as trt

from tensorrt_model_connect import BuildRequest
from families.hunyuan_video import calibrate_fp8_scales as calibration
from families.hunyuan_video import quantization as q
from families.hunyuan_video.graph import Graph

CONFIG = dict(num_attention_heads=24, attention_head_dim=128, num_layers=20, num_single_layers=40)


def _network():
    builder = trt.Builder(trt.Logger(trt.Logger.WARNING))
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    return builder, builder.create_network(flag)


def test_weight_scale_is_bf16_exact_and_round_trip_is_close():
    rng = np.random.default_rng(0)
    weight = rng.standard_normal((32, 48)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == float(np.float32(ml_dtypes.bfloat16(scale)))
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + 2**-9 * scale)
    assert np.abs(restored).max() <= 448 * scale


def test_zero_weight_gets_the_floor_scale_and_nonfinite_is_rejected():
    packed, scale = q.quantize_fp8_weight(np.zeros((2, 16), np.float32))
    assert scale > 0 and not packed.any()
    with pytest.raises(ValueError):
        q.quantize_fp8_weight(np.array([[np.inf, 1.0]], np.float32))


def test_recipe_covers_inner_dual_and_single_blocks():
    names = q.projections(CONFIG)
    assert len(names) == 16 * 10 + 36 * 5 == len(set(names))
    assert "transformer_blocks.2.ff_context.net.2" in names
    assert "single_transformer_blocks.37.proj_out" in names
    # The first and last two blocks of each stack stay bf16.
    for block in (0, 1, 18, 19):
        assert not any(n.startswith(f"transformer_blocks.{block}.") for n in names)
    for block in (0, 1, 38, 39):
        assert not any(n.startswith(f"single_transformer_blocks.{block}.") for n in names)
    # Modulation, dual-stream attention output and refiner projections stay bf16.
    assert not any(
        n.endswith(("norm1.linear", "norm.linear", "to_out.0", "to_add_out")) for n in names
    )
    assert not any(n.startswith("context_embedder") for n in names)


def test_committed_scales_cover_the_published_config():
    table = q.load_activation_scales(CONFIG)
    assert set(table) == set(q.projections(CONFIG))
    values = [v for v in table.values() if v is not None]
    assert values and all(np.isfinite(v) and v > 0 for v in values)
    # The one calibration outlier (dual block 19, text feed-forward input) is an edge block.
    assert not [n for n, v in table.items() if v is None]


def test_unknown_config_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.load_activation_scales(dict(CONFIG, num_layers=19))


def _tensors():
    return {f"{n}.weight": None for n in q.projections(CONFIG)}


def test_context_skips_null_entries_and_rejects_bad_checkpoints(monkeypatch):
    context = q.make_quant_context(_tensors(), CONFIG)
    assert set(context.input_scales) == set(q.projections(CONFIG))
    table = dict(q.load_activation_scales(CONFIG))
    table["transformer_blocks.5.ff.net.2"] = None
    monkeypatch.setattr(q, "load_activation_scales", lambda cfg: table)
    assert (
        "transformer_blocks.5.ff.net.2" not in q.make_quant_context(_tensors(), CONFIG).input_scales
    )
    monkeypatch.undo()
    tensors = _tensors()
    del tensors["single_transformer_blocks.3.proj_mlp.weight"]
    with pytest.raises(ValueError, match="proj_mlp"):
        q.make_quant_context(tensors, CONFIG)
    with pytest.raises(ValueError, match="already quantized"):
        q.make_quant_context({**_tensors(), "x.weight_scale": None}, CONFIG)


def test_quantized_linear_is_fp8_qdq_with_fp32_result():
    _builder, network = _network()
    weights = {"p.weight": np.ones((32, 16), np.float32), "p.bias": np.zeros(32, np.float32)}
    graph = Graph(network, weights, trt.bfloat16, q.QuantContext({"p": 0.5}))
    y = graph.linear(network.add_input("x", trt.float32, (1, 4, 16)), "p")
    assert y.dtype == trt.float32
    layers = [network.get_layer(i) for i in range(network.num_layers)]
    kinds = [layer.type for layer in layers]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1 and kinds.count(trt.LayerType.DEQUANTIZE) == 2
    (product,) = [layer for layer in layers if layer.type == trt.LayerType.MATRIX_MULTIPLY]
    assert [product.get_input(i).dtype for i in range(2)] == [trt.bfloat16, trt.bfloat16]
    constants = [
        layer.get_output(0).dtype for layer in layers if layer.type == trt.LayerType.CONSTANT
    ]
    assert trt.DataType.FP8 in constants


def test_fp8_needs_a_bf16_graph_and_build(tmp_path):
    from families.hunyuan_video.model import build

    _builder, network = _network()
    with pytest.raises(ValueError):
        Graph(network, {}, trt.float32, q.QuantContext({}))
    request = BuildRequest(
        tmp_path,
        tmp_path / "x.bundle",
        "hunyuan_video",
        "image_generation",
        "fp32",
        quantization="fp8",
    )
    with pytest.raises(ValueError, match="bf16"):
        build(request, None)
    with pytest.raises(NotImplementedError):
        build(replace(request, precision="bf16", quantization="nvfp4"), None)


def test_calibration_requests_and_outlier_rule():
    requests = calibration.calibration_requests()
    assert len(requests) == 36 and requests == calibration.calibration_requests()
    assert all(1 <= steps <= 8 for _, steps, _, _ in requests)
    names = [f"transformer_blocks.{i}.attn.to_q" for i in range(5)]
    amax = {n: 1.0 for n in names}
    amax[names[2]] = 21.0
    scales = calibration.scales_from_amax(amax, names)
    assert scales[names[2]] is None and scales[names[0]] == pytest.approx(1 / 448)
    with pytest.raises(RuntimeError):
        calibration.scales_from_amax({}, names)


def test_scales_file_is_sorted_json():
    path = Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text())
    assert list(table) == [q.scale_key(CONFIG)]
