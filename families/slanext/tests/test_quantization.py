# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.slanext import calibrate_fp8_scales as calibration
from families.slanext import quantization as q
from families.slanext.config import VISION
from families.slanext.model import build
from tensorrt_model_connect import BuildRequest


def _weights():
    rng = np.random.default_rng(0)
    return {
        f"{name}.weight": rng.standard_normal((4, 8)).astype(np.float32)
        for name in q.projections(VISION)
    }


def test_weight_scale_round_trips_within_fp8_resolution():
    weight = np.random.default_rng(1).standard_normal((64, 32)).astype(np.float32)
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16


def test_zero_weight_gets_the_scale_floor():
    _, scale = q.quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == q.WEIGHT_SCALE_FLOOR


def test_committed_table_covers_every_mlp_projection_and_nothing_else():
    table = json.loads((Path(q.__file__).parent / q.ACTIVATION_SCALES_FILENAME).read_text())
    scales = table[q.scale_key(VISION)]
    assert sorted(scales) == sorted(q.projections(VISION))
    assert len(scales) == 2 * VISION["num_hidden_layers"]
    assert all(np.isfinite(v) and v > 0 for v in scales.values())


def test_context_quantizes_only_the_mlp():
    ctx = q.make_quant_context(_weights(), VISION)
    assert ctx.should_quantize("backbone.vision_tower.layers.0.mlp.lin1")
    assert ctx.should_quantize("backbone.vision_tower.layers.11.mlp.lin2")
    assert not ctx.should_quantize("backbone.vision_tower.layers.0.attn.qkv")
    assert not ctx.should_quantize("head.structure_generator.fc1")


def test_unknown_model_config_names_the_calibration_tool():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        q.make_quant_context(_weights(), dict(VISION, image_size=640))


def test_already_quantized_checkpoint_is_rejected():
    weights = _weights()
    weights["backbone.vision_tower.layers.0.mlp.lin1.weight_scale"] = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        q.make_quant_context(weights, VISION)


def test_missing_projection_weight_is_rejected():
    weights = _weights()
    del weights["backbone.vision_tower.layers.3.mlp.lin2.weight"]
    with pytest.raises(ValueError, match="layers.3.mlp.lin2"):
        q.make_quant_context(weights, VISION)


def test_calibration_tool_targets_the_scaled_projections():
    assert set(calibration.module_names().values()) == set(q.projections(VISION))
    args = calibration.parse_args(["--checkpoint", "c", "--images", "i", "--output", "o.json"])
    assert args.device == "cuda" and args.output == Path("o.json")


def test_fp8_requires_the_fp16_encoder(tmp_path):
    request = BuildRequest(
        tmp_path, tmp_path / "t.bundle", "slanext", "images_text_to_text", "fp32"
    )
    with pytest.raises(ValueError, match="fp16"):
        build(replace(request, quantization="fp8"), None)
    with pytest.raises(ValueError):
        build(replace(request, precision="fp16", quantization="nvfp4"), None)


def test_fp8_projection_builds_an_fp8_gemm():
    trt = pytest.importorskip("tensorrt")
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    name = q.projections(VISION)[0]
    ctx = q.SlanextQuantContext({name: 0.01})
    x = network.add_input("x", trt.float16, (64, 32))
    y = ctx.matmul(network, x, name, np.random.default_rng(2).standard_normal((16, 32)))
    y.name = "y"
    network.mark_output(y)
    config = builder.create_builder_config()
    assert builder.build_serialized_network(network, config) is not None
