# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""d1 FP8: scale rounding, weight quantization, the projection set, the calibration prompts, the
build options and the Q/DQ graph of one projection."""

import numpy as np
import pytest
import tensorrt as trt
import torch

from families.d1 import quantization as q
from families.d1.cli import BuildRequest, normalize_build_request
from families.d1.graph import Graph
from tensorrt_model_connect.build import BuildRequest as SharedBuildRequest

LAYER_TYPES = ["conv", "conv", "full_attention", "conv"]


@pytest.mark.parametrize("value", [1e-6, 0.0123, 0.5, 1.0, 3.3, 448.0 / 7])
def test_bf16_ceil_is_the_next_bf16_value(value):
    rounded = q.bf16_ceil(value)
    as_bf16 = float(torch.tensor(rounded, dtype=torch.float32).to(torch.bfloat16).float())
    assert as_bf16 == rounded >= value
    assert rounded <= value * (1 + 2**-7)


@pytest.mark.parametrize("value", [0.0, -1.0, float("inf"), float("nan")])
def test_bf16_ceil_rejects_unusable_scales(value):
    with pytest.raises(ValueError):
        q.bf16_ceil(value)


def test_fp8_weight_round_trip():
    torch.manual_seed(0)
    weight = (torch.randn(64, 96) * 0.05).to(torch.bfloat16)
    weight[3, 7] = 0.9
    packed, scale = q.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (64, 96)
    assert scale == q.bf16_ceil(0.9 / 448.0)
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float() * scale
    reference = weight.float()
    # e4m3 keeps 3 mantissa bits: at most half a step (1/16 relative) above the subnormal range.
    tolerance = reference.abs() / 16 + scale * 2.0**-9
    assert bool(((restored - reference).abs() <= tolerance).all())
    assert float(restored.abs().max()) == pytest.approx(0.9, rel=1 / 16)


def test_fp8_weight_rejects_zero_weights():
    with pytest.raises(ValueError, match="nonzero"):
        q.quantize_fp8_weight(torch.zeros(4, 4, dtype=torch.bfloat16))


def test_projection_names_follow_the_layer_types():
    names = q.projection_names({"layer_types": LAYER_TYPES})
    prefix = "model.language_model.layers."
    assert len(names) == 3 * 5 + 6
    assert f"{prefix}0.conv.in_proj" in names and f"{prefix}0.conv.out_proj" in names
    assert f"{prefix}2.self_attn.q_proj" in names and f"{prefix}2.conv.in_proj" not in names
    assert not any(name.endswith("self_attn.out_proj") for name in names)
    assert all(
        f"{prefix}{i}.feed_forward.{w}" in names for i in range(4) for w in ("w1", "w2", "w3")
    )
    assert not any("vision" in name or "projector" in name or "embed" in name for name in names)


def test_calibration_prompts_cover_text_json_long_and_images():
    prompts = q.calibration_prompts()
    assert len(prompts) == len(q._STATES) + len(q._JSON_STATES) + 2 + 2 * len(q._IMAGE_SIZES)
    assert any(state is None and sizes for state, _, sizes in prompts)
    assert any(len(sizes) == 2 for _, _, sizes in prompts)
    assert max(len(state or "") for state, _, _ in prompts) > 5000
    kinds = {question.get("type", "choice") for _, question, _ in prompts}
    assert kinds == {"noul", "score", "choice"}
    for _, question, _ in prompts:
        assert q._question_text(question).endswith("<|im_end|>\n<|im_start|>assistant\n")


def test_calibration_images_are_deterministic():
    first, second = q._image(3, (512, 384)), q._image(3, (512, 384))
    assert first.size == (512, 384) and first.mode == "RGB"
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert not np.array_equal(np.asarray(first), np.asarray(q._image(4, (512, 384))))


def test_fp8_build_options():
    settings = trt.Builder(trt.Logger(trt.Logger.ERROR)).create_builder_config()
    routes = settings.build_route
    q.configure_build(settings)
    assert settings.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    assert settings.build_route == routes


def test_quantization_request_policy(tmp_path):
    assert BuildRequest(tmp_path).quantization == "none"
    assert BuildRequest(tmp_path, quantization="fp8").quantization == "fp8"
    for value in ("nvfp4", "int4_awq", "", None):
        with pytest.raises(ValueError):
            BuildRequest(tmp_path, quantization=value)
    shared = dict(
        model_dir=tmp_path,
        output_path=tmp_path / "d1.bundle",
        family="d1",
        task="structured_decision",
        precision="bf16",
    )
    assert normalize_build_request(SharedBuildRequest(**shared)).quantization == "none"
    assert (
        normalize_build_request(SharedBuildRequest(**shared, quantization="fp8")).quantization
        == "fp8"
    )
    with pytest.raises(ValueError):
        normalize_build_request(SharedBuildRequest(**shared, quantization="nvfp4"))


def _layers(network):
    return [network.get_layer(i) for i in range(network.num_layers)]


def test_fp8_projection_graph():
    torch.manual_seed(0)
    name = "model.language_model.layers.0.feed_forward.w1"
    weights = {name + ".weight": (torch.randn(32, 16) * 0.1).to(torch.bfloat16)}
    builder = trt.Builder(trt.Logger(trt.Logger.ERROR))
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = Graph(network, weights, q.FP8Projections({name: 0.01}))
    x = network.add_input("x", trt.bfloat16, (-1, 16))
    y = g.linear(x, "model.language_model.layers.0.feed_forward.w1", bias=False)
    assert y.dtype == trt.bfloat16 and tuple(y.shape) == (-1, 32)
    layers = _layers(network)
    kinds = [layer.type for layer in layers]
    assert kinds.count(trt.LayerType.QUANTIZE) == 1 and kinds.count(trt.LayerType.DEQUANTIZE) == 2
    constants = [layer for layer in layers if layer.type == trt.LayerType.CONSTANT]
    assert any(
        layer.get_output(0).dtype == trt.fp8 and tuple(layer.get_output(0).shape) == (32, 16)
        for layer in constants
    )
    # A projection without a scale and every other weight stay BF16.
    other = "model.language_model.layers.0.feed_forward.w3"
    weights[other + ".weight"] = weights[name + ".weight"].clone()
    before = network.num_layers
    g.linear(x, other, bias=False)
    added = _layers(network)[before:]
    assert not any(
        layer.type in (trt.LayerType.QUANTIZE, trt.LayerType.DEQUANTIZE) for layer in added
    )
