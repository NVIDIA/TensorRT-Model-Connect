# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AIMv2 FP8 self-quantization: weight scales, build-time calibration, recipe, tiny engine."""

from __future__ import annotations

from dataclasses import replace

import ml_dtypes
import numpy as np
import pytest

from families.aimv2 import quantization
from families.aimv2.tests.test_precision import CFG, run_engine, tiny_weights
from tensorrt_model_connect import BuildRequest

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
RUNTIME = {"image_mean": MEAN, "image_std": STD}


def test_weight_scale_is_amax_over_448_and_round_trips() -> None:
    rng = np.random.default_rng(1)
    weight = rng.normal(0.0, 0.3, (32, 48)).astype(np.float32)
    packed, scale = quantization.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: the error is at most half a step (1/16 relative).
    assert np.all(np.abs(restored - weight) <= np.abs(weight) / 16 + scale * 2.0**-9)


def test_zero_weight_is_rejected() -> None:
    with pytest.raises(ValueError, match="amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_calibration_images_are_seeded_and_span_the_pixel_range() -> None:
    first = quantization.calibration_images(32, 8)
    second = quantization.calibration_images(32, 8)
    assert len(first) == 8
    assert all(image.shape == (32, 32, 3) and image.dtype == np.uint8 for image in first)
    assert all(np.array_equal(a, b) for a, b in zip(first, second, strict=True))
    stacked = np.stack(first)
    assert stacked.min() == 0 and stacked.max() == 255
    assert len({image.tobytes() for image in first}) == 8
    pixels = quantization.calibration_pixels(32, MEAN, STD, 8)
    assert pixels.shape == (8, 3, 32, 32) and pixels.dtype == np.float32
    expected = (stacked[0, 5, 7] / 255.0 - np.asarray(MEAN)) / np.asarray(STD)
    np.testing.assert_allclose(pixels[0, :, 5, 7], expected, atol=1e-6)


def test_calibration_forward_matches_transformers() -> None:
    """The calibration amax equals the projection inputs of the Transformers vision model."""
    torch = pytest.importorskip("torch")
    from transformers import Aimv2VisionConfig, Aimv2VisionModel

    config = Aimv2VisionConfig(
        hidden_size=CFG["hidden_size"],
        intermediate_size=CFG["intermediate_size"],
        num_hidden_layers=CFG["num_hidden_layers"],
        num_attention_heads=CFG["num_attention_heads"],
        image_size=CFG["image_size"],
        patch_size=CFG["patch_size"],
        rms_norm_eps=CFG["rms_norm_eps"],
        hidden_act="silu",
        use_head=True,
    )
    reference = Aimv2VisionModel(config).eval()
    weights = tiny_weights()
    state = {
        key: torch.from_numpy(weights[f"vision_model.{key}"]) for key in reference.state_dict()
    }
    reference.load_state_dict(state)
    pixels = quantization.calibration_pixels(CFG["image_size"], MEAN, STD, 3)
    expected = {}

    def hook(name):
        def record(module, inputs):
            value = float(inputs[0].abs().max())
            expected[name] = max(expected.get(name, 0.0), value)

        return record

    stems = {
        f"{index}.{stem}"
        for index in range(CFG["num_hidden_layers"])
        for stem in quantization.PROJECTIONS
    }
    for name, module in reference.named_modules():
        if name.removeprefix("encoder.layers.") in stems:
            module.register_forward_pre_hook(hook(f"vision_model.{name}"))
    with torch.inference_mode():
        reference(pixel_values=torch.from_numpy(pixels))
    actual = quantization.calibrate_input_amax(CFG, weights, pixels)
    assert set(actual) == set(quantization.module_names(CFG["num_hidden_layers"]))
    for name, value in actual.items():
        assert value == pytest.approx(expected[name], rel=1e-4), name


def test_every_projection_is_quantized_and_outlier_blocks_are_skipped(monkeypatch) -> None:
    weights = tiny_weights()
    context = quantization.build_quant_context(CFG, RUNTIME, weights, "fp8")
    assert set(context.projections) == set(quantization.module_names(CFG["num_hidden_layers"]))
    amax = quantization.calibrate_input_amax(
        CFG, weights, quantization.calibration_pixels(CFG["image_size"], MEAN, STD)
    )
    for name, projection in context.projections.items():
        assert projection.input_scale == pytest.approx(amax[name] / 448.0)
        assert projection.weight_scale == pytest.approx(
            np.abs(weights[f"{name}.weight"]).max() / 448.0
        )
    halved = quantization.build_quant_context(
        CFG, RUNTIME, weights, "fp8", input_scale_multiplier=0.5
    )
    for name, projection in halved.projections.items():
        assert projection.input_scale == pytest.approx(context.projections[name].input_scale / 2)
    # A block with massive down-projection inputs keeps its whole feed-forward network fp16.
    down = f"{quantization.ENCODER}.1.ffn.down_proj"
    four = {f"{quantization.ENCODER}.{layer}.ffn.down_proj": 1.0 for layer in range(4)}
    four[f"{quantization.ENCODER}.2.ffn.down_proj"] = 25.0
    assert quantization.outlier_blocks(four, 4) == [2]
    original = quantization.calibrate_input_amax

    def massive(*args):
        amax = original(*args)
        amax[down] *= 1000.0
        return amax

    monkeypatch.setattr(quantization, "calibrate_input_amax", massive)
    # Two blocks: the median is the mean of both, so scale the threshold for this tiny model.
    monkeypatch.setattr(quantization, "OUTLIER_RATIO", 1.5)
    skipped = quantization.build_quant_context(CFG, RUNTIME, weights, "fp8")
    assert sorted(skipped.projections) == sorted(
        name
        for name in quantization.module_names(CFG["num_hidden_layers"])
        if ".1.ffn." not in name
    )


def test_refusals() -> None:
    weights = tiny_weights()
    with pytest.raises(NotImplementedError, match="fp8"):
        quantization.build_quant_context(CFG, RUNTIME, weights, "nvfp4")
    quantized = dict(weights)
    quantized["vision_model.encoder.layers.0.ffn.up_proj.weight_scale"] = np.ones(1, np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantization.build_quant_context(CFG, RUNTIME, quantized, "fp8")
    missing = dict(weights)
    del missing["vision_model.encoder.layers.1.ffn.down_proj.weight"]
    with pytest.raises(ValueError, match="no weight"):
        quantization.build_quant_context(CFG, RUNTIME, missing, "fp8")


def test_fp8_requests_need_fp16(tmp_path) -> None:
    from families.aimv2.model import build, build_engine

    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "aimv2", "image_to_embedding", "fp32"
    )
    with pytest.raises(NotImplementedError, match="fp16"):
        build(replace(request, quantization="fp8"), None)
    context = quantization.QuantContext({})
    with pytest.raises(ValueError, match="fp16"):
        build_engine(tiny_weights(), CFG, precision="fp32", quant_ctx=context)


@pytest.mark.gpu
@pytest.mark.trt
def test_tiny_fp8_engine_has_fp8_layers_and_tracks_fp16() -> None:
    torch = pytest.importorskip("torch")
    import tensorrt as trt

    from families.aimv2 import model

    weights = tiny_weights()
    context = quantization.build_quant_context(CFG, RUNTIME, weights, "fp8")
    plan = model.build_engine(weights, CFG, precision="fp16", quant_ctx=context)
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info
    pixels = torch.from_numpy(
        quantization.calibration_pixels(CFG["image_size"], MEAN, STD, 1)
    ).cuda()
    reference = run_engine(model.build_engine(weights, CFG, precision="fp16"), torch, pixels)
    actual = run_engine(plan, torch, pixels)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.99, cosine
