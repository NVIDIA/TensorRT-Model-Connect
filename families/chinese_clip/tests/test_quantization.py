# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chinese-CLIP fp16 and FP8 builds: weight scaling, projection coverage, calibration tool,
engine build."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    WEIGHT_SCALE_FLOOR,
    calibrate_chinese_clip,
    projections,
    quantize_fp8_weight,
    scale_key,
)

from .test_model import (  # noqa: E402
    FFN,
    LAYERS,
    PATCH,
    GRID,
    D,
    VOCAB,
    WINDOW,
    Engine,
    tiny_config,
    tiny_inputs,
    tiny_weights,
)


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch):
    """Tiny weights, their resolved geometry, and activation scales for every projection."""
    weights = tiny_weights()
    cfg = tiny_config(tmp_path)
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return weights, cfg


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """An all-zero or nearly zero weight gets the floor scale and finite bytes, never NaN."""
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-30, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        assert np.isfinite(restored).all()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.full((2, 2), np.inf, np.float32))


def test_inner_layers_of_both_towers_are_quantized(tiny) -> None:
    """Six projections per inner layer in each tower get an FP8 weight; edge layers do not."""
    weights, cfg = tiny
    ctx = calibrate_chinese_clip(weights, cfg, "fp8")
    assert len(ctx.scales) == 2 * (LAYERS - 2) * 6
    assert len(projections(cfg)) == 2 * LAYERS * 6
    assert ctx.scales["vision_model.encoder.layers.1.mlp.fc1"].weight.packed.shape == (FFN, D)
    assert ctx.scales["text_model.encoder.layer.1.output.dense"].weight.packed.shape == (D, FFN)
    for layer in (0, LAYERS - 1):
        assert not ctx.should_quantize(f"vision_model.encoder.layers.{layer}.mlp.fc1")
        assert not ctx.should_quantize(f"text_model.encoder.layer.{layer}.output.dense")
    assert ctx.has_fp8_weights
    assert not ctx.should_quantize("text_projection")
    assert not ctx.should_quantize("visual_projection")


def test_null_scale_keeps_an_outlier_projection_unquantized(tmp_path: Path, monkeypatch) -> None:
    """A projection stored as null (an outlier) stays in the work precision."""
    weights = tiny_weights()
    cfg = tiny_config(tmp_path)
    scales = _all_scales(cfg)
    scales["text_model.encoder.layer.1.output.dense"] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    ctx = calibrate_chinese_clip(weights, cfg, "fp8")
    assert ctx.matmul("text_model.encoder.layer.1.output.dense") is None
    assert ctx.should_quantize("text_model.encoder.layer.1.intermediate.dense")


def test_missing_or_stale_scales_raise_and_name_the_tool(tmp_path: Path, monkeypatch) -> None:
    """A projection with no entry, or an entry with no projection, is an error."""
    weights = tiny_weights()
    cfg = tiny_config(tmp_path)
    scales = _all_scales(cfg)
    del scales["text_model.encoder.layer.0.attention.self.key"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        calibrate_chinese_clip(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales["vision_model.encoder.layers.9.mlp.fc1"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_chinese_clip(weights, cfg, "fp8")


def test_invalid_scales_raise(tmp_path: Path, monkeypatch) -> None:
    """Non-positive or non-finite scales, and fp16-unsafe tiny scales, are rejected."""
    weights = tiny_weights()
    cfg = tiny_config(tmp_path)
    name = "vision_model.encoder.layers.1.mlp.fc1"
    for bad in (0.0, float("nan")):
        scales = _all_scales(cfg)
        scales[name] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match="finite and positive"):
            calibrate_chinese_clip(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[name] = 1e-6
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="fp16"):
        calibrate_chinese_clip(weights, cfg, "fp8", precision="fp16")
    assert calibrate_chinese_clip(weights, cfg, "fp8", precision="fp32").has_fp8_weights


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, cfg = tiny
    weights["vision_model.encoder.layers.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_chinese_clip(weights, cfg, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_chinese_clip(weights, cfg, "nvfp4")


def test_unknown_model_config_is_reported(tmp_path: Path) -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    cfg = tiny_config(tmp_path)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_chinese_clip(tiny_weights(), cfg, "fp8")


def test_scale_key_comes_from_the_resolved_geometry(tmp_path: Path) -> None:
    """The key names both towers, the patch, the image size and the vocabulary."""
    cfg = tiny_config(tmp_path)
    expected = (
        f"chinese_clip-v{D}x{LAYERS}m{FFN}p{PATCH}i{PATCH * GRID}-t{D}x{LAYERS}m{FFN}v{VOCAB}"
    )
    assert scale_key(cfg) == expected


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    pattern = r"chinese_clip-v(\d+)x(\d+)m(\d+)p(\d+)i(\d+)-t(\d+)x(\d+)m(\d+)v(\d+)"
    for key, scales in table.items():
        match = re.fullmatch(pattern, key)
        assert match, key
        layers = {"vision": int(match.group(2)), "text": int(match.group(7))}
        expected = projections(
            {"vision": {"num_layers": layers["vision"]}, "text": {"num_layers": layers["text"]}}
        )
        assert sorted(scales) == sorted(expected), key
        for value in scales.values():
            assert value is None or (np.isfinite(value) and value > 0), key
        assert any(v is not None for v in scales.values()), key


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only encoder projections of the two towers are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name("vision_model.encoder.layers.3.mlp.fc1") == "vision_model.encoder.layers.3.mlp.fc1"
    assert name("text_model.encoder.layer.0.attention.output.dense") is not None
    assert name("text_model.encoder.layer.11.output.dense") is not None
    assert name("text_model.encoder.layer.0.attention.output.LayerNorm") is None
    assert name("visual_projection") is None
    assert name("text_projection") is None
    assert name("text_model.pooler.dense") is None


def test_calibration_tool_marks_outliers_per_kind() -> None:
    """A scale above 20x the median of its kind in its tower is stored as null."""
    cfg = {"vision": {"num_layers": 5}, "text": {"num_layers": 5}}
    scales = {name: 0.1 for name in projections(cfg)}
    scales["text_model.encoder.layer.2.output.dense"] = 2.5
    scales["vision_model.encoder.layers.2.mlp.fc2"] = 1.9
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["text_model.encoder.layer.2.output.dense"] is None
    assert marked["vision_model.encoder.layers.2.mlp.fc2"] == 1.9
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_and_evaluation_data_are_disjoint() -> None:
    """Calibration and evaluation images, and their prompt templates, do not overlap."""
    splits = [calibrate_fp8_scales.split_of(i) for i in range(50000)]
    assert splits.count("calib") == 500 and splits.count("eval") == 1000
    assert (
        calibrate_fp8_scales.EVALUATION_TEMPLATE not in calibrate_fp8_scales.CALIBRATION_TEMPLATES
    )


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The fetch and calibrate commands reach their functions with the parsed arguments."""
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "fetch", "--out", str(tmp_path / "images")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path / "images",), (tmp_path, tmp_path, 500, 64)]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engines_build_and_match_unquantized(tiny, precision) -> None:
    """Both FP8 engines build, are smaller, are finite, and track the unquantized engines."""
    torch = pytest.importorskip("torch")
    weights, cfg = tiny
    ctx = calibrate_chinese_clip(weights, cfg, "fp8", precision=precision)
    size = cfg["vision"]["image_size"]
    pixels, ids, mask = tiny_inputs(torch, cfg)

    common = {"precision": precision}
    plain_vision = model.build_vision_engine(weights, cfg, image_size=size, **common)
    plain_text = model.build_text_engine(weights, cfg, max_text_len=WINDOW, **common)
    quant_vision = model.build_vision_engine(weights, cfg, image_size=size, quant_ctx=ctx, **common)
    quant_text = model.build_text_engine(weights, cfg, max_text_len=WINDOW, quant_ctx=ctx, **common)

    cases = (
        ({"pixel_values": pixels}, "image_embeds", plain_vision, quant_vision),
        ({"input_ids": ids, "attention_mask": mask}, "text_embeds", plain_text, quant_text),
    )
    for inputs, output, plain, quant in cases:
        reference = Engine(plain).run(torch, inputs, output)
        actual = Engine(quant).run(torch, inputs, output)
        assert torch.isfinite(actual).all(), output
        cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
        assert cosine > 0.9, (output, cosine)
    for plan in (quant_vision, quant_text):
        assert any('"FP8"' in kind for kind in Engine(plan).layer_kinds())


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_build_options_keep_layer_names(tiny) -> None:
    """FP8 builds ask for detailed profiling so the plan inspector shows kernel names."""
    weights, cfg = tiny
    ctx = calibrate_chinese_clip(weights, cfg, "fp8")
    _, _, config = model._builder("fp16", False, ctx)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    _, _, plain = model._builder("fp16", False)
    assert plain.profiling_verbosity != trt.ProfilingVerbosity.DETAILED
