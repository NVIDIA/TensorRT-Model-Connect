# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MLCD FP8 quantization: weight scaling, scale table, calibration tool, engine build."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.mlcd import calibrate_fp8_scales, model  # noqa: E402
from families.mlcd import quantization as quantization_module  # noqa: E402
from families.mlcd.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    BLOCK_PROJECTIONS,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)
from families.mlcd.tests.test_precision import CFG, run_engine, tiny_weights  # noqa: E402
from tensorrt_model_connect import BuildRequest  # noqa: E402

KEY = "tiny"
LAYERS = CFG["num_hidden_layers"]
RELEASED = {
    "hidden_size": 1664,
    "num_hidden_layers": 48,
    "intermediate_size": 8192,
    "num_attention_heads": 16,
    "image_size": 336,
}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights and a scale table for every projection."""
    scales: dict[str, float | None] = {name: 0.05 for name in projections(LAYERS)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _key: scales)
    return tiny_weights(), scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """An all-zero weight gets the floor scale, not 0 (which would divide by zero)."""
    packed, scale = quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == quantization_module.WEIGHT_SCALE_FLOOR
    assert not packed.any()


def test_every_projection_is_quantized(tiny) -> None:
    """Six projections per block are FP8; nothing else is."""
    weights, _ = tiny
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    assert len(ctx.input_scales) == LAYERS * len(BLOCK_PROJECTIONS) == len(projections(LAYERS))
    weight = weights["vision_model.encoder.layers.1.mlp.fc1.weight"]
    assert ctx.matmul("vision_model.encoder.layers.1.mlp.fc1", weight) is not None
    assert ctx.matmul("vision_model.embeddings.patch_embedding", weight) is None


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection is built unquantized."""
    weights, scales = tiny
    name = "vision_model.encoder.layers.1.mlp.fc2"
    scales[name] = None
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    assert ctx.matmul(name, weights[name + ".weight"]) is None
    other = "vision_model.encoder.layers.0.mlp.fc2"
    assert ctx.matmul(other, weights[other + ".weight"]) is not None


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["vision_model.encoder.layers.0.self_attn.q_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, scales = tiny
    scales["vision_model.encoder.layers.7.mlp.fc1"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["vision_model.encoder.layers.0.mlp.fc1"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["vision_model.encoder.layers.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, KEY, LAYERS, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(weights, KEY, LAYERS, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    """A model config with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(tiny_weights(), scale_key(CFG), LAYERS, "fp8")


def test_committed_scales_cover_every_projection() -> None:
    """The released model config has a finite positive scale for every projection."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    released = scale_key(RELEASED)
    assert released == "mlcd-h1664-l48-i8192-n16-s336"
    assert released in table
    for key, scales in table.items():
        match = re.fullmatch(r"mlcd-h(\d+)-l(\d+)-i(\d+)-n(\d+)-s(\d+)", key)
        assert match, key
        assert list(scales) == projections(int(match.group(2))), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.75 * len(scales), f"{key}: too many projections left unquantized"
    assert all(value is not None for value in table[released].values())


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only block projections of the Transformers model are calibrated."""
    name = calibrate_fp8_scales.projection_name
    prefix = "vision_model.encoder.layers"
    assert name(f"{prefix}.3.mlp.fc1") == f"{prefix}.3.mlp.fc1"
    assert name(f"{prefix}.0.self_attn.q_proj") == f"{prefix}.0.self_attn.q_proj"
    assert name(f"{prefix}.47.self_attn.out_proj") == f"{prefix}.47.self_attn.out_proj"
    assert name(f"{prefix}.0.self_attn") is None
    assert name(f"{prefix}.0.layer_norm1") is None
    assert name("vision_model.embeddings.patch_embedding") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other blocks becomes None."""
    scales = {name: 0.01 for name in projections(5)}
    scales["vision_model.encoder.layers.4.mlp.fc2"] = 0.5
    scales["vision_model.encoder.layers.4.mlp.fc1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["vision_model.encoder.layers.4.mlp.fc2"] is None
    assert marked["vision_model.encoder.layers.4.mlp.fc1"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_config_enables_the_vision_modules() -> None:
    """The entries that disable modules named like ``*vision*`` are removed, nothing else."""
    base = {"quant_cfg": {"*weight_quantizer": {"num_bits": 8}, "*vision*": {"enable": False}}}
    assert calibrate_fp8_scales.calibration_config(base)["quant_cfg"] == {
        "*weight_quantizer": {"num_bits": 8}
    }
    assert "*vision*" in base["quant_cfg"]
    listed = {"quant_cfg": [{"quantizer_name": "*vision*", "enable": False}, {"a": 1}]}
    assert calibrate_fp8_scales.calibration_config(listed)["quant_cfg"] == [{"a": 1}]


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The fetch and calibrate commands reach their functions with the parsed arguments."""
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv", ["calibrate", "fetch", "--out", str(tmp_path / "images"), "--count", "10"]
    )
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path / "images", 10), (tmp_path, tmp_path, 512)]


@pytest.mark.parametrize(
    ("changes", "message"),
    [({"precision": "fp32"}, "fp16 only"), ({"quantization": "nvfp4"}, "fp8 quantization")],
)
def test_build_refuses_fp8_outside_fp16_and_other_formats(tmp_path, changes, message) -> None:
    """FP8 is built with fp16 only, and fp8 is the only format."""
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "mlcd", "image_to_pooled_features", "fp16"
    )
    request = replace(request, quantization="fp8")
    with pytest.raises((ValueError, NotImplementedError), match=message):
        model.build(replace(request, **changes), None)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_engine_tracks_float32(tiny) -> None:
    """The FP8 engine builds, keeps float32 I/O and tracks the float32 engine."""
    torch = pytest.importorskip("torch")
    weights, _ = tiny
    size = CFG["image_size"]
    pixels = torch.randn(1, 3, size, size, device="cuda")
    reference = run_engine(model.build_engine(weights, CFG, precision="fp32"), torch, pixels)
    ctx = make_quant_context(weights, KEY, LAYERS, "fp8")
    fp8 = model.build_engine(weights, CFG, precision="fp16", quant=ctx)
    actual = run_engine(fp8, torch, pixels)
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.9, cosine
