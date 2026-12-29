# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BridgeTower FP8 quantization: weight scaling, projection coverage, calibration tool, engines."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

pytest.importorskip("tensorrt")

from families.bridgetower import calibrate_fp8_scales  # noqa: E402
from families.bridgetower import quantization as quantization_module  # noqa: E402
from families.bridgetower.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    CROSS_PROJECTIONS,
    TEXT_PROJECTIONS,
    VISION_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    calibrate_bridgetower,
    projections,
    quantize_fp8_weight,
    scale_key,
    weight_key,
)

from .test_model import _tiny_config_dict  # noqa: E402
from .test_precision import cosine, run_engines, tiny_model  # noqa: E402

VISION = "vision_model.visual.transformer.resblocks"
TEXT = "text_model.encoder.layer"
CROSS_TEXT = "cross_modal_text_layers"
CROSS_IMAGE = "cross_modal_image_layers"

# config.json of BridgeTower/bridgetower-large-itm-mlm-itc, the fields the scale key reads.
_LARGE = {
    "hidden_size": 1024,
    "num_hidden_layers": 6,
    "text_config": {"hidden_size": 1024, "num_hidden_layers": 24, "intermediate_size": 4096},
    "vision_config": {
        "hidden_size": 1024,
        "num_hidden_layers": 24,
        "patch_size": 14,
        "image_size": 294,
    },
}


def _weights(cfg: dict, seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights for every quantizable projection at the tiny config's shapes."""
    rng = np.random.default_rng(seed)
    width = cfg["hidden_size"]
    inner = cfg["text_config"]["intermediate_size"]
    shapes = {
        ".attn.in_proj": (3 * width, width),
        ".mlp.c_fc": (4 * width, width),
        ".mlp.c_proj": (width, 4 * width),
        "intermediate.dense": (inner, width),
    }
    weights = {}
    for name in projections(cfg):
        shape = next((s for tail, s in shapes.items() if name.endswith(tail)), (width, width))
        if name.startswith(TEXT) and name.endswith(".output.dense") and ".attention." not in name:
            shape = (width, inner)
        if (
            name.startswith("cross_modal")
            and name.endswith(".output.dense")
            and "attention." not in name
        ):
            shape = (width, inner)
        weights[weight_key(name)] = rng.normal(0, 0.02, shape).astype(np.float32)
    return weights


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(monkeypatch):
    """Weights, the config, and activation scales for every projection."""
    cfg = _tiny_config_dict()
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return _weights(cfg), cfg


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
        assert np.isfinite(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).all()
    with pytest.raises(ValueError, match="non-finite"):
        quantize_fp8_weight(np.full((2, 2), np.nan, np.float32))


def test_every_encoder_and_cross_modal_projection_is_quantized(tiny) -> None:
    """All attention and MLP projections of the three stacks; bridges and heads stay."""
    weights, cfg = tiny
    ctx = calibrate_bridgetower(weights, cfg, "fp8")
    vision, text, cross = 3, 3, 2
    assert len(ctx.scales) == (
        vision * len(VISION_PROJECTIONS)
        + text * len(TEXT_PROJECTIONS)
        + 2 * cross * len(CROSS_PROJECTIONS)
    )
    assert ctx.scales[f"{VISION}.2.attn.in_proj"].weight.packed.shape == (3 * 64, 64)
    assert ctx.should_quantize(f"{CROSS_IMAGE}.1.crossattention.self.key")
    for name in (
        "cross_modal_text_transform",
        "cross_modal_image_transform",
        "cross_modal_text_link_tower.0",
        "cross_modal_text_pooler.dense",
        "itm_score.fc",
        "itc_image_head.fc",
    ):
        assert not ctx.should_quantize(name)
    assert ctx.has_fp8_weights


def test_null_scale_keeps_an_outlier_projection_unquantized(monkeypatch) -> None:
    """A projection stored as null (an outlier) stays in the work precision."""
    cfg = _tiny_config_dict()
    scales = _all_scales(cfg)
    scales[f"{TEXT}.0.output.dense"] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    ctx = calibrate_bridgetower(_weights(cfg), cfg, "fp8")
    assert ctx.matmul(f"{TEXT}.0.output.dense") is None
    assert ctx.should_quantize(f"{TEXT}.0.intermediate.dense")


def test_missing_or_stale_scales_raise_and_name_the_tool(monkeypatch) -> None:
    """A projection with no entry, or an entry with no projection, is an error."""
    cfg = _tiny_config_dict()
    weights = _weights(cfg)
    scales = _all_scales(cfg)
    del scales[f"{CROSS_TEXT}.1.attention.self.key"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        calibrate_bridgetower(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[f"{VISION}.3.mlp.c_fc"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_bridgetower(weights, cfg, "fp8")


def test_invalid_scales_raise(monkeypatch) -> None:
    """Non-positive or non-finite scales, and fp16-unsafe tiny scales, are rejected."""
    cfg = _tiny_config_dict()
    weights = _weights(cfg)
    name = f"{VISION}.0.mlp.c_fc"
    for bad in (0.0, float("nan")):
        scales = _all_scales(cfg)
        scales[name] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match="finite and positive"):
            calibrate_bridgetower(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[name] = 1e-6
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="fp16"):
        calibrate_bridgetower(weights, cfg, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, cfg = tiny
    weights[f"{TEXT}.0.intermediate.dense.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_bridgetower(weights, cfg, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_bridgetower(weights, cfg, "nvfp4")


def test_unknown_model_config_is_reported() -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    cfg = _tiny_config_dict()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_bridgetower(_weights(cfg), cfg, "fp8")


def test_scale_key_comes_from_the_config() -> None:
    """The key names both towers, the patch, the image size and the cross-modal stack."""
    assert scale_key(_LARGE) == "bridgetower-v1024x24p14i294-t1024x24m4096-c1024x6"


def test_committed_scales_cover_every_projection() -> None:
    """The committed table has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert scale_key(_LARGE) in table
    for key, scales in table.items():
        match = re.fullmatch(
            r"bridgetower-v(\d+)x(\d+)p(\d+)i(\d+)-t(\d+)x(\d+)m(\d+)-c(\d+)x(\d+)", key
        )
        assert match, key
        cfg = {
            "num_hidden_layers": int(match.group(9)),
            "vision_config": {"num_hidden_layers": int(match.group(2))},
            "text_config": {"num_hidden_layers": int(match.group(6))},
        }
        assert sorted(scales) == sorted(projections(cfg)), key
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key
        assert any(v is not None for v in scales.values()), key


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only the encoder and cross-modal projections are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name(f"bridgetower.{VISION}.3.attn.in_proj") == f"{VISION}.3.attn.in_proj"
    assert (
        name(f"bridgetower.{TEXT}.0.attention.output.dense") == f"{TEXT}.0.attention.output.dense"
    )
    assert name(f"bridgetower.{CROSS_IMAGE}.5.crossattention.self.value") is not None
    assert name(f"bridgetower.{VISION}.3.attn") is None
    assert name("bridgetower.cross_modal_text_transform") is None
    assert name("bridgetower.cross_modal_image_pooler.dense") is None
    assert name("itm_score.fc") is None


def test_calibration_queries_mix_matching_other_and_long_captions() -> None:
    """Each calibration image gets its caption, another image's caption and sometimes long ones."""
    captions = [[f"c{i}-{k}" for k in range(5)] for i in range(10)]
    texts = calibrate_fp8_scales.calibration_texts(captions, 0)
    assert texts[:3] == ["c0-0", "c7-1", "c0-0 c0-1 c0-2 c0-3 c0-4"]
    assert len(texts) == 4
    assert texts[3].startswith("c0-0 c0-1 c0-2 c0-3 c0-4 c1-0") and texts[3].endswith("c9-4")
    assert calibrate_fp8_scales.calibration_texts(captions, 4) == [
        "c4-0",
        "c1-1",
        "c4-0 c4-1 c4-2 c4-3 c4-4",
    ]
    assert calibrate_fp8_scales.calibration_texts(captions, 5) == ["c5-0", "c2-1"]


def test_outliers_are_marked_per_kind() -> None:
    """A scale above 20x the median of its kind becomes None; other kinds are untouched."""
    scales = {f"{VISION}.{i}.mlp.c_proj": 0.01 for i in range(5)}
    scales[f"{VISION}.4.mlp.c_proj"] = 0.5
    scales.update({f"{TEXT}.{i}.output.dense": 1.0 for i in range(3)})
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked[f"{VISION}.4.mlp.c_proj"] is None
    assert marked[f"{VISION}.0.mlp.c_proj"] == 0.01
    assert all(marked[f"{TEXT}.{i}.output.dense"] == 1.0 for i in range(3))


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The fetch and calibrate commands reach their functions with the parsed arguments."""
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_pairs", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "fetch", "--out", str(tmp_path), "--count", "10"])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--pairs", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 10), (tmp_path, tmp_path, 128)]


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_engines_track_the_fp16_engines(tmp_path: Path, monkeypatch) -> None:
    """The three FP8 engines build, are finite and track the fp16 engines."""
    import torch

    model_dir, cfg, weights = tiny_model(tmp_path)
    raw = json.loads((model_dir / "config.json").read_text())
    monkeypatch.setattr(
        quantization_module, "load_activation_scales", lambda _cfg: _all_scales(raw, 6.0 / 448)
    )
    quant = calibrate_bridgetower(weights.tensors, raw, "fp8", precision="fp16")
    assert len(quant.scales) == len(projections(raw))
    reference = run_engines(cfg, weights, "fp16")
    fp8 = run_engines(cfg, weights, "fp16", quant)
    for name, value in fp8.items():
        assert torch.isfinite(value).all(), name
        assert cosine(value, reference[name]) > 0.98, name
