# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViLT FP8 quantization: weight scaling, projection coverage, calibration tool, engine build."""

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
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    calibrate_vilt,
    projections,
    quantize_fp8_weight,
    scale_key,
)
from .test_model import LAYERS, LENGTH, Engine, tiny_config, tiny_inputs, tiny_weights  # noqa: E402

PREFIX = "vilt.encoder.layer"


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights, their config, and activation scales for every projection."""
    cfg = tiny_config()
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return tiny_weights(), cfg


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


def test_every_transformer_projection_is_quantized(tiny) -> None:
    """Six projections per layer; the pooler and the classifier stay unquantized."""
    weights, cfg = tiny
    ctx = calibrate_vilt(weights, cfg, "fp8")
    assert len(ctx.scales) == LAYERS * len(LAYER_PROJECTIONS)
    assert ctx.should_quantize(f"{PREFIX}.1.output.dense")
    for name in ("vilt.pooler.dense", "classifier.0", "classifier.3"):
        assert not ctx.should_quantize(name)
    assert ctx.has_fp8_weights


def test_null_scale_keeps_an_outlier_projection_unquantized(monkeypatch) -> None:
    """A projection stored as null (an outlier) stays in the work precision."""
    cfg = tiny_config()
    scales = _all_scales(cfg)
    scales[f"{PREFIX}.0.output.dense"] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    ctx = calibrate_vilt(tiny_weights(), cfg, "fp8")
    assert ctx.matmul(f"{PREFIX}.0.output.dense") is None
    assert ctx.should_quantize(f"{PREFIX}.0.intermediate.dense")


def test_missing_or_stale_scales_raise_and_name_the_tool(monkeypatch) -> None:
    """A projection with no entry, or an entry with no projection, is an error."""
    cfg = tiny_config()
    scales = _all_scales(cfg)
    del scales[f"{PREFIX}.1.attention.attention.key"]
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        calibrate_vilt(tiny_weights(), cfg, "fp8")
    scales = _all_scales(cfg)
    scales[f"{PREFIX}.9.output.dense"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_vilt(tiny_weights(), cfg, "fp8")


def test_invalid_scales_raise(monkeypatch) -> None:
    """Non-positive or non-finite scales, and fp16-unsafe tiny scales, are rejected."""
    cfg = tiny_config()
    name = f"{PREFIX}.0.intermediate.dense"
    for bad in (0.0, float("nan")):
        scales = _all_scales(cfg)
        scales[name] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match="finite and positive"):
            calibrate_vilt(tiny_weights(), cfg, "fp8")
    scales = _all_scales(cfg)
    scales[name] = 1e-6
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="fp16"):
        calibrate_vilt(tiny_weights(), cfg, "fp8", precision="fp16")
    assert calibrate_vilt(tiny_weights(), cfg, "fp8", precision="fp32").has_fp8_weights


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, cfg = tiny
    weights[f"{PREFIX}.0.output.dense.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_vilt(weights, cfg, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_vilt(weights, cfg, "nvfp4")


def test_unknown_model_config_is_reported() -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_vilt(tiny_weights(), tiny_config(), "fp8")


def test_scale_key_comes_from_the_config() -> None:
    """The key names the width, depth, MLP size, patch and the answer count."""
    cfg = tiny_config()
    assert scale_key(cfg) == "vilt-h64x2m128p32-a5"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        match = re.fullmatch(r"vilt-h(\d+)x(\d+)m(\d+)p(\d+)-a(\d+)", key)
        assert match, key
        assert sorted(scales) == sorted(projections({"num_hidden_layers": int(match.group(2))}))
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key
        assert any(v is not None for v in scales.values()), key


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only the transformer projections are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name(f"{PREFIX}.3.attention.attention.query") == f"{PREFIX}.3.attention.attention.query"
    assert name(f"{PREFIX}.0.output.dense") is not None
    assert name(f"{PREFIX}.0.attention.output.dense") is not None
    assert name("vilt.pooler.dense") is None
    assert name("classifier.0") is None
    assert name("vilt.embeddings.patch_embeddings.projection") is None


def test_calibration_tool_splits_and_marks_outliers() -> None:
    """Even rows calibrate, odd rows evaluate; a 20x-median scale is stored as null."""
    assert [calibrate_fp8_scales.split_of(i) for i in range(4)] == ["calib", "eval"] * 2
    scales = {name: 0.1 for name in projections({"num_hidden_layers": 5})}
    scales[f"{PREFIX}.2.output.dense"] = 2.5
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked[f"{PREFIX}.2.output.dense"] is None
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    """The fetch and calibrate commands reach their functions with the parsed arguments."""
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_questions", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "fetch", "--out", str(tmp_path / "vqa")])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--data", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path / "vqa",), (tmp_path, tmp_path, 512)]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engine_builds_and_matches_unquantized(tiny, precision) -> None:
    """The FP8 engine builds, is finite, carries FP8 layers and tracks the unquantized one."""
    torch = pytest.importorskip("torch")
    weights, cfg = tiny
    ctx = calibrate_vilt(weights, cfg, "fp8", precision=precision)
    inputs = tiny_inputs(torch)
    plain = Engine(model.build_engine(weights, cfg, LENGTH, precision=precision))
    quant_plan = model.build_engine(weights, cfg, LENGTH, precision=precision, quant_ctx=ctx)
    quant = Engine(quant_plan)
    expected = plain.run(torch, inputs, "logits")
    got = quant.run(torch, inputs, "logits")
    assert torch.isfinite(got).all()
    assert torch.nn.functional.cosine_similarity(expected, got, dim=0).item() > 0.9
    assert any('"FP8"' in kind for kind in quant.layer_kinds())
