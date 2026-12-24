# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AltCLIP FP8 quantization: weight scaling, projection coverage, calibration tool, engines."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.altclip import calibrate_fp8_scales  # noqa: E402
from families.altclip import quantization as quantization_module  # noqa: E402
from families.altclip.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

from .test_precision import IMAGE, LAYERS, run_engine, tiny_config, tiny_weights  # noqa: E402

PREFIX = "vision_model.encoder.layers"


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(monkeypatch):
    weights, cfg = tiny_weights(), tiny_config()
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return weights, cfg


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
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


def test_encoder_projections_are_quantized_and_the_rest_is_not(tiny) -> None:
    """Six projections per encoder layer; the patch embedding and projection stay unquantized."""
    weights, cfg = tiny
    ctx = make_quant_context(weights, cfg, "fp8")
    assert len(ctx.scales) == LAYERS * len(LAYER_PROJECTIONS)
    for name in ("vision_model.embeddings.patch_embedding", "visual_projection"):
        assert not ctx.should_quantize(name)
        assert ctx.matmul(name) is None
    assert ctx.has_fp8_weights


def test_null_missing_and_stale_scales(monkeypatch) -> None:
    """null keeps a projection unquantized; a missing or extra entry is an error."""
    weights, cfg = tiny_weights(), tiny_config()
    scales = _all_scales(cfg)
    scales[f"{PREFIX}.0.mlp.fc2"] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    assert make_quant_context(weights, cfg, "fp8").matmul(f"{PREFIX}.0.mlp.fc2") is None
    del scales[f"{PREFIX}.0.mlp.fc2"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        make_quant_context(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[f"{PREFIX}.9.mlp.fc1"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(weights, cfg, "fp8")


def test_invalid_scales_and_requests_raise(tiny, monkeypatch) -> None:
    """Bad scales, other formats and already quantized checkpoints are refused."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(weights, cfg, "nvfp4")
    quantized = dict(weights, **{f"{PREFIX}.0.mlp.fc1.weight_scale": np.ones(1, np.float32)})
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(quantized, cfg, "fp8")
    for bad, message in (
        (0.0, "finite and positive"),
        (float("nan"), "finite and positive"),
        (1e-6, "fp16"),
    ):
        scales = _all_scales(cfg)
        scales[f"{PREFIX}.0.mlp.fc1"] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match=message):
            make_quant_context(weights, cfg, "fp8", precision="fp16")


def test_unknown_model_config_is_reported() -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        make_quant_context(tiny_weights(), tiny_config(), "fp8")


def test_scale_key_comes_from_the_resolved_config() -> None:
    """The key names the width, depth, MLP width, patch and image size."""
    assert scale_key(tiny_config()) == "altclip-v64x2m128p14i28"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        match = re.fullmatch(r"altclip-v(\d+)x(\d+)m(\d+)p(\d+)i(\d+)", key)
        assert match, key
        assert sorted(scales) == sorted(projections({"num_hidden_layers": int(match.group(2))}))
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key


def test_calibration_tool_names_outliers_and_cli(monkeypatch, tmp_path: Path) -> None:
    """Only encoder projections are calibrated; outliers per kind; the CLI parses."""
    name = calibrate_fp8_scales.projection_name
    assert name("encoder.layers.3.mlp.fc1") == f"{PREFIX}.3.mlp.fc1"
    assert name("encoder.layers.0.self_attn.out_proj") == f"{PREFIX}.0.self_attn.out_proj"
    assert name("embeddings.patch_embedding") is None
    assert name("post_layernorm") is None
    assert calibrate_fp8_scales.split_of(7) == "calib"
    assert calibrate_fp8_scales.split_of(33) == "eval"
    assert calibrate_fp8_scales.split_of(8) is None
    scales = {n: 0.1 for n in projections({"num_hidden_layers": 5})}
    scales[f"{PREFIX}.2.mlp.fc2"] = 2.5
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked[f"{PREFIX}.2.mlp.fc2"] is None and sum(v is None for v in marked.values()) == 1
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["c", "fetch", "--out", str(tmp_path)])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["c", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)]
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path,), (tmp_path, tmp_path, 500)]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engines_build_and_track_unquantized(tiny, precision) -> None:
    """FP8 engines build, are finite, carry FP8 layers and track the unquantized engine."""
    from families.altclip.model import build_engine

    weights, cfg = tiny
    pixels = np.random.default_rng(2).normal(0, 1, (1, 3, IMAGE, IMAGE)).astype(np.float32)
    ctx = make_quant_context(weights, cfg, "fp8", precision=precision)
    plain = run_engine(build_engine(weights, cfg, precision=precision), pixels)
    plan = build_engine(weights, cfg, precision=precision, quant_ctx=ctx)
    quant = run_engine(plan, pixels)
    assert np.isfinite(quant).all()
    assert float(np.dot(plain, quant)) > 0.9
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info
