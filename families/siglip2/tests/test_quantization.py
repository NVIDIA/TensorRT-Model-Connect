# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SigLIP 2 FP8 quantization: weight scaling, projection coverage, calibration tool, engines."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from families.siglip2 import calibrate_fp8_scales, model as model_module  # noqa: E402
from families.siglip2 import quantization as quantization_module  # noqa: E402
from families.siglip2.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    calibrate_siglip2,
    projections,
    quantize_fp8_weight,
    scale_key,
)

from .test_model import _LAYERS  # noqa: E402
from .test_precision import Engine, run_tiny, tiny_config, tiny_weights  # noqa: E402

VISION = "vision_model.encoder.layers"
TEXT = "text_model.encoder.layers"


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch):
    weights = tiny_weights()
    cfg = tiny_config(tmp_path, weights)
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
    """Six projections per layer of both towers; embeddings and heads stay unquantized."""
    weights, cfg = tiny
    ctx = calibrate_siglip2(weights, cfg, "fp8")
    assert len(ctx.scales) == 2 * _LAYERS * len(LAYER_PROJECTIONS)
    for name in (
        "vision_model.embeddings.patch_embedding",
        "text_model.head",
        "vision_model.head.mlp.fc1",
        "vision_model.head.attention.out_proj",
    ):
        assert not ctx.should_quantize(name)
    assert ctx.has_fp8_weights


def test_null_missing_and_stale_scales(tmp_path: Path, monkeypatch) -> None:
    """null keeps a projection unquantized; a missing or extra entry is an error."""
    weights = tiny_weights()
    cfg = tiny_config(tmp_path, weights)
    scales = _all_scales(cfg)
    scales[f"{TEXT}.0.mlp.fc2"] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    assert calibrate_siglip2(weights, cfg, "fp8").matmul(f"{TEXT}.0.mlp.fc2") is None
    del scales[f"{TEXT}.0.mlp.fc2"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        calibrate_siglip2(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales[f"{VISION}.9.mlp.fc1"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_siglip2(weights, cfg, "fp8")


def test_invalid_scales_and_requests_raise(tiny, monkeypatch) -> None:
    """Bad scales, other formats and already quantized checkpoints are refused."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_siglip2(weights, cfg, "nvfp4")
    quantized = dict(weights, **{f"{VISION}.0.mlp.fc1.weight_scale": np.ones(1, np.float32)})
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_siglip2(quantized, cfg, "fp8")
    for bad, message in (
        (0.0, "finite and positive"),
        (float("nan"), "finite and positive"),
        (1e-6, "fp16"),
    ):
        scales = _all_scales(cfg)
        scales[f"{VISION}.0.mlp.fc1"] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match=message):
            calibrate_siglip2(weights, cfg, "fp8", precision="fp16")


def test_unknown_model_config_is_reported(tmp_path: Path) -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    weights = tiny_weights()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_siglip2(weights, tiny_config(tmp_path, weights), "fp8")


def test_scale_key_comes_from_the_resolved_config(tmp_path: Path) -> None:
    """The key names both towers, the patch, the patch budget and the prompt window."""
    weights = tiny_weights()
    assert scale_key(tiny_config(tmp_path, weights)) == "siglip2-v128x2m256p4n16-t128x2m256w8"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        match = re.fullmatch(
            r"siglip2-v(\d+)x(\d+)m(\d+)p(\d+)n(\d+)-t(\d+)x(\d+)m(\d+)w(\d+)", key
        )
        assert match, key
        cfg = {
            "vision": {"num_layers": int(match.group(2))},
            "text": {"num_layers": int(match.group(7))},
        }
        assert sorted(scales) == sorted(projections(cfg)), key
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key


def test_calibration_tool_names_outliers_and_cli(monkeypatch, tmp_path: Path) -> None:
    """Only encoder projections are calibrated; outliers per kind; the CLI parses."""
    name = calibrate_fp8_scales.projection_name
    assert name(f"{VISION}.3.mlp.fc1") == f"{VISION}.3.mlp.fc1"
    assert name(f"{TEXT}.0.self_attn.out_proj") is not None
    assert name("vision_model.head.mlp.fc1") is None
    assert name("text_model.head") is None
    scales = {n: 0.1 for n in projections({"vision": {"num_layers": 5}, "text": {"num_layers": 5}})}
    scales[f"{TEXT}.2.mlp.fc2"] = 2.5
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked[f"{TEXT}.2.mlp.fc2"] is None and sum(v is None for v in marked.values()) == 1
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
def test_quantized_engines_build_and_match_unquantized(tiny, precision) -> None:
    """Both FP8 engines build, are finite, carry FP8 layers and track the unquantized ones."""
    torch = pytest.importorskip("torch")
    weights, cfg = tiny
    ctx = calibrate_siglip2(weights, cfg, "fp8", precision=precision)
    plain = run_tiny(torch, weights, cfg, precision)
    quant = run_tiny(torch, weights, cfg, precision, quant_ctx=ctx)
    for name in ("image_embeds", "text_embeds"):
        assert torch.isfinite(quant[name]).all(), name
        cosine = torch.nn.functional.cosine_similarity(plain[name], quant[name], dim=0).item()
        assert cosine > 0.9, (name, cosine)
    for plan in quant["plans"]:
        assert any('"FP8"' in kind for kind in Engine(plan).layer_kinds())


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_build_options_keep_layer_names(tiny) -> None:
    """FP8 builds ask for detailed profiling so the plan inspector shows kernel names."""
    weights, cfg = tiny
    _, _, config = model_module._builder(False, "fp16", calibrate_siglip2(weights, cfg, "fp8"))
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
