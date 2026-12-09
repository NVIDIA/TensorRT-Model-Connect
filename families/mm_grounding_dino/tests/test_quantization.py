# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MM Grounding DINO FP8 quantization of the text tower: weight scaling, coverage, scale file,
calibration tool, and a tiny FP8 text tower."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales  # noqa: E402
from .. import config as config_module  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    TEXT_PREFIX,
    WEIGHT_SCALE_FLOOR,
    calibrate_mm_grounding_dino,
    projections,
    quantize_fp8_weight,
    scale_key,
)
from .test_model import _model_dir  # noqa: E402
from .test_precision import LAYERS, run_text_tower, tiny_cfg, tiny_text_weights  # noqa: E402


def _cfg(tmp_path: Path) -> dict:
    return tiny_cfg(tmp_path)


def _weights(seed: int = 0) -> dict[str, np.ndarray]:
    return tiny_text_weights(seed)


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch):
    cfg = _cfg(tmp_path)
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return _weights(), cfg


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


def test_only_the_text_tower_is_quantized(tiny) -> None:
    """Six projections per BERT layer; the projection to the model width and the rest stay."""
    weights, cfg = tiny
    ctx = calibrate_mm_grounding_dino(weights, cfg, "fp8")
    assert len(ctx.scales) == LAYERS * len(LAYER_PROJECTIONS)
    assert ctx.should_quantize(f"{TEXT_PREFIX}.encoder.layer.1.output.dense")
    for name in (
        "model.text_projection",
        "model.encoder.layers.0.fusion_layer.attn.vision_proj",
        "model.decoder.layers.0.fc1",
        None,
    ):
        assert not ctx.should_quantize(name)


def test_null_missing_and_stale_scales(tmp_path: Path, monkeypatch) -> None:
    """null keeps a projection unquantized; a missing or extra entry is an error."""
    cfg, weights = _cfg(tmp_path), _weights()
    name = f"{TEXT_PREFIX}.encoder.layer.0.output.dense"
    scales = _all_scales(cfg)
    scales[name] = None
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    assert not calibrate_mm_grounding_dino(weights, cfg, "fp8").should_quantize(name)
    del scales[name]
    with pytest.raises(ValueError, match="calibrate_fp8_scales"):
        calibrate_mm_grounding_dino(weights, cfg, "fp8")
    scales = _all_scales(cfg)
    scales["model.decoder.layers.0.fc1"] = 0.1
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_mm_grounding_dino(weights, cfg, "fp8")


def test_invalid_scales_and_requests_raise(tiny, monkeypatch) -> None:
    """Bad scales, other formats and already quantized checkpoints are refused."""
    weights, cfg = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_mm_grounding_dino(weights, cfg, "nvfp4")
    quantized = dict(
        weights,
        **{"model.text_backbone.encoder.layer.0.output.dense.weight_scale": np.ones(1, np.float32)},
    )
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_mm_grounding_dino(quantized, cfg, "fp8")
    for bad, message in (
        (0.0, "finite and positive"),
        (float("nan"), "finite and positive"),
        (1e-6, "fp16"),
    ):
        scales = _all_scales(cfg)
        scales[f"{TEXT_PREFIX}.encoder.layer.0.output.dense"] = bad
        monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
        with pytest.raises(ValueError, match=message):
            calibrate_mm_grounding_dino(weights, cfg, "fp8", precision="fp16")


def test_unknown_model_config_is_reported(tmp_path: Path) -> None:
    """A config with no committed scales fails with the available keys and the tool name."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_mm_grounding_dino(_weights(), _cfg(tmp_path), "fp8")


def test_scale_key_comes_from_the_config(tmp_path: Path) -> None:
    """The key names the backbone, the text tower, the detector and the input size."""
    cfg = config_module.resolve(_model_dir(tmp_path), image_size=800)
    assert scale_key(cfg) == "mm_grounding_dino-p4w12d2-2-18-2-t12h12-m256e6d6-i800-w256"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection, and positive finite scales."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        match = re.fullmatch(
            r"mm_grounding_dino-p\d+w\d+d[\d-]+-t(\d+)h\d+-m\d+e\d+d\d+-i\d+-w\d+", key
        )
        assert match, key
        cfg = {"text": {"num_hidden_layers": int(match.group(1))}}
        assert sorted(scales) == sorted(projections(cfg)), key
        assert all(v is None or (np.isfinite(v) and v > 0) for v in scales.values()), key


def test_calibration_tool_names_prompts_and_cli(monkeypatch, tmp_path: Path) -> None:
    """Only text projections are calibrated; prompts rotate over the classes; CLI parses."""
    name = calibrate_fp8_scales.projection_name
    assert name(f"{TEXT_PREFIX}.encoder.layer.3.attention.self.query") is not None
    assert name(f"{TEXT_PREFIX}.encoder.layer.3.output.dense") is not None
    assert name("model.decoder.layers.0.fc1") is None
    assert name("model.text_projection") is None
    names = ["cat", "dog", "car"]
    assert calibrate_fp8_scales.prompt_for(1, names, 2) == "a car. a cat."
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["c", "fetch", "--out", str(tmp_path), "--count", "5"])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv", ["c", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)]
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 5), (tmp_path, tmp_path, 200, 4, 800)]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_fp8_text_tower_tracks_the_unquantized_tower(tiny, precision) -> None:
    """The FP8 text tower builds, is finite, has FP8 layers and tracks the plain tower."""
    torch = pytest.importorskip("torch")
    weights, cfg = tiny
    ctx = calibrate_mm_grounding_dino(weights, cfg, "fp8", precision=precision)
    plain, _ = run_text_tower(torch, weights, cfg, precision)
    quant, plan = run_text_tower(
        torch,
        weights,
        cfg,
        precision,
        configure=lambda config: quantization_module.configure_fp8_build(config, ctx),
        quant=ctx,
    )
    assert torch.isfinite(quant).all()
    assert torch.nn.functional.cosine_similarity(plain, quant, dim=0).item() > 0.9
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in info
