# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DINOv2-with-registers FP8 quantization: weight scaling, projection coverage, calibration tool, engine build."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from .. import calibrate_fp8_scales, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    calibrate_dinov2_with_registers,
    projections,
    quantize_fp8_weight,
    scale_key,
)

from .test_precision import (  # noqa: E402
    D,
    FFN,
    GRID,
    HEADS,
    LAYERS,
    PATCH,
    REGISTERS,
    Engine as _Engine,
    tiny_config as _tiny_config,
    tiny_weights as _tiny_weights,
)


def _all_scales(cfg: dict, value: float = 0.05) -> dict[str, float | None]:
    return {name: value for name in projections(cfg)}


@pytest.fixture
def tiny(monkeypatch):
    """Tiny weights, their geometry, and activation scales for every projection."""
    cfg = _tiny_config()
    scales = _all_scales(cfg)
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: scales)
    return _tiny_weights(), cfg, scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """A zero or near-zero weight gets the floor scale, never 0 (which would make 0/0 = NaN)."""
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()
        assert np.abs(restored - weight).max() <= 1e-7


def test_fp8_weight_rejects_non_finite() -> None:
    """A weight holding NaN or infinity has no scale."""
    weight = np.ones((4, 4), np.float32)
    weight[1, 2] = np.inf
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_every_projection_is_quantized(tiny) -> None:
    """Six projections per layer get an FP8 weight of the checkpoint's shape."""
    weights, cfg, _ = tiny
    ctx = calibrate_dinov2_with_registers(weights, cfg, "fp8")
    assert len(ctx.scales) == LAYERS * len(LAYER_PROJECTIONS) == len(projections(cfg))
    entry = ctx.scales["encoder.layer.1.mlp.fc1"]
    assert entry.weight.packed.shape == (FFN, D)
    assert (entry.weight.out_features, entry.weight.in_features) == (FFN, D)
    assert ctx.has_fp8_weights
    assert ctx.should_quantize("encoder.layer.0.attention.output.dense")
    assert not ctx.should_quantize("embeddings.patch_embeddings.projection")
    assert not ctx.should_quantize("layernorm")


def test_outlier_projection_stays_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection is not quantized."""
    weights, cfg, scales = tiny
    scales["encoder.layer.1.mlp.fc2"] = None
    ctx = calibrate_dinov2_with_registers(weights, cfg, "fp8")
    assert not ctx.should_quantize("encoder.layer.1.mlp.fc2")
    assert ctx.matmul("encoder.layer.1.mlp.fc2") is None
    assert ctx.should_quantize("encoder.layer.0.mlp.fc2")


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent unquantized fallback."""
    weights, cfg, scales = tiny
    del scales["encoder.layer.0.attention.attention.key"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        calibrate_dinov2_with_registers(weights, cfg, "fp8")


def test_entry_without_a_projection_is_an_error(tiny) -> None:
    """A table written for another depth raises."""
    weights, cfg, scales = tiny
    scales["encoder.layer.7.mlp.fc1"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        calibrate_dinov2_with_registers(weights, cfg, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, cfg, scales = tiny
    scales["encoder.layer.0.mlp.fc1"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        calibrate_dinov2_with_registers(weights, cfg, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, cfg, _ = tiny
    weights["encoder.layer.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_dinov2_with_registers(weights, cfg, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, cfg, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_dinov2_with_registers(weights, cfg, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    """A model config with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        calibrate_dinov2_with_registers(_tiny_weights(), _tiny_config(), "fp8")


def test_scale_key_comes_from_the_resolved_config() -> None:
    """The key names width, depth, MLP width, heads, patch, image size and registers."""
    assert scale_key(_tiny_config()) == (
        f"dinov2_with_registers-h{D}-l{LAYERS}-i{FFN}-n{HEADS}-p{PATCH}-s{PATCH * GRID}"
        f"-r{REGISTERS}"
    )


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        match = re.fullmatch(
            r"dinov2_with_registers-h(\d+)-l(\d+)-i(\d+)-n(\d+)-p(\d+)-s(\d+)-r(\d+)", key
        )
        assert match, key
        layers = int(match.group(2))
        assert len(scales) == layers * len(LAYER_PROJECTIONS), key
        for layer in range(layers):
            for stem in LAYER_PROJECTIONS:
                assert f"encoder.layer.{layer}.{stem}" in scales, (key, layer, stem)
        values = [v for v in scales.values() if v is not None]
        assert values, key
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.9 * len(scales), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only encoder projections are calibrated."""
    name = calibrate_fp8_scales.projection_name
    assert name("encoder.layer.3.mlp.fc1") == "encoder.layer.3.mlp.fc1"
    assert name("encoder.layer.0.attention.attention.query") is not None
    assert name("encoder.layer.0.attention.output.dense") is not None
    assert name("encoder.layer.0.attention.attention") is None
    assert name("embeddings.patch_embeddings.projection") is None
    assert name("layernorm") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other layers becomes None."""
    scales = {name: 0.01 for name in projections({**_tiny_config(), "num_layers": 5})}
    scales["encoder.layer.4.mlp.fc2"] = 0.5
    scales["encoder.layer.4.mlp.fc1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["encoder.layer.4.mlp.fc2"] is None
    assert marked["encoder.layer.4.mlp.fc1"] == 0.15
    assert marked["encoder.layer.0.mlp.fc2"] == 0.01
    assert sum(v is None for v in marked.values()) == 1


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
    assert calls == [(tmp_path / "images", 10), (tmp_path, tmp_path, 200)]


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["fp16", "fp32"])
def test_quantized_engine_builds_and_matches_the_unquantized_one(tiny, dtype) -> None:
    """The FP8 engine builds in both work precisions and tracks the unquantized one."""
    torch = pytest.importorskip("torch")
    weights, cfg, _ = tiny
    ctx = calibrate_dinov2_with_registers(weights, cfg, "fp8")
    size = cfg["image_size"]
    pixels = torch.randn(1, 3, size, size, device="cuda")

    plain = model.build_engine(weights, cfg, dtype=dtype)
    quant = model.build_engine(weights, cfg, dtype=dtype, quant_ctx=ctx)

    reference = _Engine(plain).run(torch, pixels, "last_hidden_state")
    actual = _Engine(quant).run(torch, pixels, "last_hidden_state")
    assert torch.isfinite(actual).all()
    cosine = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
    assert cosine > 0.9, cosine


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_build_options_keep_layer_names(tiny) -> None:
    """FP8 builds ask for detailed profiling so the plan inspector shows kernel names."""
    weights, cfg, _ = tiny
    ctx = calibrate_dinov2_with_registers(weights, cfg, "fp8")
    _, _, config = model._builder(False, ctx)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED
    _, _, plain = model._builder(False)
    assert plain.profiling_verbosity != trt.ProfilingVerbosity.DETAILED


def _request(tmp_path: Path, **overrides) -> BuildRequest:
    fields = {
        "model_dir": tmp_path,
        "output_path": tmp_path / "b",
        "family": "dinov2_with_registers",
        "task": "image_to_token_and_pooled_features",
        "precision": "fp16",
        "quantization": "fp8",
    }
    fields.update(overrides)
    return BuildRequest(**fields)


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    """Only fp8 is accepted."""
    with pytest.raises(NotImplementedError, match="supports quantization fp8"):
        model.build(_request(tmp_path, quantization="nvfp4"), None)
