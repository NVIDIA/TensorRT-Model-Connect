# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt Depth Anything FP8: weight scaling, MLP recipe, calibration tool, engine build."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from .. import calibrate_fp8_scales, model  # noqa: E402
from .. import quantization as quantization_module  # noqa: E402
from .test_precision import run_engine, tiny_checkpoint  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    projections,
    quantize_fp8_weight,
    quantize_prompt_depth_anything,
    scale_key,
)

HIDDEN, LAYERS, HEADS, PATCH, GRID = 64, 4, 4, 14, 4
CFG = {
    "hidden_size": HIDDEN,
    "num_attention_heads": HEADS,
    "head_dim": HIDDEN // HEADS,
    "num_hidden_layers": LAYERS,
    "layer_norm_eps": 1e-6,
    "patch_size": PATCH,
    "image_size": PATCH * GRID,
    "patch_grid": GRID,
    "out_layer_indices": [0, 1, 2, 3],
    "reassemble_factors": [4, 2, 1, 0.5],
}


def _projection_weights(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = {}
    for layer in range(LAYERS):
        prefix = f"backbone.encoder.layer.{layer}"
        for name, shape in (
            ("attention.attention.query", (HIDDEN, HIDDEN)),
            ("mlp.fc1", (4 * HIDDEN, HIDDEN)),
            ("mlp.fc2", (HIDDEN, 4 * HIDDEN)),
        ):
            weights[f"{prefix}.{name}.weight"] = rng.normal(0.0, 0.05, shape).astype(np.float32)
    return weights


@pytest.fixture
def tiny(monkeypatch):
    """Projection weights and activation scales for every projection."""
    scales = {name: 0.02 for name in projections(CFG)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _c, _w: scales)
    return _projection_weights(), scales


def test_fp8_weight_scale_is_amax_over_448() -> None:
    """The scale is max|w| / 448 and the stored bytes round-trip to the weight."""
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_rejects_all_zero() -> None:
    """A weight with no positive amax has no scale."""
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), np.float32))


def test_both_mlp_projections_of_every_layer_are_quantized(tiny) -> None:
    """fc1 and fc2 get an FP8 weight of the checkpoint's shape; attention stays unquantized."""
    weights, _ = tiny
    ctx = quantize_prompt_depth_anything(weights, CFG, "fp8")
    assert set(ctx.scales) == set(projections(CFG))
    assert len(ctx.scales) == LAYERS * 2
    entry = ctx.scales["backbone.encoder.layer.1.mlp.fc1"]
    assert entry.weight.packed.shape == (4 * HIDDEN, HIDDEN)
    assert ctx.has_fp8_weights
    for name in (
        "attention.attention.query",
        "attention.attention.qkv",
        "attention.output.dense",
    ):
        assert ctx.matmul(f"backbone.encoder.layer.0.{name}") is None


def test_null_entry_keeps_the_projection_unquantized(tiny) -> None:
    """A null entry is an explicit decision: that projection keeps the work precision."""
    weights, scales = tiny
    scales["backbone.encoder.layer.2.mlp.fc2"] = None
    ctx = quantize_prompt_depth_anything(weights, CFG, "fp8")
    assert ctx.matmul("backbone.encoder.layer.2.mlp.fc2") is None
    assert ctx.matmul("backbone.encoder.layer.1.mlp.fc2") is not None


def test_projection_without_an_entry_is_an_error(tiny) -> None:
    """A projection missing from the table raises; there is no silent fallback."""
    weights, scales = tiny
    del scales["backbone.encoder.layer.0.mlp.fc2"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        quantize_prompt_depth_anything(weights, CFG, "fp8")


def test_non_positive_scale_is_an_error(tiny) -> None:
    """A zero scale would divide by zero in Quantize."""
    weights, scales = tiny
    scales["backbone.encoder.layer.0.mlp.fc1"] = 0.0
    with pytest.raises(ValueError, match="positive"):
        quantize_prompt_depth_anything(weights, CFG, "fp8")


def test_already_quantized_checkpoint_is_rejected(tiny) -> None:
    """A checkpoint that already stores weight scales is not quantized a second time."""
    weights, _ = tiny
    weights["backbone.encoder.layer.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        quantize_prompt_depth_anything(weights, CFG, "fp8")


def test_unsupported_format_is_rejected(tiny) -> None:
    """Only fp8 is implemented."""
    weights, _ = tiny
    with pytest.raises(NotImplementedError, match="nvfp4"):
        quantize_prompt_depth_anything(weights, CFG, "nvfp4")


def test_unknown_checkpoint_names_the_calibration_tool() -> None:
    """A model config or checkpoint with no committed scales fails and says how to add them."""
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantize_prompt_depth_anything(_projection_weights(), CFG, "fp8")


def test_scale_key_names_the_model_config_and_a_weight_fingerprint() -> None:
    weights = _projection_weights()
    total = float(
        weights["backbone.encoder.layer.0.attention.attention.query.weight"]
        .astype(np.float64)
        .sum()
    )
    assert scale_key(CFG, weights) == (
        f"prompt_depth_anything-h{HIDDEN}-l{LAYERS}-n{HEADS}-p{PATCH}-s{PATCH * GRID}-w{total:.4e}"
    )
    assert scale_key(CFG, _projection_weights(1)) != scale_key(CFG, weights)


def test_committed_scales_cover_every_projection() -> None:
    """Every committed table has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, scales in table.items():
        match = re.fullmatch(r"prompt_depth_anything-h(\d+)-l(\d+)-n(\d+)-p(\d+)-s(\d+)-w.+", key)
        assert match, key
        layers = int(match.group(2))
        assert set(scales) == set(projections({"num_hidden_layers": layers})), key
        values = [v for v in scales.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in values), key
        assert len(values) >= 0.9 * len(scales), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    """Only the MLP projections of the backbone encoder are calibrated."""
    name = calibrate_fp8_scales.projection_name
    stem = "backbone.encoder.layer.3"
    assert name(f"{stem}.mlp.fc1") == f"{stem}.mlp.fc1"
    assert name(f"{stem}.mlp.fc2") == f"{stem}.mlp.fc2"
    assert name(f"{stem}.attention.attention.query") is None
    assert name(f"{stem}.attention.output.dense") is None
    assert name("neck.convs.0") is None
    assert name("head.conv1") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    """A scale above 20x the median of the same projection in other layers becomes None."""
    scales = {name: 0.01 for name in projections({"num_hidden_layers": 5})}
    scales["backbone.encoder.layer.4.mlp.fc2"] = 0.5
    scales["backbone.encoder.layer.4.mlp.fc1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(scales)
    assert marked["backbone.encoder.layer.4.mlp.fc2"] is None
    assert marked["backbone.encoder.layer.4.mlp.fc1"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_crops_to_a_square() -> None:
    from PIL import Image

    cropped = calibrate_fp8_scales.square(Image.new("RGB", (30, 20)))
    assert cropped.size == (20, 20)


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
def _fp8_layer_count(plan: bytes) -> int:
    """Count the engine layers whose inspector record names an FP8 tensor."""
    engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan)
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))["Layers"]
    return sum("fp8" in json.dumps(layer).lower() for layer in layers)


@pytest.mark.trt
@pytest.mark.parametrize("precision", ["fp16", "fp32"])
def test_quantized_engine_builds_and_tracks_the_unquantized_engine(
    monkeypatch, tmp_path, precision
) -> None:
    """The FP8 engine builds, runs FP8 layers, and gives depth close to the unquantized engine."""
    torch = pytest.importorskip("torch")
    tensors, cfg = tiny_checkpoint(tmp_path)
    scales = {name: 0.05 for name in projections(cfg)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _c, _w: scales)
    ctx = quantize_prompt_depth_anything(tensors, cfg, "fp8")
    pixels = torch.randn(1, 3, cfg["image_size"], cfg["image_size"], device="cuda")
    plain = model.build_engine(tensors, cfg, precision=precision)
    quant = model.build_engine(tensors, cfg, precision=precision, quant_ctx=ctx)
    # Plan size is no FP8 check here: kernel code dominates a plan this small.
    assert _fp8_layer_count(quant) > 0
    assert _fp8_layer_count(plain) == 0
    reference, actual = run_engine(plain, pixels), run_engine(quant, pixels)
    assert reference.std().item() > 0.01
    assert torch.isfinite(actual).all()
    assert torch.corrcoef(torch.stack([reference, actual]))[0, 1].item() > 0.95


def _request(tmp_path: Path, **overrides) -> BuildRequest:
    request = BuildRequest(
        tmp_path, tmp_path / "depth.bundle", "prompt_depth_anything", "monocular_depth", "fp16"
    )
    return replace(request, **{"quantization": "fp8", **overrides})


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    """Only fp8 is accepted."""
    with pytest.raises(NotImplementedError, match="supports quantization fp8"):
        model.build(_request(tmp_path, quantization="nvfp4"), None)
