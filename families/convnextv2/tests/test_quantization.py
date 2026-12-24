# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ConvNeXt V2 FP8 self-quantization: weight bytes, scale table, refusals and the FP8 plan."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, quantization  # noqa: E402
from ..checkpoint import weight_shapes  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    calibrate_convnextv2,
    configure_fp8_build,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

STAGES = "convnextv2.encoder.stages"
PATCH = "convnextv2.embeddings.patch_embeddings.weight"


@pytest.fixture(scope="module")
def weights():
    """Random weights with the checkpoint layout (only the projections are read)."""
    rng = np.random.default_rng(0)
    return {
        name: (rng.standard_normal(shape) * 0.02).astype(np.float32)
        for name, shape in weight_shapes().items()
        if name.endswith(".weight") and (name == PATCH or ".pwconv" in name)
    }


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names()}


def _patch_scales(monkeypatch, scales) -> None:
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _weights: scales)


def test_quantize_fp8_weight_scale_and_bytes() -> None:
    weight = np.array([[0.5, -1.0], [0.25, 2.0]], dtype=np.float32).reshape(2, 2, 1, 1)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(2.0 / FP8_E4M3_MAX)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=0.07)


def test_quantize_fp8_weight_never_overflows_to_nan() -> None:
    weight = np.linspace(-3.0, 3.0, 4096, dtype=np.float32).reshape(64, 64, 1, 1)
    packed, _ = quantize_fp8_weight(weight)
    assert np.isfinite(packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32)).all()


def test_quantize_fp8_weight_rejects_zero_tensor() -> None:
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4, 1, 1), dtype=np.float32))


def test_projection_names_are_the_pointwise_projections_of_every_block() -> None:
    names = projection_names()
    assert len(names) == 2 * 36
    assert names[:2] == [f"{STAGES}.0.layers.0.pwconv1", f"{STAGES}.0.layers.0.pwconv2"]
    assert names[-1] == f"{STAGES}.3.layers.2.pwconv2"


def test_scale_key_names_the_model_config_and_weights(weights) -> None:
    key = scale_key(weights)
    assert key.startswith("convnextv2-c128x256x512x1024-d3x3x27x3-s384-w")
    changed = dict(weights)
    changed[PATCH] = weights[PATCH] * 2
    assert scale_key(changed) != key


def test_unknown_checkpoint_is_refused(weights) -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_convnextv2(weights, "fp8", precision="fp16")


def test_committed_scales_cover_every_projection() -> None:
    path = Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the scale file has no model config"
    for key, scales in table.items():
        assert key.startswith("convnextv2-c128x256x512x1024-d3x3x27x3-s384-"), key
        assert set(scales) == set(projection_names()), key
        for name, value in scales.items():
            assert value is None or (np.isfinite(value) and value > 0), name


def test_context_quantizes_the_loaded_weights(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales(0.03))
    ctx = calibrate_convnextv2(weights, "fp8", precision="fp16")
    assert set(ctx.scales) == set(projection_names())
    name = f"{STAGES}.2.layers.7.pwconv2"
    layer = ctx.scales[name]
    weight = weights[f"{name}.weight"]
    assert layer.input_scale == pytest.approx(0.03)
    assert layer.packed.shape == (*weight.shape, 1, 1)
    assert layer.weight_scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = layer.packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * layer.weight_scale
    np.testing.assert_allclose(restored[:, :, 0, 0], weight, atol=layer.weight_scale * 32)
    assert ctx.should_quantize(name)
    assert not ctx.should_quantize(f"{STAGES}.2.layers.7.dwconv")


def test_null_entry_stays_unquantized(weights, monkeypatch) -> None:
    skipped = f"{STAGES}.2.layers.26.pwconv2"
    _patch_scales(monkeypatch, _all_scales(null=(skipped,)))
    ctx = calibrate_convnextv2(weights, "fp8", precision="fp16")
    assert not ctx.should_quantize(skipped)
    assert len(ctx.scales) == len(projection_names()) - 1


def test_projection_without_a_scale_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    del scales[f"{STAGES}.3.layers.2.pwconv2"]
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="has no activation scale"):
        calibrate_convnextv2(weights, "fp8", precision="fp16")


def test_scale_for_an_unknown_layer_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{STAGES}.1.downsampling_layer.1"] = 0.02
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="not quantized"):
        calibrate_convnextv2(weights, "fp8", precision="fp16")


def test_invalid_scale_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{STAGES}.0.layers.1.pwconv1"] = 0.0
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="finite and positive"):
        calibrate_convnextv2(weights, "fp8", precision="fp16")


def test_scale_below_fp16_normal_range_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{STAGES}.0.layers.1.pwconv1"] = 1e-6
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="smallest normal fp16"):
        calibrate_convnextv2(weights, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales())
    quantized = dict(weights)
    quantized[f"{STAGES}.0.layers.0.pwconv1.weight_scale"] = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_convnextv2(quantized, "fp8", precision="fp16")


def test_fp8_needs_fp16_precision(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales())
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_convnextv2(weights, "fp8", precision="fp32")


def test_unsupported_quantization_is_refused(weights) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_convnextv2(weights, "nvfp4", precision="fp16")


def test_fp8_build_keeps_layer_details_only_for_quantized_builds() -> None:
    import tensorrt as trt
    from types import SimpleNamespace

    config = SimpleNamespace(profiling_verbosity=trt.ProfilingVerbosity.LAYER_NAMES_ONLY)
    configure_fp8_build(config, None)
    assert config.profiling_verbosity == trt.ProfilingVerbosity.LAYER_NAMES_ONLY
    configure_fp8_build(config, object())
    assert config.profiling_verbosity == trt.ProfilingVerbosity.DETAILED


def test_projection_name_matches_only_quantized_modules() -> None:
    match = calibrate_fp8_scales.projection_name
    assert match(f"{STAGES}.2.layers.5.pwconv1") == f"{STAGES}.2.layers.5.pwconv1"
    assert match(f"{STAGES}.0.layers.0.pwconv2") == f"{STAGES}.0.layers.0.pwconv2"
    assert match(f"{STAGES}.0.layers.0.dwconv") is None
    assert match(f"{STAGES}.1.downsampling_layer.1") is None
    assert match(f"{STAGES}.0.layers.0.pwconv1.input_quantizer") is None
    assert match("classifier") is None


def test_outlier_projections_become_null() -> None:
    scales = {f"{STAGES}.2.layers.{index}.pwconv2": 0.01 for index in range(5)}
    outlier = f"{STAGES}.2.layers.4.pwconv2"
    scales[outlier] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == [outlier]
    assert table[outlier] is None
    assert table[f"{STAGES}.2.layers.0.pwconv2"] == 0.01


def test_outlier_kind_ignores_stage_and_block_index() -> None:
    scales = {f"{STAGES}.{stage}.layers.0.pwconv1": 0.01 for stage in range(4)}
    scales.update({f"{STAGES}.{stage}.layers.0.pwconv2": 1.0 for stage in range(4)})
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == []
    assert table == scales


def test_split_indices_spread_calibration_and_hold_out_the_rest() -> None:
    calibration, held_out = calibrate_fp8_scales.split_indices(1000, 500)
    assert calibration[:3] == [0, 2, 4] and len(calibration) == 500
    assert set(calibration).isdisjoint(held_out)
    assert len(held_out) == 500


def test_calibration_cli_has_fetch_and_calibrate(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_images", lambda *a: calls.append(a))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *a: calls.append(a))
    monkeypatch.setattr("sys.argv", ["calibrate", "fetch", "--out", str(tmp_path)])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 1000), (tmp_path, tmp_path, 500)]


@pytest.mark.gpu
@pytest.mark.trt
def test_engine_builds_with_fp8_kernels(monkeypatch) -> None:
    import tensorrt as trt

    from ..model import _build_engine

    rng = np.random.default_rng(1)
    full = {}
    for name, shape in weight_shapes().items():
        if name.endswith(".bias"):
            full[name] = np.zeros(shape, dtype=np.float32)
        elif ".layernorm" in name or "downsampling_layer.0" in name:
            full[name] = np.ones(shape, dtype=np.float32)
        else:
            full[name] = (rng.standard_normal(shape) * 0.02).astype(np.float32)
    _patch_scales(monkeypatch, _all_scales(0.02))
    ctx = calibrate_convnextv2(full, "fp8", precision="fp16")
    plan = _build_engine(full, False, precision="fp16", quant_ctx=ctx)
    fp16_plan = _build_engine(full, False, precision="fp16")
    # FP8 projection weights take half the bytes of the fp16 projection weights.
    assert len(plan) < 0.7 * len(fp16_plan)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )
    fp8_layers = [
        layer
        for layer in info["Layers"]
        if isinstance(layer, dict) and "FP8" in json.dumps(layer.get("Inputs", []))
    ]
    assert len(fp8_layers) >= len(projection_names())
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("logits") == trt.float32
