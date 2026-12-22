# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PoolFormer FP8 self-quantization: weight bytes, scale table, refusals and the FP8 plan."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, quantization  # noqa: E402
from ..config import Config  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    calibrate_poolformer,
    configure_fp8_build,
    projection_names,
    quantize_fp8_weight,
    scale_key,
)

BLOCK = "poolformer.encoder.block"
PATCH = "poolformer.encoder.patch_embeddings.0.projection.weight"

# PoolFormer-S12 geometry (sail/poolformer_s12).
CFG = Config(
    image_size=224,
    resize_shortest_edge=248,
    num_channels=3,
    num_encoder_blocks=4,
    depths=(2, 2, 6, 2),
    hidden_sizes=(64, 128, 320, 512),
    patch_sizes=(7, 3, 3, 3),
    strides=(4, 2, 2, 2),
    paddings=(2, 1, 1, 1),
    pool_size=3,
    mlp_ratio=4.0,
    use_layer_scale=True,
    group_norm_eps=1e-5,
    image_mean=[0.485, 0.456, 0.406],
    image_std=[0.229, 0.224, 0.225],
    labels=[f"class_{index}" for index in range(1000)],
    vocabulary_id="",
)


@pytest.fixture(scope="module")
def weights():
    """Random weights for the tensors the quantizer reads."""
    rng = np.random.default_rng(0)
    result = {PATCH: (rng.standard_normal((64, 3, 7, 7)) * 0.02).astype(np.float32)}
    for stage, depth in enumerate(CFG.depths):
        hidden = CFG.hidden_sizes[stage]
        inner = CFG.intermediate_size(stage)
        for block in range(depth):
            prefix = f"{BLOCK}.{stage}.{block}.output"
            for stem, shape in (("conv1", (inner, hidden, 1, 1)), ("conv2", (hidden, inner, 1, 1))):
                result[f"{prefix}.{stem}.weight"] = (rng.standard_normal(shape) * 0.02).astype(
                    np.float32
                )
    return result


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in projection_names(CFG)}


def _patch_scales(monkeypatch, scales) -> None:
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _weights, _cfg: scales)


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


def test_projection_names_are_the_mlp_convolutions_of_every_block() -> None:
    names = projection_names(CFG)
    assert len(names) == 2 * 12
    assert names[:2] == [f"{BLOCK}.0.0.output.conv1", f"{BLOCK}.0.0.output.conv2"]
    assert names[-1] == f"{BLOCK}.3.1.output.conv2"


def test_scale_key_names_the_model_config_and_weights(weights) -> None:
    key = scale_key(weights, CFG)
    assert key.startswith("poolformer-c64x128x320x512-d2x2x6x2-s224-w")
    changed = dict(weights)
    changed[PATCH] = weights[PATCH] * 2
    assert scale_key(changed, CFG) != key


def test_unknown_checkpoint_is_refused(weights) -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_poolformer(weights, CFG, "fp8", precision="fp16")


def test_committed_scales_cover_every_convolution() -> None:
    path = Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the scale file has no model config"
    for key, scales in table.items():
        assert key.startswith("poolformer-c64x128x320x512-d2x2x6x2-s224-"), key
        assert set(scales) == set(projection_names(CFG)), key
        for name, value in scales.items():
            assert value is None or (np.isfinite(value) and value > 0), name


def test_context_quantizes_the_loaded_weights(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales(0.03))
    ctx = calibrate_poolformer(weights, CFG, "fp8", precision="fp16")
    assert set(ctx.scales) == set(projection_names(CFG))
    name = f"{BLOCK}.2.3.output.conv2"
    layer = ctx.scales[name]
    weight = weights[f"{name}.weight"]
    assert layer.input_scale == pytest.approx(0.03)
    assert layer.packed.shape == weight.shape
    assert layer.weight_scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = layer.packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * layer.weight_scale
    np.testing.assert_allclose(restored, weight, atol=layer.weight_scale * 32)
    assert ctx.should_quantize(name)
    assert not ctx.should_quantize("poolformer.encoder.patch_embeddings.1.projection")


def test_null_entry_stays_unquantized(weights, monkeypatch) -> None:
    skipped = f"{BLOCK}.1.0.output.conv1"
    _patch_scales(monkeypatch, _all_scales(null=(skipped,)))
    ctx = calibrate_poolformer(weights, CFG, "fp8", precision="fp16")
    assert not ctx.should_quantize(skipped)
    assert len(ctx.scales) == len(projection_names(CFG)) - 1


def test_convolution_without_a_scale_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    del scales[f"{BLOCK}.3.1.output.conv2"]
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="has no activation scale"):
        calibrate_poolformer(weights, CFG, "fp8", precision="fp16")


def test_scale_for_an_unknown_convolution_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales["poolformer.encoder.patch_embeddings.1.projection"] = 0.02
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="not quantized"):
        calibrate_poolformer(weights, CFG, "fp8", precision="fp16")


def test_invalid_scale_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{BLOCK}.0.1.output.conv1"] = 0.0
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="finite and positive"):
        calibrate_poolformer(weights, CFG, "fp8", precision="fp16")


def test_scale_below_fp16_normal_range_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{BLOCK}.0.1.output.conv1"] = 1e-6
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="smallest normal fp16"):
        calibrate_poolformer(weights, CFG, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales())
    quantized = dict(weights)
    quantized[f"{BLOCK}.0.0.output.conv1.weight_scale"] = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_poolformer(quantized, CFG, "fp8", precision="fp16")


def test_fp8_needs_fp16_precision(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales())
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_poolformer(weights, CFG, "fp8", precision="fp32")


def test_unsupported_quantization_is_refused(weights) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_poolformer(weights, CFG, "nvfp4", precision="fp16")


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
    assert match(f"{BLOCK}.2.5.output.conv1") == f"{BLOCK}.2.5.output.conv1"
    assert match(f"{BLOCK}.0.0.output.conv2") == f"{BLOCK}.0.0.output.conv2"
    assert match("poolformer.encoder.patch_embeddings.0.projection") is None
    assert match(f"{BLOCK}.0.0.output.conv1.input_quantizer") is None
    assert match("classifier") is None


def test_outlier_convolutions_become_null() -> None:
    scales = {f"{BLOCK}.2.{index}.output.conv2": 0.01 for index in range(5)}
    outlier = f"{BLOCK}.2.4.output.conv2"
    scales[outlier] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == [outlier]
    assert table[outlier] is None
    assert table[f"{BLOCK}.2.0.output.conv2"] == 0.01


def test_outlier_kind_ignores_stage_and_block_index() -> None:
    scales = {f"{BLOCK}.{stage}.0.output.conv1": 0.01 for stage in range(4)}
    scales.update({f"{BLOCK}.{stage}.0.output.conv2": 1.0 for stage in range(4)})
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == []
    assert table == scales


def test_split_indices_spread_calibration_and_hold_out_the_rest() -> None:
    calibration, held_out = calibrate_fp8_scales.split_indices(2000, 500)
    assert calibration[:3] == [0, 4, 8] and len(calibration) == 500
    assert set(calibration).isdisjoint(held_out)
    assert len(held_out) == 1500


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
    assert calls == [(tmp_path, 2000), (tmp_path, tmp_path, 500)]


@pytest.mark.gpu
@pytest.mark.trt
def test_engine_builds_with_fp8_kernels(monkeypatch) -> None:
    import tensorrt as trt
    import torch
    from transformers import PoolFormerConfig, PoolFormerForImageClassification

    from ..graph import serialize

    torch.manual_seed(0)
    model = PoolFormerForImageClassification(PoolFormerConfig(num_labels=1000)).eval()
    full = {name: value.numpy().astype(np.float32) for name, value in model.state_dict().items()}
    _patch_scales(monkeypatch, _all_scales(0.02))
    ctx = calibrate_poolformer(full, CFG, "fp8", precision="fp16")
    plan = serialize(full, CFG, verbose=False, precision="fp16", quant_ctx=ctx)
    fp16_plan = serialize(full, CFG, verbose=False, precision="fp16")
    # FP8 MLP weights take half the bytes of the fp16 MLP weights.
    assert len(plan) < 0.8 * len(fp16_plan)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    info = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )
    fp8_layers = [
        layer
        for layer in info["Layers"]
        if isinstance(layer, dict) and "FP8" in json.dumps(layer.get("Inputs", []))
    ]
    assert len(fp8_layers) >= len(projection_names(CFG))
    assert engine.get_tensor_dtype("pixel_values") == trt.float32
    assert engine.get_tensor_dtype("logits") == trt.float32
