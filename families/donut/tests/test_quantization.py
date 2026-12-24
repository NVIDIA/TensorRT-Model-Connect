# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Donut FP8 self-quantization: weight bytes, scale table, refusals and the FP8 plan."""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

pytest.importorskip("tensorrt")

from .. import calibrate_fp8_scales, quantization  # noqa: E402
from ..quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    calibrate_donut,
    calibrated_names,
    configure_fp8_build,
    projection_groups,
    quantize_fp8_weight,
    scale_key,
)

BLOCK = "swin.encoder.layers.2.blocks.7"
PATCH = "swin.embeddings.patch_embeddings.projection.weight"
WIDTHS = (128, 256, 512, 1024)


@pytest.fixture(scope="module")
def weights():
    """Random weights for the tensors the quantizer reads."""
    rng = np.random.default_rng(0)

    def random(*shape):
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    result = {PATCH: random(128, 3, 4, 4)}
    for name in calibrated_names():
        stage = int(name.split(".")[3])
        width = WIDTHS[stage]
        if name.endswith("reduction"):
            shape = (2 * width, 4 * width)
        elif name.endswith("intermediate.dense"):
            shape = (4 * width, width)
        elif name.endswith(".output.dense") and ".attention." not in name:
            shape = (width, 4 * width)
        else:
            shape = (width, width)
        result[f"{name}.weight"] = random(*shape)
    return result


def _all_scales(value: float = 0.02, null: tuple[str, ...] = ()):
    return {name: (None if name in null else value) for name in calibrated_names()}


def _patch_scales(monkeypatch, scales) -> None:
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _weights: scales)


def test_quantize_fp8_weight_scale_and_bytes() -> None:
    weight = np.array([[0.5, -1.0], [0.25, 2.0]], dtype=np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(2.0 / FP8_E4M3_MAX)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    np.testing.assert_allclose(restored, weight, rtol=0.07)


def test_quantize_fp8_weight_rejects_zero_tensor() -> None:
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_projections_cover_every_encoder_linear() -> None:
    names = calibrated_names()
    assert len(names) == 20 * 6 + 3
    groups = projection_groups()
    assert len(groups) == 20 * 4 + 3
    assert groups[f"{BLOCK}.attention.self"] == tuple(
        f"{BLOCK}.attention.self.{stem}" for stem in ("query", "key", "value")
    )
    assert groups["swin.encoder.layers.0.downsample.reduction"] == (
        "swin.encoder.layers.0.downsample.reduction",
    )
    assert sorted(module for modules in groups.values() for module in modules) == sorted(names)


def test_scale_key_names_the_model_config_and_weights(weights) -> None:
    key = scale_key(weights)
    assert key.startswith("donut-swin-d2x2x14x2-s2560x1920-w")
    changed = dict(weights)
    changed[PATCH] = weights[PATCH] * 2
    assert scale_key(changed) != key


def test_unknown_checkpoint_is_refused(weights) -> None:
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        calibrate_donut(weights, "fp8", precision="fp16")


def test_committed_scales_cover_every_module() -> None:
    path = Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert table, "the scale file has no model config"
    for key, scales in table.items():
        assert key.startswith("donut-swin-d2x2x14x2-s2560x1920-"), key
        assert set(scales) == set(calibrated_names()), key
        for name, value in scales.items():
            assert value is None or (np.isfinite(value) and value > 0), name


def test_fused_qkv_uses_the_largest_input_scale_and_one_weight_scale(weights, monkeypatch) -> None:
    scales = _all_scales(0.03)
    scales[f"{BLOCK}.attention.self.key"] = 0.05
    _patch_scales(monkeypatch, scales)
    ctx = calibrate_donut(weights, "fp8", precision="fp16")
    assert set(ctx.scales) == set(projection_groups())
    layer = ctx.scales[f"{BLOCK}.attention.self"]
    fused = np.concatenate(
        [weights[f"{BLOCK}.attention.self.{stem}.weight"] for stem in ("query", "key", "value")]
    )
    assert layer.input_scale == pytest.approx(0.05)
    assert layer.packed.shape == fused.shape == (1536, 512)
    assert layer.weight_scale == pytest.approx(np.abs(fused).max() / FP8_E4M3_MAX)
    restored = layer.packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * layer.weight_scale
    np.testing.assert_allclose(restored, fused, atol=layer.weight_scale * 32)
    assert ctx.should_quantize(f"{BLOCK}.intermediate.dense")
    assert not ctx.should_quantize("classifier")


def test_null_entry_leaves_its_projection_unquantized(weights, monkeypatch) -> None:
    skipped = (f"{BLOCK}.attention.self.value", f"{BLOCK}.output.dense")
    _patch_scales(monkeypatch, _all_scales(null=skipped))
    ctx = calibrate_donut(weights, "fp8", precision="fp16")
    assert not ctx.should_quantize(f"{BLOCK}.attention.self")
    assert not ctx.should_quantize(f"{BLOCK}.output.dense")
    assert len(ctx.scales) == len(projection_groups()) - 2


def test_module_without_a_scale_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    del scales[f"{BLOCK}.attention.self.key"]
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="has no activation scale"):
        calibrate_donut(weights, "fp8", precision="fp16")


def test_scale_for_an_unknown_module_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales["classifier"] = 0.02
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="not quantized"):
        calibrate_donut(weights, "fp8", precision="fp16")


def test_invalid_scale_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{BLOCK}.intermediate.dense"] = float("nan")
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="finite and positive"):
        calibrate_donut(weights, "fp8", precision="fp16")


def test_scale_below_fp16_normal_range_is_refused(weights, monkeypatch) -> None:
    scales = _all_scales()
    scales[f"{BLOCK}.intermediate.dense"] = 1e-6
    _patch_scales(monkeypatch, scales)
    with pytest.raises(ValueError, match="smallest normal fp16"):
        calibrate_donut(weights, "fp8", precision="fp16")


def test_already_quantized_checkpoint_is_refused(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales())
    quantized = dict(weights)
    quantized[f"{BLOCK}.intermediate.dense.weight_scale"] = np.ones(1, dtype=np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        calibrate_donut(quantized, "fp8", precision="fp16")


def test_fp8_needs_fp16_precision(weights, monkeypatch) -> None:
    _patch_scales(monkeypatch, _all_scales())
    with pytest.raises(ValueError, match="precision fp16"):
        calibrate_donut(weights, "fp8", precision="fp32")


def test_unsupported_quantization_is_refused(weights) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        calibrate_donut(weights, "nvfp4", precision="fp16")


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
    assert match(f"{BLOCK}.attention.self.query") == f"{BLOCK}.attention.self.query"
    assert match("swin.encoder.layers.1.downsample.reduction") is not None
    assert match(f"{BLOCK}.attention.self.query.input_quantizer") is None
    assert match("swin.embeddings.patch_embeddings.projection") is None
    assert match("classifier") is None


def test_outlier_modules_become_null() -> None:
    scales = {f"swin.encoder.layers.2.blocks.{index}.output.dense": 0.01 for index in range(5)}
    outlier = "swin.encoder.layers.2.blocks.4.output.dense"
    scales[outlier] = 0.5
    scales["swin.encoder.layers.0.downsample.reduction"] = 0.5
    table, excluded = calibrate_fp8_scales.split_outlier_scales(scales)
    assert excluded == [outlier]
    assert table[outlier] is None
    assert table["swin.encoder.layers.0.downsample.reduction"] == 0.5


def test_split_indices_alternate_calibration_and_held_out_pages(tmp_path: Path) -> None:
    calibration, held_out = calibrate_fp8_scales.split_indices(7)
    assert calibration == [0, 2, 4, 6] and held_out == [1, 3, 5]
    for name in ("b.png", "a.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in calibrate_fp8_scales.page_paths(tmp_path)] == ["a.jpg", "b.png"]


def test_calibration_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *a: calls.append(a))
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--images", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, tmp_path)]


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_matmul_builds_with_fp8_inputs() -> None:
    import tensorrt as trt
    import torch

    from ..quantization import DonutQuantContext, _LayerScales

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((256, 128)) * 0.05).astype(np.float32)
    packed, weight_scale = quantize_fp8_weight(weight)
    ctx = DonutQuantContext(scales={"proj": _LayerScales(4.0 / FP8_E4M3_MAX, packed, weight_scale)})
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.float16, (1, 64, 64, 128))
    result = ctx.matmul(network, source, "proj")
    assert result.dtype == trt.float16
    result.name = "y"
    network.mark_output(result)
    config = builder.create_builder_config()
    configure_fp8_build(config, ctx)
    plan = builder.build_serialized_network(network, config)
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    info = json.loads(
        engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    )
    assert any("FP8" in json.dumps(layer) for layer in info["Layers"] if isinstance(layer, dict))
    x = (torch.randn(1, 64, 64, 128, device="cuda") * 0.5).half()
    y = torch.empty(1, 64, 64, 256, dtype=torch.float16, device="cuda")
    context = engine.create_execution_context()
    context.set_tensor_address("x", x.data_ptr())
    context.set_tensor_address("y", y.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    expected = x.float() @ torch.from_numpy(weight).cuda().T
    cosine = torch.nn.functional.cosine_similarity(y.float().flatten(), expected.flatten(), dim=0)
    assert cosine > 0.995
