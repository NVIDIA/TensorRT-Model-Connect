# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ViTPose FP8 quantization: weight scaling, projection coverage, calibration tool, FP8 matmul."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from families.vitpose import calibrate_fp8_scales, model  # noqa: E402
from families.vitpose import quantization as quantization_module  # noqa: E402
from families.vitpose.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

# The resolved geometry of usyd-community/vitpose-base-simple that the FP8 path reads.
_CFG = SimpleNamespace(
    hidden_size=768,
    num_layers=12,
    intermediate_size=3072,
    num_heads=12,
    image_height=256,
    image_width=192,
)


def _tensors(cfg=_CFG) -> dict[str, np.ndarray]:
    """One small weight per quantizable projection (shapes do not matter for the context)."""
    return {f"{name}.weight": np.ones((4, 4), np.float32) for name in projections(cfg)}


@pytest.fixture
def scales(monkeypatch):
    """Activation scales for every projection, in place of the committed table."""
    table = {name: 0.05 for name in projections(_CFG)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: table)
    return table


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
    weight = np.ones((4, 4), np.float32)
    weight[0, 0] = np.nan
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_every_encoder_projection_is_quantized(scales) -> None:
    """Six projections in each of the 12 layers; the patch embedding and the head are not quantized."""
    ctx = make_quant_context(_tensors(), _CFG, "fp8")
    assert len(ctx.input_scales) == 12 * len(LAYER_PROJECTIONS)
    assert ctx.has_fp8_weights
    assert ctx.should_quantize("backbone.encoder.layer.0.attention.attention.query")
    assert ctx.should_quantize("backbone.encoder.layer.11.mlp.fc2")
    assert not ctx.should_quantize("backbone.embeddings.patch_embeddings.projection")
    assert not ctx.should_quantize("head.conv")


def test_outlier_projection_stays_unquantized(scales) -> None:
    """A null entry is an explicit decision: that projection is not quantized."""
    scales["backbone.encoder.layer.3.mlp.fc2"] = None
    ctx = make_quant_context(_tensors(), _CFG, "fp8")
    assert not ctx.should_quantize("backbone.encoder.layer.3.mlp.fc2")
    assert ctx.should_quantize("backbone.encoder.layer.3.mlp.fc1")


def test_projection_without_an_entry_is_an_error(scales) -> None:
    del scales["backbone.encoder.layer.0.attention.attention.key"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_tensors(), _CFG, "fp8")


def test_entry_without_a_projection_is_an_error(scales) -> None:
    scales["backbone.encoder.layer.12.mlp.fc2"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_tensors(), _CFG, "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["backbone.encoder.layer.0.mlp.fc1"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_tensors(), _CFG, "fp8")


def test_already_quantized_checkpoint_is_rejected(scales) -> None:
    tensors = _tensors()
    tensors["backbone.encoder.layer.0.mlp.fc2.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(tensors, _CFG, "fp8")


def test_unsupported_format_is_rejected(scales) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_tensors(), _CFG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool() -> None:
    other = SimpleNamespace(**{**vars(_CFG), "hidden_size": 1024})
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_tensors(), other, "fp8")


def test_scale_key_comes_from_the_resolved_config() -> None:
    assert scale_key(_CFG) == "vitpose-h768-l12-i3072-n12-s256x192"


def test_committed_scales_cover_every_projection() -> None:
    """Every committed model config has an entry per projection; outliers are null."""
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, values in table.items():
        match = re.fullmatch(r"vitpose-h(\d+)-l(\d+)-i(\d+)-n(\d+)-s(\d+)x(\d+)", key)
        assert match, key
        layers = int(match.group(2))
        assert len(values) == layers * len(LAYER_PROJECTIONS), key
        for layer in range(layers):
            for stem in LAYER_PROJECTIONS:
                assert f"backbone.encoder.layer.{layer}.{stem}" in values, (key, layer, stem)
        finite = [v for v in values.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in finite), key
        assert len(finite) >= 0.9 * len(values), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    assert name("backbone.encoder.layer.3.mlp.fc1") == "backbone.encoder.layer.3.mlp.fc1"
    assert name("backbone.encoder.layer.0.attention.attention.value") is not None
    assert name("backbone.encoder.layer.0.attention.output.dense") is not None
    assert name("backbone.encoder.layer.0.attention.attention") is None
    assert name("backbone.embeddings.patch_embeddings.projection") is None
    assert name("head.conv") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    table = {name: 0.01 for name in projections(_CFG)}
    table["backbone.encoder.layer.4.mlp.fc2"] = 0.5
    table["backbone.encoder.layer.4.mlp.fc1"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["backbone.encoder.layer.4.mlp.fc2"] is None
    assert marked["backbone.encoder.layer.4.mlp.fc1"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_selects_labelled_persons_by_image_id() -> None:
    annotations = {
        "annotations": [
            {"id": 3, "image_id": 9, "num_keypoints": 12, "iscrowd": 0, "bbox": [0, 0, 1, 1]},
            {"id": 1, "image_id": 4, "num_keypoints": 2, "iscrowd": 0, "bbox": [0, 0, 1, 1]},
            {"id": 2, "image_id": 4, "num_keypoints": 9, "iscrowd": 1, "bbox": [0, 0, 1, 1]},
            {"id": 5, "image_id": 7, "num_keypoints": 5, "iscrowd": 0, "bbox": [0, 0, 1, 1]},
        ]
    }
    assert [p["id"] for p in calibrate_fp8_scales.select_persons(annotations, 5)] == [5, 3]
    assert [p["id"] for p in calibrate_fp8_scales.select_persons(annotations, 1)] == [5]


def test_calibration_tool_cli_parses_both_commands(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "fetch_persons", lambda *args: calls.append(args))
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "fetch", "--out", str(tmp_path), "--count", "10"])
    calibrate_fp8_scales.main()
    monkeypatch.setattr(
        "sys.argv",
        ["calibrate", "calibrate", "--model-dir", str(tmp_path), "--data", str(tmp_path)],
    )
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 10), (tmp_path, tmp_path)]


def test_build_refuses_other_quantization_formats(tmp_path: Path) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="vitpose",
        task="image_text_to_points",
        precision="fp16",
        quantization="nvfp4",
    )
    with pytest.raises(NotImplementedError, match="supports quantization fp8"):
        model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("dtype", [trt.float16, trt.float32], ids=["fp16", "fp32"])
def test_fp8_matmul_tracks_the_unquantized_linear(dtype) -> None:
    """One FP8 projection, built alone, against the same projection unquantized."""
    torch = pytest.importorskip("torch")
    from families.vitpose import graph

    rng = np.random.default_rng(3)
    weight = rng.normal(0.0, 0.05, (64, 128)).astype(np.float32)
    rows = rng.normal(0.0, 1.0, (32, 128)).astype(np.float32)
    ctx = quantization_module.VitPoseQuantContext({"p": float(np.abs(rows).max()) / 448.0})
    outputs = []
    for quantized in (False, True):
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        source = network.add_input("rows", trt.float32, rows.shape)
        x = graph.cast(network, source, dtype)

        def fp8(net, rows_in):
            return ctx.matmul(net, rows_in, "p", weight)

        y = graph.linear(network, x, weight, np.zeros(64), matmul=fp8 if quantized else None)
        y = graph.cast(network, y, trt.float32)
        y.name = "out"
        network.mark_output(y)
        plan = builder.build_serialized_network(network, builder.create_builder_config())
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        inp = torch.from_numpy(rows).cuda()
        out = torch.empty((32, 64), device="cuda")
        context.set_tensor_address("rows", inp.data_ptr())
        context.set_tensor_address("out", out.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(out.flatten())
    assert torch.isfinite(outputs[1]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs[0], outputs[1], dim=0).item()
    assert cosine > 0.99, cosine
