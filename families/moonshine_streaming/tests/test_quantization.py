# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Moonshine Streaming FP8 quantization: weight scaling, projection coverage, calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from families.moonshine_streaming import calibrate_fp8_scales, model  # noqa: E402
from families.moonshine_streaming import quantization as quantization_module  # noqa: E402
from families.moonshine_streaming.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    DECODER_PROJECTIONS,
    ENCODER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

# The configuration of moonshine-ai/moonshine-streaming-medium that the FP8 path reads.
_CFG = {
    "hidden_size": 640,
    "num_hidden_layers": 14,
    "intermediate_size": 2560,
    "encoder_config": {"hidden_size": 768, "num_hidden_layers": 14, "intermediate_size": 3072},
}


def _tensors(cfg: dict = _CFG) -> dict[str, np.ndarray]:
    return {f"{name}.weight": np.ones((4, 4), np.float32) for name in projections(cfg)}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.05 for name in projections(_CFG)}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: table)
    return table


def test_fp8_weight_scale_is_amax_over_448() -> None:
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= 0.07 * np.abs(weight).max()


def test_fp8_weight_scale_has_a_floor() -> None:
    """A zero or near-zero weight gets the floor scale, never 0 (which would make 0/0 = NaN)."""
    for weight in (np.zeros((4, 4), np.float32), np.full((4, 4), 1e-12, np.float32)):
        packed, scale = quantize_fp8_weight(weight)
        assert scale == WEIGHT_SCALE_FLOOR
        restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
        assert np.isfinite(restored).all()


def test_fp8_weight_rejects_non_finite() -> None:
    weight = np.ones((4, 4), np.float32)
    weight[0, 0] = np.nan
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_encoder_and_decoder_projections_are_quantized(scales) -> None:
    ctx = make_quant_context(_tensors(), _CFG, "fp8")
    assert len(ctx.input_scales) == 14 * len(ENCODER_PROJECTIONS) + 14 * len(DECODER_PROJECTIONS)
    assert ctx.should_quantize("model.encoder.layers.0.self_attn.q_proj")
    assert ctx.should_quantize("model.decoder.layers.13.encoder_attn.v_proj")
    assert not ctx.should_quantize("model.encoder.embedder.linear")
    assert not ctx.should_quantize("model.decoder.proj")
    assert not ctx.should_quantize("proj_out")


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales["model.encoder.layers.12.mlp.fc2"] = None
    ctx = make_quant_context(_tensors(), _CFG, "fp8")
    assert not ctx.should_quantize("model.encoder.layers.12.mlp.fc2")
    assert ctx.should_quantize("model.encoder.layers.11.mlp.fc2")


def test_projection_without_an_entry_is_an_error(scales) -> None:
    del scales["model.decoder.layers.0.encoder_attn.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_tensors(), _CFG, "fp8")


def test_entry_without_a_projection_is_an_error(scales) -> None:
    scales["model.decoder.layers.14.mlp.fc1"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_tensors(), _CFG, "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["model.encoder.layers.0.mlp.fc1"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_tensors(), _CFG, "fp8")


def test_already_quantized_checkpoint_is_rejected(scales) -> None:
    tensors = _tensors()
    tensors["model.decoder.layers.0.mlp.fc1.weight_scale"] = np.ones((1,), np.float32)
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(tensors, _CFG, "fp8")


def test_unsupported_format_and_unknown_config_are_refused(scales, monkeypatch) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_tensors(), _CFG, "nvfp4")
    monkeypatch.undo()
    other = {**_CFG, "hidden_size": 512}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_tensors(other), other, "fp8")


def test_scale_key_comes_from_the_config() -> None:
    assert scale_key(_CFG) == "moonshine_streaming-e768x14-i3072-d640x14-i2560"


def test_committed_scales_cover_every_projection() -> None:
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, values in table.items():
        match = re.fullmatch(r"moonshine_streaming-e(\d+)x(\d+)-i(\d+)-d(\d+)x(\d+)-i(\d+)", key)
        assert match, key
        cfg = {
            "hidden_size": int(match.group(4)),
            "num_hidden_layers": int(match.group(5)),
            "intermediate_size": int(match.group(6)),
            "encoder_config": {
                "hidden_size": int(match.group(1)),
                "num_hidden_layers": int(match.group(2)),
                "intermediate_size": int(match.group(3)),
            },
        }
        assert set(values) == set(projections(cfg)), key
        finite = [v for v in values.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in finite), key
        assert len(finite) >= 0.9 * len(values), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    assert name("model.encoder.layers.3.mlp.fc2") == "model.encoder.layers.3.mlp.fc2"
    assert name("model.decoder.layers.0.encoder_attn.o_proj") is not None
    assert name("model.decoder.layers.0.self_attn.k_proj") is not None
    assert name("model.encoder.embedder.linear") is None
    assert name("model.decoder.proj") is None
    assert name("proj_out") is None


def test_calibration_tool_marks_outliers_per_stack_and_kind() -> None:
    table = {name: 0.01 for name in projections(_CFG)}
    table["model.encoder.layers.12.mlp.fc2"] = 0.5
    table["model.decoder.layers.12.mlp.fc2"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["model.encoder.layers.12.mlp.fc2"] is None
    assert marked["model.decoder.layers.12.mlp.fc2"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "calibrate", "--model-dir", str(tmp_path)])
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 128)]


def test_build_refuses_other_formats_and_precisions(tmp_path: Path) -> None:
    for changes, message in (
        ({"quantization": "nvfp4"}, "supports quantization fp8"),
        ({"precision": "bf16"}, "fp16 or fp32"),
    ):
        request = BuildRequest(
            **{
                "model_dir": tmp_path,
                "output_path": tmp_path / "b",
                "family": "moonshine_streaming",
                "task": "speech_transcription",
                "precision": "fp16",
                **changes,
            }
        )
        with pytest.raises(NotImplementedError, match=message):
            model.build(request, None)


@pytest.mark.gpu
@pytest.mark.trt
@pytest.mark.parametrize("dtype", [trt.float16, trt.float32], ids=["fp16", "fp32"])
def test_fp8_matmul_tracks_the_unquantized_linear(dtype) -> None:
    """One FP8 projection, built alone, against the same projection unquantized."""
    torch = pytest.importorskip("torch")
    from families.moonshine_streaming import graph

    rng = np.random.default_rng(3)
    weight = rng.normal(0.0, 0.05, (64, 128)).astype(np.float32)
    rows = rng.normal(0.0, 1.0, (32, 128)).astype(np.float32)
    ctx = quantization_module.MoonshineQuantContext({"p": float(np.abs(rows).max()) / 448.0})
    np_dtype = np.float16 if dtype == trt.float16 else np.float32
    outputs = []
    for quantized in (False, True):
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        source = network.add_input("rows", trt.float32, rows.shape)
        x = network.add_cast(source, dtype).get_output(0)

        def fp8(net, rows_in):
            return ctx.matmul(net, rows_in, "p", weight)

        y = graph.add_linear(
            network, x, weight, np.zeros(64), dtype=np_dtype, matmul=fp8 if quantized else None
        )
        y = network.add_cast(y, trt.float32).get_output(0)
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
