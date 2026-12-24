# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Granite Speech Plus FP8 quantization: weight scaling, projection coverage, calibration tool."""

from __future__ import annotations

import json
import re
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

trt = pytest.importorskip("tensorrt")

from tensorrt_model_connect import BuildRequest  # noqa: E402

from families.granite_speech_plus import calibrate_fp8_scales, model  # noqa: E402
from families.granite_speech_plus.graph import Graph  # noqa: E402
from families.granite_speech_plus import quantization as quantization_module  # noqa: E402
from families.granite_speech_plus.quantization import (  # noqa: E402
    ACTIVATION_SCALES_FILENAME,
    LAYER_PROJECTIONS,
    WEIGHT_SCALE_FLOOR,
    in_work_type,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)


def _cfg(layers: int = 40, hidden: int = 2048) -> dict:
    """The decoder geometry the FP8 path reads (granite-speech-4.1-2b-plus)."""
    return {
        "text_config": {
            "hidden_size": hidden,
            "num_hidden_layers": layers,
            "intermediate_size": 4096,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
        }
    }


def _names(cfg=None) -> set[str]:
    return {f"{name}.weight" for name in projections(cfg or _cfg())}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.05 for name in projections(_cfg())}
    monkeypatch.setattr(quantization_module, "load_activation_scales", lambda _cfg: table)
    return table


def test_fp8_weight_scale_is_amax_over_448_in_the_work_type() -> None:
    weight = np.random.default_rng(1).normal(0.0, 0.1, (16, 32)).astype(np.float32)
    for dtype in (trt.float32, trt.bfloat16):
        packed, scale = quantize_fp8_weight(weight, dtype)
        assert scale == in_work_type(float(np.abs(weight).max()) / 448.0, dtype)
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
    weight[0, 0] = np.inf
    with pytest.raises(ValueError, match="amax"):
        quantize_fp8_weight(weight)


def test_every_decoder_projection_is_quantized(scales) -> None:
    ctx = make_quant_context(_names(), _cfg(), "fp8")
    assert len(ctx.input_scales) == 40 * len(LAYER_PROJECTIONS)
    p = "model.language_model.layers"
    assert ctx.should_quantize(f"{p}.0.self_attn.q_proj")
    assert ctx.should_quantize(f"{p}.39.mlp.down_proj")
    assert not ctx.should_quantize(f"{p}.0.self_attn.o_proj")
    assert not ctx.should_quantize("model.encoder.layers.0.attn.to_q")
    assert not ctx.should_quantize("model.encoder.layers.0.ff1.up_proj")
    assert not ctx.should_quantize("model.projector.linear")


def test_outlier_projection_stays_unquantized(scales) -> None:
    scales["model.language_model.layers.15.mlp.down_proj"] = None
    ctx = make_quant_context(_names(), _cfg(), "fp8")
    assert not ctx.should_quantize("model.language_model.layers.15.mlp.down_proj")
    assert ctx.should_quantize("model.language_model.layers.14.mlp.down_proj")


def test_projection_without_an_entry_is_an_error(scales) -> None:
    del scales["model.language_model.layers.0.self_attn.k_proj"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_names(), _cfg(), "fp8")


def test_entry_without_a_projection_is_an_error(scales) -> None:
    scales["model.language_model.layers.40.self_attn.k_proj"] = 0.05
    with pytest.raises(ValueError, match="without a projection"):
        make_quant_context(_names(), _cfg(), "fp8")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_non_positive_scale_is_an_error(scales, value) -> None:
    scales["model.language_model.layers.0.mlp.gate_proj"] = value
    with pytest.raises(ValueError, match="positive"):
        make_quant_context(_names(), _cfg(), "fp8")


def test_missing_checkpoint_weight_is_an_error(scales) -> None:
    names = _names() - {"model.language_model.layers.5.mlp.up_proj.weight"}
    with pytest.raises(ValueError, match="no model.language_model.layers.5.mlp.up_proj.weight"):
        make_quant_context(names, _cfg(), "fp8")


def test_already_quantized_checkpoint_is_rejected(scales) -> None:
    names = _names() | {"model.language_model.layers.0.self_attn.q_proj.weight_scale"}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(names, _cfg(), "fp8")


def test_unsupported_format_and_unknown_config_are_refused(scales, monkeypatch) -> None:
    with pytest.raises(NotImplementedError, match="nvfp4"):
        make_quant_context(_names(), _cfg(), "nvfp4")
    monkeypatch.undo()
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_names(_cfg(hidden=512)), _cfg(hidden=512), "fp8")


def test_scale_key_comes_from_the_config() -> None:
    assert scale_key(_cfg()) == "granite_speech_plus-h2048-l40-i4096-q16-kv4"


def test_committed_scales_cover_every_projection() -> None:
    table = json.loads(
        (Path(quantization_module.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text()
    )
    assert table
    for key, values in table.items():
        match = re.fullmatch(r"granite_speech_plus-h(\d+)-l(\d+)-i(\d+)-q(\d+)-kv(\d+)", key)
        assert match, key
        layers = int(match.group(2))
        assert set(values) == set(projections(_cfg(layers=layers))), key
        finite = [v for v in values.values() if v is not None]
        assert all(np.isfinite(v) and v > 0 for v in finite), key
        assert len(finite) >= 0.9 * len(values), f"{key}: too many projections left unquantized"


def test_calibration_tool_maps_module_names_to_checkpoint_names() -> None:
    name = calibrate_fp8_scales.projection_name
    p = "model.language_model.layers"
    assert name(f"{p}.3.mlp.down_proj") == f"{p}.3.mlp.down_proj"
    assert name(f"{p}.0.self_attn.v_proj") is not None
    assert name(f"{p}.0.self_attn.o_proj") is None
    assert name(f"{p}.0.self_attn.q_norm") is None
    assert name("model.encoder.layers.0.attn.to_q") is None
    assert name("model.projector.qformer.encoder.layer.0.attention.attention.query") is None
    assert name("lm_head") is None


def test_calibration_tool_marks_outliers_against_the_median_of_their_kind() -> None:
    table = {name: 0.01 for name in projections(_cfg())}
    table["model.language_model.layers.5.mlp.down_proj"] = 0.5
    table["model.language_model.layers.5.mlp.up_proj"] = 0.15
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["model.language_model.layers.5.mlp.down_proj"] is None
    assert marked["model.language_model.layers.5.mlp.up_proj"] == 0.15
    assert sum(v is None for v in marked.values()) == 1


def test_calibration_tool_cli(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate", "calibrate", "--model-dir", str(tmp_path)])
    calibrate_fp8_scales.main()
    assert calls == [(tmp_path, 128)]


@pytest.mark.parametrize(
    ("precision", "quantization", "error", "message"),
    [
        ("bf16", "nvfp4", NotImplementedError, "supports quantization none or fp8"),
        ("fp32", "fp8", ValueError, "FP8 builds require bf16"),
    ],
)
def test_build_refuses_other_quantized_variants(
    tmp_path: Path, precision, quantization, error, message
) -> None:
    request = BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "b",
        family="granite_speech_plus",
        task="speech_transcription",
        precision=precision,
        quantization=quantization,
    )
    with pytest.raises(error, match=message):
        model.build(request, None)


@pytest.mark.parametrize("precision", ["bf16", "fp32"])
def test_fp8_linear_tracks_the_unquantized_linear(precision) -> None:
    """One FP8 projection with a bias, built alone, against the same projection unquantized."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rng = np.random.default_rng(3)
    weights = {
        "p.weight": rng.normal(0.0, 0.05, (64, 128)).astype(np.float32),
        "p.bias": rng.normal(0.0, 0.05, (64,)).astype(np.float32),
    }
    rows = rng.normal(0.0, 1.0, (1, 32, 128)).astype(np.float32)
    ctx = quantization_module.GraniteSpeechPlusQuantContext(
        {"p": float(np.abs(rows).max()) / 448.0}
    )
    outputs = []
    for quantized in (False, True):
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        g = Graph(network, weights, precision, ctx if quantized else None)
        source = network.add_input("rows", trt.float32, rows.shape)
        g.output(g.linear(g.cast(source, g.work), "p"), "out")
        plan = builder.build_serialized_network(network, builder.create_builder_config())
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        inp = torch.from_numpy(rows).cuda()
        out = torch.empty((1, 32, 64), device="cuda")
        context.set_tensor_address("rows", inp.data_ptr())
        context.set_tensor_address("out", out.data_ptr())
        context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        outputs.append(out.flatten())
    assert torch.isfinite(outputs[1]).all()
    cosine = torch.nn.functional.cosine_similarity(outputs[0], outputs[1], dim=0).item()
    assert cosine > 0.99, cosine
