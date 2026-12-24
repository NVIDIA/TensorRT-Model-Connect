# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FSMT FP8 self-quantization: weight quantizer, scale table, build options, Q/DQ GEMM."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.fsmt import calibrate_fp8_scales as calibration
from families.fsmt import model as model_mod, quantization as Q
from families.fsmt.config import Config
from tensorrt_model_connect import BuildRequest
from tools.variant_coverage import covers_variant

WIDTH, FFN = 32, 64
_CONFIG = Config(WIDTH, 2, 1, 4, 4, FFN, FFN, 16, 24, 24, 8, 8, 1)


@pytest.fixture
def weights():
    rng = np.random.default_rng(0)
    tensors = {}
    for name in Q.module_names(_CONFIG):
        stem = name.rsplit(".", 1)[-1]
        shape = {"fc1": (FFN, WIDTH), "fc2": (WIDTH, FFN)}.get(stem, (WIDTH, WIDTH))
        tensors[f"{name}.weight"] = (rng.standard_normal(shape) * 0.05).astype(np.float32)
    return tensors


def _table(value=0.02, null=()):
    return {name: (None if name in null else value) for name in Q.module_names(_CONFIG)}


def _patch(monkeypatch, table):
    monkeypatch.setattr(Q, "load_activation_scales", lambda _key: table)


def test_quantize_fp8_weight_scale_and_bytes():
    weight = np.random.default_rng(1).standard_normal((48, 32)).astype(np.float32)
    packed, scale = Q.quantize_fp8_weight(weight)
    assert scale == pytest.approx(float(np.abs(weight).max()) / 448.0)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() * 0.07  # e4m3 half step
    with pytest.raises(ValueError, match="amax"):
        Q.quantize_fp8_weight(np.zeros((2, 2), np.float32))


def test_module_names_cover_encoder_and_decoder():
    names = Q.module_names(replace(_CONFIG, encoder_layers=6, decoder_layers=6))
    assert len(names) == 6 * 6 + 6 * 10
    assert "model.encoder.layers.5.self_attn.out_proj" in names
    assert "model.decoder.layers.5.encoder_attn.k_proj" in names
    assert not any("encoder.layers" in name and "encoder_attn" in name for name in names)


def test_projection_name_matches_only_quantized_modules():
    for name in (
        "model.encoder.layers.3.fc2",
        "model.encoder.layers.3.self_attn.v_proj",
        "model.decoder.layers.0.encoder_attn.out_proj",
    ):
        assert Q.projection_name(name) == name
    for name in (
        "model.encoder.layers.3.encoder_attn.q_proj",
        "model.encoder.layers.3.self_attn",
        "model.encoder.layers.3.final_layer_norm",
        "model.decoder.output_projection",
        "model.encoder.embed_tokens",
        "model.decoder.layers",
    ):
        assert Q.projection_name(name) is None


def test_scale_key_names_config_and_weights(weights):
    key = Q.scale_key(_CONFIG, weights)
    assert key.startswith(f"fsmt-d{WIDTH}-e2-d1-f{FFN}-v24-w")
    changed = dict(weights)
    name = "model.encoder.layers.0.self_attn.q_proj.weight"
    changed[name] = changed[name] * 2
    assert Q.scale_key(_CONFIG, changed) != key


def test_committed_scales_cover_the_supported_model():
    path = Path(Q.__file__).parent / Q.ACTIVATION_SCALES_FILENAME
    table = json.loads(path.read_text(encoding="utf-8"))
    assert any(key.startswith("fsmt-d1024-e6-d6-f8192-v42024-") for key in table)
    wmt19 = replace(_CONFIG, encoder_layers=6, decoder_layers=6)
    for key, scales in table.items():
        assert list(scales) == Q.module_names(wmt19), key
        assert all(value is None or value > 0 for value in scales.values()), key


def test_unknown_model_is_refused(weights):
    with pytest.raises(NotImplementedError, match=r"calibrate_fp8_scales\.py"):
        Q.quantize_fsmt(_CONFIG, weights, "fp8")


def test_context_quantizes_every_projection(weights, monkeypatch):
    _patch(monkeypatch, _table())
    ctx = Q.quantize_fsmt(_CONFIG, weights, "fp8")
    assert len(ctx.projections) == 2 * 6 + 10
    name = "model.decoder.layers.0.fc1"
    assert ctx.projections[name].packed.shape == (FFN, WIDTH)
    assert ctx.projections[name].input_scale == pytest.approx(0.02)
    assert np.array_equal(
        ctx.projections[name].packed, Q.quantize_fp8_weight(weights[f"{name}.weight"])[0]
    )
    assert not ctx.should_quantize("model.decoder.output_projection")


def test_null_entry_stays_fp16(weights, monkeypatch):
    _patch(monkeypatch, _table(null=("model.encoder.layers.1.fc2",)))
    ctx = Q.quantize_fsmt(_CONFIG, weights, "fp8")
    assert not ctx.should_quantize("model.encoder.layers.1.fc2")
    assert len(ctx.projections) == 2 * 6 + 10 - 1


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: t.pop("model.encoder.layers.0.fc1"), r"layers\.0\.fc1"),
        (lambda t: t.update({"model.encoder.layers.7.fc1": 0.02}), r"layers\.7\.fc1"),
        (lambda t: t.update({"model.decoder.layers.0.fc2": 0.0}), "finite and positive"),
        (lambda t: t.update({"model.decoder.layers.0.fc2": float("inf")}), "finite and positive"),
        (lambda t: t.update({"model.decoder.layers.0.fc2": True}), "finite and positive"),
    ],
)
def test_bad_scale_table_is_refused(weights, monkeypatch, edit, match):
    table = _table()
    edit(table)
    _patch(monkeypatch, table)
    with pytest.raises(ValueError, match=match):
        Q.quantize_fsmt(_CONFIG, weights, "fp8")


def test_only_fp8_is_supported(weights):
    with pytest.raises(NotImplementedError, match="quantization"):
        Q.quantize_fsmt(_CONFIG, weights, "nvfp4")


def _request(tmp_path: Path, quantization: str, precision: str = "fp16") -> BuildRequest:
    return BuildRequest(
        model_dir=tmp_path,
        output_path=tmp_path / "out.bundle",
        family="fsmt",
        task="conditional_text_generation",
        precision=precision,
        quantization=quantization,
    )


def test_build_refuses_other_formats_and_fp32(tmp_path):
    with pytest.raises(NotImplementedError, match="quantization"):
        model_mod.build(_request(tmp_path, "nvfp4"), SimpleNamespace())
    with pytest.raises(ValueError, match="fp16"):
        model_mod.build(_request(tmp_path, "fp8", "fp32"), SimpleNamespace())


@pytest.mark.parametrize("marker", ["config", "hf_quant_config"])
def test_build_refuses_an_already_quantized_checkpoint(tmp_path, marker):
    raw = {"model_type": "fsmt"}
    if marker == "config":
        raw["quantization_config"] = {"quant_method": "modelopt"}
    else:
        (tmp_path / "hf_quant_config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="already quantized"):
        model_mod.build(_request(tmp_path, "fp8"), SimpleNamespace())


def test_outlier_scales_become_null():
    scales = {f"model.encoder.layers.{i}.fc2": 0.01 for i in range(6)}
    scales |= {f"model.decoder.layers.{i}.fc2": 0.2 for i in range(6)}
    scales["model.encoder.layers.3.fc2"] = 0.5
    table, excluded = calibration.split_outlier_scales(scales)
    assert excluded == ["model.encoder.layers.3.fc2"]
    assert table["model.encoder.layers.2.fc2"] == 0.01
    assert table["model.decoder.layers.3.fc2"] == 0.2


def test_calibration_cli_requires_a_model_dir():
    with pytest.raises(SystemExit):
        calibration.main([])


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="fp16", quantization="fp8")
def test_fp8_projection_runs_an_fp8_gemm(weights, monkeypatch):
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    _patch(monkeypatch, _table(value=4.0 / 448))
    ctx = Q.quantize_fsmt(_CONFIG, weights, "fp8")
    name = "model.encoder.layers.0.fc1"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.float16, (16, WIDTH))
    output = network.add_cast(ctx.linear(trt, network, source, name), trt.float32).get_output(0)
    output.name = "y"
    network.mark_output(output)
    options = builder.create_builder_config()
    ctx.configure_build(trt, options)
    engine = trt.Runtime(logger).deserialize_cuda_engine(
        builder.build_serialized_network(network, options)
    )
    info = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "fp8" in info.lower() or "e4m3" in info.lower()
    x_host = np.clip(np.random.default_rng(2).standard_normal((16, WIDTH)), -4, 4).astype(
        np.float16
    )
    x = torch.from_numpy(x_host).cuda()
    y = torch.empty(16, FFN, device="cuda")
    context = engine.create_execution_context()
    context.set_tensor_address("x", x.data_ptr())
    context.set_tensor_address("y", y.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    # Reference: the same FP8 rounding of input and weight, accumulated in float64 on the host,
    # so the bound covers the GEMM accumulation and the fp16 output, not the FP8 rounding.
    entry = ctx.projections[name]
    x_scale = np.float32(entry.input_scale)
    x_fp8 = np.clip(x_host.astype(np.float32) / x_scale, -448, 448).astype(ml_dtypes.float8_e4m3fn)
    w_fp8 = entry.packed.view(ml_dtypes.float8_e4m3fn)
    expected = (x_fp8.astype(np.float64) * x_scale) @ (
        w_fp8.astype(np.float64) * np.float32(entry.weight_scale)
    ).T
    error = np.abs(y.double().cpu().numpy() - expected).max()
    assert error <= 0.01 * np.abs(expected).max()
