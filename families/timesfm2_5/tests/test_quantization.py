# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TimesFM 2.5 FP8: weight scaling, projection coverage, scale table, calibration tool, FP8 engine."""

from dataclasses import replace
import json
import math
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from tensorrt_model_connect import BuildRequest
from families.timesfm2_5 import calibrate_fp8_scales, model, quantization
from families.timesfm2_5.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    make_quant_context,
    projections,
    quantize_fp8_weight,
    scale_key,
)

_CONFIG = {"hidden_size": 8, "num_hidden_layers": 2, "intermediate_size": 12, "patch_length": 4}


def _weights(config=_CONFIG):
    """One small weight per projection of the checkpoint (shapes do not matter for the context)."""
    names = [f"model.layers.{layer}.{stem}" for layer in range(config["num_hidden_layers"])
             for stem in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                          "mlp.fc1", "mlp.fc2")]
    return {f"{name}.weight": np.ones((2, 2), np.float32) for name in names}


@pytest.fixture
def scales(monkeypatch):
    table = {name: 0.01 for name in projections(_CONFIG)}
    monkeypatch.setattr(quantization, "load_activation_scales", lambda _config: table)
    return table


def test_fp8_weight_scale_and_round_trip():
    weight = np.random.default_rng(0).normal(size=(16, 32)).astype(np.float32)
    packed, scale = quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == weight.shape
    assert scale == pytest.approx(np.abs(weight).max() / FP8_E4M3_MAX)
    restored = packed.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * scale
    assert np.abs(restored - weight).max() <= np.abs(weight).max() / 16


def test_zero_weight_gets_floor_scale_and_nan_is_rejected():
    packed, scale = quantize_fp8_weight(np.zeros((2, 2), np.float32))
    assert scale == quantization.WEIGHT_SCALE_FLOOR and not packed.any()
    with pytest.raises(ValueError, match="finite"):
        quantize_fp8_weight(np.full((2, 2), np.nan, np.float32))


def test_query_key_value_and_mlp_projections_are_quantized(scales):
    ctx = make_quant_context(_weights(), _CONFIG, "fp8")
    assert len(ctx.input_scales) == 10
    for stem in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "mlp.fc1", "mlp.fc2"):
        assert ctx.should_quantize(f"model.layers.1.{stem}")
    for name in ("model.layers.0.self_attn.o_proj", "model.input_ff_layer.input_layer",
                 "output_projection_point.output_layer"):
        assert not ctx.should_quantize(name)


def test_null_entry_stays_unquantized(scales):
    scales["model.layers.1.mlp.fc2"] = None
    ctx = make_quant_context(_weights(), _CONFIG, "fp8")
    assert not ctx.should_quantize("model.layers.1.mlp.fc2")
    assert ctx.should_quantize("model.layers.0.mlp.fc2")


def test_table_must_match_the_model(scales):
    del scales["model.layers.0.mlp.fc1"]
    with pytest.raises(ValueError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(), _CONFIG, "fp8")


def test_invalid_scale_and_quantized_checkpoint_are_rejected(scales):
    scales["model.layers.0.mlp.fc1"] = -1.0
    with pytest.raises(ValueError, match="finite and positive"):
        make_quant_context(_weights(), _CONFIG, "fp8")
    scales["model.layers.0.mlp.fc1"] = 0.01
    weights = {**_weights(), "model.layers.0.mlp.fc1.weight_scale": np.ones(1, np.float32)}
    with pytest.raises(ValueError, match="already quantized"):
        make_quant_context(weights, _CONFIG, "fp8")
    with pytest.raises(NotImplementedError, match="fp8"):
        make_quant_context(_weights(), _CONFIG, "nvfp4")


def test_unknown_model_config_names_the_calibration_tool():
    other = {**_CONFIG, "hidden_size": 16}
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        make_quant_context(_weights(other), other, "fp8")


def test_committed_table_covers_the_released_checkpoint():
    table = json.loads((Path(quantization.__file__).parent / ACTIVATION_SCALES_FILENAME).read_text())
    config = {"hidden_size": 1280, "num_hidden_layers": 20, "intermediate_size": 1280, "patch_length": 32}
    entries = table[scale_key(config)]
    assert set(entries) == set(projections(config))
    assert all(value is not None and math.isfinite(value) and value > 0 for value in entries.values())


def test_fp8_build_needs_a_16_bit_engine(tmp_path):
    request = BuildRequest(tmp_path, tmp_path / "out.bundle", "timesfm2_5", "time_series_forecast", "fp32",
                           quantization="fp8")
    with pytest.raises(NotImplementedError, match="fp16 or bf16"):
        model.build(request, None)
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        model.build(replace(request, precision="fp16", quantization="int8"), None)


def test_calibration_names_outliers_and_sampling():
    name = calibrate_fp8_scales.projection_name
    assert name("model.layers.3.self_attn.k_proj") == "model.layers.3.self_attn.k_proj"
    assert name("model.layers.3.mlp.fc2") == "model.layers.3.mlp.fc2"
    assert name("model.layers.3.self_attn.o_proj") is None
    assert name("model.input_ff_layer.input_layer") is None
    table = {f"model.layers.{layer}.mlp.fc2": 1.0 for layer in range(5)}
    table["model.layers.4.mlp.fc2"] = 30.0
    marked = calibrate_fp8_scales.mark_outliers(table)
    assert marked["model.layers.4.mlp.fc2"] is None and marked["model.layers.0.mlp.fc2"] == 1.0
    series = list(range(10))
    picked = calibrate_fp8_scales.sample(series, 4)
    assert len(picked) == 4 and picked == sorted(picked) and picked == calibrate_fp8_scales.sample(series, 4)
    assert calibrate_fp8_scales.sample(series, 20) == series


def test_calibration_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(calibrate_fp8_scales, "calibrate", lambda *args: calls.append(args))
    monkeypatch.setattr("sys.argv", ["calibrate_fp8_scales", "calibrate", "--model-dir", "/m", "--context", "256"])
    calibrate_fp8_scales.main()
    assert calls == [(Path("/m"), 256)]


def test_tiny_fp8_engine_matches_reference():
    """A small FP8 engine (scales from the reference's own activations) runs FP8 GEMMs and stays close."""
    import tensorrt as trt
    import torch
    from transformers import TimesFm2_5Config, TimesFm2_5ModelForPrediction

    torch.manual_seed(2031)
    config = TimesFm2_5Config(hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4, head_dim=8, patch_length=4,
        horizon_length=4, context_length=16, output_quantile_len=8, attn_implementation="eager")
    reference = TimesFm2_5ModelForPrediction(config).eval()
    values = np.sin(np.arange(16, dtype=np.float32) * 0.6) * 3 + 1
    amax, hooks = {}, []
    for name, module in reference.named_modules():
        if calibrate_fp8_scales.projection_name(name):
            hooks.append(module.register_forward_hook(
                lambda mod, inp, out, name=name: amax.__setitem__(name, float(inp[0].abs().max()))))
    with torch.inference_mode():
        expected = reference(past_values=[torch.from_numpy(values)], forecast_context_len=16).mean_predictions[0]
    for hook in hooks:
        hook.remove()
    weights = {name: tensor.numpy() for name, tensor in reference.state_dict().items()}
    ctx = quantization.TimesFm25QuantContext({name: value / FP8_E4M3_MAX for name, value in amax.items()})
    assert len(ctx.input_scales) == 10
    plan = model.compile_engine(config.to_dict(), weights, 16, precision="fp16", quant_ctx=ctx)
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    layers = engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON)
    assert "FP8" in layers or "fp8" in layers or "e4m3" in layers
    context = engine.create_execution_context()
    inputs = {"past_values": torch.from_numpy(values).cuda(), "padding": torch.zeros(16, device="cuda"),
              "is_positive": torch.tensor([0.0], device="cuda")}
    actual = torch.empty(4, device="cuda")
    for name, tensor in {**inputs, "forecast": actual}.items():
        assert context.set_tensor_address(name, tensor.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    error = float((actual.cpu() - expected).abs().max()) / max(1.0, float(expected.abs().max()))
    assert torch.isfinite(actual).all() and error < 0.1, error
