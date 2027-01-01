# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-4.5V FP8 recipe, scale file and a small FP8 MoE engine."""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest

from families.glm4v_moe import calibrate_fp8_scales
from families.glm4v_moe.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    INPUTS,
    Glm4vMoeFP8Context,
    expected_names,
    load_activation_scales,
    outlier_scales,
    quantize_fp8,
    refuse_quantized_checkpoint,
    scale_key,
)
from tools.variant_coverage import covers_variant

TEXT = dict(
    hidden_size=4096,
    num_hidden_layers=46,
    n_routed_experts=128,
    moe_intermediate_size=1408,
    first_k_dense_replace=1,
)


def test_scale_file_covers_the_published_checkpoint():
    table = json.loads((Path(__file__).parents[1] / ACTIVATION_SCALES_FILENAME).read_text())
    keys = [key for key in table if key.startswith("glm4v_moe-h4096-l46-e128-i1408-n")]
    assert len(keys) == 1
    scales = table[keys[0]]["scales"]
    names = expected_names(TEXT)
    assert set(scales) == set(names)
    assert len(names) == 46 * len(INPUTS) - 1
    for name in names:
        value = scales[name]
        if name.endswith((".down", ".experts_down")) and value is None:
            continue
        assert np.isfinite(value) and value > 0, name


def test_unknown_model_config_asks_for_calibration(tmp_path):
    path = tmp_path / "scales.json"
    path.write_text("{}")
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        load_activation_scales(TEXT, np.ones(4096, np.float32), path)


def test_incomplete_scale_entry_is_refused(tmp_path):
    final_norm = np.ones(4096, np.float32)
    scales = {name: 0.01 for name in expected_names(TEXT)}
    path = tmp_path / "scales.json"
    key = scale_key(TEXT, final_norm)
    path.write_text(json.dumps({key: {"scales": scales}}))
    assert load_activation_scales(TEXT, final_norm, path) == scales
    for broken in ({**scales, "layers.3.qkv": None}, {**scales, "layers.5.o": -1.0}):
        path.write_text(json.dumps({key: {"scales": broken}}))
        with pytest.raises(ValueError):
            load_activation_scales(TEXT, final_norm, path)
    del scales["layers.7.gate_up"]
    path.write_text(json.dumps({key: {"scales": scales}}))
    with pytest.raises(ValueError, match="layers.7.gate_up"):
        load_activation_scales(TEXT, final_norm, path)


def test_dense_first_layer_has_no_routed_scale():
    names = expected_names(TEXT)
    assert "layers.0.experts_down" not in names
    assert "layers.1.experts_down" in names and "layers.0.down" in names


def test_down_outliers_stay_unquantized():
    scales = {f"layers.{i}.down": 1.0 for i in range(5)}
    scales |= {f"layers.{i}.experts_down": 1.0 for i in range(5)}
    scales |= {"layers.2.down": 25.0, "layers.3.experts_down": 19.0, "layers.4.qkv": 100.0}
    result = outlier_scales(scales)
    assert result["layers.2.down"] is None
    assert result["layers.3.experts_down"] == 19.0
    assert result["layers.4.qkv"] == 100.0


def test_fp8_weight_quantization_round_trip():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    weight = (rng.standard_normal((3, 32, 48)) * [[[0.1]], [[1.0]], [[4.0]]]).astype(
        ml_dtypes.bfloat16
    )
    data, scales = quantize_fp8(weight)
    assert data.dtype == np.uint8 and data.shape == weight.shape and scales.shape == (1,)
    values = torch.from_numpy(data).view(torch.float8_e4m3fn).float().numpy()
    restored = values * scales
    original = weight.astype(np.float32)
    np.testing.assert_allclose(scales, np.abs(original).max() / FP8_E4M3_MAX, rtol=1e-6)
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    assert np.all(np.abs(restored - original) <= np.abs(original) / 16 + scales.max() / 64)
    with pytest.raises(ValueError):
        quantize_fp8(np.zeros((4, 16), ml_dtypes.bfloat16))


def test_quantized_checkpoint_is_refused():
    refuse_quantized_checkpoint(["model.language_model.layers.0.self_attn.q_proj.weight"])
    with pytest.raises(ValueError, match="already quantized"):
        refuse_quantized_checkpoint(["model.language_model.layers.0.mlp.down_proj.weight_scale"])


def test_calibration_names_match_the_recipe():
    assert set(calibrate_fp8_scales.LINEAR_INPUTS.values()) <= set(INPUTS)
    assert calibrate_fp8_scales.PROFILE_TOKENS == 128
    assert calibrate_fp8_scales.IMAGE_SIZE == 224


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="bf16", quantization="fp8")
def test_small_fp8_moe_engine_tracks_bf16():
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from families.glm4v_moe.model import compile_engine
    from families.glm4v_moe.tests.math_check import execute

    experts, hidden, inter = 16, 64, 32
    text = dict(
        TEXT,
        hidden_size=hidden,
        num_hidden_layers=2,
        n_routed_experts=experts,
        moe_intermediate_size=inter,
        num_experts_per_tok=4,
        routed_scaling_factor=1.0,
    )
    rng = np.random.default_rng(11)

    def bf16(*shape, scale=0.08):
        return (rng.standard_normal(shape) * scale).astype(ml_dtypes.bfloat16)

    p = "model.language_model.layers.1.mlp"
    weights = {
        p + ".gate.weight": bf16(experts, hidden, scale=0.5).astype(np.float32),
        p + ".gate.e_score_correction_bias": np.linspace(-0.02, 0.03, experts, dtype=np.float32),
    }
    for name, shape in (("gate_proj", (inter, hidden)), ("up_proj", (inter, hidden))):
        weights[f"{p}.shared_experts.{name}.weight"] = bf16(*shape)
        for i in range(experts):
            weights[f"{p}.experts.{i}.{name}.weight"] = bf16(*shape)
    weights[f"{p}.shared_experts.down_proj.weight"] = bf16(hidden, inter)
    for i in range(experts):
        weights[f"{p}.experts.{i}.down_proj.weight"] = bf16(hidden, inter)
    config = dict(text_config=text)
    x = torch.from_numpy(rng.standard_normal((1, 9, hidden)).astype(np.float32)).bfloat16()
    scales = {name: None for name in expected_names(text)}
    # Inputs stay below 4; the margin avoids clipping, which would hide a graph bug.
    for kind in ("gate_up", "down", "experts_down"):
        scales[f"layers.1.{kind}"] = 8.0 / FP8_E4M3_MAX
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    outputs = {}
    for name, quant in (("bf16", None), ("fp8", Glm4vMoeFP8Context(scales))):
        plan = compile_engine(weights, config, "moe", 1, capacity=16, quant=quant)
        engine = runtime.deserialize_cuda_engine(plan)
        outputs[name] = execute(engine, engine.create_execution_context(), dict(hidden=x))
        if quant is not None:
            inspector = engine.create_engine_inspector()
            layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
            expert_gemms = [
                layer["Name"]
                for layer in layers["Layers"]
                if any(i.get("Datatype") == "FP8" for i in layer.get("Inputs", []))
                and any(
                    c.get("Datatype") == "FP8" and c["Dimensions"][0] == experts
                    for c in layer.get("Constants", [])
                )
            ]
            # Gate/up and down of the routed experts run as FP8 GEMMs, not dequantized weights.
            assert len(expert_gemms) >= 2, expert_gemms
    wanted = outputs["bf16"]["next_hidden"].float()
    actual = outputs["fp8"]["next_hidden"].float()
    assert torch.isfinite(actual).all()
    relative = (actual - wanted).norm() / wanted.norm()
    assert 0 < relative < 0.08, relative
