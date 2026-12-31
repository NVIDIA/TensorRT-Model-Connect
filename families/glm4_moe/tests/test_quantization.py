# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-4 MoE FP8 recipe, scale file and a small FP8 decoder-layer engine."""

import json
from pathlib import Path

import ml_dtypes
import numpy as np
import pytest
from safetensors.numpy import save_file

from families.glm4_moe import calibrate_fp8_scales
from families.glm4_moe.config import load_config
from families.glm4_moe.quantization import (
    ACTIVATION_SCALES_FILENAME,
    FP8_E4M3_MAX,
    INPUTS,
    Glm4MoeFP8Context,
    expected_names,
    load_activation_scales,
    outlier_scales,
    quantize_fp8,
    quantize_fp8_grid,
    refuse_quantized_checkpoint,
    scale_key,
)
from families.glm4_moe.tests.test_checkpoint import tiny_tensors, write_config
from tools.variant_coverage import covers_variant


class _Air:
    hidden_size = 4096
    num_hidden_layers = 46
    n_routed_experts = 128
    moe_intermediate_size = 1408
    first_k_dense_replace = 1
    n_shared_experts = 1


def test_scale_file_covers_the_published_checkpoint():
    table = json.loads((Path(__file__).parents[1] / ACTIVATION_SCALES_FILENAME).read_text())
    keys = [key for key in table if key.startswith("glm4_moe-h4096-l46-e128-i1408-n")]
    assert len(keys) == 1
    scales = table[keys[0]]["scales"]
    names = expected_names(_Air)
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
        load_activation_scales(_Air, np.ones(4096, np.float32), path)


def test_incomplete_scale_entry_is_refused(tmp_path):
    final_norm = np.ones(4096, np.float32)
    scales = {name: 0.01 for name in expected_names(_Air)}
    path = tmp_path / "scales.json"
    key = scale_key(_Air, final_norm)
    path.write_text(json.dumps({key: {"scales": scales}}))
    assert load_activation_scales(_Air, final_norm, path) == scales
    for broken in ({**scales, "layers.3.qkv": None}, {**scales, "layers.5.o": -1.0}):
        path.write_text(json.dumps({key: {"scales": broken}}))
        with pytest.raises(ValueError):
            load_activation_scales(_Air, final_norm, path)
    del scales["layers.7.gate_up"]
    path.write_text(json.dumps({key: {"scales": scales}}))
    with pytest.raises(ValueError, match="layers.7.gate_up"):
        load_activation_scales(_Air, final_norm, path)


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
    weight = (rng.standard_normal((3, 32, 48)) * 0.2).astype(ml_dtypes.bfloat16)
    original = weight.astype(np.float32)
    data, scale = quantize_fp8(weight)
    grid, grid_scale = quantize_fp8_grid(weight)
    assert data.dtype == np.uint8 and grid.dtype == np.float16 and data.shape == weight.shape
    assert scale == grid_scale == pytest.approx(np.abs(original).max() / FP8_E4M3_MAX, rel=1e-6)
    values = torch.from_numpy(data).view(torch.float8_e4m3fn).float().numpy()
    np.testing.assert_array_equal(values, grid.astype(np.float32))
    restored = values * scale
    # e4m3 keeps 3 mantissa bits: relative error at most 1/16 above the subnormal range.
    assert np.all(np.abs(restored - original) <= np.abs(original) / 16 + scale / 64)
    with pytest.raises(ValueError):
        quantize_fp8(np.zeros((4, 16), ml_dtypes.bfloat16))


def test_quantized_checkpoint_is_refused():
    refuse_quantized_checkpoint(["model.layers.0.self_attn.q_proj.weight"])
    with pytest.raises(ValueError, match="already quantized"):
        refuse_quantized_checkpoint(["model.layers.0.mlp.down_proj.weight_scale"])


def test_calibration_names_match_the_recipe():
    assert set(calibrate_fp8_scales.LINEAR_INPUTS.values()) <= set(INPUTS)
    assert [calibrate_fp8_scales.token_limit(i) for i in range(8)] == [512] * 7 + [1024]


def _fp8_gemm_layers(trt, engine):
    inspector = engine.create_engine_inspector()
    layers = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    return [
        layer["Name"]
        for layer in layers["Layers"]
        if any(i.get("Datatype") == "FP8" for i in layer.get("Inputs", []))
        and any(c.get("Datatype") == "FP8" for c in layer.get("Constants", []))
    ]


@pytest.mark.gpu
@pytest.mark.trt
@covers_variant(precision="bf16", quantization="fp8")
def test_small_fp8_layer_engines_track_bf16(tmp_path):
    trt = pytest.importorskip("tensorrt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    from families.glm4_moe.graph import build_layer_engine
    from families.glm4_moe.rope import rope_tables
    from families.glm4_moe.weights import BF16, CheckpointWeights

    write_config(tmp_path)
    rng = np.random.default_rng(3)
    tensors = {
        name: (rng.standard_normal(value.shape) * 0.2 + (1.0 if "norm" in name else 0.0)).astype(
            np.float32
        )
        for name, value in tiny_tensors().items()
    }
    save_file(tensors, tmp_path / "model.safetensors")
    config = load_config(tmp_path)
    cos, sin = rope_tables(config, 16)
    scales = {name: None for name in expected_names(config)}
    # Every input stays below 4; the margin avoids clipping, which would hide a graph bug.
    for name in scales:
        scales[name] = 8.0 / FP8_E4M3_MAX
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    hidden = torch.from_numpy(rng.standard_normal((6, 1, 16)).astype(np.float32)).bfloat16()
    with CheckpointWeights(tmp_path, config) as weights:
        for layer in range(2):
            outputs = {}
            for name, quant in (("bf16", None), ("fp8", Glm4MoeFP8Context(dict(scales)))):
                plan = build_layer_engine(
                    config,
                    layer,
                    weights.load_layer(layer),
                    cos.astype(BF16),
                    sin.astype(BF16),
                    max_cache_length=16,
                    verbose=False,
                    quant=quant,
                )
                engine = runtime.deserialize_cuda_engine(plan)
                if quant is not None:
                    fp8_gemms = _fp8_gemm_layers(trt, engine)
                    # Projections run as FP8 GEMMs, not as dequantized BF16 weights.
                    assert len(fp8_gemms) >= 2, (layer, fp8_gemms)
                context = engine.create_execution_context()
                cache = [
                    torch.zeros((1, 2, 16, 8), dtype=torch.bfloat16, device="cuda") for _ in "kv"
                ]
                rows = []
                for position in range(hidden.shape[0]):
                    x = hidden[position].cuda()
                    pos = torch.tensor([position], dtype=torch.int32, device="cuda")
                    out = torch.empty_like(x)
                    for tensor, value in (
                        ("hidden", x),
                        ("position_id", pos),
                        ("hidden_out", out),
                        ("cache_k", cache[0]),
                        ("present_k", cache[0]),
                        ("cache_v", cache[1]),
                        ("present_v", cache[1]),
                    ):
                        context.set_tensor_address(tensor, value.data_ptr())
                    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
                    torch.cuda.synchronize()
                    rows.append(out.float().cpu())
                outputs[name] = torch.cat(rows)
            assert torch.isfinite(outputs["fp8"]).all()
            delta = outputs["fp8"] - outputs["bf16"]
            residual = outputs["bf16"] - hidden.view(-1, 16).float()
            relative = delta.norm() / residual.norm()
            assert 0 < relative < 0.1, (layer, relative)
