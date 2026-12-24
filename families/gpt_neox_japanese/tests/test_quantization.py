# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization: weight scales, the stored scale table, refusals and the FP8 GEMM."""

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from families.gpt_neox_japanese import calibrate_fp8_scales as calibration
from families.gpt_neox_japanese import quantization as quant
from families.gpt_neox_japanese.model import build
from tensorrt_model_connect import BuildRequest

CONFIG = {"hidden_size": 2560, "num_hidden_layers": 32, "intermediate_multiple_size": 4}


def _weights(cfg):
    return {f"{name}.weight": None for name in quant.projections(cfg)}


def test_weight_scale_is_amax_over_448_and_round_trips():
    import torch

    rng = np.random.default_rng(0)
    weight = rng.normal(0.0, 0.02, (64, 32)).astype(np.float16).astype(np.float32)
    weight[3, 5] = -0.75
    packed, scale = quant.quantize_fp8_weight(weight)
    assert packed.dtype == np.uint8 and packed.shape == (64, 32)
    assert scale >= 0.75 / 448.0
    assert scale == pytest.approx(0.75 / 448.0, rel=2.0**-10)
    assert float(np.float16(scale)) == scale
    restored = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().numpy() * scale
    # e4m3 keeps 3 mantissa bits: half a step is at most 1/16 of the value (or of 2**-6 * scale).
    bound = np.maximum(np.abs(weight) / 16, scale * 2.0**-10)
    assert (np.abs(restored - weight) <= bound).all()
    assert restored[3, 5] == pytest.approx(-0.75, rel=2.0**-4)


def test_all_zero_weight_uses_the_scale_floor():
    packed, scale = quant.quantize_fp8_weight(np.zeros((4, 4), np.float32))
    assert scale == quant.WEIGHT_SCALE_FLOOR
    assert not packed.any()


def test_stored_table_covers_the_2_7b_model():
    assert quant.scale_key(CONFIG) == "gpt_neox_japanese-h2560-l32-m4"
    table = quant.load_activation_scales(CONFIG)
    assert set(table) == set(quant.projections(CONFIG))
    assert len(table) == 32 * 4
    skipped = sorted(name for name, value in table.items() if value is None)
    assert skipped == sorted(
        f"layers.{layer}.{stem}" for layer in range(3) for stem in quant.LAYER_PROJECTIONS
    )
    assert all(math.isfinite(v) and v > 0 for v in table.values() if v is not None)
    context = quant.make_quant_context(CONFIG, _weights(CONFIG))
    assert len(context.input_scales) == 29 * 4
    assert context.should_quantize("layers.3.attention.query_key_value")
    assert context.should_quantize("layers.31.mlp.dense_4h_to_h")
    assert not context.should_quantize("layers.2.mlp.dense_h_to_4h")
    assert not context.should_quantize("embed_in")


def test_unknown_model_config_names_the_calibration_tool():
    cfg = dict(CONFIG, num_hidden_layers=2)
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales"):
        quant.make_quant_context(cfg, _weights(cfg))


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (lambda t: t.pop("layers.5.mlp.dense_h_to_4h"), "does not match"),
        (lambda t: t.update({"layers.99.mlp.dense_h_to_4h": 1.0}), "does not match"),
        (lambda t: t.update({"layers.5.mlp.dense_h_to_4h": float("nan")}), "finite"),
        (lambda t: t.update({"layers.5.mlp.dense_h_to_4h": 0.0}), "positive"),
        (lambda t: t.update({"layers.5.mlp.dense_h_to_4h": True}), "number"),
    ],
)
def test_bad_scale_tables_are_refused(monkeypatch, change, error):
    table = dict(quant.load_activation_scales(CONFIG))
    change(table)
    monkeypatch.setattr(quant, "load_activation_scales", lambda _cfg: table)
    with pytest.raises(ValueError, match=error):
        quant.make_quant_context(CONFIG, _weights(CONFIG))


def test_missing_checkpoint_projection_is_refused():
    weights = _weights(CONFIG)
    del weights["layers.5.attention.dense.weight"]
    with pytest.raises(ValueError, match="no layers.5.attention.dense.weight"):
        quant.make_quant_context(CONFIG, weights)


@pytest.mark.parametrize(
    "changes", [{"quantization": "nvfp4"}, {"quantization": "fp8", "precision": "fp32"}]
)
def test_build_refuses_other_quantizations(tmp_path, changes):
    request = BuildRequest(
        tmp_path, tmp_path / "model.bundle", "gpt_neox_japanese", "text_to_token_features", "fp16"
    )
    with pytest.raises(NotImplementedError, match="fp8"):
        build(replace(request, **changes), None)


def test_calibration_names_windows_and_skipped_layers():
    assert calibration.projection_name("gpt_neox_japanese.layers.3.attention.query_key_value") == (
        "layers.3.attention.query_key_value"
    )
    assert calibration.projection_name("gpt_neox_japanese.layers.31.mlp.dense_4h_to_h") == (
        "layers.31.mlp.dense_4h_to_h"
    )
    for name in (
        "embed_out",
        "gpt_neox_japanese.layers.3.attention",
        "gpt_neox_japanese.layers.3.mlp.dense_4h_to_h.x",
        "layers.3.mlp.dense_4h_to_h",
    ):
        assert calibration.projection_name(name) is None
    articles = [[1, 2], list(range(10)), list(range(20, 25)), list(range(30, 40))]
    assert calibration.windows(iter(articles), 2, 5) == [[0, 1, 2, 3, 4], [20, 21, 22, 23, 24]]
    with pytest.raises(ValueError, match="articles"):
        calibration.windows(iter(articles), 4, 5)
    marked = calibration.mark_unquantized_layers(
        {"layers.2.attention.dense": 1.0, "layers.3.attention.dense": 2.0}
    )
    assert marked == {"layers.2.attention.dense": None, "layers.3.attention.dense": 2.0}


def test_scale_file_is_sorted_json():
    path = Path(quant.__file__).parent / quant.ACTIVATION_SCALES_FILENAME
    text = path.read_text(encoding="utf-8")
    table = json.loads(text)
    assert text == json.dumps(dict(sorted(table.items())), indent=2) + "\n"
    for entries in table.values():
        assert list(entries) == sorted(entries)


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_projection_matches_the_quantized_math():
    import tensorrt as trt
    import torch

    assert torch.cuda.is_available(), "the FP8 projection test requires a CUDA GPU"
    rng = np.random.default_rng(1)
    activation = torch.tensor(rng.normal(0, 1, (1, 16, 64)), dtype=torch.float16, device="cuda")
    weight = rng.normal(0, 0.05, (32, 64)).astype(np.float16).astype(np.float32)
    input_scale = 4.0 / 448.0
    context = quant.NeoxJapaneseQuantContext({"p": input_scale})

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    source = network.add_input("x", trt.float16, tuple(activation.shape))
    product = context.matmul(network, source, "p", weight)
    output = network.add_cast(product, trt.float32).get_output(0)
    output.name = "y"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    execution = engine.create_execution_context()
    result = torch.empty((1, 16, 32), dtype=torch.float32, device="cuda")
    execution.set_tensor_address("x", activation.data_ptr())
    execution.set_tensor_address("y", result.data_ptr())
    assert execution.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()

    packed, weight_scale = quant.quantize_fp8_weight(weight)
    dequantized = torch.from_numpy(packed).view(torch.float8_e4m3fn).float().cuda() * weight_scale
    scale = float(np.float16(input_scale))
    quantized = (activation.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    expected = (quantized * scale) @ dequantized.T
    torch.testing.assert_close(result, expected, atol=2e-2, rtol=1e-2)
    exact = activation.float() @ torch.from_numpy(weight).cuda().T
    assert (result - exact).abs().max() > 0  # the projection really ran in FP8
