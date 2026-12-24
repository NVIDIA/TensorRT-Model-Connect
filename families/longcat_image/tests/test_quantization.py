# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 and NVFP4 self-quantization of the LongCat denoiser."""

import json
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.longcat_image import calibrate_fp8_scales, quantization
from families.longcat_image.model import build


CONFIG = {
    "attention_head_dim": 128,
    "num_attention_heads": 24,
    "num_layers": 10,
    "num_single_layers": 20,
}


def test_every_projection_of_the_checkpoint_config_has_a_scale():
    scales = quantization.recipe(CONFIG)
    names = quantization.projection_names(10, 20)
    assert len(names) == len(set(names)) == 10 * 10 + 20 * 5
    assert sorted(scales) == sorted(names)
    assert all(np.isfinite(value) and value > 0 for value in scales.values())
    assert all(quantization.bf16_scale(value) == value for value in scales.values())
    assert quantization.scale_key(CONFIG) == "longcat_image-h3072-d10-s20"


def test_unquantized_projections_are_not_in_the_recipe():
    names = set(quantization.projection_names(10, 20))
    for kept in (
        "x_embedder",
        "context_embedder",
        "proj_out",
        "norm_out.linear",
        "transformer_blocks.0.norm1.linear",
        "transformer_blocks.0.attn.to_out.0",
        "transformer_blocks.0.attn.to_add_out",
        "single_transformer_blocks.0.norm.linear",
        "time_embed.timestep_embedder.linear_1",
    ):
        assert kept not in names


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantization.recipe({**CONFIG, "num_layers": 11})


def test_missing_or_invalid_scale_is_refused(tmp_path):
    names = quantization.projection_names(10, 20)
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({quantization.scale_key(CONFIG): dict.fromkeys(names[1:], 0.01)}))
    with pytest.raises(ValueError, match="missing for 1 projections"):
        quantization.recipe(CONFIG, path)
    path.write_text(
        json.dumps({quantization.scale_key(CONFIG): {**dict.fromkeys(names, 0.01), names[0]: 0.0}})
    )
    with pytest.raises(ValueError, match="finite and positive"):
        quantization.recipe(CONFIG, path)


def test_weight_quantization_scale_and_round_trip():
    rng = np.random.default_rng(3)
    weight = rng.standard_normal((32, 48)).astype(ml_dtypes.bfloat16).astype(np.float32)
    quantized, scale = quantization.quantize_fp8_weight(weight)
    assert quantized.dtype == ml_dtypes.float8_e4m3fn
    assert scale == quantization.bf16_scale(np.abs(weight).max() / 448)
    restored = quantized.astype(np.float32) * scale
    # e4m3 keeps three mantissa bits: relative error at most 2^-4 above the subnormal range.
    assert np.all(
        np.abs(restored - weight) <= np.maximum(np.abs(weight) / 16, scale * 2.0**-9) + 1e-7
    )
    with pytest.raises(ValueError, match="no finite positive amax"):
        quantization.quantize_fp8_weight(np.zeros((4, 4), dtype=np.float32))


def test_nvfp4_runs_only_the_single_block_mlp_inputs():
    names = quantization.nvfp4_names(quantization.recipe(CONFIG))
    assert names == {f"single_transformer_blocks.{block}.proj_mlp" for block in range(20)}


def test_nvfp4_weight_layout_and_global_scale():
    rng = np.random.default_rng(5)
    weight = rng.standard_normal((8, 64)).astype(np.float32)
    packed, block_scale, weight_scale_2 = quantization.quantize_nvfp4_weight(weight)
    assert packed.shape == (8, 32) and packed.dtype == np.uint8
    assert block_scale.shape == (8, 4) and block_scale.dtype == np.uint8
    assert weight_scale_2 == pytest.approx(np.abs(weight).max() / (6 * 448), rel=1e-6)
    with pytest.raises(ValueError, match="divisible by 16"):
        quantization.quantize_nvfp4_weight(np.ones((4, 24), dtype=np.float32))
    with pytest.raises(ValueError, match="no finite positive amax"):
        quantization.quantize_nvfp4_weight(np.zeros((4, 16), dtype=np.float32))


def test_nvfp4_is_exact_on_the_grid_and_packs_the_first_value_low():
    grid = np.array(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6, 6], dtype=np.float32
    )
    packed, block_scale, weight_scale_2 = quantization.quantize_nvfp4_weight(grid[None])
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    codes = np.stack([packed[0] & 15, packed[0] >> 4], axis=-1).reshape(-1)
    decoded = np.where(codes & 8, -1, 1) * values[codes & 7]
    scale = block_scale.view(ml_dtypes.float8_e4m3fn).astype(np.float32)[0, 0] * weight_scale_2
    np.testing.assert_allclose(decoded * scale, grid, rtol=1e-6)
    assert packed[0, 0] == (1 << 4) | 0


def test_build_refuses_other_quantization_formats():
    request = SimpleNamespace(
        task="images_text_to_image_edit",
        precision="bf16",
        backend="trt",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        dynamic_kv_cache=False,
        quantization="int8",
        fp32_layers=None,
    )
    with pytest.raises(ValueError, match="fp8, nvfp4 or none"):
        build(request, writer=None)


def test_calibration_tool_records_input_maxima_per_projection():
    import torch
    from PIL import Image

    image = calibrate_fp8_scales.square(Image.new("RGB", (300, 200)), size=64)
    assert image.size == (64, 64)

    layers = torch.nn.ModuleDict({"first": torch.nn.Linear(4, 4), "second": torch.nn.Linear(4, 4)})
    maxima, handles = calibrate_fp8_scales.record_maxima(layers, ["first", "second"])
    layers["first"](torch.tensor([[1.0, -3.0, 2.0, 0.5]]))
    layers["first"](torch.tensor([[0.5, 1.0, -2.5, 0.0]]))
    for handle in handles:
        handle.remove()
    assert maxima == {"first": 3.0, "second": 0.0}
    with pytest.raises(KeyError):
        calibrate_fp8_scales.record_maxima(layers, ["third"])


@pytest.mark.trt
def test_fp8_projection_runs_as_quantized_matmul_with_bias():
    import tensorrt as trt
    import torch

    from families.longcat_image.graph import Graph

    rng = np.random.default_rng(7)
    weight = rng.standard_normal((32, 64)).astype(ml_dtypes.bfloat16)
    bias = rng.standard_normal(32).astype(ml_dtypes.bfloat16)
    weights = {("projection.weight", (32, 64)): weight, ("projection.bias", (32,)): bias}
    features = rng.standard_normal((1, 16, 64)).astype(np.float32)
    input_scale = quantization.bf16_scale(np.abs(features).max() / 448)

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, weights, {"projection": input_scale})
    inputs = graph.input("features", (1, 16, 64), trt.bfloat16)
    graph.output(graph.linear(inputs, "projection", 32), "result")
    assert graph.fp8_used == {"projection"}
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    assert plan is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = torch.from_numpy(features).to(device="cuda", dtype=torch.bfloat16)
    result = torch.empty((1, 16, 32), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("features", x.data_ptr())
    assert context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    quantized, weight_scale = quantization.quantize_fp8_weight(weight.astype(np.float32))
    # The BF16 Quantize multiplies by the BF16 reciprocal of its scale and rounds to BF16 first.
    reciprocal = np.float32(1 / input_scale).astype(ml_dtypes.bfloat16).astype(np.float32)
    activation = (
        (x.float().cpu().numpy() * reciprocal).astype(ml_dtypes.bfloat16).astype(np.float32)
    )
    activation = (
        np.clip(activation, -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
        * input_scale
    )
    expected = activation @ (quantized.astype(np.float32) * weight_scale).T + bias.astype(
        np.float32
    )
    exact = x.float().cpu().numpy() @ weight.astype(np.float32).T + bias.astype(np.float32)
    np.testing.assert_allclose(result.cpu().numpy(), expected, atol=0.1, rtol=0.01)
    # FP8 differs from the BF16 projection, but stays close to it.
    assert 0 < np.abs(result.cpu().numpy() - exact).max() < 0.1 * np.abs(exact).max()
