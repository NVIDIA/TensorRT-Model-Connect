# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP8 self-quantization of the GLM-Image DiT denoiser."""

from __future__ import annotations

import json
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from families.glm_image import calibrate_fp8_scales, quantization
from families.glm_image.model import build

NUM_LAYERS = 30
INNER_DIM = 4096


def test_every_projection_of_the_checkpoint_config_has_a_scale():
    scales = quantization.recipe(NUM_LAYERS, INNER_DIM)
    names = quantization.projection_names(NUM_LAYERS)
    assert len(names) == len(set(names)) == NUM_LAYERS * len(quantization.BLOCK_PROJECTIONS)
    assert sorted(scales) == sorted(names)
    assert all(np.isfinite(value) and value > 0 for value in scales.values())
    assert all(quantization.bf16_scale(value) == value for value in scales.values())
    assert quantization.scale_key(NUM_LAYERS, INNER_DIM) == "glm_image-h4096-l30"


def test_unquantized_projections_are_not_in_the_recipe():
    names = set(quantization.projection_names(NUM_LAYERS))
    for kept in (
        "image_projector.proj",
        "glyph_projector.net.0.proj",
        "prior_projector.net.0.proj",
        "time_condition_embed.timestep_embedder.linear_1",
        "norm_out.linear",
        "proj_out",
        "transformer_blocks.0.norm1.linear",
        "transformer_blocks.0.attn1.to_out.0",
    ):
        assert kept not in names


def test_unknown_model_config_asks_for_calibration():
    with pytest.raises(NotImplementedError, match="calibrate_fp8_scales.py"):
        quantization.recipe(NUM_LAYERS + 1, INNER_DIM)


def test_missing_or_invalid_scale_is_refused(tmp_path):
    names = quantization.projection_names(NUM_LAYERS)
    key = quantization.scale_key(NUM_LAYERS, INNER_DIM)
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({key: dict.fromkeys(names[1:], 0.01)}))
    with pytest.raises(ValueError, match="missing for 1 projections"):
        quantization.recipe(NUM_LAYERS, INNER_DIM, path)
    for bad in (0.0, -0.5, float("nan")):
        path.write_text(json.dumps({key: {**dict.fromkeys(names, 0.01), names[0]: bad}}))
        with pytest.raises(ValueError, match="finite and positive"):
            quantization.recipe(NUM_LAYERS, INNER_DIM, path)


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


def _request(**overrides):
    fields = dict(
        task="text_to_image",
        backend="trt",
        precision="bf16",
        dynamic_kv_cache=False,
        video_num_frames=None,
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization="fp8",
        fp32_layers=None,
        mtp_seq_len=None,
        max_prefill_tokens=None,
        model_dir="/nonexistent",
        verbose=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize("fmt", ["int8", "nvfp4", "int4_awq"])
def test_build_refuses_other_quantization_formats(fmt):
    with pytest.raises(NotImplementedError, match="fp8 or none"):
        build(_request(quantization=fmt), writer=None)


def test_fp8_needs_a_bf16_build():
    with pytest.raises(ValueError, match="precision=bf16"):
        build(_request(precision="fp32"), writer=None)


def test_calibration_tool_records_input_maxima_per_projection():
    import torch

    layers = torch.nn.ModuleDict({"first": torch.nn.Linear(4, 4), "second": torch.nn.Linear(4, 4)})
    maxima, handles = calibrate_fp8_scales.record_maxima(layers, ["first", "second"])
    layers["first"](torch.tensor([[1.0, -3.0, 2.0, 0.5]]))
    layers["first"](torch.tensor([[0.5, 1.0, -2.5, 0.0]]))
    for handle in handles:
        handle.remove()
    assert maxima == {"first": 3.0, "second": 0.0}
    with pytest.raises(KeyError):
        calibrate_fp8_scales.record_maxima(layers, ["third"])


@pytest.mark.gpu
@pytest.mark.trt
def test_fp8_projection_runs_as_quantized_matmul_with_bias():
    import tensorrt as trt
    import torch

    from families.glm_image import trt_ops

    rng = np.random.default_rng(7)
    weight = rng.standard_normal((32, 64)).astype(ml_dtypes.bfloat16).astype(np.float32)
    bias = rng.standard_normal(32).astype(ml_dtypes.bfloat16).astype(np.float32)
    features = rng.standard_normal((1, 16, 64)).astype(np.float32)
    input_scale = quantization.bf16_scale(np.abs(features).max() / 448)

    graph = trt_ops.create_graph(verbose=False, compute=trt_ops.BF16)
    inputs = graph.network.add_input("features", trt.bfloat16, (1, 16, 64))
    result_t = trt_ops.cast(
        graph, trt_ops.fp8_linear(graph, inputs, weight, bias, input_scale), trt_ops.FP32
    )
    result_t.name = "result"
    graph.network.mark_output(result_t)
    plan = trt_ops.serialize(graph, "fp8 test")
    engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(plan)
    context = engine.create_execution_context()
    x = torch.from_numpy(features).to(device="cuda", dtype=torch.bfloat16)
    result = torch.empty((1, 16, 32), device="cuda", dtype=torch.float32)
    assert context.set_tensor_address("features", x.data_ptr())
    assert context.set_tensor_address("result", result.data_ptr())
    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    stream.synchronize()

    quantized, weight_scale = quantization.quantize_fp8_weight(weight)
    # The BF16 Quantize multiplies by the BF16 reciprocal of its scale and rounds to BF16 first.
    reciprocal = np.float32(1 / input_scale).astype(ml_dtypes.bfloat16).astype(np.float32)
    activation = (
        (x.float().cpu().numpy() * reciprocal).astype(ml_dtypes.bfloat16).astype(np.float32)
    )
    activation = (
        np.clip(activation, -448, 448).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
        * input_scale
    )
    expected = activation @ (quantized.astype(np.float32) * weight_scale).T + bias
    exact = x.float().cpu().numpy() @ weight.T + bias
    np.testing.assert_allclose(result.cpu().numpy(), expected, atol=0.1, rtol=0.01)
    # FP8 differs from the BF16 projection, but stays close to it.
    assert 0 < np.abs(result.cpu().numpy() - exact).max() < 0.1 * np.abs(exact).max()
