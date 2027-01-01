# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ml_dtypes
import numpy as np
import pytest

from families.anyflow.quantization import (
    FP8_E4M3_MAX,
    MIN_WEIGHT_SCALE,
    normalize,
    quantize_weight,
    text_encoder_projections,
)


def test_weight_scale_and_round_trip() -> None:
    weight = np.random.default_rng(0).standard_normal((64, 48)).astype(np.float32)
    weight[3, 5] = -7.0
    values, scale = quantize_weight(weight)
    assert values.dtype == ml_dtypes.float8_e4m3fn and values.shape == weight.shape
    assert scale == pytest.approx(7.0 / FP8_E4M3_MAX)
    assert float(values[3, 5]) == -FP8_E4M3_MAX
    restored = values.astype(np.float32) * scale
    # e4m3 keeps 3 mantissa bits: the rounding error is at most 1/16 of the value,
    # or half the smallest subnormal step near zero.
    limit = np.maximum(np.abs(weight) / 16, scale * 2.0**-10)
    assert np.all(np.abs(restored - weight) <= limit)


def test_bfloat16_weights_quantize_like_float32() -> None:
    weight = np.linspace(-2.0, 3.0, 96, dtype=np.float32).reshape(8, 12)
    values, scale = quantize_weight(weight.astype(ml_dtypes.bfloat16))
    expected, expected_scale = quantize_weight(weight.astype(ml_dtypes.bfloat16).astype(np.float32))
    assert scale == expected_scale
    np.testing.assert_array_equal(values.view(np.uint8), expected.view(np.uint8))


def test_zero_weight_keeps_a_finite_scale() -> None:
    values, scale = quantize_weight(np.zeros((4, 8), dtype=np.float32))
    assert scale == MIN_WEIGHT_SCALE
    assert not values.astype(np.float32).any()


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_weight_is_rejected(bad) -> None:
    weight = np.ones((2, 2), dtype=np.float32)
    weight[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        quantize_weight(weight)


def test_weight_shape_is_checked() -> None:
    with pytest.raises(ValueError, match=r"\[out, in\]"):
        quantize_weight(np.ones(8, dtype=np.float32))


def test_recipe_covers_every_text_encoder_linear() -> None:
    names = text_encoder_projections()
    assert len(names) == len(set(names)) == 24 * 7
    assert "layers.0.attention.q.weight" in names
    assert "layers.23.ffn.fc2.weight" in names


@pytest.mark.parametrize("value,expected", [(None, "none"), ("none", "none"), ("fp8", "fp8")])
def test_supported_quantization(value, expected) -> None:
    assert normalize(value) == expected


@pytest.mark.parametrize("value", ["nvfp4", "int8", "int4_awq", "FP8"])
def test_other_quantization_is_refused(value) -> None:
    with pytest.raises(ValueError, match="'none' or 'fp8'"):
        normalize(value)


def test_build_refuses_nvfp4_before_reading_weights(tmp_path) -> None:
    from types import SimpleNamespace

    from families.anyflow.model import build

    request = SimpleNamespace(
        task="text_to_video",
        backend="trt",
        precision="bf16",
        max_batch_size=1,
        tensor_parallel_size=1,
        context_parallel_size=1,
        quantization="nvfp4",
        fp32_layers=None,
        dynamic_kv_cache=False,
        mtp_seq_len=None,
        graph_transform=None,
        max_sequence_length=None,
        image_height=None,
        image_width=None,
        video_num_frames=None,
        model_dir=tmp_path,
        verbose=False,
    )
    with pytest.raises(ValueError, match="'none' or 'fp8'"):
        build(request, writer=None)


@pytest.mark.gpu
def test_fp8_text_encoder_linear_runs_an_fp8_weight():
    import tensorrt as trt
    import torch

    from families.anyflow.text_encoder_builder import _linear_bf16

    rng = np.random.default_rng(1)
    weight = (rng.standard_normal((64, 32)) * 0.05).astype(ml_dtypes.bfloat16)
    x = torch.from_numpy(rng.standard_normal((16, 32)).astype(np.float32)).to(torch.bfloat16)
    logger = trt.Logger(trt.Logger.ERROR)
    results = {}
    for fp8 in (False, True):
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        refs = []
        source = network.add_input("input", trt.bfloat16, (16, 32))
        output = _linear_bf16(network, source, weight, refs, trt, fp8=fp8)
        output.name = "output"
        network.mark_output(output)
        layer_types = {network.get_layer(i).type for i in range(network.num_layers)}
        assert (trt.LayerType.DEQUANTIZE in layer_types) == fp8
        plan = builder.build_serialized_network(network, builder.create_builder_config())
        assert plan is not None
        engine = trt.Runtime(logger).deserialize_cuda_engine(plan)
        context = engine.create_execution_context()
        inputs = x.cuda()
        result = torch.empty((16, 64), dtype=torch.bfloat16, device="cuda")
        context.set_tensor_address("input", inputs.data_ptr())
        context.set_tensor_address("output", result.data_ptr())
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        results[fp8] = result.float().cpu()
    values, scale = quantize_weight(weight)
    expected = x.float() @ torch.from_numpy(values.astype(np.float32) * scale).T
    torch.testing.assert_close(results[True], expected, rtol=2e-2, atol=2e-2)
    assert not torch.equal(results[True], results[False])
