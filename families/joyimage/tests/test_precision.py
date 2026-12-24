# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest


pytestmark = [pytest.mark.trt, pytest.mark.gpu]


def test_null_denoiser_output_channels_use_input_channels(tmp_path):
    import json

    from families.joyimage.dit import load_config

    config = {
        "_class_name": "JoyImageEditTransformer3DModel",
        "patch_size": [1, 2, 2],
        "rope_type": "rope",
        "in_channels": 16,
        "out_channels": None,
        "hidden_size": 8,
        "num_attention_heads": 1,
        "rope_dim_list": [2, 2, 4],
        "text_dim": 8,
        "mlp_width_ratio": 2.0,
        "num_layers": 1,
        "theta": 1000,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert load_config(tmp_path).channels == 16


def test_fp32_vision_graph_preserves_position_table(monkeypatch):
    from families.joyimage import trt_ops as ops, vision

    config = vision.VisionConfig(1, 1, 2, 4, 4, 8, 1, 0, 4, ())
    value = 1.00390625
    weights = {
        "model.visual.patch_embed.proj.weight": np.zeros((4, 3, 2, 1, 1), dtype=np.float32),
        "model.visual.patch_embed.proj.bias": np.zeros(4, dtype=np.float32),
        "model.visual.pos_embed.weight": np.full((4, 4), value, dtype=np.float32),
    }
    monkeypatch.setattr(vision, "read_safetensors", lambda *_: weights)
    monkeypatch.setattr(vision, "_merger", lambda _, x, *args, **kwargs: x)
    interpolate = vision._interpolate

    def verify_position(table, *args):
        result = interpolate(table, *args)
        assert result.dtype == np.float32
        np.testing.assert_array_equal(result, np.full((4, 4), value, dtype=np.float32))
        return result

    monkeypatch.setattr(vision, "_interpolate", verify_position)
    graph = ops.create_graph(
        verbose=False, workspace_bytes=64 << 20, optimization_level=3, compute=ops.FP32
    )
    image = graph.network.add_input("image", ops.FP32, (1, 3, 2, 2))
    vision.build_layers(graph, image, None, config)


def test_qwen_text_config_rejects_epsilon_below_fp32_normal_range(tmp_path):
    import json

    from families.joyimage.text import load_config

    text = {
        "hidden_act": "silu",
        "rope_scaling": {
            "rope_type": "default",
            "mrope_interleaved": True,
            "mrope_section": [2, 2, 2],
        },
        "vocab_size": 32,
        "hidden_size": 12,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 12,
        "intermediate_size": 16,
        "rope_theta": 1000,
        "rms_norm_eps": 1e-50,
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen3_vl", "text_config": text})
    )
    with pytest.raises(ValueError, match="rms_norm_eps"):
        load_config(tmp_path)


def test_wan_config_rejects_overflowing_reciprocal_latent_std(tmp_path):
    import json

    from families.joyimage.vae import load_config

    config = {
        "_class_name": "AutoencoderKLWan",
        "in_channels": 3,
        "out_channels": 3,
        "z_dim": 1,
        "latents_mean": [0.0],
        "latents_std": [1e-40],
        "dim_mult": [1],
        "scale_factor_spatial": 1,
        "base_dim": 4,
        "num_res_blocks": 1,
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="latent statistics"):
        load_config(tmp_path)


def _run(graph_fn, values, workspace_bytes=64 << 20):
    import tensorrt as trt
    import torch

    from families.joyimage import trt_ops as ops

    graph = ops.create_graph(verbose=False, workspace_bytes=workspace_bytes, optimization_level=3)
    tensor = graph.network.add_input("x", ops.FP32, values.shape)
    tensor = ops.cast(graph, tensor, ops.BF16)
    result = ops.cast(graph, graph_fn(ops, graph, tensor), ops.FP32)
    result.name = "y"
    graph.network.mark_output(result)
    plan = ops.serialize(graph, "precision regression")
    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    x = torch.from_numpy(values).cuda()
    y = torch.empty(tuple(engine.get_tensor_shape("y")), dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("x", x.data_ptr())
    assert context.set_tensor_address("y", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return y.cpu().numpy()


def test_linear_retains_small_bias_residual():
    def graph_fn(ops, graph, x):
        weight = np.ones((1, 2), dtype=np.float32)
        return ops.linear(graph, x, weight, np.array([-256.0], dtype=np.float32))

    # Narrowing the GEMM output before its bias converts 257 to 256 and returns 0.
    actual = _run(graph_fn, np.array([[256.0, 1.0]], dtype=np.float32))
    np.testing.assert_array_equal(actual, [[1.0]])


def test_convolution_retains_small_bias_residual():
    def graph_fn(ops, graph, x):
        weight = np.ones((1, 2, 1, 1), dtype=np.float32)
        return ops.conv2d(graph, x, weight, np.array([-256.0], dtype=np.float32))

    actual = _run(graph_fn, np.array([[[[256.0]], [[1.0]]]], dtype=np.float32))
    np.testing.assert_array_equal(actual, [[[[1.0]]]])


def test_activations_round_only_after_the_function():
    import torch
    from torch.nn import functional as fn

    x = np.array([[-3, -2.5, -2, -1.5, -0.24, 0.8, 1.75, 4]], dtype=np.float32)
    bf16 = torch.from_numpy(x).bfloat16()
    for op, reference in (
        ("gelu_tanh", fn.gelu(bf16, approximate="tanh")),
        ("silu", fn.silu(bf16)),
    ):
        actual = _run(lambda ops, graph, t: getattr(ops, op)(graph, t), x)
        np.testing.assert_array_equal(actual, reference.float().numpy())


def test_rms_norm_bounds_the_square_before_reduction():
    actual = _run(
        lambda ops, graph, x: ops.rms_norm(graph, x, np.ones(2, dtype=np.float32), 1e-6),
        np.array([[1e20, -1e20], [0, 0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(actual, [[1, -1], [0, 0]])


def test_layer_norm_bounds_the_variance_before_reduction():
    actual = _run(
        lambda ops, graph, x: ops.layer_norm(graph, x, 1e-6),
        np.array([[1e20, -1e20], [0, 0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(actual, [[1, -1], [0, 0]])


def test_wan_channel_norm_bounds_large_bf16_values():
    from families.joyimage.vae import _norm

    actual = _run(
        lambda _, graph, x: _norm(graph, x, {"norm.gamma": np.ones(2, dtype=np.float32)}, "norm"),
        np.array([[[[1e20]], [[-1e20]]]], dtype=np.float32),
    )
    np.testing.assert_array_equal(actual, [[[[1]], [[-1]]]])


def test_wan_attention_keeps_both_matmuls_and_softmax_wide():
    import tensorrt as trt

    from families.joyimage.vae import spatial_attention

    def graph_fn(ops, graph, value):
        zero = ops.cast(
            graph, ops.constant(graph, np.zeros((1, 1, 1, 384), dtype=np.float32)), ops.BF16
        )
        key = ops.mul_scalar(graph, value, 0.0)
        result = spatial_attention(graph, zero, key, value)
        reducers = [
            graph.network.get_layer(i)
            for i in range(graph.network.num_layers)
            if graph.network.get_layer(i).type
            in (trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.SOFTMAX)
        ]
        assert len(reducers) == 3
        assert all(layer.get_output(0).dtype == ops.FP32 for layer in reducers)
        return result

    values = np.ones((1, 1, 16384, 384), dtype=np.float32)
    values[:, :, :8192, :] *= -1
    values[:, :, 8191, :] = 63
    # 16384 FP32 keys: the attention needs about 96 MiB of workspace on some builders.
    actual = _run(graph_fn, values, workspace_bytes=256 << 20)
    np.testing.assert_array_equal(actual, np.full((1, 1, 1, 384), 64 / 16384))


def test_denoiser_mask_drops_padded_text_keys():
    import tensorrt as trt

    from families.joyimage.dit import _text_mask

    def graph_fn(ops, graph, value):
        # Four image keys and two text keys, of which only the first is a real token.
        mask = _text_mask(graph, ops.constant(graph, np.array([1], dtype=np.int32)), 4, 2)
        assert mask.dtype == trt.bool
        query = ops.mul_scalar(graph, ops.slice_axis(graph, value, 2, 0, 1), 0.0)
        return ops.attention(graph, query, ops.mul_scalar(graph, value, 0.0), value, mask=mask)

    values = np.ones((1, 1, 6, 8), dtype=np.float32)
    values[:, :, 5] = 1000
    np.testing.assert_array_equal(_run(graph_fn, values), np.ones((1, 1, 1, 8)))


def test_attention_rejects_additive_masks():
    from families.joyimage import trt_ops as ops

    graph = ops.create_graph(verbose=False, workspace_bytes=64 << 20, optimization_level=3)
    tensor = graph.network.add_input("x", ops.BF16, (1, 1, 2, 8))
    mask = ops.constant(graph, np.zeros((1, 1, 1, 2), dtype=np.float32))
    with pytest.raises(TypeError, match="boolean"):
        ops.attention(graph, tensor, tensor, tensor, mask=mask)
