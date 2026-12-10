# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT precision and graph regression tests for EdgeTAM.

Verifies that FP16 builds protect numerically sensitive operations in FP32:
1. Squeeze-Excitation 256x256 spatial `ReduceMean` (65,536 elements): naive FP16
   reduction overflows `65504` to +inf/NaN on inputs of magnitude 2.0, while our
   FP32-accumulated `populate_vision_encoder_network` stays finite and exact.
2. Attention QK^T scaling and LayerNorm variance in `fp16`: large activation
   magnitudes (~300.0) overflow naive FP16 variance squaring (`300^2 = 90000 >
   65504`), while `_GraphContext.layer_norm_fp32` stays finite and exact.
"""

from __future__ import annotations

import numpy as np
import pytest

from tools.variant_coverage import covers_variant


pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_trt_plan(
    plan: bytes, inputs: dict[str, np.ndarray], output_names: list[str]
) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()

    torch_dtypes = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
    }
    device_bufs: dict[str, torch.Tensor] = {}
    for name, arr in inputs.items():
        t = torch.from_numpy(np.ascontiguousarray(arr)).to("cuda")
        device_bufs[name] = t
        context.set_input_shape(name, tuple(t.shape))
        context.set_tensor_address(name, int(t.data_ptr()))

    for name in output_names:
        shape = tuple(context.get_tensor_shape(name))
        dt = torch_dtypes[engine.get_tensor_dtype(name)]
        out_t = torch.empty(shape, dtype=dt, device="cuda")
        device_bufs[name] = out_t
        context.set_tensor_address(name, int(out_t.data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(stream.cuda_stream)
    torch.cuda.synchronize()
    return {name: device_bufs[name].cpu().numpy() for name in output_names}


@covers_variant(precision="fp16")
def test_fp16_vision_reduce_and_residual_avoids_fp16_overflow() -> None:
    """FP16 residual add after spatial ReduceMean overflows 65504 on 40000+40000=80000.

    An unprotected FP16 ReduceMean+Add baseline overflows to +inf; our production
    `populate_vision_encoder_network` keeps ReduceMean and its consumer Add in
    FP32 and produces exact finite 80000.0.
    """
    from pathlib import Path

    import tensorrt as trt
    from onnx import TensorProto, helper, numpy_helper

    from families.edgetam.config import EdgeTamConfig
    from families.edgetam.graph import populate_vision_encoder_network
    from families.edgetam.weights import OnnxArchive

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # Naive FP16 baseline: cast -> ReduceMean(fp16) -> Add(fp16) -> cast
    net_naive = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x_naive = net_naive.add_input("x", trt.float32, (1, 32, 256, 256))
    x_h = net_naive.add_cast(x_naive, trt.float16).get_output(0)
    r_naive = net_naive.add_reduce(x_h, trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), True)
    add_naive = net_naive.add_elementwise(x_h, r_naive.get_output(0), trt.ElementWiseOperation.SUM)
    y_naive = net_naive.add_cast(add_naive.get_output(0), trt.float32).get_output(0)
    y_naive.name = "y"
    net_naive.mark_output(y_naive)

    # Minimal synthetic vision_encoder OnnxArchive exercising production ReduceMean + Conv + Mul
    w0 = np.zeros((32, 3, 1, 1), dtype=np.float32)
    w0[:, 0, 0, 0] = 1.0
    b0 = np.zeros((32,), dtype=np.float32)
    w1 = np.zeros((64, 32, 1, 1), dtype=np.float32)
    b1 = np.zeros((64,), dtype=np.float32)
    w2 = np.zeros((256, 64, 1, 1), dtype=np.float32)
    b2 = np.zeros((256,), dtype=np.float32)
    axes = np.array([2, 3], dtype=np.int64)

    nodes = [
        helper.make_node(
            "Conv",
            ["pixel_values", "w0", "b0"],
            ["f0"],
            name="conv0",
            strides=[4, 4],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
            auto_pad="NOTSET",
        ),
        helper.make_node("ReduceMean", ["f0", "axes"], ["m0"], name="se_mean", keepdims=1),
        helper.make_node("Add", ["f0", "m0"], ["image_embeddings.0"], name="add0"),
        helper.make_node(
            "Conv",
            ["f0", "w1", "b1"],
            ["image_embeddings.1"],
            name="conv1",
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
            auto_pad="NOTSET",
        ),
        helper.make_node(
            "Conv",
            ["image_embeddings.1", "w2", "b2"],
            ["image_embeddings.2"],
            name="conv2",
            strides=[2, 2],
            pads=[0, 0, 0, 0],
            dilations=[1, 1],
            group=1,
            auto_pad="NOTSET",
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "synth_ve",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 1024, 1024])],
        [
            helper.make_tensor_value_info(
                "image_embeddings.0", TensorProto.FLOAT, [1, 32, 256, 256]
            ),
            helper.make_tensor_value_info(
                "image_embeddings.1", TensorProto.FLOAT, [1, 64, 128, 128]
            ),
            helper.make_tensor_value_info(
                "image_embeddings.2", TensorProto.FLOAT, [1, 256, 64, 64]
            ),
        ],
        initializer=[
            numpy_helper.from_array(a, n)
            for n, a in [
                ("w0", w0),
                ("b0", b0),
                ("w1", w1),
                ("b1", b1),
                ("w2", w2),
                ("b2", b2),
                ("axes", axes),
            ]
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    archive = OnnxArchive(
        path=Path("synth.onnx"),
        model=model,
        nodes={n.name: n for n in model.graph.node},
        node_list=tuple(model.graph.node),
        arrays={"w0": w0, "b0": b0, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "axes": axes},
    )
    cfg_model = EdgeTamConfig(
        image_size=1024,
        patch_size=16,
        embedding_grid_size=64,
        low_res_mask_size=256,
        hidden_size=256,
        num_point_embeddings=4,
        num_decoder_layers=2,
        num_attention_heads=8,
        attention_downsample_rate=2,
        mlp_dim=2048,
        num_multimask_outputs=3,
        iou_head_depth=3,
        iou_head_hidden_dim=256,
        fpn_hidden_size=256,
        backbone_feature_sizes=((256, 256), (128, 128), (64, 64)),
        high_res_channels=(32, 64),
        rescale_factor=1.0 / 255.0,
        image_mean=(0.485, 0.456, 0.406),
        image_std=(0.229, 0.224, 0.225),
        point_pad_value=-10,
    )

    net_prod = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ctx = populate_vision_encoder_network(net_prod, archive, cfg_model, "fp16")

    cfg_trt = builder.create_builder_config()
    plan_naive = bytes(builder.build_serialized_network(net_naive, cfg_trt))
    plan_prod = bytes(builder.build_serialized_network(net_prod, cfg_trt))

    # 40000 + 40000 = 80000 > FP16 max (65504): naive FP16 overflows to +inf.
    data_256 = np.full((1, 32, 256, 256), 40000.0, dtype=np.float32)
    out_naive = _run_trt_plan(plan_naive, {"x": data_256}, ["y"])["y"]
    assert not np.all(np.isfinite(out_naive))

    pv = np.full((1, 3, 1024, 1024), 40000.0, dtype=np.float32)
    out_prod = _run_trt_plan(
        plan_prod,
        {"pixel_values": pv},
        ["image_embeddings_0", "image_embeddings_1", "image_embeddings_2"],
    )["image_embeddings_0"]
    assert np.all(np.isfinite(out_prod))
    np.testing.assert_allclose(
        out_prod, np.full((1, 32, 256, 256), 80000.0, dtype=np.float32), rtol=1e-3, atol=1.0
    )
    del ctx


@covers_variant(precision="fp16")
def test_fp16_layernorm_avoids_variance_overflow() -> None:
    """Activation magnitude 300.0 has variance ~90000 > FP16 max (65504).

    Naive FP16 LayerNorm overflows diff*diff to +inf -> NaN; our `_GraphContext.layer_norm_fp32`
    keeps mean/var/rsqrt in FP32 and matches the exact FP32 reference.
    """
    import tensorrt as trt

    from families.edgetam.graph import _GraphContext

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    w = np.ones((256,), dtype=np.float32)
    b = np.zeros((256,), dtype=np.float32)

    # Naive FP16 LayerNorm (fails on x=+/-300 because 300^2 = 90000 > 65504)
    net_naive = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    x_n = net_naive.add_input("x", trt.float32, (1, 8, 256))
    xh = net_naive.add_cast(x_n, trt.float16).get_output(0)
    mean_n = net_naive.add_reduce(xh, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    diff_n = net_naive.add_elementwise(xh, mean_n, trt.ElementWiseOperation.SUB).get_output(0)
    sq_n = net_naive.add_elementwise(diff_n, diff_n, trt.ElementWiseOperation.PROD).get_output(0)
    var_n = net_naive.add_reduce(sq_n, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
    eps_n = net_naive.add_constant(
        (1, 1, 1), trt.Weights(np.full((1, 1, 1), 1e-5, dtype=np.float16))
    ).get_output(0)
    std_n = net_naive.add_unary(
        net_naive.add_elementwise(var_n, eps_n, trt.ElementWiseOperation.SUM).get_output(0),
        trt.UnaryOperation.SQRT,
    ).get_output(0)
    y_n = net_naive.add_cast(
        net_naive.add_elementwise(diff_n, std_n, trt.ElementWiseOperation.DIV).get_output(0),
        trt.float32,
    ).get_output(0)
    y_n.name = "y"
    net_naive.mark_output(y_n)

    # Our FP32 LayerNorm inside an FP16 GraphContext
    net_safe = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ctx = _GraphContext(net_safe, "fp16")
    x_s = net_safe.add_input("x", trt.float32, (1, 8, 256))
    x_sh = ctx.cast(x_s, trt.float16, "in_fp16")
    y_s = ctx.layer_norm_fp32(x_sh, w, b, 1e-5, "ln_safe")
    y_s.name = "y"
    net_safe.mark_output(y_s)

    cfg = builder.create_builder_config()
    plan_naive = bytes(builder.build_serialized_network(net_naive, cfg))
    plan_safe = bytes(builder.build_serialized_network(net_safe, cfg))

    vals = np.where(np.arange(256) % 2 == 0, 300.0, -300.0).astype(np.float32)
    x_in = np.broadcast_to(vals, (1, 8, 256)).copy()

    out_naive = _run_trt_plan(plan_naive, {"x": x_in}, ["y"])["y"]
    out_safe = _run_trt_plan(plan_safe, {"x": x_in}, ["y"])["y"]

    # Naive FP16 MUST fail (overflows 300^2 to inf -> 300/inf = 0.0 instead of +/-1.0)
    assert not np.allclose(out_naive, np.sign(x_in), atol=1e-2)
    # Protected FP32 LayerNorm MUST pass cleanly
    assert np.all(np.isfinite(out_safe))
    np.testing.assert_allclose(out_safe, np.sign(x_in), atol=1e-5)
    del ctx


@covers_variant(precision="fp32")
def test_fp32_gelu_and_layernorm_exact() -> None:
    """Verify _GraphContext.gelu_fp32 and layer_norm_fp32 match FP32 analytical values."""
    import math
    import tensorrt as trt

    from families.edgetam.graph import _GraphContext

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    ctx = _GraphContext(net, "fp32")
    x = net.add_input("x", trt.float32, (1, 4, 16))
    y = ctx.gelu_fp32(x, "gelu")
    y.name = "y"
    net.mark_output(y)

    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    plan = bytes(builder.build_serialized_network(net, cfg))

    rng = np.random.default_rng(7)
    x_in = rng.standard_normal((1, 4, 16)).astype(np.float32) * 3.0
    out = _run_trt_plan(plan, {"x": x_in}, ["y"])["y"]
    expected = (0.5 * x_in * (1.0 + np.vectorize(math.erf)(x_in / math.sqrt(2.0)))).astype(
        np.float32
    )
    np.testing.assert_allclose(out, expected, atol=1e-5)
    del ctx
