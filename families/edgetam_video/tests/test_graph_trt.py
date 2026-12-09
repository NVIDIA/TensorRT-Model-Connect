# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU TensorRT graph parity and FP16 overflow-protection tests for edgetam_video."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from families.edgetam_video import config as config_module
from families.edgetam_video import graph as graph_module
from families.edgetam_video import weights as weights_module

pytestmark = [pytest.mark.gpu, pytest.mark.trt]


def _run_serialized_plan(plan: bytes, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import tensorrt as trt
    import torch

    assert torch.cuda.is_available(), "TensorRT execution requires CUDA"
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    assert engine is not None
    context = engine.create_execution_context()
    assert context is not None

    torch_dtype_map = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
    }
    device_buffers: dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        mode = engine.get_tensor_mode(name)
        if mode == trt.TensorIOMode.INPUT:
            arr = np.ascontiguousarray(inputs[name])
            context.set_input_shape(name, tuple(arr.shape))
            t = torch.from_numpy(arr).to(device="cuda")
            device_buffers[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))

    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = tuple(context.get_tensor_shape(name))
            dtype = torch_dtype_map[engine.get_tensor_dtype(name)]
            t = torch.empty(shape, dtype=dtype, device="cuda")
            device_buffers[name] = t
            context.set_tensor_address(name, int(t.data_ptr()))

    stream = torch.cuda.current_stream()
    assert context.execute_async_v3(int(stream.cuda_stream))
    stream.synchronize()
    return {
        name: buf.cpu().numpy()
        for name, buf in device_buffers.items()
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT
    }


def test_fp16_spatial_pool_and_layernorm_prevent_naive_fp16_overflow() -> None:
    """Prove naive FP16 spatial-sum/variance overflows while GraphCtx('fp16') stays finite and accurate."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)

    # Case 1: Spatial 256x256 reduction + LayerNorm on magnitude 320.0 (320^2 = 102,400 > 65,504 FP16 max).
    rng = np.random.default_rng(7)
    x_np = (320.0 + 10.0 * rng.standard_normal((1, 16, 64, 64))).astype(np.float32)
    ln_w = rng.uniform(0.8, 1.2, size=(16,)).astype(np.float32)
    ln_b = rng.uniform(-0.1, 0.1, size=(16,)).astype(np.float32)

    # Naive FP16 network: cast input to FP16, compute diff^2 and sum in FP16 -> overflows FP16 (65504).
    net_naive = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    inp_n = net_naive.add_input("x", trt.float32, (1, 16, 64, 64))
    x16 = net_naive.add_cast(inp_n, trt.float16).get_output(0)
    # Naive spatial sum over 64*64=4096 elements of ~320 -> 1,310,720 > 65,504 -> Inf in FP16!
    sum16 = net_naive.add_reduce(
        x16, trt.ReduceOperation.SUM, (1 << 2) | (1 << 3), keep_dims=True
    ).get_output(0)
    inv_hw = net_naive.add_constant(
        (1, 1, 1, 1), trt.Weights(np.array(1.0 / 4096.0, dtype=np.float16))
    ).get_output(0)
    mean16 = net_naive.add_elementwise(sum16, inv_hw, trt.ElementWiseOperation.PROD).get_output(0)
    sq16 = net_naive.add_elementwise(x16, x16, trt.ElementWiseOperation.PROD).get_output(0)
    comb16 = net_naive.add_elementwise(mean16, sq16, trt.ElementWiseOperation.SUM).get_output(0)
    out_n = net_naive.add_cast(comb16, trt.float32).get_output(0)
    out_n.name = "y"
    net_naive.mark_output(out_n)
    bcfg_n = builder.create_builder_config()
    bcfg_n.clear_flag(trt.BuilderFlag.TF32)
    plan_naive = bytes(builder.build_serialized_network(net_naive, bcfg_n))
    res_naive = _run_serialized_plan(plan_naive, {"x": x_np})["y"]
    assert not np.all(np.isfinite(res_naive)), "Naive FP16 baseline must overflow on 320.0 inputs"

    # Protected GraphCtx('fp16'): spatial AVG and LayerNorm run in FP32.
    net_safe = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g = graph_module.GraphCtx(net_safe, "fp16")
    inp_s = net_safe.add_input("x", trt.float32, (1, 16, 64, 64))
    x_comp = g.to_compute(inp_s)
    pooled_s = net_safe.add_reduce(
        g.to_fp32(x_comp), trt.ReduceOperation.AVG, (1 << 2) | (1 << 3), keep_dims=True
    ).get_output(0)
    normed_s = g.layer_norm(x_comp, ln_w, ln_b, axis=1, eps=1e-6)
    out_s = g.add(pooled_s, normed_s)
    out_s.name = "y"
    net_safe.mark_output(out_s)
    bcfg_s = builder.create_builder_config()
    bcfg_s.clear_flag(trt.BuilderFlag.TF32)
    plan_safe = bytes(builder.build_serialized_network(net_safe, bcfg_s))
    res_safe = _run_serialized_plan(plan_safe, {"x": x_np})["y"]
    assert np.all(np.isfinite(res_safe))

    # Reference in FP64 on the FP16-quantized input
    x_q = x_np.astype(np.float16).astype(np.float64)
    pooled_ref = x_q.mean(axis=(2, 3), keepdims=True)
    ch_mean = x_q.mean(axis=1, keepdims=True)
    ch_var = ((x_q - ch_mean) ** 2).mean(axis=1, keepdims=True)
    ln_ref = ((x_q - ch_mean) / np.sqrt(ch_var + 1e-6)) * ln_w[None, :, None, None] + ln_b[
        None, :, None, None
    ]
    np.testing.assert_allclose(
        res_safe, (pooled_ref + ln_ref).astype(np.float32), rtol=1e-4, atol=1e-3
    )

    # Case 2: Folded Conv-BatchNorm bias cancellation inside the FP16 [-16, 16] guard
    # (conv(x) = +16.0, bias = -16.0 - 2^-10 = -16.0009765625 -> -0.0009765625).
    # Naive FP16 bias quantizes -16.0009765625 to -16.0 (ULP at 16 in FP16 is 2^-6 = 0.015625), returning 0.0.
    w_cb = np.ones((1, 1, 1, 1), dtype=np.float32)
    b_cb = np.array([-16.0 - 2.0**-10], dtype=np.float32)
    x_cb = np.full((1, 1, 4, 4), 16.0, dtype=np.float32)

    net_cb_naive = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    inp_cb_n = net_cb_naive.add_input("x", trt.float32, (1, 1, 4, 4))
    c_naive = net_cb_naive.add_convolution_nd(
        net_cb_naive.add_cast(inp_cb_n, trt.float16).get_output(0),
        1,
        (1, 1),
        trt.Weights(w_cb.astype(np.float16)),
        trt.Weights(b_cb.astype(np.float16)),
    ).get_output(0)
    out_cb_n = net_cb_naive.add_cast(c_naive, trt.float32).get_output(0)
    out_cb_n.name = "y"
    net_cb_naive.mark_output(out_cb_n)
    bcfg_cb_n = builder.create_builder_config()
    bcfg_cb_n.clear_flag(trt.BuilderFlag.TF32)
    res_cb_naive = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_cb_naive, bcfg_cb_n)), {"x": x_cb}
    )["y"]
    assert np.max(np.abs(res_cb_naive - (-float(2.0**-10)))) > 5e-4, (
        "Naive FP16 bias must lose sub-ULP residual inside FP16 guard"
    )

    net_cb_safe = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_cb = graph_module.GraphCtx(net_cb_safe, "fp16")
    inp_cb_s = net_cb_safe.add_input("x", trt.float32, (1, 1, 4, 4))
    out_cb_s = g_cb.conv2d(inp_cb_s, w_cb, b_cb)
    out_cb_s.name = "y"
    net_cb_safe.mark_output(out_cb_s)
    bcfg_cb_s = builder.create_builder_config()
    bcfg_cb_s.clear_flag(trt.BuilderFlag.TF32)
    res_cb_safe = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_cb_safe, bcfg_cb_s)), {"x": x_cb}
    )["y"]
    np.testing.assert_allclose(res_cb_safe, -float(2.0**-10), rtol=0.0, atol=1e-7)

    # Case 3: Pre-bias FP16 product overflow (input = 40,000, weight = 2, bias = -80,000 -> 0.0).
    # Unscaled FP16 convolution overflows 40,000 * 2 = 80,000 > 65,504 to Inf before FP32 bias addition.
    w_ov = np.full((1, 1, 1, 1), 2.0, dtype=np.float32)
    b_ov = np.array([-80000.0], dtype=np.float32)
    x_ov = np.full((1, 1, 4, 4), 40000.0, dtype=np.float32)

    net_ov_naive = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    inp_ov_n = net_ov_naive.add_input("x", trt.float32, (1, 1, 4, 4))
    c_ov_n = net_ov_naive.add_convolution_nd(
        net_ov_naive.add_cast(inp_ov_n, trt.float16).get_output(0),
        1,
        (1, 1),
        trt.Weights(w_ov.astype(np.float16)),
        trt.Weights(),
    ).get_output(0)
    out_ov_n = net_ov_naive.add_elementwise(
        net_ov_naive.add_cast(c_ov_n, trt.float32).get_output(0),
        net_ov_naive.add_constant((1, 1, 1, 1), trt.Weights(b_ov)).get_output(0),
        trt.ElementWiseOperation.SUM,
    ).get_output(0)
    out_ov_n.name = "y"
    net_ov_naive.mark_output(out_ov_n)
    bcfg_ov_n = builder.create_builder_config()
    bcfg_ov_n.clear_flag(trt.BuilderFlag.TF32)
    res_ov_naive = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_ov_naive, bcfg_ov_n)), {"x": x_ov}
    )["y"]
    assert not np.all(np.isfinite(res_ov_naive)), "Unscaled FP16 conv must overflow at 80,000"

    net_ov_safe = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_ov = graph_module.GraphCtx(net_ov_safe, "fp16")
    inp_ov_s = net_ov_safe.add_input("x", trt.float32, (1, 1, 4, 4))
    out_ov_s = g_ov.conv2d(inp_ov_s, w_ov, b_ov)
    out_ov_s.name = "y"
    net_ov_safe.mark_output(out_ov_s)
    bcfg_ov_s = builder.create_builder_config()
    bcfg_ov_s.clear_flag(trt.BuilderFlag.TF32)
    res_ov_safe = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_ov_safe, bcfg_ov_s)), {"x": x_ov}
    )["y"]
    np.testing.assert_allclose(res_ov_safe, 0.0, rtol=0.0, atol=1e-4)

    # Case 4: Mixed-magnitude channels ([1e8, 0.1] with identity projection -> [1e8, 0.1]).
    # Single whole-tensor scaling underflows 0.1 / (1e8 / 16) = 1.6e-8 to 0.0 in FP16; mid+tail split preserves 0.1.
    w_mix = np.eye(2, dtype=np.float32)
    x_mix = np.array([[1.0e8, 0.1]], dtype=np.float32)
    net_mix = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_mix = graph_module.GraphCtx(net_mix, "fp16")
    inp_mix = net_mix.add_input("x", trt.float32, (1, 2))
    out_mix = g_mix.linear(inp_mix, w_mix)
    out_mix.name = "y"
    net_mix.mark_output(out_mix)
    bcfg_mix = builder.create_builder_config()
    bcfg_mix.clear_flag(trt.BuilderFlag.TF32)
    res_mix = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_mix, bcfg_mix)), {"x": x_mix}
    )["y"]
    assert float(res_mix[0, 1]) > 0.099, f"Small channel underflowed: {res_mix}"
    np.testing.assert_allclose(res_mix[0, 0], 1.0e8, rtol=1e-3, atol=1e5)
    np.testing.assert_allclose(res_mix[0, 1], 0.1, rtol=1e-3, atol=1e-3)

    # Case 5: Wide fan-in (2048 * 128 * 0.25 = 65,536 > FLT16_MAX) and mixed-magnitude weights (diag([1e10, 1.0])).
    w_wide = np.full((1, 2048), 0.25, dtype=np.float32)
    b_wide = np.array([-65536.0], dtype=np.float32)
    x_wide = np.full((1, 2048), 128.0, dtype=np.float32)
    net_wide = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_wide = graph_module.GraphCtx(net_wide, "fp16")
    inp_wide = net_wide.add_input("x", trt.float32, (1, 2048))
    out_wide = g_wide.linear(inp_wide, w_wide, b_wide)
    out_wide.name = "y"
    net_wide.mark_output(out_wide)
    bcfg_wide = builder.create_builder_config()
    bcfg_wide.clear_flag(trt.BuilderFlag.TF32)
    res_wide = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_wide, bcfg_wide)), {"x": x_wide}
    )["y"]
    np.testing.assert_allclose(res_wide, 0.0, rtol=0.0, atol=1e-3)

    w_outlier = np.diag(np.array([1.0e10, 1.0], dtype=np.float32))
    x_outlier = np.array([[2.0, 3.0]], dtype=np.float32)
    net_outl = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_outl = graph_module.GraphCtx(net_outl, "fp16")
    inp_outl = net_outl.add_input("x", trt.float32, (1, 2))
    out_outl = g_outl.linear(inp_outl, w_outlier)
    out_outl.name = "y"
    net_outl.mark_output(out_outl)
    bcfg_outl = builder.create_builder_config()
    bcfg_outl.clear_flag(trt.BuilderFlag.TF32)
    res_outl = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_outl, bcfg_outl)), {"x": x_outlier}
    )["y"]
    np.testing.assert_allclose(res_outl, np.array([[2.0e10, 3.0]], dtype=np.float32), rtol=1e-5)

    x_mix2 = np.array([[1.0e9, 17.0]], dtype=np.float32)
    res_mix2 = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_mix, bcfg_mix)), {"x": x_mix2}
    )["y"]
    np.testing.assert_allclose(res_mix2, x_mix2, rtol=1e-6, atol=1e-5)

    # Case 6: Subnormal/tiny nonzero activation ([1.0, 1e-8] @ [0.0, 1024.0]^T -> 1.024e-5) and
    # lone subnormal activation ([0.0, 2**-26] @ [0.0, 2**30]^T -> 16.0, where casting 2**-26 to
    # binary16 without an absolute minimum normal bound would flush the input to 0.0).
    w_tiny = np.array([[0.0, 1024.0]], dtype=np.float32)
    x_tiny = np.array([[1.0, 1.0e-8]], dtype=np.float32)
    net_tiny = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_tiny = graph_module.GraphCtx(net_tiny, "fp16")
    inp_tiny = net_tiny.add_input("x", trt.float32, (1, 2))
    out_tiny = g_tiny.linear(inp_tiny, w_tiny)
    out_tiny.name = "y"
    net_tiny.mark_output(out_tiny)
    bcfg_tiny = builder.create_builder_config()
    bcfg_tiny.clear_flag(trt.BuilderFlag.TF32)
    res_tiny = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_tiny, bcfg_tiny)), {"x": x_tiny}
    )["y"]
    np.testing.assert_allclose(res_tiny, np.array([[1.024e-5]], dtype=np.float32), rtol=1e-5)

    w_lone_sub = np.zeros((1, 64), dtype=np.float32)
    w_lone_sub[0, 0] = float(2.0**30)
    x_lone_sub = np.zeros((1, 64), dtype=np.float32)
    x_lone_sub[0, 0] = float(2.0**-26)
    net_lsub = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_lsub = graph_module.GraphCtx(net_lsub, "fp16")
    inp_lsub = net_lsub.add_input("x", trt.float32, (1, 64))
    out_lsub = g_lsub.linear(inp_lsub, w_lone_sub)
    out_lsub.name = "y"
    net_lsub.mark_output(out_lsub)
    bcfg_lsub = builder.create_builder_config()
    bcfg_lsub.clear_flag(trt.BuilderFlag.TF32)
    res_lsub = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_lsub, bcfg_lsub)), {"x": x_lone_sub}
    )["y"]
    np.testing.assert_allclose(res_lsub, np.array([[16.0]], dtype=np.float32), rtol=1e-5)

    # Normal binary16 operands (2**-14 * 2**-14 == 2**-28) whose product would underflow binary16
    # output without reciprocal weight scaling / FP32 fallback must preserve exact magnitude.
    w_norm_prod = np.array([[float(2.0**-14)]], dtype=np.float32)
    x_norm_prod = np.array([[float(2.0**-14)]], dtype=np.float32)
    net_np = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_np = graph_module.GraphCtx(net_np, "fp16")
    inp_np = net_np.add_input("x", trt.float32, (1, 1))
    out_np = g_np.linear(inp_np, w_norm_prod)
    out_np.name = "y"
    net_np.mark_output(out_np)
    bcfg_np = builder.create_builder_config()
    bcfg_np.clear_flag(trt.BuilderFlag.TF32)
    res_np = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_np, bcfg_np)), {"x": x_norm_prod}
    )["y"]
    np.testing.assert_allclose(res_np, np.array([[float(2.0**-28)]], dtype=np.float32), rtol=1e-5)

    # Case 7: Weight scaling subnormal output (diag(2**25, 1) @ [1, 2**-10] -> [2**25, 2**-10]).
    w_wsub = np.diag(np.array([float(2.0**25), 1.0], dtype=np.float32))
    x_wsub = np.array([[1.0, float(2.0**-10)]], dtype=np.float32)
    net_wsub = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_wsub = graph_module.GraphCtx(net_wsub, "fp16")
    inp_wsub = net_wsub.add_input("x", trt.float32, (1, 2))
    out_wsub = g_wsub.linear(inp_wsub, w_wsub)
    out_wsub.name = "y"
    net_wsub.mark_output(out_wsub)
    bcfg_wsub = builder.create_builder_config()
    bcfg_wsub.clear_flag(trt.BuilderFlag.TF32)
    res_wsub = _run_serialized_plan(
        bytes(builder.build_serialized_network(net_wsub, bcfg_wsub)), {"x": x_wsub}
    )["y"]
    np.testing.assert_allclose(
        res_wsub, x_wsub * np.array([[float(2.0**25), 1.0]], dtype=np.float32), rtol=1e-5
    )

    # Case 8: Pre-scaled Q attention prevents 4 * (1e19 * 1e19) = 4e38 > FLT_MAX overflow when scaled is 2e38.
    q_att = np.full((1, 1, 2, 4), 1.0e19, dtype=np.float32)
    k_att = np.array([[[[1.0e19, 1.0e19, 1.0e19, 1.0e19], [0.0, 0.0, 0.0, 0.0]]]], dtype=np.float32)
    v_att = np.array([[[[3.0, -2.0, 1.0, 0.5], [99.0, 99.0, 99.0, 99.0]]]], dtype=np.float32)
    net_att = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    g_att = graph_module.GraphCtx(net_att, "fp16")
    iq = net_att.add_input("q", trt.float32, (1, 1, 2, 4))
    ik = net_att.add_input("k", trt.float32, (1, 1, 2, 4))
    iv = net_att.add_input("v", trt.float32, (1, 1, 2, 4))
    o_att = g_att.attention_mha_fp32(iq, ik, iv, 4)
    o_att.name = "out"
    net_att.mark_output(o_att)
    bcfg_att = builder.create_builder_config()
    bcfg_att.clear_flag(trt.BuilderFlag.TF32)
    plan_att = bytes(builder.build_serialized_network(net_att, bcfg_att))
    res_att = _run_serialized_plan(plan_att, {"q": q_att, "k": k_att, "v": v_att})["out"]
    np.testing.assert_allclose(res_att[:, :, 0, :], v_att[:, :, 0, :], rtol=1e-5, atol=1e-5)

    # Tied extreme keys (2e19 against 2e19) must produce finite uniform attention (0.5 * v0 + 0.5 * v1),
    # never Inf - Inf -> NaN.
    q_tie = np.full((1, 1, 2, 4), 2.0e19, dtype=np.float32)
    k_tie = np.full((1, 1, 2, 4), 2.0e19, dtype=np.float32)
    res_tie = _run_serialized_plan(plan_att, {"q": q_tie, "k": k_tie, "v": v_att})["out"]
    np.testing.assert_allclose(
        res_tie[:, :, 0, :], 0.5 * (v_att[:, :, 0, :] + v_att[:, :, 1, :]), rtol=1e-5, atol=1e-5
    )


def test_tiny_edgetam_video_subgraphs_match_pytorch_reference(tmp_path: Path) -> None:

    import tensorrt as trt
    import torch
    from safetensors.torch import save_file
    from transformers import EdgeTamVideoConfig, EdgeTamVideoModel, TimmWrapperConfig
    from transformers.models.edgetam.configuration_edgetam import EdgeTamVisionConfig

    orig_vision_init = EdgeTamVisionConfig.__init__

    def _offline_vision_init(self, backbone_config=None, *args, **kwargs):
        if backbone_config is None:
            backbone_config = TimmWrapperConfig(
                architecture="repvit_m1",
                do_pooling=False,
                model_args={"in_chans": 3, "features_only": True, "out_indices": [0, 1, 2, 3]},
            )
        return orig_vision_init(self, backbone_config=backbone_config, *args, **kwargs)

    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    EdgeTamVisionConfig.__init__ = _offline_vision_init
    try:
        cfg_dict = {
            "model_type": "edgetam_video",
            "architectures": ["EdgeTamVideoModel"],
            "image_size": 64,
            "num_maskmem": 3,
            "enable_occlusion_spatial_embedding": True,
            "enable_temporal_pos_encoding_for_object_pointers": True,
            "memory_attention_num_layers": 1,
            "memory_attention_mlp_hidden_size": 128,
            "memory_attention_rope_feat_sizes": [4, 4],
            "memory_attention_rope_k_sizes": [2, 2],
            "perceiver_resampler_num_latents": 4,
            "perceiver_resampler_num_latents_2d": 4,
            "perceiver_resampler_num_layers": 1,
            "perceiver_resampler_mlp_intermediate_size": 64,
            "memory_fuser_num_layers": 1,
            "memory_fuser_intermediate_dim": 128,
            "vision_config": {
                "model_type": "edgetam_vision_model",
                "backbone_config": {
                    "model_type": "timm_wrapper",
                    "architecture": "repvit_m1",
                    "model_args": {
                        "features_only": True,
                        "in_chans": 3,
                        "out_indices": [0, 1, 2, 3],
                    },
                },
                "backbone_channel_list": [384, 192, 96, 48],
                "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
                "fpn_hidden_size": 256,
                "fpn_top_down_levels": [2, 3],
                "num_feature_levels": 3,
            },
            "prompt_encoder_config": {"image_size": 64, "patch_size": 16, "hidden_size": 256},
            "mask_decoder_config": {"hidden_size": 256, "mlp_dim": 128, "iou_head_hidden_dim": 64},
        }
        (tmp_path / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
        (tmp_path / "video_preprocessor_config.json").write_text(
            json.dumps({"size": {"height": 64, "width": 64}}), encoding="utf-8"
        )

        torch.manual_seed(0)
        hf_cfg = EdgeTamVideoConfig.from_dict(cfg_dict)
        hf_cfg._attn_implementation = "eager"
        ref_model = EdgeTamVideoModel(hf_cfg).eval()
        # Give zero-initialized parameters non-trivial values so every path is exercised.
        with torch.no_grad():
            for p in ref_model.parameters():
                if torch.all(p == 0):
                    p.normal_(mean=0.0, std=0.05)

        save_file(ref_model.state_dict(), str(tmp_path / "model.safetensors"))
        fam_cfg = config_module.load(tmp_path)
        weights = weights_module.load(tmp_path, fam_cfg)

        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)

        # 1. Vision encoder parity
        net_v = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        graph_module.populate_vision_encoder(net_v, weights, fam_cfg, precision="fp32")
        bcfg_v = builder.create_builder_config()
        bcfg_v.clear_flag(trt.BuilderFlag.TF32)
        plan_v = bytes(builder.build_serialized_network(net_v, bcfg_v))

        px = torch.randn(1, 3, 64, 64, dtype=torch.float32)
        with torch.no_grad():
            vout_ref = ref_model.get_image_features(px, return_dict=True)
            s0_ref = vout_ref.fpn_hidden_states[0].permute(1, 2, 0).view(1, 32, 16, 16).numpy()
            s1_ref = vout_ref.fpn_hidden_states[1].permute(1, 2, 0).view(1, 64, 8, 8).numpy()
            vf_ref = vout_ref.fpn_hidden_states[2].permute(1, 2, 0).view(1, 256, 4, 4).numpy()

        vout_trt = _run_serialized_plan(plan_v, {"pixel_values": px.numpy()})
        np.testing.assert_allclose(vout_trt["feat_s0"], s0_ref, rtol=1e-4, atol=5e-5)
        np.testing.assert_allclose(vout_trt["feat_s1"], s1_ref, rtol=1e-4, atol=5e-5)
        np.testing.assert_allclose(vout_trt["vision_feats"], vf_ref, rtol=1e-4, atol=5e-5)

        # 2. Mask decoder parity
        net_md = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        prof_md = builder.create_optimization_profile()
        graph_module.populate_mask_decoder(
            net_md, weights, fam_cfg, precision="fp32", profile=prof_md
        )
        bcfg_md = builder.create_builder_config()
        bcfg_md.clear_flag(trt.BuilderFlag.TF32)
        bcfg_md.add_optimization_profile(prof_md)
        plan_md = bytes(builder.build_serialized_network(net_md, bcfg_md))

        pts = torch.tensor([[[[12.0, 20.0], [30.0, 40.0]]]], dtype=torch.float32)
        lbls = torch.tensor([[[1, 0]]], dtype=torch.int64)
        with torch.no_grad():
            sp_e, dn_e = ref_model.prompt_encoder(pts, lbls, None, None)
            img_pe = ref_model.get_image_wide_positional_embeddings()
            m_ref, iou_ref, tok_ref, obj_ref = ref_model.mask_decoder(
                image_embeddings=torch.from_numpy(vf_ref),
                image_positional_embeddings=img_pe,
                sparse_prompt_embeddings=sp_e,
                dense_prompt_embeddings=dn_e,
                multimask_output=True,
                high_resolution_features=[torch.from_numpy(s0_ref), torch.from_numpy(s1_ref)],
            )
            ptr_ref = ref_model.object_pointer_proj(tok_ref).squeeze(1).numpy()

        md_trt = _run_serialized_plan(
            plan_md,
            {
                "image_embeddings": vf_ref,
                "feat_s0": s0_ref,
                "feat_s1": s1_ref,
                "point_coords": pts.numpy(),
                "point_labels": lbls.to(torch.int32).numpy(),
                "mask_input": np.zeros((1, 1, 16, 16), dtype=np.float32),
                "has_mask_input": np.zeros((1, 1, 1, 1), dtype=np.float32),
            },
        )
        np.testing.assert_allclose(
            md_trt["all_masks"][:, 1:], m_ref.squeeze(1).numpy(), rtol=1e-4, atol=5e-5
        )
        np.testing.assert_allclose(
            md_trt["all_iou_scores"][:, 1:], iou_ref.squeeze(1).numpy(), rtol=1e-4, atol=5e-5
        )
        np.testing.assert_allclose(md_trt["all_obj_pointers"][:, 1:], ptr_ref, rtol=1e-4, atol=5e-5)
        np.testing.assert_allclose(
            md_trt["object_score_logits"], obj_ref.squeeze(1).numpy(), rtol=1e-4, atol=5e-5
        )

        # Inactive mask_input containing Inf must not contaminate point-only prediction via 0 * Inf = NaN,
        # and dynamic point profile must execute cleanly at MAX_POINTS_PER_PROMPT.
        md_inf_inactive = _run_serialized_plan(
            plan_md,
            {
                "image_embeddings": vf_ref,
                "feat_s0": s0_ref,
                "feat_s1": s1_ref,
                "point_coords": pts.numpy(),
                "point_labels": lbls.to(torch.int32).numpy(),
                "mask_input": np.full((1, 1, 16, 16), np.inf, dtype=np.float32),
                "has_mask_input": np.zeros((1, 1, 1, 1), dtype=np.float32),
            },
        )
        np.testing.assert_array_equal(md_inf_inactive["all_masks"], md_trt["all_masks"])

        rng = np.random.default_rng(77)
        max_pts = config_module.MAX_POINTS_PER_PROMPT
        pts_max = torch.from_numpy(
            rng.uniform(4.0, 60.0, size=(1, 1, max_pts, 2)).astype(np.float32)
        )
        lbls_max = torch.ones((1, 1, max_pts), dtype=torch.int64)
        lbls_max[0, 0, -1] = 0
        with torch.no_grad():
            sp_max, dn_max = ref_model.prompt_encoder(
                input_points=pts_max, input_labels=lbls_max, input_boxes=None, input_masks=None
            )
            m_max_ref, iou_max_ref, tok_max_ref, obj_max_ref = ref_model.mask_decoder(
                image_embeddings=torch.from_numpy(vf_ref),
                image_positional_embeddings=img_pe,
                sparse_prompt_embeddings=sp_max,
                dense_prompt_embeddings=dn_max,
                multimask_output=True,
                high_resolution_features=[torch.from_numpy(s0_ref), torch.from_numpy(s1_ref)],
            )
            ptr_max_ref = ref_model.object_pointer_proj(tok_max_ref).squeeze(1).numpy()
            orig_dyn = ref_model.mask_decoder.dynamic_multimask_via_stability
            ref_model.mask_decoder.dynamic_multimask_via_stability = False
            try:
                m0_ref, iou0_ref, tok0_ref, _ = ref_model.mask_decoder(
                    image_embeddings=torch.from_numpy(vf_ref),
                    image_positional_embeddings=img_pe,
                    sparse_prompt_embeddings=sp_max,
                    dense_prompt_embeddings=dn_max,
                    multimask_output=False,
                    high_resolution_features=[torch.from_numpy(s0_ref), torch.from_numpy(s1_ref)],
                )
                ptr0_ref = ref_model.object_pointer_proj(tok0_ref).squeeze(1).numpy()
            finally:
                ref_model.mask_decoder.dynamic_multimask_via_stability = orig_dyn
        md_max_pts = _run_serialized_plan(
            plan_md,
            {
                "image_embeddings": vf_ref,
                "feat_s0": s0_ref,
                "feat_s1": s1_ref,
                "point_coords": pts_max.numpy(),
                "point_labels": lbls_max.to(torch.int32).numpy(),
                "mask_input": np.zeros((1, 1, 16, 16), dtype=np.float32),
                "has_mask_input": np.zeros((1, 1, 1, 1), dtype=np.float32),
            },
        )
        np.testing.assert_allclose(
            md_max_pts["all_masks"][:, 0:1], m0_ref.squeeze(1).numpy(), rtol=1e-4, atol=5e-5
        )
        np.testing.assert_allclose(
            md_max_pts["all_iou_scores"][:, 0:1],
            iou0_ref.squeeze(1).numpy(),
            rtol=1e-4,
            atol=5e-5,
        )
        np.testing.assert_allclose(
            md_max_pts["all_obj_pointers"][:, 0:1], ptr0_ref, rtol=1e-4, atol=5e-5
        )
        np.testing.assert_allclose(
            md_max_pts["all_masks"][:, 1:], m_max_ref.squeeze(1).numpy(), rtol=1e-4, atol=5e-5
        )
        np.testing.assert_allclose(
            md_max_pts["all_iou_scores"][:, 1:],
            iou_max_ref.squeeze(1).numpy(),
            rtol=1e-4,
            atol=5e-5,
        )
        np.testing.assert_allclose(
            md_max_pts["all_obj_pointers"][:, 1:], ptr_max_ref, rtol=1e-4, atol=5e-5
        )
        np.testing.assert_allclose(
            md_max_pts["object_score_logits"], obj_max_ref.squeeze(1).numpy(), rtol=1e-4, atol=5e-5
        )

        # Overflowing coordinates on an ignored (-1) padding point must not produce NaN via 0 * Inf,
        # using positional weights of magnitude 64.0 so 3.125e36 * 64 * 2 * pi > FLT_MAX overflows
        # pt_emb to Inf/NaN and would fail if the zero broadcast were derived from pt_emb * 0.
        weights_big_pe = dict(weights)
        weights_big_pe["prompt_encoder.shared_embedding.positional_embedding"] = np.full_like(
            weights["prompt_encoder.shared_embedding.positional_embedding"], 64.0
        )
        net_md_ov = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        )
        prof_md_ov = builder.create_optimization_profile()
        graph_module.populate_mask_decoder(
            net_md_ov, weights_big_pe, fam_cfg, precision="fp32", profile=prof_md_ov
        )
        bcfg_md_ov = builder.create_builder_config()
        bcfg_md_ov.clear_flag(trt.BuilderFlag.TF32)
        bcfg_md_ov.add_optimization_profile(prof_md_ov)
        plan_md_ov = bytes(builder.build_serialized_network(net_md_ov, bcfg_md_ov))

        pts_pad_ov = np.array([[[[16.0, 20.0], [1.0e38, 1.0e38]]]], dtype=np.float32)
        pts_pad_zero = np.array([[[[16.0, 20.0], [0.0, 0.0]]]], dtype=np.float32)
        lbls_pad_ov = np.array([[[1, -1]]], dtype=np.int32)
        md_pad_ov = _run_serialized_plan(
            plan_md_ov,
            {
                "image_embeddings": vf_ref,
                "feat_s0": s0_ref,
                "feat_s1": s1_ref,
                "point_coords": pts_pad_ov,
                "point_labels": lbls_pad_ov,
                "mask_input": np.zeros((1, 1, 16, 16), dtype=np.float32),
                "has_mask_input": np.zeros((1, 1, 1, 1), dtype=np.float32),
            },
        )
        md_pad_zero = _run_serialized_plan(
            plan_md_ov,
            {
                "image_embeddings": vf_ref,
                "feat_s0": s0_ref,
                "feat_s1": s1_ref,
                "point_coords": pts_pad_zero,
                "point_labels": lbls_pad_ov,
                "mask_input": np.zeros((1, 1, 16, 16), dtype=np.float32),
                "has_mask_input": np.zeros((1, 1, 1, 1), dtype=np.float32),
            },
        )
        assert np.all(np.isfinite(md_pad_ov["all_masks"]))
        assert np.all(np.isfinite(md_pad_ov["all_obj_pointers"]))
        np.testing.assert_allclose(md_pad_ov["all_masks"], md_pad_zero["all_masks"], rtol=1e-5)
        np.testing.assert_allclose(
            md_pad_ov["all_obj_pointers"], md_pad_zero["all_obj_pointers"], rtol=1e-5
        )

        # Also exercise memory_attention at its maximum profile bounds with distinct non-zero inputs vs reference.
        net_ma = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        prof_ma = builder.create_optimization_profile()
        graph_module.populate_memory_attention(
            net_ma, weights, fam_cfg, precision="fp32", profile=prof_ma
        )
        bcfg_ma = builder.create_builder_config()
        bcfg_ma.clear_flag(trt.BuilderFlag.TF32)
        bcfg_ma.add_optimization_profile(prof_ma)
        plan_ma = bytes(builder.build_serialized_network(net_ma, bcfg_ma))
        max_sm = config_module.MAX_SPATIAL_MEMORY_FRAMES
        max_ptr = config_module.MAX_OBJECT_POINTER_TOKENS
        sm_np = rng.standard_normal((1, max_sm, 8, 64), dtype=np.float32) * 0.2
        smp_np = rng.standard_normal((1, max_sm, 8, 64), dtype=np.float32) * 0.2
        op_np = rng.standard_normal((1, max_ptr, 64), dtype=np.float32) * 0.2
        opp_np = rng.standard_normal((1, max_ptr, 64), dtype=np.float32) * 0.2
        with torch.no_grad():
            vf_seq = torch.from_numpy(vf_ref).flatten(2).permute(2, 0, 1)
            vp_seq = vout_ref.fpn_position_encoding[-1]
            mem_cat = torch.cat(
                [
                    torch.from_numpy(sm_np).reshape(max_sm * 8, 1, 64),
                    torch.from_numpy(op_np).permute(1, 0, 2),
                ],
                dim=0,
            )
            mem_pos_cat = torch.cat(
                [
                    torch.from_numpy(smp_np).reshape(max_sm * 8, 1, 64),
                    torch.from_numpy(opp_np).permute(1, 0, 2),
                ],
                dim=0,
            )
            ma_ref_flat = ref_model.memory_attention(
                current_vision_features=vf_seq,
                current_vision_position_embeddings=vp_seq,
                memory=mem_cat,
                memory_posision_embeddings=mem_pos_cat,
                num_object_pointer_tokens=max_ptr,
                num_spatial_memory_tokens=max_sm,
            )
            ma_ref = ma_ref_flat.squeeze(1).permute(0, 2, 1).view(1, 256, 4, 4).numpy()
        ma_max = _run_serialized_plan(
            plan_ma,
            {
                "vision_feats": vf_ref,
                "spatial_mem": sm_np,
                "spatial_mem_pos": smp_np,
                "obj_ptr": op_np,
                "obj_ptr_pos": opp_np,
                "obj_ptr_mask": np.zeros((1, 1, 1, max_ptr), dtype=np.float32),
            },
        )
        np.testing.assert_allclose(ma_max["conditioned_feats"], ma_ref, rtol=1e-4, atol=5e-5)

        # 3. Memory encoder + Perceiver parity
        net_me = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        graph_module.populate_memory_encoder(net_me, weights, fam_cfg, precision="fp32")
        bcfg_me = builder.create_builder_config()
        bcfg_me.clear_flag(trt.BuilderFlag.TF32)
        plan_me = bytes(builder.build_serialized_network(net_me, bcfg_me))

        low_mask = md_trt["all_masks"][:, 1:2]
        with torch.no_grad():
            hr = torch.nn.functional.interpolate(
                torch.from_numpy(low_mask), size=(64, 64), mode="bilinear", align_corners=False
            )
            mm_ref, mm_pe_ref = ref_model._encode_new_memory(
                current_vision_feats=torch.from_numpy(vf_ref).flatten(2).permute(2, 0, 1),
                pred_masks_high_res=hr,
                object_score_logits=torch.tensor([[1.0]], dtype=torch.float32),
                is_mask_from_pts=False,
            )

        me_trt = _run_serialized_plan(
            plan_me,
            {
                "vision_feats": vf_ref,
                "pred_masks_high_res": hr.numpy(),
                "is_mask_from_pts": np.zeros((1, 1, 1, 1), dtype=np.float32),
                "is_obj_appearing": np.ones((1, 1, 1, 1), dtype=np.float32),
            },
        )
        np.testing.assert_allclose(me_trt["maskmem_features"], mm_ref.numpy(), rtol=1e-4, atol=5e-5)

        # Regression: _use_mask_as_output passes sharp high-res mask logits (mask * 20 - 10) directly
        # into _encode_new_memory; blurring fine detail through 4x downsample+upsample alters >0 mask.
        yy = torch.arange(64, dtype=torch.int64)[:, None]
        xx = torch.arange(64, dtype=torch.int64)[None, :]
        sharp_bin = (((yy * 3 + xx * 2) % 7) < 3).to(dtype=torch.float32)[None, None]
        sharp_hr = sharp_bin * 20.0 - 10.0
        with torch.no_grad():
            mm_sharp_ref, _ = ref_model._encode_new_memory(
                current_vision_feats=torch.from_numpy(vf_ref).flatten(2).permute(2, 0, 1),
                pred_masks_high_res=sharp_hr,
                object_score_logits=torch.tensor([[10.0]], dtype=torch.float32),
                is_mask_from_pts=True,
            )
            blurred_lr = torch.nn.functional.interpolate(
                sharp_hr, size=(16, 16), mode="bilinear", align_corners=False, antialias=True
            )
            blurred_hr = torch.nn.functional.interpolate(
                blurred_lr, size=(64, 64), mode="bilinear", align_corners=False
            )
        me_sharp = _run_serialized_plan(
            plan_me,
            {
                "vision_feats": vf_ref,
                "pred_masks_high_res": sharp_hr.numpy(),
                "is_mask_from_pts": np.ones((1, 1, 1, 1), dtype=np.float32),
                "is_obj_appearing": np.ones((1, 1, 1, 1), dtype=np.float32),
            },
        )["maskmem_features"]
        me_blurred = _run_serialized_plan(
            plan_me,
            {
                "vision_feats": vf_ref,
                "pred_masks_high_res": blurred_hr.numpy(),
                "is_mask_from_pts": np.ones((1, 1, 1, 1), dtype=np.float32),
                "is_obj_appearing": np.ones((1, 1, 1, 1), dtype=np.float32),
            },
        )["maskmem_features"]
        np.testing.assert_allclose(me_sharp, mm_sharp_ref.numpy(), rtol=1e-4, atol=5e-5)
        assert np.max(np.abs(me_blurred - mm_sharp_ref.numpy())) > 1e-2
        np.testing.assert_allclose(
            graph_module.perceiver_output_pos_enc(fam_cfg), mm_pe_ref.numpy(), rtol=1e-5, atol=1e-5
        )
    finally:
        EdgeTamVisionConfig.__init__ = orig_vision_init
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul
        torch.backends.cudnn.allow_tf32 = prev_cudnn
