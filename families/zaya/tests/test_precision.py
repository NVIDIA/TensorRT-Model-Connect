# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU precision, CCA state, EDA router, skip expert, and tiny-model parity tests."""

import json
import math

import numpy as np
import pytest


pytestmark = pytest.mark.trt


def _execute(source, define, *, input_dtype=None):
    import tensorrt as trt
    import torch

    from ..graph import Graph

    if input_dtype is None:
        input_dtype = trt.float32
    torch_in_dtype = torch.bfloat16 if input_dtype == trt.bfloat16 else torch.float32

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network)
    input_tensor = network.add_input("input", input_dtype, source.shape)
    graph.output("output", define(graph, input_tensor))
    serialized = builder.build_serialized_network(network, options)
    assert serialized is not None
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()
    x = torch.as_tensor(source, dtype=torch_in_dtype, device="cuda")
    shape = tuple(engine.get_tensor_shape("output"))
    y = torch.empty(shape, dtype=torch.float32, device="cuda")
    assert context.set_tensor_address("input", x.data_ptr())
    assert context.set_tensor_address("output", y.data_ptr())
    assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return y.cpu().numpy()


def test_rms_does_not_square_large_values_before_scaling():
    from ..checkpoint import BF16

    x = np.array([[2.0**72, -(2.0**72), 2.0**72, -(2.0**72)]], dtype=np.float32)
    gamma = np.ones(4, dtype=BF16)
    with np.errstate(over="ignore"):
        assert np.isinf(np.square(x).mean())
    actual = _execute(x, lambda graph, tensor: graph.rms(tensor, gamma, 1e-5))
    np.testing.assert_array_equal(actual, np.sign(x))


def test_qk_l2_norm_avoids_overflow_and_handles_zero_vectors():
    # Naive ||x||_2^2 overflows FP32 at 2**72 and 1e38; peak-scaled L2 norm stays exact.
    x = np.array(
        [
            [2.0**72, -(2.0**72), 2.0**72, -(2.0**72)],
            [1.0e38, 1.0e38, 1.0e38, 1.0e38],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    with np.errstate(over="ignore"):
        assert np.isinf(np.square(x[0]).sum())
    actual = _execute(x, lambda graph, tensor: graph.qk_l2_norm(tensor, 4))
    expected = np.array(
        [
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)


def test_router_gelu_does_not_overflow_near_fp32_max():
    # Computing x * (1 + erf(x / sqrt(2))) before multiplying by 0.5 overflows at 2.5e38.
    x = np.array([[2.5e38, -2.5e38, 0.0, 1.0]], dtype=np.float32)
    with np.errstate(over="ignore"):
        assert np.isinf(x[0, 0] * np.float32(2.0))
    actual = _execute(x, lambda graph, tensor: graph.gelu(tensor))
    expected_one = 0.5 * (1.0 + math.erf(1.0 / math.sqrt(2.0)))
    expected = np.array([[2.5e38, 0.0, 0.0, expected_one]], dtype=np.float32)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_swiglu_keeps_fp32_precision_through_down_projection():
    import tensorrt as trt

    from ..checkpoint import BF16

    x = np.ones((1, 1), dtype=np.float32)
    gates = np.array([[258], [256]], dtype=BF16)
    ups = np.array([[258], [256]], dtype=BF16)
    down = np.array([[1, -1]], dtype=BF16)
    fp32_products = (gates.astype(np.float32) * ups.astype(np.float32)).flatten()
    expected = fp32_products[0] - fp32_products[1]
    rounded = fp32_products.astype(BF16).astype(np.float32)
    assert rounded[0] - rounded[1] != expected

    def define(graph, tensor):
        return graph.linear(
            graph.swiglu(graph.linear(tensor, gates), graph.linear(tensor, ups)), down
        )

    actual = _execute(x, define, input_dtype=trt.bfloat16)
    np.testing.assert_array_equal(actual, [[expected]])


def _build_tiny_zaya_checkpoint(
    tmp_path, *, layer_types, window, force_skip_layer0=False, fix_expert0_layer1=False
):
    from safetensors.numpy import save_file

    from ..checkpoint import BF16, expected_tensors
    from ..config import parse_config

    raw_cfg = {
        "model_type": "zaya",
        "architectures": ["ZayaForCausalLM"],
        "dtype": "bfloat16",
        "vocab_size": 256,
        "hidden_size": 16,
        "num_hidden_layers": len(layer_types),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "moe_intermediate_size": 8,
        "num_experts": 4,
        "num_experts_per_tok": 1,
        "router_hidden_size": 8,
        "cca_time0": 2,
        "cca_time1": 2,
        "layer_types": list(layer_types),
        "sliding_window": window,
        "rope_parameters": {
            "hybrid": {
                "rope_type": "default",
                "rope_theta": 5000000.0,
                "partial_rotary_factor": 0.5,
            },
            "hybrid_sliding": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        },
        "bos_token_id": 2,
        "eos_token_id": 3,
        "pad_token_id": 0,
    }
    cfg = parse_config(raw_cfg)
    (tmp_path / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
    rng = np.random.default_rng(123)
    tensors = {}
    for name, shape in expected_tensors(cfg).items():
        if name.endswith("scale") or name.endswith("norm.weight"):
            arr = (1.0 + 0.1 * rng.normal(size=shape)).astype(np.float32)
        elif name.endswith("temp"):
            arr = np.array([1.25, 0.75], dtype=np.float32)
        elif name.endswith("balancing_biases"):
            arr = np.zeros(shape, dtype=np.float32)
            arr[-1] = -1.0
        else:
            arr = rng.normal(0.0, 0.15, size=shape).astype(np.float32)
        tensors[name] = arr.astype(BF16)
    if force_skip_layer0:
        bias = np.full((cfg.num_experts + 1,), -10.0, dtype=np.float32)
        bias[-1] = 100.0
        tensors["model.layers.0.mlp.gate.balancing_biases"] = bias.astype(BF16)
    if fix_expert0_layer1 and cfg.num_hidden_layers > 1:
        bias = np.full((cfg.num_experts + 1,), -10.0, dtype=np.float32)
        bias[0] = 100.0
        tensors["model.layers.1.mlp.gate.balancing_biases"] = bias.astype(BF16)
    save_file(tensors, tmp_path / "model.safetensors")
    return cfg


def _run_tiny_trt_steps(checkpoint_dir, cfg, token_ids, capacity=16, *, poison_unused_v=False):
    import tensorrt as trt
    import torch

    from ..checkpoint import Checkpoint
    from ..graph import define_network

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.clear_flag(trt.BuilderFlag.TF32)
    weights = Checkpoint(checkpoint_dir, cfg)
    graph = define_network(network, cfg, weights, capacity)
    serialized = builder.build_serialized_network(network, options)
    assert graph is not None and serialized is not None
    engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
    context = engine.create_execution_context()

    tok_buf = torch.empty((1,), dtype=torch.int32, device="cuda")
    pos_buf = torch.empty((1,), dtype=torch.int32, device="cuda")
    logits_buf = torch.empty((1, cfg.vocab_size), dtype=torch.float32, device="cuda")
    bindings = {"token_id": tok_buf, "position_id": pos_buf, "logits": logits_buf}

    kv_pairs = []
    cca_pairs = []
    for layer in range(cfg.num_hidden_layers):
        for kind in ("k", "v"):
            init_val = float("inf") if (poison_unused_v and kind == "v") else 0.0
            hist = torch.full(
                (capacity, cfg.kv_width), init_val, dtype=torch.float32, device="cuda"
            )
            pres = torch.empty((1, cfg.kv_width), dtype=torch.float32, device="cuda")
            bindings[f"cache_{kind}_{layer}"] = hist
            bindings[f"present_{kind}_{layer}"] = pres
            kv_pairs.append((hist, pres))
        if cfg.conv_kernel_size > 0:
            c_state = torch.zeros(
                (cfg.conv_channels, cfg.conv_kernel_size), dtype=torch.float32, device="cuda"
            )
            c_next = torch.empty_like(c_state)
            bindings[f"cache_conv_{layer}"] = c_state
            bindings[f"present_conv_{layer}"] = c_next
            cca_pairs.append((c_state, c_next))
        v_state = torch.zeros((1, cfg.kv_width // 2), dtype=torch.float32, device="cuda")
        v_next = torch.empty_like(v_state)
        bindings[f"cache_vdel_{layer}"] = v_state
        bindings[f"present_vdel_{layer}"] = v_next
        cca_pairs.append((v_state, v_next))

    assert engine.num_io_tensors == len(bindings)
    for name, buf in bindings.items():
        expected_dtype = trt.int32 if buf.dtype == torch.int32 else trt.float32
        assert tuple(engine.get_tensor_shape(name)) == tuple(buf.shape)
        assert engine.get_tensor_dtype(name) == expected_dtype
        assert context.set_tensor_address(name, buf.data_ptr())

    rows = []
    for pos, tok in enumerate(token_ids):
        tok_buf.fill_(tok)
        pos_buf.fill_(pos)
        assert context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        rows.append(logits_buf[0].cpu().numpy().copy())
        for hist, pres in kv_pairs:
            hist[pos : pos + 1].copy_(pres)
        for state, nxt in cca_pairs:
            state.copy_(nxt)
    return np.stack(rows)


def test_tiny_hybrid_and_sliding_zaya_matches_reference_and_rejects_wrong_window(tmp_path):
    import torch

    from .reference import ZayaReference

    window = 3
    seq = [2, 11, 22, 33, 44, 55, 66]
    cfg = _build_tiny_zaya_checkpoint(
        tmp_path,
        layer_types=("hybrid", "hybrid_sliding"),
        window=window,
        force_skip_layer0=True,
        fix_expert0_layer1=True,
    )
    prev_prec = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        expected = ZayaReference(tmp_path, "cpu").forward_logits(seq).numpy()
    finally:
        torch.set_float32_matmul_precision(prev_prec)

    # Exact window + poisoned unused V cache slots (inf) must match FP32 reference row by row.
    actual = _run_tiny_trt_steps(tmp_path, cfg, seq, capacity=16, poison_unused_v=True)
    assert np.isfinite(actual).all()
    for row_idx in range(len(seq)):
        np.testing.assert_allclose(actual[row_idx], expected[row_idx], atol=2e-4, rtol=0)

    # Negative control: window +/- 1 matches before the boundary and diverges at the first affected row.
    for wrong_window, first_diff_row in ((window - 1, window - 1), (window + 1, window)):
        wrong_cfg = cfg.__class__(**{**cfg.__dict__, "sliding_window": wrong_window})
        wrong_actual = _run_tiny_trt_steps(
            tmp_path, wrong_cfg, seq, capacity=16, poison_unused_v=True
        )
        assert np.isfinite(wrong_actual).all()
        for row_idx in range(first_diff_row):
            np.testing.assert_allclose(wrong_actual[row_idx], expected[row_idx], atol=2e-4, rtol=0)
        assert float(np.max(np.abs(wrong_actual[first_diff_row] - expected[first_diff_row]))) > 1e-3
