# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed network for distilled DeiT.

The encoder runs in the work precision: float16 (the default) or float32. The
engine input and the logits stay float32 at both precisions. Layer-norm
statistics, the final layer norm and both classifiers are float32 at both
precisions.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt


def _weight(weights, name, shape):
    value = weights.get(name)
    if value is None:
        raise ValueError(f"DeiT checkpoint is missing {name}")
    if value.shape != shape or value.dtype != np.float32:
        raise ValueError(f"DeiT weight {name} must be float32 with shape {shape}")
    return value


def _constant(network, shape, value, dtype=np.float32):
    array = np.ascontiguousarray(np.asarray(value, dtype=dtype).reshape(shape))
    return network.add_constant(shape, array).get_output(0)


def _cast(network, source, dtype):
    if source.dtype == dtype:
        return source
    return network.add_cast(source, dtype).get_output(0)


def _work_dtype(tensor):
    return np.float16 if tensor.dtype == trt.float16 else np.float32


def _elementwise(network, left, right, operation):
    return network.add_elementwise(left, right, operation).get_output(0)


def _sum(network, left, right):
    return _elementwise(network, left, right, trt.ElementWiseOperation.SUM)


def _mul(network, left, right):
    return _elementwise(network, left, right, trt.ElementWiseOperation.PROD)


def _matmul(network, left, right, *, transpose_right=False):
    op = trt.MatrixOperation
    return network.add_matrix_multiply(
        left, op.NONE, right, op.TRANSPOSE if transpose_right else op.NONE
    ).get_output(0)


def _linear(network, inp, weights, name, out_width, quant=None):
    """``inp @ weight.T + bias`` in the type of ``inp``; FP8 when ``quant`` names ``name``."""
    dtype = _work_dtype(inp)
    bias = _weight(weights, f"{name}.bias", (out_width,))
    bias = _constant(network, (1, out_width), bias, dtype)
    product = None if quant is None else quant.matmul(network, inp, name)
    if product is None:
        shape = (out_width, int(inp.shape[-1]))
        weight = _constant(network, shape, _weight(weights, f"{name}.weight", shape), dtype)
        product = _matmul(network, inp, weight, transpose_right=True)
    return _sum(network, product, bias)


def _layer_norm(network, inp, weights, name, epsilon):
    """Layer norm with float32 statistics; the output keeps the type of ``inp``."""
    original = inp.dtype
    inp = _cast(network, inp, trt.float32)
    width = int(inp.shape[-1])
    mean = network.add_reduce(inp, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
    centered = _elementwise(network, inp, mean, trt.ElementWiseOperation.SUB)
    squared = _mul(network, centered, centered)
    variance = network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 1, True)
    shifted = _sum(network, variance.get_output(0), _constant(network, (1, 1), epsilon))
    deviation = network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
    normed = _elementwise(network, centered, deviation, trt.ElementWiseOperation.DIV)
    gamma = _constant(network, (1, width), _weight(weights, f"{name}.weight", (width,)))
    beta = _constant(network, (1, width), _weight(weights, f"{name}.bias", (width,)))
    return _cast(network, _sum(network, _mul(network, normed, gamma), beta), original)


def _gelu(network, inp):
    dtype = _work_dtype(inp)
    scaled = _mul(network, inp, _constant(network, (1, 1), math.sqrt(0.5), dtype))
    erf = network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    gate = _sum(network, erf, _constant(network, (1, 1), 1.0, dtype))
    return _mul(network, _mul(network, inp, _constant(network, (1, 1), 0.5, dtype)), gate)


def _to_heads(network, inp, cfg):
    shuffle = network.add_shuffle(inp)
    shuffle.reshape_dims = (int(inp.shape[0]), cfg.heads, cfg.head_dim)
    shuffle.second_transpose = (1, 0, 2)
    return shuffle.get_output(0)


def _attention(network, hidden, weights, name, cfg, quant):
    query, key, value = (
        _to_heads(
            network,
            _linear(network, hidden, weights, f"{name}.attention.{kind}", cfg.width, quant),
            cfg,
        )
        for kind in ("query", "key", "value")
    )
    scores = _matmul(network, query, key, transpose_right=True)
    scale = _constant(network, (1, 1, 1), cfg.head_dim**-0.5, _work_dtype(scores))
    scaled = _mul(network, scores, scale)
    softmax = network.add_softmax(scaled)
    softmax.axes = 1 << 2
    context = _matmul(network, softmax.get_output(0), value)
    shuffle = network.add_shuffle(context)
    shuffle.first_transpose = (1, 0, 2)
    shuffle.reshape_dims = (int(hidden.shape[0]), cfg.width)
    output = f"{name}.output.dense"
    return _linear(network, shuffle.get_output(0), weights, output, cfg.width, quant)


def _block(network, hidden, weights, name, cfg, quant=None):
    normed = _layer_norm(network, hidden, weights, f"{name}.layernorm_before", cfg.epsilon)
    attention = _attention(network, normed, weights, f"{name}.attention", cfg, quant)
    hidden = _sum(network, hidden, attention)
    normed = _layer_norm(network, hidden, weights, f"{name}.layernorm_after", cfg.epsilon)
    inner = _linear(
        network, normed, weights, f"{name}.intermediate.dense", cfg.intermediate_size, quant
    )
    output = _linear(
        network, _gelu(network, inner), weights, f"{name}.output.dense", cfg.width, quant
    )
    return _sum(network, hidden, output)


def _embeddings(network, pixels, weights, cfg, dtype):
    name = "deit.embeddings"
    projection = f"{name}.patch_embeddings.projection"
    patch = cfg.patch_size
    weight = _weight(weights, f"{projection}.weight", (cfg.width, 3, patch, patch))
    bias = _weight(weights, f"{projection}.bias", (cfg.width,))
    pixels = _cast(network, pixels, trt.float16 if dtype == np.float16 else trt.float32)
    weight = np.ascontiguousarray(weight, dtype=dtype)
    bias = np.ascontiguousarray(bias, dtype=dtype)
    conv = network.add_convolution_nd(pixels, cfg.width, (patch, patch), weight, bias)
    conv.stride_nd = (patch, patch)
    patches = network.add_shuffle(conv.get_output(0))
    patches.reshape_dims = (cfg.width, cfg.grid**2)
    patches.second_transpose = (1, 0)

    special_tokens = [
        _constant(
            network,
            (1, cfg.width),
            _weight(weights, f"{name}.{token}", (1, 1, cfg.width)),
            dtype,
        )
        for token in ("cls_token", "distillation_token")
    ]
    sequence = network.add_concatenation([*special_tokens, patches.get_output(0)])
    sequence.axis = 0
    position_shape = (cfg.grid**2 + 2, cfg.width)
    position = _weight(weights, f"{name}.position_embeddings", (1, *position_shape))
    position = _constant(network, position_shape, position, dtype)
    return _sum(network, sequence.get_output(0), position)


def _classify(network, hidden, weights, cfg):
    logits = []
    for index, name in enumerate(("cls_classifier", "distillation_classifier")):
        row = network.add_slice(hidden, (index, 0), (1, cfg.width), (1, 1)).get_output(0)
        logits.append(_linear(network, row, weights, name, len(cfg.labels)))
    return _mul(network, _sum(network, *logits), _constant(network, (1, 1), 0.5))


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def serialize(weights, cfg, *, verbose: bool, dtype=np.float32, quant=None) -> bytes:
    """Serialize the engine.

    ``dtype`` is the encoder work type (float32 or float16); ``quant`` (a
    ``DeitQuantContext``, fp16 only) routes its projections through FP8 Q/DQ.
    """
    dtype = np.dtype(dtype).type
    if dtype not in (np.float32, np.float16):
        raise ValueError(f"DeiT builds float32 or float16, got {dtype}")
    if quant is not None and dtype != np.float16:
        raise ValueError("DeiT FP8 builds the float16 graph only")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(config, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            config.build_route = f"-{_DUAL_GEMM_KNOB}=off"

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, cfg.image_size, cfg.image_size))
    hidden = _embeddings(network, pixels, weights, cfg, dtype)
    for index in range(cfg.layers):
        hidden = _block(network, hidden, weights, f"deit.encoder.layer.{index}", cfg, quant)
    # The final layer norm and both classifiers run in float32 at every precision.
    hidden = _cast(network, hidden, trt.float32)
    hidden = _layer_norm(network, hidden, weights, "deit.layernorm", cfg.epsilon)
    logits = _classify(network, hidden, weights, cfg)
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("DeiT TensorRT engine build failed")
    return bytes(plan)
