# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed DiT Base encoder and image-classification head.

The encoder runs in the work precision: float16 (the default) or float32. The
engine input and the logits stay float32 at both precisions. Layer-norm
statistics, the patch-token mean, the pooler layer norm and the classifier
are float32 at both precisions.
"""

import math

import numpy as np
import tensorrt as trt

from .config import HEADS, IMAGE_SIZE, LAYERS, PATCH_COUNT, PATCH_SIZE, WIDTH


def _constant(network, data, dtype=np.float32):
    array = np.ascontiguousarray(data, dtype=dtype)
    return network.add_constant(array.shape, array).get_output(0)


def _cast(network, source, dtype):
    if source.dtype == dtype:
        return source
    return network.add_cast(source, dtype).get_output(0)


def _add(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.SUM).get_output(0)


def _multiply(network, left, right):
    return network.add_elementwise(left, right, trt.ElementWiseOperation.PROD).get_output(0)


def _linear(network, source, weights, name, dtype, *, bias=True, quant=None):
    """``source @ weight.T (+ bias)``; FP8 when the quantization context names ``name``."""
    projected = None if quant is None else quant.matmul(network, source, name)
    if projected is None:
        projected = network.add_matrix_multiply(
            source,
            trt.MatrixOperation.NONE,
            _constant(network, weights[f"{name}.weight"], dtype),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
    if bias:
        projected = _add(
            network, projected, _constant(network, weights[f"{name}.bias"][None, :], dtype)
        )
    return projected


def _layer_norm(network, source, weights, name, eps):
    """Layer norm with float32 statistics; the output keeps the input type."""
    layer = network.add_normalization(
        _cast(network, source, trt.float32),
        _constant(network, weights[f"{name}.weight"][None, :]),
        _constant(network, weights[f"{name}.bias"][None, :]),
        1 << 1,
    )
    layer.epsilon = eps
    return _cast(network, layer.get_output(0), source.dtype)


def _gelu(network, source, dtype):
    scaled = _multiply(network, source, _constant(network, [[1 / math.sqrt(2)]], dtype))
    erf = network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
    gate = _add(network, erf, _constant(network, [[1.0]], dtype))
    half = _multiply(network, source, _constant(network, [[0.5]], dtype))
    return _multiply(network, half, gate)


def _attention(network, source, weights, block, dtype, quant):
    tokens = PATCH_COUNT + 1
    head_dim = WIDTH // HEADS
    projections = []
    for name in ("query", "key", "value"):
        projection = _linear(
            network,
            source,
            weights,
            f"{block}.attention.attention.{name}",
            dtype,
            bias=name != "key",
            quant=quant,
        )
        # Rank-4 [1, heads, tokens, head_dim] operands: with rank-3 [heads, tokens,
        # head_dim] operands the fp16 engine of this checkpoint agrees with the
        # reference on only 17 of 100 documents on TensorRT 11.5 (float32 is fine).
        shuffle = network.add_shuffle(projection)
        shuffle.reshape_dims = (1, tokens, HEADS, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        projections.append(shuffle.get_output(0))
    query, key, value = projections
    scale = _constant(network, [[[[1 / math.sqrt(head_dim)]]]], dtype)
    query = _multiply(network, query, scale)
    scores = network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    probabilities = network.add_softmax(scores)
    probabilities.axes = 1 << 3
    context = network.add_matrix_multiply(
        probabilities.get_output(0), trt.MatrixOperation.NONE, value, trt.MatrixOperation.NONE
    ).get_output(0)
    merged = network.add_shuffle(context)
    merged.first_transpose = (0, 2, 1, 3)
    merged.reshape_dims = (tokens, WIDTH)
    output = f"{block}.attention.output.dense"
    return _linear(network, merged.get_output(0), weights, output, dtype, quant=quant)


def _embed(network, pixels, weights, dtype):
    """Patch embedding in float32 at every precision, cast to the work type at the end.

    An fp16 patch convolution moves the fp16 logits up to 0.35 away from the
    reference on 100 documents, a float32 one 0.04, for about 4% of the call.
    """
    projection = "beit.embeddings.patch_embeddings.projection"
    patches = network.add_convolution_nd(
        pixels,
        WIDTH,
        (PATCH_SIZE, PATCH_SIZE),
        trt.Weights(weights[f"{projection}.weight"]),
        trt.Weights(weights[f"{projection}.bias"]),
    )
    patches.stride_nd = (PATCH_SIZE, PATCH_SIZE)
    rows = network.add_shuffle(patches.get_output(0))
    rows.reshape_dims = (WIDTH, PATCH_COUNT)
    rows.second_transpose = (1, 0)
    cls = _constant(network, weights["beit.embeddings.cls_token"][0])
    tokens = network.add_concatenation([cls, rows.get_output(0)])
    tokens.axis = 0
    hidden = _add(
        network,
        tokens.get_output(0),
        _constant(network, weights["beit.embeddings.position_embeddings"][0]),
    )
    return _cast(network, hidden, trt.float16 if dtype == np.float16 else trt.float32)


def _encode(network, hidden, weights, eps, dtype, quant):
    for index in range(LAYERS):
        block = f"beit.encoder.layer.{index}"
        attn_input = _layer_norm(network, hidden, weights, f"{block}.layernorm_before", eps)
        branch = _attention(network, attn_input, weights, block, dtype, quant)
        scale = _constant(network, weights[f"{block}.lambda_1"][None, :], dtype)
        hidden = _add(network, hidden, _multiply(network, branch, scale))
        mlp_input = _layer_norm(network, hidden, weights, f"{block}.layernorm_after", eps)
        intermediate = _linear(
            network, mlp_input, weights, f"{block}.intermediate.dense", dtype, quant=quant
        )
        branch = _linear(
            network,
            _gelu(network, intermediate, dtype),
            weights,
            f"{block}.output.dense",
            dtype,
            quant=quant,
        )
        scale = _constant(network, weights[f"{block}.lambda_2"][None, :], dtype)
        hidden = _add(network, hidden, _multiply(network, branch, scale))
    return hidden


_DUAL_GEMM_KNOB = "peep:match_dual_gemm"


def build_engine(config, weights, verbose, dtype=np.float32, quant=None):
    """Serialize the engine.

    ``dtype`` is the encoder work type (float32 or float16); ``quant`` (a
    ``BeitQuantContext``, fp16 only) routes its projections through FP8 Q/DQ.
    """
    dtype = np.dtype(dtype).type
    if dtype not in (np.float32, np.float16):
        raise ValueError(f"BEiT builds float32 or float16, got {dtype}")
    if quant is not None and dtype != np.float16:
        raise ValueError("BEiT FP8 builds the float16 graph only")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        if _DUAL_GEMM_KNOB in getattr(builder_config, "all_build_routes", ""):
            # TensorRT's fused dual-GEMM kernel fails to compile with scalar-scale FP8.
            builder_config.build_route = f"-{_DUAL_GEMM_KNOB}=off"
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    hidden = _embed(network, pixels, weights, dtype)
    hidden = _encode(network, hidden, weights, config.eps, dtype, quant)
    # The classifier pools only patch rows, then normalizes the pooled vector. The
    # mean, the pooler layer norm and the classifier run in float32 at every precision.
    hidden = _cast(network, hidden, trt.float32)
    patches = network.add_slice(hidden, (1, 0), (PATCH_COUNT, WIDTH), (1, 1)).get_output(0)
    pooled = network.add_reduce(patches, trt.ReduceOperation.AVG, 1, True).get_output(0)
    normalized = _layer_norm(network, pooled, weights, "beit.pooler.layernorm", config.eps)
    logits = _linear(network, normalized, weights, "classifier", np.float32)
    if tuple(logits.shape) != (1, len(config.labels)) or logits.dtype != trt.float32:
        raise RuntimeError("BEiT graph returned unexpected classifier I/O")
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("BEiT engine build failed")
    return bytes(plan)
