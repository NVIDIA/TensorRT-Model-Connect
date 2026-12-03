# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FP32 MPT decoder. Each launch emits the last token's logits."""

import numpy as np

from .config import attention_constants


def build_engine(config, weights, context, *, verbose=False):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    token_ids = network.add_input("token_ids", trt.int32, (-1,))
    profile = builder.create_optimization_profile()
    profile.set_shape("token_ids", (1,), (min(32, context),), (context,))
    if options.add_optimization_profile(profile) != 0:
        raise RuntimeError("Cannot register the MPT token profile")

    # Keep constant storage alive until TensorRT has serialized the network.
    constants = []

    def constant(values):
        values = np.ascontiguousarray(values)
        constants.append(values)
        return network.add_constant(values.shape, values).get_output(0)

    def binary(lhs, rhs, operation):
        return network.add_elementwise(lhs, rhs, operation).get_output(0)

    def reshape(tensor, shape, permutation=None):
        result = network.add_shuffle(tensor)
        result.reshape_dims = shape
        if permutation is not None:
            result.second_transpose = trt.Permutation(permutation)
        return result.get_output(0)

    def matmul(lhs, rhs, transpose=False):
        return network.add_matrix_multiply(
            lhs,
            trt.MatrixOperation.NONE,
            rhs,
            trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE,
        ).get_output(0)

    zeros = constant(np.zeros((1, config.width), dtype=np.float32))

    def normalize(tensor, name):
        scale = constant(weights[name][None, :])
        layer = network.add_normalization_v2(tensor, scale, zeros, 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    embedding = constant(weights["transformer.wte.weight"])
    hidden = network.add_gather(embedding, token_ids, 0).get_output(0)
    length = network.add_shape(token_ids).get_output(0)
    distances, slopes = attention_constants(config, context)
    one = constant(np.array([1], dtype=np.int64))
    bias_shape = network.add_concatenation([one, length, length])
    bias_shape.axis = 0
    distance = network.add_slice(constant(distances), (0, 0, 0), (1, 1, 1), (1, 1, 1))
    distance.set_input(2, bias_shape.get_output(0))
    bias = binary(distance.get_output(0), constant(slopes), trt.ElementWiseOperation.PROD)
    head_width = config.width // config.heads
    scale = constant(np.full((1, 1, 1), head_width**-0.5, dtype=np.float32))
    add = trt.ElementWiseOperation.SUM
    mul = trt.ElementWiseOperation.PROD

    for index in range(config.layers):
        prefix = f"transformer.blocks.{index}."
        norm = normalize(hidden, prefix + "norm_1.weight")
        # MPT stores the fused projection as three contiguous Q, K, V matrices.
        qkv = weights[prefix + "attn.Wqkv.weight"]
        q, k, v = (
            reshape(
                matmul(norm, constant(part), transpose=True),
                (-1, config.heads, head_width),
                (1, 0, 2),
            )
            for part in np.split(qkv, 3, axis=0)
        )
        scores = binary(binary(matmul(q, k, transpose=True), scale, mul), bias, add)
        probabilities = network.add_softmax(scores)
        probabilities.axes = 1 << 2
        context_heads = matmul(probabilities.get_output(0), v)
        context_rows = network.add_shuffle(context_heads)
        context_rows.first_transpose = trt.Permutation((1, 0, 2))
        context_rows.reshape_dims = (-1, config.width)
        projection = matmul(
            context_rows.get_output(0),
            constant(weights[prefix + "attn.out_proj.weight"]),
            transpose=True,
        )
        hidden = binary(hidden, projection, add)
        norm = normalize(hidden, prefix + "norm_2.weight")
        up = matmul(norm, constant(weights[prefix + "ffn.up_proj.weight"]), transpose=True)
        activated = network.add_activation(up, trt.ActivationType.GELU_ERF).get_output(0)
        down = matmul(activated, constant(weights[prefix + "ffn.down_proj.weight"]), transpose=True)
        hidden = binary(hidden, down, add)

    final_position = binary(length, one, trt.ElementWiseOperation.SUB)
    final_row = network.add_gather(hidden, final_position, 0).get_output(0)
    logits = matmul(normalize(final_row, "transformer.norm_f.weight"), embedding, transpose=True)
    logits.name = "logits"
    if tuple(logits.shape) != (1, config.vocabulary) or logits.dtype != trt.float32:
        raise RuntimeError("MPT TensorRT graph did not produce one FP32 logits row")
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the MPT decoder")
    return bytes(plan)
