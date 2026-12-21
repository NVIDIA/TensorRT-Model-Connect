# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT operations for LLaVA-NeXT."""

import numpy as np
import tensorrt as trt


def cast(net, value, dtype):
    return value if value.dtype == dtype else net.add_cast(value, dtype).get_output(0)


def f32(net, value):
    return cast(net, value, trt.float32)


def f16(net, value):
    return cast(net, value, trt.float16)


def constant(net, value, dtype=None, shape=None):
    value = np.ascontiguousarray(value, dtype=dtype)
    return net.add_constant(value.shape if shape is None else shape, value).get_output(0)


def reshape(net, value, shape, *, transpose=None):
    layer = net.add_shuffle(value)
    layer.reshape_dims = shape
    if transpose is not None:
        layer.second_transpose = transpose
    return layer.get_output(0)


def permute(net, value, axes):
    layer = net.add_shuffle(value)
    layer.first_transpose = axes
    return layer.get_output(0)


def join(net, values, axis):
    layer = net.add_concatenation(values)
    layer.axis = axis
    return layer.get_output(0)


def add(net, x, y):
    return net.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)


def mul(net, x, y):
    return net.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)


def activate(net, x, kind):
    return net.add_activation(x, kind).get_output(0)


def matmul(net, x, y, *, transpose=False):
    rhs_op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
    return net.add_matrix_multiply(
        f32(net, x), trt.MatrixOperation.NONE, f32(net, y), rhs_op
    ).get_output(0)


def project(net, x, weight, bias=None, *, output=trt.float16):
    """``x @ weight.T`` as an FP16 GEMM (FP32 accumulation); the bias is added in FP32."""
    value = net.add_matrix_multiply(
        f16(net, x), trt.MatrixOperation.NONE, constant(net, weight), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    if bias is not None:
        value = add(net, f32(net, value), f32(net, constant(net, bias, shape=(1, bias.size))))
    return cast(net, value, output)


def project_fp32(net, x, weight):
    """``x @ weight.T`` with FP32 operands and result, for logits beyond the FP16 range."""
    return matmul(net, x, constant(net, weight), transpose=True)


def rms_norm(net, x, weight, epsilon):
    operand = f32(net, x)
    square = mul(net, operand, operand)
    mean = net.add_reduce(square, trt.ReduceOperation.AVG, 2, True).get_output(0)
    variance = add(net, mean, constant(net, [[epsilon]], np.float32))
    std = net.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
    inverse = net.add_unary(std, trt.UnaryOperation.RECIP).get_output(0)
    normalized = f16(net, mul(net, operand, inverse))
    return mul(net, normalized, constant(net, weight, shape=(1, weight.size)))


def swiglu(net, x, gate_weight, up_weight, down_weight, *, projector=None):
    """SwiGLU MLP; ``projector(net, x, weight, output)`` replaces ``project`` when given."""
    projector = projector or (lambda net, x, weight, output: project(net, x, weight, output=output))
    gate = projector(net, x, gate_weight, trt.float32)
    up = projector(net, x, up_weight, trt.float32)
    silu = mul(net, gate, activate(net, gate, trt.ActivationType.SIGMOID))
    return projector(net, mul(net, silu, up), down_weight, trt.float16)


def layer_norm(net, x, gamma, beta, epsilon):
    layer = net.add_normalization(
        f32(net, x),
        constant(net, gamma, np.float32, (1, gamma.size)),
        constant(net, beta, np.float32, (1, beta.size)),
        2,
    )
    layer.epsilon = epsilon
    return f16(net, layer.get_output(0))


def attention(net, q, k, v, head_dim, mask=None):
    rank = len(q.shape)
    scale = constant(net, [head_dim**-0.5], np.float32, (1,) * rank)
    logits = matmul(net, mul(net, f32(net, q), scale), k, transpose=True)
    if mask is not None:
        logits = add(net, logits, mask)
    scores = net.add_softmax(logits)
    scores.axes = 1 << (rank - 1)
    return f16(net, matmul(net, scores.get_output(0), v))


def network_builder(verbose):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.max_aux_streams = 0
    return logger, builder, network, options


def serialize(builder, net, options, label):
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError(f"Failed to build LLaVA-NeXT {label} engine")
    return bytes(plan)
