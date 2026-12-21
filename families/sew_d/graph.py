# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed SEW-D inference graph for one unpadded utterance.

The graph computes in fp16 (default) or fp32. Constants follow the type of the
tensor they meet, so the fp32 graph is the same as before fp16 existed. In fp16
every normalization takes its statistics and affine term in fp32, and the engine
still reads fp32 audio and writes fp32 logits.
"""

import numpy as np
import tensorrt as trt

from . import config as c


_TYPES = {"fp32": trt.float32, "fp16": trt.float16}


def _numpy_type(tensor):
    return np.float16 if tensor.dtype == trt.float16 else np.float32


def _constant(net, values, dtype=np.float32):
    data = np.ascontiguousarray(values, dtype=dtype)
    return net.add_constant(data.shape, data).get_output(0)


def _like(net, values, tensor):
    """Constant in the type of ``tensor``: fp16 next to fp16, fp32 otherwise."""
    return _constant(net, values, _numpy_type(tensor))


def _cast(net, tensor, dtype):
    if tensor.dtype == dtype:
        return tensor
    return net.add_cast(tensor, dtype).get_output(0)


def _binary(net, left, right, operation):
    return net.add_elementwise(left, right, operation).get_output(0)


def _sum(net, left, right):
    return _binary(net, left, right, trt.ElementWiseOperation.SUM)


def _scale(net, value, scale):
    operand = _like(net, np.full((1,) * len(value.shape), scale), value)
    return _binary(net, value, operand, trt.ElementWiseOperation.PROD)


def _matmul(net, left, right, *, transpose=False):
    operation = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
    return net.add_matrix_multiply(left, trt.MatrixOperation.NONE, right, operation).get_output(0)


def _linear(net, tensor, weights, name, quant=None, short=None):
    if quant is not None and quant.should_quantize(short):
        product = quant.matmul(net, tensor, weights[name + ".weight"], short)
    else:
        weight = _like(net, weights[name + ".weight"], tensor)
        product = _matmul(net, tensor, weight, transpose=True)
    return _sum(net, product, _like(net, weights[name + ".bias"][None, :], tensor))


def _norm(net, value, weights, name, eps, axis, affine_axis):
    # fp16 inputs take their statistics in fp32: the first feature norm averages
    # over every waveform frame of the clip.
    source = value.dtype
    value = _cast(net, value, trt.float32)
    rank = len(value.shape)
    mean = net.add_reduce(value, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)
    centered = _binary(net, value, mean, trt.ElementWiseOperation.SUB)
    square = _binary(net, centered, centered, trt.ElementWiseOperation.PROD)
    variance = net.add_reduce(square, trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)
    shifted = _sum(net, variance, _constant(net, np.full((1,) * rank, eps)))
    deviation = net.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
    normalized = _binary(net, centered, deviation, trt.ElementWiseOperation.DIV)
    shape = [1] * rank
    shape[affine_axis] = -1
    gamma = _constant(net, weights[name + ".weight"].reshape(shape))
    beta = _constant(net, weights[name + ".bias"].reshape(shape))
    output = _sum(net, _binary(net, normalized, gamma, trt.ElementWiseOperation.PROD), beta)
    return _cast(net, output, source)


def _conv(net, tensor, weight, stride, *, padding=0, groups=1, bias=None):
    out_channels, _, kernel = weight.shape
    dtype = _numpy_type(tensor)
    kernel_values = np.ascontiguousarray(weight[:, :, None, :], dtype=dtype)
    bias_values = None if bias is None else np.ascontiguousarray(bias, dtype=dtype)
    layer = net.add_convolution_nd(
        tensor,
        out_channels,
        (1, kernel),
        trt.Weights(kernel_values),
        trt.Weights(bias_values) if bias_values is not None else trt.Weights(),
    )
    layer.stride_nd = (1, stride)
    layer.padding_nd = (0, padding)
    layer.num_groups = groups
    return layer.get_output(0)


def _gelu(net, tensor):
    return net.add_activation(tensor, trt.ActivationType.GELU_ERF).get_output(0)


def _reshape(net, tensor, shape, *, before=None, after=None):
    layer = net.add_shuffle(tensor)
    if before is not None:
        layer.first_transpose = before
    layer.reshape_dims = shape
    if after is not None:
        layer.second_transpose = after
    return layer.get_output(0)


def _rows(net, tensor, width):
    return _reshape(net, tensor, (-1, width), before=(0, 3, 1, 2))


def _features(net, audio, weights, feature_eps):
    value = audio
    for index, stride in enumerate(c.CONV_STRIDES):
        prefix = f"sew_d.feature_extractor.conv_layers.{index}."
        value = _conv(net, value, weights[prefix + "conv.weight"], stride)
        if index == 0:
            value = _norm(net, value, weights, prefix + "layer_norm", 1e-5, 3, 1)
        value = _gelu(net, value)
    rows = _rows(net, value, c.CONV_WIDTHS[-1])
    rows = _norm(net, rows, weights, c.FEATURE_NORM, feature_eps, 1, 1)
    return _linear(net, rows, weights, c.FEATURE_PROJECTION)


def _squeeze(net, projected, weights):
    channels = _reshape(net, projected, (1, c.WIDTH, 1, -1), before=(1, 0))
    pooling = net.add_pooling_nd(channels, trt.PoolingType.AVERAGE, (1, c.SQUEEZE))
    pooling.stride_nd = (1, c.SQUEEZE)
    pooled = pooling.get_output(0)
    kernel = c.weight_normed_kernel(
        weights[c.POSITION + "weight_g"], weights[c.POSITION + "weight_v"]
    )
    position = _conv(
        net,
        channels,
        kernel,
        c.SQUEEZE,
        padding=c.POSITION_KERNEL // 2,
        groups=c.POSITION_GROUPS,
        bias=weights[c.POSITION + "bias"],
    )
    # With an odd input length the convolution has one more frame than pooling.
    crop = net.add_slice(position, (0, 0, 0, 0), (1, c.WIDTH, 1, 1), (1, 1, 1, 1))
    crop.set_input(2, net.add_shape(pooled).get_output(0))
    return _rows(net, _sum(net, pooled, _gelu(net, crop.get_output(0))), c.WIDTH)


def _index_windows(net, rows, max_samples):
    length = c.feature_frames(max_samples) // c.SQUEEZE
    indices = c.relative_indices(length, c.POSITION_BUCKETS, c.MAX_POSITION)
    time = net.add_gather(
        net.add_shape(rows).get_output(0),
        _constant(net, [0], np.int32),
        0,
    ).get_output(0)
    time = net.add_cast(time, trt.int32).get_output(0)
    size = net.add_concatenation([_constant(net, [c.HEADS], np.int32), time, time]).get_output(0)
    result = []
    # The position-to-content term gathers over (key, query) before transposing.
    for matrix in (indices, indices.T):
        source = _constant(net, matrix[None, :, :], np.int32)
        crop = net.add_slice(source, (0, 0, 0), (c.HEADS, 1, 1), (0, 1, 1))
        crop.set_input(2, size)
        result.append(crop.get_output(0))
    return result


def _attention(net, hidden, relative, indices, weights, stem, quant, layer):
    def projection(value, name, short=None):
        projected = _linear(net, value, weights, stem + name + "_proj", quant, short)
        return _reshape(net, projected, (-1, c.HEADS, c.WIDTH // c.HEADS), after=(1, 0, 2))

    def gather(scores, index):
        layer = net.add_gather_v2(scores, index, trt.GatherMode.ELEMENT)
        layer.axis = 2
        return layer.get_output(0)

    scale = (3 * (c.WIDTH // c.HEADS)) ** -0.5
    query = projection(hidden, "query", f"layer.{layer}.q")
    key = projection(hidden, "key", f"layer.{layer}.k")
    value = projection(hidden, "value", f"layer.{layer}.v")
    # The relative embeddings are a constant: these projections fold at build time.
    position_key = projection(relative, "key")
    position_query = projection(relative, "query")
    scores = _matmul(net, query, _scale(net, key, scale), transpose=True)
    c2p = gather(_matmul(net, query, position_key, transpose=True), indices[0])
    p2c = gather(_matmul(net, key, position_query, transpose=True), indices[1])
    transpose = net.add_shuffle(p2c)
    transpose.first_transpose = (0, 2, 1)
    scores = _sum(net, scores, _scale(net, _sum(net, c2p, transpose.get_output(0)), scale))
    softmax = net.add_softmax(scores)
    softmax.axes = 1 << 2
    context = _matmul(net, softmax.get_output(0), value)
    return _reshape(net, context, (-1, c.WIDTH), before=(1, 0, 2))


def _encoder(net, hidden, weights, eps, max_samples, quant):
    indices = _index_windows(net, hidden, max_samples)
    relative = _constant(net, weights[c.ENCODER + "rel_embeddings.weight"])
    relative = _norm(net, relative, weights, c.ENCODER + "LayerNorm", eps, 1, 1)
    relative = _cast(net, relative, hidden.dtype)
    for index in range(c.LAYERS):
        stem = f"{c.ENCODER}layer.{index}."
        attended = _attention(
            net, hidden, relative, indices, weights, stem + "attention.self.", quant, index
        )
        attended = _linear(
            net, attended, weights, stem + "attention.output.dense", quant, f"layer.{index}.o"
        )
        hidden = _norm(
            net,
            _sum(net, hidden, attended),
            weights,
            stem + "attention.output.LayerNorm",
            eps,
            1,
            1,
        )
        inner = _gelu(
            net,
            _linear(net, hidden, weights, stem + "intermediate.dense", quant, f"layer.{index}.fc1"),
        )
        update = _linear(net, inner, weights, stem + "output.dense", quant, f"layer.{index}.fc2")
        hidden = _norm(
            net, _sum(net, hidden, update), weights, stem + "output.LayerNorm", eps, 1, 1
        )
    return hidden


def _upsample(net, hidden, projected, weights):
    expanded = _gelu(net, _linear(net, hidden, weights, c.UPSAMPLE))
    expanded = _reshape(net, expanded, (-1, c.WIDTH))
    # An odd input frame count leaves one zero hidden row before the CTC bias.
    pad = net.add_slice(expanded, (0, 0), (1, c.WIDTH), (1, 1))
    pad.mode = trt.SampleMode.FILL
    pad.set_input(2, net.add_shape(projected).get_output(0))
    pad.set_input(4, _constant(net, np.asarray(0.0), _numpy_type(expanded)))
    return _linear(net, pad.get_output(0), weights, "lm_head")


def build_engine(weights, eps, feature_eps, max_samples, *, verbose, precision="fp16", quant=None):
    if precision not in _TYPES:
        raise NotImplementedError(f"SEW-D builds fp16 or fp32, not {precision}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    if quant is not None:
        quant.configure(options)

    audio = network.add_input("audio", trt.float32, (1, 1, 1, -1))
    compute = _cast(network, audio, _TYPES[precision])
    projected = _features(network, compute, weights, feature_eps)
    hidden = _encoder(
        network, _squeeze(network, projected, weights), weights, eps, max_samples, quant
    )
    output = _cast(network, _upsample(network, hidden, projected, weights), trt.float32)
    output.name = "logits"
    network.mark_output(output)

    profile = builder.create_optimization_profile()
    profile.set_shape(
        "audio",
        (1, 1, 1, c.MIN_SAMPLES),
        (1, 1, 1, min(c.OPT_SAMPLES, max_samples)),
        (1, 1, 1, max_samples),
    )
    options.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("SEW-D TensorRT engine build failed")
    return bytes(plan)
