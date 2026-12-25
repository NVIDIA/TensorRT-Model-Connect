# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT graphs for the UDOP encoder and cached decoder.

The graphs run in bf16 (default) or FP32 work tensors. The norm statistics and every engine
input and output stay FP32. With
``--quantization fp8`` the projections named by ``quantization.py`` run as FP8 W8A8."""

import numpy as np
import tensorrt as trt

WIDTH = 1024
HEADS = 16
HEAD_DIM = 64
LAYERS = 24
FEED_FORWARD = 4096
VOCAB = 33201
GRID = 14
PATCHES = GRID**2
IMAGE_SIZE = 224
PATCH_SIZE = 16
TEXT_CAPACITY = 512
SOURCE_CAPACITY = TEXT_CAPACITY + PATCHES
MAX_DECODE_CAPACITY = 512
EPSILON = 1e-6
# Graph precision -> TensorRT type of the work tensors.
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}
# TensorRT borrows the constant buffers until the network is serialized.
_BUFFERS = []


def _weights(value, dtype):
    """TensorRT weights of ``value`` in ``dtype`` (a NumPy type or a TensorRT type)."""
    if isinstance(dtype, trt.DataType):
        if dtype == trt.bfloat16:
            import ml_dtypes

            data = np.ascontiguousarray(np.asarray(value, dtype=np.float32), ml_dtypes.bfloat16)
            _BUFFERS.append(data)
            return data.shape, trt.Weights(trt.bfloat16, data.ctypes.data, data.size)
        dtype = trt.nptype(dtype)
    data = np.ascontiguousarray(value, dtype=dtype)
    _BUFFERS.append(data)
    return data.shape, trt.Weights(data)


def _constant(net, value, dtype=np.float32):
    return net.add_constant(*_weights(value, dtype)).get_output(0)


def _cast(net, value, dtype):
    if value.dtype == dtype:
        return value
    return net.add_cast(value, dtype).get_output(0)


def _shape(net, value, shape, *, first=None, second=None):
    layer = net.add_shuffle(value)
    if first is not None:
        layer.first_transpose = first
    layer.reshape_dims = shape
    if second is not None:
        layer.second_transpose = second
    return layer.get_output(0)


def _sum(net, lhs, rhs):
    return net.add_elementwise(lhs, rhs, trt.ElementWiseOperation.SUM).get_output(0)


def _mul(net, lhs, rhs):
    return net.add_elementwise(lhs, rhs, trt.ElementWiseOperation.PROD).get_output(0)


def _matmul(net, lhs, rhs, *, transpose=False):
    op = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
    return net.add_matrix_multiply(lhs, trt.MatrixOperation.NONE, rhs, op).get_output(0)


def _linear(net, value, weights):
    return _matmul(net, value, _constant(net, weights, value.dtype), transpose=True)


def _fp8_input(net, value, scale):
    """Quantize -> Dequantize of a GEMM input with its static per-tensor scale."""
    factor = _constant(net, [scale])
    quantized = net.add_quantize(value, factor, trt.DataType.FP8).get_output(0)
    return net.add_dequantize(quantized, factor, value.dtype).get_output(0)


def _fp8_weight(net, matrix, work):
    """FP8 weight ``[out, in]`` with one scale per output row, dequantized to ``work``."""
    from .quantization import quantize_fp8_weight

    packed, row_scale = quantize_fp8_weight(matrix)
    _BUFFERS.append(packed)
    stored = net.add_constant(
        packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
    ).get_output(0)
    dequantize = net.add_dequantize(stored, _constant(net, row_scale), work)
    dequantize.axis = 0
    return dequantize.get_output(0)


def _linears(net, value, weights, names, fp8, rows=WIDTH, columns=WIDTH):
    """Projections ``[rows, columns]`` of one input. FP8 projections run as one per-row FP8
    MatMul followed by slices: TensorRT 11.5 fails to build sibling FP8 MatMuls that share
    one Quantize/Dequantize input and have per-row weight scales."""
    matrices = [weights(name + ".weight", (rows, columns)) for name in names]
    scales = {fp8.get(name) for name in names}
    if None in scales:
        if len(scales) > 1:
            raise ValueError(f"{names} share one input and must all be FP8 or all not")
        return [_linear(net, value, matrix) for matrix in matrices]
    if len(scales) != 1:
        raise ValueError(f"{names} share one input and must share one input scale")
    merged = _matmul(
        net,
        _fp8_input(net, value, scales.pop()),
        _fp8_weight(net, np.concatenate(matrices, axis=0), value.dtype),
        transpose=True,
    )
    if len(names) == 1:
        return [merged]
    count = int(merged.shape[0])
    return [
        net.add_slice(merged, (0, index * rows), (count, rows), (1, 1)).get_output(0)
        for index in range(len(names))
    ]


def _norm(net, value, weight):
    # Every intermediate stays FP32, including the square and mean; the result has the
    # input's type.
    work = value.dtype
    value = _cast(net, value, trt.float32)
    square = _mul(net, value, value)
    mean = net.add_reduce(square, trt.ReduceOperation.AVG, 2, True).get_output(0)
    root = net.add_unary(
        _sum(net, mean, _constant(net, [[EPSILON]])), trt.UnaryOperation.SQRT
    ).get_output(0)
    normalized = net.add_elementwise(value, root, trt.ElementWiseOperation.DIV).get_output(0)
    return _cast(net, _mul(net, normalized, _constant(net, weight.reshape(1, WIDTH))), work)


def _gather(net, table, indices):
    return net.add_gather(table, indices, 0).get_output(0)


def _join(net, values, axis):
    layer = net.add_concatenation(values)
    layer.axis = axis
    return layer.get_output(0)


def _split_heads(net, rows):
    return _shape(net, rows, (1, int(rows.shape[0]), HEADS, HEAD_DIM), second=(0, 2, 1, 3))


def _output_heads(net, heads, weights, name, fp8):
    rows = _shape(net, heads, (int(heads.shape[2]), WIDTH), first=(0, 2, 1, 3))
    return _linears(net, rows, weights, [name], fp8)[0]


def _project(net, value, weights, names, fp8):
    return [_split_heads(net, rows) for rows in _linears(net, value, weights, names, fp8)]


def _attend(net, q, k, v, bias):
    # The scores, bias and Softmax use the work type. TensorRT 11.5 fails to build the bf16
    # encoder attention with an FP32 bias and Softmax ("too much shared data" in the fused
    # attention kernel).
    scores = _matmul(net, q, k, transpose=True)
    softmax = net.add_softmax(_sum(net, scores, _cast(net, bias, q.dtype)))
    softmax.axes = 8
    return _matmul(net, softmax.get_output(0), v)


def _feed_forward(net, value, weights, prefix, fp8):
    residual = value
    value = _norm(net, value, weights(prefix + "layer_norm.weight", (WIDTH,)))
    name = prefix + "DenseReluDense."
    (value,) = _linears(net, value, weights, [name + "wi"], fp8, FEED_FORWARD, WIDTH)
    value = net.add_activation(value, trt.ActivationType.RELU).get_output(0)
    (value,) = _linears(net, value, weights, [name + "wo"], fp8, WIDTH, FEED_FORWARD)
    return _sum(net, residual, value)


def _mask(net, mask, length):
    return _shape(net, mask, (1, 1, 1, length))


def _bucket_indices(relative, *, bidirectional, max_distance):
    buckets = 16 if bidirectional else 32
    magnitude = np.abs(relative) if bidirectional else np.maximum(-relative, 0)
    exact = buckets // 2
    large = exact + (
        np.log(np.maximum(magnitude, exact).astype(np.float32) / exact)
        / np.float32(np.log(max_distance / exact))
        * (buckets - exact)
    ).astype(np.int32)
    result = np.where(magnitude < exact, magnitude, np.minimum(large, buckets - 1))
    if bidirectional:
        result = result + (relative > 0) * buckets
    return result.astype(np.int32)


def _relative_bias(net, table, indices, q_len, k_len):
    values = _gather(net, _constant(net, table), indices)
    return _shape(net, values, (1, q_len, k_len, HEADS), second=(0, 3, 1, 2))


def _builder(verbose):
    _BUFFERS.clear()
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    return builder, network, config


def _serialize(builder, net, config, label, outputs):
    for name, tensor in outputs.items():
        tensor.name = name
        net.mark_output(tensor)
    serialized = builder.build_serialized_network(net, config)
    _BUFFERS.clear()
    if serialized is None:
        raise RuntimeError(f"UDOP {label} engine build failed")
    return bytes(serialized)


def _encoder_embedding(net, weights, pixels, token_ids, patch_ids, cells, work):
    proj = net.add_convolution_nd(
        _cast(net, pixels, work),
        WIDTH,
        (PATCH_SIZE, PATCH_SIZE),
        _weights(weights("patch_embed.proj.weight", (WIDTH, 3, PATCH_SIZE, PATCH_SIZE)), work)[1],
        _weights(weights("patch_embed.proj.bias", (WIDTH,)), work)[1],
    )
    proj.stride_nd = (PATCH_SIZE, PATCH_SIZE)
    patch_rows = _shape(net, proj.get_output(0), (WIDTH, PATCHES), second=(1, 0))
    zero = _constant(net, np.zeros((1, WIDTH), dtype=np.float32), work)
    text_table = _join(
        net, [_constant(net, weights("shared.weight", (VOCAB, WIDTH)), work), zero], 0
    )
    patch_table = _join(net, [patch_rows, zero], 0)
    hidden = _sum(net, _gather(net, text_table, token_ids), _gather(net, patch_table, patch_ids))
    position = []
    for column, axis in enumerate("xyxy"):
        indices = net.add_slice(cells, (column, 0), (1, SOURCE_CAPACITY), (1, 1)).get_output(0)
        table = weights(
            f"encoder.cell_2d_embedding.{axis}_position_embeddings.weight", (1024, WIDTH)
        )
        embedded = _gather(
            net, _constant(net, table, work), _shape(net, indices, (SOURCE_CAPACITY,))
        )
        position.append(embedded)
    cells = _sum(net, _sum(net, _sum(net, position[0], position[1]), position[2]), position[3])
    return _sum(net, hidden, cells)


def build_encoder(weights, verbose, precision="fp32", fp8=None):
    work = WORK_TYPES[precision]
    fp8 = fp8 or {}
    builder, net, config = _builder(verbose)
    length = SOURCE_CAPACITY
    pixels = net.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    token_ids = net.add_input("source_ids", trt.int32, (length,))
    patch_ids = net.add_input("patch_ids", trt.int32, (length,))
    cells = net.add_input("cells", trt.int32, (4, length))
    h_bias = net.add_input("horizontal", trt.int32, (length, length))
    v_bias = net.add_input("vertical", trt.int32, (length, length))
    source_mask = net.add_input("source_mask", trt.float32, (length,))
    hidden = _encoder_embedding(net, weights, pixels, token_ids, patch_ids, cells, work)
    positions = np.arange(length, dtype=np.int32)
    buckets = _bucket_indices(
        positions[None, :] - positions[:, None], bidirectional=True, max_distance=128
    )
    bias = _relative_bias(
        net,
        weights(
            "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", (32, HEADS)
        ),
        _constant(net, buckets, np.int32),
        length,
        length,
    )
    for index, indices in enumerate((h_bias, v_bias), start=1):
        table = weights(
            f"encoder.relative_bias.biases.{index}.relative_attention_bias.weight", (32, HEADS)
        )
        bias = _sum(net, bias, _relative_bias(net, table, indices, length, length))
    bias = _sum(net, bias, _mask(net, source_mask, length))
    for layer in range(LAYERS):
        prefix = f"encoder.block.{layer}.layer."
        value = _norm(net, hidden, weights(prefix + "0.layer_norm.weight", (WIDTH,)))
        name = prefix + "0.SelfAttention."
        q, k, v = _project(net, value, weights, [name + kind for kind in "qkv"], fp8)
        hidden = _sum(
            net, hidden, _output_heads(net, _attend(net, q, k, v, bias), weights, name + "o", fp8)
        )
        hidden = _feed_forward(net, hidden, weights, prefix + "1.", fp8)
    hidden = _norm(net, hidden, weights("encoder.final_layer_norm.weight", (WIDTH,)))
    # The decoder's cross-attention keys and values of every layer, in one group.
    names = [
        f"decoder.block.{index}.layer.1.EncDecAttention.{kind}"
        for kind in "kv"
        for index in range(LAYERS)
    ]
    projections = _project(net, hidden, weights, names, fp8)
    outputs = {
        "cross_key": _cast(net, _join(net, projections[:LAYERS], 0), trt.float32),
        "cross_value": _cast(net, _join(net, projections[LAYERS:], 0), trt.float32),
    }
    return _serialize(builder, net, config, "encoder", outputs)


def _cache_layer(net, buffer, layer):
    shape = tuple(buffer.shape)
    return net.add_slice(buffer, (layer, 0, 0, 0), (1, *shape[1:]), (1, 1, 1, 1)).get_output(0)


def _decoder_bias(net, position, capacity, weights):
    positions = np.arange(capacity, dtype=np.int32)
    buckets = _bucket_indices(
        positions[None, :] - positions[:, None], bidirectional=False, max_distance=128
    )
    # The final column represents this token's own key, independent of position.
    buckets = np.pad(buckets, ((0, 0), (0, 1)))
    table = weights(
        "decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight", (32, HEADS)
    )
    row = _gather(net, _constant(net, buckets, np.int32), position)
    bias = _relative_bias(net, table, row, 1, capacity + 1)
    past = _constant(net, positions.reshape(1, 1, 1, capacity), np.int32)
    valid = net.add_elementwise(
        past, _shape(net, position, (1, 1, 1, 1)), trt.ElementWiseOperation.LESS
    ).get_output(0)
    zero = _constant(net, [[[[0.0]]]])
    blocked = _constant(net, [[[[-np.inf]]]])
    mask = net.add_select(valid, zero, blocked).get_output(0)
    return _sum(net, bias, _join(net, [mask, zero], 3))


def build_decoder(weights, capacity, verbose, precision="fp32", fp8=None):
    work = WORK_TYPES[precision]
    fp8 = fp8 or {}
    builder, net, config = _builder(verbose)
    token = net.add_input("token_id", trt.int32, (1,))
    position = net.add_input("position", trt.int32, (1,))
    source_mask = net.add_input("source_mask", trt.float32, (SOURCE_CAPACITY,))
    cross_bias = _mask(net, source_mask, SOURCE_CAPACITY)
    cross_shape = (LAYERS, HEADS, SOURCE_CAPACITY, HEAD_DIM)
    cross_key, cross_value, cache_key, cache_value = (
        _cast(net, net.add_input(name, trt.float32, shape), work)
        for name, shape in (
            ("cross_key", cross_shape),
            ("cross_value", cross_shape),
            ("cache_key", (LAYERS, HEADS, capacity, HEAD_DIM)),
            ("cache_value", (LAYERS, HEADS, capacity, HEAD_DIM)),
        )
    )
    self_bias = _decoder_bias(net, position, capacity, weights)
    embedding = _constant(net, weights("shared.weight", (VOCAB, WIDTH)), work)
    hidden = _gather(net, embedding, token)
    keys, values = [], []
    for layer in range(LAYERS):
        prefix = f"decoder.block.{layer}.layer."
        normed = _norm(net, hidden, weights(prefix + "0.layer_norm.weight", (WIDTH,)))
        self_name = prefix + "0.SelfAttention."
        q, k, v = _project(net, normed, weights, [self_name + kind for kind in "qkv"], fp8)
        keys.append(k)
        values.append(v)
        all_k = _join(net, [_cache_layer(net, cache_key, layer), k], 2)
        all_v = _join(net, [_cache_layer(net, cache_value, layer), v], 2)
        hidden = _sum(
            net,
            hidden,
            _output_heads(
                net, _attend(net, q, all_k, all_v, self_bias), weights, self_name + "o", fp8
            ),
        )
        normed = _norm(net, hidden, weights(prefix + "1.layer_norm.weight", (WIDTH,)))
        cross_name = prefix + "1.EncDecAttention."
        (query,) = _project(net, normed, weights, [cross_name + "q"], fp8)
        cross = _attend(
            net,
            query,
            _cache_layer(net, cross_key, layer),
            _cache_layer(net, cross_value, layer),
            cross_bias,
        )
        hidden = _sum(net, hidden, _output_heads(net, cross, weights, cross_name + "o", fp8))
        hidden = _feed_forward(net, hidden, weights, prefix + "2.", fp8)
    scales = _constant(net, [[WIDTH**-0.5]], work)
    hidden = _mul(
        net, _norm(net, hidden, weights("decoder.final_layer_norm.weight", (WIDTH,))), scales
    )
    return _serialize(
        builder,
        net,
        config,
        "decoder",
        {
            "logits": _cast(net, _matmul(net, hidden, embedding, transpose=True), trt.float32),
            "new_key": _cast(net, _join(net, keys, 0), trt.float32),
            "new_value": _cast(net, _join(net, values, 0), trt.float32),
        },
    )
