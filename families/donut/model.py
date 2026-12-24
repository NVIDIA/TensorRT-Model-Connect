# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a strongly typed Donut-Swin image classification engine (fp16 or FP32)."""

import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from . import config
from .window import relative_position_index, shift_mask

PRECISIONS = ("fp16", "fp32")


def _output(layer, operation):
    if layer is None:
        raise RuntimeError(f"TensorRT rejected Donut {operation}")
    return layer.get_output(0)


class _Graph:
    def __init__(self, trt, network, state, work_dtype=np.float32, quant_ctx=None):
        self.trt = trt
        self.net = network
        self.state = state
        self.retained = []
        self.used = set()
        # Floating-point constants and activations use the work type (fp16 or FP32).
        self.work_dtype = np.dtype(work_dtype)
        # Projections named by the FP8 context run as FP8 GEMMs (see quantization.py).
        self.quant_ctx = quant_ctx

    def weight(self, key, shape, *, dtype=np.float32):
        value = self.state.get(key)
        if value is None or value.shape != shape or value.dtype != dtype:
            raise ValueError(f"Donut expected {np.dtype(dtype).name} tensor {key} with shape {shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"Donut weight {key} contains nonfinite values")
        self.used.add(key)
        return value

    def validate_complete(self):
        unused = sorted(self.state.keys() - self.used)
        if unused:
            raise ValueError(f"Donut has unmapped checkpoint tensors: {', '.join(unused)}")

    def weights(self, values):
        data = np.ascontiguousarray(values)
        self.retained.append(data)
        return self.trt.Weights(data)

    def constant(self, values, dtype=None):
        values = np.asarray(values)
        if values.dtype.kind == "f":
            with np.errstate(over="ignore"):
                values = values.astype(dtype or self.work_dtype)
            if not np.isfinite(values).all():
                raise ValueError(f"Donut constant overflows {values.dtype.name}")
        return _output(self.net.add_constant(values.shape, self.weights(values)), "constant")

    def shuffle(self, value, shape=None, order=None):
        layer = self.net.add_shuffle(value)
        output = _output(layer, "shuffle")
        if shape is not None:
            layer.reshape_dims = shape
        if order is not None:
            layer.second_transpose = order
        return output

    def section(self, value, axis, start, length):
        dims = list(value.shape)
        offsets = [0] * len(dims)
        offsets[axis] = start
        dims[axis] = length
        return _output(self.net.add_slice(value, offsets, dims, [1] * len(dims)), "slice")

    def roll(self, value, shift):
        for axis in (1, 2):
            extent = value.shape[axis]
            offset = (-shift) % extent
            layer = self.net.add_concatenation([
                self.section(value, axis, offset, extent - offset),
                self.section(value, axis, 0, offset),
            ])
            value = _output(layer, "cyclic shift")
            layer.axis = axis
        return value

    def pad(self, value, height, width):
        _, old_height, old_width, channels = value.shape
        if (height, width) == (old_height, old_width):
            return value
        layer = self.net.add_slice(value, [0] * 4, [1, height, width, channels], [1] * 4)
        result = _output(layer, "window padding")
        layer.mode = self.trt.SampleMode.FILL
        layer.set_input(4, self.constant(np.zeros((), dtype=np.float32), self._numpy_type(value)))
        return result

    def add(self, left, right):
        return _output(self.net.add_elementwise(left, right, self.trt.ElementWiseOperation.SUM), "addition")

    def multiply(self, left, right):
        return _output(self.net.add_elementwise(left, right, self.trt.ElementWiseOperation.PROD), "multiply")

    def matmul(self, left, right, transpose=False):
        op = self.trt.MatrixOperation
        layer = self.net.add_matrix_multiply(left, op.NONE, right, op.TRANSPOSE if transpose else op.NONE)
        return _output(layer, "matmul")

    def _numpy_type(self, tensor):
        return np.float16 if tensor.dtype == self.trt.float16 else np.float32

    def project(self, x, weight, bias, name=None):
        rank = len(x.shape)
        dtype = self._numpy_type(x)
        if self.quant_ctx is not None and self.quant_ctx.should_quantize(name):
            result = self.quant_ctx.matmul(self.net, x, name)
        else:
            weight = weight.reshape((1,) * (rank - 2) + weight.shape)
            result = self.matmul(x, self.constant(weight, dtype), transpose=True)
        if bias is not None:
            result = self.add(result, self.constant(bias.reshape((1,) * (rank - 1) + bias.shape), dtype))
        return result

    def linear(self, x, name, width, *, bias=True):
        weight = self.weight(name + ".weight", (width, x.shape[-1]))
        offset = self.weight(name + ".bias", (width,)) if bias else None
        return self.project(x, weight, offset, name)

    def normalize(self, x, name):
        width = x.shape[-1]
        shape = (1,) * (len(x.shape) - 1) + (width,)
        scale = self.constant(self.weight(name + ".weight", (width,)).reshape(shape))
        bias = self.constant(self.weight(name + ".bias", (width,)).reshape(shape))
        layer = self.net.add_normalization_v2(x, scale, bias, 1 << (len(shape) - 1))
        result = _output(layer, "layer normalization")
        layer.epsilon = 1e-5
        return result

    def scalar(self, value, rank, dtype=None):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32), dtype)

    def gelu(self, x):
        rank = len(x.shape)
        scaled = self.multiply(x, self.scalar(1 / math.sqrt(2), rank))
        erf = _output(self.net.add_unary(scaled, self.trt.UnaryOperation.ERF), "GELU erf")
        return self.multiply(self.multiply(x, self.scalar(0.5, rank)), self.add(erf, self.scalar(1, rank)))


def _attention(g, x, name, heads, shift, position_index):
    _, height, width, channels = x.shape
    window = 10
    area = window**2
    rows = (height + window - 1) // window
    cols = (width + window - 1) // window
    count = rows * cols
    head_dim = channels // heads
    x = g.pad(x, rows * window, cols * window)
    if shift:
        x = g.roll(x, -shift)
    windows = g.shuffle(x, (rows, window, cols, window, channels), (0, 2, 1, 3, 4))
    tokens = g.shuffle(windows, (count, area, channels))

    prefix = name + ".self"
    projections = ("query", "key", "value")
    weights = np.concatenate([g.weight(f"{prefix}.{key}.weight", (channels, channels)) for key in projections])
    offsets = np.concatenate([g.weight(f"{prefix}.{key}.bias", (channels,)) for key in projections])
    qkv = g.project(tokens, weights, offsets, prefix)
    qkv = g.shuffle(qkv, (count, area, 3, heads, head_dim), (2, 0, 3, 1, 4))
    query, key, value = [
        g.shuffle(g.section(qkv, 0, index, 1), (count, heads, area, head_dim))
        for index in range(3)
    ]

    recorded_index = g.weight(prefix + ".relative_position_index", position_index.shape, dtype=np.int64)
    if not np.array_equal(recorded_index, position_index):
        raise ValueError(f"Donut relative position index disagrees with the window at {prefix}")
    bias_table = g.weight(prefix + ".relative_position_bias_table", ((2 * window - 1)**2, heads))
    bias = bias_table[position_index].transpose(2, 0, 1)[None]
    scores = g.multiply(g.matmul(query, key, transpose=True), g.scalar(1 / math.sqrt(head_dim), 4))
    scores = g.add(scores, g.constant(bias))
    if shift:
        masks, indices = shift_mask(rows * window, cols * window, window, shift)
        mask = _output(g.net.add_gather(g.constant(masks[:, None]), g.constant(indices), 0), "shift mask")
        scores = g.add(scores, mask)
    softmax = g.net.add_softmax(scores)
    probabilities = _output(softmax, "softmax")
    softmax.axes = 1 << 3
    context = g.shuffle(g.matmul(probabilities, value), order=(0, 2, 1, 3))
    context = g.linear(g.shuffle(context, (count, area, channels)), name + ".output.dense", channels)
    merged = g.shuffle(context, (rows, cols, window, window, channels), (0, 2, 1, 3, 4))
    merged = g.shuffle(merged, (1, rows * window, cols * window, channels))
    if shift:
        merged = g.roll(merged, shift)
    if rows * window != height:
        merged = g.section(merged, 1, 0, height)
    if cols * window != width:
        merged = g.section(merged, 2, 0, width)
    return merged


def _block(g, x, prefix, heads, shift, position_index):
    normalized = g.normalize(x, prefix + ".layernorm_before")
    x = g.add(x, _attention(g, normalized, prefix + ".attention", heads, shift, position_index))
    width = x.shape[-1]
    normalized = g.normalize(x, prefix + ".layernorm_after")
    expanded = g.linear(normalized, prefix + ".intermediate.dense", 4 * width)
    return g.add(x, g.linear(g.gelu(expanded), prefix + ".output.dense", width))


def _merge(g, x, prefix):
    _, height, width, channels = x.shape
    x = g.pad(x, height + height % 2, width + width % 2)
    height, width = (height + 1) // 2, (width + 1) // 2
    # Column parity precedes row parity: (0,0), (1,0), (0,1), (1,1).
    folded = g.shuffle(x, (height, 2, width, 2, channels), (0, 2, 3, 1, 4))
    folded = g.shuffle(folded, (1, height, width, 4 * channels))
    normalized = g.normalize(folded, prefix + ".norm")
    return g.linear(normalized, prefix + ".reduction", 2 * channels, bias=False)


def _build_engine(weights, verbose, precision="fp16", quant_ctx=None):
    """Serialized plan in ``precision`` (fp16 or fp32); pixels and logits stay FP32.

    fp16 runs the encoder (patch projection, layer norms, attention, MLP, patch merging)
    in fp16; the average pooling and the classifier stay FP32. A weight beyond the fp16
    range fails the build. ``quant_ctx`` (fp16 only) runs the projections it names as FP8.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Donut precision must be fp16 or fp32, got {precision!r}")
    import tensorrt as trt


    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    if precision == "fp32":
        settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        from .quantization import configure_fp8_build

        configure_fp8_build(settings, quant_ctx)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * (1 << 30))
    work_dtype = np.float16 if precision == "fp16" else np.float32
    graph = _Graph(trt, network, weights, work_dtype, quant_ctx)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, config.HEIGHT, config.WIDTH))
    if precision == "fp16":
        pixels = _output(network.add_cast(pixels, trt.float16), "input cast")
    patch = "swin.embeddings.patch_embeddings.projection"

    def work(values):
        with np.errstate(over="ignore"):
            values = values.astype(work_dtype)
        if not np.isfinite(values).all():
            raise ValueError(f"Donut weight overflows {np.dtype(work_dtype).name}")
        return graph.weights(values)

    conv = network.add_convolution_nd(
        pixels, 128, (4, 4), work(graph.weight(patch + ".weight", (128, 3, 4, 4))),
        work(graph.weight(patch + ".bias", (128,))),
    )
    projected = _output(conv, "patch projection")
    conv.stride_nd = (4, 4)
    hidden = graph.normalize(graph.shuffle(projected, order=(0, 2, 3, 1)), "swin.embeddings.norm")
    index = relative_position_index(10)
    for stage, (depth, heads) in enumerate(zip(config.DEPTHS, config.HEADS, strict=True)):
        name = f"swin.encoder.layers.{stage}"
        for block in range(depth):
            hidden = _block(graph, hidden, f"{name}.blocks.{block}", heads, 5 * (block % 2), index)
        if stage + 1 < len(config.DEPTHS):
            hidden = _merge(graph, hidden, name + ".downsample")
    # Pooling and the classifier run in FP32.
    if precision == "fp16":
        hidden = _output(network.add_cast(hidden, trt.float32), "output cast")
    pooled = _output(network.add_reduce(hidden, trt.ReduceOperation.AVG, (1 << 1) | (1 << 2), False), "average pooling")
    logits = graph.linear(pooled, "classifier", config.CLASS_COUNT)
    logits.name = "logits"
    network.mark_output(logits)
    graph.validate_complete()
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("Donut engine serialization failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_class_scores" or request.backend != "trt":
        raise ValueError("Donut requires image_to_class_scores with the TensorRT backend")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none", "fp8") or request.fp32_layers:
        raise ValueError("Donut requires fp16 or FP32, unquantized or FP8")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("Donut requires batch size one and a single device")
    if request.image_height not in (None, config.HEIGHT) or request.image_width not in (None, config.WIDTH):
        raise ValueError("Donut requires the checkpoint image size")
    if request.dynamic_kv_cache:
        raise NotImplementedError("donut does not support dynamic_kv_cache")
    if request.max_sequence_length not in (None, 1) or request.mtp_seq_len is not None:
        raise ValueError("Donut does not accept sequence generation options")
    if request.video_num_frames is not None or request.graph_transform is not None:
        raise ValueError("Donut does not accept video or graph transform options")

    model_dir = Path(request.model_dir)
    labels = config.read_labels(model_dir)
    weights = load_file(model_dir / "model.safetensors")
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import calibrate_donut

        quant_ctx = calibrate_donut(weights, request.quantization, precision=request.precision)
    plan = _build_engine(weights, request.verbose, request.precision, quant_ctx)
    writer.set_header(family="donut", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", {
        "height": config.HEIGHT, "width": config.WIDTH,
        "labels": labels, "vocabulary_id": config.VOCABULARY,
    })
    writer.add_json("image_input_limits.json", {
        "max_decoded_pixels": 32 * 1024 * 1024,
        "max_decode_bytes": 512 * 1024 * 1024,
    })
