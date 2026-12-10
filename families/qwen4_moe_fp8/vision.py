# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 FP8 native visual tower: checkpoint weights and TensorRT graph.

One invocation processes one temporal patch group. Attention never crosses these
boundaries in the reference; callers concatenate groups in provider order. Image
patches repeat the image across the temporal extent, while video patches retain
all source frames. No Edge runtime, ONNX, or custom GPU kernel is required.
"""

from dataclasses import dataclass
from math import isqrt

import ml_dtypes
import numpy as np


@dataclass(frozen=True)
class VisionConfig:
    hidden: int
    output: int
    depth: int
    heads: int
    intermediate: int
    channels: int
    patch: int
    temporal: int
    merge: int
    positions: int
    theta: float
    activation: str

    @property
    def head_dim(self):
        return self.hidden // self.heads

    @property
    def patch_width(self):
        return self.channels * self.temporal * self.patch * self.patch

    @classmethod
    def from_dict(cls, raw, text_hidden):
        def integer(name):
            value = raw.get(name)
            if type(value) is not int or not 1 <= value <= 65536:
                raise ValueError(f"Invalid Qwen4 FP8 vision {name}")
            return value

        rope = raw.get("rope_parameters", {"rope_type": "axial", "rope_theta": 10000})
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type") != "axial"
            or type(rope.get("rope_theta")) not in (float, int)
            or rope["rope_theta"] != 10000
        ):
            raise ValueError("Unsupported Qwen4 FP8 visual rotary embedding")
        config = cls(
            integer("hidden_size"),
            integer("out_hidden_size"),
            integer("depth"),
            integer("num_heads"),
            integer("intermediate_size"),
            integer("in_channels"),
            integer("patch_size"),
            integer("temporal_patch_size"),
            integer("spatial_merge_size"),
            integer("num_position_embeddings"),
            10000.0,
            raw.get("hidden_act"),
        )
        expected = cls(1152, 2048, 27, 16, 4304, 3, 16, 2, 2, 2304, 10000.0, "gelu_pytorch_tanh")
        if (
            config != expected
            or config.output != text_hidden
            or raw.get("deepstack_visual_indexes", []) != []
        ):
            raise ValueError("Unsupported Qwen4 FP8 native visual geometry/activation")
        return config


def grid_inputs(config, height, width):
    """Provider-order rotary angles and bilinear learned-position inputs.

    This describes a spatial patch grid, not raw image pixel dimensions. The
    four interpolation weights remain FP32 through the bilinear sum, then
    the model rounds the resulting position embedding. No learned math runs on CPU.
    """
    m = config.merge
    if min(height, width) <= 0 or height % m or width % m:
        raise ValueError("Visual patch grid must be positive and divisible by spatial merge")
    rows, cols = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")

    def ordered(array):
        return array.reshape(height // m, m, width // m, m).transpose(0, 2, 1, 3).reshape(-1)

    row, col = ordered(rows), ordered(cols)
    inverse = np.power(
        np.float32(config.theta),
        -np.arange(0, config.head_dim // 2, 2, dtype=np.float32) / (config.head_dim // 2),
    )
    rotary = np.concatenate((row[:, None] * inverse, col[:, None] * inverse), axis=1)
    side = isqrt(config.positions)
    hs = np.linspace(0, side - 1, height, dtype=np.float32)
    ws = np.linspace(0, side - 1, width, dtype=np.float32)
    hf, wf = hs.astype(np.int32), ws.astype(np.int32)
    hc, wc = np.minimum(hf + 1, side - 1), np.minimum(wf + 1, side - 1)
    dh, dw = hs - hf.astype(np.float32), ws - wf.astype(np.float32)
    indices = [
        hf[:, None] * side + wf,
        hf[:, None] * side + wc,
        hc[:, None] * side + wf,
        hc[:, None] * side + wc,
    ]
    factors = [
        (1 - dh[:, None]) * (1 - dw),
        (1 - dh[:, None]) * dw,
        dh[:, None] * (1 - dw),
        dh[:, None] * dw,
    ]
    return {
        "rotary_angles": np.ascontiguousarray(rotary, dtype=np.float32),
        "position_indices": np.ascontiguousarray([ordered(x) for x in indices], dtype=np.int32),
        "position_weights": np.ascontiguousarray([ordered(x) for x in factors], dtype=np.float32),
    }


def load_vision_weights(checkpoint, config):
    """Read BF16 from the original visual tower; no expert quantization applies."""
    weights = {}

    def dense(name, shape):
        weights[name] = checkpoint.tensor(
            "model.visual." + name, np.dtype(ml_dtypes.bfloat16), shape
        )

    def linear(name, rows, columns):
        dense(name + ".weight", (rows, columns))
        dense(name + ".bias", (rows,))

    h = config.hidden
    dense(
        "patch_embed.proj.weight", (h, config.channels, config.temporal, config.patch, config.patch)
    )
    weights["patch_embed.proj.weight"] = np.ascontiguousarray(
        weights["patch_embed.proj.weight"].reshape(h, config.patch_width)
    )
    dense("patch_embed.proj.bias", (h,))
    dense("pos_embed.weight", (config.positions, h))
    for i in range(config.depth):
        block = f"blocks.{i}"
        for norm in ("norm1", "norm2"):
            for kind in ("weight", "bias"):
                dense(f"{block}.{norm}.{kind}", (h,))
        for name, rows, columns in (
            ("attn.qkv", 3 * h, h),
            ("attn.proj", h, h),
            ("mlp.linear_fc1", config.intermediate, h),
            ("mlp.linear_fc2", h, config.intermediate),
        ):
            linear(f"{block}.{name}", rows, columns)
    for kind in ("weight", "bias"):
        dense(f"merger.norm.{kind}", (h,))
    merged = h * config.merge**2
    linear("merger.linear_fc1", merged, merged)
    linear("merger.linear_fc2", config.output, merged)
    return weights


def _patch_convolution_bias(graph, dot, bias):
    # Conv3D stores the convolution result at BF16 before applying its bias.
    return graph.bf16(graph.elt(graph.round_bf16(dot), bias, "SUM"))


def build_vision_engine(config, weights, max_patches, *, verbose):
    """Build a dynamic spatial-grid tower; all learned math stays in TensorRT."""
    import tensorrt as trt

    from .graph import Graph

    unit = config.merge**2
    if max_patches < unit or max_patches % unit:
        raise ValueError("Visual patch capacity must be a positive merge-unit multiple")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, None)
    build = builder.create_builder_config()
    build.builder_optimization_level = 3
    build.clear_flag(trt.BuilderFlag.TF32)
    build.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    h, heads, dim = config.hidden, config.heads, config.head_dim
    patches = network.add_input("patches", trt.bfloat16, (-1, config.patch_width))
    angles = network.add_input("rotary_angles", trt.float32, (-1, dim // 2))
    indices = network.add_input("position_indices", trt.int32, (4, -1))
    factors = network.add_input("position_weights", trt.float32, (4, -1))
    for tensor in (patches, angles):
        tensor.set_dimension_name(0, "patch_count")
    for tensor in (indices, factors):
        tensor.set_dimension_name(1, "patch_count")
    profile = builder.create_optimization_profile()
    optimum = min(max_patches, 256)
    for name, last in (("patches", config.patch_width), ("rotary_angles", dim // 2)):
        profile.set_shape(name, (unit, last), (optimum, last), (max_patches, last))
    for name in ("position_indices", "position_weights"):
        profile.set_shape(name, (4, unit), (4, optimum), (4, max_patches))
    build.add_optimization_profile(profile)

    def cast(x, dtype):
        return x if x.dtype == dtype else network.add_cast(x, dtype).get_output(0)

    buffers = []

    def constant(x, dtype=np.float32):
        a = np.ascontiguousarray(x, dtype=dtype)
        buffers.append(a)
        weights = (
            trt.Weights(trt.bfloat16, a.ctypes.data, a.size)
            if dtype == ml_dtypes.bfloat16
            else trt.Weights(a)
        )
        return network.add_constant(a.shape, weights).get_output(0)

    def reshape(x, shape):
        layer = network.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def binary(a, b, operation):
        return network.add_elementwise(a, b, operation).get_output(0)

    def add(a, b):
        return binary(a, b, trt.ElementWiseOperation.SUM)

    def mul(a, b):
        return binary(a, b, trt.ElementWiseOperation.PROD)

    def gather(x, index, axis):
        return network.add_gather(x, constant([index], np.int32), axis).get_output(0)

    def linear(x, name, input_width, output_width):
        w = weights[name + ".weight"]
        if w.shape != (output_width, input_width):
            raise ValueError(f"Invalid Qwen4 FP8 visual projection: {name}")
        w = cast(constant(w, ml_dtypes.bfloat16), trt.float32)
        y = network.add_matrix_multiply(
            cast(x, trt.float32), trt.MatrixOperation.NONE, w, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        bias = constant(weights[name + ".bias"].reshape(1, output_width))
        if name == "patch_embed.proj":
            return _patch_convolution_bias(graph, y, bias)
        return cast(add(y, bias), trt.bfloat16)

    def norm(x, name):
        gamma = constant(weights[name + ".weight"].reshape(1, h))
        bias = constant(weights[name + ".bias"].reshape(1, h))
        return graph.bf16(graph.layer_norm(x, 1e-6, 1, gamma, bias))

    def gelu(x, approximate):
        kind = trt.ActivationType.GELU_TANH if approximate else trt.ActivationType.GELU_ERF
        return cast(network.add_activation(cast(x, trt.float32), kind).get_output(0), trt.bfloat16)

    hidden = linear(patches, "patch_embed.proj", config.patch_width, h)
    embedded = network.add_gather(
        constant(weights["pos_embed.weight"], ml_dtypes.bfloat16), indices, 0
    ).get_output(0)
    # The checkpoint processor supplies FP32 interpolation factors. HF
    # promotes the learned positional rows for the weighted sum and rounds
    # only the result back to the visual hidden dtype.
    weighted = mul(cast(embedded, trt.float32), reshape(factors, (4, -1, 1)))
    position = cast(
        network.add_reduce(weighted, trt.ReduceOperation.SUM, 1, False).get_output(0), trt.bfloat16
    )
    hidden = add(hidden, position)
    phase = network.add_concatenation([angles, angles])
    phase.axis = 1
    cosine = reshape(
        network.add_unary(phase.get_output(0), trt.UnaryOperation.COS).get_output(0), (-1, 1, dim)
    )
    sine = reshape(
        network.add_unary(phase.get_output(0), trt.UnaryOperation.SIN).get_output(0), (-1, 1, dim)
    )

    def rotate(x):
        x = cast(x, trt.float32)
        halves = reshape(x, (-1, heads, 2, dim // 2))
        a, b = gather(halves, 0, 2), gather(halves, 1, 2)
        neg = network.add_unary(b, trt.UnaryOperation.NEG).get_output(0)
        rotated = network.add_concatenation([neg, a])
        rotated.axis = 2
        return cast(
            add(mul(x, cosine), mul(reshape(rotated.get_output(0), (-1, heads, dim)), sine)),
            trt.bfloat16,
        )

    def transpose_heads(x):
        layer = network.add_shuffle(x)
        layer.first_transpose = trt.Permutation([1, 0, 2])
        return layer.get_output(0)

    for i in range(config.depth):
        prefix = f"blocks.{i}"
        normalized = norm(hidden, prefix + ".norm1")
        projected = reshape(linear(normalized, prefix + ".attn.qkv", h, 3 * h), (-1, 3, heads, dim))
        query, key, value = [
            reshape(gather(projected, part, 1), (-1, heads, dim)) for part in range(3)
        ]
        query, key, value = (
            transpose_heads(rotate(query)),
            transpose_heads(rotate(key)),
            transpose_heads(value),
        )
        scores = network.add_matrix_multiply(
            cast(query, trt.float32),
            trt.MatrixOperation.NONE,
            cast(key, trt.float32),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        scores = graph.attention_scores(scores, dim**-0.5)
        softmax = network.add_softmax(scores)
        softmax.axes = 1 << 2
        probabilities = cast(softmax.get_output(0), trt.bfloat16)
        attention = network.add_matrix_multiply(
            cast(probabilities, trt.float32),
            trt.MatrixOperation.NONE,
            cast(value, trt.float32),
            trt.MatrixOperation.NONE,
        ).get_output(0)
        attention = cast(reshape(transpose_heads(attention), (-1, h)), trt.bfloat16)
        hidden = add(hidden, linear(attention, prefix + ".attn.proj", h, h))
        normalized = norm(hidden, prefix + ".norm2")
        feed = linear(normalized, prefix + ".mlp.linear_fc1", h, config.intermediate)
        feed = gelu(feed, config.activation != "gelu")
        hidden = add(hidden, linear(feed, prefix + ".mlp.linear_fc2", config.intermediate, h))
    merged = reshape(norm(hidden, "merger.norm"), (-1, h * unit))
    merged = linear(merged, "merger.linear_fc1", h * unit, h * unit)
    # The Qwen4 FP8 PatchMerger uses exact nn.GELU independently of the
    # block activation. The decoder block activation does not control the merger.
    merged = gelu(merged, False)
    result = linear(merged, "merger.linear_fc2", h * unit, config.output)
    result.name = "visual_features"
    network.mark_output(result)
    plan = builder.build_serialized_network(network, build)
    if plan is None:
        raise RuntimeError("Native Qwen4 FP8 visual engine build failed")
    return plan
