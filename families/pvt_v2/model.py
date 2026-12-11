# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT graph and bundle for the PVTv2-B0 classifier."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .support import (
    _CLASSES, _FP32_EPSILON, _HEADS, _MLP_RATIOS, _PATCHES, _REDUCTIONS,
    _SIZE, _STRIDES, _WIDTHS, validate_topology,
)


def validate_config(config):
    validate_topology(config)
    labels = config.get("id2label")
    if "id2label" not in config and type(config.get("num_labels")) is int and config["num_labels"] == _CLASSES:
        return
    if labels != {str(index): f"LABEL_{index}" for index in range(_CLASSES)}:
        raise ValueError("PVTv2-B0 requires the checkpoint's 1,000 ordinal labels")


def processor_config(processor):
    size = processor.get("size")
    if size != {"height": _SIZE, "width": _SIZE} or any(type(side) is not int for side in size.values()):
        raise ValueError("PVTv2-B0 requires a 224 × 224 processor target")
    if any(processor.get(key) is not True for key in ("do_resize", "do_rescale", "do_normalize")):
        raise ValueError("PVTv2-B0 requires resize, rescale, and normalization")
    resample = processor.get("resample")
    if type(resample) is not int or resample != 2 or processor.get("rescale_factor") != 1 / 255:
        raise ValueError("PVTv2-B0 requires bilinear resampling and rescaling by 1/255")
    normalization = {}
    for name in ("image_mean", "image_std"):
        values = processor.get(name)
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(type(value) not in (int, float) or not -4 <= value <= 4 for value in values)
        ):
            raise ValueError(f"PVTv2-B0 requires three finite {name} values in [-4, 4]")
        channels = np.asarray(values, dtype=np.float32)
        if name == "image_std" and np.any(channels < 1e-6):
            raise ValueError("PVTv2-B0 requires image_std >= 1e-6")
        normalization[name] = channels.tolist()
    return dict(schema_version=1, image_size=_SIZE, num_classes=_CLASSES, resample=resample, **normalization)


def checkpoint_shapes():
    shapes = {}

    def affine(name, shape):
        shapes[name + ".weight"] = shape
        shapes[name + ".bias"] = (shape[0],)

    input_channels = 3
    for stage, (channels, patch, reduction, ratio) in enumerate(zip(_WIDTHS, _PATCHES, _REDUCTIONS, _MLP_RATIOS)):
        layer = f"pvt_v2.encoder.layers.{stage}"
        affine(layer + ".patch_embedding.proj", (channels, input_channels, patch, patch))
        affine(layer + ".patch_embedding.layer_norm", (channels,))
        affine(layer + ".layer_norm", (channels,))
        hidden = channels * ratio
        for block in range(2):
            block_name = f"{layer}.blocks.{block}"
            affine(block_name + ".layer_norm_1", (channels,))
            affine(block_name + ".layer_norm_2", (channels,))
            attention = block_name + ".attention"
            for projection in ("query", "key", "value", "proj"):
                affine(f"{attention}.{projection}", (channels, channels))
            if reduction > 1:
                affine(attention + ".spatial_reduction", (channels, channels, reduction, reduction))
                affine(attention + ".layer_norm", (channels,))
            mlp = block_name + ".mlp"
            affine(mlp + ".dense1", (hidden, channels))
            affine(mlp + ".dwconv.dwconv", (hidden, 1, 3, 3))
            affine(mlp + ".dense2", (channels, hidden))
        input_channels = channels
    affine("classifier", (_CLASSES, _WIDTHS[-1]))
    return shapes


def load_weights(path):
    from safetensors import safe_open

    shapes = checkpoint_shapes()
    with safe_open(path, framework="numpy") as checkpoint:
        if set(checkpoint.keys()) != shapes.keys():
            missing = sorted(shapes.keys() - set(checkpoint.keys()))
            extra = sorted(set(checkpoint.keys()) - shapes.keys())
            raise ValueError(f"PVTv2-B0 weights have missing tensors {missing} or unexpected tensors {extra}")
        for name, shape in shapes.items():
            tensor = checkpoint.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"PVTv2-B0 tensor {name} must have float32 dtype and shape {shape}")
        weights = {name: checkpoint.get_tensor(name) for name in shapes}
    for name, weight in weights.items():
        if not np.isfinite(weight).all():
            raise ValueError(f"PVTv2-B0 tensor {name} has nonfinite weights")
    return weights


class Graph:
    def __init__(self, trt, network, weights, dtype):
        self.trt = trt
        self.network = network
        self.weights = weights
        self.dtype = dtype
        self.constants = []

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.network.add_cast(x, dtype).get_output(0)

    def fp32(self, x):
        return self.cast(x, self.trt.float32)

    def constant(self, value):
        value = np.ascontiguousarray(value, dtype=np.float32)
        self.constants.append(value)
        return self.network.add_constant(value.shape, self.trt.Weights(value)).get_output(0)

    def shuffle(self, x, shape, *, before=None, after=None):
        layer = self.network.add_shuffle(x)
        if before is not None:
            layer.first_transpose = before
        layer.reshape_dims = shape
        if after is not None:
            layer.second_transpose = after
        return layer.get_output(0)

    def add(self, x, y):
        return self.network.add_elementwise(x, y, self.trt.ElementWiseOperation.SUM).get_output(0)

    def matmul(self, x, y, *, transpose=False):
        op = self.trt.MatrixOperation
        return self.network.add_matrix_multiply(
            x, op.NONE, y, op.TRANSPOSE if transpose else op.NONE
        ).get_output(0)

    def linear(self, x, name, dtype):
        rank = len(x.shape)
        weight = self.weights[name + ".weight"].T
        rhs = self.constant(weight.reshape((1,) * (rank - 2) + weight.shape))
        bias = self.constant(self.weights[name + ".bias"].reshape((1,) * (rank - 1) + (-1,)))
        result = self.matmul(self.cast(x, dtype), self.cast(rhs, dtype))
        return self.add(self.fp32(result), bias)

    def norm_bound(self, name):
        weight = np.abs(self.weights[name + ".weight"].astype(np.float64))
        bias = np.abs(self.weights[name + ".bias"].astype(np.float64))
        return float(np.max(np.sqrt(weight.size - 1) * weight + bias))

    def projection_bound(self, name, input_bound):
        weights = np.abs(self.weights[name + ".weight"].astype(np.float64))
        return float(input_bound * weights.sum(axis=1).max())

    def project(self, x, name, input_bound):
        dtype = self.dtype
        if dtype != self.trt.float32:
            if dtype == self.trt.float16:
                limit, minimum = 2.0 ** 15, 2.0 ** -25
            else:
                limit, minimum = 2.0 ** 126, 2.0 ** -134
            weights = np.abs(self.weights[name + ".weight"].astype(np.float64))
            # Leave room for input/weight rounding and accumulation in the lower type.
            if (input_bound >= limit or weights.max() >= limit or
                    input_bound * weights.sum(axis=1).max() >= limit or
                    np.any((weights > 0) & (weights <= minimum))):
                dtype = self.trt.float32
        return self.linear(x, name, dtype)

    def norm(self, x, name):
        shape = (1, 1, -1)
        weight = self.constant(self.weights[name + ".weight"].reshape(shape))
        bias = self.constant(self.weights[name + ".bias"].reshape(shape))
        layer = self.network.add_normalization(self.fp32(x), weight, bias, 1 << 2)
        layer.epsilon = _FP32_EPSILON
        return layer.get_output(0)

    def conv(self, x, name, stride, padding=0, groups=1):
        weight = self.weights[name + ".weight"]
        layer = self.network.add_convolution_nd(
            self.fp32(x), weight.shape[0], tuple(weight.shape[-2:]),
            self.trt.Weights(weight), self.trt.Weights(self.weights[name + ".bias"]),
        )
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return layer.get_output(0)

    def to_tokens(self, x):
        batch, channels, height, width = x.shape
        return self.shuffle(x, (batch, height * width, channels), before=(0, 2, 3, 1))

    def to_spatial(self, x, height, width):
        return self.shuffle(x, (1, height, width, x.shape[-1]), after=(0, 3, 1, 2))

    def attention_context(self, query, key, value, dim):
        # Cast before QK and PV. Scaling an already overflowed FP16 dot product cannot recover it.
        scores = self.matmul(self.fp32(query), self.fp32(key), transpose=True)
        scale = self.constant(np.full((1, 1, 1, 1), dim ** -0.5))
        scores = self.network.add_elementwise(scores, scale, self.trt.ElementWiseOperation.PROD).get_output(0)
        softmax = self.network.add_softmax(scores)
        softmax.axes = 1 << 3
        return self.matmul(softmax.get_output(0), self.fp32(value))

    def attention(self, x, name, heads, reduction, height, width, input_bound):
        tokens, channels = x.shape[1:]
        dim = channels // heads

        def split_heads(source, projection, bound):
            projected = self.project(source, name + projection, bound)
            return self.shuffle(projected, (1, source.shape[1], heads, dim), after=(0, 2, 1, 3))

        source = x
        source_bound = input_bound
        if reduction > 1:
            spatial = self.to_spatial(source, height, width)
            source = self.to_tokens(self.conv(spatial, name + ".spatial_reduction", reduction))
            source = self.norm(source, name + ".layer_norm")
            source_bound = self.norm_bound(name + ".layer_norm")
        context = self.attention_context(
            split_heads(x, ".query", input_bound),
            split_heads(source, ".key", source_bound),
            split_heads(source, ".value", source_bound), dim
        )
        merged = self.shuffle(context, (1, tokens, channels), before=(0, 2, 1, 3))
        # A softmax-weighted value is bounded by the largest value magnitude.
        # Allow a factor of two for rounding in projection and normalization.
        value_name = name + ".value"
        bias_bound = np.abs(self.weights[value_name + ".bias"]).max()
        context_bound = 2 * (self.projection_bound(value_name, source_bound) + bias_bound)
        return self.project(merged, name + ".proj", context_bound)

    def mlp_output(self, x, name):
        # GELU and depthwise convolution do not bound the MLP intermediate.
        return self.linear(x, name, self.trt.float32)

    def pool(self, x):
        return self.network.add_reduce(self.fp32(x), self.trt.ReduceOperation.AVG, 1 << 1, False).get_output(0)

    def build(self):
        x = self.network.add_input("pixel_values", self.trt.float32, (1, 3, _SIZE, _SIZE))
        for stage, (patch, stride, heads, reduction) in enumerate(zip(_PATCHES, _STRIDES, _HEADS, _REDUCTIONS)):
            layer = f"pvt_v2.encoder.layers.{stage}"
            embedded = self.conv(x, layer + ".patch_embedding.proj", stride, padding=patch // 2)
            height, width = embedded.shape[-2:]
            x = self.norm(self.to_tokens(embedded), layer + ".patch_embedding.layer_norm")
            for block in range(2):
                prefix = f"{layer}.blocks.{block}"
                attention_norm = prefix + ".layer_norm_1"
                normalized = self.norm(x, attention_norm)
                attention = self.attention(
                    normalized, prefix + ".attention", heads, reduction, height, width,
                    self.norm_bound(attention_norm),
                )
                x = self.add(x, attention)
                mlp_norm = prefix + ".layer_norm_2"
                hidden = self.project(self.norm(x, mlp_norm), prefix + ".mlp.dense1", self.norm_bound(mlp_norm))
                spatial = self.to_spatial(hidden, height, width)
                hidden = self.to_tokens(self.conv(
                    spatial, prefix + ".mlp.dwconv.dwconv", 1, padding=1, groups=hidden.shape[-1]
                ))
                hidden = self.network.add_activation(hidden, self.trt.ActivationType.GELU_ERF).get_output(0)
                x = self.add(x, self.mlp_output(hidden, prefix + ".mlp.dense2"))
            x = self.norm(x, layer + ".layer_norm")
            if stage < len(_PATCHES) - 1:
                x = self.to_spatial(x, height, width)
        logits = self.linear(self.pool(x), "classifier", self.trt.float32)
        if tuple(logits.shape) != (1, _CLASSES):
            raise ValueError("PVTv2-B0 needs a 1,000-class classifier")
        logits.name = "logits"
        self.network.mark_output(logits)


def compile_engine(weights, precision, verbose=False):
    import tensorrt as trt

    dtype = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    graph = Graph(trt, network, weights, dtype)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("PVTv2-B0 classifier build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("pvt_v2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pvt_v2 does not support max_prefill_tokens")
    if request.task != "image_to_class_scores" or request.backend != "trt":
        raise ValueError("PVTv2-B0 requires image_to_class_scores and backend=trt")
    if request.precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("PVTv2-B0 supports fp32, fp16, and bf16")
    for field, value, supported in (
        ("max_batch_size", request.max_batch_size, (1,)),
        ("tensor_parallel_size", request.tensor_parallel_size, (1,)),
        ("context_parallel_size", request.context_parallel_size, (1,)),
        ("max_sequence_length", request.max_sequence_length, (None,)),
        ("video_num_frames", request.video_num_frames, (None,)),
        ("mtp_seq_len", request.mtp_seq_len, (None,)),
        ("fp32_layers", request.fp32_layers, ((),)),
        ("quantization", request.quantization, (None, "none")),
        ("image_height", request.image_height, (None, _SIZE)),
        ("image_width", request.image_width, (None, _SIZE)),
    ):
        if value not in supported:
            raise NotImplementedError(f"PVTv2-B0 does not support {field}={value!r}")
    root = Path(request.model_dir)
    validate_config(json.loads((root / "config.json").read_text(encoding="utf-8")))
    runtime = processor_config(json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8")))
    weights = load_weights(root / "model.safetensors")
    plan = compile_engine(weights, request.precision, request.verbose)
    writer.set_header(family="pvt_v2", task=request.task, backend=request.backend)
    writer.add_bytes("classifier.plan", plan)
    writer.add_json("runtime.json", runtime)
