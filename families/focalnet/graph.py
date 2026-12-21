# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed FocalNet dataflow in NCHW layout.

The engine computes in fp16 (the default) or fp32. Its input pixels and output logits
are fp32 in both cases; the fp16 engine casts at both ends. An fp16 engine can run the
MLP projections in FP8 (see ``quantization``).
"""

import numpy as np
import tensorrt as trt

from .checkpoint import (
    CLASSES,
    DEPTHS,
    ENCODER,
    EPSILON,
    IMAGE_SIZE,
    KERNELS,
    PATCH,
    WIDTHS,
)

_ADD = trt.ElementWiseOperation.SUM
_MUL = trt.ElementWiseOperation.PROD
_TYPES = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def _output(layer, name, dtype=trt.float32):
    if layer is None:
        raise RuntimeError(f"TensorRT rejected {name}")
    layer.name = name
    tensor = layer.get_output(0)
    if tensor.dtype != dtype:
        raise RuntimeError(f"FocalNet requires {dtype} for {name}")
    return tensor


def build_engine(weights, verbose, precision="fp16", quant_ctx=None):
    if precision not in _TYPES:
        raise ValueError(f"FocalNet builds in fp16 or fp32, not {precision!r}")
    dtype, np_dtype = _TYPES[precision]
    # trt.Weights keeps a raw pointer, so cast arrays must outlive the build.
    keep_alive = []

    def cast_array(values):
        array = np.ascontiguousarray(values, dtype=np_dtype)
        keep_alive.append(array)
        return array

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if quant_ctx is not None:
        from .quantization import configure_fp8_build

        configure_fp8_build(config, quant_ctx)

    def constant(values, name):
        values = cast_array(values)
        return _output(network.add_constant(values.shape, trt.Weights(values)), name, dtype)

    def elementwise(left, right, operation, name):
        return _output(network.add_elementwise(left, right, operation), name, dtype)

    def convolution(value, name, *, stride=1, padding=0, groups=1):
        kernel = weights[f"{name}.weight"]
        if kernel.ndim == 2:
            kernel = kernel[:, :, None, None]
        if f"{name}.bias" in weights:
            bias = trt.Weights(cast_array(weights[f"{name}.bias"]))
        else:
            bias = trt.Weights(dtype)
        if quant_ctx is not None and quant_ctx.should_quantize(name):
            value = quant_ctx.quantize_input(network, value, name)
            layer = network.add_convolution_nd(
                value, kernel.shape[0], kernel.shape[2:], trt.Weights(dtype), bias
            )
            layer.set_input(1, quant_ctx.kernel(network, name))
        else:
            layer = network.add_convolution_nd(
                value, kernel.shape[0], kernel.shape[2:], trt.Weights(cast_array(kernel)), bias
            )
        result = _output(layer, name, dtype)
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return result

    def normalization(value, name):
        gain = constant(weights[f"{name}.weight"].reshape(1, -1, 1, 1), f"{name}.weight")
        bias = constant(weights[f"{name}.bias"].reshape(1, -1, 1, 1), f"{name}.bias")
        layer = network.add_normalization_v2(value, gain, bias, 1 << 1)
        result = _output(layer, name, dtype)
        layer.epsilon = EPSILON
        return result

    inv_sqrt2 = constant(np.full((1, 1, 1, 1), 2**-0.5, dtype=np.float32), "inv_sqrt2")
    half = constant(np.full((1, 1, 1, 1), 0.5, dtype=np.float32), "half")
    one = constant(np.ones((1, 1, 1, 1), dtype=np.float32), "one")

    def gelu(value, name):
        scaled = elementwise(value, inv_sqrt2, _MUL, f"{name}.scaled")
        erf = _output(network.add_unary(scaled, trt.UnaryOperation.ERF), f"{name}.erf", dtype)
        gate = elementwise(erf, one, _ADD, f"{name}.gate")
        half_value = elementwise(value, half, _MUL, f"{name}.half")
        return elementwise(half_value, gate, _MUL, name)

    def channel_slice(value, start, count, name):
        batch, _, height, width = value.shape
        return _output(
            network.add_slice(value, (0, start, 0, 0), (batch, count, height, width), (1,) * 4),
            name,
            dtype,
        )

    def average(value, axes, name):
        return _output(network.add_reduce(value, trt.ReduceOperation.AVG, axes, True), name, dtype)

    def modulate(value, width, name):
        projected = convolution(value, f"{name}.projection_in")
        query = channel_slice(projected, 0, width, f"{name}.query")
        context = channel_slice(projected, width, width, f"{name}.context")
        terms = []
        for level, kernel in enumerate(KERNELS):
            context = convolution(
                context,
                f"{name}.focal_layers.{level}.0",
                padding=kernel // 2,
                groups=width,
            )
            context = gelu(context, f"{name}.local_gelu.{level}")
            gate = channel_slice(projected, 2 * width + level, 1, f"{name}.gate.{level}")
            terms.append(elementwise(context, gate, _MUL, f"{name}.local_term.{level}"))
        aggregated = elementwise(terms[0], terms[1], _ADD, f"{name}.local_sum")
        context = average(context, 1 << 2, f"{name}.mean_height")
        context = average(context, 1 << 3, f"{name}.mean_width")
        context = gelu(context, f"{name}.global_gelu")
        gate = channel_slice(projected, 2 * width + len(KERNELS), 1, f"{name}.global_gate")
        global_term = elementwise(context, gate, _MUL, f"{name}.global_term")
        aggregated = elementwise(aggregated, global_term, _ADD, f"{name}.aggregate")
        modulator = convolution(aggregated, f"{name}.projection_context")
        value = elementwise(query, modulator, _MUL, f"{name}.apply")
        return convolution(value, f"{name}.projection_out")

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the FocalNet input")
    hidden = pixels
    if dtype != trt.float32:
        hidden = _output(network.add_cast(pixels, dtype), "pixel_cast", dtype)
    hidden = convolution(hidden, f"{PATCH}.patch_embeddings.projection", stride=4)
    hidden = normalization(hidden, f"{PATCH}.norm")
    for stage, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
        stage_name = f"{ENCODER}.{stage}"
        for block in range(depth):
            name = f"{stage_name}.layers.{block}"
            modulated = modulate(
                normalization(hidden, f"{name}.norm1"), width, f"{name}.modulation"
            )
            hidden = elementwise(hidden, modulated, _ADD, f"{name}.modulation_residual")
            expanded = convolution(normalization(hidden, f"{name}.norm2"), f"{name}.mlp.fc1")
            contracted = convolution(gelu(expanded, f"{name}.mlp.gelu"), f"{name}.mlp.fc2")
            hidden = elementwise(hidden, contracted, _ADD, f"{name}.mlp_residual")
        if stage + 1 < len(WIDTHS):
            hidden = convolution(hidden, f"{stage_name}.downsample.projection", stride=2)
            hidden = normalization(hidden, f"{stage_name}.downsample.norm")

    hidden = normalization(hidden, "focalnet.layernorm")
    pooled = average(hidden, (1 << 2) | (1 << 3), "pool")
    classifier = convolution(pooled, "classifier")
    reshape = network.add_shuffle(classifier)
    logits = _output(reshape, "reshape_logits", dtype)
    reshape.reshape_dims = (1, CLASSES)
    if dtype != trt.float32:
        logits = _output(network.add_cast(logits, trt.float32), "logits_cast")
    if tuple(logits.shape) != (1, CLASSES):
        raise RuntimeError("Unexpected FocalNet output shape")
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the FocalNet classifier")
    return bytes(plan)
