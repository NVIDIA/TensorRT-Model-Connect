# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the ConvNeXt V2 classifier as a strongly typed TensorRT network (fp16 or FP32)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import CLASSES, DEPTHS, IMAGE_SIZE, STEM, WIDTHS, load_weights, read_metadata

PRECISIONS = ("fp16", "fp32")

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("convnextv2 does not support dynamic_kv_cache")
    precision = request.precision.lower()
    if request.task != "image_to_class_scores" or precision not in PRECISIONS:
        raise ValueError("ConvNeXt V2 requires image_to_class_scores at fp16 or FP32 precision")

    if (
        request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.image_height not in (None, IMAGE_SIZE)
        or request.image_width not in (None, IMAGE_SIZE)
    ):
        raise ValueError("Unsupported ConvNeXt V2 build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("convnextv2 does not support max_prefill_tokens")

    metadata = read_metadata(request.model_dir)
    weights = load_weights(request.model_dir)
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import calibrate_convnextv2

        quant_ctx = calibrate_convnextv2(weights, request.quantization, precision=precision)
    plan = _build_engine(weights, request.verbose, precision=precision, quant_ctx=quant_ctx)
    writer.set_header(family="convnextv2", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", metadata)


def _build_engine(weights, verbose, precision="fp16", quant_ctx=None):
    """Serialized plan in ``precision`` (fp16 or fp32); pixels and logits stay FP32.

    fp16 runs the convolutions, layer norms, GELU and residual stream in fp16. The
    Global Response Normalization statistics, the pooling, the final layer norm and the
    classifier stay FP32; a weight beyond the fp16 range fails the build. ``quant_ctx``
    (fp16 only) runs the projections it names as FP8; see ``quantization.py``.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"ConvNeXt V2 precision must be fp16 or fp32, got {precision!r}")
    import tensorrt as trt

    from . import graph

    dtype = trt.float16 if precision == "fp16" else trt.float32
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT 11 networks are strongly typed by default.
    network = builder.create_network()
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    if dtype == trt.float32:
        config.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        from .quantization import configure_fp8_build

        configure_fp8_build(config, quant_ctx)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)

    def parameters(prefix):
        return weights[f"{prefix}.weight"], weights[f"{prefix}.bias"]

    keep = []

    def convolution(value, prefix, *, stride=1, padding=0, groups=1):
        kernel, bias = parameters(prefix)
        # A linear layer over channels is exactly a 1x1 convolution on NCHW.
        if kernel.ndim == 2:
            kernel = kernel[:, :, None, None]
        work_dtype = value.dtype
        bias = graph.host_array(bias, work_dtype)
        keep.append(bias)
        if quant_ctx is not None and quant_ctx.should_quantize(prefix):
            value = quant_ctx.quantize_input(network, value, prefix)
            layer = network.add_convolution_nd(
                value, kernel.shape[0], kernel.shape[2:], trt.Weights(work_dtype), bias
            )
            if layer is not None:
                layer.set_input(1, quant_ctx.kernel(network, prefix))
        else:
            kernel = graph.host_array(kernel, work_dtype)
            keep.append(kernel)
            layer = network.add_convolution_nd(
                value, kernel.shape[0], kernel.shape[2:], kernel, bias
            )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected convolution {prefix}")
        layer.stride_nd = (stride, stride)
        layer.padding_nd = (padding, padding)
        layer.num_groups = groups
        return graph.output(layer, work_dtype)

    def layer_norm(value, prefix, epsilon=1e-6):
        gain, bias = parameters(prefix)
        layer = network.add_normalization_v2(
            value,
            graph.constant(network, gain.reshape(1, -1, 1, 1), value.dtype),
            graph.constant(network, bias.reshape(1, -1, 1, 1), value.dtype),
            1 << 1,
        )
        if layer is None:
            raise RuntimeError(f"TensorRT rejected LayerNorm {prefix}")
        layer.epsilon = epsilon
        return graph.output(layer, value.dtype)

    mul = trt.ElementWiseOperation.PROD
    add = trt.ElementWiseOperation.SUM

    def gelu(value):
        def scalar(number):
            return graph.scalar(network, number, value.dtype)

        scaled = graph.elementwise(network, value, scalar(2**-0.5), mul)
        erf = graph.output(network.add_unary(scaled, trt.UnaryOperation.ERF), value.dtype)
        gate = graph.elementwise(network, erf, scalar(1), add)
        half = graph.elementwise(network, value, scalar(0.5), mul)
        return graph.elementwise(network, half, gate, mul)

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, IMAGE_SIZE, IMAGE_SIZE))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the ConvNeXt V2 input")
    hidden = convolution(graph.cast(network, pixels, dtype), f"{STEM}.patch_embeddings", stride=4)
    hidden = layer_norm(hidden, f"{STEM}.layernorm")
    for stage, (width, depth) in enumerate(zip(WIDTHS, DEPTHS, strict=True)):
        prefix = f"convnextv2.encoder.stages.{stage}"
        if stage:
            hidden = layer_norm(hidden, f"{prefix}.downsampling_layer.0")
            hidden = convolution(hidden, f"{prefix}.downsampling_layer.1", stride=2)
        for index in range(depth):
            block = f"{prefix}.layers.{index}"
            shortcut = hidden
            hidden = convolution(hidden, f"{block}.dwconv", padding=3, groups=width)
            hidden = layer_norm(hidden, f"{block}.layernorm")
            hidden = gelu(convolution(hidden, f"{block}.pwconv1"))
            hidden = graph.global_response_norm(network, hidden, *parameters(f"{block}.grn"))
            hidden = convolution(hidden, f"{block}.pwconv2")
            hidden = graph.elementwise(network, shortcut, hidden, add)

    # Pooling, the final layer norm and the classifier run in FP32.
    hidden = graph.cast(network, hidden, trt.float32)
    hidden = graph.reduce(network, hidden, trt.ReduceOperation.AVG, graph.SPATIAL_AXES)
    hidden = layer_norm(hidden, "convnextv2.layernorm", epsilon=1e-12)
    classifier = convolution(hidden, "classifier")
    reshape = network.add_shuffle(classifier)
    if reshape is None:
        raise RuntimeError("TensorRT rejected the ConvNeXt V2 output reshape")
    reshape.reshape_dims = (1, CLASSES)
    logits = graph.output(reshape)
    if tuple(logits.shape) != (1, CLASSES):
        raise RuntimeError("Unexpected ConvNeXt V2 output shape")
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the ConvNeXt V2 classifier")
    return bytes(plan)
