# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a Conditional DETR image-to-boxes bundle."""

from pathlib import Path

from .checkpoint import read_config


def _image_profile(config, image_height, image_width):
    longest = config.preprocessing["longest_edge"]
    height = longest if image_height is None else image_height
    width = longest if image_width is None else image_width
    if not 0 < height <= longest or not 0 < width <= longest:
        raise ValueError(
            "Conditional DETR image profile limits must be within the processor's longest edge"
        )
    shortest = config.preprocessing["shortest_edge"]
    # A one-pixel short side remains unchanged when rounding longest / long_side gives 1.
    if min(height, width) < shortest and 3 * max(height, width) <= 2 * longest:
        raise ValueError("Conditional DETR image profile cannot fit a resized image")
    return height, width


def build(request, writer):
    if request.task != "image_to_boxes" or request.backend != "trt":
        raise ValueError("Conditional DETR requires task=image_to_boxes and backend=trt")
    if request.precision not in ("fp16", "fp32"):
        raise ValueError("Conditional DETR requires fp16 or fp32 precision")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"conditional_detr supports quantization fp8 or none; got {request.quantization!r}"
        )
    if request.quantization == "fp8" and request.precision != "fp16":
        raise ValueError("Conditional DETR FP8 needs precision fp16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("conditional_detr does not support dynamic_kv_cache")
    if (
        request.max_sequence_length not in (None, 1)
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("Unsupported Conditional DETR build options")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("conditional_detr does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    config = read_config(model_dir)
    height, width = _image_profile(config, request.image_height, request.image_width)
    shortest = config.preprocessing["shortest_edge"]

    import numpy as np
    import tensorrt as trt
    from .weights import load_weights

    from .graph import Graph

    weights = load_weights(model_dir, config)
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import quant_context

        quant_ctx = quant_context(config, weights, "fp8", precision=request.precision)
    severity = trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if quant_ctx is not None:
        from .quantization import configure_fp8_build

        configure_fp8_build(options, quant_ctx)
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, -1, -1))
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "pixel_values",
        (1, 3, 1, 1),
        (1, 3, min(height, shortest), min(width, shortest)),
        (1, 3, height, width),
    )
    if options.add_optimization_profile(profile) < 0:
        raise ValueError("Could not add the Conditional DETR image profile")
    work_dtype = np.float16 if request.precision == "fp16" else np.float32
    logits, boxes = Graph(network, weights, work_dtype, quant_ctx).outputs(pixels, config)
    if (
        logits.dtype != trt.float32
        or tuple(logits.shape) != (1, config.num_queries, config.num_classes)
        or boxes.dtype != trt.float32
        or tuple(boxes.shape) != (1, config.num_queries, 4)
    ):
        raise RuntimeError("Invalid Conditional DETR graph output contract")
    logits.name = "logits"
    boxes.name = "pred_boxes"
    network.mark_output(logits)
    network.mark_output(boxes)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the Conditional DETR network")

    writer.set_header(family="conditional_detr", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", bytes(plan))
    writer.add_json(
        "runtime.json",
        {
            **config.preprocessing,
            "input_image_h": height,
            "input_image_w": width,
            "num_queries": config.num_queries,
            "num_classes": config.num_classes,
        },
    )
