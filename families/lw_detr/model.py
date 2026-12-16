# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an LW-DETR image-to-boxes bundle."""

from pathlib import Path

from .checkpoint import SCORE_THRESHOLD, TOP_K, read_config


def build(request, writer):
    if request.task != "image_to_boxes" or request.backend != "trt":
        raise ValueError("LW-DETR requires task=image_to_boxes and backend=trt")
    if request.precision != "fp32":
        raise ValueError("LW-DETR requires fp32 precision")
    if request.dynamic_kv_cache:
        raise NotImplementedError("lw_detr does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lw_detr does not support max_prefill_tokens")
    if (
        request.max_sequence_length not in (None, 1)
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.video_num_frames is not None
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("Unsupported LW-DETR build options")

    model_dir = Path(request.model_dir)
    config = read_config(model_dir)
    if (
        request.image_height is not None and request.image_height != config.input_height
    ) or (
        request.image_width is not None and request.image_width != config.input_width
    ):
        raise ValueError(
            f"LW-DETR requires fixed input dimensions {config.input_height}x{config.input_width}"
        )

    import tensorrt as trt

    from .graph import Graph
    from .weights import load_weights

    weights = load_weights(model_dir, config)
    severity = trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING
    logger = trt.Logger(severity)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 1
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)

    pixels = network.add_input(
        "pixel_values", trt.float32, (1, 3, config.input_height, config.input_width)
    )
    logits, pred_boxes = Graph(network, weights).outputs(pixels, config)
    if (
        logits.dtype != trt.float32
        or tuple(logits.shape) != (1, config.num_queries, config.num_classes)
        or pred_boxes.dtype != trt.float32
        or tuple(pred_boxes.shape) != (1, config.num_queries, 4)
    ):
        raise RuntimeError("Invalid LW-DETR graph output contract")
    logits.name = "logits"
    pred_boxes.name = "pred_boxes"
    network.mark_output(logits)
    network.mark_output(pred_boxes)

    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("TensorRT could not build the LW-DETR network")

    writer.set_header(family="lw_detr", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", bytes(plan))
    writer.add_json(
        "runtime.json",
        {
            "input_image_h": config.input_height,
            "input_image_w": config.input_width,
            "image_mean": list(config.image_mean),
            "image_std": list(config.image_std),
            "num_queries": config.num_queries,
            "num_classes": config.num_classes,
            "score_threshold": SCORE_THRESHOLD,
            "top_k": TOP_K,
        },
    )
