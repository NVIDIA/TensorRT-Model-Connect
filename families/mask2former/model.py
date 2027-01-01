# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a Mask2Former semantic-segmentation bundle.

One engine (float16 by default, or float32) maps the preprocessed image to the semantic scores the reference
post-processor computes before its final resize: Swin backbone, pixel decoder, masked-attention decoder, class
probabilities and the einsum with the sigmoid of the resized mask logits. The native runtime owns the image
preprocessing, the final bilinear resize to the original image size and the argmax.
"""

from __future__ import annotations

from pathlib import Path

import tensorrt as trt

from . import config as config_module
from . import graph as g
from . import weights as weights_module
from .config import SEMANTIC_SCORE_SIZE, Mask2FormerConfig
from .pixel_decoder import build_pixel_decoder
from .quantization import configure_fp8_build, quantize_mask2former
from .swin import build_backbone
from .transformer_decoder import build_semantic_scores

_TASK = "image_to_semantic_segmentation"
_WORK_TYPES = {"fp16": trt.float16, "fp32": trt.float32}


def _build_engine(
    weights, config: Mask2FormerConfig, *, precision: str, verbose: bool, quant=None
) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, 3, config.image_height, config.image_width)
    )
    # The engine I/O stays float32; the graph runs in the work type.
    work = g.cast(network, pixels, _WORK_TYPES[precision])
    features = build_backbone(network, work, weights, config, quant)
    multi_scale, mask_features = build_pixel_decoder(network, features, weights, config, quant)
    scores = build_semantic_scores(network, multi_scale, mask_features, weights, config)
    scores = g.cast(network, scores, trt.float32)
    scores.name = "semantic_scores"
    network.mark_output(scores)

    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    # The checkpoint is float32 and so is the reference; TF32 would round every matrix product to 10 mantissa bits.
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    configure_fp8_build(builder_config, quant)
    plan = builder.build_serialized_network(network, builder_config)
    if plan is None:
        raise RuntimeError("mask2former engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build one Mask2Former bundle for `image_to_semantic_segmentation`."""

    if request.task != _TASK:
        raise ValueError(f"mask2former supports only task={_TASK}")
    if request.backend != "trt":
        raise ValueError("mask2former supports only backend=trt")
    precision = str(request.precision).lower()
    if precision not in _WORK_TYPES:
        raise ValueError(f"mask2former builds at fp16 or fp32, got precision={precision}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(
            f"mask2former supports quantization fp8 or none, got {request.quantization!r}"
        )
    if request.quantization == "fp8" and precision != "fp16":
        raise ValueError(f"mask2former FP8 needs precision fp16, got {precision!r}")
    if request.fp32_layers:
        raise NotImplementedError("mask2former does not support mixed-precision layers")
    if request.max_batch_size != 1:
        raise NotImplementedError("mask2former builds one image per run (max_batch_size=1)")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("mask2former does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("mask2former does not support context parallelism")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mask2former does not support dynamic_kv_cache")
    if request.video_num_frames is not None:
        raise NotImplementedError("mask2former does not support video_num_frames")
    if request.max_sequence_length not in {None, 1}:
        raise NotImplementedError("mask2former has no sequence length to configure")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("mask2former does not support MTP speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mask2former does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    config = config_module.load(model_dir)
    for value, expected, name in (
        (request.image_height, config.image_height, "image_height"),
        (request.image_width, config.image_width, "image_width"),
    ):
        if value is not None and value != expected:
            raise NotImplementedError(
                f"mask2former builds at its processor size {config.image_height}x{config.image_width}; "
                f"{name}={value} is not supported"
            )
    weights = weights_module.load(model_dir, config)
    quant = None
    if request.quantization not in (None, "none"):
        quant = quantize_mask2former(config, weights, request.quantization, precision=precision)
    plan = _build_engine(
        weights, config, precision=precision, verbose=bool(request.verbose), quant=quant
    )

    writer.set_header(family="mask2former", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "input_height": config.image_height,
            "input_width": config.image_width,
            "score_height": SEMANTIC_SCORE_SIZE,
            "score_width": SEMANTIC_SCORE_SIZE,
            "num_classes": config.num_labels,
            "rescale_factor": config.rescale_factor,
            "image_mean": list(config.image_mean),
            "image_std": list(config.image_std),
            "labels": list(config.labels),
        },
    )
