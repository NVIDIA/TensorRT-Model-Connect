# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a float16 or float32 TensorRT bundle for MaskFormer semantic segmentation."""

from pathlib import Path

import tensorrt as trt

from . import config, weights
from . import graph as g
from .pixel_decoder import build_mask_features
from .swin import build_backbone
from .transformer_decoder import build_semantic_scores

_TASK = "image_to_semantic_segmentation"
_WORK_TYPES = {"fp16": trt.float16, "fp32": trt.float32}


def _engine(
    weight_map, profile: config.MaskFormerConfig, *, precision: str, verbose: bool
) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, 3, profile.image_height, profile.image_width)
    )
    # The engine I/O stays float32; the graph runs in the work type.
    work = g.cast(network, pixels, _WORK_TYPES[precision])
    pyramid = build_backbone(network, work, weight_map, profile)
    masks = build_mask_features(network, pyramid, weight_map)
    scores = build_semantic_scores(network, pyramid[-1], masks, weight_map)
    scores = g.cast(network, scores, trt.float32)
    scores.name = "semantic_scores"
    network.mark_output(scores)
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("MaskFormer TensorRT engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    """Build the supported semantic segmentation Task at one static image size."""

    if request.task != _TASK or request.backend != "trt":
        raise ValueError(f"MaskFormer requires task={_TASK} and backend=trt")
    precision = str(request.precision).lower()
    if precision not in _WORK_TYPES:
        raise ValueError("MaskFormer supports FP16 and FP32 precision")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("MaskFormer does not support quantization or mixed precision")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("MaskFormer requires an image batch of one on a single GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("maskformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("maskformer does not support max_prefill_tokens")
    if any(
        (
            request.video_num_frames is not None,
            request.max_sequence_length not in (None, 1),
            request.mtp_seq_len is not None,
        )
    ):
        raise ValueError("MaskFormer only accepts image inference options")
    model_dir = Path(request.model_dir)
    profile = config.load(model_dir, request.image_height, request.image_width)
    engine = _engine(
        weights.load(model_dir), profile, precision=precision, verbose=bool(request.verbose)
    )
    writer.set_header(family="maskformer", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", engine)
    writer.add_json(
        "runtime.json",
        {
            "input_height": profile.image_height,
            "input_width": profile.image_width,
            "score_height": profile.image_height // config.PATCH_SIZE,
            "score_width": profile.image_width // config.PATCH_SIZE,
            "num_classes": config.NUM_LABELS,
            "rescale_factor": config.RESCALE,
            "image_mean": list(profile.image_mean),
            "image_std": list(profile.image_std),
            "labels": list(profile.labels),
        },
    )
