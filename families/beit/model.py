# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an FP32 DiT Base RVL-CDIP classification bundle."""

from pathlib import Path

from .checkpoint import load_weights
from .config import CHECKPOINT_ID, IMAGE_SIZE, load_config


def build(request, writer) -> None:
    if request.task != "image_to_class_scores":
        raise ValueError("BEiT requires task=image_to_class_scores")
    if request.backend != "trt":
        raise ValueError("BEiT requires backend=trt")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise ValueError("BEiT supports unquantized FP32")
    if request.fp32_layers or request.graph_transform is not None:
        raise ValueError("BEiT has a fixed FP32 graph")
    if request.max_batch_size != 1:
        raise ValueError("BEiT supports one image per request")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError("BEiT does not support parallel builds")
    if request.image_height not in (None, IMAGE_SIZE) or request.image_width not in (
        None,
        IMAGE_SIZE,
    ):
        raise ValueError(f"BEiT requires {IMAGE_SIZE} by {IMAGE_SIZE} model inputs")
    if request.dynamic_kv_cache:
        raise NotImplementedError("beit does not support dynamic_kv_cache")
    if (
        request.max_sequence_length not in (None, 1)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("BEiT requires a static image-only build")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("beit does not support max_prefill_tokens")

    from .graph import build_engine

    directory = Path(request.model_dir)
    config = load_config(directory)
    weights = load_weights(directory, config)
    plan = build_engine(config, weights, request.verbose)
    writer.set_header(family="beit", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {"image_size": IMAGE_SIZE, "labels": list(config.labels), "vocabulary_id": CHECKPOINT_ID},
    )
