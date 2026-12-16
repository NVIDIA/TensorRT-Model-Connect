# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build one EdgeTAM prompted image-segmentation bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import load_config
from .graph import build_mask_decoder_engine, build_vision_encoder_engine
from .weights import load_decoder_archive, load_vision_archive


if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


_SUPPORTED_TASKS = frozenset({"image_points_to_masks", "image_box_to_masks"})
_SUPPORTED_PRECISIONS = frozenset({"fp32", "fp16"})


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    """Validate build options, build the EdgeTAM engines, and write one bundle."""
    if request.backend != "trt":
        raise ValueError(f"edgetam supports only backend='trt', got {request.backend!r}")
    if request.task not in _SUPPORTED_TASKS:
        raise ValueError(
            f"edgetam supports only tasks {sorted(_SUPPORTED_TASKS)}, got {request.task!r}"
        )
    if request.precision not in _SUPPORTED_PRECISIONS:
        raise ValueError(
            f"edgetam supports only precision in {sorted(_SUPPORTED_PRECISIONS)}, "
            f"got {request.precision!r}"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("edgetam does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("edgetam does not support max_prefill_tokens")
    if request.max_sequence_length not in {None, 1}:
        raise NotImplementedError("edgetam does not support max_sequence_length")
    if request.image_height is not None:
        raise NotImplementedError("edgetam does not support overriding image_height")
    if request.image_width is not None:
        raise NotImplementedError("edgetam does not support overriding image_width")
    if request.video_num_frames is not None:
        raise NotImplementedError("edgetam does not support video_num_frames")
    if request.max_batch_size != 1:
        raise NotImplementedError("edgetam supports only max_batch_size=1")
    if request.tensor_parallel_size != 1:
        raise NotImplementedError("edgetam does not support tensor parallelism")
    if request.context_parallel_size != 1:
        raise NotImplementedError("edgetam does not support context parallelism")
    if request.quantization not in {None, "none"}:
        raise NotImplementedError("edgetam does not support quantization")
    if request.fp32_layers:
        raise NotImplementedError("edgetam does not support fp32_layers overrides")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("edgetam does not support MTP speculative decoding")

    model_dir = Path(request.model_dir)
    config = load_config(model_dir)
    vision_archive = load_vision_archive(model_dir)
    decoder_archive = load_decoder_archive(model_dir)

    vision_plan = build_vision_encoder_engine(
        vision_archive, config, request.precision, verbose=bool(request.verbose)
    )
    decoder_plan = build_mask_decoder_engine(
        decoder_archive, config, request.precision, verbose=bool(request.verbose)
    )

    writer.set_header(family="edgetam", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", config.runtime_metadata())
    writer.add_bytes("vision_encoder.plan", vision_plan)
    writer.add_bytes("mask_decoder.plan", decoder_plan)
