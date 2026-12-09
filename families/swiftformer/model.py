# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the FP32 SwiftFormer XS classifier."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import IMAGE_SIZE, load_weights, read_metadata

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("swiftformer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("swiftformer does not support max_prefill_tokens")
    if request.task != "image_to_class_scores" or request.precision.lower() != "fp32":
        raise ValueError("SwiftFormer requires image_to_class_scores at FP32 precision")
    if (
        request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.image_height not in (None, IMAGE_SIZE)
        or request.image_width not in (None, IMAGE_SIZE)
    ):
        raise ValueError("Unsupported SwiftFormer build option")

    metadata = read_metadata(request.model_dir)
    weights = load_weights(request.model_dir)

    from .graph import build_engine

    plan = build_engine(weights, request.verbose)
    writer.set_header(family="swiftformer", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", metadata)
