# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the FocalNet Tiny classifier."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import IMAGE_SIZE, load_weights, read_metadata

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("focalnet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("focalnet does not support max_prefill_tokens")
    precision = request.precision.lower()
    if request.task != "image_to_class_scores" or precision not in ("fp16", "fp32"):
        raise ValueError("FocalNet Tiny requires image_to_class_scores at FP16 or FP32 precision")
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
        raise ValueError("Unsupported FocalNet Tiny build option")

    metadata = read_metadata(request.model_dir)
    weights = load_weights(request.model_dir)
    from .graph import build_engine

    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import calibrate_focalnet

        quant_ctx = calibrate_focalnet(weights, request.quantization, precision=precision)
    plan = build_engine(weights, request.verbose, precision, quant_ctx)
    writer.set_header(family="focalnet", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", metadata)
