# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an FP32 MobileNetV1 image-classification bundle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import load_folded_weights, read_config

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("mobilenet_v1 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mobilenet_v1 does not support max_prefill_tokens")
    if request.task != "image_to_class_scores" or request.precision.lower() != "fp32":
        raise ValueError("MobileNetV1 requires image_to_class_scores at FP32 precision")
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
    ):
        raise ValueError("Unsupported MobileNetV1 build option")

    cfg = read_config(request.model_dir)
    if request.image_height not in (None, cfg.input_image_h) or request.image_width not in (
        None,
        cfg.input_image_w,
    ):
        raise ValueError(
            f"MobileNetV1 requires {cfg.input_image_h}x{cfg.input_image_w} inputs for this checkpoint"
        )

    from .graph import build_engine

    weights = load_folded_weights(request.model_dir, cfg)
    plan = build_engine(cfg, weights, verbose=request.verbose)
    writer.set_header(family="mobilenet_v1", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("runtime.json", cfg.to_runtime_json())
