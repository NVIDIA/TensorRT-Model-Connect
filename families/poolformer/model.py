# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a PoolFormer image classification bundle."""

from __future__ import annotations

from pathlib import Path

from . import config


def build(request, writer):
    """Write one fixed-shape fp16 or FP32 PoolFormer engine and its task metadata.

    ``quantization="fp8"`` (fp16 only) quantizes the MLP convolutions at build time; see
    ``quantization.py``.
    """
    if request.dynamic_kv_cache:
        raise NotImplementedError("poolformer does not support dynamic_kv_cache")
    options = (
        ("task", request.task, ("image_to_class_scores",)),
        ("backend", request.backend, ("trt",)),
        ("precision", request.precision, ("fp16", "fp32")),
        ("max_batch_size", request.max_batch_size, (1,)),
        ("tensor_parallel_size", request.tensor_parallel_size, (1,)),
        ("context_parallel_size", request.context_parallel_size, (1,)),
        ("max_sequence_length", request.max_sequence_length, (None, 1)),
        ("video_num_frames", request.video_num_frames, (None,)),
        ("quantization", request.quantization, (None, "none", "fp8")),
        ("fp32_layers", request.fp32_layers, ((),)),
        ("mtp_seq_len", request.mtp_seq_len, (None,)),
        ("graph_transform", request.graph_transform, (None,)),
    )
    for name, value, allowed in options:
        if value not in allowed:
            raise ValueError(f"PoolFormer does not support {name}={value!r}")

    model_dir = Path(request.model_dir)
    cfg = config.resolve(model_dir)
    if any(
        size not in (None, cfg.image_size) for size in (request.image_height, request.image_width)
    ):
        raise ValueError(f"PoolFormer requires the checkpoint's {cfg.image_size}-pixel square crop")

    from safetensors.numpy import load_file

    from . import graph

    weights_path = model_dir / "model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"PoolFormer checkpoint is missing {weights_path.name}")
    weights = load_file(weights_path)
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import calibrate_poolformer

        quant_ctx = calibrate_poolformer(
            weights, cfg, request.quantization, precision=request.precision
        )
    plan = graph.serialize(
        weights,
        cfg,
        verbose=bool(request.verbose),
        precision=request.precision,
        quant_ctx=quant_ctx,
    )

    writer.set_header(family="poolformer", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "image_size": cfg.image_size,
            "resize_shortest_edge": cfg.resize_shortest_edge,
            "image_mean": cfg.image_mean,
            "image_std": cfg.image_std,
            "labels": cfg.labels,
            "vocabulary_id": cfg.vocabulary_id,
        },
    )
