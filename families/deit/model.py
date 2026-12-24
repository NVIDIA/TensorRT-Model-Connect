# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a distilled DeiT classification bundle."""

from pathlib import Path

from . import config

# Encoder work type per build precision. fp16 keeps float32 engine I/O, float32
# layer-norm statistics and a float32 head.
_WORK_DTYPES = {"fp16": "float16", "fp32": "float32"}


def build(request, writer):
    """Write one fixed-shape DeiT engine (fp16 or fp32) and its task metadata."""
    options = (
        ("task", request.task, ("image_to_class_scores",)),
        ("backend", request.backend, ("trt",)),
        ("precision", request.precision, tuple(_WORK_DTYPES)),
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
            raise ValueError(f"DeiT does not support {name}={value!r}")
    if request.quantization == "fp8" and request.precision != "fp16":
        # FP8 inside the fp32 graph is slower than plain fp16, so FP8 uses the fp16 graph.
        raise ValueError("DeiT quantization=fp8 requires precision=fp16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("deit does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("deit does not support max_prefill_tokens")
    model_dir = Path(request.model_dir)
    if request.quantization == "fp8":
        from .quantization import check_not_quantized

        check_not_quantized(model_dir)
    cfg = config.resolve(model_dir)
    if any(
        size not in (None, cfg.image_size) for size in (request.image_height, request.image_width)
    ):
        raise ValueError(f"DeiT requires the checkpoint's {cfg.image_size}-pixel square crop")

    import numpy as np
    from safetensors.numpy import load_file

    from . import graph

    weights = load_file(model_dir / "model.safetensors")
    quant = None
    if request.quantization == "fp8":
        from .quantization import quantize

        quant = quantize(cfg, weights, "fp8")
    dtype = np.float16 if _WORK_DTYPES[request.precision] == "float16" else np.float32
    plan = graph.serialize(weights, cfg, verbose=request.verbose, dtype=dtype, quant=quant)
    writer.set_header(family="deit", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "image_size": cfg.image_size,
            "resize_size": cfg.resize_size,
            "image_mean": cfg.image_mean,
            "image_std": cfg.image_std,
            "labels": cfg.labels,
            "vocabulary_id": cfg.vocabulary_id,
        },
    )
