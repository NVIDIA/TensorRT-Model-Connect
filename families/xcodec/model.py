# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the native X-Codec encode and decode plans (fp16 by default, or FP32)."""

from pathlib import Path
import uuid

from .profile import (
    CODEBOOK_SIZE,
    CODEBOOKS,
    HOP,
    MAX_SAMPLES,
    SAMPLE_RATE,
    read_json,
    validate_config,
)


# fp16 (the default) runs the convolutions and the HuBERT transformer in float16; fp32 runs
# every layer in float32. The quantizer stays float32 in both.
PRECISIONS = ("fp16", "fp32")


def build(request, writer):
    precision = str(request.precision).lower()
    if (request.task, request.backend) != ("audio_codec", "trt") or precision not in PRECISIONS:
        raise ValueError("X-Codec requires the fp16 or FP32 audio_codec Task on TensorRT")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("X-Codec supports a single clip without sharding")
    if request.dynamic_kv_cache:
        raise NotImplementedError("xcodec does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("xcodec does not support max_prefill_tokens")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("X-Codec requires the default audio build options")

    from safetensors.numpy import load_file

    from .graph import compile_engines

    root = Path(request.model_dir)
    validate_config(read_json(root / "config.json"), read_json(root / "preprocessor_config.json"))
    weights = load_file(root / "model.safetensors")

    writer.set_header(family="xcodec", task=request.task, backend=request.backend)
    for mode, serialized in compile_engines(weights, request.verbose, precision):
        writer.add_bytes(f"{mode}.plan", serialized)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "sample_rate": SAMPLE_RATE,
            "channels": 1,
            "codebooks": CODEBOOKS,
            "codebook_size": CODEBOOK_SIZE,
            "hop_length": HOP,
            "max_samples": MAX_SAMPLES,
            "codec_id": f"xcodec-hubert-general-{precision}:v1:" + uuid.uuid4().hex,
        },
    )
