# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from safetensors import safe_open

from .config import validate_config

PRECISIONS = ("fp16", "fp32")


def _load_checkpoint(checkpoint):
    with safe_open(checkpoint, framework="np") as reader:
        metadata = reader.metadata() or {}
        if (
            metadata.get("format") != "inworld-voice-isolation"
            or metadata.get("voice_policy") != "foreground"
        ):
            raise ValueError("voice_isolator requires the foreground voice isolation checkpoint")
        config = validate_config(json.loads(metadata.get("config", "null")))
        weights = {key: reader.get_tensor(key) for key in reader.keys()}
    return config, weights


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("voice_isolator does not support dynamic_kv_cache")
    precision = str(request.precision).lower()
    if request.task != "audio_to_audio" or request.backend != "trt" or precision not in PRECISIONS:
        raise ValueError("voice_isolator supports fp16 or FP32 audio_to_audio on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("voice_isolator supports batch one without parallel sharding")
    quantization = None if request.quantization in {None, "none"} else request.quantization
    if quantization not in {None, "fp8"}:
        raise ValueError(f"voice_isolator supports quantization fp8 or none; got {quantization!r}")
    if quantization == "fp8" and precision != "fp16":
        raise ValueError("voice_isolator FP8 needs precision fp16")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError(
            "voice_isolator does not support mixed precision, MTP or text/image/video profiles"
        )
    checkpoint = Path(request.model_dir) / "denoiser.safetensors"
    config, weights = _load_checkpoint(checkpoint)
    from .graph import compile_engine

    quant = None
    if quantization == "fp8":
        from .quantization import fp8_projections

        quant = fp8_projections(config, weights, quantization, precision)
    plan = compile_engine(weights, config, 801, request.verbose, precision, quant)
    writer.set_header(family="voice_isolator", task=request.task, backend=request.backend)
    writer.add_bytes("isolate.plan", plan)
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            sample_rate=48000,
            samples=384000,
            n_fft=2048,
            hop_length=480,
            frames=801,
            correction_bound=0.5,
            mode="offline",
        ),
    )
