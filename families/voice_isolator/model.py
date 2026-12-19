# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from safetensors import safe_open

from .config import validate_config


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
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("voice_isolator does not support max_prefill_tokens")
    if request.task != "audio_to_audio" or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("voice_isolator supports only fp32 audio_to_audio on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("voice_isolator supports batch one without parallel sharding")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.max_sequence_length is not None
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError(
            "voice_isolator does not support quantization, mixed precision, MTP or text/image/video profiles"
        )
    checkpoint = Path(request.model_dir) / "denoiser.safetensors"
    config, weights = _load_checkpoint(checkpoint)
    from .graph import compile_engine

    plan = compile_engine(weights, config, 801, request.verbose)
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
