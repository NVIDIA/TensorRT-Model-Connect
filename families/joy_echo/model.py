# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the complete fixed Echo 1.5 DMD audio-video profile."""

import json
from pathlib import Path
import tempfile


def build(request, writer):
    if request.task != "text_to_audio_video":
        raise ValueError("joy_echo supports text_to_audio_video")
    if request.backend != "trt" or request.precision != "fp32":
        raise NotImplementedError("joy_echo builds backend=trt with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("joy_echo does not support dynamic_kv_cache")
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
    ):
        raise NotImplementedError("joy_echo builds one caption on one GPU")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("joy_echo losslessly promotes the published weights to FP32")
    if request.max_sequence_length not in (None, 1024) or request.mtp_seq_len is not None:
        raise NotImplementedError("joy_echo builds the 1024-token text profile without MTP")
    if (
        request.image_height not in (None, 256)
        or request.image_width not in (None, 256)
        or request.video_num_frames not in (None, 9)
    ):
        raise NotImplementedError("joy_echo builds nine 256x256 video frames")
    directory = Path(request.model_dir)
    index = json.loads((directory / "modular_model_index.json").read_text())
    release = json.loads((directory / "echo15_full_dmd/checkpoint.json").read_text())
    if index.get("_class_name") != "EchoModularPipeline" or release != {
        "schema_version": 1,
        "name": "echo15_full_dmd",
        "precision": "bf16",
        "files": {"model": "model.safetensors"},
    }:
        raise ValueError("joy_echo requires the published Echo 1.5 merged BF16 DMD release")
    import torch
    from diffusers import (
        AutoencoderKLLTX2Audio,
        AutoencoderKLLTX2Video,
        LTX2VideoTransformer3DModel,
    )
    from diffusers.pipelines.ltx2.connectors import LTX2TextConnectors
    from diffusers.pipelines.ltx2.vocoder import LTX2VocoderWithBWE
    from transformers import AutoTokenizer
    from . import graph
    from .weights import load_component, load_text

    tokenizer = AutoTokenizer.from_pretrained(directory / "gemma", local_files_only=True)
    if tokenizer.bos_token_id != 2 or tokenizer.pad_token_id != 0:
        raise ValueError("joy_echo requires the published Gemma tokenizer")

    def text():
        return graph.TextGraph(
            load_text(directory),
            load_component(directory, "connectors", LTX2TextConnectors),
            publisher_precision=True,
        )

    def denoiser():
        model = load_component(directory, "transformer", LTX2VideoTransformer3DModel)
        cfg = model.config
        if (
            cfg.num_layers,
            cfg.num_attention_heads,
            cfg.attention_head_dim,
            cfg.audio_num_attention_heads,
            cfg.audio_attention_head_dim,
        ) != (48, 32, 128, 32, 64) or not (
            cfg.use_prompt_adaln_single and cfg.gated_attn and cfg.audio_gated_attn
        ):
            raise NotImplementedError(
                "joy_echo requires its complete LTX 2.3 audio-video transformer"
            )
        compute_precision = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("highest")
            return graph.DenoisingGraph(model, publisher_precision=True)
        finally:
            torch.set_float32_matmul_precision(compute_precision)

    parts = [
        (
            "text",
            text,
            (torch.ones(1, 1024, dtype=torch.int32), torch.ones(1, 1024, dtype=torch.int32)),
            ("input_ids", "attention_mask"),
            ("video_context", "audio_context", "context_mask"),
        ),
        (
            "denoiser",
            denoiser,
            (
                torch.zeros(1, 2, 128, 8, 8),
                torch.zeros(1, 9, 128),
                torch.zeros(1, 1024, 4096),
                torch.zeros(1, 1024, 2048),
                torch.ones(1, 1024, dtype=torch.int32),
                torch.ones(1),
            ),
            ("video", "audio", "video_context", "audio_context", "attention_mask", "sigma"),
            ("velocity", "audio_velocity"),
        ),
        (
            "video_decoder",
            lambda: graph.VideoDecodeGraph(
                load_component(directory, "vae", AutoencoderKLLTX2Video)
            ),
            (torch.zeros(1, 2, 128, 8, 8),),
            ("video",),
            ("frames",),
        ),
        (
            "audio_decoder",
            lambda: graph.AudioDecodeGraph(
                load_component(directory, "audio_vae", AutoencoderKLLTX2Audio),
                load_component(directory, "vocoder", LTX2VocoderWithBWE),
            ),
            (torch.zeros(1, 9, 128),),
            ("audio",),
            ("waveform",),
        ),
    ]
    writer.set_header(family="joy_echo", task=request.task, backend=request.backend)
    for name, factory, inputs, names, outputs in parts:
        with tempfile.TemporaryDirectory(prefix="joy-echo-" + name + "-") as temporary:
            writer.add_bytes(
                name + ".plan",
                graph.export_plan(
                    factory(),
                    inputs,
                    names,
                    outputs,
                    Path(temporary),
                    verbose=bool(request.verbose),
                    publisher_precision=name in ("text", "denoiser"),
                ),
            )
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        {
            "height": 256,
            "width": 256,
            "frames": 9,
            "fps": 25.0,
            "text_tokens": 1024,
            "sample_rate": 48000,
            "audio_channels": 2,
            "audio_samples": 17280,
            "decoder_samples": 15840,
            "sigmas": list(graph.DMD_SIGMAS),
        },
    )
