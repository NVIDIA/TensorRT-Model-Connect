# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compile native TensorRT plans from the pinned-layout ERNIE 4.5 VL weights."""

import json
from pathlib import Path

from .checkpoint import CheckpointWeights, expected_tensors
from .config import CheckpointConfig
from .tokenizer import export_tokenizer

_TASKS = ("images_text_to_text", "video_text_to_text")
_DEFAULT_CONTEXT = 4096
_MAX_PATCHES = 4096
_MAX_VIDEO_FRAMES = 32


def build(request, writer):
    if request.backend != "trt" or request.task not in _TASKS:
        raise ValueError("ERNIE VL requires an image/video text task and the TensorRT backend")
    quantization = request.quantization or "none"
    if request.precision.lower() != "bf16" or quantization not in ("none", "fp8"):
        raise ValueError("ERNIE VL supports BF16 weights, unquantized or with FP8 experts")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ernie4_5_vl_moe does not support dynamic_kv_cache")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != default:
            raise ValueError(f"ERNIE VL does not expose {name}")
    directory = Path(request.model_dir)
    config = CheckpointConfig.from_document(json.loads((directory / "config.json").read_text()))
    context = request.max_sequence_length
    if context is None:
        context = _DEFAULT_CONTEXT
    if type(context) is not int or not 2 <= context <= config.text.max_positions:
        raise ValueError("ERNIE VL context exceeds the checkpoint position range")
    tokenizer = export_tokenizer(directory)

    from .decoder import write_decoder
    from .vision import write_vision

    writer.set_header(family="ernie4_5_vl_moe", task=request.task, backend=request.backend)
    with CheckpointWeights(directory, expected_tensors(config)) as weights:
        quant = None
        if quantization == "fp8":
            from .quantization import quantize_ernie4_5_vl_moe_fp8

            quant = quantize_ernie4_5_vl_moe_fp8(weights, config.text)
        write_vision(writer, weights, config, _MAX_PATCHES, verbose=request.verbose)
        write_decoder(writer, weights, config.text, context, verbose=request.verbose, quant=quant)
        with writer.open_section("embeddings.bf16") as section:
            page = weights["model.embed_tokens.weight"]
            section.write(memoryview(page.view("<u2")).cast("B"))
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "format": 1,
            "capacity": context,
            "max_patches": _MAX_PATCHES,
            "max_video_frames": _MAX_VIDEO_FRAMES,
        },
    )
