# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build family-owned Video-LLaVA TensorRT engines and host embedding table."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .checkpoint import IMAGE_TOWER, TEXT, VIDEO_TOWER, CheckpointWeights, expected_shapes
from .config import ModelConfig, parse_preprocessor, read_json
from .quantization import QUANTIZATIONS, decoder_quantization
from .tokenizer_config import inspect_tokenizer

TASKS = ("images_text_to_text", "video_text_to_text", "image_video_text_to_text")
VISION_BATCH = 8
DEFAULT_CONTEXT = 4096
PREFILL_CHUNK = 128


def min_context_for_task(model: ModelConfig, task: str, framing_tokens: int) -> int:
    """Minimum decoder context for one minimal request of the selected task."""
    media_rows = {
        "images_text_to_text": model.vision.num_patches,
        "video_text_to_text": model.vision.num_positions,
        "image_video_text_to_text": model.vision.num_patches + model.vision.num_positions,
    }[task]
    return media_rows + framing_tokens


def build(request, writer):
    """Compile the dual CLIP vision/video towers and Llama-7B decoder into one bundle."""
    if request.backend != "trt" or request.task not in TASKS:
        raise ValueError("Video-LLaVA requires an image/video text task and the TensorRT backend")
    quantization = request.quantization or "none"
    if request.precision.lower() != "bf16" or quantization not in ("none", *QUANTIZATIONS):
        raise ValueError("Video-LLaVA supports bf16 with quantization none or fp8")
    if request.dynamic_kv_cache:
        raise NotImplementedError("video_llava does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("video_llava does not support max_prefill_tokens")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != default:
            raise ValueError(f"Video-LLaVA does not expose {name}")

    root = Path(request.model_dir)
    model = ModelConfig.from_dir(root)
    preproc = parse_preprocessor(read_json(root / "preprocessor_config.json"), model)
    tokenizer = (root / "tokenizer.json").read_bytes()
    tokenizer_vocab, framing_tokens = inspect_tokenizer(tokenizer, model)

    text = model.text
    min_capacity = min_context_for_task(model, request.task, framing_tokens)
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = min(text.max_position_embeddings, DEFAULT_CONTEXT)
    if type(capacity) is not int or not min_capacity <= capacity <= text.max_position_embeddings:
        raise ValueError(
            f"Video-LLaVA max_sequence_length must be in [{min_capacity}, {text.max_position_embeddings}] for {request.task}"
        )
    chunk = min(capacity, PREFILL_CHUNK)

    with CheckpointWeights(root, expected_shapes(model)) as weights:
        embed_bf16 = weights[f"{TEXT}.embed_tokens.weight"]
        if not np.all(np.isfinite(embed_bf16.astype(np.float32))):
            raise ValueError("Video-LLaVA embedding table contains non-finite values")
        from .graph import build_decoder, build_vision

        writer.set_header(family="video_llava", task=request.task, backend=request.backend)
        writer.add_bytes(
            "image_vision.plan",
            build_vision(
                model,
                weights,
                tower=IMAGE_TOWER,
                drop_cls=True,
                max_batch=VISION_BATCH,
                output_name="image_features",
                verbose=request.verbose,
            ),
        )
        writer.add_bytes(
            "video_vision.plan",
            build_vision(
                model,
                weights,
                tower=VIDEO_TOWER,
                drop_cls=False,
                max_batch=VISION_BATCH,
                output_name="video_features",
                verbose=request.verbose,
            ),
        )
        quant = None
        if quantization != "none":
            quant = decoder_quantization(model.text, weights[f"{TEXT}.norm.weight"], quantization)
        writer.add_bytes(
            "decoder.plan",
            build_decoder(model, weights, capacity, chunk, verbose=request.verbose, quant=quant),
        )
        with writer.open_section("embeddings.bf16") as section:
            section.write(np.ascontiguousarray(embed_bf16).view(np.uint16).astype("<u2").tobytes())

    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "format": 1,
            "max_sequence_length": capacity,
            "max_prefill_chunk": chunk,
            "vision_batch": VISION_BATCH,
            "hidden_size": text.hidden_size,
            "num_hidden_layers": text.num_hidden_layers,
            "num_key_value_heads": text.num_key_value_heads,
            "head_dim": text.head_dim,
            "vocab_size": text.vocab_size,
            "tokenizer_vocab_size": tokenizer_vocab,
            "rope_theta": text.rope_theta,
            "bos_token_id": model.bos_token_id,
            "eos_token_id": model.eos_token_id,
            "image_token_id": model.image_token_id,
            "video_token_id": model.video_token_id,
            "image_size": preproc.image_size,
            "patch_size": model.vision.patch_size,
            "image_tokens": model.vision.num_patches,
            "video_frame_tokens": model.vision.num_positions,
            "image_mean": list(preproc.image_mean),
            "image_std": list(preproc.image_std),
        },
    )
