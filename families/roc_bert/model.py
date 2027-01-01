# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a self-contained RoCBert bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import load_weights
from .config import load_config, load_tokenizer
from .graph import PRECISIONS, build_engine
from .support import TASKS

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    """Build one single-GPU fp16 or FP32 RoCBert bundle serving MLM scores and encoder features."""
    if request.task not in TASKS:
        raise ValueError(f"roc_bert supports only tasks {TASKS}, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"roc_bert supports only the trt backend, got {request.backend!r}")
    if type(request.precision) is not str or request.precision.lower() not in PRECISIONS:
        raise ValueError(f"roc_bert supports precision fp16 or fp32, got {request.precision!r}")
    precision = request.precision.lower()
    if request.quantization not in (None, "none"):
        raise ValueError(f"roc_bert does not support quantization={request.quantization!r}")
    if request.fp32_layers:
        raise ValueError(
            "roc_bert does not expose mixed-precision layers; fp32_layers does not apply"
        )
    if request.dynamic_kv_cache:
        raise NotImplementedError("roc_bert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("roc_bert does not support max_prefill_tokens")
    if request.mtp_seq_len is not None:
        raise ValueError("roc_bert does not support MTP speculative decoding")
    if (
        type(request.max_batch_size) is not int
        or type(request.tensor_parallel_size) is not int
        or type(request.context_parallel_size) is not int
        or (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size)
        != (1, 1, 1)
    ):
        raise ValueError(
            "roc_bert supports single-sequence, single-GPU builds only (batch=1, tp=1, cp=1)"
        )
    if any(
        dim is not None
        for dim in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise ValueError("roc_bert does not accept image or video dimensions")

    model_dir = Path(request.model_dir)
    cfg = load_config(model_dir)

    if request.max_sequence_length is None:
        max_seq_len = cfg.max_position_embeddings
    else:
        if type(request.max_sequence_length) is not int or not (
            3 <= request.max_sequence_length <= cfg.max_position_embeddings
        ):
            raise ValueError(
                f"roc_bert max_sequence_length must be an integer in [3, {cfg.max_position_embeddings}], "
                f"got {request.max_sequence_length!r}"
            )
        max_seq_len = request.max_sequence_length
    cfg.validate_profile_volumes(max_seq_len)

    tokenizer = load_tokenizer(model_dir, cfg)
    weights = load_weights(model_dir, cfg)
    plan = build_engine(
        cfg,
        weights,
        max_sequence_length=max_seq_len,
        precision=precision,
        verbose=bool(request.verbose),
    )

    writer.set_header(family="roc_bert", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer.to_json_bytes())
    writer.add_json(
        "runtime.json",
        {
            "hidden_size": cfg.hidden_size,
            "vocab_size": cfg.vocab_size,
            "shape_vocab_size": cfg.shape_vocab_size,
            "pronunciation_vocab_size": cfg.pronunciation_vocab_size,
            "max_sequence_length": max_seq_len,
            "pad_token_id": tokenizer.pad_token_id,
            "unk_token_id": tokenizer.unk_token_id,
            "cls_token_id": tokenizer.cls_token_id,
            "sep_token_id": tokenizer.sep_token_id,
            "mask_token_id": tokenizer.mask_token_id,
            "shape_unk_id": tokenizer.shape_unk_id,
            "pronunciation_unk_id": tokenizer.pronunciation_unk_id,
            "vocabulary_id": "roc_bert",
        },
    )
