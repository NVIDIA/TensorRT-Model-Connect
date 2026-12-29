# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Family-owned builder entrypoint for NeoMME."""

from __future__ import annotations

import json

from tensorrt_model_connect.build import BuildRequest
from tensorrt_model_connect.bundle_writer import BundleWriter

from .config import (
    DEFAULT_MAX_SEQUENCE_LENGTH,
    ENCODER_ONLY_TASKS,
    MAX_ENGINE_PLAN_BYTES,
    MAX_RUNTIME_JSON_BYTES,
    MAX_SUPPORTED_SEQUENCE_LENGTH,
    MIN_SEQUENCE_LENGTH,
    NeoMMEModelConfig,
    NeoMMEPreprocessConfig,
    NeoMMETokenizerContract,
    SUPPORTED_PRECISIONS,
    SUPPORTED_TASKS,
    load_model_config,
    load_preprocess_config,
    validate_tokenizer_contract,
)
from .weights import load_validated_weights

FAMILY = "neomme"


def _validate_build_request(request: BuildRequest, cfg: NeoMMEModelConfig) -> tuple[int, int]:
    allowed_tasks = SUPPORTED_TASKS if cfg.has_mlm_head else ENCODER_ONLY_TASKS
    if request.task not in allowed_tasks:
        raise ValueError(
            f"{FAMILY} checkpoint supports tasks {allowed_tasks}, got {request.task!r}"
        )

    upper_seq = min(MAX_SUPPORTED_SEQUENCE_LENGTH, cfg.max_position_embeddings)
    if request.max_sequence_length is None:
        max_seq_len = min(DEFAULT_MAX_SEQUENCE_LENGTH, upper_seq)
    else:
        max_seq_len = request.max_sequence_length
    if max_seq_len < MIN_SEQUENCE_LENGTH or max_seq_len > upper_seq:
        raise ValueError(
            f"{FAMILY} max_sequence_length ({max_seq_len}) must be in "
            f"[{MIN_SEQUENCE_LENGTH}, {upper_seq}]"
        )
    # Image framing uses `<doc><img>` + `grid_h * (grid_w + 1)` tokens, so P <= max_seq_len - 3.
    max_patches = max(1, max_seq_len - 3)
    # Cap worst-case listed profile I/O buffers (pixel_values + last_hidden_state + optional MLM
    # logits) at 4 GiB (1,073,741,824 float32 elements).
    max_profile_floats = max_patches * cfg.patch_dim + max_seq_len * (
        cfg.hidden_size + (cfg.vocab_size if cfg.has_mlm_head else 0)
    )
    if max_profile_floats > 1_073_741_824:
        raise ValueError(
            f"{FAMILY} profile I/O ({max_profile_floats * 4} bytes) exceeds 4 GiB budget; "
            "reduce max_sequence_length"
        )
    max_attn_scores = cfg.num_attention_heads * max_seq_len * max_seq_len
    if max_attn_scores > 1_073_741_824:
        raise ValueError(
            f"{FAMILY} quadratic attention tensor ({max_attn_scores * 4} bytes) exceeds 4 GiB budget; "
            "reduce max_sequence_length"
        )
    return max_seq_len, max_patches


def make_runtime_contract(
    cfg: NeoMMEModelConfig,
    preprocess: NeoMMEPreprocessConfig,
    tokenizer: NeoMMETokenizerContract,
    *,
    precision: str,
    max_sequence_length: int,
    max_patches: int,
) -> dict:
    return {
        "schema_version": 1,
        "precision": precision,
        "tensor_parallel_size": 1,
        "has_mlm_head": cfg.has_mlm_head,
        "vocab_size": cfg.vocab_size,
        "vocab_entries": tokenizer.vocab_entries,
        "vocabulary_id": tokenizer.vocabulary_id,
        "hidden_size": cfg.hidden_size,
        "num_attention_heads": cfg.num_attention_heads,
        "patch_size": cfg.patch_size,
        "patch_dim": cfg.patch_dim,
        "max_position_embeddings": cfg.max_position_embeddings,
        "max_sequence_length": max_sequence_length,
        "max_patches": max_patches,
        "pad_token": tokenizer.pad_token,
        "document_token": tokenizer.document_token,
        "image_token": tokenizer.image_token,
        "mask_token": tokenizer.mask_token,
        "row_token": tokenizer.row_token,
        "pad_token_id": tokenizer.pad_token_id,
        "document_token_id": tokenizer.document_token_id,
        "image_token_id": tokenizer.image_token_id,
        "mask_token_id": tokenizer.mask_token_id,
        "row_token_id": tokenizer.row_token_id,
        "preprocess": {
            "do_resize": preprocess.do_resize,
            "do_rescale": preprocess.do_rescale,
            "do_normalize": preprocess.do_normalize,
            "patch_size": preprocess.patch_size,
            "resample": preprocess.resample,
            "rescale_factor": preprocess.rescale_factor,
            "image_mean": list(preprocess.image_mean),
            "image_std": list(preprocess.image_std),
            "max_side": preprocess.max_side,
            "min_pixels": preprocess.min_pixels,
            "max_pixels": preprocess.max_pixels,
        },
    }


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("neomme does not support dynamic_kv_cache")
    if request.family != FAMILY:
        raise ValueError(f"neomme builder received mismatched family {request.family!r}")
    if request.backend != "trt":
        raise ValueError(f"neomme supports only the 'trt' backend, got {request.backend!r}")
    if request.precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"neomme supports precisions {SUPPORTED_PRECISIONS}, got {request.precision!r}"
        )
    if request.quantization not in (None, "none", "fp8"):
        raise ValueError(f"neomme supports quantization fp8 or none, got {request.quantization!r}")
    if request.quantization == "fp8" and request.precision != "bf16":
        raise ValueError(f"neomme fp8 quantization builds in bf16 only, got {request.precision!r}")
    if request.tensor_parallel_size != 1:
        raise ValueError("neomme supports tensor_parallel_size=1 only")
    if request.context_parallel_size != 1:
        raise ValueError("neomme supports context_parallel_size=1 only")
    if request.max_batch_size != 1:
        raise ValueError("neomme supports max_batch_size=1 only")
    if request.image_height is not None or request.image_width is not None:
        raise ValueError(
            "neomme uses variable patch grids bounded by max_sequence_length; "
            "fixed image_height/image_width are not supported"
        )
    if request.video_num_frames is not None:
        raise ValueError("neomme does not accept video_num_frames")
    if request.fp32_layers:
        raise ValueError("neomme does not accept fp32_layers overrides")
    if request.mtp_seq_len is not None:
        raise ValueError("neomme does not accept mtp_seq_len")
    if request.graph_transform is not None:
        raise ValueError("neomme does not support graph_transform")
    if request.max_sequence_length is not None and request.max_sequence_length < MIN_SEQUENCE_LENGTH:
        raise ValueError(f"neomme max_sequence_length must be >= {MIN_SEQUENCE_LENGTH}")

    from .graph import serialize_neomme_engine

    cfg = load_model_config(request.model_dir)
    max_seq_len, max_patches = _validate_build_request(request, cfg)
    preprocess = load_preprocess_config(request.model_dir, cfg)
    tokenizer = validate_tokenizer_contract(request.model_dir, cfg)
    contract = make_runtime_contract(
        cfg,
        preprocess,
        tokenizer,
        precision=request.precision,
        max_sequence_length=max_seq_len,
        max_patches=max_patches,
    )
    runtime_bytes = json.dumps(contract, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(runtime_bytes) > MAX_RUNTIME_JSON_BYTES:
        raise ValueError(f"{FAMILY} runtime.json exceeds {MAX_RUNTIME_JSON_BYTES}-byte limit")
    weights = load_validated_weights(request.model_dir, cfg, request.precision)
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import build_quant_context

        quant_ctx = build_quant_context(weights, cfg, "fp8")
    plan = serialize_neomme_engine(
        cfg,
        weights,
        precision=request.precision,
        max_sequence_length=max_seq_len,
        max_patches=max_patches,
        verbose=bool(request.verbose),
        quant_ctx=quant_ctx,
    )
    if not plan or len(plan) > MAX_ENGINE_PLAN_BYTES:
        raise ValueError(f"{FAMILY} engine.plan size must be in [1, {MAX_ENGINE_PLAN_BYTES}] bytes")
    writer.set_header(family="neomme", task=request.task, backend=request.backend)
    writer.add_bytes("runtime.json", runtime_bytes)
    writer.add_bytes("tokenizer.json", tokenizer.payload)
    writer.add_bytes("engine.plan", plan)
