# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a ShieldGemma 2 image safety classification TensorRT bundle."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .checkpoint import CheckpointWeights, extract_policy_embeddings_f32
from .config import SUPPORTED_PRECISIONS, VOCABULARY_ID, load_config
from .prompt import encode_policies

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("shieldgemma2 does not support dynamic_kv_cache")
    if request.task != "image_to_class_scores":
        raise ValueError(f"shieldgemma2 supports only task=image_to_class_scores, got {request.task!r}")
    precision = request.precision.lower()
    if precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"shieldgemma2 supports only precision in {sorted(SUPPORTED_PRECISIONS)}, got {request.precision!r}"
        )
    if (
        request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("Unsupported shieldgemma2 build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("shieldgemma2 does not support max_prefill_tokens")

    config = load_config(request.model_dir)
    if request.image_height not in (None, config.preprocess.image_height) or request.image_width not in (
        None,
        config.preprocess.image_width,
    ):
        raise ValueError(
            f"shieldgemma2 requires image size {config.preprocess.image_height}x{config.preprocess.image_width}"
        )

    policies = encode_policies(request.model_dir, config)
    min_seq_len = min(policy.seq_len for policy in policies)
    max_policy_seq_len = max(policy.seq_len for policy in policies)
    if request.max_sequence_length is None:
        max_seq_len = max_policy_seq_len
    else:
        if type(request.max_sequence_length) is not int or request.max_sequence_length < max_policy_seq_len:
            raise ValueError(
                f"shieldgemma2 max_sequence_length must be >= {max_policy_seq_len}, "
                f"got {request.max_sequence_length!r}"
            )
        if request.max_sequence_length > config.text.max_position_embeddings:
            raise ValueError(
                f"shieldgemma2 max_sequence_length {request.max_sequence_length} exceeds "
                f"max_position_embeddings {config.text.max_position_embeddings}"
            )
        max_seq_len = request.max_sequence_length

    weights = CheckpointWeights(request.model_dir, config)
    policy_embeddings, policy_descriptors = extract_policy_embeddings_f32(
        weights, config, policies, precision
    )

    from .graph import build_decoder_engine, build_vision_engine

    vision_plan = build_vision_engine(config, weights, precision=precision, verbose=request.verbose)
    decoder_plan = build_decoder_engine(
        config,
        weights,
        min_seq_len=min_seq_len,
        opt_seq_len=max_policy_seq_len,
        max_seq_len=max_seq_len,
        precision=precision,
        verbose=request.verbose,
    )

    runtime_metadata = {
        "precision": precision,
        "vocabulary_id": VOCABULARY_ID,
        "hidden_size": config.text.hidden_size,
        "mm_tokens_per_image": config.mm_tokens_per_image,
        "sliding_window": config.text.sliding_window,
        "min_seq_len": min_seq_len,
        "max_seq_len": max_seq_len,
        "preprocess": {
            "image_height": config.preprocess.image_height,
            "image_width": config.preprocess.image_width,
            "resample": config.preprocess.resample,
            "rescale_factor": config.preprocess.rescale_factor,
            "image_mean": list(config.preprocess.image_mean),
            "image_std": list(config.preprocess.image_std),
        },
        "policies": policy_descriptors,
    }

    writer.set_header(family="shieldgemma2", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", runtime_metadata)
    writer.add_bytes("policy_embeddings.bin", policy_embeddings.tobytes())
    writer.add_bytes("vision.plan", vision_plan)
    writer.add_bytes("decoder.plan", decoder_plan)
