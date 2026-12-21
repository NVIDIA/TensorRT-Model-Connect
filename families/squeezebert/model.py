# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the SqueezeBERT family bundle."""

from pathlib import Path

from .checkpoint import load_weights
from .config import Config
from .support import TASKS
from .tokenizer import compile_tokenizer


def build(request, writer) -> None:
    if request.task not in TASKS or request.backend != "trt" or request.precision != "fp32":
        raise ValueError("SqueezeBERT supports text features with TensorRT and fp32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("SqueezeBERT supports batch size 1 and one GPU")
    if any(
        value is not None
        for value in (request.image_height, request.image_width, request.video_num_frames)
    ):
        raise NotImplementedError("SqueezeBERT only takes text")
    if request.mtp_seq_len is not None:
        raise NotImplementedError("SqueezeBERT does not support speculative decoding")
    if request.graph_transform is not None:
        raise NotImplementedError("SqueezeBERT does not support graph transforms")
    if request.dynamic_kv_cache:
        raise NotImplementedError("squeezebert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("squeezebert does not support max_prefill_tokens")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("SqueezeBERT does not support precision overrides")

    model_dir = Path(request.model_dir)
    config = Config.read(model_dir / "config.json")
    seq_len = request.max_sequence_length
    if seq_len is None:
        seq_len = config.max_position_embeddings
    if type(seq_len) is not int or not 2 <= seq_len <= config.max_position_embeddings:
        raise ValueError("max_sequence_length must be between 2 and max_position_embeddings")
    weights = load_weights(model_dir, config)
    tokenizer = compile_tokenizer(model_dir / "tokenizer.json", config)

    from .encoder import build_engine

    plan = build_engine(config, weights, seq_len, verbose=request.verbose)
    writer.set_header(family="squeezebert", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "max_sequence_length": seq_len,
            "hidden_size": config.hidden_size,
            "vocab_size": config.vocab_size,
            "pad_token_id": config.pad_token_id,
        },
    )
