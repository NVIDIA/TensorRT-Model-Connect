# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the LiLT text and spatial encoder with a strongly typed fp16 or fp32 network."""

from pathlib import Path

from .checkpoint import load_config, load_weights
from .tokenizer import load_tokenizer

PRECISIONS = ("fp16", "fp32")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("lilt does not support dynamic_kv_cache")
    if request.task != "document_words_to_token_features" or request.backend != "trt":
        raise ValueError("LiLT requires document_words_to_token_features with backend=trt")
    precision = str(request.precision).lower()
    if (
        precision not in PRECISIONS
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError(
            "LiLT supports fp16 or fp32, one document at a time, with no visual engine input"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lilt does not support max_prefill_tokens")

    directory = Path(request.model_dir)
    cfg = load_config(directory / "config.json")
    length = request.max_sequence_length
    if length is None:
        length = min(128, cfg.max_position_embeddings - 2)
    if type(length) is not int or not 4 <= length <= cfg.max_position_embeddings - 2:
        raise ValueError("LiLT sequence length exceeds the position embedding profile")
    tokenizer = load_tokenizer(directory / "tokenizer.json", cfg.vocab_size)
    weights = load_weights(directory / "model.safetensors", cfg)

    import tensorrt as trt

    from .graph import encode

    logger = trt.Logger(trt.Logger.VERBOSE if request.verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    options.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 1024**3)
    output = encode(network, cfg, length, weights, precision)
    if tuple(output.shape) != (length, cfg.hidden_size) or output.dtype != trt.float32:
        raise RuntimeError("Unexpected LiLT engine output type or shape")
    output.name = "features"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("LiLT document encoder build failed")
    writer.set_header(family="lilt", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", bytes(plan))
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        dict(sequence_length=length, hidden_size=cfg.hidden_size, vocab_size=cfg.vocab_size),
    )
