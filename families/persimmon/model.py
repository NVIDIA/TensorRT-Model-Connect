# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a native single-GPU Persimmon bundle (BF16 or FP8 projections)."""

from pathlib import Path

from .config import PersimmonConfig, read_json


def build(request, writer):
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Persimmon requires the TensorRT text_continuation Task")
    quantization = request.quantization or "none"
    if request.precision.lower() != "bf16" or quantization not in ("none", "fp8"):
        raise ValueError("Persimmon supports BF16 with quantization none or fp8")
    if request.dynamic_kv_cache:
        raise NotImplementedError("persimmon does not support dynamic_kv_cache")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_width", request.image_width, None),
        ("image_height", request.image_height, None),
        ("video_num_frames", request.video_num_frames, None),
        ("fp32_layers", request.fp32_layers, ()),
        ("graph_transform", request.graph_transform, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != default:
            raise ValueError(f"Persimmon does not support a non-default {field}")

    from .checkpoint import PersimmonWeights
    from .graph import PREFILL_ROWS, build_engine
    from .tokenizer import read_tokenizer

    root = Path(request.model_dir)
    config = PersimmonConfig.from_json(read_json(root / "config.json"))
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = min(4096, config.capacity)
    if type(capacity) is not int or not 4 <= capacity <= config.capacity:
        raise ValueError("Persimmon sequence capacity must be between 4 and the model context")

    generation_path = root / "generation_config.json"
    if generation_path.is_file():
        generation = read_json(generation_path)
        for field, token_id in (("bos_token_id", config.bos), ("eos_token_id", config.eos)):
            value = generation.get(field, token_id)
            if type(value) is not int or value != token_id:
                raise ValueError(f"Inconsistent Persimmon generation {field}")

    tokenizer = read_tokenizer(root / "tokenizer.model", config)
    weights = PersimmonWeights(root, config)
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(config, weights["model.final_layernorm.weight"], quantization)
    writer.set_header(family="persimmon", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.model", tokenizer)
    writer.add_bytes(
        "embeddings.bf16", memoryview(weights["model.embed_tokens.weight"].view("uint16"))
    )
    writer.add_json(
        "runtime.json",
        {
            "format": 1,
            "capacity": capacity,
            "prefill_rows": min(capacity, PREFILL_ROWS),
            "heads": config.heads,
            "head_dim": config.head_dim,
            "layers": config.layers,
            "rotary": config.rotary_width,
            "theta": config.theta,
            "vocab": config.vocab,
            "bos": config.bos,
            "eos": config.eos,
        },
    )
    writer.add_bytes(
        "decoder.plan",
        memoryview(build_engine(config, weights, capacity, verbose=request.verbose, quant=quant)),
    )
