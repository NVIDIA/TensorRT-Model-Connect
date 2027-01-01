# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a Fuyu bundle from the original BF16 checkpoint (BF16 or FP8 projections)."""

from pathlib import Path

from .config import FuyuConfig, processor_shape, read_json, validate_generation_config


def build(request, writer):
    if request.task != "images_text_to_text" or request.backend != "trt":
        raise ValueError("Fuyu requires the TensorRT images_text_to_text Task")
    quantization = request.quantization or "none"
    if request.precision.lower() != "bf16" or quantization not in ("none", "fp8"):
        raise ValueError("Fuyu supports BF16 with quantization none or fp8")
    if request.dynamic_kv_cache:
        raise NotImplementedError("fuyu does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("fuyu does not support max_prefill_tokens")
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
            raise ValueError(f"Fuyu does not support a non-default {field}")

    from .checkpoint import FuyuWeights
    from .graph import PREFILL_ROWS, build_engine
    from .tokenizer import tokenizer_asset

    root = Path(request.model_dir)
    raw_config = read_json(root / "config.json")
    config = FuyuConfig.from_json(raw_config)
    height, width = processor_shape(read_json(root / "preprocessor_config.json"), config.patch_size)
    capacity = request.max_sequence_length
    if capacity is None:
        capacity = min(4096, config.capacity)
    if type(capacity) is not int or not 4 <= capacity <= config.capacity:
        raise ValueError("Fuyu sequence capacity must be between 4 and the model context")
    generation = root / "generation_config.json"
    if generation.exists():
        validate_generation_config(read_json(generation), config)
    else:
        validate_generation_config(raw_config, config, from_model_config=True)

    vocab, newline, answer = tokenizer_asset(root / "tokenizer.json", config)
    weights = FuyuWeights(root, config)
    quant = None
    if quantization == "fp8":
        from .quantization import calibrated_context

        quant = calibrated_context(
            config, weights, root / "tokenizer.json", newline, answer, verbose=request.verbose
        )
    writer.set_header(family="fuyu", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", vocab)
    writer.add_json("runtime.json", {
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
        "image": config.image_id,
        "newline": newline,
        "answer": answer,
        "patch_size": config.patch_size,
        "target_height": height,
        "target_width": width,
    })
    writer.add_bytes(
        "decoder.plan",
        memoryview(build_engine(config, weights, capacity, verbose=request.verbose, quant=quant)),
    )
