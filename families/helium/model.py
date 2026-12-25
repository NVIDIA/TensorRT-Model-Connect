# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU Helium text continuation bundle."""

from pathlib import Path

from .config import PREFILL_CHUNK, Config, read_config, read_json, tensor_shapes
from .tokenizer import tokenizer_asset
from .weights import load_weights


def _validate_generation_config(generation: dict, config: Config) -> None:
    metadata = {"_from_model_config": bool, "transformers_version": str, "use_cache": bool}
    token_ids = {"bos_token_id": config.bos, "eos_token_id": config.eos}
    for field, value in generation.items():
        if field in token_ids and type(value) is int and value == token_ids[field]:
            continue
        if field in metadata and type(value) is metadata[field]:
            continue
        raise ValueError(f"Helium does not support generation_config.json field or value: {field}")


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Helium requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("helium does not support dynamic_kv_cache")
    if (
        request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
        or any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
            )
        )
    ):
        raise ValueError("Helium requires a single BF16 sequence with a fixed KV profile")

    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    payload = (directory / "tokenizer.json").read_bytes()
    tokenizer = tokenizer_asset(payload, config.vocab)
    generation_file = directory / "generation_config.json"
    if generation_file.exists():
        _validate_generation_config(read_json(generation_file), config)

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        # The projections are quantized from the BF16 checkpoint while the graph is built,
        # with the stored activation scales. Quantized weights are never stored.
        quant_ctx = make_quant_context(config, weights)
    plan = build_engine(config, weights, request.verbose, quant_ctx)
    writer.set_header(family="helium", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab,
            "layers": config.layers,
            "kv_heads": config.kv_heads,
            "head_dim": config.head_dim,
            "capacity": config.capacity,
            "chunk": min(PREFILL_CHUNK, config.capacity),
            "bos": config.bos,
            "eos": config.eos,
        },
    )
    writer.add_json("tokenizer.json", tokenizer)
