# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aria bundle builder: vision+projector engine plus single-token MoE decoder."""

from __future__ import annotations

import gc
import sys
from functools import partial
from pathlib import Path

TASK = "images_text_to_text"
_PRECISIONS = frozenset({"bf16", "fp32"})
_DEFAULT_CAPACITY = 4096
_MAX_RUNTIME_CAPACITY = 131072
_BUNDLE_FILES = (
    "tokenizer.json",
    "generation_config.json",
    "chat_template.json",
    "preprocessor_config.json",
    "processor_config.json",
)


def _serialize(
    writer,
    name: str,
    build_network,
    *,
    optimization_level: int,
    verbose: bool = False,
) -> None:
    """Build one strongly typed TRT engine and stream it into a bundle section."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = build_network(network)
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"aria {name} engine build failed")
    with writer.open_section(name) as section:
        section.write(memoryview(plan))
    del plan, config, graph, network, builder
    gc.collect()


def build(request, writer) -> None:
    """Build one Aria ``images_text_to_text`` bundle."""
    import tensorrt as trt

    from .checkpoint import Checkpoint
    from .config import ModelConfig
    from .decoder import build_decoder_network, load_decoder, rope_tables
    from .tokenizer_contract import check_tokenizer_contract
    from .vision import build_vision_network, load_vision

    if request.task != TASK:
        raise ValueError(f"aria supports only the {TASK} task, got {request.task!r}")
    if request.backend != "trt":
        raise ValueError(f"aria supports only the trt backend, got {request.backend!r}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("aria does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("aria does not support max_prefill_tokens")
    for name, value, supported in (
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("quantization", request.quantization, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
    ):
        if value != supported:
            raise ValueError(f"aria does not support {name}={value!r}")
    if request.fp32_layers:
        raise ValueError("aria does not support fp32_layers")

    precision = str(request.precision).lower()
    if precision not in _PRECISIONS:
        raise ValueError("aria precision must be bf16 (checkpoint native) or fp32")
    work = trt.bfloat16 if precision == "bf16" else trt.float32

    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    text = config.text
    vision = config.vision
    proc = config.processor

    min_capacity = max(16, proc.tokens_per_image + 8)
    max_capacity = min(text.max_position_embeddings, _MAX_RUNTIME_CAPACITY)
    if min_capacity > max_capacity:
        raise ValueError(
            f"aria max_position_embeddings={text.max_position_embeddings} cannot fit one image "
            f"({proc.tokens_per_image} visual tokens)"
        )
    if request.max_sequence_length is None:
        capacity = min(max(_DEFAULT_CAPACITY, min_capacity), max_capacity)
    else:
        capacity = request.max_sequence_length
    if type(capacity) is not int or not min_capacity <= capacity <= max_capacity:
        raise ValueError(
            f"aria max_sequence_length must be an integer in [{min_capacity}, {max_capacity}]"
        )
    # Verify RoPE angles stay finite through the full decoder capacity before compiling.
    rope_tables(capacity + 1, text)

    tokenizer_bytes = (model_dir / "tokenizer.json").read_bytes()
    token_ids = check_tokenizer_contract(
        model_dir,
        text.vocab_size,
        config.image_token_index,
        config.eos_token_ids,
        raw_bytes=tokenizer_bytes,
    )
    writer.set_header(family="aria", task=request.task, backend=request.backend)

    checkpoint = Checkpoint(model_dir)
    try:
        vision_weights = load_vision(checkpoint, config)
        decoder_weights = load_decoder(checkpoint, text)
        unused = checkpoint.unused()
        if unused:
            raise ValueError(f"aria checkpoint contains unmapped tensors: {unused[:8]}")

        verbose = bool(request.verbose)
        if verbose:
            print("[aria] building vision+projector engine", file=sys.stderr, flush=True)
        _serialize(
            writer,
            "vision.plan",
            partial(build_vision_network, weights=vision_weights, config=config, work=work),
            optimization_level=3,
            verbose=verbose,
        )
        del vision_weights
        gc.collect()

        if verbose:
            print(f"[aria] building decoder engine (capacity {capacity})", file=sys.stderr, flush=True)
        _serialize(
            writer,
            "decoder.plan",
            partial(
                build_decoder_network,
                weights=decoder_weights,
                config=text,
                capacity=capacity,
                work=work,
            ),
            optimization_level=1,
            verbose=verbose,
        )
        del decoder_weights
    finally:
        checkpoint.close()
    gc.collect()

    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "precision": precision,
            "capacity": capacity,
            "hidden_size": text.hidden_size,
            "vocab_size": text.vocab_size,
            "num_hidden_layers": text.num_hidden_layers,
            "kv_width": text.kv_width,
            "eos_token_ids": list(config.eos_token_ids),
            "token_ids": token_ids,
            "vision": {
                "image_size": vision.image_size,
                "patch_size": vision.patch_size,
                "patches_per_side": vision.patches_per_side,
                "max_image_size": proc.max_image_size,
                "min_image_size": proc.min_image_size,
                "patch_grid_side": proc.patch_grid_side,
                "num_patches": proc.num_patches,
                "tokens_per_image": proc.tokens_per_image,
                "image_mean": list(proc.image_mean),
                "image_std": list(proc.image_std),
            },
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    for filename in _BUNDLE_FILES:
        if filename == "tokenizer.json":
            continue
        path = model_dir / filename
        if path.is_file():
            writer.add_bytes(filename, path.read_bytes())
