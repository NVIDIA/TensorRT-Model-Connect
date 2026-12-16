# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the text encoder, video denoiser and frame decoder for Latte-1."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from .checkpoint import TEXT_ENCODER, Weights, validate_checkpoint


def _write_plan(writer, section, define, verbose):
    import tensorrt as trt

    from .graph_ops import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    define(graph)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build Latte section {section}")
    with writer.open_section(section) as handle:
        handle.write(memoryview(plan))


def build(request, writer) -> None:
    if (request.family, request.task, request.backend, request.precision) != (
        "latte",
        "text_to_video",
        "trt",
        "fp32",
    ):
        raise ValueError(
            "Latte requires family=latte, task=text_to_video, backend=trt and precision=fp32"
        )
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("Latte supports batch one and one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("latte does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("latte does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError("Latte received an unsupported build option")
    for field, value, expected in (
        ("image_height", request.image_height, 512),
        ("image_width", request.image_width, 512),
        ("video_num_frames", request.video_num_frames, 16),
        ("max_sequence_length", request.max_sequence_length, 120),
    ):
        if value is not None and (type(value) is not int or value != expected):
            raise ValueError(f"Latte requires {field}={expected}")

    root = Path(request.model_dir)
    validate_checkpoint(root)

    from . import text_encoder_builder, transformer_builder, vae_builder
    from .tokenizer_asset import tokenizer_json

    t5 = SimpleNamespace(
        **TEXT_ENCODER,
        eps=TEXT_ENCODER["layer_norm_epsilon"],
        num_buckets=TEXT_ENCODER["relative_attention_num_buckets"],
        max_distance=TEXT_ENCODER["relative_attention_max_distance"],
    )
    tokenizer = tokenizer_json(root, t5.vocab_size)
    with ExitStack() as stack:
        text = Weights(
            stack, root / "text_encoder", text_encoder_builder.expected_text_encoder_tensors(t5)
        )
        dit = Weights(stack, root / "transformer", transformer_builder.expected_tensors())
        vae = Weights(stack, root / "vae", vae_builder.expected_tensors())
        writer.set_header(family="latte", task=request.task, backend=request.backend)
        writer.add_bytes("tokenizer.json", tokenizer)
        _write_plan(
            writer,
            "text_encoder.plan",
            lambda graph: text_encoder_builder.build_text_encoder_network(graph, text, t5, 120),
            request.verbose,
        )
        _write_plan(
            writer,
            "transformer.plan",
            lambda graph: transformer_builder.build_transformer_network(graph, dit),
            request.verbose,
        )
        _write_plan(
            writer,
            "vae_decoder.plan",
            lambda graph: vae_builder.build_decoder_network(graph, vae),
            request.verbose,
        )
