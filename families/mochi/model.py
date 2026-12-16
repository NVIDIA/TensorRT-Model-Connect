# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a single-GPU Mochi text-to-video bundle with three native TensorRT engines."""

from pathlib import Path

from .checkpoint import (
    TEXT_LENGTH,
    Profile,
    SafetensorsDirectory,
    TextEncoderConfig,
    load_config,
    weight_files,
)

DEFAULT_PROFILE = Profile(320, 560, 25)


def _compile(writer, section, precision, shards, define, verbose):
    import tensorrt as trt

    from .graph_ops import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision)
    weights = SafetensorsDirectory(
        shards, expected_dtype={"bf16": "BF16", "fp32": "F32"}[precision]
    )
    try:
        define(graph, weights)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT failed to build Mochi {section}")
        with writer.open_section(section) as handle:
            handle.write(memoryview(plan))
    finally:
        weights.close()


def build(request, writer) -> None:
    if (request.backend, request.task, request.precision) != ("trt", "text_to_video", "bf16"):
        raise ValueError("Mochi supports TensorRT BF16 text_to_video")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("Mochi supports one request at a time on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mochi does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("mochi does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError(
            "Mochi does not support quantization, KV cache or per-layer precision overrides"
        )
    if request.max_sequence_length not in (None, TEXT_LENGTH):
        raise ValueError(f"Mochi uses a fixed prompt sequence length of {TEXT_LENGTH}")
    profile = Profile(
        DEFAULT_PROFILE.height if request.image_height is None else request.image_height,
        DEFAULT_PROFILE.width if request.image_width is None else request.image_width,
        DEFAULT_PROFILE.frames if request.video_num_frames is None else request.video_num_frames,
    )

    root = Path(request.model_dir)
    config = load_config(root)
    # These are the exact local sharded layouts consumed by the independent oracle.
    text = weight_files(root / "text_encoder", "model")
    dit = weight_files(root / "transformer", "diffusion_pytorch_model", "bf16")
    vae = weight_files(root / "vae", "diffusion_pytorch_model", "bf16")

    from .text_encoder_builder import build_text_encoder_network
    from .tokenizer_asset import tokenizer_json
    from .transformer_builder import build_transformer
    from .vae_builder import build_decoder

    text_config = TextEncoderConfig()
    writer.set_header(family="mochi", task=request.task, backend=request.backend)
    writer.add_json(
        "runtime.json",
        {
            "height": profile.height,
            "width": profile.width,
            "frames": profile.frames,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_json(root, text_config.vocab_size))
    _compile(
        writer,
        "text_encoder.plan",
        "fp32",
        text,
        lambda g, w: build_text_encoder_network(g, w, text_config, TEXT_LENGTH),
        request.verbose,
    )
    _compile(
        writer,
        "transformer.plan",
        "bf16",
        dit,
        lambda g, w: build_transformer(g, w, profile),
        request.verbose,
    )
    _compile(
        writer,
        "vae_decoder.plan",
        "bf16",
        vae,
        lambda g, w: build_decoder(g, w, profile, config),
        request.verbose,
    )
