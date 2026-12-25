# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose the Lumina-Next engines and offline runtime assets."""

from contextlib import ExitStack

from .checkpoint import IMAGE_SIZE, TEXT_LENGTH, ComponentWeights, validate_snapshot

OPTIMIZATION_LEVEL = 1


def _write_engine(root, writer, component, define, precision, verbose, quantization=None):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    with ExitStack() as stack:
        weights = ComponentWeights(stack, root, component)
        quant = None
        if quantization is not None:
            from .quantization import denoiser_quantization

            quant = denoiser_quantization(weights, quantization)
        graph = Graph(network, precision, quant)
        define(graph, weights)
        config = builder.create_builder_config()
        config.builder_optimization_level = OPTIMIZATION_LEVEL
        config.clear_flag(trt.BuilderFlag.TF32)
        if quant is not None:
            quant.configure(config)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 2**30)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build the Lumina-Next {component} engine")
        with writer.open_section(f"{component}.plan") as section:
            section.write(memoryview(plan))


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("text_to_image", "trt", "bf16"):
        raise ValueError("Lumina-Next serves text_to_image in BF16 with TensorRT")
    if any(size not in (None, IMAGE_SIZE) for size in (request.image_height, request.image_width)):
        raise ValueError("Lumina-Next builds a 1024 x 1024 profile")
    if request.max_sequence_length not in (None, TEXT_LENGTH):
        raise ValueError("Lumina-Next builds a 256-token caption profile")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("Lumina-Next serves one image on one device")
    if request.dynamic_kv_cache:
        raise NotImplementedError("lumina does not support dynamic_kv_cache")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, "fp8"):
        raise ValueError(f"Lumina-Next quantization must be none or fp8, not {quantization!r}")
    if (
        request.fp32_layers
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("unsupported option for the Lumina-Next diffusion profile")

    validate_snapshot(request.model_dir)

    from .denoiser import build_denoiser
    from .text_encoder import build_text_encoder
    from .tokenizer_asset import tokenizer_asset
    from .vae import build_vae

    tokenizer = tokenizer_asset(request.model_dir / "tokenizer")
    writer.set_header(family="lumina", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.bpe", tokenizer)
    for component, define, precision in (
        ("text_encoder", build_text_encoder, "bf16"),
        ("transformer", build_denoiser, "bf16"),
        ("vae", build_vae, "fp32"),
    ):
        _write_engine(
            request.model_dir,
            writer,
            component,
            define,
            precision,
            request.verbose,
            quantization if component == "transformer" else None,
        )
