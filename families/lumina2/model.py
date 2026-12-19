# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build strongly typed FP32 Lumina 2 component engines."""

from .checkpoint import ComponentWeights, build_dimensions, validate_configuration
from .tokenizer_asset import validate_tokenizer


def _write_plan(writer, name, verbose, define):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network)
    define(graph)
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 32 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the Lumina 2 {name} engine")
    with writer.open_section(f"{name}.plan") as section:
        section.write(memoryview(plan))


def build(request, writer):
    if (request.task, request.backend, request.precision) != ("text_to_image", "trt", "fp32"):
        raise ValueError("Lumina 2 requires task=text_to_image, backend=trt, precision=fp32")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("Lumina 2 supports one image per request and one GPU")
    if (
        request.fp32_layers or request.video_num_frames is not None
        or request.mtp_seq_len is not None or request.quantization not in (None, "none")
    ):
        raise ValueError("unsupported Lumina 2 build options")

    if request.dynamic_kv_cache:
        raise NotImplementedError("lumina2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lumina2 does not support max_prefill_tokens")
    height, width, length = build_dimensions(
        request.image_height, request.image_width, request.max_sequence_length,
    )
    model_dir = request.model_dir
    validate_configuration(model_dir)
    tokenizer = (model_dir / "tokenizer/tokenizer.json").read_bytes()
    validate_tokenizer(tokenizer)

    from .decoder import build_decoder, decoder_shapes
    from .denoiser import build_denoiser, denoiser_shapes
    from .encoder import build_encoder, encoder_shapes

    encoder = ComponentWeights(model_dir / "text_encoder", "model")
    denoiser = ComponentWeights(model_dir / "transformer", "diffusion_pytorch_model")
    decoder = ComponentWeights(model_dir / "vae", "diffusion_pytorch_model")
    encoder.validate(encoder_shapes())
    denoiser.validate(denoiser_shapes())
    decoder.validate(decoder_shapes())

    writer.set_header(family="lumina2", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {"height": height, "width": width, "text_length": length})
    _write_plan(writer, "text_encoder", request.verbose, lambda g: build_encoder(g, encoder, length))
    _write_plan(
        writer, "transformer", request.verbose,
        lambda g: build_denoiser(g, denoiser, height // 8, width // 8, length),
    )
    _write_plan(
        writer, "vae_decoder", request.verbose,
        lambda g: build_decoder(g, decoder, height // 8, width // 8),
    )
