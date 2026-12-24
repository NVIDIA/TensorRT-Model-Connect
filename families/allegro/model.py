# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Allegro text encoder, denoiser, and VAE tile decoder."""

from pathlib import Path

from .checkpoint import validate_checkpoint

TILE = (24, 320, 320)
STRIDE = (16, 200, 240)
DEFAULT_GEOMETRY = (88, 720, 1280)
TEXT_LENGTH = 512


def latent_shape(frames: int, height: int, width: int) -> tuple[int, ...]:
    for size, tile, stride, maximum in zip(
        (frames, height, width), TILE, STRIDE, DEFAULT_GEOMETRY, strict=True
    ):
        if type(size) is not int or not tile <= size <= maximum or (size - tile) % stride:
            raise ValueError(
                f"Video geometry must cover complete Allegro VAE tiles. "
                f"Dimension {size!r} must be {tile} + a multiple of {stride}, at most {maximum}."
            )
    if height % 16 or width % 16:
        raise ValueError("Allegro tiles must cover full transformer patches")
    return 1, 4, frames // 4, height // 8, width // 8


def _write_plan(
    writer, root, section, precision, define, verbose, optimization_level=1, configure=None
):
    import tensorrt as trt

    from .checkpoint import SafetensorsDirectory
    from .graph_ops import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 16 << 30)
    graph = Graph(network, precision)
    weights = SafetensorsDirectory(root)
    try:
        if configure is not None:
            configure(config, weights)
        define(graph, weights)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT failed to build the Allegro {section} engine")
        with writer.open_section(f"{section}.plan") as handle:
            handle.write(memoryview(plan))
    finally:
        weights.close()


def build(request, writer) -> None:
    if (request.task, request.backend, request.precision) != ("text_to_video", "trt", "bf16"):
        raise ValueError("Allegro requires task=text_to_video, backend=trt, and precision=bf16")
    if request.dynamic_kv_cache:
        raise NotImplementedError("allegro does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8", "nvfp4")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError("Allegro requires a single video on one device with native precision")
    if request.max_sequence_length not in (None, TEXT_LENGTH):
        raise ValueError(f"Allegro requires max_sequence_length={TEXT_LENGTH}")
    frames, height, width = (
        default if value is None else value
        for value, default in zip(
            (request.video_num_frames, request.image_height, request.image_width),
            DEFAULT_GEOMETRY,
            strict=True,
        )
    )
    shape = latent_shape(frames, height, width)
    root = Path(request.model_dir)
    validate_checkpoint(root)

    from .text_encoder_builder import build_text_encoder_network
    from .tokenizer_asset import tokenizer_json
    from .transformer_builder import build_transformer_network
    from .vae_builder import build_vae_decoder_network

    writer.set_header(family="allegro", task=request.task, backend=request.backend)
    writer.add_json("runtime.json", {"frames": frames, "height": height, "width": width})
    writer.add_bytes("tokenizer.json", tokenizer_json(root, 32128))
    quantization = None if request.quantization in (None, "none") else request.quantization
    quant = None

    def configure_transformer(config, weights):
        nonlocal quant
        if quantization is not None:
            from .quantization import transformer_quantization

            quant = transformer_quantization(weights, quantization)
            quant.configure(config)

    # The VAE decoder runs once per tile (75 tiles at the default geometry); BF16 at
    # optimization level 3 decodes a tile 3.5x faster than FP32 at level 1.
    components = (
        ("text_encoder", "fp32", build_text_encoder_network, 1, None),
        (
            "transformer",
            "bf16",
            lambda graph, weights: build_transformer_network(graph, weights, shape, quant),
            1,
            configure_transformer,
        ),
        ("vae", "bf16", build_vae_decoder_network, 3, None),
    )
    for section, precision, define, level, configure in components:
        _write_plan(
            writer, root / section, section, precision, define, request.verbose, level, configure
        )
