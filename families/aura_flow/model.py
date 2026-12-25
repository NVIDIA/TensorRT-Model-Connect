# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the FP32 or BF16 AuraFlow text encoder, denoiser and decoder bundle."""

from __future__ import annotations

import json

from .checkpoint import ComponentWeights, load_checkpoint
from .geometry import centered_position_indices
from .quantization import SUPPORTED as SUPPORTED_QUANTIZATION
from .quantization import recipe
from .tokenizer_asset import validate_tokenizer
from .weight_shapes import decoder_shapes, denoiser_shapes, encoder_shapes

SUPPORTED_PRECISIONS = ("fp32", "bf16")


def _write_plan(writer, name, precision, optimization_level, verbose, define, fp8_scales=None):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision, fp8_scales)
    define(graph)
    if unused := sorted(set(graph.fp8_scales) - graph.quantized_used):
        raise RuntimeError(f"AuraFlow {name} plan left {len(unused)} quantized projections unused, e.g. {unused[:3]}")
    config = builder.create_builder_config()
    config.builder_optimization_level = optimization_level
    config.clear_flag(trt.BuilderFlag.TF32)
    if graph.fp8_scales:
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if any(-1 in network.get_input(i).shape for i in range(network.num_inputs)):
        profile = builder.create_optimization_profile()
        for i in range(network.num_inputs):
            inp = network.get_input(i)
            dims = tuple(inp.shape)
            if -1 in dims:
                low = tuple(1 if d == -1 else d for d in dims)
                high = tuple(2 if d == -1 else d for d in dims)
                profile.set_shape(inp.name, low, high, high)
        config.add_optimization_profile(profile)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build the AuraFlow {name} engine")
    with writer.open_section(f"{name}.plan") as section:
        section.write(memoryview(plan))


def build(request, writer):
    if (request.task, request.backend) != ("text_to_image", "trt") or request.precision not in SUPPORTED_PRECISIONS:
        raise ValueError("AuraFlow requires task=text_to_image, backend=trt, precision in ('fp32', 'bf16')")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (1, 1, 1):
        raise ValueError("AuraFlow supports one image per request and one GPU")
    if request.fp32_layers or request.video_num_frames is not None or request.mtp_seq_len is not None:
        raise ValueError("unsupported AuraFlow build options")
    if request.quantization not in (None, "none", *SUPPORTED_QUANTIZATION):
        raise ValueError("AuraFlow supports quantization fp8 or none")
    if request.quantization in SUPPORTED_QUANTIZATION and request.precision != "bf16":
        raise ValueError("AuraFlow fp8 quantization needs precision bf16")

    if request.dynamic_kv_cache:
        raise NotImplementedError("aura_flow does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("aura_flow does not support max_prefill_tokens")
    checkpoint = load_checkpoint(request.model_dir)
    scale = checkpoint.decoder.spatial_scale
    patch_stride = scale * checkpoint.denoiser.patch_size
    height = request.image_height or 768
    width = request.image_width or 768
    length = request.max_sequence_length or 256
    if not (1 <= height <= 1536 and 1 <= width <= 1536):
        raise ValueError("AuraFlow image sides must be in [1, 1536]")
    if height % patch_stride or width % patch_stride:
        raise ValueError(f"AuraFlow image dimensions must be multiples of {patch_stride}")
    if not 1 <= length <= 256:
        raise ValueError("AuraFlow sequence length must be in [1, 256]")
    if (
        checkpoint.encoder.width > 4096
        or checkpoint.encoder.vocabulary > 1000000
        or checkpoint.decoder.channels > 16
        or checkpoint.scheduler_shift > 1000
    ):
        raise ValueError("AuraFlow checkpoint exceeds the runtime metadata limits")
    tokenizer = (request.model_dir / "tokenizer/tokenizer.json").read_bytes()
    validate_tokenizer(tokenizer, checkpoint.encoder.vocabulary)

    # The checkpoint weights of the denoiser blocks are quantized while its plan is built; the
    # calibrated activation scales come from the family (see quantization.py).
    fp8_scales = None
    if request.quantization in SUPPORTED_QUANTIZATION:
        fp8_scales = recipe(json.loads((request.model_dir / "transformer/config.json").read_text(encoding="utf-8")))

    centered_position_indices(height // patch_stride, width // patch_stride, checkpoint.denoiser.positions)
    from .decoder import build_decoder
    from .denoiser import build_denoiser
    from .encoder import build_encoder

    encoder = ComponentWeights(request.model_dir / "text_encoder", "model")
    denoiser = ComponentWeights(request.model_dir / "transformer", "diffusion_pytorch_model")
    decoder = ComponentWeights(request.model_dir / "vae", "diffusion_pytorch_model")
    encoder.validate(encoder_shapes(checkpoint))
    denoiser.validate(denoiser_shapes(checkpoint))
    decoder.validate(decoder_shapes(checkpoint))

    writer.set_header(family="aura_flow", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json("runtime.json", {
        "height": height,
        "width": width,
        "text_length": length,
        "context_width": checkpoint.encoder.width,
        "vocabulary": checkpoint.encoder.vocabulary,
        "latent_channels": checkpoint.decoder.channels,
        "latent_height": height // scale,
        "latent_width": width // scale,
        "scheduler_shift": checkpoint.scheduler_shift,
    })
    _write_plan(
        writer, "text_encoder", request.precision, 1, request.verbose,
        lambda g: build_encoder(g, encoder, checkpoint.encoder, length),
    )
    _write_plan(
        writer, "transformer", request.precision, 3, request.verbose,
        lambda g: build_denoiser(
            g, denoiser, checkpoint.denoiser, height // scale, width // scale,
            length,
        ),
        fp8_scales,
    )
    # Keep AutoencoderKL VAE decoder in FP32 to preserve pixel fidelity and avoid color banding.
    _write_plan(
        writer, "vae_decoder", "fp32", 1, request.verbose,
        lambda g: build_decoder(g, decoder, checkpoint.decoder, height // scale,
                                width // scale),
    )
