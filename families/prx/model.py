# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the three family-owned TensorRT plans for PRX text-to-image."""

from contextlib import ExitStack
from pathlib import Path

from .config import LATENT_CHANNELS, VAE_SCALE, load_configs, validate_request


def _write_plan(writer, section, profile, directory, filename, define, verbose):
    import tensorrt as trt

    from .graph import Graph
    from .weights import Weights

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    graph = Graph(network, profile.precision)
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 12 << 30)
    with ExitStack() as stack:
        define(graph, Weights(stack, directory, filename))
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build PRX {section}")
        with writer.open_section(section) as handle:
            handle.write(memoryview(plan))


def build(request, writer):
    profile = validate_request(request)
    root = Path(request.model_dir)
    text_config, transformer_config, vae_config = load_configs(root)

    from .text import build_encoder
    from .tokenizer import tokenizer_asset
    from .transformer import build_transformer
    from .vae import build_vae_decoder_network

    data = tokenizer_asset(root / "tokenizer" / "tokenizer.json")
    writer.set_header(family="prx", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", data)
    writer.add_json(
        "runtime.json",
        {
            "precision": profile.precision,
            "height": profile.height,
            "width": profile.width,
            "text_length": profile.text_length,
            "latent_channels": LATENT_CHANNELS,
            "vae_scale_factor": VAE_SCALE,
            "vae_scaling_factor": vae_config["scaling_factor"],
            "vae_shift_factor": vae_config["shift_factor"],
            "scheduler_shift": 3.0,
            "num_train_timesteps": 1000,
            "default_num_inference_steps": 28,
            "default_guidance_scale": 4.0,
        },
    )
    components = (
        (
            "text_encoder.plan",
            "text_encoder",
            "model.safetensors",
            lambda graph, weights: build_encoder(graph, weights, text_config, profile.text_length),
        ),
        (
            "transformer.plan",
            "transformer",
            "diffusion_pytorch_model.safetensors",
            lambda graph, weights: build_transformer(graph, weights, transformer_config, profile),
        ),
        (
            "vae_decoder.plan",
            "vae",
            "diffusion_pytorch_model.safetensors",
            lambda graph, weights: build_vae_decoder_network(
                graph, weights, vae_config, profile.latent_height, profile.latent_width
            ),
        ),
    )
    for section, component, filename, define in components:
        _write_plan(writer, section, profile, root / component, filename, define, request.verbose)
