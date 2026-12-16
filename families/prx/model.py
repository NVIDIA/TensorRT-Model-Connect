# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the three family-owned TensorRT plans for PRX text-to-image."""

from contextlib import ExitStack
from pathlib import Path

from .config import LATENT_CHANNELS, VAE_SCALE, load_configs, validate_profile


def _write_plan(writer, section, profile, weights, define, verbose):
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    graph = Graph(network, profile.precision)
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 12 << 30)
    define(graph, weights)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT could not build PRX {section}")
    with writer.open_section(section) as handle:
        handle.write(memoryview(plan))


def build(request, writer):
    if request.backend != "trt" or request.task != "text_to_image":
        raise ValueError("PRX requires the TensorRT text_to_image task")
    if request.precision not in ("bf16", "fp32"):
        raise ValueError("PRX supports bf16 and fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("prx does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("prx does not support max_prefill_tokens")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("PRX builds one image per request on one device")
    if (
        request.video_num_frames is not None
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise ValueError(
            "PRX does not support video, quantization, layer overrides or MTP settings"
        )
    profile = validate_profile(
        request.precision, request.image_height, request.image_width, request.max_sequence_length
    )
    root = Path(request.model_dir)
    text_config, transformer_config, vae_config = load_configs(root)

    from .text import build_encoder
    from .tokenizer import tokenizer_asset
    from .transformer import build_transformer
    from .vae import build_vae_decoder_network
    from .weights import Weights, text_shapes, transformer_shapes, vae_shapes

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
            text_shapes(text_config),
            lambda graph, weights: build_encoder(graph, weights, text_config, profile.text_length),
        ),
        (
            "transformer.plan",
            "transformer",
            "diffusion_pytorch_model.safetensors",
            transformer_shapes(transformer_config),
            lambda graph, weights: build_transformer(graph, weights, transformer_config, profile),
        ),
        (
            "vae_decoder.plan",
            "vae",
            "diffusion_pytorch_model.safetensors",
            vae_shapes(vae_config),
            lambda graph, weights: build_vae_decoder_network(
                graph, weights, vae_config, profile.latent_height, profile.latent_width
            ),
        ),
    )
    with ExitStack() as stack:
        plans = []
        for section, component, filename, shapes, define in components:
            weights = Weights(stack, root / component, filename)
            weights.validate(shapes)
            plans.append((section, weights, define))
        for section, weights, define in plans:
            _write_plan(writer, section, profile, weights, define, request.verbose)
