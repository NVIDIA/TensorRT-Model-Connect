# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an offline TensorRT bundle for class-conditional DiT pipelines."""

from __future__ import annotations

import json
from pathlib import Path

from .checkpoint import (
    MAX_RUNTIME_JSON_BYTES,
    MAX_TRANSFORMER_PLAN_BYTES,
    MAX_VAE_PLAN_BYTES,
    load_transformer_weights,
    load_vae_decoder_weights,
    validate_snapshot,
)

SUPPORTED_PRECISIONS = ("fp32", "bf16", "fp16")


def _validate_network_io(
    network,
    component: str,
    expected_inputs: tuple[tuple[str, object, tuple[int, ...]], ...],
    expected_outputs: tuple[tuple[str, object, tuple[int, ...]], ...],
) -> None:
    actual_inputs = [
        (
            network.get_input(i).name,
            network.get_input(i).dtype,
            tuple(network.get_input(i).shape),
        )
        for i in range(network.num_inputs)
    ]
    actual_outputs = [
        (
            network.get_output(i).name,
            network.get_output(i).dtype,
            tuple(network.get_output(i).shape),
        )
        for i in range(network.num_outputs)
    ]
    if tuple(actual_inputs) != expected_inputs:
        raise RuntimeError(
            f"DiT {component} network input mismatch: {actual_inputs} != {expected_inputs}"
        )
    if tuple(actual_outputs) != expected_outputs:
        raise RuntimeError(
            f"DiT {component} network output mismatch: {actual_outputs} != {expected_outputs}"
        )


def _serialize_engine(
    component: str,
    precision: str,
    verbose: bool,
    define,
    expected_io,
) -> memoryview:
    import tensorrt as trt

    from .graph_ops import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    graph = Graph(network, precision)
    define(graph)
    expected_inputs, expected_outputs = expected_io(trt)
    _validate_network_io(network, component, expected_inputs, expected_outputs)

    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TensorRT failed to build DiT {component} engine")
    max_plan_bytes = (
        MAX_TRANSFORMER_PLAN_BYTES if component == "transformer" else MAX_VAE_PLAN_BYTES
    )
    view = memoryview(plan)
    if view.nbytes <= 0 or view.nbytes > max_plan_bytes:
        raise RuntimeError(
            f"DiT {component} engine size {view.nbytes} outside (0, {max_plan_bytes}]"
        )
    return view


def build(request, writer) -> None:
    """Build DiT denoiser and AutoencoderKL decoder TensorRT engines."""
    if request.task != "text_to_image" or request.backend != "trt":
        raise ValueError("dit supports only task='text_to_image' with backend='trt'")
    if request.precision not in SUPPORTED_PRECISIONS:
        raise ValueError(
            f"dit supports precisions {SUPPORTED_PRECISIONS}, got {request.precision!r}"
        )
    if request.quantization not in (None, "none"):
        raise ValueError("dit does not support weight or activation quantization")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("dit supports single-image single-GPU execution only")
    if request.dynamic_kv_cache:
        raise NotImplementedError("dit does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("dit does not support max_prefill_tokens")
    if (
        request.fp32_layers
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError(
            "dit does not accept sequence, video, MTP, fp32_layers, or graph_transform build options"
        )

    root = Path(request.model_dir)
    meta = validate_snapshot(root)

    if request.image_height not in (None, meta.image_size) or request.image_width not in (
        None,
        meta.image_size,
    ):
        raise ValueError(f"dit checkpoint supports {meta.image_size}x{meta.image_size} images only")

    transformer_weights = load_transformer_weights(root, meta.transformer)
    vae_weights = load_vae_decoder_weights(root, meta.vae)

    from .dit_builder import build_denoiser_network
    from .vae_builder import build_vae_decoder_network

    runtime_payload = {
        "image_size": meta.image_size,
        "latent_size": meta.transformer.sample_size,
        "latent_channels": meta.transformer.in_channels,
        "num_classes": meta.transformer.num_embeds_ada_norm,
        "vae_scaling_factor": meta.vae.scaling_factor,
        "label_to_id": meta.label_to_id,
        "scheduler": {
            "num_train_timesteps": meta.scheduler.num_train_timesteps,
            "clip_sample": meta.scheduler.clip_sample,
            "clip_sample_range": meta.scheduler.clip_sample_range,
            "set_alpha_to_one": meta.scheduler.set_alpha_to_one,
            "steps_offset": meta.scheduler.steps_offset,
            "prediction_type": meta.scheduler.prediction_type,
            "timestep_spacing": meta.scheduler.timestep_spacing,
            "alphas_cumprod": list(meta.scheduler.alphas_cumprod),
        },
    }
    runtime_bytes = json.dumps(runtime_payload, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    if len(runtime_bytes) > MAX_RUNTIME_JSON_BYTES:
        raise ValueError(f"serialized runtime.json exceeds {MAX_RUNTIME_JSON_BYTES} bytes")

    writer.set_header(family="dit", task=request.task, backend=request.backend)
    writer.add_bytes("runtime.json", runtime_bytes)

    latent_shape = (
        1,
        meta.transformer.in_channels,
        meta.transformer.sample_size,
        meta.transformer.sample_size,
    )
    image_shape = (1, 3, meta.image_size, meta.image_size)

    with writer.open_section("transformer.plan") as section:
        section.write(
            _serialize_engine(
                "transformer",
                request.precision,
                request.verbose,
                lambda g, w=transformer_weights: build_denoiser_network(g, w, meta.transformer),
                lambda trt: (
                    (
                        ("latents", trt.float32, latent_shape),
                        ("timestep", trt.int32, (1,)),
                        ("class_labels", trt.int32, (1,)),
                    ),
                    (("epsilon", trt.float32, latent_shape),),
                ),
            )
        )
    del transformer_weights

    # AutoencoderKL runs in FP32 to match Diffusers upcast semantics and avoid FP16 Conv2d overflow.
    with writer.open_section("vae.plan") as section:
        section.write(
            _serialize_engine(
                "vae",
                "fp32",
                request.verbose,
                lambda g, w=vae_weights: build_vae_decoder_network(
                    g, w, meta.vae, meta.transformer.sample_size
                ),
                lambda trt: (
                    (("latents", trt.float32, latent_shape),),
                    (("image", trt.float32, image_shape),),
                ),
            )
        )
