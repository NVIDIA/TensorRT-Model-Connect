# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compose the MOSS-Image TensorRT engines and offline runtime bundle."""

from __future__ import annotations

import gc
from contextlib import ExitStack
from pathlib import Path

from .checkpoint import IMAGE_SIZE, MAX_TEXT_LENGTH, ComponentWeights, validate_snapshot

# "none" builds as stored; "fp8" quantizes the DiT blocks (quantization.py).
QUANTIZATIONS = ("none", "fp8")


def _write_engine(
    root: Path,
    writer,
    component: str,
    define,
    precision: str,
    verbose: bool,
    *,
    dynamic: bool,
    quantization: str = "none",
) -> None:
    import tensorrt as trt

    from .graph import Graph

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 * 2**30)
    with ExitStack() as stack:
        weights = ComponentWeights(stack, root, component)
        quantized = None
        if quantization != "none":
            from .quantization import quantized_projections

            quantized = quantized_projections(quantization, weights)
            # Keep layer names so the plan inspector shows the FP8 GEMM kernels.
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        graph = Graph(network, precision, quantized)
        if dynamic:
            define(graph, weights, builder, config)
        else:
            define(graph, weights)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f"TensorRT could not build the MOSS-Image {component} engine")
        with writer.open_section(f"{component}.plan") as section:
            section.write(memoryview(plan))
        del plan
    del graph, network, config, builder
    gc.collect()


def build(request, writer) -> None:
    if (request.task, request.backend, request.precision) != ("text_to_image", "trt", "bf16"):
        raise ValueError("MOSS-Image serves text_to_image in BF16 with TensorRT")
    if any(size not in (None, IMAGE_SIZE) for size in (request.image_height, request.image_width)):
        raise ValueError("MOSS-Image builds a 1024 x 1024 profile")
    if request.max_sequence_length not in (None, MAX_TEXT_LENGTH):
        raise ValueError(f"MOSS-Image builds a {MAX_TEXT_LENGTH}-token prompt profile")
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("MOSS-Image serves one image on one device")
    if request.dynamic_kv_cache:
        raise NotImplementedError("moss_image does not support dynamic_kv_cache")
    quantization = request.quantization or "none"
    if quantization not in QUANTIZATIONS:
        raise ValueError(
            f"MOSS-Image supports quantization {', '.join(QUANTIZATIONS)}, not {quantization!r}"
        )
    if (
        request.fp32_layers
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError("unsupported option for the MOSS-Image diffusion profile")

    model_dir = Path(request.model_dir)
    tokenizer_bytes = validate_snapshot(model_dir)
    if quantization != "none":
        from .quantization import quantized_projections

        # Refuse a quantized checkpoint or one without packaged scales before any build.
        with ExitStack() as stack:
            quantized_projections(quantization, ComponentWeights(stack, model_dir, "transformer"))

    from .text_encoder import build_text_encoder
    from .transformer import build_transformer
    from .vae import build_vae

    writer.set_header(family="moss_image", task=request.task, backend=request.backend)
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    for component, define, precision, dynamic in (
        ("text_encoder", build_text_encoder, "bf16", True),
        ("transformer", build_transformer, "bf16", True),
        ("vae", build_vae, "fp32", False),
    ):
        _write_engine(
            model_dir,
            writer,
            component,
            define,
            precision,
            request.verbose,
            dynamic=dynamic,
            # Only the DiT is quantized; the text encoder and the VAE build as before.
            quantization=quantization if component == "transformer" else "none",
        )
