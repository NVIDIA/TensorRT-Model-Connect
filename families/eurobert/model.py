# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a strongly typed fp16 or fp32 EuroBERT token classification bundle."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .config import ModelConfig
from .tokenizer import load_tokenizer

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

FAMILY = "eurobert"
TASK = "text_to_head_scores"
PRECISIONS = ("fp16", "fp32")
QUANTIZATIONS = ("none", "fp8")
DEFAULT_MAX_SEQUENCE_LENGTH = 512
OPTIMIZATION_PROFILE_OPT_LENGTH = 64


def _build_engine(
    config: ModelConfig,
    model_dir: Path,
    max_length: int,
    verbose: bool,
    precision: str = "fp16",
    quantization: str = "none",
) -> bytes:
    import tensorrt as trt

    from .graph import INPUT_NAME, build_network
    from .weights import load_weights

    weights = load_weights(model_dir, config)
    quant = None
    if quantization == "fp8":
        from .quantization import quantize_eurobert

        quant = quantize_eurobert(weights, config, quantization)
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    builder_config = builder.create_builder_config()
    builder_config.builder_optimization_level = 3
    # Float32 GEMMs must not round their inputs to TF32.
    builder_config.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Kernel names in the plan inspector show that the projections run as FP8 GEMMs.
        builder_config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = build_network(network, config, weights, max_length, precision, quant)
    profile = builder.create_optimization_profile()
    profile.set_shape(
        INPUT_NAME, (1,), (min(OPTIMIZATION_PROFILE_OPT_LENGTH, max_length),), (max_length,)
    )
    if builder_config.add_optimization_profile(profile) < 0:
        raise RuntimeError("could not add the EuroBERT sequence profile")
    plan = builder.build_serialized_network(network, builder_config)
    del graph
    if plan is None:
        raise RuntimeError(f"{FAMILY} engine build failed")
    return bytes(plan)


def build(request: "BuildRequest", writer: "BundleWriter") -> None:
    if request.backend != "trt":
        raise ValueError(f"{FAMILY} supports only the trt backend")
    if request.task != TASK:
        raise ValueError(f"{FAMILY} supports only the {TASK} task")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS:
        raise ValueError(f"{FAMILY} builds fp16 or fp32 engines (precision fp16 or fp32)")
    quantization = request.quantization or "none"
    if quantization not in QUANTIZATIONS:
        raise NotImplementedError(
            f"{FAMILY} supports quantization none or fp8, got {quantization!r}"
        )
    if request.fp32_layers:
        raise NotImplementedError(f"{FAMILY} has no mixed-precision layers")
    if request.tensor_parallel_size != 1 or request.context_parallel_size != 1:
        raise ValueError(f"{FAMILY} runs on one GPU without tensor or context parallelism")
    if request.max_batch_size != 1:
        raise NotImplementedError(f"{FAMILY} processes one sequence per request")
    if request.dynamic_kv_cache:
        raise NotImplementedError("eurobert does not support dynamic_kv_cache")
    if request.mtp_seq_len is not None:
        raise NotImplementedError(f"{FAMILY} is an encoder without speculative decoding")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("eurobert does not support max_prefill_tokens")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise NotImplementedError(f"{FAMILY} takes text only")
    model_dir = Path(request.model_dir)
    config = ModelConfig.from_dir(model_dir)
    max_length = request.max_sequence_length
    if max_length is None:
        max_length = min(DEFAULT_MAX_SEQUENCE_LENGTH, config.max_position_embeddings)
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError(f"{FAMILY} max_sequence_length must be a positive integer")
    if max_length > config.max_position_embeddings:
        raise ValueError(
            f"{FAMILY} max_sequence_length {max_length} exceeds max_position_embeddings "
            f"{config.max_position_embeddings}"
        )
    tokenizer = load_tokenizer(model_dir / "tokenizer.json", config.vocab_size)
    plan = _build_engine(
        config, model_dir, max_length, bool(request.verbose), precision, quantization
    )
    writer.set_header(family="eurobert", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab_size,
            "labels": list(config.labels),
            "max_sequence_length": max_length,
        },
    )
