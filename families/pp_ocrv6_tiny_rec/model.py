# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the FP32 TensorRT CTC recognizer from local checkpoint files."""

import json
from pathlib import Path

import numpy as np

from .support import HEIGHT, MAX_WIDTH, MIN_WIDTH, validate_model, validate_processor
from .weights import load_weights


def batch_norm_affine(weight, bias, mean, variance):
    if np.any(variance < 0):
        raise ValueError("batch norm variance cannot be negative")
    with np.errstate(over="ignore", invalid="ignore"):
        scale = weight / np.sqrt(variance + np.float32(1e-5))
        shift = bias - mean * scale
    if not (np.isfinite(scale).all() and np.isfinite(shift).all()):
        raise ValueError("batch norm affine coefficients must be finite in FP32")
    return scale, shift


def _read_json(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate PP-OCRv6 configuration key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)


def _build_engine(weights, verbose):
    import tensorrt as trt

    from .graph import build_logits

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, HEIGHT, -1))
    constants = []
    logits = build_logits(network, pixels, weights, constants)
    logits.name = "logits"
    network.mark_output(logits)
    profile = builder.create_optimization_profile()
    shapes = ((1, 3, HEIGHT, MIN_WIDTH), (1, 3, HEIGHT, 640), (1, 3, HEIGHT, MAX_WIDTH))
    profile.set_shape("pixel_values", *shapes)
    configured = tuple(tuple(shape) for shape in profile.get_shape("pixel_values"))
    if configured != shapes:
        raise RuntimeError("failed to set the PP-OCRv6 input width profile")
    config = builder.create_builder_config()
    config.builder_optimization_level = 1
    if config.add_optimization_profile(profile) < 0:
        raise RuntimeError("failed to register the PP-OCRv6 input width profile")
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT failed to build PP-OCRv6 tiny recognition")
    return bytes(plan)


def build(request, writer):
    if request.task != "images_text_to_text" or request.backend != "trt":
        raise ValueError("PP-OCRv6 tiny recognition requires images_text_to_text on trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pp_ocrv6_tiny_rec does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pp_ocrv6_tiny_rec does not support max_prefill_tokens")
    if request.precision != "fp32":
        raise ValueError("PP-OCRv6 tiny recognition requires FP32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.max_sequence_length not in (None, 1)
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.image_height not in (None, 0)
        or request.image_width not in (None, 0)
    ):
        raise ValueError("PP-OCRv6 tiny recognition requires an unquantized single-image profile")
    root = Path(request.model_dir)
    validate_model(_read_json(root / "config.json"))
    characters = validate_processor(_read_json(root / "preprocessor_config.json"))
    plan = _build_engine(load_weights(root / "model.safetensors"), request.verbose)
    writer.set_header(family="pp_ocrv6_tiny_rec", task=request.task, backend=request.backend)
    writer.add_bytes("recognizer.plan", plan)
    writer.add_bytes("characters.json", json.dumps(characters, ensure_ascii=False).encode("utf-8"))
