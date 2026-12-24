# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a strongly typed Swin2SR classical ×2 super-resolution engine.

The engine computes in fp16 (the default) or FP32. Its input pixels and output
reconstruction are FP32 in both cases: the fp16 engine subtracts the RGB mean in FP32,
casts, and casts the last convolution back to FP32 before adding the mean again. In
fp16 the encoder residual stream and the query and key normalization stay FP32.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from . import window
from .config import DEPTHS, HEADS, WINDOW, WIDTH, Geometry, resolve
from .weights import validate_weights

_MEAN_RGB = (0.4488, 0.4371, 0.4040)
_NORM_EPS = 1e-5
_TYPES = {"fp16": trt.float16, "fp32": trt.float32}
# The encoder residual stream reaches 7.4e4 on ImageNet crops, above the fp16 maximum
# (65504). It stays FP32; fp16 branches read it divided by this power of two.
_FP16_RESIDUAL_SCALE = 8.0


def _residual_scale(dtype) -> float:
    return _FP16_RESIDUAL_SCALE if dtype == trt.float16 else 1.0


def _branch_input(network, hidden, dtype):
    """The FP32 residual stream as the input of a branch in the compute type.

    In fp16 the stream is divided by the residual scale before the cast; the
    projections that read it carry the scale in their weights instead.
    """
    if dtype == trt.float32:
        return hidden
    scale = g.scalar(network, 1.0 / _FP16_RESIDUAL_SCALE, len(hidden.shape))
    return g.cast(network, g.multiply(network, hidden, scale), dtype)


def _residual_add(network, hidden, branch, scale: float = 1.0):
    branch = g.cast(network, branch, trt.float32)
    if scale != 1.0:
        branch = g.multiply(network, branch, g.scalar(network, scale, len(branch.shape)))
    return g.add(network, hidden, branch)


def _unit_vectors(network, tensor):
    """L2-normalize in FP32: the per-head sum of squares exceeds the fp16 range."""
    unit = g.l2_normalize(network, g.cast(network, tensor, trt.float32), epsilon=1e-12)
    return unit


def _project_qkv(network, tokens, weights, prefix: str, count: int, scale: float):
    area, head_width = WINDOW**2, WIDTH // HEADS
    projection = np.concatenate(
        [weights[f"{prefix}.{name}.weight"] for name in ("query", "key", "value")]
    )
    bias = np.concatenate(
        (
            weights[f"{prefix}.query.bias"],
            np.zeros(WIDTH, dtype=np.float32),
            weights[f"{prefix}.value.bias"],
        )
    )
    qkv = g.linear(network, tokens, projection * np.float32(scale), bias)
    qkv = g.permute(network, qkv, (count, area, 3, HEADS, head_width), (2, 0, 3, 1, 4), None)
    return tuple(
        g.reshape(
            network, g.slice_axis(network, qkv, 0, index, 1), (count, HEADS, area, head_width)
        )
        for index in range(3)
    )


def _window_attention(network, hidden, weights, prefix: str, mask, dtype):
    _, height, width, _ = hidden.shape
    rows, cols = height // WINDOW, width // WINDOW
    count, area, shift = rows * cols, WINDOW**2, WINDOW // 2
    hidden = _branch_input(network, hidden, dtype)
    if mask is not None:
        hidden = g.roll(network, hidden, (-shift, -shift), (1, 2))
    tokens = g.permute(
        network, hidden, (rows, WINDOW, cols, WINDOW, WIDTH), (0, 2, 1, 3, 4), (count, area, WIDTH)
    )

    attention = f"{prefix}.attention.self"
    query, key, value = _project_qkv(
        network, tokens, weights, attention, count, _residual_scale(dtype)
    )
    query = _unit_vectors(network, query)
    key = g.cast(network, _unit_vectors(network, key), dtype)
    scale = window.logit_scale(weights[f"{attention}.logit_scale"]).reshape(1, HEADS, 1, 1)
    query = g.cast(network, g.multiply(network, query, g.constant(network, scale)), dtype)
    np_dtype = g.numpy_type(query)
    cpb = f"{attention}.continuous_position_bias_mlp"
    bias = window.position_bias(
        weights[f"{cpb}.0.weight"], weights[f"{cpb}.0.bias"], weights[f"{cpb}.2.weight"], WINDOW
    )
    context = g.attention(
        network, query, key, value, g.constant(network, bias[None], np_dtype), mask
    )

    context = g.permute(network, context, None, (0, 2, 1, 3), (count, area, WIDTH))
    dense = f"{prefix}.attention.output.dense"
    context = g.linear(network, context, weights[f"{dense}.weight"], weights[f"{dense}.bias"])
    context = g.permute(
        network,
        context,
        (rows, cols, WINDOW, WINDOW, WIDTH),
        (0, 2, 1, 3, 4),
        (1, height, width, WIDTH),
    )
    return g.roll(network, context, (shift, shift), (1, 2)) if mask is not None else context


def _normalize(network, hidden, weights, prefix: str):
    return g.layer_norm(
        network, hidden, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"], epsilon=_NORM_EPS
    )


def _block(network, hidden, weights, prefix: str, mask, dtype):
    attended = _window_attention(network, hidden, weights, prefix, mask, dtype)
    hidden = _residual_add(
        network, hidden, _normalize(network, attended, weights, f"{prefix}.layernorm_before")
    )
    branch = g.linear(
        network,
        _branch_input(network, hidden, dtype),
        weights[f"{prefix}.intermediate.dense.weight"] * np.float32(_residual_scale(dtype)),
        weights[f"{prefix}.intermediate.dense.bias"],
    )
    branch = g.gelu(network, branch)
    branch = g.linear(
        network,
        branch,
        weights[f"{prefix}.output.dense.weight"],
        weights[f"{prefix}.output.dense.bias"],
    )
    return _residual_add(
        network, hidden, _normalize(network, branch, weights, f"{prefix}.layernorm_after")
    )


def _to_nhwc(network, tensor):
    return g.permute(network, tensor, None, (0, 2, 3, 1), None)


def _to_nchw(network, tensor):
    return g.permute(network, tensor, None, (0, 3, 1, 2), None)


def _scaled_bias(weights, prefix: str, scale: float) -> dict:
    """Convolution weights whose bias is divided by ``scale`` (input and output scaled)."""
    bias = weights[f"{prefix}.bias"]
    return {
        f"{prefix}.weight": weights[f"{prefix}.weight"],
        f"{prefix}.bias": bias if scale == 1.0 else bias / np.float32(scale),
    }


def _encoder(network, hidden, weights, mask, dtype):
    """The residual stream stays FP32: it exceeds the fp16 range on real images."""
    scale = _residual_scale(dtype)
    for index, depth in enumerate(DEPTHS):
        stage = f"swin2sr.encoder.stages.{index}"
        residual = hidden
        for layer in range(depth):
            hidden = _block(
                network,
                hidden,
                weights,
                f"{stage}.layers.{layer}",
                mask if layer % 2 else None,
                dtype,
            )
        branch = _to_nchw(network, _branch_input(network, hidden, dtype))
        for name in (f"{stage}.conv", f"{stage}.patch_embed.projection"):
            branch = g.convolution(network, branch, _scaled_bias(weights, name, scale), name)
        hidden = _residual_add(network, residual, _to_nhwc(network, branch), scale)
    return hidden


def _reconstruct(network, pixels, weights, height: int, width: int, dtype):
    mean = g.constant(network, np.asarray(_MEAN_RGB).reshape(1, 3, 1, 1))
    centered = g.elementwise(network, pixels, mean, trt.ElementWiseOperation.SUB)
    centered = g.cast(network, centered, dtype)
    shallow = g.convolution(network, centered, weights, "swin2sr.first_convolution")
    prefix = "swin2sr.embeddings.patch_embeddings"
    hidden = g.convolution(network, shallow, weights, f"{prefix}.projection")
    hidden = _normalize(network, _to_nhwc(network, hidden), weights, f"{prefix}.layernorm")
    mask = g.constant(
        network,
        window.shift_mask(height, width, WINDOW, WINDOW // 2)[:, None],
        g.numpy_type(hidden),
    )
    hidden = _encoder(network, g.cast(network, hidden, trt.float32), weights, mask, dtype)
    hidden = g.cast(network, _normalize(network, hidden, weights, "swin2sr.layernorm"), dtype)
    hidden = g.convolution(network, _to_nchw(network, hidden), weights, "swin2sr.conv_after_body")
    hidden = g.add(network, shallow, hidden)

    hidden = g.convolution(network, hidden, weights, "upsample.conv_before_upsample")
    activation = network.add_activation(hidden, trt.ActivationType.LEAKY_RELU)
    if activation is None:
        raise RuntimeError("TensorRT rejected the Swin2SR upsampler activation")
    activation.alpha = 0.01
    hidden = g.convolution(
        network, activation.get_output(0), weights, "upsample.upsample.convolution_0"
    )
    hidden = g.pixel_shuffle_x2(network, hidden, height, width)
    hidden = g.convolution(network, hidden, weights, "upsample.final_convolution")
    return g.add(network, g.cast(network, hidden, trt.float32), mean)


def build_engine(
    weights: dict, geometry: Geometry, *, precision: str = "fp16", verbose: bool = False
) -> bytes:
    if precision not in _TYPES:
        raise ValueError(f"swin2sr builds in fp16 or fp32, not {precision!r}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    height, width = geometry.padded
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    output = _reconstruct(network, pixels, weights, height, width, _TYPES[precision])
    output.name = "reconstruction"
    network.mark_output(output)
    try:
        plan = builder.build_serialized_network(network, config)
    finally:
        g.release_constants()
    if plan is None:
        raise RuntimeError("Swin2SR engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    from safetensors.numpy import load_file

    precision = request.precision.lower()
    if (request.task, request.backend) != ("images_text_to_image_edit", "trt") or (
        precision not in _TYPES
    ):
        raise ValueError(
            "swin2sr requires task=images_text_to_image_edit, backend=trt and precision fp16 "
            "or fp32"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("swin2sr builds for one image on one device")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("swin2sr builds an unquantized graph")
    if request.dynamic_kv_cache:
        raise NotImplementedError("swin2sr does not support dynamic_kv_cache")
    if (
        request.video_num_frames is not None
        or request.mtp_seq_len is not None
        or request.max_sequence_length not in (None, 1)
        or request.graph_transform is not None
    ):
        raise ValueError("swin2sr does not support the requested non-image build options")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("swin2sr does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    geometry = resolve(model_dir, request.image_height, request.image_width)
    weights = load_file(model_dir / "model.safetensors")
    validate_weights(weights)
    plan = build_engine(weights, geometry, precision=precision, verbose=bool(request.verbose))
    writer.set_header(family="swin2sr", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json", {"input_height": geometry.height, "input_width": geometry.width}
    )
