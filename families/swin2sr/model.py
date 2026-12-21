# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a strongly typed Swin2SR classical ×2 super-resolution engine."""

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


def _project_qkv(network, tokens, weights, prefix: str, count: int):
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
    qkv = g.linear(network, tokens, projection, bias)
    qkv = g.permute(network, qkv, (count, area, 3, HEADS, head_width), (2, 0, 3, 1, 4), None)
    return tuple(
        g.reshape(
            network, g.slice_axis(network, qkv, 0, index, 1), (count, HEADS, area, head_width)
        )
        for index in range(3)
    )


def _window_attention(network, hidden, weights, prefix: str, mask):
    _, height, width, _ = hidden.shape
    rows, cols = height // WINDOW, width // WINDOW
    count, area, shift = rows * cols, WINDOW**2, WINDOW // 2
    if mask is not None:
        hidden = g.roll(network, hidden, (-shift, -shift), (1, 2))
    tokens = g.permute(
        network, hidden, (rows, WINDOW, cols, WINDOW, WIDTH), (0, 2, 1, 3, 4), (count, area, WIDTH)
    )

    attention = f"{prefix}.attention.self"
    query, key, value = _project_qkv(network, tokens, weights, attention, count)
    query = g.l2_normalize(network, query, epsilon=1e-12)
    key = g.l2_normalize(network, key, epsilon=1e-12)
    scale = window.logit_scale(weights[f"{attention}.logit_scale"]).reshape(1, HEADS, 1, 1)
    query = g.multiply(network, query, g.constant(network, scale))
    cpb = f"{attention}.continuous_position_bias_mlp"
    bias = window.position_bias(
        weights[f"{cpb}.0.weight"], weights[f"{cpb}.0.bias"], weights[f"{cpb}.2.weight"], WINDOW
    )
    context = g.attention(network, query, key, value, g.constant(network, bias[None]), mask)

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


def _block(network, hidden, weights, prefix: str, mask):
    attended = _window_attention(network, hidden, weights, prefix, mask)
    hidden = g.add(
        network, hidden, _normalize(network, attended, weights, f"{prefix}.layernorm_before")
    )
    branch = g.linear(
        network,
        hidden,
        weights[f"{prefix}.intermediate.dense.weight"],
        weights[f"{prefix}.intermediate.dense.bias"],
    )
    branch = g.gelu(network, branch)
    branch = g.linear(
        network,
        branch,
        weights[f"{prefix}.output.dense.weight"],
        weights[f"{prefix}.output.dense.bias"],
    )
    return g.add(network, hidden, _normalize(network, branch, weights, f"{prefix}.layernorm_after"))


def _to_nhwc(network, tensor):
    return g.permute(network, tensor, None, (0, 2, 3, 1), None)


def _to_nchw(network, tensor):
    return g.permute(network, tensor, None, (0, 3, 1, 2), None)


def _encoder(network, hidden, weights, mask):
    for index, depth in enumerate(DEPTHS):
        stage = f"swin2sr.encoder.stages.{index}"
        residual = hidden
        for layer in range(depth):
            hidden = _block(
                network, hidden, weights, f"{stage}.layers.{layer}", mask if layer % 2 else None
            )
        branch = g.convolution(network, _to_nchw(network, hidden), weights, f"{stage}.conv")
        branch = g.convolution(network, branch, weights, f"{stage}.patch_embed.projection")
        hidden = g.add(network, residual, _to_nhwc(network, branch))
    return hidden


def _reconstruct(network, pixels, weights, height: int, width: int):
    mean = g.constant(network, np.asarray(_MEAN_RGB).reshape(1, 3, 1, 1))
    centered = g.elementwise(network, pixels, mean, trt.ElementWiseOperation.SUB)
    shallow = g.convolution(network, centered, weights, "swin2sr.first_convolution")
    prefix = "swin2sr.embeddings.patch_embeddings"
    hidden = g.convolution(network, shallow, weights, f"{prefix}.projection")
    hidden = _normalize(network, _to_nhwc(network, hidden), weights, f"{prefix}.layernorm")
    mask = g.constant(network, window.shift_mask(height, width, WINDOW, WINDOW // 2)[:, None])
    hidden = _encoder(network, hidden, weights, mask)
    hidden = _normalize(network, hidden, weights, "swin2sr.layernorm")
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
    return g.add(
        network, g.convolution(network, hidden, weights, "upsample.final_convolution"), mean
    )


def build_engine(weights: dict, geometry: Geometry, *, verbose: bool = False) -> bytes:
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    height, width = geometry.padded
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, height, width))
    output = _reconstruct(network, pixels, weights, height, width)
    output.name = "reconstruction"
    network.mark_output(output)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("Swin2SR engine build failed")
    return bytes(plan)


def build(request, writer) -> None:
    from safetensors.numpy import load_file

    if (request.task, request.backend, request.precision.lower()) != (
        "images_text_to_image_edit",
        "trt",
        "fp32",
    ):
        raise ValueError(
            "swin2sr requires task=images_text_to_image_edit, backend=trt and precision=fp32"
        )
    if (request.max_batch_size, request.tensor_parallel_size, request.context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("swin2sr builds for one image on one device")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise ValueError("swin2sr builds an unquantized FP32 graph")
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
    plan = build_engine(weights, geometry, verbose=bool(request.verbose))
    writer.set_header(family="swin2sr", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json", {"input_height": geometry.height, "input_width": geometry.width}
    )
