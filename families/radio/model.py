# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the C-RADIO tensor and summary heads in one strongly typed TensorRT network."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from . import checkpoint as ckpt
from .support import TASKS

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter


def build_engine(weights: dict, *, verbose: bool) -> bytes:
    import tensorrt as trt

    from . import graph as g

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    width = ckpt.HIDDEN
    patch = ckpt.PATCH_SIZE
    pixels = network.add_input(
        "pixel_values", trt.float32, (1, 3, ckpt.IMAGE_SIZE, ckpt.IMAGE_SIZE)
    )
    if pixels is None:
        raise RuntimeError("TensorRT rejected the C-RADIO input")
    mean = g.add_constant(network, (1, 3, 1, 1), weights["input_conditioner.norm_mean"])
    std = g.add_constant(network, (1, 3, 1, 1), weights["input_conditioner.norm_std"])
    centered = g.output(network.add_elementwise(pixels, mean, trt.ElementWiseOperation.SUB))
    normalized = g.output(network.add_elementwise(centered, std, trt.ElementWiseOperation.DIV))

    prefix = "model.patch_generator."
    projection = weights[prefix + "embedder.weight"].reshape(width, 3, patch, patch)
    spatial = g.add_conv2d(network, normalized, projection, stride=(patch, patch))
    patches = network.add_shuffle(spatial)
    if patches is None:
        raise RuntimeError("TensorRT rejected the C-RADIO patch reshape")
    patches.reshape_dims = (width, ckpt.PATCH_TOKENS)
    patches.second_transpose = (1, 0)
    position = g.add_constant(network, (ckpt.PATCH_TOKENS, width), weights[prefix + "pos_embed"])
    tokens = g.add_sum(network, g.output(patches), position)
    prefix_tokens = g.add_constant(
        network, (ckpt.PREFIX_TOKENS, width), weights[prefix + "cls_token.token"]
    )
    concat = network.add_concatenation([prefix_tokens, tokens])
    if concat is None:
        raise RuntimeError("TensorRT rejected the C-RADIO prefix concatenation")
    concat.axis = 0
    hidden = g.output(concat)

    for index in range(ckpt.LAYERS):
        block = f"model.blocks.{index}."
        normed = g.add_layer_norm(
            network, hidden, weights[block + "norm1.weight"], weights[block + "norm1.bias"], 1e-6
        )
        qkv_weight = weights[block + "attn.qkv.weight"].reshape(3, width, width)
        qkv_bias = weights[block + "attn.qkv.bias"].reshape(3, width)
        qkv = [
            g.add_linear(network, normed, w, b) for w, b in zip(qkv_weight, qkv_bias, strict=True)
        ]
        attn = g.add_attention(network, *qkv, num_heads=ckpt.HEADS, head_dim=width // ckpt.HEADS)
        attn = g.add_linear(
            network, attn, weights[block + "attn.proj.weight"], weights[block + "attn.proj.bias"]
        )
        hidden = g.add_sum(network, hidden, attn)
        normed = g.add_layer_norm(
            network, hidden, weights[block + "norm2.weight"], weights[block + "norm2.bias"], 1e-6
        )
        expanded = g.add_linear(
            network, normed, weights[block + "mlp.fc1.weight"], weights[block + "mlp.fc1.bias"]
        )
        activated = g.add_gelu(network, expanded)
        mlp = g.add_layer_norm(
            network,
            activated,
            weights[block + "mlp.norm.weight"],
            weights[block + "mlp.norm.bias"],
            1e-5,
        )
        mlp = g.add_linear(
            network, mlp, weights[block + "mlp.fc2.weight"], weights[block + "mlp.fc2.bias"]
        )
        hidden = g.add_sum(network, hidden, mlp)

    patches_output = g.output(
        network.add_slice(hidden, (ckpt.PREFIX_TOKENS, 0), (ckpt.PATCH_TOKENS, width), (1, 1))
    )
    patches_output.name = "patch_features"
    network.mark_output(patches_output)
    summary = g.output(
        network.add_slice(hidden, (0, 0), (len(ckpt.SUMMARY_INDICES), width), (1, 1))
    )
    summary.name = "summary_features"
    network.mark_output(summary)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the C-RADIO engine")
    return bytes(plan)


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("radio does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("radio does not support max_prefill_tokens")
    if (
        request.task not in TASKS
        or request.precision.lower() != "fp32"
        or request.backend != "trt"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
        or request.max_sequence_length is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("Unsupported C-RADIO build option")
    if request.image_height not in (None, ckpt.IMAGE_SIZE) or request.image_width not in (
        None,
        ckpt.IMAGE_SIZE,
    ):
        raise ValueError("C-RADIO expects its preferred 432x432 image size")
    weights = ckpt.load_checkpoint(Path(request.model_dir))
    plan = build_engine(weights, verbose=bool(request.verbose))
    writer.set_header(family="radio", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
