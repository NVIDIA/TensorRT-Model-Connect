# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build an I-JEPA image feature extractor bundle as one strongly typed FP32 TensorRT network."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from .checkpoint import load_weights, read_metadata

if TYPE_CHECKING:
    from tensorrt_model_connect.build import BuildRequest
    from tensorrt_model_connect.bundle_writer import BundleWriter

SUPPORTED_TASKS = (
    "image_to_token_and_pooled_features",
    "image_to_token_features",
    "image_to_pooled_features",
)


def build_engine(weights: dict, cfg: dict, *, verbose: bool = False) -> bytes:
    import tensorrt as trt

    from . import graph as g

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    config = builder.create_builder_config()
    config.builder_optimization_level = 3
    config.clear_flag(trt.BuilderFlag.TF32)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)

    image_h = cfg["input_image_h"]
    image_w = cfg["input_image_w"]
    patch_h = cfg["patch_h"]
    patch_w = cfg["patch_w"]
    num_patches = cfg["num_patches"]
    hidden_size = cfg["hidden_size"]
    num_heads = cfg["num_attention_heads"]
    head_dim = cfg["head_dim"]
    eps = cfg["layer_norm_eps"]
    qkv_bias = cfg["qkv_bias"]

    pixels = network.add_input("pixel_values", trt.float32, (1, 3, image_h, image_w))
    if pixels is None:
        raise RuntimeError("TensorRT rejected the I-JEPA pixel_values input")

    patches = g.add_conv2d(
        network,
        pixels,
        weights["embeddings.patch_embeddings.projection.weight"],
        weights["embeddings.patch_embeddings.projection.bias"],
        stride=(patch_h, patch_w),
    )
    flat = network.add_shuffle(patches)
    if flat is None:
        raise RuntimeError("TensorRT rejected I-JEPA patch flatten")
    flat.reshape_dims = (hidden_size, num_patches)
    flat.second_transpose = (1, 0)
    hidden = g.output(flat)

    pos = g.add_constant(
        network,
        (num_patches, hidden_size),
        weights["embeddings.position_embeddings"],
    )
    hidden = g.add_sum(network, hidden, pos)

    for index in range(cfg["num_hidden_layers"]):
        layer = f"encoder.layer.{index}"

        normed = g.add_layer_norm(
            network,
            hidden,
            weights[f"{layer}.layernorm_before.weight"],
            weights[f"{layer}.layernorm_before.bias"],
            eps,
        )
        qkv = []
        for proj in ("query", "key", "value"):
            bias = weights[f"{layer}.attention.attention.{proj}.bias"] if qkv_bias else None
            qkv.append(
                g.add_linear(
                    network,
                    normed,
                    weights[f"{layer}.attention.attention.{proj}.weight"],
                    bias,
                )
            )
        attn = g.add_attention(network, *qkv, num_heads=num_heads, head_dim=head_dim)
        attn = g.add_linear(
            network,
            attn,
            weights[f"{layer}.attention.output.dense.weight"],
            weights[f"{layer}.attention.output.dense.bias"],
        )
        hidden = g.add_sum(network, hidden, attn)

        normed = g.add_layer_norm(
            network,
            hidden,
            weights[f"{layer}.layernorm_after.weight"],
            weights[f"{layer}.layernorm_after.bias"],
            eps,
        )
        mlp = g.add_linear(
            network,
            normed,
            weights[f"{layer}.intermediate.dense.weight"],
            weights[f"{layer}.intermediate.dense.bias"],
        )
        mlp = g.add_gelu(network, mlp)
        mlp = g.add_linear(
            network,
            mlp,
            weights[f"{layer}.output.dense.weight"],
            weights[f"{layer}.output.dense.bias"],
        )
        hidden = g.add_sum(network, hidden, mlp)

    hidden = g.add_layer_norm(
        network,
        hidden,
        weights["layernorm.weight"],
        weights["layernorm.bias"],
        eps,
    )
    if tuple(hidden.shape) != (num_patches, hidden_size):
        raise RuntimeError(
            f"Unexpected I-JEPA output shape {tuple(hidden.shape)}; expected {(num_patches, hidden_size)}"
        )
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not serialize the I-JEPA engine")
    return bytes(plan)


def build(request: BuildRequest, writer: BundleWriter) -> None:
    if request.dynamic_kv_cache:
        raise NotImplementedError("ijepa does not support dynamic_kv_cache")
    if request.task not in SUPPORTED_TASKS:
        raise ValueError(f"ijepa supports only tasks {SUPPORTED_TASKS}, got {request.task!r}")
    if request.precision.lower() != "fp32":
        raise ValueError(f"ijepa requires FP32 precision, got {request.precision!r}")
    if (
        request.backend != "trt"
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
        raise ValueError("Unsupported I-JEPA build option")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ijepa does not support max_prefill_tokens")

    model_dir = Path(request.model_dir)
    cfg = read_metadata(model_dir)
    if request.image_height not in (None, cfg["input_image_h"]) or request.image_width not in (
        None,
        cfg["input_image_w"],
    ):
        raise ValueError(
            f"ijepa input size is fixed at {cfg['input_image_h']}x{cfg['input_image_w']}"
        )

    weights = load_weights(model_dir, cfg)
    plan = build_engine(weights, cfg, verbose=bool(request.verbose))

    writer.set_header(family="ijepa", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {
            "input_image_h": cfg["input_image_h"],
            "input_image_w": cfg["input_image_w"],
            "patch_h": cfg["patch_h"],
            "patch_w": cfg["patch_w"],
            "grid_rows": cfg["grid_rows"],
            "grid_cols": cfg["grid_cols"],
            "hidden_size": cfg["hidden_size"],
            "image_mean": cfg["image_mean"],
            "image_std": cfg["image_std"],
            "rescale_factor": cfg["rescale_factor"],
            "resample": cfg["resample"],
        },
    )
