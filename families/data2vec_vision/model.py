# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build unmasked Data2Vec Vision features directly as a TensorRT graph."""

from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from .config import relative_position_index, resolve


def load_weights(root):
    root = Path(root)
    import torch

    values = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    return {key: value.float().numpy() for key, value in values.items()}


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    size, patch, width = cfg["image_size"], cfg["patch_size"], cfg["hidden_size"]
    heads, grid = cfg["num_attention_heads"], cfg["grid"]
    image = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    patches = g.add_conv2d(
        network,
        image,
        weights["embeddings.patch_embeddings.projection.weight"],
        weights["embeddings.patch_embeddings.projection.bias"],
        stride=(patch, patch),
    )
    flatten = network.add_shuffle(patches)
    flatten.reshape_dims = (width, grid * grid)
    flatten.second_transpose = (1, 0)
    cls = g.add_constant(network, (1, width), weights["embeddings.cls_token"])
    concat = network.add_concatenation([cls, flatten.get_output(0)])
    concat.axis = 0
    hidden = concat.get_output(0)
    if cfg.get("use_absolute_position_embeddings", False):
        hidden = g.add_sum(
            network,
            hidden,
            g.add_constant(network, hidden.shape, weights["embeddings.position_embeddings"]),
        )
    index = relative_position_index(grid)

    def relative_bias(name):
        return np.ascontiguousarray(weights[name][index].transpose(2, 0, 1)[None])

    shared = None
    if cfg.get("use_shared_relative_position_bias", False):
        shared = relative_bias("encoder.relative_position_bias.relative_position_bias_table")

    def linear(source, name):
        return g.add_linear(network, source, weights[f"{name}.weight"], weights.get(f"{name}.bias"))

    def norm(source, name):
        return g.add_layer_norm(
            network,
            source,
            weights[f"{name}.weight"],
            weights[f"{name}.bias"],
            cfg["layer_norm_eps"],
        )

    def scale(source, name):
        factor = g.add_constant(network, (1, width), weights[name])
        return network.add_elementwise(source, factor, trt.ElementWiseOperation.PROD).get_output(0)

    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}"
        normalized = norm(hidden, f"{prefix}.layernorm_before")
        q, k, v = [
            linear(normalized, f"{prefix}.attention.attention.{projection}")
            for projection in ("query", "key", "value")
        ]
        bias = shared
        if cfg.get("use_relative_position_bias", False):
            local = relative_bias(
                f"{prefix}.attention.attention.relative_position_bias.relative_position_bias_table"
            )
            bias = local if bias is None else local + bias
        attention = g.add_attention(
            network, q, k, v, num_heads=heads, head_dim=width // heads, bias=bias
        )
        attention = linear(attention, f"{prefix}.attention.output.dense")
        if cfg.get("layer_scale_init_value", 0.1) > 0:
            attention = scale(attention, f"{prefix}.lambda_1")
        hidden = g.add_sum(network, hidden, attention)
        inner = linear(norm(hidden, f"{prefix}.layernorm_after"), f"{prefix}.intermediate.dense")
        inner = linear(g.add_gelu(network, inner), f"{prefix}.output.dense")
        if cfg.get("layer_scale_init_value", 0.1) > 0:
            inner = scale(inner, f"{prefix}.lambda_2")
        hidden = g.add_sum(network, hidden, inner)
    hidden = norm(hidden, "layernorm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("data2vec_vision engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_token_features" or request.backend != "trt":
        raise ValueError("data2vec_vision supports image_to_token_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("data2vec_vision supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("data2vec_vision supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("data2vec_vision does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("data2vec_vision does not support max_prefill_tokens")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
        or request.max_sequence_length is not None
    ):
        raise NotImplementedError(
            "data2vec_vision does not support language or video build options"
        )
    weights = load_weights(request.model_dir)
    cfg = resolve(request.model_dir, weights)
    if any(
        value is not None and value != cfg["image_size"]
        for value in (request.image_height, request.image_width)
    ):
        raise NotImplementedError("data2vec_vision uses the checkpoint's native image resolution")
    writer.set_header(family="data2vec_vision", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json(
        "runtime.json",
        {
            "input_image_h": cfg["image_size"],
            "input_image_w": cfg["image_size"],
            "patch_size": cfg["patch_size"],
            "grid": cfg["grid"],
            "hidden_size": cfg["hidden_size"],
            "image_mean": cfg["image_mean"],
            "image_std": cfg["image_std"],
            "resample": cfg["resample"],
        },
    )
