# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GroupViT causal text tower with final normalized token features."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root, max_sequence_length=None):
    parent = json.loads((Path(root) / "config.json").read_text())
    if parent.get("model_type") != "groupvit" or parent.get("architectures") != ["GroupViTModel"]:
        raise ValueError("groupvit requires GroupViTModel checkpoint metadata")
    cfg = dict(parent["text_config"])
    if cfg.get("hidden_act") != "quick_gelu":
        raise NotImplementedError("groupvit supports the QuickGELU text tower")
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "vocab_size",
        "max_position_embeddings",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"groupvit requires a positive integer {key}")
    if cfg["hidden_size"] % cfg["num_attention_heads"] or not cfg.get("layer_norm_eps", 0) > 0:
        raise ValueError("groupvit requires complete attention heads and positive norm epsilon")
    maximum = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("groupvit sequence profile exceeds its learned positions")
    return dict(cfg, max_sequence_length=maximum)


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    maximum, width, heads = (
        cfg["max_sequence_length"],
        cfg["hidden_size"],
        cfg["num_attention_heads"],
    )
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, min(32, maximum)), (1, maximum))
    profile.set_shape("position_ids", (1,), (min(32, maximum),), (maximum,))
    settings.add_optimization_profile(profile)

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def linear(source, prefix):
        return g.add_linear(network, source, weights[prefix + ".weight"], weights[prefix + ".bias"])

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def split(source):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, heads, width // heads)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    table = weights["text_model.embeddings.token_embedding.weight"]
    positional = weights["text_model.embeddings.position_embedding.weight"]
    if table.shape != (cfg["vocab_size"], width) or positional.shape != (
        cfg["max_position_embeddings"],
        width,
    ):
        raise ValueError("groupvit text embedding tables disagree with metadata")
    hidden = network.add_gather(g.add_constant(network, table.shape, table), ids, 0).get_output(0)
    offsets = network.add_gather(
        g.add_constant(network, positional.shape, positional), positions, 0
    ).get_output(0)
    reshape = network.add_shuffle(offsets)
    reshape.reshape_dims = (1, -1, width)
    hidden = g.add_sum(network, hidden, reshape.get_output(0))
    causal = np.where(
        np.arange(maximum)[None, :] > np.arange(maximum)[:, None], np.finfo(np.float32).min, 0
    ).astype(np.float32)
    mask = network.add_gather(
        g.add_constant(network, causal.shape, causal), positions, 0
    ).get_output(0)
    mask = network.add_gather(mask, positions, 1).get_output(0)
    shaped = network.add_shuffle(mask)
    # Both dynamic sequence axes come from the gathered mask.
    shape = network.add_cast(network.add_shape(mask).get_output(0), trt.int32).get_output(0)
    prefix = g.add_constant(network, (2,), [1, 1], np.int32)
    dimensions = network.add_concatenation([prefix, shape])
    dimensions.axis = 0
    shaped.set_input(1, dimensions.get_output(0))
    mask = shaped.get_output(0)
    indices = {int(k.split(".")[3]) for k in weights if k.startswith("text_model.encoder.layers.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("groupvit text encoder depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"text_model.encoder.layers.{index}"
        source = norm(hidden, prefix + ".layer_norm1")
        q = linear(source, prefix + ".self_attn.q_proj")
        q = multiply(q, g.add_constant(network, (1, 1, 1), np.asarray((width // heads) ** -0.5)))
        q, k, v = (
            split(q),
            split(linear(source, prefix + ".self_attn.k_proj")),
            split(linear(source, prefix + ".self_attn.v_proj")),
        )
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probabilities = network.add_softmax(g.add_sum(network, scores, mask))
        probabilities.axes = 1 << 3
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        hidden = g.add_sum(
            network, hidden, linear(merged.get_output(0), prefix + ".self_attn.out_proj")
        )
        inner = linear(norm(hidden, prefix + ".layer_norm2"), prefix + ".mlp.fc1")
        gate = network.add_activation(
            multiply(inner, g.add_constant(network, (1, 1, 1), np.asarray(1.702))),
            trt.ActivationType.SIGMOID,
        ).get_output(0)
        hidden = g.add_sum(network, hidden, linear(multiply(inner, gate), prefix + ".mlp.fc2"))
    hidden = norm(hidden, "text_model.final_layer_norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("groupvit engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("groupvit supports text_to_token_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("groupvit supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("groupvit supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("groupvit does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("groupvit does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
        )
    ):
        raise NotImplementedError(
            "groupvit text embeddings do not support image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    writer.set_header(family="groupvit", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json(
        "runtime.json",
        dict(
            hidden_size=cfg["hidden_size"],
            vocab_size=cfg["vocab_size"],
            max_sequence_length=cfg["max_sequence_length"],
        ),
    )
