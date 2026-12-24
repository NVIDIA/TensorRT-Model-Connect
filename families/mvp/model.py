# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional MVP encoder (fp16 or fp32) with dynamic, unpadded token input."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Graph precision -> NumPy type of the stored floating-point constants.
WORK_TYPES = {"fp16": np.float16, "fp32": np.float32}


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "mvp" or cfg.get("architectures", []) not in (
        [],
        ["MvpModel"],
        ["MvpForConditionalGeneration"],
    ):
        raise ValueError("mvp requires an MVP encoder-decoder checkpoint")
    if (
        cfg.get("use_prompt", False)
        or cfg.get("activation_function") != "gelu"
        or cfg.get("normalize_before", False)
    ):
        raise NotImplementedError(
            "mvp supports the unprompted post-normalized encoder with exact GELU"
        )
    for key in (
        "d_model",
        "encoder_attention_heads",
        "encoder_layers",
        "encoder_ffn_dim",
        "vocab_size",
        "max_position_embeddings",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"mvp requires a positive integer {key}")
    if cfg["d_model"] % cfg["encoder_attention_heads"]:
        raise ValueError("mvp encoder width must be divisible by its head count")
    maximum = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("mvp sequence profile exceeds its learned positions")
    return dict(
        cfg,
        hidden_size=cfg["d_model"],
        num_attention_heads=cfg["encoder_attention_heads"],
        num_hidden_layers=cfg["encoder_layers"],
        layer_norm_eps=1e-5,
        max_sequence_length=maximum,
    )


def build_engine(weights, cfg, *, precision="fp32", verbose=False):
    """Serialize the encoder plan; ``precision`` is the graph type, the output stays float32."""
    dtype = WORK_TYPES[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (1, -1))
    profile = builder.create_optimization_profile()
    for name in ("input_ids", "position_ids"):
        maximum = cfg["max_sequence_length"]
        profile.set_shape(name, (1, 1), (1, min(32, maximum)), (1, maximum))
    settings.add_optimization_profile(profile)
    width = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    head_dim = width // heads

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
        )

    def linear(source, prefix):
        return g.add_linear(
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], dtype
        )

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"mvp invalid embedding shape: {prefix}")
        return network.add_gather(
            g.add_constant(network, table.shape, table, dtype), source, 0
        ).get_output(0)

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    base = (
        "model.encoder" if any(name.startswith("model.encoder.") for name in weights) else "encoder"
    )
    shared = "model.shared" if base.startswith("model.") else "shared"
    embedding = base + ".embed_tokens" if base + ".embed_tokens.weight" in weights else shared
    hidden = embed(ids, embedding, cfg["vocab_size"])
    if cfg.get("scale_embedding", False):
        scale = g.add_constant(network, (1, 1, 1), np.asarray(math.sqrt(width)), dtype)
        hidden = network.add_elementwise(hidden, scale, trt.ElementWiseOperation.PROD).get_output(0)
    hidden = g.add_sum(
        network,
        hidden,
        embed(positions, base + ".embed_positions", cfg["max_position_embeddings"] + 2),
    )
    hidden = norm(hidden, base + ".layernorm_embedding")
    indices = {
        int(name[len(base + ".layers.") :].split(".")[0])
        for name in weights
        if name.startswith(base + ".layers.")
    }
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("mvp encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"{base}.layers.{layer}"
        source = hidden
        q, k, v = [
            split_heads(linear(source, f"{prefix}.self_attn.{name}_proj"))
            for name in ("q", "k", "v")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = g.add_constant(network, (1, 1, 1, 1), np.asarray(1 / math.sqrt(head_dim)), dtype)
        scores = network.add_elementwise(scores, scale, trt.ElementWiseOperation.PROD).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        combined = network.add_shuffle(context)
        combined.first_transpose = (0, 2, 1, 3)
        combined.reshape_dims = (0, 0, width)
        attention = linear(combined.get_output(0), prefix + ".self_attn.out_proj")
        hidden = norm(g.add_sum(network, hidden, attention), prefix + ".self_attn_layer_norm")
        inner = g.add_gelu(network, linear(hidden, prefix + ".fc1"), dtype)
        hidden = norm(
            g.add_sum(network, hidden, linear(inner, prefix + ".fc2")), prefix + ".final_layer_norm"
        )
    if hidden.dtype != trt.float32:
        # The fp16 graph returns float32 features, so the runtime contract is unchanged.
        hidden = network.add_cast(hidden, trt.float32).get_output(0)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    try:
        plan = builder.build_serialized_network(network, settings)
    finally:
        g.release(network)
    if plan is None:
        raise RuntimeError("mvp engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("mvp supports text_to_token_features on TensorRT")
    if request.precision not in WORK_TYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("mvp supports unquantized fp16 or fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("mvp supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("mvp does not support dynamic_kv_cache")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("mvp does not support image, video, or decoder build options")
    cfg = resolve(request.model_dir, request.max_sequence_length)
    if (Path(request.model_dir) / "model.safetensors").is_file():
        from safetensors.numpy import load_file

        weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    else:
        import torch

        tensors = torch.load(
            Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
        )
        weights = {name: value.float().numpy() for name, value in tensors.items()}
    writer.set_header(family="mvp", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, precision=request.precision, verbose=request.verbose),
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
