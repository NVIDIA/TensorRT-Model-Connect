# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional BigBirdPegasus encoder with dynamic, unpadded token input.

The weights, the projections, the attention and GELU run in the build precision (fp16 by
default, bf16 or FP32). The residual stream, the layer norms and the output features stay
FP32 in every precision, so the engine inputs and outputs are the same for every precision.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "bigbird_pegasus" or cfg.get("architectures") != [
        "BigBirdPegasusForConditionalGeneration"
    ]:
        raise ValueError("bigbird_pegasus requires its conditional-generation checkpoint metadata")
    if (
        cfg.get("activation_function") != "gelu_new"
        or cfg.get("attention_type") != "block_sparse"
        or cfg.get("use_bias", False)
    ):
        raise NotImplementedError(
            "bigbird_pegasus supports the checkpoint's bias-free attention and short-input full-attention fallback"
        )
    for key in (
        "d_model",
        "encoder_attention_heads",
        "encoder_layers",
        "encoder_ffn_dim",
        "vocab_size",
        "max_position_embeddings",
        "num_random_blocks",
        "block_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"bigbird_pegasus requires a positive integer {key}")
    if cfg["d_model"] % cfg["encoder_attention_heads"]:
        raise ValueError("bigbird_pegasus encoder width must be divisible by its head count")
    fallback_limit = min(
        cfg["max_position_embeddings"], (5 + 2 * cfg["num_random_blocks"]) * cfg["block_size"]
    )
    maximum = min(64, fallback_limit) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= fallback_limit:
        raise ValueError(
            "bigbird_pegasus sequence profile exceeds the reference full-attention fallback domain"
        )
    return dict(
        cfg,
        hidden_size=cfg["d_model"],
        num_attention_heads=cfg["encoder_attention_heads"],
        num_hidden_layers=cfg["encoder_layers"],
        layer_norm_eps=1e-5,
        max_sequence_length=maximum,
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    dtype = PRECISIONS[precision]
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

    def cast(source, target):
        return source if source.dtype == target else network.add_cast(source, target).get_output(0)

    def compute_constant(shape, values):
        """A constant in the compute type (bf16 through a cast that TensorRT folds at build)."""
        if dtype == trt.float16:
            return g.add_constant(network, shape, values, dtype=np.float16)
        return cast(g.add_constant(network, shape, values), dtype)

    def linear(source, prefix):
        """``source @ weight.T + bias`` in the compute type."""
        source = cast(source, dtype)
        weight, bias = weights[prefix + ".weight"], weights.get(prefix + ".bias")
        out = network.add_matrix_multiply(
            source,
            trt.MatrixOperation.NONE,
            compute_constant((1, *weight.shape), weight),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        if bias is None:
            return out
        return g.add_sum(network, out, compute_constant((1, 1, bias.shape[0]), bias))

    def gelu_new(source):
        def constant(value):
            return compute_constant((1, 1, 1), np.asarray(value))

        def multiply(a, b):
            return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

        cube = multiply(multiply(source, source), source)
        inner = g.add_sum(network, source, multiply(cube, constant(0.044715)))
        inner = multiply(inner, constant(math.sqrt(2 / math.pi)))
        gate = network.add_activation(inner, trt.ActivationType.TANH).get_output(0)
        return multiply(multiply(source, constant(0.5)), g.add_sum(network, constant(1.0), gate))

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"bigbird_pegasus invalid embedding shape: {prefix}")
        return cast(
            network.add_gather(compute_constant(table.shape, table), source, 0).get_output(0),
            trt.float32,
        )

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    embedding = (
        "model.encoder.embed_tokens"
        if "model.encoder.embed_tokens.weight" in weights
        else "model.shared"
    )
    hidden = embed(ids, embedding, cfg["vocab_size"])
    if cfg.get("scale_embedding", False):
        scale = g.add_constant(network, (1, 1, 1), np.asarray(math.sqrt(width)))
        hidden = network.add_elementwise(hidden, scale, trt.ElementWiseOperation.PROD).get_output(0)
    hidden = g.add_sum(
        network,
        hidden,
        embed(positions, "model.encoder.embed_positions", cfg["max_position_embeddings"]),
    )
    indices = {
        int(name.split(".")[3]) for name in weights if name.startswith("model.encoder.layers.")
    }
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("bigbird_pegasus encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.encoder.layers.{layer}"
        source = norm(hidden, prefix + ".self_attn_layer_norm")
        q, k, v = [
            split_heads(linear(source, f"{prefix}.self_attn.self.{name}"))
            for name in ("query", "key", "value")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = compute_constant((1, 1, 1, 1), np.asarray(math.sqrt(head_dim)))
        scores = network.add_elementwise(scores, scale, trt.ElementWiseOperation.DIV).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        combined = network.add_shuffle(context)
        combined.first_transpose = (0, 2, 1, 3)
        combined.reshape_dims = (0, 0, width)
        attention = linear(combined.get_output(0), prefix + ".self_attn.output")
        hidden = g.add_sum(network, hidden, cast(attention, trt.float32))
        source = norm(hidden, prefix + ".final_layer_norm")
        inner = gelu_new(linear(source, prefix + ".fc1"))
        hidden = g.add_sum(network, hidden, cast(linear(inner, prefix + ".fc2"), trt.float32))
    hidden = norm(hidden, "model.encoder.layernorm_embedding")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("bigbird_pegasus engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("bigbird_pegasus supports text_to_token_features on TensorRT")
    if request.precision not in PRECISIONS:
        raise NotImplementedError("bigbird_pegasus builds at fp16, bf16 or fp32")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("bigbird_pegasus does not support quantization")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("bigbird_pegasus supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("bigbird_pegasus does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("bigbird_pegasus does not support max_prefill_tokens")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "bigbird_pegasus does not support image, video, or decoder build options"
        )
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
    writer.set_header(family="bigbird_pegasus", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, verbose=request.verbose, precision=request.precision),
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
