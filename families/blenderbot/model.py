# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional Blenderbot encoder with dynamic, unpadded token input.

The projections, the attention and GELU run in the build precision (fp16 by default, or
FP32). The embeddings are added, and the residual stream, the layer norms and the output
features stay FP32 in every precision. ``--quantization fp8`` routes the attention and MLP
projections through FP8 Q/DQ (see quantization.py).
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from .quantization import make_quant_context

PRECISIONS = {"fp32": (trt.float32, np.float32), "fp16": (trt.float16, np.float16)}


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "blenderbot" or cfg.get("architectures") != [
        "BlenderbotForConditionalGeneration"
    ]:
        raise ValueError("blenderbot requires its conditional-generation checkpoint metadata")
    if (
        cfg.get("activation_function") != "gelu"
        or not cfg.get("normalize_before", True)
        or cfg.get("normalize_embedding", False)
        or cfg.get("static_position_embeddings", False)
        or cfg.get("extra_pos_embeddings", 0) != 0
        or not cfg.get("add_final_layer_norm", True)
    ):
        raise NotImplementedError(
            "blenderbot encoder features require pre-layer normalization, learned positions, and exact GELU"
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
            raise ValueError(f"blenderbot requires a positive integer {key}")
    if cfg["d_model"] % cfg["encoder_attention_heads"]:
        raise ValueError("blenderbot encoder width must be divisible by its head count")
    maximum = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("blenderbot sequence profile exceeds its learned position table")
    return dict(
        cfg,
        hidden_size=cfg["d_model"],
        num_attention_heads=cfg["encoder_attention_heads"],
        num_hidden_layers=cfg["encoder_layers"],
        layer_norm_eps=1e-5,
        max_sequence_length=maximum,
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (1, -1))
    profile = builder.create_optimization_profile()
    for name in ("input_ids", "position_ids"):
        maximum = cfg["max_sequence_length"]
        profile.set_shape(name, (1, 1), (1, min(32, maximum)), (1, maximum))
    settings.add_optimization_profile(profile)
    dtype, np_dtype = PRECISIONS[precision]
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

    def linear(source, prefix):
        """``source @ weight.T + bias`` in the compute type."""
        matmul = None
        if quant_ctx is not None and quant_ctx.should_quantize(prefix):
            weight = weights[prefix + ".weight"]

            def matmul(net, activation):
                return quant_ctx.matmul(net, activation, prefix, weight)

        return g.add_linear(
            network,
            cast(source, dtype),
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            np_dtype,
            matmul=matmul,
        )

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"blenderbot invalid embedding shape: {prefix}")
        gathered = network.add_gather(
            g.add_constant(network, table.shape, table, np_dtype), source, 0
        ).get_output(0)
        return cast(gathered, trt.float32)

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
        raise ValueError("blenderbot encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.encoder.layers.{layer}"
        source = norm(hidden, prefix + ".self_attn_layer_norm")
        q, k, v = [
            split_heads(linear(source, f"{prefix}.self_attn.{name}_proj"))
            for name in ("q", "k", "v")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = g.add_constant(network, (1, 1, 1, 1), np.asarray(1 / math.sqrt(head_dim)), np_dtype)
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
        hidden = g.add_sum(network, hidden, cast(attention, trt.float32))
        source = norm(hidden, prefix + ".final_layer_norm")
        inner = g.add_gelu(network, linear(source, prefix + ".fc1"), np_dtype)
        hidden = g.add_sum(network, hidden, cast(linear(inner, prefix + ".fc2"), trt.float32))
    hidden = norm(hidden, "model.encoder.layer_norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("blenderbot engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("blenderbot supports text_to_token_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("blenderbot supports fp16 or fp32, quantization fp8 or none")
    quantized = request.quantization == "fp8"
    if quantized and request.precision != "fp16":
        raise NotImplementedError("blenderbot fp8 builds need precision fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("blenderbot supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("blenderbot does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("blenderbot does not support max_prefill_tokens")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "blenderbot does not support image, video, or decoder build options"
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
    writer.set_header(family="blenderbot", task=request.task, backend=request.backend)
    # The projections are quantized from the original checkpoint while the graph is built,
    # with the stored activation scales. Quantized weights are never stored.
    quant_ctx = make_quant_context(weights, cfg) if quantized else None
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights, cfg, verbose=request.verbose, precision=request.precision, quant_ctx=quant_ctx
        ),
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
