# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Headless Splinter checkpoint encoder with dynamic, unpadded token input."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from .quantization import FORMATS, quantize_splinter, reject_quantized_checkpoint


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "splinter" or cfg.get("architectures") != [
        "SplinterForQuestionAnswering"
    ]:
        raise ValueError("splinter requires a SplinterForQuestionAnswering checkpoint")
    if cfg.get("is_decoder", False) or cfg.get("add_cross_attention", False):
        raise NotImplementedError(
            "splinter supports the bidirectional encoder without cross attention"
        )
    if (
        cfg.get("position_embedding_type", "absolute") != "absolute"
        or cfg.get("hidden_act", "gelu") != "gelu"
    ):
        raise NotImplementedError("splinter requires absolute positions and exact GELU")
    for field in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "type_vocab_size",
    ):
        if not isinstance(cfg.get(field), int) or isinstance(cfg[field], bool) or cfg[field] < 1:
            raise ValueError(f"splinter requires a positive integer {field}")
    if cfg["hidden_size"] % cfg["num_attention_heads"]:
        raise ValueError("splinter hidden size must be divisible by the attention head count")
    eps = float(cfg.get("layer_norm_eps", 1e-12))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("splinter layer norm epsilon must be positive and finite")
    length = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or not 1 <= length <= cfg["max_position_embeddings"]
    ):
        raise ValueError("splinter sequence profile exceeds the checkpoint position capacity")
    return dict(cfg, layer_norm_eps=eps, max_sequence_length=length)


PRECISIONS = ("fp16", "fp32")


def build_engine(weights, cfg, *, precision="fp32", quant_ctx=None, verbose=False):
    """Build the encoder plan.

    ``precision`` is the type of the projections, attention and GELU. The embedding sum and
    every layer norm take their statistics in fp32, and the output stays fp32 in both
    precisions. ``quant_ctx`` (``quantization.SplinterQuantContext``) adds FP8 projections.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"splinter precision must be one of {PRECISIONS}, got {precision!r}")
    work = np.float16 if precision == "fp16" else np.float32
    work_trt = trt.float16 if precision == "fp16" else trt.float32
    if work is not np.float32:
        # Cast the projection weights once; the dict keeps them alive until the plan is built.
        weights = {
            name: value.astype(work)
            if name.startswith("encoder.") and ".LayerNorm." not in name
            else value
            for name, value in weights.items()
        }
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure_build(trt, settings)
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
        matmul = None
        if quant_ctx is not None and quant_ctx.should_quantize(prefix):
            matmul = quant_ctx.matmul(prefix)
        return g.add_linear(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            dtype=work,
            matmul=matmul,
        )

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"splinter invalid embedding shape: {prefix}")
        return network.add_gather(
            g.add_constant(network, table.shape, table), source, 0
        ).get_output(0)

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    hidden = embed(ids, "embeddings.word_embeddings", cfg["vocab_size"])
    types = weights["embeddings.token_type_embeddings.weight"]
    if types.shape != (cfg["type_vocab_size"], width):
        raise ValueError("splinter token-type embedding shape disagrees with config")
    hidden = g.add_sum(network, hidden, g.add_constant(network, (1, 1, width), types[0]))
    hidden = g.add_sum(
        network,
        hidden,
        embed(positions, "embeddings.position_embeddings", cfg["max_position_embeddings"]),
    )
    hidden = norm(hidden, "embeddings.LayerNorm")
    if work_trt != trt.float32:
        # The layer norms below take fp32 statistics of this stream and cast back.
        hidden = network.add_cast(hidden, work_trt).get_output(0)
    indices = {int(name.split(".")[2]) for name in weights if name.startswith("encoder.layer.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("splinter encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}"
        q, k, v = [
            split_heads(linear(hidden, f"{prefix}.attention.self.{name}"))
            for name in ("query", "key", "value")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = g.add_constant(
            network, (1, 1, 1, 1), np.asarray(1 / math.sqrt(head_dim)), dtype=work
        )
        scores = network.add_elementwise(scores, scale, trt.ElementWiseOperation.PROD).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        combined = network.add_shuffle(context)
        combined.first_transpose = (0, 2, 1, 3)
        combined.reshape_dims = (0, 0, width)
        attention = linear(combined.get_output(0), prefix + ".attention.output.dense")
        hidden = norm(g.add_sum(network, hidden, attention), prefix + ".attention.output.LayerNorm")
        inner = g.add_gelu(network, linear(hidden, prefix + ".intermediate.dense"), dtype=work)
        inner = linear(inner, prefix + ".output.dense")
        hidden = norm(g.add_sum(network, hidden, inner), prefix + ".output.LayerNorm")
    if work_trt != trt.float32:
        hidden = network.add_cast(hidden, trt.float32).get_output(0)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("splinter engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("splinter supports text_to_token_features on TensorRT")
    precision = request.precision
    if precision not in PRECISIONS:
        raise NotImplementedError(f"splinter builds {' or '.join(PRECISIONS)}, got {precision!r}")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"splinter quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and precision != "fp16":
        raise NotImplementedError(f"splinter FP8 requires precision fp16, got {precision!r}")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("splinter supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("splinter does not support dynamic_kv_cache")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "splinter does not support image, video, or decoder build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    if quantization is not None:
        reject_quantized_checkpoint(request.model_dir)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    if any(not name.startswith("splinter.") for name in tensors):
        raise ValueError("splinter token-feature path requires the headless backbone checkpoint")
    weights = {
        name.removeprefix("splinter."): value.float().numpy() for name, value in tensors.items()
    }
    writer.set_header(family="splinter", task=request.task, backend=request.backend)
    quant_ctx = None
    if quantization is not None:
        quant_ctx = quantize_splinter(cfg, weights, quantization, precision=precision)
    plan = build_engine(
        weights, cfg, precision=precision, quant_ctx=quant_ctx, verbose=request.verbose
    )
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
