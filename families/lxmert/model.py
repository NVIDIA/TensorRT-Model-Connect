# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LXMERT pre-cross-modal text encoder with dynamic, unpadded token input."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Graph precision -> NumPy and TensorRT types of the work tensors.
WORK_TYPES = {"fp16": (np.float16, trt.float16), "fp32": (np.float32, trt.float32)}


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    layers = cfg.get("l_layers")
    if type(layers) is not int or layers < 1:
        raise ValueError("lxmert requires a positive language encoder depth")
    cfg["num_hidden_layers"] = layers
    if type(cfg.get("type_vocab_size")) is not int or cfg["type_vocab_size"] < 1:
        raise ValueError("lxmert requires the default token-type embedding row")

    if cfg.get("model_type") != "lxmert" or cfg.get("architectures") != ["LxmertModel"]:
        raise ValueError("lxmert requires a LxmertModel checkpoint")
    if cfg.get("is_decoder", False) or cfg.get("add_cross_attention", False):
        raise NotImplementedError(
            "lxmert supports the bidirectional encoder without cross attention"
        )
    if (
        cfg.get("position_embedding_type", "absolute") != "absolute"
        or cfg.get("hidden_act", "gelu") != "gelu"
    ):
        raise NotImplementedError("lxmert requires absolute positions and exact GELU")
    for field in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
    ):
        if not isinstance(cfg.get(field), int) or isinstance(cfg[field], bool) or cfg[field] < 1:
            raise ValueError(f"lxmert requires a positive integer {field}")
    if cfg["hidden_size"] % cfg["num_attention_heads"]:
        raise ValueError("lxmert hidden size must be divisible by the attention head count")
    eps = float(cfg.get("layer_norm_eps", 1e-12))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("lxmert layer norm epsilon must be positive and finite")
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
        raise ValueError("lxmert sequence profile exceeds the checkpoint position capacity")
    return dict(cfg, layer_norm_eps=eps, max_sequence_length=length)


def build_engine(weights, cfg, *, precision="fp32", verbose=False):
    """Serialize the encoder plan; ``precision`` is the graph type, the output stays float32."""
    work_np = WORK_TYPES[precision][0]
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
            network, source, weights[prefix + ".weight"], weights[prefix + ".bias"], work_np
        )

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"lxmert invalid embedding shape: {prefix}")
        return network.add_gather(
            g.add_constant(network, table.shape, table, work_np), source, 0
        ).get_output(0)

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    hidden = g.add_sum(
        network,
        embed(ids, "embeddings.word_embeddings", cfg["vocab_size"]),
        embed(positions, "embeddings.position_embeddings", cfg["max_position_embeddings"]),
    )
    token_types = weights["embeddings.token_type_embeddings.weight"]
    if token_types.shape != (cfg["type_vocab_size"], width):
        raise ValueError("lxmert token-type embedding table disagrees with metadata")
    hidden = g.add_sum(
        network, hidden, g.add_constant(network, (1, 1, width), token_types[:1], work_np)
    )
    hidden = norm(hidden, "embeddings.LayerNorm")
    indices = {int(name.split(".")[2]) for name in weights if name.startswith("encoder.layer.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("lxmert encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}"
        q, k, v = [
            split_heads(linear(hidden, f"{prefix}.attention.self.{name}"))
            for name in ("query", "key", "value")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = g.add_constant(network, (1, 1, 1, 1), np.asarray(1 / math.sqrt(head_dim)), work_np)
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
        inner = g.add_gelu(network, linear(hidden, prefix + ".intermediate.dense"), work_np)
        inner = linear(inner, prefix + ".output.dense")
        hidden = norm(g.add_sum(network, hidden, inner), prefix + ".output.LayerNorm")
    if hidden.dtype != trt.float32:
        # A 16-bit graph returns float32 features, so the runtime contract is unchanged.
        hidden = network.add_cast(hidden, trt.float32).get_output(0)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("lxmert engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("lxmert supports text_to_token_features on TensorRT")
    if request.precision not in WORK_TYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("lxmert supports unquantized fp16 or fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("lxmert supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("lxmert does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("lxmert does not support max_prefill_tokens")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("lxmert does not support image, video, or decoder build options")
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {
        name.removeprefix("lxmert."): value.float().numpy()
        for name, value in tensors.items()
        if name.startswith(("lxmert.embeddings.", "lxmert.encoder.layer."))
    }
    writer.set_header(family="lxmert", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, precision=request.precision, verbose=request.verbose),
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
