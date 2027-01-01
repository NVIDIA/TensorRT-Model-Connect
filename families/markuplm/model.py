# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MarkupLM encoder with the reference default padded XPath with dynamic, unpadded token input."""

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
    if cfg.get("model_type") != "markuplm" or cfg.get("architectures") != [
        "MarkupLMForPretraining"
    ]:
        raise ValueError("markuplm requires a MarkupLMForPretraining checkpoint")
    if cfg.get("is_decoder", False) or cfg.get("add_cross_attention", False):
        raise NotImplementedError(
            "markuplm supports the bidirectional encoder without cross attention"
        )
    if (
        cfg.get("position_embedding_type", "absolute") != "absolute"
        or cfg.get("hidden_act", "gelu") != "gelu"
    ):
        raise NotImplementedError("markuplm requires absolute positions and exact GELU")
    for field in (
        "hidden_size",
        "num_attention_heads",
        "num_hidden_layers",
        "intermediate_size",
        "vocab_size",
        "max_position_embeddings",
        "type_vocab_size",
        "max_depth",
        "xpath_unit_hidden_size",
        "max_xpath_tag_unit_embeddings",
        "max_xpath_subs_unit_embeddings",
    ):
        if not isinstance(cfg.get(field), int) or isinstance(cfg[field], bool) or cfg[field] < 1:
            raise ValueError(f"markuplm requires a positive integer {field}")
    if cfg["hidden_size"] % cfg["num_attention_heads"]:
        raise ValueError("markuplm hidden size must be divisible by the attention head count")
    eps = float(cfg.get("layer_norm_eps", 1e-12))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("markuplm layer norm epsilon must be positive and finite")
    if cfg.get("pad_token_id") != 1:
        raise NotImplementedError(
            "markuplm requires the checkpoint padding and position convention"
        )
    tag_pad = cfg.get("tag_pad_id", 216)
    subs_pad = cfg.get("subs_pad_id", 1001)
    if (
        type(tag_pad) is not int
        or not 0 <= tag_pad < cfg["max_xpath_tag_unit_embeddings"]
        or type(subs_pad) is not int
        or not 0 <= subs_pad < cfg["max_xpath_subs_unit_embeddings"]
    ):
        raise ValueError("markuplm default XPath padding IDs exceed their embedding tables")
    position_capacity = cfg["max_position_embeddings"] - 2
    length = min(64, position_capacity) if max_sequence_length is None else max_sequence_length
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or not 1 <= length <= position_capacity
    ):
        raise ValueError("markuplm sequence profile exceeds the checkpoint position capacity")
    return dict(
        cfg,
        layer_norm_eps=eps,
        max_sequence_length=length,
        tag_pad_id=tag_pad,
        subs_pad_id=subs_pad,
    )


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
            raise ValueError(f"markuplm invalid embedding shape: {prefix}")
        return network.add_gather(
            g.add_constant(network, table.shape, table, work_np), source, 0
        ).get_output(0)

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    hidden = embed(ids, "embeddings.word_embeddings", cfg["vocab_size"])
    types = weights["embeddings.token_type_embeddings.weight"]
    if types.shape != (cfg["type_vocab_size"], width):
        raise ValueError("markuplm token-type embedding shape disagrees with config")
    hidden = g.add_sum(
        network,
        hidden,
        embed(positions, "embeddings.position_embeddings", cfg["max_position_embeddings"]),
    )
    hidden = g.add_sum(network, hidden, g.add_constant(network, (1, 1, width), types[0], work_np))
    prefix = "embeddings.xpath_embeddings"
    tags = np.concatenate(
        [
            weights[f"{prefix}.xpath_tag_sub_embeddings.{i}.weight"][cfg["tag_pad_id"]]
            for i in range(cfg["max_depth"])
        ]
    )
    subs = np.concatenate(
        [
            weights[f"{prefix}.xpath_subs_sub_embeddings.{i}.weight"][cfg["subs_pad_id"]]
            for i in range(cfg["max_depth"])
        ]
    )
    dimension = cfg["max_depth"] * cfg["xpath_unit_hidden_size"]
    if tags.shape != (dimension,) or subs.shape != (dimension,):
        raise ValueError("markuplm XPath embedding width disagrees with metadata")
    xpath = g.add_sum(
        network,
        g.add_constant(network, (1, 1, dimension), tags, work_np),
        g.add_constant(network, (1, 1, dimension), subs, work_np),
    )
    xpath = linear(xpath, prefix + ".xpath_unitseq2_inner")
    xpath = network.add_activation(xpath, trt.ActivationType.RELU).get_output(0)
    xpath = linear(xpath, prefix + ".inner2emb")
    hidden = g.add_sum(network, hidden, xpath)
    hidden = norm(hidden, "embeddings.LayerNorm")
    indices = {int(name.split(".")[2]) for name in weights if name.startswith("encoder.layer.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("markuplm encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"encoder.layer.{layer}"
        q, k, v = [
            split_heads(linear(hidden, f"{prefix}.attention.self.{name}"))
            for name in ("query", "key", "value")
        ]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scale = g.add_constant(network, (1, 1, 1, 1), np.asarray(math.sqrt(head_dim)), work_np)
        scores = network.add_elementwise(scores, scale, trt.ElementWiseOperation.DIV).get_output(0)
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
        raise RuntimeError("markuplm engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("markuplm supports text_to_token_features on TensorRT")
    if request.precision not in WORK_TYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("markuplm supports unquantized fp16 or fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("markuplm supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("markuplm does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("markuplm does not support max_prefill_tokens")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "markuplm does not support image, video, or decoder build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {
        name.removeprefix("markuplm."): value.float().numpy()
        for name, value in tensors.items()
        if name.startswith("markuplm.")
    }
    if not weights:
        raise ValueError("markuplm checkpoint has no encoder weights")
    writer.set_header(family="markuplm", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, precision=request.precision, verbose=request.verbose),
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
