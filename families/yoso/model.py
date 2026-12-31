# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YOSO masked language model with deterministic expectation attention."""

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
    if cfg.get("model_type") != "yoso" or cfg.get("architectures") != ["YosoForMaskedLM"]:
        raise ValueError("yoso requires a YosoForMaskedLM checkpoint")
    if cfg.get("is_decoder", False) or cfg.get("add_cross_attention", False):
        raise NotImplementedError("yoso supports the bidirectional encoder without cross attention")
    if (
        cfg.get("position_embedding_type", "absolute") != "absolute"
        or cfg.get("hidden_act", "gelu") != "gelu"
    ):
        raise NotImplementedError("yoso requires absolute positions and exact GELU")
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
            raise ValueError(f"yoso requires a positive integer {field}")
    if cfg["hidden_size"] % cfg["num_attention_heads"]:
        raise ValueError("yoso hidden size must be divisible by the attention head count")
    eps = float(cfg.get("layer_norm_eps", 1e-12))
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("yoso layer norm epsilon must be positive and finite")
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
        raise ValueError("yoso sequence profile exceeds the checkpoint position capacity")
    if not cfg.get("use_expectation", False) or cfg.get("conv_window") is not None:
        raise NotImplementedError(
            "yoso supports deterministic expectation attention without convolution"
        )
    if type(cfg.get("hash_code_len")) is not int or cfg["hash_code_len"] < 1:
        raise ValueError("yoso hash length must be a positive integer")
    tokenizer = json.loads((Path(root) / "tokenizer.json").read_text())
    vocabulary = tokenizer["model"]["vocab"]
    if (
        not isinstance(vocabulary, dict)
        or len(vocabulary) != cfg["vocab_size"]
        or any(type(v) is not int for v in vocabulary.values())
        or sorted(vocabulary.values()) != list(range(cfg["vocab_size"]))
    ):
        raise ValueError("yoso vocabulary must map one token to each vocabulary ID")
    special = json.loads((Path(root) / "special_tokens_map.json").read_text())["mask_token"]
    mask = special["content"] if isinstance(special, dict) else special
    if mask not in vocabulary:
        raise ValueError("yoso mask token is absent from its vocabulary")
    metadata = json.loads((Path(root) / "tokenizer_config.json").read_text())
    identity = metadata.get("name_or_path")
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError("yoso tokenizer metadata must declare its vocabulary name_or_path")
    return dict(
        cfg,
        layer_norm_eps=eps,
        max_sequence_length=length,
        mask_index=vocabulary[mask],
        vocabulary_id=identity,
    )


def build_engine(weights, cfg, *, precision="fp32", verbose=False):
    """Serialize the masked-LM plan; ``precision`` is the graph type, the logits stay float32."""
    if precision not in WORK_TYPES:
        raise ValueError(f"yoso builds fp16 or fp32, not {precision}")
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

    def constant(value):
        return g.add_constant(network, (1, 1, 1, 1), np.asarray(value), work_np)

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"yoso invalid embedding shape: {prefix}")
        return network.add_gather(
            g.add_constant(network, table.shape, table, work_np), source, 0
        ).get_output(0)

    def l2(source):
        # Unit length in float32: a 16-bit sum of squares can overflow on long sequences.
        original = source.dtype
        if original != trt.float32:
            source = network.add_cast(source, trt.float32).get_output(0)
        rank = len(source.shape)
        square = network.add_elementwise(source, source, trt.ElementWiseOperation.PROD).get_output(
            0
        )
        total = network.add_reduce(
            square, trt.ReduceOperation.SUM, 1 << (rank - 1), True
        ).get_output(0)
        norm = network.add_unary(total, trt.UnaryOperation.SQRT).get_output(0)
        epsilon = g.add_constant(network, (1,) * rank, np.asarray(1e-12))
        denominator = network.add_elementwise(
            norm, epsilon, trt.ElementWiseOperation.MAX
        ).get_output(0)
        unit = network.add_elementwise(
            source, denominator, trt.ElementWiseOperation.DIV
        ).get_output(0)
        return unit if original == trt.float32 else network.add_cast(unit, original).get_output(0)

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    hidden = embed(ids, "yoso.embeddings.word_embeddings", cfg["vocab_size"])
    types = weights["yoso.embeddings.token_type_embeddings.weight"]
    if types.shape != (cfg["type_vocab_size"], width):
        raise ValueError("yoso token-type embedding shape disagrees with config")
    hidden = g.add_sum(network, hidden, g.add_constant(network, (1, 1, width), types[0], work_np))
    hidden = g.add_sum(
        network,
        hidden,
        embed(positions, "yoso.embeddings.position_embeddings", cfg["max_position_embeddings"] + 2),
    )
    hidden = norm(hidden, "yoso.embeddings.LayerNorm")
    indices = {
        int(name.split(".")[3]) for name in weights if name.startswith("yoso.encoder.layer.")
    }
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("yoso encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"yoso.encoder.layer.{layer}"
        q, k, v = [
            split_heads(linear(hidden, f"{prefix}.attention.self.{name}"))
            for name in ("query", "key", "value")
        ]
        similarity = network.add_matrix_multiply(
            l2(q), trt.MatrixOperation.NONE, l2(k), trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if precision != "fp32":
            # 16-bit rounding can push a cosine of unit vectors past +-1, where acos is NaN.
            similarity = network.add_elementwise(
                similarity, constant(1.0), trt.ElementWiseOperation.MIN
            ).get_output(0)
            similarity = network.add_elementwise(
                similarity, constant(-1.0), trt.ElementWiseOperation.MAX
            ).get_output(0)
        angle = network.add_unary(similarity, trt.UnaryOperation.ACOS).get_output(0)
        inverse_pi = constant(1 / math.pi)
        angle = network.add_elementwise(
            angle, inverse_pi, trt.ElementWiseOperation.PROD
        ).get_output(0)
        one = constant(1)
        probability = network.add_elementwise(one, angle, trt.ElementWiseOperation.SUB).get_output(
            0
        )
        exponent = constant(cfg["hash_code_len"])
        probability = network.add_elementwise(
            probability, exponent, trt.ElementWiseOperation.POW
        ).get_output(0)
        context = network.add_matrix_multiply(
            probability, trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = l2(context)
        combined = network.add_shuffle(context)
        combined.first_transpose = (0, 2, 1, 3)
        combined.reshape_dims = (0, 0, width)
        attention = linear(combined.get_output(0), prefix + ".attention.output.dense")
        hidden = norm(g.add_sum(network, hidden, attention), prefix + ".attention.output.LayerNorm")
        inner = g.add_gelu(network, linear(hidden, prefix + ".intermediate.dense"), work_np)
        inner = linear(inner, prefix + ".output.dense")
        hidden = norm(g.add_sum(network, hidden, inner), prefix + ".output.LayerNorm")
    transformed = norm(
        g.add_gelu(network, linear(hidden, "cls.predictions.transform.dense"), work_np),
        "cls.predictions.transform.LayerNorm",
    )
    logits = linear(transformed, "cls.predictions.decoder")
    if logits.dtype != trt.float32:
        # A 16-bit graph returns float32 logits, so the runtime contract is unchanged.
        logits = network.add_cast(logits, trt.float32).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("yoso engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "masked_text_to_token_scores" or request.backend != "trt":
        raise ValueError("yoso supports masked_text_to_token_scores on TensorRT")
    if request.precision not in WORK_TYPES or request.quantization not in (None, "none"):
        raise NotImplementedError("yoso supports unquantized fp16 or fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("yoso supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("yoso does not support dynamic_kv_cache")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("yoso does not support image, video, or decoder build options")
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {name: value.float().numpy() for name, value in tensors.items()}
    writer.set_header(family="yoso", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, precision=request.precision, verbose=request.verbose),
    )
    writer.add_json(
        "runtime.json",
        {
            key: cfg[key]
            for key in (
                "hidden_size",
                "vocab_size",
                "max_sequence_length",
                "mask_index",
                "vocabulary_id",
            )
        },
    )
