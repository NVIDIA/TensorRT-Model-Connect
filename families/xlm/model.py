# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""XLM English masked language model with dynamic, unpadded token input."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "xlm" or cfg.get("architectures") != ["XLMWithLMHeadModel"]:
        raise ValueError("xlm requires XLMWithLMHeadModel metadata")
    if cfg.get("causal", False) or not cfg.get("is_encoder", True) or cfg.get("asm", False):
        raise NotImplementedError("xlm supports the noncausal encoder with a dense vocabulary head")
    if (
        cfg.get("n_langs", 1) != 1
        or cfg.get("sinusoidal_embeddings", False)
        or not cfg.get("gelu_activation", True)
    ):
        raise NotImplementedError("xlm supports one language, learned positions, and exact GELU")
    for field in ("emb_dim", "n_heads", "n_layers", "vocab_size", "max_position_embeddings"):
        if type(cfg.get(field)) is not int or cfg[field] < 1:
            raise ValueError(f"xlm requires positive integer {field}")
    if cfg["emb_dim"] % cfg["n_heads"]:
        raise ValueError("xlm width must be divisible by its head count")
    eps = cfg.get("layer_norm_eps", 1e-12)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("xlm layer norm epsilon must be positive and finite")
    # The pretrained XLM dictionary uses mask_index. mask_token_id is also
    # used by the generation helper and can disagree (0 versus 5 here).
    mask = cfg.get("mask_index")
    if type(mask) is not int or not 0 <= mask < cfg["vocab_size"]:
        raise ValueError("xlm requires a valid checkpoint mask_index")
    maximum = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("xlm sequence profile exceeds its learned positions")
    vocabulary = json.loads((Path(root) / "vocab.json").read_text())
    if (
        not isinstance(vocabulary, dict)
        or len(vocabulary) != cfg["vocab_size"]
        or any(type(v) is not int for v in vocabulary.values())
        or sorted(vocabulary.values()) != list(range(cfg["vocab_size"]))
    ):
        raise ValueError("xlm vocabulary must map one token to each model vocabulary ID")
    identity_fields = (cfg["emb_dim"], cfg["n_heads"], cfg["n_layers"], cfg["vocab_size"])
    if identity_fields != (2048, 16, 12, 30145):
        raise NotImplementedError("xlm supports the English 2048 checkpoint vocabulary")
    reserved = {"<s>": 0, "</s>": 1, "<pad>": 2, "<unk>": 3, "<special0>": 4, "<special1>": 5}
    if any(vocabulary.get(token) != token_id for token, token_id in reserved.items()):
        raise ValueError("xlm vocabulary reserved IDs disagree with the English checkpoint")
    return dict(
        cfg,
        hidden_size=cfg["emb_dim"],
        num_attention_heads=cfg["n_heads"],
        num_hidden_layers=cfg["n_layers"],
        layer_norm_eps=eps,
        max_sequence_length=maximum,
        vocabulary_id="FacebookAI/xlm-mlm-en-2048",
    )


# Network dtype per precision. In fp16 the embeddings, residual stream, attention and GEMMs
# are float16; every layer norm takes its statistics in float32, and the logits leave the
# engine as float32 in both precisions, so the runtime is the same.
PRECISIONS = {"fp16": np.float16, "fp32": np.float32}
QUANTIZATIONS = ("none", "fp8")


def build_engine(weights, cfg, *, precision="fp16", projections=None, verbose=False):
    """Serialized engine; ``projections`` is an optional FP8 calibration or quantization hook."""
    if precision not in PRECISIONS:
        raise ValueError(f"xlm builds {tuple(PRECISIONS)}, got {precision!r}")
    dtype = PRECISIONS[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if getattr(projections, "quantized", False):
        # Keep layer names and kernels visible to the engine inspector.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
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
        weight, bias = weights[prefix + ".weight"], weights[prefix + ".bias"]
        matmul = None
        if projections is not None:
            matmul = projections.matmul(network, source, prefix, weight)
        return g.add_linear(network, source, weight, bias, dtype, matmul=matmul)

    def embed(source, prefix, rows):
        table = weights[prefix + ".weight"]
        if table.shape != (rows, width):
            raise ValueError(f"xlm invalid embedding shape: {prefix}")
        return network.add_gather(
            g.add_constant(network, table.shape, table, dtype), source, 0
        ).get_output(0)

    def split_heads(source):
        shuffle = network.add_shuffle(source)
        shuffle.reshape_dims = (0, 0, heads, head_dim)
        shuffle.second_transpose = (0, 2, 1, 3)
        return shuffle.get_output(0)

    hidden = g.add_sum(
        network,
        embed(ids, "transformer.embeddings", cfg["vocab_size"]),
        embed(positions, "transformer.position_embeddings", cfg["max_position_embeddings"]),
    )
    hidden = norm(hidden, "transformer.layer_norm_emb")
    indices = {
        int(name.split(".")[2]) for name in weights if name.startswith("transformer.attentions.")
    }
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("xlm encoder depth disagrees with checkpoint")
    for layer in range(cfg["num_hidden_layers"]):
        q, k, v = [
            split_heads(linear(hidden, f"transformer.attentions.{layer}.{name}_lin"))
            for name in ("q", "k", "v")
        ]
        scale = g.add_constant(network, (1, 1, 1, 1), np.asarray(1 / math.sqrt(head_dim)), dtype)
        q = network.add_elementwise(q, scale, trt.ElementWiseOperation.PROD).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        combined = network.add_shuffle(context)
        combined.first_transpose = (0, 2, 1, 3)
        combined.reshape_dims = (0, 0, width)
        attention = linear(combined.get_output(0), f"transformer.attentions.{layer}.out_lin")
        hidden = norm(g.add_sum(network, hidden, attention), f"transformer.layer_norm1.{layer}")
        inner = g.add_gelu(network, linear(hidden, f"transformer.ffns.{layer}.lin1"), dtype)
        inner = linear(inner, f"transformer.ffns.{layer}.lin2")
        hidden = norm(g.add_sum(network, hidden, inner), f"transformer.layer_norm2.{layer}")
    logits = linear(hidden, "pred_layer.proj")
    if logits.dtype != trt.float32:
        logits = network.add_cast(logits, trt.float32).get_output(0)
    logits.name = "logits"
    network.mark_output(logits)
    for output in getattr(projections, "outputs", {}).values():
        network.mark_output(output)
    try:
        plan = builder.build_serialized_network(network, settings)
    finally:
        g.release_constants()
        if projections is not None:
            projections.release()
    if plan is None:
        raise RuntimeError("xlm engine build failed")
    return bytes(plan)


def fp8_projections(directory, cfg, weights, *, verbose=False):
    """Calibrate the projection inputs with the fp16 engine, then return the FP8 hook."""
    from . import quantization

    observer = quantization.Observer()
    plan = build_engine(weights, cfg, precision="fp16", projections=observer, verbose=verbose)
    scales = quantization.activation_scales(
        plan,
        list(observer.outputs),
        quantization.tokenized_calibration(
            directory, cfg["max_sequence_length"], cfg["mask_index"]
        ),
        cfg["vocab_size"],
    )
    return quantization.FP8Projections(scales)


def build(request, writer):
    if request.task != "masked_text_to_token_scores" or request.backend != "trt":
        raise ValueError("xlm supports masked_text_to_token_scores on TensorRT")
    precision = str(request.precision).lower()
    quantization = str(request.quantization or "none").lower()
    if precision not in PRECISIONS or quantization not in QUANTIZATIONS:
        raise NotImplementedError("xlm supports fp16 or fp32, unquantized or fp16 with fp8")
    if quantization == "fp8" and precision != "fp16":
        raise NotImplementedError("xlm FP8 quantization builds on fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("xlm supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("xlm does not support dynamic_kv_cache")
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("xlm does not support image, video, or decoder build options")
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {name: value.float().numpy() for name, value in tensors.items()}
    projections = None
    if quantization == "fp8":
        projections = fp8_projections(request.model_dir, cfg, weights, verbose=request.verbose)
    plan = build_engine(
        weights, cfg, precision=precision, projections=projections, verbose=request.verbose
    )
    writer.set_header(family="xlm", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", plan)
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
