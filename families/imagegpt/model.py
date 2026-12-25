# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Causal ImageGPT backbone over quantized, row-major image pixels.

fp16 (the default) runs the linear layers and the QuickGELU in float16. The residual stream,
the RMS normalizations, the attention scores, softmax and context and the output stay float32:
the residual stream reaches about 25,000, and float16 attention scores lose so much precision
that the features change (cosine 0.72 to FP32). fp32 runs every layer in float32.

``quantization="fp8"`` (fp16 only) runs the two feed-forward linears of every layer as FP8
GEMMs; see ``quantization.py``.
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe

PRECISIONS = ("fp16", "fp32")


def resolve(root):
    root = Path(root)
    cfg = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if describe(ModelMetadata(cfg, {})) is None:
        raise ValueError("imagegpt requires causal-image-model metadata")
    if (
        cfg.get("activation_function") != "quick_gelu"
        or cfg.get("add_cross_attention", False)
        or cfg.get("reorder_and_upcast_attn", False)
        or cfg.get("scale_attn_by_inverse_layer_idx", False)
        or not cfg.get("scale_attn_weights", True)
    ):
        raise NotImplementedError("imagegpt supports scaled causal self-attention and QuickGELU")
    for key in ("n_embd", "n_head", "n_layer", "n_positions", "vocab_size"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"imagegpt requires a positive integer {key}")
    if cfg["n_embd"] % cfg["n_head"]:
        raise ValueError("imagegpt width must be divisible by its head count")
    if cfg.get("n_inner") is not None and (type(cfg["n_inner"]) is not int or cfg["n_inner"] < 1):
        raise ValueError("imagegpt inner width must be positive")
    if not math.isfinite(cfg["layer_norm_epsilon"]) or cfg["layer_norm_epsilon"] <= 0:
        raise ValueError("imagegpt RMS normalization epsilon must be positive and finite")
    size = processor["size"]
    if isinstance(size, dict):
        if size.get("height") != size.get("width"):
            raise NotImplementedError("imagegpt supports a square pixel grid")
        size = size.get("height")
    if type(size) is not int or size < 1 or size * size != cfg["n_positions"]:
        raise ValueError("imagegpt pixel grid must cover the learned position table")
    if processor.get("resample", 2) != 2 or not all(
        processor.get(key, True) for key in ("do_resize", "do_normalize", "do_color_quantize")
    ):
        raise NotImplementedError(
            "imagegpt requires normalized, bilinearly resized, color-quantized pixels"
        )
    clusters = np.asarray(processor["clusters"], dtype=np.float64)
    if clusters.shape != (cfg["vocab_size"] - 1, 3) or not np.isfinite(clusters).all():
        raise ValueError("imagegpt requires one finite RGB cluster per color vocabulary ID")
    return cfg, {
        "image_size": size,
        "hidden_size": cfg["n_embd"],
        "clusters": clusters.tolist(),
        "resample": 2,
    }


def build_engine(weights, cfg, *, precision="fp16", quant_ctx=None, verbose=False):
    if precision not in PRECISIONS:
        raise ValueError(f"imagegpt supports precision {list(PRECISIONS)}, got {precision!r}")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep per-layer tactic names so the FP8 lowering can be inspected.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width, heads, length = cfg["n_embd"], cfg["n_head"], cfg["n_positions"]
    head_dim = width // heads
    # dtype of the linear layers and the feed-forward activation.
    linear_dtype = np.float16 if precision == "fp16" else np.float32
    trt_dtypes = {np.float16: trt.float16, np.float32: trt.float32}

    # The network refers to the constant buffers until the plan is built.
    buffers = []

    def constant(values, dtype=np.float32):
        values = np.ascontiguousarray(values, dtype=dtype)
        buffers.append(values)
        return network.add_constant(values.shape, values).get_output(0)

    def scalar(value, rank):
        return constant(np.full((1,) * rank, value, np.float32))

    def element(a, b, op):
        return network.add_elementwise(a, b, op).get_output(0)

    def add(a, b):
        return element(a, b, trt.ElementWiseOperation.SUM)

    def cast(source, dtype):
        target = trt_dtypes[dtype]
        return source if source.dtype == target else network.add_cast(source, target).get_output(0)

    def linear(source, prefix):
        source = cast(source, linear_dtype)
        weight = weights[prefix + ".weight"]
        if prefix.endswith(".mlp.c_fc") and weight.shape != (
            width,
            cfg.get("n_inner") or 4 * width,
        ):
            raise ValueError("imagegpt feed-forward width disagrees with checkpoint metadata")
        if quant_ctx is not None and quant_ctx.should_quantize(prefix):
            result = quant_ctx.matmul(network, source, prefix)
        else:
            result = network.add_matrix_multiply(
                source,
                trt.MatrixOperation.NONE,
                constant(weight[None], linear_dtype),
                trt.MatrixOperation.NONE,
            ).get_output(0)
        return add(result, constant(weights[prefix + ".bias"][None, None], linear_dtype))

    def norm(source, prefix):
        squared = element(source, source, trt.ElementWiseOperation.PROD)
        mean = network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
        deviation = network.add_unary(
            add(mean, scalar(cfg["layer_norm_epsilon"], 3)), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = element(source, deviation, trt.ElementWiseOperation.DIV)
        return element(
            normalized,
            constant(weights[prefix + ".weight"][None, None]),
            trt.ElementWiseOperation.PROD,
        )

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    ids = network.add_input("input_ids", trt.int32, (1, length))
    table = weights["transformer.wte.weight"]
    positions = weights["transformer.wpe.weight"]
    if table.shape != (cfg["vocab_size"], width) or positions.shape != (length, width):
        raise ValueError("imagegpt embedding shapes disagree with checkpoint metadata")
    hidden = network.add_gather(constant(table), ids, 0).get_output(0)
    hidden = add(hidden, constant(positions[None]))
    causal = constant(np.tril(np.ones((1, 1, length, length), np.bool_)), dtype=np.bool_)
    depth = {int(k.split(".")[2]) for k in weights if k.startswith("transformer.h.")}
    if depth != set(range(cfg["n_layer"])):
        raise ValueError("imagegpt layer count disagrees with its checkpoint")
    for index in range(cfg["n_layer"]):
        prefix = f"transformer.h.{index}"
        qkv = linear(norm(hidden, prefix + ".ln_1"), prefix + ".attn.c_attn")
        projections = []
        for slot in range(3):
            sliced = network.add_slice(
                qkv, (0, 0, slot * width), (1, length, width), (1, 1, 1)
            ).get_output(0)
            projections.append(
                shuffle(cast(sliced, np.float32), (1, length, heads, head_dim), (0, 2, 1, 3))
            )
        q, k, v = projections
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = element(scores, scalar(math.sqrt(head_dim), 4), trt.ElementWiseOperation.DIV)
        scores = network.add_select(causal, scores, scalar(np.finfo(np.float32).min, 4)).get_output(
            0
        )
        probability = network.add_softmax(scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        context = shuffle(context, (1, heads, length, head_dim), (0, 2, 1, 3))
        attention = linear(shuffle(context, (1, length, width)), prefix + ".attn.c_proj")
        hidden = add(cast(attention, np.float32), hidden)
        inner = linear(norm(hidden, prefix + ".ln_2"), prefix + ".mlp.c_fc")
        scaled = element(
            inner, constant(np.full((1, 1, 1), 1.702), linear_dtype), trt.ElementWiseOperation.PROD
        )
        gate = network.add_activation(scaled, trt.ActivationType.SIGMOID).get_output(0)
        activated = element(inner, gate, trt.ElementWiseOperation.PROD)
        hidden = add(hidden, cast(linear(activated, prefix + ".mlp.c_proj"), np.float32))
    hidden = norm(hidden, "transformer.ln_f")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("imagegpt engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "image_to_token_features" or request.backend != "trt":
        raise ValueError("imagegpt supports image_to_token_features on TensorRT")
    if request.precision not in PRECISIONS or request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("imagegpt supports fp16 or fp32, unquantized or FP8")
    if request.quantization == "fp8" and request.precision != "fp16":
        raise NotImplementedError("imagegpt FP8 needs precision fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("imagegpt supports one image on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("imagegpt does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("imagegpt does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.max_sequence_length,
            request.image_height,
            request.image_width,
            request.mtp_seq_len,
            request.video_num_frames,
        )
    ):
        raise NotImplementedError(
            "imagegpt image features use the checkpoint pixel-grid resolution"
        )
    cfg, runtime = resolve(request.model_dir)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import quant_context

        quant_ctx = quant_context(cfg, weights, "fp8", precision=request.precision)
    writer.set_header(family="imagegpt", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights, cfg, precision=request.precision, quant_ctx=quant_ctx, verbose=request.verbose
        ),
    )
    writer.add_json("runtime.json", runtime)
