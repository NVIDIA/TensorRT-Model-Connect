# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""UMT5 encoder with independent relative bias tables in every layer."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "umt5" or cfg.get("architectures") != [
        "UMT5ForConditionalGeneration"
    ]:
        raise ValueError("umt5 requires UMT5ForConditionalGeneration checkpoint metadata")
    if (
        not cfg.get("is_gated_act", False)
        or cfg.get("dense_act_fn") != "gelu_new"
        or cfg.get("feed_forward_proj") != "gated-gelu"
    ):
        raise NotImplementedError("umt5 supports the gated GELU-new encoder feed-forward path")
    for key in (
        "d_model",
        "num_heads",
        "d_kv",
        "d_ff",
        "num_layers",
        "vocab_size",
        "relative_attention_num_buckets",
        "relative_attention_max_distance",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"umt5 requires a positive integer {key}")
    buckets = cfg["relative_attention_num_buckets"]
    if buckets < 4 or buckets % 4 or cfg["relative_attention_max_distance"] <= buckets // 4:
        raise ValueError(
            "umt5 requires bidirectional bucket halves and a larger logarithmic distance range"
        )
    if not math.isfinite(cfg["layer_norm_epsilon"]) or cfg["layer_norm_epsilon"] <= 0:
        raise ValueError("umt5 RMS epsilon must be positive and finite")
    maximum = 64 if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= 512:
        raise ValueError("umt5 encoder sequence profile must be between 1 and 512")
    return dict(cfg, max_sequence_length=maximum, hidden_size=cfg["d_model"])


def relative_buckets(relative, num_buckets, max_distance):
    relative = np.asarray(relative, dtype=np.int64)
    half = num_buckets // 2
    exact = half // 2
    distance = np.abs(relative)
    logarithmic = np.log(np.maximum(distance, exact).astype(np.float32) / exact)
    logarithmic = logarithmic / np.float32(math.log(max_distance / exact)) * (half - exact)
    large = np.minimum(exact + logarithmic.astype(np.int64), half - 1)
    selected = np.where(distance < exact, distance, large)
    return np.asarray((relative > 0) * half + selected, dtype=np.int32)


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    width, heads, head_dim, maximum = (
        cfg[k] for k in ("d_model", "num_heads", "d_kv", "max_sequence_length")
    )

    def constant(values):
        values = np.ascontiguousarray(values, dtype=np.float32)
        return network.add_constant(values.shape, values).get_output(0)

    def scalar(value, rank):
        return constant(np.full((1,) * rank, value, dtype=np.float32))

    def operation(a, b, op):
        return network.add_elementwise(a, b, op).get_output(0)

    def add(a, b):
        return operation(a, b, trt.ElementWiseOperation.SUM)

    def multiply(a, b):
        return operation(a, b, trt.ElementWiseOperation.PROD)

    def linear(source, prefix):
        weight = weights[prefix + ".weight"]
        shape = (1,) * (len(source.shape) - 2) + weight.shape
        return network.add_matrix_multiply(
            source,
            trt.MatrixOperation.NONE,
            constant(weight.reshape(shape)),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)

    def rms(source, prefix):
        squared = multiply(source, source)
        mean = network.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 2, True).get_output(0)
        magnitude = network.add_unary(
            add(mean, scalar(cfg["layer_norm_epsilon"], 3)), trt.UnaryOperation.SQRT
        ).get_output(0)
        inverse = network.add_unary(magnitude, trt.UnaryOperation.RECIP).get_output(0)
        return multiply(
            multiply(source, inverse), constant(weights[prefix + ".weight"][None, None])
        )

    def split_heads(source):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, heads, head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, min(32, maximum)), (1, maximum))
    profile.set_shape("position_ids", (1,), (min(32, maximum),), (maximum,))
    settings.add_optimization_profile(profile)
    table = weights["shared.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("umt5 shared embedding table disagrees with metadata")
    hidden = network.add_gather(constant(table), ids, 0).get_output(0)
    sequence = np.arange(maximum)
    buckets = relative_buckets(
        sequence[None] - sequence[:, None],
        cfg["relative_attention_num_buckets"],
        cfg["relative_attention_max_distance"],
    )
    depth = {int(k.split(".")[2]) for k in weights if k.startswith("encoder.block.")}
    if depth != set(range(cfg["num_layers"])):
        raise ValueError("umt5 encoder depth disagrees with checkpoint")
    for index in range(cfg["num_layers"]):
        prefix = f"encoder.block.{index}"
        source = rms(hidden, prefix + ".layer.0.layer_norm")
        attention = prefix + ".layer.0.SelfAttention"
        q, k, v = [split_heads(linear(source, attention + "." + name)) for name in ("q", "k", "v")]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        # UMT5 has no sqrt(head_dim) factor and learns a distinct bias per layer.
        bias = weights[attention + ".relative_attention_bias.weight"]
        if bias.shape != (cfg["relative_attention_num_buckets"], heads):
            raise ValueError("umt5 relative bias shape disagrees with metadata")
        bias = constant(bias[buckets].transpose(2, 0, 1)[None])
        bias = network.add_gather(bias, positions, 2).get_output(0)
        bias = network.add_gather(bias, positions, 3).get_output(0)
        probability = network.add_softmax(add(scores, bias))
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, heads * head_dim)
        hidden = add(hidden, linear(merged.get_output(0), attention + ".o"))
        source = rms(hidden, prefix + ".layer.1.layer_norm")
        feed_forward = prefix + ".layer.1.DenseReluDense"
        inner = linear(source, feed_forward + ".wi_0")
        cubic = multiply(multiply(inner, inner), inner)
        argument = multiply(
            add(inner, multiply(cubic, scalar(0.044715, 3))), scalar(math.sqrt(2 / math.pi), 3)
        )
        activated = multiply(
            multiply(inner, scalar(0.5, 3)),
            add(
                scalar(1, 3),
                network.add_activation(argument, trt.ActivationType.TANH).get_output(0),
            ),
        )
        gated = multiply(activated, linear(source, feed_forward + ".wi_1"))
        hidden = add(hidden, linear(gated, feed_forward + ".wo"))
    hidden = rms(hidden, "encoder.final_layer_norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("umt5 encoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("umt5 supports text_to_token_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("umt5 supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("umt5 supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("umt5 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("umt5 does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.mtp_seq_len,
            request.video_num_frames,
        )
    ):
        raise NotImplementedError(
            "umt5 encoder features do not support image, video, or decoder-cache options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors.numpy import load_file

    weights = load_file(str(Path(request.model_dir) / "model.safetensors"))
    writer.set_header(family="umt5", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json(
        "runtime.json", {k: cfg[k] for k in ("hidden_size", "vocab_size", "max_sequence_length")}
    )
