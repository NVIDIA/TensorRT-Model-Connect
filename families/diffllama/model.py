# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differential causal attention, paired value heads and group RMS normalization."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from .quantization import make_quant_context


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "diffllama" or cfg.get("architectures") != ["DiffLlamaForCausalLM"]:
        raise ValueError("diffllama requires DiffLlamaForCausalLM checkpoint metadata")
    if (
        cfg.get("hidden_act") != "silu"
        or any(cfg.get(key, False) for key in ("attention_bias", "mlp_bias"))
        or cfg.get("pretraining_tp", 1) != 1
    ):
        raise NotImplementedError(
            "diffllama supports bias-free SwiGLU without pretraining tensor partitioning"
        )
    rope = cfg.get("rope_scaling", {})
    if (
        rope.get("rope_type") != "llama3"
        or not rope.get("factor", 0) > 0
        or not rope.get("high_freq_factor", 0) > rope.get("low_freq_factor", 0) > 0
        or type(rope.get("original_max_position_embeddings")) is not int
        or rope["original_max_position_embeddings"] < 1
        or not cfg.get("rope_theta", 0) > 0
        or not cfg.get("rms_norm_eps", 0) > 0
    ):
        raise ValueError(
            "diffllama requires ordered Llama-3 rotary metadata and positive norm epsilon"
        )
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "max_position_embeddings",
        "head_dim",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"diffllama requires a positive integer {key}")
    if (
        cfg["hidden_size"] % cfg["num_attention_heads"]
        or cfg["num_attention_heads"] % cfg["num_key_value_heads"]
        or cfg["num_attention_heads"] % 2
        or cfg["head_dim"] % 2
        or cfg["head_dim"] * cfg["num_attention_heads"] != cfg["hidden_size"]
    ):
        raise ValueError("diffllama requires complete grouped KV and even rotary heads")
    limit = cfg["max_position_embeddings"]
    maximum = min(64, limit) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= limit:
        raise ValueError("diffllama sequence profile exceeds its position limit")
    return dict(cfg, max_sequence_length=maximum)


# Work types of the engine; norms keep float32 statistics, the output is float32.
DTYPES = {"fp32": (np.float32, trt.float32), "fp16": (np.float16, trt.float16)}


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None and quant.has_fp8_weights:
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    work, work_trt = DTYPES[precision]

    def constant(shape, values, dtype=None):
        return g.add_constant(network, shape, values, work if dtype is None else dtype)

    def cast(source, dtype):
        if source.dtype == dtype:
            return source
        return network.add_cast(source, dtype).get_output(0)

    maximum, width, heads, kv_heads = (
        cfg["max_sequence_length"],
        cfg["hidden_size"],
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
    )
    head_dim = width // heads
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, min(32, maximum)), (1, maximum))
    profile.set_shape("position_ids", (1,), (min(32, maximum),), (maximum,))
    settings.add_optimization_profile(profile)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def linear(source, prefix):
        weight = weights[prefix + ".weight"]
        if quant is not None and quant.should_quantize(prefix):
            return quant.matmul(network, source, prefix, weight)
        return g.add_linear(network, source, weight, dtype=work)

    def norm(source, prefix=None):
        # float32 statistics for every work type, as in the reference
        ones = (1,) * len(source.shape)
        source = cast(source, trt.float32)
        square = multiply(source, source)
        variance = network.add_reduce(
            square, trt.ReduceOperation.AVG, 1 << (len(source.shape) - 1), True
        ).get_output(0)
        denominator = g.add_sum(
            network, variance, g.add_constant(network, ones, np.asarray(cfg["rms_norm_eps"]))
        )
        inverse = network.add_unary(denominator, trt.UnaryOperation.SQRT).get_output(0)
        inverse = network.add_elementwise(
            g.add_constant(network, ones, [1.0]), inverse, trt.ElementWiseOperation.DIV
        ).get_output(0)
        normalized = cast(multiply(source, inverse), work_trt)
        if prefix is None:
            return normalized
        return multiply(normalized, constant((1, 1, width), weights[prefix + ".weight"]))

    def split(source, count):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, count, head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    causal = np.where(
        np.arange(maximum)[None, :] > np.arange(maximum)[:, None], np.finfo(work).min, 0
    ).astype(work)
    mask = network.add_gather(constant(causal.shape, causal), positions, 0).get_output(0)
    mask = network.add_gather(mask, positions, 1).get_output(0)
    shape = network.add_cast(network.add_shape(mask).get_output(0), trt.int32).get_output(0)
    dimensions = network.add_concatenation([g.add_constant(network, (2,), [1, 1], np.int32), shape])
    dimensions.axis = 0
    shaped = network.add_shuffle(mask)
    shaped.set_input(1, dimensions.get_output(0))
    mask = shaped.get_output(0)
    inverse = np.float32(1) / np.power(
        np.float32(cfg["rope_theta"]),
        np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim),
    )
    rope = cfg["rope_scaling"]
    wavelength = np.float32(2 * math.pi) / inverse
    low = rope["original_max_position_embeddings"] / rope["low_freq_factor"]
    high = rope["original_max_position_embeddings"] / rope["high_freq_factor"]
    inverse = np.where(wavelength > low, inverse / np.float32(rope["factor"]), inverse)
    smooth = (
        np.float32(rope["original_max_position_embeddings"]) / wavelength
        - np.float32(rope["low_freq_factor"])
    ) / np.float32(rope["high_freq_factor"] - rope["low_freq_factor"])
    smoothed = (np.float32(1) - smooth) * inverse / np.float32(rope["factor"]) + smooth * inverse
    inverse = np.where((wavelength >= high) & (wavelength <= low), smoothed, inverse)
    angles = np.arange(maximum, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate([angles, angles], axis=-1)
    rotary = []
    for table in (np.cos(angles), np.sin(angles)):
        rows = network.add_gather(constant(table.shape, table), positions, 0).get_output(0)
        shuffled = network.add_shuffle(rows)
        shuffled.reshape_dims = (1, 1, -1, head_dim)
        rotary.append(shuffled.get_output(0))
    order = np.concatenate([np.arange(head_dim // 2, head_dim), np.arange(head_dim // 2)]).astype(
        np.int32
    )
    signs = np.concatenate([-np.ones(head_dim // 2), np.ones(head_dim // 2)])
    rotation = g.add_constant(network, (head_dim,), order, np.int32)
    signs = constant((1, 1, 1, head_dim), signs)
    repeated_heads = np.repeat(np.arange(kv_heads, dtype=np.int32), heads // kv_heads)
    repeated_heads = g.add_constant(network, (heads,), repeated_heads, np.int32)
    first = g.add_constant(network, (heads // 2,), np.arange(heads // 2), np.int32)
    second = g.add_constant(network, (heads // 2,), np.arange(heads // 2, heads), np.int32)
    duplicate = g.add_constant(network, (heads,), np.tile(np.arange(heads // 2), 2), np.int32)

    def rotate(source):
        half = multiply(network.add_gather(source, rotation, 3).get_output(0), signs)
        return g.add_sum(network, multiply(source, rotary[0]), multiply(half, rotary[1]))

    table = weights["model.embed_tokens.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("diffllama token embeddings disagree with metadata")
    hidden = network.add_gather(constant(table.shape, table), ids, 0).get_output(0)
    indices = {int(k.split(".")[2]) for k in weights if k.startswith("model.layers.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("diffllama layer depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{index}"
        attention = prefix + ".self_attn"
        source = norm(hidden, prefix + ".input_layernorm")
        q = rotate(split(linear(source, attention + ".q_proj"), heads))
        k = rotate(split(linear(source, attention + ".k_proj"), kv_heads))
        value = linear(source, attention + ".v_proj")
        v = split(value, kv_heads)
        k = network.add_gather(k, repeated_heads, 1).get_output(0)
        v = network.add_gather(v, repeated_heads, 1).get_output(0)
        paired = network.add_concatenation(
            [
                network.add_gather(v, first, 1).get_output(0),
                network.add_gather(v, second, 1).get_output(0),
            ]
        )
        paired.axis = 3
        v = network.add_gather(paired.get_output(0), duplicate, 1).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = network.add_elementwise(
            scores,
            constant((1, 1, 1, 1), np.asarray(math.sqrt(head_dim))),
            trt.ElementWiseOperation.DIV,
        ).get_output(0)
        probabilities = network.add_softmax(g.add_sum(network, scores, mask))
        probabilities.axes = 1 << 3
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        lambda_init = 0.8 - 0.6 * math.exp(-0.3 * index)
        lambdas = [weights[attention + ".lambda_" + name] for name in ("q1", "k1", "q2", "k2")]
        if any(value.shape != (head_dim,) for value in lambdas):
            raise ValueError("diffllama differential lambda vectors disagree with head width")
        lambda_1 = np.exp(np.sum(lambdas[0] * lambdas[1], dtype=np.float32))
        lambda_2 = np.exp(np.sum(lambdas[2] * lambdas[3], dtype=np.float32))
        coefficient = np.float32(lambda_1 - lambda_2 + lambda_init)
        left = network.add_gather(context, first, 1).get_output(0)
        right = network.add_gather(context, second, 1).get_output(0)
        right = multiply(right, constant((1, 1, 1, 1), coefficient))
        context = network.add_elementwise(left, right, trt.ElementWiseOperation.SUB).get_output(0)
        context = multiply(norm(context), constant((1, 1, 1, 1), np.asarray(1 - lambda_init)))
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        hidden = g.add_sum(network, hidden, linear(merged.get_output(0), attention + ".o_proj"))
        source = norm(hidden, prefix + ".post_attention_layernorm")
        gate = linear(source, prefix + ".mlp.gate_proj")
        sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        inner = multiply(multiply(gate, sigmoid), linear(source, prefix + ".mlp.up_proj"))
        hidden = g.add_sum(network, hidden, linear(inner, prefix + ".mlp.down_proj"))
    hidden = cast(norm(hidden, "model.norm"), trt.float32)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("diffllama engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("diffllama supports text_to_token_features on TensorRT")
    if request.precision not in DTYPES or request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("diffllama supports fp16 or fp32, unquantized or fp8")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("diffllama supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("diffllama does not support dynamic_kv_cache")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
        )
    ):
        raise NotImplementedError(
            "diffllama does not support image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors.torch import load_file

    weights = {
        key: value.float().numpy()
        for key, value in load_file(
            str(Path(request.model_dir) / "model.safetensors"), device="cpu"
        ).items()
    }
    # fp8: the projections are quantized from the original checkpoint while the graph is built
    quant = make_quant_context(weights, cfg, "fp8") if request.quantization == "fp8" else None
    writer.set_header(family="diffllama", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights, cfg, verbose=request.verbose, precision=request.precision, quant=quant
        ),
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
