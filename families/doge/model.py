# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Original Doge checkpoint: grouped KV, learned attention bias and residual scales."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "doge" or cfg.get("architectures") != ["DogeForCausalLM"]:
        raise ValueError("doge requires DogeForCausalLM checkpoint metadata")
    if (
        cfg.get("hidden_act") != "silu"
        or cfg.get("is_moe", False)
        or any(cfg.get(key, False) for key in ("attention_bias", "mlp_bias"))
        or cfg.get("sliding_window") is not None
    ):
        raise NotImplementedError(
            "doge supports the dense, bias-free SwiGLU checkpoint without a sliding window"
        )
    rope = cfg.get("rope_scaling", {})
    if (
        rope.get("rope_type") != "dynamic"
        or not rope.get("factor", 0) > 0
        or not cfg.get("rope_theta", 0) > 0
        or not cfg.get("rms_norm_eps", 0) > 0
    ):
        raise ValueError("doge requires its dynamic rotary metadata and positive norm epsilon")
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "max_position_embeddings",
        "keep_window_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"doge requires a positive integer {key}")
    if (
        cfg["hidden_size"] % cfg["num_attention_heads"]
        or cfg["num_attention_heads"] % cfg["num_key_value_heads"]
        or (cfg["hidden_size"] // cfg["num_attention_heads"]) % 2
    ):
        raise ValueError("doge requires complete grouped KV and even rotary heads")
    limit = min(
        cfg["max_position_embeddings"],
        cfg["keep_window_size"],
        rope.get("original_max_position_embeddings", cfg["max_position_embeddings"]),
    )
    maximum = min(64, limit) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= limit:
        raise ValueError("doge sequence profile exceeds its unpruned, original-frequency context")
    return dict(cfg, max_sequence_length=maximum)


def build_engine(weights, cfg, *, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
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
        return g.add_linear(network, source, weights[prefix + ".weight"])

    def norm(source, prefix):
        square = multiply(source, source)
        variance = network.add_reduce(
            square, trt.ReduceOperation.AVG, 1 << (len(source.shape) - 1), True
        ).get_output(0)
        denominator = g.add_sum(
            network, variance, g.add_constant(network, (1, 1, 1), np.asarray(cfg["rms_norm_eps"]))
        )
        inverse = network.add_unary(denominator, trt.UnaryOperation.SQRT).get_output(0)
        inverse = network.add_elementwise(
            g.add_constant(network, (1, 1, 1), [1.0]), inverse, trt.ElementWiseOperation.DIV
        ).get_output(0)
        normalized = multiply(source, inverse)
        return multiply(
            normalized, g.add_constant(network, (1, 1, width), weights[prefix + ".weight"])
        )

    def split(source, count):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, count, head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    causal = np.where(
        np.arange(maximum)[None, :] > np.arange(maximum)[:, None], np.finfo(np.float32).min, 0
    ).astype(np.float32)
    mask = network.add_gather(
        g.add_constant(network, causal.shape, causal), positions, 0
    ).get_output(0)
    mask = network.add_gather(mask, positions, 1).get_output(0)
    shape = network.add_cast(network.add_shape(mask).get_output(0), trt.int32).get_output(0)
    dimensions = network.add_concatenation([g.add_constant(network, (2,), [1, 1], np.int32), shape])
    dimensions.axis = 0
    shaped = network.add_shuffle(mask)
    shaped.set_input(1, dimensions.get_output(0))
    mask = shaped.get_output(0)
    # Dynamic NTK uses these original frequencies throughout the supported
    # profile; frequency extension and top-k mask pruning are outside it.
    inverse = np.float32(1) / np.power(
        np.float32(cfg["rope_theta"]),
        np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim),
    )
    angles = np.arange(maximum, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate([angles, angles], axis=-1)
    rotary = []
    for table in (np.cos(angles), np.sin(angles)):
        rows = network.add_gather(
            g.add_constant(network, table.shape, table), positions, 0
        ).get_output(0)
        shuffled = network.add_shuffle(rows)
        shuffled.reshape_dims = (1, 1, -1, head_dim)
        rotary.append(shuffled.get_output(0))
    order = np.concatenate([np.arange(head_dim // 2, head_dim), np.arange(head_dim // 2)]).astype(
        np.int32
    )
    signs = np.concatenate([-np.ones(head_dim // 2), np.ones(head_dim // 2)])
    rotation = g.add_constant(network, (head_dim,), order, np.int32)
    signs = g.add_constant(network, (1, 1, 1, head_dim), signs)
    repeated_heads = np.repeat(np.arange(kv_heads, dtype=np.int32), heads // kv_heads)
    repeated_heads = g.add_constant(network, (heads,), repeated_heads, np.int32)

    def rotate(source):
        half = multiply(network.add_gather(source, rotation, 3).get_output(0), signs)
        return g.add_sum(network, multiply(source, rotary[0]), multiply(half, rotary[1]))

    table = weights["model.embed_tokens.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("doge token embeddings disagree with metadata")
    hidden = network.add_gather(g.add_constant(network, table.shape, table), ids, 0).get_output(0)
    indices = {int(k.split(".")[2]) for k in weights if k.startswith("model.layers.")}
    if indices != set(range(cfg["num_hidden_layers"])) or any(
        ".q_norm." in k or ".k_norm." in k for k in weights
    ):
        raise ValueError("doge requires the original checkpoint without Q/K normalization")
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
        a = weights[attention + ".A"]
        dt = weights[attention + ".dt_proj.weight"]
        if a.shape != (heads,) or dt.shape != (heads, kv_heads * head_dim):
            raise ValueError(
                "doge learned dynamic-mask heads disagree with the original checkpoint"
            )
        bias = linear(value, attention + ".dt_proj")
        softplus = network.add_activation(bias, trt.ActivationType.SOFTPLUS)
        softplus.alpha, softplus.beta = 1.0, 1.0
        bias = multiply(softplus.get_output(0), g.add_constant(network, (1, 1, heads), a))
        bias = network.add_unary(bias, trt.UnaryOperation.EXP).get_output(0)
        shuffled = network.add_shuffle(bias)
        shuffled.first_transpose = (0, 2, 1)
        shuffled.reshape_dims = (1, heads, 1, -1)
        bias = g.add_sum(network, shuffled.get_output(0), mask)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(scores, g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5)))
        probabilities = network.add_softmax(g.add_sum(network, scores, bias))
        probabilities.axes = 1 << 3
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        residual = multiply(
            hidden, g.add_constant(network, (1, 1, width), weights[prefix + ".input_residual"])
        )
        hidden = g.add_sum(network, residual, linear(merged.get_output(0), attention + ".o_proj"))
        source = norm(hidden, prefix + ".post_attention_layernorm")
        gate = linear(source, prefix + ".mlp.gate_proj")
        sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        inner = multiply(multiply(gate, sigmoid), linear(source, prefix + ".mlp.up_proj"))
        residual = multiply(
            hidden,
            g.add_constant(network, (1, 1, width), weights[prefix + ".post_attention_residual"]),
        )
        hidden = g.add_sum(network, residual, linear(inner, prefix + ".mlp.down_proj"))
    hidden = norm(hidden, "model.norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("doge engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("doge supports text_to_token_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("doge supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("doge supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("doge does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("doge does not support max_prefill_tokens")
    if request.fp32_layers or any(
        v is not None
        for v in (
            request.image_height,
            request.image_width,
            request.video_num_frames,
            request.mtp_seq_len,
        )
    ):
        raise NotImplementedError("doge does not support image, video, or generation build options")
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors.torch import load_file

    weights = {
        key: value.float().numpy()
        for key, value in load_file(
            str(Path(request.model_dir) / "model.safetensors"), device="cpu"
        ).items()
    }
    writer.set_header(family="doge", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
