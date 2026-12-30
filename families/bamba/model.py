# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bamba full stateless Mamba/attention decoder, with family-owned TensorRT recurrences."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if describe(ModelMetadata(cfg, {})) is None:
        raise ValueError("bamba requires BambaForCausalLM checkpoint metadata")
    if (
        cfg.get("hidden_act") != "silu"
        or cfg.get("attention_bias", False)
        or cfg.get("mamba_proj_bias", False)
        or not cfg.get("mamba_conv_bias", True)
    ):
        raise NotImplementedError(
            "bamba supports the checkpoint's SiLU hybrid decoder with biased causal convolution"
        )
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "max_position_embeddings",
        "mamba_d_state",
        "mamba_d_conv",
        "mamba_d_head",
        "mamba_n_heads",
        "mamba_expand",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"bamba requires a positive integer {key}")
    width, heads = cfg["hidden_size"], cfg["num_attention_heads"]
    head_dim = width // heads
    rotary_dim = cfg.get("attn_rotary_emb", head_dim // 2)
    if type(rotary_dim) is not int:
        raise ValueError("bamba rotary dimension must be an integer")
    if (
        head_dim * heads != width
        or heads % cfg["num_key_value_heads"]
        or head_dim % 4
        or rotary_dim != head_dim // 2
        or cfg.get("mamba_n_groups") != 1
        or cfg["mamba_n_heads"] * cfg["mamba_d_head"] != cfg["mamba_expand"] * width
    ):
        raise NotImplementedError(
            "bamba requires complete grouped KV heads, half-head rotary positions, and one SSM group"
        )
    if cfg.get("rope_scaling") is not None or cfg.get("rope_parameters") is not None:
        raise NotImplementedError(
            "bamba supports the checkpoint's default unscaled rotary positions"
        )
    epsilon, theta = cfg.get("rms_norm_eps"), cfg.get("rope_theta", 10000.0)
    if any(
        not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in (epsilon, theta)
    ):
        raise ValueError("bamba RMS epsilon and rotary base must be positive and finite")
    attention = cfg.get("attn_layer_indices")
    if (
        not isinstance(attention, list)
        or not attention
        or attention != sorted(set(attention))
        or any(type(i) is not int or not 0 <= i < cfg["num_hidden_layers"] for i in attention)
    ):
        raise ValueError("bamba attention indices must identify ordered decoder layers")
    limit = cfg["max_position_embeddings"]
    maximum = min(64, limit) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= limit:
        raise ValueError("bamba token profile exceeds its position capacity")
    if cfg.get("time_step_limit") not in (None, [0.0, float("inf")], (0.0, float("inf"))):
        raise NotImplementedError("bamba supports the default nonnegative SSM time steps")
    return dict(
        cfg, head_dim=head_dim, rotary_dim=rotary_dim, rope_theta=theta, max_sequence_length=maximum
    )


def build_engine(weights, cfg, *, verbose=False, quant_ctx=None):
    """The FP32 hybrid decoder; with ``quant_ctx`` its listed projections run as FP8 GEMMs."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure(settings)
    maximum, width, heads, kv_heads, head_dim, rotary_dim = (
        cfg[k]
        for k in (
            "max_sequence_length",
            "hidden_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rotary_dim",
        )
    )
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (1, -1))
    profile = builder.create_optimization_profile()
    for name in ("input_ids", "position_ids"):
        profile.set_shape(name, (1, 1), (1, min(32, maximum)), (1, maximum))
    settings.add_optimization_profile(profile)

    def constant(values, dtype=np.float32):
        values = np.asarray(values, dtype=dtype)
        return network.add_constant(
            values.shape, np.ascontiguousarray(values).reshape(values.shape)
        ).get_output(0)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def add(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)

    def shuffle(source, shape, transpose=None):
        layer = network.add_shuffle(source)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def concatenate(values, axis=0):
        layer = network.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def linear(source, prefix, *, block_size=None):
        weight = weights[prefix + ".weight"]
        if quant_ctx is not None and quant_ctx.quantized(prefix):
            if prefix + ".bias" in weights:
                raise NotImplementedError(f"bamba FP8 projection {prefix} has an unexpected bias")
            return quant_ctx.linear(network, source, weight, prefix)
        rank = len(source.shape)
        output_features, input_features = weight.shape
        blocked = (
            block_size is not None
            and input_features > block_size
            and input_features % block_size == 0
        )
        if blocked:
            groups = input_features // block_size
            source = shuffle(source, (0, 0, groups, block_size), (0, 2, 1, 3))
            table = constant(
                weight.reshape(1, output_features, groups, block_size).transpose(0, 2, 1, 3)
            )
        else:
            table = constant(weight.reshape((1,) * (rank - 2) + weight.shape))
        result = network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if blocked:
            result = network.add_reduce(result, trt.ReduceOperation.SUM, 1 << 1, False).get_output(
                0
            )
        bias = weights.get(prefix + ".bias")
        if bias is not None:
            result = add(result, constant(bias.reshape((1,) * (rank - 1) + (-1,))))
        return result

    def norm(source, prefix):
        rank = len(source.shape)
        variance = network.add_reduce(
            multiply(source, source), trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        shifted = add(variance, constant(np.full((1,) * rank, cfg["rms_norm_eps"])))
        root = network.add_unary(shifted, trt.UnaryOperation.SQRT).get_output(0)
        inverse = network.add_elementwise(
            constant(np.ones((1,) * rank)), root, trt.ElementWiseOperation.DIV
        ).get_output(0)
        gamma = weights[prefix + ".weight"]
        return multiply(
            multiply(source, inverse), constant(gamma.reshape((1,) * (rank - 1) + (-1,)))
        )

    def silu(source):
        return multiply(
            source, network.add_activation(source, trt.ActivationType.SIGMOID).get_output(0)
        )

    def part(source, start, length):
        rank = len(source.shape)
        layer = network.add_slice(
            source,
            tuple([0] * (rank - 1) + [start]),
            tuple([1] * (rank - 1) + [length]),
            (1,) * rank,
        )
        shape = network.add_cast(network.add_shape(source).get_output(0), trt.int32).get_output(0)
        prefix = network.add_slice(shape, (0,), (rank - 1,), (1,)).get_output(0)
        layer.set_input(2, concatenate([prefix, constant([length], np.int32)]))
        return layer.get_output(0)

    shape = network.add_cast(network.add_shape(ids).get_output(0), trt.int32).get_output(0)
    length = network.add_gather(shape, constant(np.asarray(1), np.int32), 0).get_output(0)
    position_rows = shuffle(positions, (-1,))
    distance = np.arange(maximum)[:, None] - np.arange(maximum)[None, :]
    mask = constant(np.where(distance < 0, np.finfo(np.float32).min, 0.0))
    mask = network.add_gather(mask, position_rows, 0).get_output(0)
    mask = network.add_gather(mask, position_rows, 1).get_output(0)
    dimensions = concatenate(
        [
            constant([1, 1], np.int32),
            network.add_cast(network.add_shape(mask).get_output(0), trt.int32).get_output(0),
        ]
    )
    mask_layer = network.add_shuffle(mask)
    mask_layer.set_input(1, dimensions)
    mask = mask_layer.get_output(0)
    inverse = np.float32(1) / np.power(
        np.float32(cfg["rope_theta"]),
        np.arange(0, rotary_dim, 2, dtype=np.float32) / np.float32(rotary_dim),
    )
    angles = np.arange(maximum, dtype=np.float32)[:, None] * inverse[None]
    angles = np.concatenate([angles, angles], axis=1)
    rotary = []
    for table in (np.cos(angles), np.sin(angles)):
        values = network.add_gather(constant(table), position_rows, 0).get_output(0)
        rotary.append(shuffle(values, (1, 1, -1, rotary_dim)))
    rotation_order = np.concatenate(
        [np.arange(rotary_dim // 2, rotary_dim), np.arange(rotary_dim // 2)]
    ).astype(np.int32)
    signs = constant(
        np.concatenate([-np.ones(rotary_dim // 2), np.ones(rotary_dim // 2)]).reshape(
            1, 1, 1, rotary_dim
        )
    )
    repeated = constant(np.repeat(np.arange(kv_heads, dtype=np.int32), heads // kv_heads), np.int32)

    def rotate(source):
        selected = part(source, 0, rotary_dim)
        half = multiply(
            network.add_gather(selected, constant(rotation_order, np.int32), 3).get_output(0), signs
        )
        rotated = add(multiply(selected, rotary[0]), multiply(half, rotary[1]))
        return concatenate([rotated, part(source, rotary_dim, head_dim - rotary_dim)], 3)

    def attention(source, prefix):
        q, k, v = [
            shuffle(linear(source, prefix + f".{name}_proj"), (0, 0, count, head_dim), (0, 2, 1, 3))
            for name, count in (("q", heads), ("k", kv_heads), ("v", kv_heads))
        ]
        q, k = rotate(q), rotate(k)
        k = network.add_gather(k, repeated, 1).get_output(0)
        v = network.add_gather(v, repeated, 1).get_output(0)
        score = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        score = add(multiply(score, constant(np.full((1, 1, 1, 1), head_dim**-0.5))), mask)
        probability = network.add_softmax(score)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        return linear(merged.get_output(0), prefix + ".o_proj")

    def mamba(source, prefix):
        ssm_heads, dim, state_size, kernel = (
            cfg[k] for k in ("mamba_n_heads", "mamba_d_head", "mamba_d_state", "mamba_d_conv")
        )
        inner = cfg["mamba_expand"] * width
        conv_channels = inner + 2 * state_size
        projection = linear(source, prefix + ".in_proj")
        if projection.shape[-1] != inner + conv_channels + ssm_heads:
            raise ValueError("bamba Mamba input projection disagrees with metadata")
        gate, conv_input, delta = (
            part(projection, 0, inner),
            part(projection, inner, conv_channels),
            part(projection, inner + conv_channels, ssm_heads),
        )
        conv_input = shuffle(conv_input, (0, 0, conv_channels), (0, 2, 1))
        conv_input = shuffle(conv_input, (0, 0, 1, -1))
        weight, bias = weights[prefix + ".conv1d.weight"], weights[prefix + ".conv1d.bias"]
        if weight.shape != (conv_channels, 1, kernel) or bias.shape != (conv_channels,):
            raise ValueError("bamba causal convolution dimensions disagree with metadata")
        convolution = network.add_convolution_nd(
            conv_input,
            conv_channels,
            (1, kernel),
            trt.Weights(np.ascontiguousarray(weight[:, :, None])),
            trt.Weights(np.ascontiguousarray(bias)),
        )
        convolution.num_groups = conv_channels
        convolution.pre_padding = (0, kernel - 1)
        convolution.post_padding = (0, 0)
        conv = shuffle(convolution.get_output(0), (1, conv_channels, -1), (0, 2, 1))
        conv = silu(conv)
        x, b, c = (
            part(conv, 0, inner),
            part(conv, inner, state_size),
            part(conv, inner + state_size, state_size),
        )
        x = shuffle(x, (0, 0, ssm_heads, dim))
        b = shuffle(b, (0, 0, 1, state_size))
        c = shuffle(c, (0, 0, 1, state_size))
        delta = add(delta, constant(weights[prefix + ".dt_bias"].reshape(1, 1, ssm_heads)))
        softplus = network.add_activation(delta, trt.ActivationType.SOFTPLUS)
        softplus.alpha = 1.0
        softplus.beta = 1.0
        delta = softplus.get_output(0)
        decay_rate = -np.exp(weights[prefix + ".A_log"].astype(np.float32))
        rate = constant(decay_rate.reshape(1, ssm_heads, 1, 1))
        skip = constant(weights[prefix + ".D"].reshape(1, ssm_heads, 1))
        # The recurrence is part of the mathematical graph. TensorRT owns its
        # execution and memory lowering; no family GPU helper kernel is used.
        loop = network.add_loop()
        loop.add_trip_limit(length, trt.TripLimit.COUNT)
        recurrent = loop.add_recurrence(
            constant(np.zeros((1, ssm_heads, dim, state_size), np.float32))
        )
        previous = recurrent.get_output(0)
        current_x = loop.add_iterator(x, 1, False).get_output(0)
        current_b = shuffle(loop.add_iterator(b, 1, False).get_output(0), (1, 1, 1, state_size))
        current_c = shuffle(loop.add_iterator(c, 1, False).get_output(0), (1, 1, 1, state_size))
        current_dt = shuffle(loop.add_iterator(delta, 1, False).get_output(0), (1, ssm_heads, 1, 1))
        scaled_x = multiply(shuffle(current_x, (1, ssm_heads, dim, 1)), current_dt)
        decay = network.add_unary(multiply(current_dt, rate), trt.UnaryOperation.EXP).get_output(0)
        next_state = add(multiply(previous, decay), multiply(scaled_x, current_b))
        recurrent.set_input(1, next_state)
        y = network.add_reduce(
            multiply(next_state, current_c), trt.ReduceOperation.SUM, 1 << 3, False
        ).get_output(0)
        y = add(y, multiply(current_x, skip))
        collected = loop.add_loop_output(y, trt.LoopOutput.CONCATENATE, 1)
        collected.set_input(1, length)
        y = shuffle(collected.get_output(0), (0, 0, inner))
        y = norm(multiply(y, silu(gate)), prefix + ".norm")
        return linear(y, prefix + ".out_proj")

    table = weights["embed_tokens.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("bamba token embedding dimensions disagree with metadata")
    hidden = network.add_gather(constant(table), ids, 0).get_output(0)
    found = {int(k.split(".")[1]) for k in weights if k.startswith("layers.")}
    if found != set(range(cfg["num_hidden_layers"])):
        raise ValueError("bamba checkpoint layer depth disagrees with metadata")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{index}"
        source = norm(hidden, prefix + ".input_layernorm")
        mixed = (
            attention(source, prefix + ".self_attn")
            if index in cfg["attn_layer_indices"]
            else mamba(source, prefix + ".mamba")
        )
        hidden = add(hidden, mixed)
        source = norm(hidden, prefix + ".pre_ff_layernorm")
        hidden = add(
            hidden,
            linear(
                multiply(
                    silu(linear(source, prefix + ".feed_forward.gate_proj")),
                    linear(source, prefix + ".feed_forward.up_proj"),
                ),
                prefix + ".feed_forward.down_proj",
                # Shorter dot products reduce FP32 error before the residual addition.
                block_size=256,
            ),
        )
    hidden = norm(hidden, "final_layernorm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("bamba engine build failed")
    return memoryview(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("bamba supports text_to_token_features on TensorRT")
    quantization = request.quantization or "none"
    if request.precision != "fp32" or quantization not in ("none", "fp8"):
        raise NotImplementedError("bamba supports fp32, unquantized or with fp8 projections")
    if request.dynamic_kv_cache:
        raise NotImplementedError("bamba does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("bamba supports one sequence on one GPU")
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
            "bamba features have no image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors import safe_open

    index = json.loads((Path(request.model_dir) / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    shard_tensors = {}
    for name, shard in index.items():
        shard_tensors.setdefault(shard, []).append(name)
    weights = {}
    for shard, names in sorted(shard_tensors.items()):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("bamba weight index has an invalid shard filename")
        with safe_open(
            str(Path(request.model_dir) / shard), framework="pt", device="cpu"
        ) as stream:
            available = set(stream.keys())
            for name in names:
                if name not in available:
                    raise ValueError(f"bamba shard {shard} is missing indexed tensor {name}")
                if name.startswith("model."):
                    weights[name.removeprefix("model.")] = stream.get_tensor(name).float().numpy()
    writer.set_header(family="bamba", task=request.task, backend=request.backend)
    quant_ctx = None
    if quantization == "fp8":
        from .quantization import decoder_quantization

        quant_ctx = decoder_quantization(cfg, weights["final_layernorm.weight"], quantization)
    writer.add_bytes(
        "model.plan", build_engine(weights, cfg, verbose=request.verbose, quant_ctx=quant_ctx)
    )
    writer.add_json(
        "runtime.json", {k: cfg[k] for k in ("hidden_size", "vocab_size", "max_sequence_length")}
    )
