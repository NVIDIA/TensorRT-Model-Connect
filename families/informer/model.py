# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Informer ProbSparse conditioned autoregressive conditional-mean forecasts."""

import math
from pathlib import Path
import numpy as np
import tensorrt as trt
from .graph import Graph


def _open_torch_checkpoint(root):
    try:
        import torch
    except ImportError as error:
        raise ImportError("informer requires torch to read its checkpoint") from error
    raw = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if (
        not isinstance(raw, dict)
        or not raw
        or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in raw.items())
    ):
        raise ValueError("informer checkpoint must contain only named tensors")
    return {k: v.detach().numpy().copy() for k, v in raw.items()}


def attention_samples(c):
    import torch

    generator = torch.Generator(device="cpu").manual_seed(0)

    def sample(length):
        count = min(c["sampling_factor"] * length * math.ceil(math.log1p(length)), length)
        return torch.randint(0, length, (count,), device=generator.device, generator=generator).numpy().astype(np.int32)

    length = c["context_length"]
    encoder = []
    for i in range(c["encoder_layers"]):
        encoder.append(sample(length))
        if c["distil"] and i + 1 < c["encoder_layers"]:
            length = (length + 1) // 2
    decoder = [
        [sample(step) for _ in range(c["decoder_layers"])]
        for step in range(1, c["prediction_length"] + 1)
    ]
    return encoder, decoder, length


def sparse(g, x, p, heads, factor, indices, causal=False, debug_name=None):
    _, length, h = x.shape
    dim = h // heads
    q, k, v = [
        g.reshape(g.linear(x, p + "." + name), (length, heads, dim), (1, 0, 2))
        for name in ("q_proj", "k_proj", "v_proj")
    ]
    q = g.mul(q, dim**-0.5)
    sampled = g.n.add_gather(k, g.constant(indices, np.int32), 1).get_output(0)
    score = g.n.add_matrix_multiply(
        q, trt.MatrixOperation.NONE, sampled, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    maximum = g.n.add_reduce(score, trt.ReduceOperation.MAX, 4, False).get_output(0)
    total = g.n.add_reduce(score, trt.ReduceOperation.SUM, 4, False).get_output(0)
    measurement = g.sub(maximum, g.div(total, length))
    count = min(factor * math.ceil(math.log1p(length)), length)
    top = g.n.add_topk(measurement, trt.TopKOperation.MAX, count, 2).get_output(1)
    offsets = g.constant((np.arange(heads) * length)[:, None], np.int32)
    flat_indices = g.n.add_elementwise(top, offsets, trt.ElementWiseOperation.SUM).get_output(0)
    reduced = g.n.add_gather(g.reshape(q, (heads * length, dim)), flat_indices, 0).get_output(0)
    score = g.n.add_matrix_multiply(
        reduced, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    if causal:
        mask = np.broadcast_to(
            np.triu(np.full((length, length), -1e30, np.float32), 1), (heads, length, length)
        ).copy()
        selected = g.n.add_gather(
            g.constant(mask.reshape(heads * length, length)), flat_indices, 0
        ).get_output(0)
        score = g.add(score, selected)
    softmax = g.n.add_softmax(score)
    softmax.axes = 4
    updated = g.n.add_matrix_multiply(
        softmax.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
    ).get_output(0)
    if causal:
        context = g.n.add_matrix_multiply(
            g.constant(np.tril(np.ones((1, length, length), np.float32))),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
    else:
        mean = g.n.add_reduce(v, trt.ReduceOperation.AVG, 2, True).get_output(0)
        context = g.add(mean, g.constant(np.zeros((heads, length, dim), np.float32)))
    head_indices = g.constant(
        np.broadcast_to(np.arange(heads, dtype=np.int32)[:, None, None], (heads, count, 1)).copy(),
        np.int32,
    )
    coordinates = g.cat([head_indices, g.reshape(top, (heads, count, 1))], 2)
    coordinates = g.reshape(coordinates, (heads * count, 2))
    result = g.n.add_scatter(
        context, coordinates, g.reshape(updated, (heads * count, dim)), trt.ScatterMode.ND
    ).get_output(0)
    if debug_name:
        g.output(result, debug_name)
    result = g.reshape(g.transpose(result, (1, 0, 2)), (1, length, h))
    return g.linear(result, p + ".out_proj")


def preprocess(g, c):
    context = c["context_length"]
    past = context + max(c["lags_sequence"])
    features = c["num_time_features"]
    values = g.n.add_input("past_values", trt.float32, (1, past))
    observed = g.n.add_input("observed_mask", trt.float32, (1, past))
    past_features = g.n.add_input("past_time_features", trt.float32, (1, past, features))
    future_features = g.n.add_input(
        "future_time_features", trt.float32, (1, c["prediction_length"], features)
    )
    category = g.n.add_input("static_category", trt.int32, (1, 1))
    recent = g.slice(values, (0, past - context), (1, context))
    mask = g.slice(observed, (0, past - context), (1, context))
    total = g.n.add_reduce(
        g.unary(g.mul(recent, mask), trt.UnaryOperation.ABS), trt.ReduceOperation.SUM, 2, True
    ).get_output(0)
    count = g.n.add_reduce(mask, trt.ReduceOperation.SUM, 2, True).get_output(0)
    count = g.n.add_elementwise(count, g.constant([[1]]), trt.ElementWiseOperation.MAX).get_output(
        0
    )
    scale = g.div(total, count)
    scale = g.n.add_elementwise(
        scale, g.constant([[1e-10]]), trt.ElementWiseOperation.MAX
    ).get_output(0)
    normalized = g.div(values, scale)
    category_embedding = g.weight("model.embedder.embedders.0.weight")
    if category_embedding.shape != (c["cardinality"][0], c["embedding_dimension"][0]):
        raise ValueError("informer category embedding does not match the configured cardinality and width")
    embedded = g.n.add_gather(g.constant(category_embedding), category, 0).get_output(0)
    logscale = g.unary(scale, trt.UnaryOperation.LOG)
    static = g.cat(
        [g.reshape(embedded, (1, c["embedding_dimension"][0])), g.constant([[0]]), logscale], 1
    )
    static = g.reshape(static, (1, 1, c["embedding_dimension"][0] + 2))
    enc_static = g.add(
        static, g.constant(np.zeros((1, context, c["embedding_dimension"][0] + 2), np.float32))
    )
    time = g.slice(past_features, (0, past - context, 0), (1, context, features))
    lag_indices = np.asarray(
        [[past - lag - context + t for lag in c["lags_sequence"]] for t in range(context)], np.int32
    )
    lags = g.n.add_gather(normalized, g.constant(lag_indices, np.int32), 1).get_output(0)
    enc = g.cat([lags, enc_static, time], 2)
    future_static = g.add(
        static,
        g.constant(
            np.zeros((1, c["prediction_length"], c["embedding_dimension"][0] + 2), np.float32)
        ),
    )
    future = g.cat([future_static, future_features], 2)
    g.output(scale, "scale")
    g.output(normalized, "normalized_history")
    g.output(future, "future_features")
    return enc


def encoder(g, c, samples, debug):
    x = preprocess(g, c)
    p = "model.encoder"
    length = c["context_length"]
    h = c["d_model"]
    x = g.linear(x, p + ".value_embedding.value_projection", False)
    x = g.norm(
        g.add(x, g.constant(g.weight(p + ".embed_positions.weight")[:length][None])),
        p + ".layernorm_embedding",
        1e-5,
    )
    for i in range(c["encoder_layers"]):
        b = f"{p}.layers.{i}"
        y = sparse(
            g, x, b + ".self_attn", c["encoder_attention_heads"], c["sampling_factor"], samples[i]
        )
        x = g.norm(g.add(x, y), b + ".self_attn_layer_norm", 1e-5)
        x = g.norm(
            g.add(x, g.linear(g.gelu(g.linear(x, b + ".fc1")), b + ".fc2")),
            b + ".final_layer_norm",
            1e-5,
        )
        if debug:
            g.output(x, f"encoder_{i}")
        if c["distil"] and i + 1 < c["encoder_layers"]:
            b = f"{p}.conv_layers.{i}"
            x = g.transpose(x, (0, 2, 1))
            length = x.shape[2]
            left = g.slice(x, (0, 0, length - 1), (1, h, 1))
            right = g.slice(x, (0, 0, 0), (1, h, 1))
            x = g.reshape(g.cat([left, x, right], 2), (1, h, length + 2, 1))
            w = g.weight(b + ".downConv.weight")
            layer = g.n.add_convolution_nd(
                x, h, (3, 1), w[..., None], g.weight(b + ".downConv.bias")
            )
            x = layer.get_output(0)
            weight = g.weight(b + ".norm.weight") / np.sqrt(
                g.weight(b + ".norm.running_var") + np.float32(1e-5)
            )
            bias = g.weight(b + ".norm.bias") - g.weight(b + ".norm.running_mean") * weight
            x = g.add(
                g.mul(x, g.constant(weight[None, :, None, None])),
                g.constant(bias[None, :, None, None]),
            )
            activation = g.n.add_activation(x, trt.ActivationType.ELU)
            activation.alpha = 1.0
            x = activation.get_output(0)
            pool = g.n.add_pooling_nd(x, trt.PoolingType.MAX, (3, 1))
            pool.stride_nd = (2, 1)
            pool.padding_nd = (1, 0)
            x = g.transpose(g.reshape(pool.get_output(0), (1, h, (length + 1) // 2)), (0, 2, 1))
            if debug:
                g.output(x, f"distil_{i}")
    g.output(x, "encoder_hidden")


def decoder(g, c, samples, step, memory_length, debug):
    h = c["d_model"]
    past = c["context_length"] + max(c["lags_sequence"])
    p = "model.decoder"
    history = g.n.add_input("history", trt.float32, (1, past + step - 1))
    features = g.n.add_input(
        "features", trt.float32, (1, step, c["embedding_dimension"][0] + 2 + c["num_time_features"])
    )
    memory = g.n.add_input("encoder_hidden", trt.float32, (1, memory_length, h))
    scale = g.n.add_input("scale", trt.float32, (1, 1))
    indices = np.asarray(
        [[past - lag + t for lag in c["lags_sequence"]] for t in range(step)], np.int32
    )
    lags = g.n.add_gather(history, g.constant(indices, np.int32), 1).get_output(0)
    x = g.linear(g.cat([lags, features], 2), p + ".value_embedding.value_projection", False)
    positions = g.weight(p + ".embed_positions.weight")[
        c["context_length"] : c["context_length"] + step
    ]
    x = g.norm(g.add(x, g.constant(positions[None])), p + ".layernorm_embedding", 1e-5)
    for i in range(c["decoder_layers"]):
        b = f"{p}.layers.{i}"
        y = sparse(
            g,
            x,
            b + ".self_attn",
            c["decoder_attention_heads"],
            c["sampling_factor"],
            samples[i],
            True,
        )
        x = g.norm(g.add(x, y), b + ".self_attn_layer_norm", 1e-5)
        a = b + ".encoder_attn"
        heads = c["decoder_attention_heads"]
        q = g.linear(x, a + ".q_proj")
        k = g.linear(memory, a + ".k_proj")
        v = g.linear(memory, a + ".v_proj")
        x = g.norm(
            g.add(x, g.linear(g.attention(q, k, v, heads, heads, h // heads), a + ".out_proj")),
            b + ".encoder_attn_layer_norm",
            1e-5,
        )
        x = g.norm(
            g.add(x, g.linear(g.gelu(g.linear(x, b + ".fc1")), b + ".fc2")),
            b + ".final_layer_norm",
            1e-5,
        )
        if debug:
            g.output(x, f"decoder_{i}")
    last = g.slice(x, (0, step - 1, 0), (1, 1, h))
    mean = g.reshape(g.linear(last, "parameter_projection.proj.1"), (1, 1))
    g.output(mean, "normalized_mean")
    g.output(g.mul(mean, scale), "forecast")
    if debug:
        g.output(g.linear(last, "parameter_projection.proj.0"), "df_logits")
        g.output(g.linear(last, "parameter_projection.proj.2"), "scale_logits")


def compile_engine(weights, c, mode, samples, step=0, memory_length=3, verbose=False, debug=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    g = Graph(network, weights)
    if mode == "encoder":
        encoder(g, c, samples, debug)
    elif mode == "decoder":
        decoder(g, c, samples, step, memory_length, debug)
    else:
        raise ValueError("informer unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"informer {mode} TensorRT build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("informer does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("informer does not support max_prefill_tokens")
    if (
        request.task != "series_and_covariates_to_point_forecast"
        or request.precision != "fp32"
        or request.backend != "trt"
    ):
        raise ValueError("informer requires FP32 series_and_covariates_to_point_forecast with backend=trt")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("informer supports one series without parallel sharding")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "informer does not support quantization, precision overrides or MTP"
        )
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("informer has no image or video profile")
    if request.max_sequence_length not in (None, 61):
        raise ValueError("informer requires 61 historical values")
    from transformers import InformerConfig

    root = Path(request.model_dir)
    c = InformerConfig.from_pretrained(root, local_files_only=True).to_dict()
    expected = dict(
        model_type="informer",
        input_size=1,
        context_length=24,
        prediction_length=24,
        d_model=32,
        encoder_layers=4,
        decoder_layers=4,
        num_time_features=2,
        num_dynamic_real_features=0,
        num_static_categorical_features=1,
        num_static_real_features=0,
        cardinality=[366],
        embedding_dimension=[2],
        scaling="mean",
        default_scale=None,
        attention_type="prob",
        sampling_factor=2,
        distil=True,
        distribution_output="student_t",
        activation_function="gelu",
        lags_sequence=[1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 23, 24, 25, 35, 36, 37],
    )
    if any(c.get(k) != v for k, v in expected.items()):
        raise ValueError("informer unsupported forecasting topology")
    weights = _open_torch_checkpoint(root)
    enc, dec, length = attention_samples(c)
    writer.set_header(family="informer", task=request.task, backend=request.backend)
    writer.add_bytes(
        "encoder.plan", compile_engine(weights, c, "encoder", enc, verbose=request.verbose)
    )
    for i, samples in enumerate(dec, 1):
        writer.add_bytes(
            f"decoder_{i}.plan",
            compile_engine(weights, c, "decoder", samples, i, length, request.verbose),
        )
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            past_length=61,
            prediction_length=24,
            time_features=2,
            hidden_size=32,
            memory_length=length,
            feature_size=6,
            category_count=366,
            attention_seed=0,
            forecast_policy="autoregressive_conditional_mean",
        ),
    )
