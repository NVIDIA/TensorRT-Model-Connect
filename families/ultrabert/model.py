# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ultrabert bidirectional token features with per-layer local windows and rotary bases.

The default build runs the weights, embeddings, residual stream, rotary embedding and
GEMMs in fp16; the RMS norm statistics, the attention scores, mask and softmax and the
final norm stay FP32, and the plan still writes FP32 features. ``--precision fp32``
builds the FP32 plan with TF32 off. ``--quantization fp8`` (fp16 only) runs the encoder
projections as FP8 GEMMs (see ``quantization.py``).
"""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g
from .quantization import FORMATS, quantize_ultrabert, reject_quantized_checkpoint

PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "ultrabert" or cfg.get("architectures") != ["UltrabertModel"]:
        raise ValueError("ultrabert requires UltrabertModel checkpoint metadata")
    if cfg.get("hidden_act") != "silu" or any(
        cfg.get(key, False) for key in ("attention_bias", "mlp_bias")
    ):
        raise NotImplementedError("ultrabert supports the bias-free SwiGLU checkpoint")
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "head_dim",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"ultrabert requires a positive integer {key}")
    if (
        cfg["head_dim"] * cfg["num_attention_heads"] != cfg["hidden_size"]
        or cfg["num_attention_heads"] % cfg["num_key_value_heads"]
        or cfg["head_dim"] % 2
    ):
        raise ValueError("ultrabert requires complete grouped KV and even rotary heads")
    if not cfg.get("rms_norm_eps", 0) > 0:
        raise ValueError("ultrabert requires a positive norm epsilon")
    for key in ("attention_windows", "rope_theta"):
        if not isinstance(cfg.get(key), list) or len(cfg[key]) != cfg["num_hidden_layers"]:
            raise ValueError("ultrabert attention windows and rotary bases must cover every layer")
    if any(
        window is not None and (type(window) is not int or window < 1)
        for window in cfg["attention_windows"]
    ):
        raise ValueError("ultrabert local windows must be positive integer radii or global")
    if any(
        not isinstance(base, (int, float))
        or isinstance(base, bool)
        or not np.isfinite(base)
        or base <= 0
        for base in cfg["rope_theta"]
    ):
        raise ValueError("ultrabert rotary bases must be positive and finite")
    limit = cfg.get("decision", {}).get("max_len")
    if type(limit) is not int or limit < 1:
        raise ValueError("ultrabert requires the checkpoint's declared context limit")
    maximum = min(192, limit) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= limit:
        raise ValueError("ultrabert sequence profile exceeds the checkpoint context limit")
    return dict(cfg, max_sequence_length=maximum)


def build_engine(weights, cfg, *, precision="fp32", quant_ctx=None, verbose=False):
    work, work_np = PRECISIONS[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure_build(trt, settings)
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
        if quant_ctx is not None and quant_ctx.should_quantize(prefix):
            return quant_ctx.linear(trt, network, source, prefix)
        return g.add_linear(network, source, weights[prefix + ".weight"], dtype=work_np)

    def cast(source, dtype):
        if source.dtype == dtype:
            return source
        return network.add_cast(source, dtype).get_output(0)

    def norm(source, prefix, output=None):
        # Statistics and scale in FP32, then back to the work type (or ``output``).
        source = cast(source, trt.float32)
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
        scaled = multiply(
            normalized, g.add_constant(network, (1, 1, width), weights[prefix + ".weight"])
        )
        return cast(scaled, work if output is None else output)

    def split(source, count):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, count, head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    masks = {}
    distance = np.abs(np.arange(maximum)[:, None] - np.arange(maximum)[None, :])
    for window in set(cfg["attention_windows"]):
        if window is None:
            masks[window] = None
            continue
        mask = np.where(distance > window, np.finfo(np.float32).min, 0).astype(np.float32)
        mask = network.add_gather(
            g.add_constant(network, mask.shape, mask), positions, 0
        ).get_output(0)
        mask = network.add_gather(mask, positions, 1).get_output(0)
        shape = network.add_cast(network.add_shape(mask).get_output(0), trt.int32).get_output(0)
        dimensions = network.add_concatenation(
            [g.add_constant(network, (2,), [1, 1], np.int32), shape]
        )
        dimensions.axis = 0
        shaped = network.add_shuffle(mask)
        shaped.set_input(1, dimensions.get_output(0))
        masks[window] = shaped.get_output(0)
    rotary = {}
    for base in set(cfg["rope_theta"]):
        inverse = np.float32(1) / np.power(
            np.float32(base), np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
        )
        angles = np.arange(maximum, dtype=np.float32)[:, None] * inverse[None, :]
        angles = np.concatenate([angles, angles], axis=-1)
        rows = []
        for table in (np.cos(angles), np.sin(angles)):
            value = network.add_gather(
                g.add_constant(network, table.shape, table, work_np), positions, 0
            ).get_output(0)
            shaped = network.add_shuffle(value)
            shaped.reshape_dims = (1, 1, -1, head_dim)
            rows.append(shaped.get_output(0))
        rotary[base] = rows
    order = np.concatenate([np.arange(head_dim // 2, head_dim), np.arange(head_dim // 2)]).astype(
        np.int32
    )
    signs = np.concatenate([-np.ones(head_dim // 2), np.ones(head_dim // 2)])
    rotation = g.add_constant(network, (head_dim,), order, np.int32)
    signs = g.add_constant(network, (1, 1, 1, head_dim), signs, work_np)
    repeated_heads = np.repeat(np.arange(kv_heads, dtype=np.int32), heads // kv_heads)
    repeated_heads = g.add_constant(network, (heads,), repeated_heads, np.int32)

    def rotate(source, base):
        half = multiply(network.add_gather(source, rotation, 3).get_output(0), signs)
        return g.add_sum(
            network, multiply(source, rotary[base][0]), multiply(half, rotary[base][1])
        )

    table = weights["embed_tokens.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("ultrabert token embeddings disagree with metadata")
    hidden = network.add_gather(
        g.add_constant(network, table.shape, table, work_np), ids, 0
    ).get_output(0)
    indices = {int(k.split(".")[1]) for k in weights if k.startswith("layers.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("ultrabert layer depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{index}"
        attention = prefix + ".self_attn"
        source = norm(hidden, prefix + ".input_layernorm")
        q = rotate(split(linear(source, attention + ".q_proj"), heads), cfg["rope_theta"][index])
        k = rotate(split(linear(source, attention + ".k_proj"), kv_heads), cfg["rope_theta"][index])
        value = linear(source, attention + ".v_proj")
        v = split(value, kv_heads)
        k = network.add_gather(k, repeated_heads, 1).get_output(0)
        v = network.add_gather(v, repeated_heads, 1).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        # Scale, mask and softmax in FP32; the probabilities go back to the work type.
        scores = multiply(
            cast(scores, trt.float32),
            g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5)),
        )
        mask = masks[cfg["attention_windows"][index]]
        probabilities = network.add_softmax(
            scores if mask is None else g.add_sum(network, scores, mask)
        )
        probabilities.axes = 1 << 3
        context = network.add_matrix_multiply(
            cast(probabilities.get_output(0), work),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        hidden = g.add_sum(network, hidden, linear(merged.get_output(0), attention + ".o_proj"))
        source = norm(hidden, prefix + ".post_attention_layernorm")
        gate = linear(source, prefix + ".mlp.gate_proj")
        sigmoid = network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        inner = multiply(multiply(gate, sigmoid), linear(source, prefix + ".mlp.up_proj"))
        hidden = g.add_sum(network, hidden, linear(inner, prefix + ".mlp.down_proj"))
    hidden = norm(hidden, "norm", trt.float32)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("ultrabert engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("ultrabert supports text_to_token_features on TensorRT")
    precision = str(request.precision).lower()
    quantization = None if request.quantization in (None, "none") else request.quantization
    if precision not in PRECISIONS or quantization not in (None, *FORMATS):
        raise NotImplementedError("ultrabert supports fp16 or fp32, unquantized or fp8")
    if quantization is not None and precision != "fp16":
        raise NotImplementedError("ultrabert FP8 requires precision fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("ultrabert supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("ultrabert does not support dynamic_kv_cache")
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
            "ultrabert does not support image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    if quantization is not None:
        reject_quantized_checkpoint(request.model_dir)
    from safetensors.torch import load_file

    weights = {
        key.removeprefix("encoder."): value.float().numpy()
        for key, value in load_file(
            str(Path(request.model_dir) / "model.safetensors"), device="cpu"
        ).items()
        if key.startswith("encoder.")
    }
    quant_ctx = None
    if quantization is not None:
        quant_ctx = quantize_ultrabert(cfg, weights, quantization, precision=precision)
    writer.set_header(family="ultrabert", task=request.task, backend=request.backend)
    plan = build_engine(
        weights, cfg, precision=precision, quant_ctx=quant_ctx, verbose=request.verbose
    )
    writer.add_bytes("model.plan", plan)
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
