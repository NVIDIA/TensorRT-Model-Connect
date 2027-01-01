# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kolors full ChatGLM prompt encoder with family-owned TensorRT semantics.

The default fp16 build stores the weights in fp16 (the checkpoint's own
values) and runs the projections, rotary positions, attention and SwiGLU in
fp16. The residual stream and the RMS normalizations stay FP32, and the engine
returns FP32 features. The FP32 build keeps all arithmetic in FP32.
``quantization="fp8"`` (fp16 only) runs the encoder projections as FP8 GEMMs
with weight and activation scales computed during the build
(``quantization.py``).
"""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt

from .quantization import QUANTIZATIONS, encoder_quantization

PRECISIONS = ("fp16", "fp32")
# fp16 attention scores take a finite causal-mask value: the FP32 minimum
# becomes -inf in fp16, and TensorRT 11.5 can return wrong fp16 attention for a
# -inf mask value. exp(-30000) is zero in fp16 as well.
FP16_MASK_VALUE = -30000.0


def resolve(root, max_sequence_length=None):
    root = Path(root)
    pipeline = json.loads((root / "model_index.json").read_text())
    cfg = json.loads((root / "text_encoder/config.json").read_text())
    if pipeline.get("_class_name") != "KolorsPipeline" or pipeline.get("text_encoder") != [
        "kolors",
        "ChatGLMModel",
    ]:
        raise ValueError("kolors requires the published Kolors pipeline and ChatGLM component")
    if cfg.get("model_type") != "chatglm" or cfg.get("architectures") != ["ChatGLMModel"]:
        raise ValueError("kolors requires ChatGLMModel metadata")
    if (
        not cfg.get("rmsnorm")
        or not cfg.get("multi_query_attention")
        or not cfg.get("add_qkv_bias")
        or cfg.get("add_bias_linear", False)
        or not cfg.get("post_layer_norm")
        or cfg.get("apply_residual_connection_post_layernorm", False)
        or cfg.get("fp32_residual_connection", False)
        or not cfg.get("original_rope")
        or cfg.get("pre_seq_len") is not None
        or cfg.get("quantization_bit", 0) != 0
    ):
        raise NotImplementedError(
            "kolors supports the checkpoint's RMS pre-norm multi-query ChatGLM with half-head adjacent rotary pairs"
        )
    for key in (
        "hidden_size",
        "ffn_hidden_size",
        "kv_channels",
        "num_attention_heads",
        "multi_query_group_num",
        "num_layers",
        "seq_length",
        "padded_vocab_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"kolors requires a positive integer {key}")
    if (
        cfg["num_attention_heads"] * cfg["kv_channels"] != cfg["hidden_size"]
        or cfg["num_attention_heads"] % cfg["multi_query_group_num"]
        or cfg["kv_channels"] % 4
    ):
        raise ValueError("kolors attention head geometry disagrees with metadata")
    eps = cfg.get("layernorm_epsilon")
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("kolors requires a positive finite RMS normalization epsilon")
    maximum = min(64, cfg["seq_length"]) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= cfg["seq_length"]:
        raise ValueError("kolors token profile exceeds position capacity")
    return dict(
        cfg,
        head_dim=cfg["kv_channels"],
        rotary_dim=cfg["kv_channels"] // 2,
        rope_theta=10000.0,
        num_key_value_heads=cfg["multi_query_group_num"],
        vocab_size=cfg["padded_vocab_size"],
        max_sequence_length=maximum,
    )


def build_engine(weights, cfg, *, precision="fp32", quant=None, verbose=False):
    if precision not in PRECISIONS:
        raise ValueError(f"kolors precision must be one of {PRECISIONS}")
    compute, stored = (
        (trt.float16, np.float16) if precision == "fp16" else (trt.float32, np.float32)
    )
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(settings)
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

    def tensor(values):
        """A weight-like constant in the compute precision."""
        return constant(values, stored)

    def cast(source, dtype):
        return source if source.dtype == dtype else network.add_cast(source, dtype).get_output(0)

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

    def linear(source, prefix):
        weight = weights[prefix + ".weight"]
        rank = len(source.shape)
        if quant is not None and quant.quantized(prefix):
            result = quant.linear(network, source, weight, prefix)
        else:
            table = tensor(weight.reshape((1,) * (rank - 2) + weight.shape))
            result = network.add_matrix_multiply(
                source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
        bias = weights.get(prefix + ".bias")
        if bias is not None:
            result = add(result, tensor(bias.reshape((1,) * (rank - 1) + (-1,))))
        return result

    def norm(source, prefix):
        """FP32 RMS normalization of the FP32 residual stream."""
        rank = len(source.shape)
        variance = network.add_reduce(
            multiply(source, source), trt.ReduceOperation.AVG, 1 << (rank - 1), True
        ).get_output(0)
        shifted = add(variance, constant(np.full((1,) * rank, cfg["layernorm_epsilon"])))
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

    position_rows = shuffle(positions, (-1,))
    distance = np.arange(maximum)[:, None] - np.arange(maximum)[None, :]
    masked = np.finfo(np.float32).min if precision == "fp32" else FP16_MASK_VALUE
    mask = tensor(np.where(distance < 0, masked, 0.0))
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
    angles = np.repeat(angles, 2, axis=1)
    rotary = []
    for table in (np.cos(angles), np.sin(angles)):
        values = network.add_gather(tensor(table), position_rows, 0).get_output(0)
        rotary.append(shuffle(values, (1, 1, -1, rotary_dim)))
    rotation_order = np.arange(rotary_dim, dtype=np.int32) ^ 1
    signs = tensor(np.tile([-1.0, 1.0], rotary_dim // 2).reshape(1, 1, 1, rotary_dim))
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
        score = add(multiply(score, tensor(np.full((1, 1, 1, 1), head_dim**-0.5))), mask)
        probability = network.add_softmax(score)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        return linear(merged.get_output(0), prefix + ".o_proj")

    hidden = network.add_gather(
        tensor(weights["embedding.word_embeddings.weight"]), ids, 0
    ).get_output(0)
    hidden = cast(hidden, trt.float32)
    found = {int(k.split(".")[2]) for k in weights if k.startswith("encoder.layers.")}
    if found != set(range(cfg["num_layers"])):
        raise ValueError("kolors encoder depth disagrees with checkpoint")
    for index in range(cfg["num_layers"]):
        prefix = f"encoder.layers.{index}"
        source = cast(norm(hidden, prefix + ".input_layernorm"), compute)
        hidden = add(hidden, cast(attention(source, prefix + ".self_attention"), trt.float32))
        source = cast(norm(hidden, prefix + ".post_attention_layernorm"), compute)
        projected = linear(source, prefix + ".mlp.dense_h_to_4h")
        gate, value = (
            part(projected, 0, cfg["ffn_hidden_size"]),
            part(projected, cfg["ffn_hidden_size"], cfg["ffn_hidden_size"]),
        )
        projected = linear(multiply(silu(gate), value), prefix + ".mlp.dense_4h_to_h")
        hidden = add(hidden, cast(projected, trt.float32))
    hidden = norm(hidden, "encoder.final_layernorm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("kolors engine build failed")
    return bytes(plan)


def split_attention(weights, cfg):
    """Split each fused ``query_key_value`` into q/k/v and rename ``dense`` to ``o_proj``, in place."""
    width, kv_width = cfg["hidden_size"], cfg["num_key_value_heads"] * cfg["head_dim"]
    for layer in range(cfg["num_layers"]):
        prefix = f"encoder.layers.{layer}.self_attention"
        for suffix in ("weight", "bias"):
            packed = weights.pop(prefix + ".query_key_value." + suffix)
            if packed.shape[0] != width + 2 * kv_width:
                raise ValueError("kolors fused QKV dimensions disagree with metadata")
            for name, start, length in (
                ("q", 0, width),
                ("k", width, kv_width),
                ("v", width + kv_width, kv_width),
            ):
                weights[prefix + f".{name}_proj." + suffix] = packed[start : start + length]
        weights[prefix + ".o_proj.weight"] = weights.pop(prefix + ".dense.weight")


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("kolors supports text_to_token_features on TensorRT")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.precision not in PRECISIONS:
        raise NotImplementedError("kolors supports fp16 and fp32")
    if quantization is not None and (
        quantization not in QUANTIZATIONS or request.precision != "fp16"
    ):
        raise NotImplementedError("kolors supports quantization=fp8 with precision=fp16 only")
    if request.dynamic_kv_cache:
        raise NotImplementedError("kolors does not support dynamic_kv_cache")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("kolors supports one sequence on one GPU")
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
            "kolors features have no image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors import safe_open

    component = Path(request.model_dir) / "text_encoder"
    index = json.loads((component / "model.safetensors.index.fp16.json").read_text())["weight_map"]
    weights = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("kolors weight index has an invalid shard filename")
        with safe_open(str(component / shard), framework="pt", device="cpu") as stream:
            for name, owner in index.items():
                if owner == shard and (
                    name.startswith("encoder.") or name == "embedding.word_embeddings.weight"
                ):
                    weights[name] = stream.get_tensor(name).float().numpy()
    split_attention(weights, cfg)
    quant = None if quantization is None else encoder_quantization(weights, cfg, quantization)
    writer.set_header(family="kolors", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(
            weights, cfg, precision=request.precision, quant=quant, verbose=request.verbose
        ),
    )
    writer.add_json(
        "runtime.json", {k: cfg[k] for k in ("hidden_size", "vocab_size", "max_sequence_length")}
    )
