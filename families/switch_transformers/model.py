# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Switch encoder with bounded top-one routing and first-layer relative bias."""

import json
import math
from pathlib import Path

import numpy as np
import tensorrt as trt


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "switch_transformers" or cfg.get("architectures") != [
        "SwitchTransformersForConditionalGeneration"
    ]:
        raise ValueError(
            "switch_transformers requires its conditional-generation checkpoint metadata"
        )
    if (
        cfg.get("is_gated_act", False)
        or cfg.get("dense_act_fn") != "relu"
        or cfg.get("feed_forward_proj") != "relu"
        or cfg.get("num_selected_experts", 1) != 1
        or cfg.get("router_bias", False)
        or cfg.get("router_dtype") != "float32"
        or cfg.get("router_ignore_padding_tokens", False)
        or cfg.get("batch_prioritized_routing", False)
    ):
        raise NotImplementedError(
            "switch_transformers supports ReLU experts and unbiased float32 top-one routing"
        )
    for key in (
        "d_model",
        "num_heads",
        "d_kv",
        "d_ff",
        "num_layers",
        "vocab_size",
        "num_experts",
        "expert_capacity",
        "encoder_sparse_step",
        "relative_attention_num_buckets",
        "relative_attention_max_distance",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"switch_transformers requires a positive integer {key}")
    step = cfg["encoder_sparse_step"]
    sparse_count = sum(index % step == 1 or step == 1 for index in range(cfg["num_layers"]))
    if cfg.get("num_sparse_encoder_layers", sparse_count) != sparse_count:
        raise ValueError("switch_transformers sparse layer count disagrees with its stride")
    buckets = cfg["relative_attention_num_buckets"]
    if buckets < 4 or buckets % 4 or cfg["relative_attention_max_distance"] <= buckets // 4:
        raise ValueError("switch_transformers requires bidirectional relative buckets")
    if not math.isfinite(cfg["layer_norm_epsilon"]) or cfg["layer_norm_epsilon"] <= 0:
        raise ValueError("switch_transformers RMS epsilon must be positive and finite")
    maximum = (
        min(64, cfg["expert_capacity"]) if max_sequence_length is None else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["expert_capacity"]:
        raise ValueError("switch_transformers encoder profile cannot exceed one expert's capacity")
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

    def constant(values, dtype=np.float32):
        values = np.ascontiguousarray(values, dtype=dtype)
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

    def dense(source, prefix):
        inner = linear(source, prefix + ".wi")
        activated = network.add_activation(inner, trt.ActivationType.RELU).get_output(0)
        return linear(activated, prefix + ".wo")

    def sparse(source, prefix):
        experts = cfg["num_experts"]
        present = {
            k[len(prefix + ".experts.") :].split(".")[0]
            for k in weights
            if k.startswith(prefix + ".experts.")
        }
        if present != {f"expert_{index}" for index in range(experts)}:
            raise ValueError("switch_transformers expert names disagree with checkpoint metadata")
        logits = linear(source, prefix + ".router.classifier")
        probability = network.add_softmax(logits)
        probability.axes = 1 << 2
        probability = probability.get_output(0)
        maximum = network.add_reduce(probability, trt.ReduceOperation.MAX, 1 << 2, True).get_output(
            0
        )
        tied = operation(probability, maximum, trt.ElementWiseOperation.EQUAL)
        ordinal = constant(np.arange(experts, dtype=np.int32).reshape(1, 1, experts), np.int32)
        sentinel = constant(np.full((1, 1, 1), experts, dtype=np.int32), np.int32)
        candidates = network.add_select(tied, ordinal, sentinel).get_output(0)
        # torch.max retains the first expert on ties. Make that order explicit.
        selected = network.add_reduce(candidates, trt.ReduceOperation.MIN, 1 << 2, True).get_output(
            0
        )
        combined = None
        for expert in range(experts):
            index = constant(np.full((1, 1, 1), expert, dtype=np.int32), np.int32)
            route = operation(selected, index, trt.ElementWiseOperation.EQUAL)
            route = network.add_cast(route, trt.float32).get_output(0)
            output = multiply(dense(source, prefix + f".experts.expert_{expert}"), route)
            combined = output if combined is None else add(combined, output)
        return multiply(combined, maximum)

    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, min(32, maximum)), (1, maximum))
    profile.set_shape("position_ids", (1,), (min(32, maximum),), (maximum,))
    settings.add_optimization_profile(profile)
    table = weights["shared.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("switch_transformers shared embedding table disagrees with metadata")
    hidden = network.add_gather(constant(table), ids, 0).get_output(0)
    sequence = np.arange(maximum)
    buckets = relative_buckets(
        sequence[None] - sequence[:, None],
        cfg["relative_attention_num_buckets"],
        cfg["relative_attention_max_distance"],
    )
    shared_bias = weights["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
    if shared_bias.shape != (cfg["relative_attention_num_buckets"], heads):
        raise ValueError("switch_transformers relative bias shape disagrees with metadata")
    bias = constant(shared_bias[buckets].transpose(2, 0, 1)[None])
    bias = network.add_gather(bias, positions, 2).get_output(0)
    bias = network.add_gather(bias, positions, 3).get_output(0)
    depth = {int(k.split(".")[2]) for k in weights if k.startswith("encoder.block.")}
    if depth != set(range(cfg["num_layers"])):
        raise ValueError("switch_transformers encoder depth disagrees with checkpoint")
    for index in range(cfg["num_layers"]):
        prefix = f"encoder.block.{index}"
        source = rms(hidden, prefix + ".layer.0.layer_norm")
        attention = prefix + ".layer.0.SelfAttention"
        q, k, v = [split_heads(linear(source, attention + "." + name)) for name in ("q", "k", "v")]
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        # The declared reference supplies relative bias in its first block;
        # later blocks receive no carried position-bias tensor.
        probability = network.add_softmax(add(scores, bias) if index == 0 else scores)
        probability.axes = 1 << 3
        context = network.add_matrix_multiply(
            probability.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, heads * head_dim)
        hidden = add(hidden, linear(merged.get_output(0), attention + ".o"))
        source = rms(hidden, prefix + ".layer.1.layer_norm")
        feed_forward = prefix + ".layer.1.mlp"
        step = cfg["encoder_sparse_step"]
        routed = index % step == 1 or step == 1
        output = sparse(source, feed_forward) if routed else dense(source, feed_forward)
        hidden = add(hidden, output)
    hidden = rms(hidden, "encoder.final_layer_norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("switch_transformers encoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("switch_transformers supports text_to_token_features on TensorRT")
    if request.precision != "fp32" or request.quantization not in (None, "none"):
        raise NotImplementedError("switch_transformers supports unquantized fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("switch_transformers supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("switch_transformers does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("switch_transformers does not support max_prefill_tokens")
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
            "switch_transformers encoder features do not support image, video, or decoder-cache options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    writer.set_header(family="switch_transformers", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", build_engine(weights, cfg, verbose=request.verbose))
    writer.add_json(
        "runtime.json", {k: cfg[k] for k in ("hidden_size", "vocab_size", "max_sequence_length")}
    )
