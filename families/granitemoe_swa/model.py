# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Granite SWA MoE causal token features with per-layer local windows and rotary bases."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# Build precision -> TensorRT type of the work tensors (weights, projections, attention products).
WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    rotary = cfg.get("rope_parameters")
    if (
        not isinstance(rotary, dict)
        or rotary.get("rope_type") != "default"
        or set(rotary) - {"rope_theta", "rope_type"}
    ):
        raise NotImplementedError("granitemoe_swa supports uniform default rotary positions")
    cfg["rope_theta"] = rotary.get("rope_theta")
    for key in ("num_local_experts", "num_experts_per_tok"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"granitemoe_swa requires a positive integer {key}")
    if cfg["num_experts_per_tok"] > cfg["num_local_experts"]:
        raise ValueError("granitemoe_swa top-k exceeds its expert count")
    shared = cfg.get("shared_intermediate_size", 0)
    if type(shared) is not int or shared < 0:
        raise ValueError("granitemoe_swa shared MLP size must be a nonnegative integer")

    if cfg.get("model_type") != "granitemoe_swa" or cfg.get("architectures") != [
        "GraniteMoeSWAForCausalLM"
    ]:
        raise ValueError("granitemoe_swa requires GraniteMoeSWAForCausalLM checkpoint metadata")
    if cfg.get("hidden_act") != "silu" or any(
        cfg.get(key, False) for key in ("attention_bias", "mlp_bias")
    ):
        raise NotImplementedError("granitemoe_swa supports the bias-free SwiGLU checkpoint")
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
        "sliding_window",
        "max_position_embeddings",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"granitemoe_swa requires a positive integer {key}")
    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    if (
        head_dim * cfg["num_attention_heads"] != cfg["hidden_size"]
        or cfg["num_attention_heads"] % cfg["num_key_value_heads"]
        or head_dim % 2
    ):
        raise ValueError("granitemoe_swa requires complete grouped KV and even rotary heads")
    for key in (
        "rms_norm_eps",
        "embedding_multiplier",
        "residual_multiplier",
        "attention_multiplier",
        "rope_theta",
    ):
        if not isinstance(cfg.get(key), (int, float)) or not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"granitemoe_swa requires a positive finite {key}")
    if any(cfg.get(key) is not None for key in ("rope_scaling", "layer_rope_theta")):
        raise NotImplementedError(
            "granitemoe_swa supports the checkpoint's uniform default rotary positions"
        )
    layers = cfg.get("layer_types")
    if (
        not isinstance(layers, list)
        or len(layers) != cfg["num_hidden_layers"]
        or any(kind not in ("full_attention", "sliding_attention") for kind in layers)
    ):
        raise ValueError("granitemoe_swa attention types must cover every layer")
    limit = cfg["max_position_embeddings"]
    maximum = min(192, limit) if max_sequence_length is None else max_sequence_length
    if type(maximum) is not int or not 1 <= maximum <= limit:
        raise ValueError("granitemoe_swa sequence profile exceeds the checkpoint context limit")
    return dict(
        cfg,
        max_sequence_length=maximum,
        head_dim=head_dim,
        attention_windows=[
            cfg["sliding_window"] if kind == "sliding_attention" else None for kind in layers
        ],
        rotary_bases=[cfg["rope_theta"]] * cfg["num_hidden_layers"],
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    """Serialized engine. A bf16 build keeps the residual stream, the RMS-norm statistics, the
    rotary products, the attention scores, Softmax and sink terms, the router, the expert mix
    and the output in FP32. ``quant`` (a ``quantization.QuantContext``) makes its products FP8
    GEMMs."""
    work = WORK_TYPES[precision]
    # TensorRT borrows the bf16 constant buffers until serialization returns.
    keep_alive = []
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(settings)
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

    def cast(source, dtype):
        if source.dtype == dtype:
            return source
        return network.add_cast(source, dtype).get_output(0)

    def work_constant(values):
        """A weight constant of the work type."""
        if work == trt.float32:
            return g.add_constant(network, values.shape, values)
        import torch

        array = (
            torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
            .to(torch.bfloat16)
            .view(torch.int16)
            .numpy()
        )
        keep_alive.append(array)
        weights_view = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        return network.add_constant(array.shape, weights_view).get_output(0)

    def linear(source, prefix):
        return matrix(source, weights[prefix + ".weight"], name=prefix)

    def residual(hidden, update):
        scale = g.add_constant(network, (1, 1, 1), np.asarray(cfg["residual_multiplier"]))
        return g.add_sum(network, hidden, multiply(cast(update, trt.float32), scale))

    def norm(source, prefix, output=None):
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
    distance = np.arange(maximum)[:, None] - np.arange(maximum)[None, :]
    for window in set(cfg["attention_windows"]):
        blocked = distance < 0
        if window is not None:
            blocked = blocked | (distance >= window)
        mask = np.where(blocked, np.finfo(np.float32).min, 0).astype(np.float32)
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
    for base in set(cfg["rotary_bases"]):
        inverse = np.float32(1) / np.power(
            np.float32(base), np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
        )
        angles = np.arange(maximum, dtype=np.float32)[:, None] * inverse[None, :]
        angles = np.concatenate([angles, angles], axis=-1)
        rows = []
        for table in (np.cos(angles), np.sin(angles)):
            value = network.add_gather(
                g.add_constant(network, table.shape, table), positions, 0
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
    signs = g.add_constant(network, (1, 1, 1, head_dim), signs)
    repeated_heads = np.repeat(np.arange(kv_heads, dtype=np.int32), heads // kv_heads)
    repeated_heads = g.add_constant(network, (heads,), repeated_heads, np.int32)

    def rotate(source, base):
        source = cast(source, trt.float32)
        half = multiply(network.add_gather(source, rotation, 3).get_output(0), signs)
        rotated = g.add_sum(
            network, multiply(source, rotary[base][0]), multiply(half, rotary[base][1])
        )
        return cast(rotated, work)

    def matrix(source, weight, exact=False, name=None):
        """``source @ weight.T``; ``exact`` keeps FP32 in a bf16 build. ``name`` is the
        product's input in the FP8 recipe."""
        if quant is not None and quant.quantized(name):
            return quant.matmul(network, source, weight, name, work)
        weight = np.ascontiguousarray(weight, dtype=np.float32)
        if weight.ndim == 2:
            weight = weight[None]
        if exact:
            source = cast(source, trt.float32)
            table = g.add_constant(network, weight.shape, weight)
        else:
            table = work_constant(weight)
        return network.add_matrix_multiply(
            source, trt.MatrixOperation.NONE, table, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def swiglu(source, gate, up, down, inputs=(None, None)):
        gated = matrix(source, gate, name=inputs[0])
        sigmoid = network.add_activation(gated, trt.ActivationType.SIGMOID).get_output(0)
        inner = multiply(multiply(gated, sigmoid), matrix(source, up, name=inputs[0]))
        return matrix(inner, down, name=inputs[1])

    def mixture(source, prefix):
        experts, inner, selected = (
            cfg["num_local_experts"],
            cfg["intermediate_size"],
            cfg["num_experts_per_tok"],
        )
        gate_up = weights[prefix + ".block_sparse_moe.experts.gate_up_proj"]
        down = weights[prefix + ".block_sparse_moe.experts.down_proj"]
        router = weights[prefix + ".block_sparse_moe.router.weight"]
        if (
            gate_up.shape != (experts, 2 * inner, width)
            or down.shape != (experts, width, inner)
            or router.shape != (experts, width)
        ):
            raise ValueError("granitemoe_swa expert dimensions disagree with metadata")
        logits = matrix(source, router, exact=True)
        source = cast(source, work)
        top = network.add_topk(logits, trt.TopKOperation.MAX, selected, 1 << 2)
        probability = network.add_softmax(top.get_output(0))
        probability.axes = 1 << 2
        depth = g.add_constant(network, (), np.asarray(experts, dtype=np.int32), np.int32)
        choices = network.add_one_hot(
            top.get_output(1), g.add_constant(network, (2,), [0.0, 1.0]), depth, -1
        ).get_output(0)
        expanded = network.add_shuffle(probability.get_output(0))
        expanded.reshape_dims = (0, 0, selected, 1)
        routing = network.add_reduce(
            multiply(choices, expanded.get_output(0)), trt.ReduceOperation.SUM, 1 << 2, False
        ).get_output(0)
        routing_layout = network.add_shuffle(routing)
        routing_layout.first_transpose = (2, 1, 0)
        # Expert-batched matrix products preserve each expert's mathematical
        # branch; the exact top-k weights select the contribution per token.
        expert_values = swiglu(
            source,
            gate_up[:, :inner],
            gate_up[:, inner:],
            down,
            (
                prefix + ".block_sparse_moe.experts.gate_up_proj",
                prefix + ".block_sparse_moe.experts.down_proj",
            ),
        )
        mixed = network.add_reduce(
            multiply(cast(expert_values, trt.float32), routing_layout.get_output(0)),
            trt.ReduceOperation.SUM,
            1 << 0,
            True,
        ).get_output(0)
        shared_size = cfg.get("shared_intermediate_size", 0)
        if shared_size:
            gate_up = weights[prefix + ".shared_mlp.input_linear.weight"]
            down = weights[prefix + ".shared_mlp.output_linear.weight"]
            if gate_up.shape != (2 * shared_size, width) or down.shape != (width, shared_size):
                raise ValueError("granitemoe_swa shared MLP dimensions disagree with metadata")
            shared = swiglu(
                source,
                gate_up[None, :shared_size],
                gate_up[None, shared_size:],
                down[None],
                (prefix + ".shared_mlp.input_linear", prefix + ".shared_mlp.output_linear"),
            )
            mixed = g.add_sum(network, mixed, cast(shared, trt.float32))
        return mixed

    table = weights["embed_tokens.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("granitemoe_swa token embeddings disagree with metadata")
    hidden = network.add_gather(work_constant(table), ids, 0).get_output(0)
    hidden = multiply(
        cast(hidden, trt.float32),
        g.add_constant(network, (1, 1, 1), np.asarray(cfg["embedding_multiplier"])),
    )
    indices = {int(k.split(".")[1]) for k in weights if k.startswith("layers.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("granitemoe_swa layer depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{index}"
        attention = prefix + ".self_attn"
        source = norm(hidden, prefix + ".input_layernorm")
        q = rotate(split(linear(source, attention + ".q_proj"), heads), cfg["rotary_bases"][index])
        k = rotate(
            split(linear(source, attention + ".k_proj"), kv_heads), cfg["rotary_bases"][index]
        )
        value = linear(source, attention + ".v_proj")
        v = split(value, kv_heads)
        k = network.add_gather(k, repeated_heads, 1).get_output(0)
        v = network.add_gather(v, repeated_heads, 1).get_output(0)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(
            cast(scores, trt.float32),
            g.add_constant(network, (1, 1, 1, 1), np.asarray(cfg["attention_multiplier"])),
        )
        mask = masks[cfg["attention_windows"][index]]
        scores = g.add_sum(network, scores, mask)
        probabilities = network.add_softmax(scores)
        probabilities.axes = 1 << 3
        sinks = weights[attention + ".sinks"]
        if sinks.shape != (heads,):
            raise ValueError("granitemoe_swa attention sink count disagrees with its heads")
        # The learned sink contributes an extra denominator logit. Match the
        # reference's stable logsumexp and post-attention sigmoid scaling.
        maximum_score = network.add_reduce(
            scores, trt.ReduceOperation.MAX, 1 << 3, True
        ).get_output(0)
        shifted = network.add_elementwise(
            scores, maximum_score, trt.ElementWiseOperation.SUB
        ).get_output(0)
        exponentials = network.add_unary(shifted, trt.UnaryOperation.EXP).get_output(0)
        total = network.add_reduce(exponentials, trt.ReduceOperation.SUM, 1 << 3, True).get_output(
            0
        )
        log_total = network.add_unary(total, trt.UnaryOperation.LOG).get_output(0)
        lse = g.add_sum(network, maximum_score, log_total)
        difference = network.add_elementwise(
            lse, g.add_constant(network, (1, heads, 1, 1), sinks), trt.ElementWiseOperation.SUB
        ).get_output(0)
        sink_scale = network.add_activation(difference, trt.ActivationType.SIGMOID).get_output(0)
        context = network.add_matrix_multiply(
            cast(probabilities.get_output(0), work),
            trt.MatrixOperation.NONE,
            v,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        context = multiply(context, cast(sink_scale, work))
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        hidden = residual(hidden, linear(merged.get_output(0), attention + ".o_proj"))
        # The router reads the FP32 norm output; the expert products read it in the work type.
        source = norm(hidden, prefix + ".post_attention_layernorm", trt.float32)
        hidden = residual(hidden, mixture(source, prefix))
    hidden = norm(hidden, "norm", trt.float32)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("granitemoe_swa engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("granitemoe_swa supports text_to_token_features on TensorRT")
    quantization = request.quantization or "none"
    if request.precision not in WORK_TYPES or quantization not in ("none", "fp8"):
        raise NotImplementedError("granitemoe_swa supports bf16 and fp32, unquantized or fp8")
    if quantization != "none" and request.precision != "bf16":
        raise NotImplementedError("granitemoe_swa FP8 quantization requires bf16 precision")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("granitemoe_swa supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("granitemoe_swa does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("granitemoe_swa does not support max_prefill_tokens")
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
            "granitemoe_swa does not support image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    from safetensors.torch import load_file

    tensors = load_file(str(Path(request.model_dir) / "model.safetensors"), device="cpu")
    if quantization != "none":
        from .quantization import backbone_quantization, quantized_tensors

        found = quantized_tensors(tensors)
        if found:
            raise ValueError(
                "granitemoe_swa checkpoint is already quantized; FP8 self-quantization needs "
                f"the original BF16 checkpoint (found {found[0]})"
            )
    weights = {
        key.removeprefix("model."): value.float().numpy()
        for key, value in tensors.items()
        if key.startswith("model.")
    }
    del tensors
    quant = None
    if quantization != "none":
        quant = backbone_quantization(cfg, weights["norm.weight"], quantization)
    writer.set_header(family="granitemoe_swa", task=request.task, backend=request.backend)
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
