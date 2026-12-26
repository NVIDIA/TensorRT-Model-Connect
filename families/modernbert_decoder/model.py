# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ettin decoder token features with alternating full and local causal attention."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "modernbert-decoder" or cfg.get("architectures") != [
        "ModernBertDecoderForCausalLM"
    ]:
        raise ValueError("modernbert_decoder requires ModernBertDecoderForCausalLM metadata")
    if cfg.get("hidden_activation") != "gelu" or any(
        cfg.get(key, False) for key in ("norm_bias", "attention_bias", "mlp_bias")
    ):
        raise NotImplementedError(
            "modernbert_decoder supports exact-GELU gated MLPs and bias-free projections/norms"
        )
    if cfg.get("rope_scaling") is not None or cfg.get("rope_parameters") is not None:
        raise NotImplementedError(
            "modernbert_decoder supports the checkpoint's default rotary frequencies"
        )
    for key in (
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "vocab_size",
        "max_position_embeddings",
        "local_attention",
        "global_attn_every_n_layers",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"modernbert_decoder requires a positive integer {key}")
    if (
        cfg["hidden_size"] % cfg["num_attention_heads"]
        or (cfg["hidden_size"] // cfg["num_attention_heads"]) % 2
        or cfg["local_attention"] < 2
    ):
        raise ValueError(
            "modernbert_decoder requires even rotary heads and a nonempty local window"
        )
    if not cfg.get("norm_eps", 0) > 0 or any(
        not cfg.get(key, 0) > 0 for key in ("global_rope_theta", "local_rope_theta")
    ):
        raise ValueError("modernbert_decoder requires positive norm epsilon and rotary bases")
    layers = cfg.get(
        "layer_types",
        [
            "full_attention" if i % cfg["global_attn_every_n_layers"] == 0 else "sliding_attention"
            for i in range(cfg["num_hidden_layers"])
        ],
    )
    if len(layers) != cfg["num_hidden_layers"] or any(
        x not in ("full_attention", "sliding_attention") for x in layers
    ):
        raise ValueError("modernbert_decoder layer attention types disagree with its depth")
    maximum = (
        min(192, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("modernbert_decoder sequence profile exceeds its position limit")
    return dict(cfg, max_sequence_length=maximum, layer_types=layers)


PRECISIONS = ("fp16", "fp32")


def build_engine(weights, cfg, *, precision="fp16", verbose=False):
    """Build the decoder token features as a strongly typed fp16 or FP32 network.

    In fp16 the embedding, projections, rotary positions, attention and gated MLP run in
    fp16; the residual stream stays float32, every LayerNorm takes its statistics in
    float32 and the features leave the engine as float32.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"modernbert_decoder builds {PRECISIONS}, got {precision!r}")
    dtype = np.float16 if precision == "fp16" else np.float32
    net_type = trt.float16 if precision == "fp16" else trt.float32
    # The residual sum stays float32 across the 22 layers; projections run in fp16.
    residual_type = trt.float32
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    maximum, width, heads = (
        cfg["max_sequence_length"],
        cfg["hidden_size"],
        cfg["num_attention_heads"],
    )
    head_dim = width // heads
    ids = network.add_input("input_ids", trt.int32, (1, -1))
    positions = network.add_input("position_ids", trt.int32, (-1,))
    profile = builder.create_optimization_profile()
    profile.set_shape("input_ids", (1, 1), (1, min(64, maximum)), (1, maximum))
    profile.set_shape("position_ids", (1,), (min(64, maximum),), (maximum,))
    settings.add_optimization_profile(profile)

    def cast(source, target):
        return source if source.dtype == target else network.add_cast(source, target).get_output(0)

    def norm(source, prefix):
        # add_layer_norm takes its statistics in float32 and returns the input type.
        return cast(
            g.add_layer_norm(
                network,
                source,
                weights[prefix + ".weight"],
                np.zeros(width, np.float32),
                cfg["norm_eps"],
            ),
            net_type,
        )

    def linear(source, prefix):
        return g.add_linear(network, source, weights[prefix + ".weight"], dtype=dtype)

    def multiply(a, b):
        return network.add_elementwise(a, b, trt.ElementWiseOperation.PROD).get_output(0)

    def split(source):
        layer = network.add_shuffle(source)
        layer.reshape_dims = (0, 0, heads, head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    def gathered_mask(mask):
        result = network.add_gather(
            g.add_constant(network, mask.shape, mask, dtype), positions, 0
        ).get_output(0)
        result = network.add_gather(result, positions, 1).get_output(0)
        shape = network.add_cast(network.add_shape(result).get_output(0), trt.int32).get_output(0)
        dimensions = network.add_concatenation(
            [g.add_constant(network, (2,), [1, 1], np.int32), shape]
        )
        dimensions.axis = 0
        shaped = network.add_shuffle(result)
        shaped.set_input(1, dimensions.get_output(0))
        return shaped.get_output(0)

    def rotary_parameters(base):
        inverse = np.float32(1) / np.power(
            np.float32(base), np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
        )
        angles = np.arange(maximum, dtype=np.float32)[:, None] * inverse[None, :]
        angles = np.concatenate([angles, angles], axis=-1)
        outputs = []
        for table in (np.cos(angles), np.sin(angles)):
            rows = network.add_gather(
                g.add_constant(network, table.shape, table, dtype), positions, 0
            ).get_output(0)
            shaped = network.add_shuffle(rows)
            shaped.reshape_dims = (1, 1, -1, head_dim)
            outputs.append(shaped.get_output(0))
        return outputs

    # Indexing implements rotate_half without a sequence-dependent slice.
    order = np.concatenate([np.arange(head_dim // 2, head_dim), np.arange(head_dim // 2)]).astype(
        np.int32
    )
    sign = np.concatenate([-np.ones(head_dim // 2), np.ones(head_dim // 2)]).astype(np.float32)
    rotation = g.add_constant(network, (head_dim,), order, np.int32)
    signs = g.add_constant(network, (1, 1, 1, head_dim), sign, dtype)

    def rotate(source, cosine, sine):
        half = network.add_gather(source, rotation, 3).get_output(0)
        half = multiply(half, signs)
        return g.add_sum(network, multiply(source, cosine), multiply(half, sine))

    distance = np.arange(maximum)[:, None] - np.arange(maximum)[None, :]
    masks = {}
    rotary = {}
    for kind, base_key in (
        ("full_attention", "global_rope_theta"),
        ("sliding_attention", "local_rope_theta"),
    ):
        blocked = distance < 0
        if kind == "sliding_attention":
            blocked = blocked | (distance >= cfg["local_attention"] // 2)
        # Half of the type minimum: adding a score never overflows to -inf.
        masks[kind] = gathered_mask(np.where(blocked, np.finfo(dtype).min / 2, 0).astype(dtype))
        rotary[kind] = rotary_parameters(cfg[base_key])
    table = weights["model.embeddings.tok_embeddings.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("modernbert_decoder token embedding shape disagrees with metadata")
    hidden = network.add_gather(
        g.add_constant(network, table.shape, table, dtype), ids, 0
    ).get_output(0)
    hidden = cast(norm(hidden, "model.embeddings.norm"), residual_type)
    indices = {int(k.split(".")[2]) for k in weights if k.startswith("model.layers.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("modernbert_decoder layer depth disagrees with checkpoint")
    for index, kind in enumerate(cfg["layer_types"]):
        prefix = f"model.layers.{index}"
        source = cast(hidden, net_type) if index == 0 else norm(hidden, prefix + ".attn_norm")
        q, k, v = [
            split(linear(source, prefix + ".attn." + name + "_proj")) for name in ("q", "k", "v")
        ]
        cosine, sine = rotary[kind]
        q, k = rotate(q, cosine, sine), rotate(k, cosine, sine)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(
            scores, g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5), dtype)
        )
        probabilities = network.add_softmax(g.add_sum(network, scores, masks[kind]))
        probabilities.axes = 1 << 3
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        output = linear(merged.get_output(0), prefix + ".attn.Wo")
        hidden = g.add_sum(network, hidden, cast(output, residual_type))
        source = norm(hidden, prefix + ".mlp_norm")
        wi = weights[prefix + ".mlp.Wi.weight"]
        if wi.shape != (2 * cfg["intermediate_size"], width):
            raise ValueError("modernbert_decoder gated MLP width disagrees with metadata")
        value, gate = np.split(wi, 2, axis=0)
        inner = multiply(
            g.add_gelu(network, g.add_linear(network, source, value, dtype=dtype), dtype),
            g.add_linear(network, source, gate, dtype=dtype),
        )
        output = linear(inner, prefix + ".mlp.Wo")
        hidden = g.add_sum(network, hidden, cast(output, residual_type))
    hidden = cast(norm(hidden, "model.final_norm"), trt.float32)
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("modernbert_decoder engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("modernbert_decoder supports text_to_token_features on TensorRT")
    precision = str(request.precision).lower()
    if precision not in PRECISIONS or request.quantization not in (None, "none"):
        raise NotImplementedError("modernbert_decoder supports unquantized fp16 or fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("modernbert_decoder supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("modernbert_decoder does not support dynamic_kv_cache")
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
            "modernbert_decoder does not support image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {key: value.float().numpy() for key, value in tensors.items()}
    writer.set_header(family="modernbert_decoder", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan", build_engine(weights, cfg, precision=precision, verbose=request.verbose)
    )
    writer.add_json(
        "runtime.json",
        {key: cfg[key] for key in ("hidden_size", "vocab_size", "max_sequence_length")},
    )
