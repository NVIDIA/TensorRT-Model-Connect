# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPT-NeoX Japanese causal token features with interleaved QKV and final attention bias."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from . import graph as g

# fp16 is the default: the projection GEMMs run in fp16 (the checkpoint stores fp16
# weights); fp32 keeps every operation in float32. The engine input and output types
# are the same for both. The projections of the first layer stay float32 in every build:
# fp16 inputs there moved some token features to a cosine of 0.93 against the float32
# model, while fp16 in the other 31 layers keeps every token above 0.999.
PRECISIONS = ("fp16", "fp32")
FLOAT32_LAYERS = frozenset({0})
_PROJECTION_TYPES = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}


def _projection(network, source, weight, precision, quant=None, name=""):
    """``source @ weight.T`` as one GEMM in ``precision``; float32 in and out.

    The residual stream, the layer norms, the attention and the GELU stay float32. With a
    quantization context, the projection ``name`` is an FP8 GEMM with FP16 Dequantize layers.
    """
    if quant is not None and quant.should_quantize(name):
        narrow = network.add_cast(source, trt.float16).get_output(0)
        product = quant.matmul(network, narrow, name, weight)
        return network.add_cast(product, trt.float32).get_output(0)
    if precision == "fp32":
        return g.add_linear(network, source, weight)
    kind, storage = _PROJECTION_TYPES[precision]
    narrow = network.add_cast(source, kind).get_output(0)
    product = g.add_linear(network, narrow, weight, dtype=storage)
    return network.add_cast(product, trt.float32).get_output(0)


def resolve(root, max_sequence_length=None):
    cfg = json.loads((Path(root) / "config.json").read_text())
    if cfg.get("model_type") != "gpt_neox_japanese" or cfg.get("architectures") != [
        "GPTNeoXJapaneseForCausalLM"
    ]:
        raise ValueError(
            "gpt_neox_japanese requires GPTNeoXJapaneseForCausalLM checkpoint metadata"
        )
    if (
        cfg.get("hidden_act") != "gelu"
        or cfg.get("rotary_pct") != 1.0
        or any(cfg.get(key) is not None for key in ("rope_scaling", "rope_parameters"))
    ):
        raise NotImplementedError(
            "gpt_neox_japanese supports exact GELU and full default rotary positions"
        )
    for key in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "vocab_size",
        "max_position_embeddings",
        "intermediate_multiple_size",
    ):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f"gpt_neox_japanese requires a positive integer {key}")
    if (
        cfg["hidden_size"] % cfg["num_attention_heads"]
        or (cfg["hidden_size"] // cfg["num_attention_heads"]) % 2
    ):
        raise ValueError("gpt_neox_japanese requires complete, even rotary heads")
    if not cfg.get("rotary_emb_base", 0) > 0 or not cfg.get("layer_norm_eps", 0) > 0:
        raise ValueError("gpt_neox_japanese requires positive rotary base and norm epsilon")
    maximum = (
        min(64, cfg["max_position_embeddings"])
        if max_sequence_length is None
        else max_sequence_length
    )
    if type(maximum) is not int or not 1 <= maximum <= cfg["max_position_embeddings"]:
        raise ValueError("gpt_neox_japanese sequence profile exceeds its position limit")
    return dict(
        cfg,
        max_sequence_length=maximum,
        num_key_value_heads=cfg["num_attention_heads"],
        rope_theta=cfg["rotary_emb_base"],
    )


def build_engine(weights, cfg, *, verbose=False, precision="fp32", quant=None):
    if precision not in PRECISIONS:
        raise ValueError(f"gpt_neox_japanese builds fp16 or fp32, got {precision!r}")
    if quant is not None and precision != "fp16":
        raise ValueError("gpt_neox_japanese fp8 builds on the fp16 graph")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    maximum, width, heads = (
        cfg["max_sequence_length"],
        cfg["hidden_size"],
        cfg["num_attention_heads"],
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

    def linear(source, prefix, layer_precision):
        return _projection(
            network, source, weights[prefix + ".weight"], layer_precision, quant, prefix
        )

    def norm(source, prefix):
        return g.add_layer_norm(
            network,
            source,
            weights[prefix + ".weight"],
            weights[prefix + ".bias"],
            cfg["layer_norm_eps"],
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

    def rotate(source):
        half = multiply(network.add_gather(source, rotation, 3).get_output(0), signs)
        return g.add_sum(network, multiply(source, rotary[0]), multiply(half, rotary[1]))

    table = weights["embed_in.weight"]
    if table.shape != (cfg["vocab_size"], width):
        raise ValueError("gpt_neox_japanese token embeddings disagree with metadata")
    hidden = network.add_gather(g.add_constant(network, table.shape, table), ids, 0).get_output(0)
    indices = {int(k.split(".")[1]) for k in weights if k.startswith("layers.")}
    if indices != set(range(cfg["num_hidden_layers"])):
        raise ValueError("gpt_neox_japanese layer depth disagrees with checkpoint")
    for index in range(cfg["num_hidden_layers"]):
        prefix = f"layers.{index}"
        layer_precision = "fp32" if index in FLOAT32_LAYERS else precision
        source = norm(hidden, prefix + ".input_layernorm")
        interleaved = weights[prefix + ".attention.query_key_value.weight"]
        if interleaved.shape != (3 * width, width):
            raise ValueError("gpt_neox_japanese interleaved QKV shape disagrees with metadata")
        packed = interleaved.reshape(heads, 3, head_dim, width)
        q, k, v = [
            split(
                _projection(
                    network,
                    source,
                    packed[:, slot].reshape(width, width),
                    layer_precision,
                    quant,
                    prefix + ".attention.query_key_value",
                ),
                heads,
            )
            for slot in range(3)
        ]
        q, k = rotate(q), rotate(k)
        scores = network.add_matrix_multiply(
            q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        scores = multiply(scores, g.add_constant(network, (1, 1, 1, 1), np.asarray(head_dim**-0.5)))
        probabilities = network.add_softmax(g.add_sum(network, scores, mask))
        probabilities.axes = 1 << 3
        context = network.add_matrix_multiply(
            probabilities.get_output(0), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
        ).get_output(0)
        merged = network.add_shuffle(context)
        merged.first_transpose = (0, 2, 1, 3)
        merged.reshape_dims = (0, 0, width)
        attention = linear(merged.get_output(0), prefix + ".attention.dense", layer_precision)
        if index == cfg["num_hidden_layers"] - 1:
            attention = g.add_sum(
                network,
                attention,
                g.add_constant(network, (1, 1, width), weights[prefix + ".attention.dense_bias"]),
            )
        hidden = g.add_sum(network, hidden, attention)
        inner = g.add_gelu(
            network,
            linear(
                norm(hidden, prefix + ".post_attention_layernorm"),
                prefix + ".mlp.dense_h_to_4h",
                layer_precision,
            ),
        )
        hidden = g.add_sum(
            network, hidden, linear(inner, prefix + ".mlp.dense_4h_to_h", layer_precision)
        )
    hidden = norm(hidden, "final_layer_norm")
    hidden.name = "last_hidden_state"
    network.mark_output(hidden)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("gpt_neox_japanese engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_token_features" or request.backend != "trt":
        raise ValueError("gpt_neox_japanese supports text_to_token_features on TensorRT")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if request.precision not in PRECISIONS or quantization not in (None, "fp8"):
        raise NotImplementedError(
            "gpt_neox_japanese supports fp16 or fp32, and fp8 quantization on fp16"
        )
    if quantization == "fp8" and request.precision != "fp16":
        raise NotImplementedError("gpt_neox_japanese fp8 quantization requires precision fp16")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("gpt_neox_japanese supports one sequence on one GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("gpt_neox_japanese does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("gpt_neox_japanese does not support max_prefill_tokens")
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
            "gpt_neox_japanese does not support image, video, or generation build options"
        )
    cfg = resolve(request.model_dir, request.max_sequence_length)
    import torch

    tensors = torch.load(
        Path(request.model_dir) / "pytorch_model.bin", map_location="cpu", weights_only=True
    )
    weights = {
        key.removeprefix("gpt_neox_japanese."): value.float().numpy()
        for key, value in tensors.items()
        if key.startswith("gpt_neox_japanese.")
    }
    if not weights:
        raise ValueError("gpt_neox_japanese checkpoint has no backbone weights")
    quant = None
    if quantization == "fp8":
        from .quantization import make_quant_context

        quant = make_quant_context(cfg, weights)
    writer.set_header(family="gpt_neox_japanese", task=request.task, backend=request.backend)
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
