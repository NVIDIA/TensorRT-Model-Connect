# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the two strongly typed MetaCLIP 2 encoders.

The encoders run in the work precision: float16 (the default) or float32. The engine
inputs and the projected embeddings stay float32 at both precisions, and the layer-norm
statistics, the pooled row and the output projections are float32 at both.
"""

import math
from pathlib import Path

import numpy as np
import tensorrt as trt
from safetensors import safe_open

from .config import f32, image_normalization, integer, load_json, tokenizer_data, tower

# Encoder work type per build precision.
WORK_DTYPES = {"fp16": np.float16, "fp32": np.float32}


class Weights:
    def __init__(self, source):
        self.source = source

    def read(self, name, shape):
        view = self.source.get_slice(name)
        if tuple(view.get_shape()) != shape or view.get_dtype() != "F32":
            raise ValueError(f"MetaCLIP 2 tensor {name} must have shape {shape} and dtype F32")
        value = self.source.get_tensor(name)
        if not np.isfinite(value).all():
            raise ValueError(f"MetaCLIP 2 tensor {name} must be finite")
        return value


def _numpy_type(tensor):
    return np.float16 if tensor.dtype == trt.float16 else np.float32


def constant(network, value, dtype=np.float32):
    data = np.ascontiguousarray(value, dtype=dtype)
    return network.add_constant(data.shape, data).get_output(0)


def cast(network, source, kind):
    if source.dtype == kind:
        return source
    return network.add_cast(source, kind).get_output(0)


def binary(network, op, left, right):
    return network.add_elementwise(left, right, op).get_output(0)


def norm(network, source, weights, name, width, epsilon):
    """Layer norm with float32 statistics; the output keeps the type of ``source``."""
    original = source.dtype
    source = cast(network, source, trt.float32)
    gamma = constant(network, weights.read(name + ".weight", (width,))[None, :])
    beta = constant(network, weights.read(name + ".bias", (width,))[None, :])
    layer = network.add_normalization_v2(source, gamma, beta, 1 << 1)
    layer.epsilon = epsilon
    return cast(network, layer.get_output(0), original)


def linear(network, source, weights, name, width, *, bias=True):
    """``source @ weight.T + bias`` in the type of ``source``."""
    dtype = _numpy_type(source)
    incoming = int(source.shape[-1])
    weight = constant(network, weights.read(name + ".weight", (width, incoming)), dtype)
    projected = network.add_matrix_multiply(
        source, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    if not bias:
        return projected
    offset = constant(network, weights.read(name + ".bias", (width,))[None, :], dtype)
    return binary(network, trt.ElementWiseOperation.SUM, projected, offset)


def attention(network, state, weights, name, cfg, mask):
    length = int(state.shape[0])
    head_dim = cfg.width // cfg.heads
    dtype = _numpy_type(state)

    def projection(key):
        rows = linear(network, state, weights, f"{name}.{key}_proj", cfg.width)
        heads = network.add_shuffle(rows)
        heads.reshape_dims = (length, cfg.heads, head_dim)
        heads.second_transpose = (1, 0, 2)
        return heads.get_output(0)

    factor = constant(network, np.full((1, 1, 1), head_dim**-0.5), dtype)
    query = binary(network, trt.ElementWiseOperation.PROD, projection("q"), factor)
    scores = network.add_matrix_multiply(
        query, trt.MatrixOperation.NONE, projection("k"), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    if mask is not None:
        scores = binary(network, trt.ElementWiseOperation.SUM, scores, mask)
    probabilities = network.add_softmax(scores)
    probabilities.axes = 1 << 2
    values = network.add_matrix_multiply(
        probabilities.get_output(0),
        trt.MatrixOperation.NONE,
        projection("v"),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    joined = network.add_shuffle(values)
    joined.first_transpose = (1, 0, 2)
    joined.reshape_dims = (length, cfg.width)
    return linear(network, joined.get_output(0), weights, name + ".out_proj", cfg.width)


def encode(network, state, weights, prefix, cfg, mask=None):
    for index in range(cfg.layers):
        base = f"{prefix}.encoder.layers.{index}"
        normalized = norm(network, state, weights, base + ".layer_norm1", cfg.width, cfg.epsilon)
        attended = attention(network, normalized, weights, base + ".self_attn", cfg, mask)
        state = binary(network, trt.ElementWiseOperation.SUM, state, attended)

        normalized = norm(network, state, weights, base + ".layer_norm2", cfg.width, cfg.epsilon)
        hidden = linear(network, normalized, weights, base + ".mlp.fc1", cfg.intermediate)
        hidden = network.add_activation(hidden, trt.ActivationType.GELU_ERF).get_output(0)
        updated = linear(network, hidden, weights, base + ".mlp.fc2", cfg.width)
        state = binary(network, trt.ElementWiseOperation.SUM, state, updated)
    return state


def text_output(network, weights, cfg, length, positions, vocab, projection, dtype=np.float32):
    ids = network.add_input("input_ids", trt.int32, (length,))
    eos = network.add_input("eos_index", trt.int32, (1,))
    token_table = constant(
        network,
        weights.read("text_model.embeddings.token_embedding.weight", (vocab, cfg.width)),
        dtype,
    )
    token_rows = network.add_gather(token_table, ids, axis=0).get_output(0)
    position_table = weights.read(
        "text_model.embeddings.position_embedding.weight", (positions, cfg.width)
    )
    hidden = binary(
        network,
        trt.ElementWiseOperation.SUM,
        token_rows,
        constant(network, position_table[:length], dtype),
    )
    mask = np.zeros((1, length, length), dtype=np.float32)
    mask[0][np.triu_indices(length, 1)] = -np.inf
    hidden = encode(network, hidden, weights, "text_model", cfg, constant(network, mask, dtype))
    pooled = network.add_gather(hidden, eos, axis=0).get_output(0)
    pooled = cast(network, pooled, trt.float32)
    pooled = norm(network, pooled, weights, "text_model.final_layer_norm", cfg.width, cfg.epsilon)
    return linear(network, pooled, weights, "text_projection", projection, bias=False)


def vision_output(network, weights, cfg, size, patch, projection, dtype=np.float32):
    pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
    kernel = weights.read(
        "vision_model.embeddings.patch_embedding.weight", (cfg.width, 3, patch, patch)
    )
    work = trt.float16 if dtype == np.float16 else trt.float32
    conv = network.add_convolution_nd(
        cast(network, pixels, work),
        cfg.width,
        (patch, patch),
        trt.Weights(np.ascontiguousarray(kernel, dtype=dtype)),
    )
    conv.stride_nd = (patch, patch)
    patches = (size // patch) ** 2
    rows = network.add_shuffle(conv.get_output(0))
    rows.reshape_dims = (cfg.width, patches)
    rows.second_transpose = (1, 0)
    cls = weights.read("vision_model.embeddings.class_embedding", (cfg.width,))
    concat = network.add_concatenation([constant(network, cls[None, :], dtype), rows.get_output(0)])
    concat.axis = 0
    positions = weights.read(
        "vision_model.embeddings.position_embedding.weight", (patches + 1, cfg.width)
    )
    hidden = binary(
        network,
        trt.ElementWiseOperation.SUM,
        concat.get_output(0),
        constant(network, positions, dtype),
    )
    hidden = norm(network, hidden, weights, "vision_model.pre_layrnorm", cfg.width, cfg.epsilon)
    hidden = encode(network, hidden, weights, "vision_model", cfg)
    pooled = network.add_slice(hidden, (0, 0), (1, cfg.width), (1, 1)).get_output(0)
    pooled = cast(network, pooled, trt.float32)
    pooled = norm(network, pooled, weights, "vision_model.post_layernorm", cfg.width, cfg.epsilon)
    return linear(network, pooled, weights, "visual_projection", projection, bias=False)


def serialize(verbose, name, make_output):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    output = make_output(network)
    output.name = name
    network.mark_output(output)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"MetaCLIP 2 could not build {name}")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("metaclip_2 does not support dynamic_kv_cache")
    if (
        request.task != "text_image_to_relevance"
        or request.backend != "trt"
        or request.precision not in WORK_DTYPES
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.fp32_layers
        or request.quantization not in (None, "none")
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise ValueError(
            "MetaCLIP 2 supports unquantized, batch-one fp16 or fp32 TensorRT relevance"
        )
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("metaclip_2 does not support max_prefill_tokens")
    dtype = WORK_DTYPES[request.precision]
    root = Path(request.model_dir)
    model = load_json(root / "config.json")
    projection = integer(model, "projection_dim", 1, 4096)
    text, vision = model["text_config"], model["vision_config"]
    text_cfg, vision_cfg = tower(text, "text", projection), tower(vision, "vision", projection)
    positions = integer(text, "max_position_embeddings", 2, 77)
    length = positions if request.max_sequence_length is None else request.max_sequence_length
    if not 2 <= length <= positions or integer(text, "eos_token_id", 2, 2) != 2:
        raise ValueError("invalid MetaCLIP 2 sequence length or EOS")
    vocab = integer(text, "vocab_size", 901629, 901629)
    size = integer(vision, "image_size", 16, 512)
    patch = integer(vision, "patch_size", 16, size)
    if (
        size % patch
        or integer(vision, "num_channels", 3, 3) != 3
        or any(shape not in (None, size) for shape in (request.image_height, request.image_width))
    ):
        raise ValueError("image size must match the MetaCLIP 2 patch grid")
    mean, std = image_normalization(load_json(root / "preprocessor_config.json"), size)
    tokenizer = tokenizer_data(root / "tokenizer.json", vocab)
    writer.set_header(family="metaclip_2", task=request.task, backend=request.backend)
    with safe_open(root / "model.safetensors", framework="numpy") as handle:
        weights = Weights(handle)
        log_scale = float(weights.read("logit_scale", ()))
        try:
            scale = f32(math.exp(log_scale), "logit_scale")
        except OverflowError as error:
            raise ValueError("logit_scale must be finite") from error
        if scale <= 0:
            raise ValueError("logit_scale must be positive")
        writer.add_bytes(
            "vision.plan",
            serialize(
                request.verbose,
                "image_embeds",
                lambda net: vision_output(net, weights, vision_cfg, size, patch, projection, dtype),
            ),
        )
        writer.add_bytes(
            "text.plan",
            serialize(
                request.verbose,
                "text_embeds",
                lambda net: text_output(
                    net, weights, text_cfg, length, positions, vocab, projection, dtype
                ),
            ),
        )
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "image_size": size,
            "image_mean": mean,
            "image_std": std,
            "max_text_len": length,
            "projection_dim": projection,
            "logit_scale": scale,
        },
    )
