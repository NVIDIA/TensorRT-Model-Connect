# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLIP vision, latent cross-attention and the causal multimodal text decoder."""

import base64
import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

from .graph import WORK_TYPES, Graph


def sigmoid(g, x):
    return g.activate(x, trt.ActivationType.SIGMOID)


def softmax(g, x, axis):
    layer = g.n.add_softmax(x)
    layer.axes = 1 << axis
    return layer.get_output(0)


def attention(g, query, memory, name, heads, *, mask=None, inner_norm=None, eps=1e-5):
    """Multi-head attention; the scores, mask and Softmax are FP32 in every precision."""
    qlen, hidden = map(int, query.shape[1:])
    klen = int(memory.shape[1])
    q = g.reshape(
        g.linear(query, name + ".q_proj"), (1, qlen, heads, hidden // heads), (0, 2, 1, 3)
    )
    k, v = [
        g.reshape(g.linear(memory, name + suffix), (1, klen, heads, hidden // heads), (0, 2, 1, 3))
        for suffix in (".k_proj", ".v_proj")
    ]
    scores = g.n.add_matrix_multiply(
        q, trt.MatrixOperation.NONE, k, trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    scores = g.mul(g.cast(scores, trt.float32), (hidden // heads) ** -0.5)
    if mask is not None:
        scores = g.add(scores, mask)
    context = g.n.add_matrix_multiply(
        g.cast(softmax(g, scores, 3), g.work), trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE
    ).get_output(0)
    context = g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, qlen, hidden))
    if inner_norm is not None:
        context = g.norm(context, inner_norm, eps)
    return g.linear(context, name + ".out_proj")


def vision_outputs(g, pixels, config):
    c = config["vision_config"]
    p = "vision_model.model"
    hidden, patch, size = c["hidden_size"], c["patch_size"], c["image_size"]
    grid = size // patch
    x = g.conv(pixels, p + ".embeddings.patch_embedding", patch)
    x = g.reshape(x, (1, hidden, grid * grid), (0, 2, 1))
    x = g.cat([g.constant(g.weight(p + ".embeddings.class_embedding").reshape(1, 1, hidden)), x], 1)
    x = g.add(
        x,
        g.constant(
            g.weight(p + ".embeddings.position_embedding.weight").reshape(
                1, grid * grid + 1, hidden
            )
        ),
    )
    x = g.norm(x, p + ".pre_layrnorm", c["layer_norm_eps"])
    outputs = {}
    for i in range(c["num_hidden_layers"]):
        q = p + f".encoder.layers.{i}"
        normed = g.norm(x, q + ".layer_norm1", c["layer_norm_eps"])
        x = g.add(x, attention(g, normed, normed, q + ".self_attn", c["num_attention_heads"]))
        normed = g.norm(x, q + ".layer_norm2", c["layer_norm_eps"])
        y = g.linear(normed, q + ".mlp.fc1")
        y = g.mul(y, sigmoid(g, g.mul(y, 1.702)))
        x = g.add(x, g.linear(y, q + ".mlp.fc2"))
        outputs[f"vision_{i}"] = x
    # The L2 normalization is FP32: the squared sum overflows fp16.
    normalized = g.cast(g.norm(x, p + ".post_layernorm", c["layer_norm_eps"]), trt.float32)
    norm = g.n.add_reduce(
        g.mul(normalized, normalized), trt.ReduceOperation.SUM, 1 << 2, True
    ).get_output(0)
    norm = g.binary(g.unary(norm, trt.UnaryOperation.SQRT), 1e-12, trt.ElementWiseOperation.MAX)
    normalized = g.cast(g.div(normalized, norm), g.work)
    projected = g.linear(normalized, "image_to_text_projection.dense")
    query = g.constant(
        g.weight("image_to_text_projection.latent_query").reshape(
            1, config["latent_query_num"], config["text_config"]["embed_dim"]
        )
    )
    image_embeds = attention(
        g,
        query,
        g.cat([projected, query], 1),
        "image_to_text_projection.x_attn",
        config["text_config"]["attention_heads"],
    )
    outputs.update(vision_hidden=x, vision_normalized=normalized, image_embeds=image_embeds)
    return outputs


def sinusoidal(capacity, hidden, pad):
    half = hidden // 2
    frequencies = np.exp(
        np.arange(half, dtype=np.float32) * np.float32(-math.log(10000) / (half - 1))
    )
    phase = np.arange(capacity + pad + 1, dtype=np.float32)[:, None] * frequencies[None]
    table = np.concatenate([np.sin(phase), np.cos(phase)], axis=1)
    if hidden % 2:
        table = np.pad(table, ((0, 0), (0, 1)))
    table[pad] = 0
    return table


def text_outputs(g, ids, positions, images, last, config, capacity):
    c = config["text_config"]
    p = "text_model.model"
    hidden, latent = c["embed_dim"], config["latent_query_num"]
    embeddings = g.constant(g.weight(p + ".embed_tokens.weight"))
    tokens = g.n.add_gather(embeddings, ids, 0).get_output(0)
    prefix = g.slice(tokens, (0, 0, 0), (1, 2, hidden))
    suffix = g.slice(tokens, (0, latent + 2, 0), (1, capacity - latent - 2, hidden))
    x = g.cat([prefix, g.cast(images, g.work), suffix], 1)
    x = g.mul(x, math.sqrt(hidden))
    table = g.constant(sinusoidal(capacity, hidden, c["pad_token_id"]))
    position_values = g.n.add_gather(table, positions, 0).get_output(0)
    x = g.add(x, position_values)
    causal = np.where(
        np.arange(capacity)[None, :] <= np.arange(capacity)[:, None],
        np.float32(0),
        np.finfo(np.float32).min,
    ).reshape(1, 1, capacity, capacity)
    causal = g.constant(causal, np.float32)
    outputs = {"text_embedding": x}
    for i in range(c["layers"]):
        q = p + f".layers.{i}"
        normed = g.norm(x, q + ".self_attn_layer_norm", c["layer_norm_eps"])
        y = attention(
            g,
            normed,
            normed,
            q + ".self_attn",
            c["attention_heads"],
            mask=causal,
            inner_norm=q + ".self_attn.inner_attn_ln",
            eps=c["layer_norm_eps"],
        )
        x = g.add(x, y)
        normed = g.norm(x, q + ".final_layer_norm", c["layer_norm_eps"])
        y = g.gelu(g.linear(normed, q + ".ffn.fc1"))
        y = g.norm(y, q + ".ffn.ffn_layernorm", c["layer_norm_eps"])
        x = g.add(x, g.linear(y, q + ".ffn.fc2"))
        outputs[f"text_{i}"] = x
    x = g.norm(x, p + ".layer_norm", c["layer_norm_eps"])
    selected = g.n.add_gather(x, last, 1).get_output(0)
    logits = g.linear(selected, p + ".embed_tokens", bias=False)
    outputs.update(text_hidden=x, logits=g.reshape(logits, (1, c["vocab_size"])))
    return outputs


def compile_engine(
    weights, config, capacity, kind, *, debug=False, verbose=False, precision="fp32"
):
    """Serialize the vision or text engine; inputs and outputs are FP32 in every precision."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, weights, precision)
    if kind == "vision":
        size = config["vision_config"]["image_size"]
        pixels = network.add_input("pixel_values", trt.float32, (1, 3, size, size))
        outputs = vision_outputs(graph, graph.cast(pixels, graph.work), config)
        required = "image_embeds"
    else:
        ids = network.add_input("input_ids", trt.int32, (1, capacity))
        positions = network.add_input("position_ids", trt.int32, (1, capacity))
        images = network.add_input(
            "image_embeds",
            trt.float32,
            (1, config["latent_query_num"], config["text_config"]["embed_dim"]),
        )
        last = network.add_input("last_position", trt.int32, (1,))
        outputs = text_outputs(graph, ids, positions, images, last, config, capacity)
        required = "logits"
    for name, value in outputs.items():
        if debug or name == required:
            value = graph.cast(value, trt.float32)
            if debug:
                value = network.add_identity(value).get_output(0)
            value.name = name
            network.mark_output(value)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"KOSMOS-2 {kind} TensorRT engine build failed")
    return bytes(plan)


def tokenizer_models(root, tokenizer):
    """Retain the fast tokenizer's exact normalization and unigram vocabulary."""
    from sentencepiece import sentencepiece_model_pb2

    raw = (root / "sentencepiece.bpe.model").read_bytes()
    normalizer = sentencepiece_model_pb2.ModelProto()
    normalizer.ParseFromString(raw)
    operations = tokenizer["normalizer"]["normalizers"]
    if (
        tokenizer["model"]["type"] != "Unigram"
        or operations[0]["type"] != "Precompiled"
        or operations[1] != {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
    ):
        raise ValueError("unsupported KOSMOS-2 tokenizer normalization")
    spec = normalizer.normalizer_spec
    spec.precompiled_charsmap = base64.b64decode(
        operations[0]["precompiled_charsmap"], validate=True
    )
    spec.add_dummy_prefix = False
    spec.remove_extra_whitespaces = False
    spec.escape_whitespaces = False
    encoder = sentencepiece_model_pb2.ModelProto()
    encoder.ParseFromString(raw)
    encoder.normalizer_spec.name = "identity"
    encoder.normalizer_spec.precompiled_charsmap = b""
    encoder.normalizer_spec.add_dummy_prefix = False
    encoder.normalizer_spec.remove_extra_whitespaces = False
    encoder.normalizer_spec.escape_whitespaces = False
    return normalizer.SerializeToString(), encoder.SerializeToString()


def validate(config, processor):
    c, v = config["text_config"], config["vision_config"]
    if (
        config.get("model_type") != "kosmos-2"
        or c.get("add_cross_attention")
        or not c.get("scale_embedding")
        or not c.get("tie_word_embeddings")
        or c.get("activation_function") != "gelu"
        or v.get("hidden_act") != "quick_gelu"
    ):
        raise ValueError("unsupported KOSMOS-2 encoder or text topology")
    if (
        v.get("image_size") != 224
        or config.get("latent_query_num") != 64
        or c.get("pad_token_id") != 1
        or c.get("bos_token_id") != 0
        or c.get("eos_token_id") != 2
    ):
        raise ValueError("unsupported KOSMOS-2 image or token geometry")
    expected = {
        "use_square_size": True,
        "do_resize": True,
        "do_center_crop": True,
        "do_normalize": True,
        "do_rescale": True,
        "size": {"shortest_edge": 224},
        "crop_size": {"height": 224, "width": 224},
        "resample": 3,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    if any(processor.get(k) != value for k, value in expected.items()) or not math.isclose(
        processor.get("rescale_factor", 0), 1 / 255, rel_tol=1e-12
    ):
        raise ValueError("unsupported KOSMOS-2 image preprocessing")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("kosmos2 does not support dynamic_kv_cache")
    if (
        request.task != "vision_language_generation"
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision not in WORK_TYPES
    ):
        raise ValueError("kosmos2 supports fp16 and FP32 vision_language_generation on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("kosmos2 supports batch one without parallel sharding")
    if (
        request.quantization not in {None, "none"}
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("kosmos2 does not support quantization, mixed precision, MTP or video")
    if request.image_height not in {None, 224} or request.image_width not in {None, 224}:
        raise ValueError("kosmos2 builds the published 224x224 image profile")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    processor = json.loads((root / "preprocessor_config.json").read_text())
    validate(config, processor)
    capacity = request.max_sequence_length or 256
    if capacity < 80 or capacity > config["text_config"]["max_position_embeddings"]:
        raise ValueError(
            "kosmos2 sequence capacity must cover its image prefix and fit positional embeddings"
        )
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    normalizer, encoder = tokenizer_models(root, tokenizer)
    weights = load_file(root / "model.safetensors")
    writer.set_header(family="kosmos2", task=request.task, backend=request.backend)
    for kind in ("vision", "text"):
        plan = compile_engine(
            weights, config, capacity, kind, verbose=request.verbose, precision=request.precision
        )
        writer.add_bytes(f"{kind}.plan", plan)
    writer.add_bytes("normalizer.model", normalizer)
    writer.add_bytes("tokenizer.model", encoder)
    writer.add_json("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "capacity": capacity,
            "latent_queries": config["latent_query_num"],
            "hidden_size": config["text_config"]["embed_dim"],
            "vocab_size": config["text_config"]["vocab_size"],
            "processor": processor,
        },
    )
