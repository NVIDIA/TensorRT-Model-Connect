# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct Idefics2 SigLIP, perceiver and causal Mistral TensorRT graphs."""

import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt

from .graph import Graph
from .quantization import QUANTIZATIONS, decoder_quantization


def vision(g, config, size, debug=False):
    c, p = config["vision_config"], "model.vision_model"
    h, heads, patch = c["hidden_size"], c["num_attention_heads"], c["patch_size"]
    side = size // patch
    pixels = g.n.add_input("pixel_values", trt.float32, (1, 3, size, size))
    x = g.conv(pixels, p + ".embeddings.patch_embedding", stride=patch)
    x = g.reshape(x, (1, h, side * side), (0, 2, 1))
    grid = c["image_size"] // patch
    boundaries = np.arange(1 / grid, 1.0, 1 / grid, dtype=np.float64).astype(np.float32)
    fractional = np.arange(side, dtype=np.float32) * np.float32(1 / side)
    buckets = np.searchsorted(boundaries, fractional, side="right")
    positions = (buckets[:, None] * grid + buckets[None, :]).reshape(-1)
    x = g.add(x, g.constant(g.weight(p + ".embeddings.position_embedding.weight")[positions][None]))
    x = g.cast(x, g.dtype)
    if debug:
        g.output(x, "vision_embedding")
    for i in range(c["num_hidden_layers"]):
        b = f"{p}.encoder.layers.{i}"
        y = g.norm(x, b + ".layer_norm1", c["layer_norm_eps"])
        q, k, v = [g.linear(y, b + ".self_attn." + name) for name in ("q_proj", "k_proj", "v_proj")]
        x = g.add(
            x, g.linear(g.attention(q, k, v, heads, heads, h // heads), b + ".self_attn.out_proj")
        )
        y = g.norm(x, b + ".layer_norm2", c["layer_norm_eps"])
        x = g.add(x, g.linear(g.gelu_tanh(g.linear(y, b + ".mlp.fc1")), b + ".mlp.fc2"))
        if debug:
            g.output(x, f"vision_layer_{i}")
    x = g.norm(x, p + ".post_layernorm", c["layer_norm_eps"])
    if debug:
        g.output(x, "vision_hidden")
    x = g.mlp(x, "model.connector.modality_projection")
    if debug:
        g.output(x, "projected")
    c, p = config["perceiver_config"], "model.connector.perceiver_resampler"
    latents = g.param(g.weight(p + ".latents")[None])
    for i in range(c["resampler_depth"]):
        b = f"{p}.layers.{i}"
        query = g.rms(latents, b + ".input_latents_norm", c["rms_norm_eps"])
        context = g.rms(x, b + ".input_context_norm", c["rms_norm_eps"])
        context = g.cat([context, query], 1)
        q = g.linear(query, b + ".self_attn.q_proj", False)
        k, v = [g.linear(context, b + ".self_attn." + n, False) for n in ("k_proj", "v_proj")]
        y = g.attention(
            q, k, v, c["resampler_n_heads"], c["num_key_value_heads"], c["resampler_head_dim"]
        )
        latents = g.add(latents, g.linear(y, b + ".self_attn.o_proj", False))
        latents = g.add(
            latents,
            g.mlp(g.rms(latents, b + ".post_attention_layernorm", c["rms_norm_eps"]), b + ".mlp"),
        )
        if debug:
            g.output(latents, f"perceiver_{i}")
    g.output(g.rms(latents, p + ".norm", c["rms_norm_eps"]), "image_features")


def text(g, config, capacity, debug=False):
    c, p = config["text_config"], "model.text_model"
    h, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dim, image_count = h // heads, 5 * config["perceiver_config"]["resampler_n_latents"]
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    positions = g.n.add_input("image_indices", trt.int32, (1, capacity))
    features = g.n.add_input("image_features", trt.float32, (image_count, h))
    last = g.n.add_input("last_index", trt.int32, (1,))
    x = g.n.add_gather(g.param(g.weight(p + ".embed_tokens.weight")), ids, 0).get_output(0)
    visual = g.n.add_gather(g.cast(features, g.dtype), positions, 0).get_output(0)
    mask = g.n.add_elementwise(
        ids, g.constant([[config["image_token_id"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    mask = g.reshape(mask, (1, capacity, 1))
    x = g.n.add_select(mask, visual, x).get_output(0)
    if debug:
        g.output(x, "text_embedding")
    rope = c.get("rope_parameters") or {"rope_theta": c.get("rope_theta", 10000)}
    inv = 1 / (np.float32(rope["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    angles = np.arange(capacity, dtype=np.float32)[:, None] * inv[None]
    cos = g.constant(np.cos(np.concatenate([angles, angles], -1))[None, :, None])
    sin = g.constant(np.sin(np.concatenate([angles, angles], -1))[None, :, None])
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1))

    def rotate(value, n_heads):
        dtype = value.dtype
        value = g.reshape(g.cast(value, trt.float32), (1, capacity, n_heads, dim))
        first = g.slice(value, (0, 0, 0, 0), (1, capacity, n_heads, dim // 2))
        second = g.slice(value, (0, 0, 0, dim // 2), (1, capacity, n_heads, dim // 2))
        rotated = g.cat([g.mul(second, -1), first], 3)
        rotated = g.add(g.mul(value, cos), g.mul(rotated, sin))
        return g.cast(g.reshape(rotated, (1, capacity, n_heads * dim)), dtype)

    for i in range(c["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        y = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = rotate(g.linear(y, b + ".self_attn.q_proj", False), heads)
        k = rotate(g.linear(y, b + ".self_attn.k_proj", False), kv)
        v = g.linear(y, b + ".self_attn.v_proj", False)
        x = g.add(
            x,
            g.linear(g.attention(q, k, v, heads, kv, dim, causal), b + ".self_attn.o_proj", False),
        )
        y = g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"])
        x = g.add(x, g.mlp(y, b + ".mlp"))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.rms(x, p + ".norm", c["rms_norm_eps"])
    x = g.n.add_gather(x, last, 1).get_output(0)
    g.output(g.linear(x, "lm_head", False, fp32=True), "logits")


PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}


def compile_engine(
    weights,
    config,
    capacity,
    size,
    mode,
    verbose=False,
    debug=False,
    dtype=trt.float32,
    quant=None,
):
    """One plan in ``dtype``; ``quant`` (text plan only) quantizes the decoder projections."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    quant = quant if mode == "text" else None
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, weights, dtype, quant)
    if mode == "vision":
        vision(graph, config, size, debug)
    elif mode == "text":
        text(graph, config, capacity, debug)
    else:
        raise ValueError("idefics2 unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"idefics2 {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    single = root / "model.safetensors"
    if single.is_file():
        return load_file(single)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weights = {}
    for name in sorted(set(index["weight_map"].values())):
        if Path(name).name != name:
            raise ValueError("idefics2 invalid weight shard path")
        for key, value in load_file(root / name).items():
            if key in weights:
                raise ValueError("idefics2 duplicate checkpoint tensor")
            weights[key] = value
    if set(weights) != set(index["weight_map"]):
        raise ValueError("idefics2 checkpoint index does not match its shards")
    return weights


def tokenizer_model(root):
    from sentencepiece import sentencepiece_model_pb2

    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString((root / "tokenizer.model").read_bytes())
    proto.normalizer_spec.name = "identity"
    proto.normalizer_spec.precompiled_charsmap = b""
    proto.normalizer_spec.add_dummy_prefix = False
    proto.normalizer_spec.remove_extra_whitespaces = False
    proto.normalizer_spec.escape_whitespaces = False
    return proto.SerializeToString()


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("idefics2 does not support dynamic_kv_cache")
    if (
        request.task not in {"images_text_to_text", "vision_language_generation"}
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision not in PRECISIONS
    ):
        raise ValueError(
            "idefics2 supports the fp32, fp16 or bf16 image-conditioned generation profile "
            "on TensorRT"
        )
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("idefics2 supports batch one without parallel sharding")
    quantization = request.quantization or "none"
    if quantization not in {"none", *QUANTIZATIONS}:
        raise ValueError("idefics2 quantization must be none, fp8 or nvfp4")
    if quantization != "none" and request.precision not in {"fp16", "bf16"}:
        raise ValueError("idefics2 fp8 and nvfp4 builds need fp16 or bf16 precision")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("idefics2 does not support mixed precision, MTP or video")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("idefics2 does not support max_prefill_tokens")
    if request.image_height not in {None, 378} or request.image_width not in {None, 378}:
        raise ValueError("idefics2 builds the published 378x378 crop profile")
    if request.max_sequence_length not in {None, 512}:
        raise ValueError("idefics2 builds a 512-token text profile")
    from transformers import Idefics2Config

    root = Path(request.model_dir)
    config = Idefics2Config.from_pretrained(root, local_files_only=True).to_dict()
    if (
        config["model_type"] != "idefics2"
        or config["image_token_id"] != 32001
        or config["perceiver_config"]["resampler_n_latents"] != 64
    ):
        raise ValueError("idefics2 unsupported image-token geometry")
    if (
        config["vision_config"]["hidden_act"] != "gelu_pytorch_tanh"
        or config["text_config"]["hidden_act"] != "silu"
    ):
        raise ValueError("idefics2 unsupported activation functions")
    if config["text_config"].get("sliding_window", 4096) < 512:
        raise ValueError("idefics2 profile exceeds its sliding window")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    expected = {
        "do_image_splitting": True,
        "do_resize": True,
        "do_rescale": True,
        "do_normalize": True,
        "image_mean": [0.5] * 3,
        "image_std": [0.5] * 3,
        "size": {"longest_edge": 980, "shortest_edge": 378},
        "resample": 2,
    }
    if any(processor.get(k) != v for k, v in expected.items()):
        raise ValueError("idefics2 unsupported image preprocessing")
    generation = json.loads((root / "generation_config.json").read_text())
    if generation.get("eos_token_id") != [2, 32002] or generation.get("bad_words_ids") != [
        [32000],
        [32001],
    ]:
        raise ValueError("idefics2 unsupported generation stopping or token suppression")
    weights = load_weights(root)
    if quantization != "none" and any(k.endswith(("_scale", ".scales")) for k in weights):
        raise ValueError(
            "idefics2 quantizes the original checkpoint; this one is already quantized"
        )
    quant = None
    if quantization != "none":
        norm = weights["model.text_model.norm.weight"]
        quant = decoder_quantization(config, norm, quantization)
    dtype = PRECISIONS[request.precision]
    writer.set_header(family="idefics2", task=request.task, backend=request.backend)
    writer.add_bytes(
        "vision.plan",
        compile_engine(weights, config, 512, 378, "vision", request.verbose, dtype=dtype),
    )
    writer.add_bytes(
        "text.plan",
        compile_engine(
            weights, config, 512, 378, "text", request.verbose, dtype=dtype, quant=quant
        ),
    )
    writer.add_bytes("tokenizer.model", tokenizer_model(root))
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "capacity": 512,
            "crop_size": 378,
            "hidden_size": config["text_config"]["hidden_size"],
            "vocab_size": config["text_config"]["vocab_size"],
            "image_latents": 64,
            "image_crops": 5,
            "bos_token_id": 1,
            "eos_token_id": 2,
        },
    )
