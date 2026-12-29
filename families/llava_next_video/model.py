# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLIP frame encoder, spatial pooling and Vicuna causal TensorRT graphs."""

import json
from pathlib import Path
import ml_dtypes  # noqa: F401 -- checkpoint BF16 NumPy registration
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import Graph
from .quantization import QUANTIZATIONS, text_quantization


def vision(g, c, frames=2, debug=False):
    v = c["vision_config"]
    p = "model.vision_tower"
    h = v["hidden_size"]
    size = v["image_size"]
    patch = v["patch_size"]
    grid = size // patch
    pixels = g.n.add_input("pixel_values", trt.float32, (frames, 3, size, size))
    x = g.conv(pixels, p + ".embeddings.patch_embedding", stride=patch)
    x = g.reshape(x, (frames, h, grid * grid), (0, 2, 1))
    cls = np.broadcast_to(g.weight(p + ".embeddings.class_embedding"), (frames, 1, h))
    x = g.cat([g.constant(cls), x], 1)
    x = g.add(x, g.constant(g.weight(p + ".embeddings.position_embedding.weight")[None]))
    x = g.norm(x, p + ".pre_layrnorm", v["layer_norm_eps"])
    if debug:
        g.output(x, "vision_embedding")
    selected = c["vision_feature_layer"]
    selected = selected if selected >= 0 else v["num_hidden_layers"] + 1 + selected
    for i in range(selected):
        b = f"{p}.encoder.layers.{i}"
        y = g.norm(x, b + ".layer_norm1", v["layer_norm_eps"])
        q, k, value = [g.linear(y, b + ".self_attn." + n) for n in ("q_proj", "k_proj", "v_proj")]
        y = g.attention(
            q,
            k,
            value,
            v["num_attention_heads"],
            v["num_attention_heads"],
            h // v["num_attention_heads"],
        )
        x = g.add(x, g.linear(y, b + ".self_attn.out_proj"))
        y = g.norm(x, b + ".layer_norm2", v["layer_norm_eps"])
        y = g.linear(y, b + ".mlp.fc1")
        y = g.mul(y, g.activate(g.mul(y, 1.702), trt.ActivationType.SIGMOID))
        x = g.add(x, g.linear(y, b + ".mlp.fc2"))
        if debug:
            g.output(x, f"vision_layer_{i}")
    x = g.slice(x, (0, 1, 0), (frames, grid * grid, h))
    x = g.transpose(g.reshape(x, (frames, grid, grid, h)), (0, 3, 1, 2))
    stride = c["spatial_pool_stride"]
    pool = g.n.add_pooling_nd(x, trt.PoolingType.AVERAGE, (stride, stride))
    pool.stride_nd = (stride, stride)
    side = grid // stride
    x = g.reshape(g.transpose(pool.get_output(0), (0, 2, 3, 1)), (frames, side * side, h))
    if debug:
        g.output(x, "pooled")
    x = g.linear(
        g.gelu(g.linear(x, "model.multi_modal_projector.linear_1")),
        "model.multi_modal_projector.linear_2",
    )
    g.output(x, "video_features")


def text(g, c, capacity=512, frames=2, debug=False):
    t = c["text_config"]
    p = "model.language_model"
    h = t["hidden_size"]
    heads = t["num_attention_heads"]
    kv = t["num_key_value_heads"]
    dim = h // heads
    v = c["vision_config"]
    count = frames * (v["image_size"] // v["patch_size"] // c["spatial_pool_stride"]) ** 2
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    indices = g.n.add_input("video_indices", trt.int32, (1, capacity))
    last = g.n.add_input("last_index", trt.int32, (1,))
    features = g.n.add_input("video_features", trt.float32, (count, h))
    if g.half:
        table = g.constant(g.half_weight(p + ".embed_tokens.weight"), np.float16)
        x = g.cast(g.n.add_gather(table, ids, 0).get_output(0), trt.float32)
    else:
        x = g.n.add_gather(g.constant(g.weight(p + ".embed_tokens.weight")), ids, 0).get_output(0)
    zero = g.constant([[0]], np.int32)
    gather_indices = g.n.add_elementwise(indices, zero, trt.ElementWiseOperation.MAX).get_output(0)
    video = g.n.add_gather(features, gather_indices, 0).get_output(0)
    mask = g.n.add_elementwise(
        indices, g.constant([[-1]], np.int32), trt.ElementWiseOperation.GREATER
    ).get_output(0)
    x = g.n.add_select(g.reshape(mask, (1, capacity, 1)), video, x).get_output(0)
    rope = t.get("rope_parameters") or dict(
        rope_theta=t.get("rope_theta", 10000), rope_type="default"
    )
    inv = np.float32(1) / (
        np.float32(rope["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    )
    if rope["rope_type"] == "linear":
        inv = inv / np.float32(rope["factor"])
    elif rope["rope_type"] != "default":
        raise ValueError("llava_next_video unsupported rotary scaling")
    angle = np.arange(capacity, dtype=np.float32)[:, None] * inv[None]
    angle = np.tile(angle, (1, 2))[None, :, None]
    cos, sin = g.constant(np.cos(angle)), g.constant(np.sin(angle))
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1))

    def rotate(value, nh):
        value = g.reshape(value, (1, capacity, nh, dim))
        a = g.slice(value, (0, 0, 0, 0), (1, capacity, nh, dim // 2))
        b = g.slice(value, (0, 0, 0, dim // 2), (1, capacity, nh, dim // 2))
        return g.reshape(
            g.add(g.mul(value, cos), g.mul(g.cat([g.mul(b, -1), a], 3), sin)),
            (1, capacity, nh * dim),
        )

    for i in range(t["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        y = g.rms(x, b + ".input_layernorm", t["rms_norm_eps"])
        q = rotate(g.linear(y, b + ".self_attn.q_proj", False), heads)
        k = rotate(g.linear(y, b + ".self_attn.k_proj", False), kv)
        value = g.linear(y, b + ".self_attn.v_proj", False)
        x = g.add(
            x,
            g.linear(
                g.attention(q, k, value, heads, kv, dim, causal), b + ".self_attn.o_proj", False
            ),
        )
        x = g.add(
            x, g.mlp(g.rms(x, b + ".post_attention_layernorm", t["rms_norm_eps"]), b + ".mlp")
        )
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.rms(x, p + ".norm", t["rms_norm_eps"])
    x = g.n.add_gather(x, last, 1).get_output(0)
    # One row: the head keeps FP32 weights and logits in every precision.
    g.output(g.linear(x, "lm_head", False, half=False), "logits")


def compile_engine(
    weights, c, mode, capacity=512, frames=2, debug=False, verbose=False, half=False, quant=None
):
    """``half`` runs the projections as FP16 GEMMs and keeps the embedding table FP16; norms,
    attention, activations, residuals and logits stay FP32. ``quant`` applies to
    the text engine only."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    n = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None and mode == "text":
        quant.configure(options)
    else:
        quant = None
    g = Graph(n, weights, half=half, quant=quant)
    if mode == "vision":
        vision(g, c, frames, debug)
    elif mode == "text":
        text(g, c, capacity, frames, debug)
    else:
        raise ValueError("llava_next_video unknown engine")
    plan = builder.build_serialized_network(n, options)
    if plan is None:
        raise RuntimeError(f"llava_next_video {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    root = Path(root)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    raw = {}
    for name in sorted(set(index.values())):
        if Path(name).name != name:
            raise ValueError("llava_next_video unsafe weight shard")
        for key, value in load_file(str(root / name)).items():
            if key in raw:
                raise ValueError("llava_next_video duplicate checkpoint tensor")
            raw[key] = value
    if raw.keys() != index.keys():
        raise ValueError("llava_next_video checkpoint index mismatch")
    result = {}
    for name, value in raw.items():
        key = name
        if name.startswith("vision_tower.vision_model."):
            key = "model.vision_tower." + name[len("vision_tower.vision_model.") :]
        elif name.startswith("language_model.model."):
            key = "model.language_model." + name[len("language_model.model.") :]
        elif name.startswith("language_model.lm_head."):
            key = "lm_head." + name[len("language_model.lm_head.") :]
        elif name.startswith("multi_modal_projector."):
            key = "model." + name
        elif name == "image_newline":
            key = "model.image_newline"
        if key in result:
            raise ValueError("llava_next_video duplicate normalized tensor")
        result[key] = value
    return result


def tokenizer_model(root):
    from sentencepiece import sentencepiece_model_pb2

    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString((root / "tokenizer.model").read_bytes())
    model.normalizer_spec.name = "identity"
    model.normalizer_spec.precompiled_charsmap = b""
    model.normalizer_spec.add_dummy_prefix = False
    model.normalizer_spec.remove_extra_whitespaces = False
    model.normalizer_spec.escape_whitespaces = False
    return model.SerializeToString()


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("llava_next_video does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("llava_next_video does not support max_prefill_tokens")
    if (
        request.task != "video_text_to_text"
        or request.precision not in ("fp16", "fp32")
        or request.backend != "trt"
    ):
        raise ValueError(
            "llava_next_video requires video_text_to_text, FP16 or FP32 and backend=trt"
        )
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"llava_next_video does not support {name}")
    if request.video_num_frames not in (None, 2):
        raise ValueError("llava_next_video requires exactly two ordered frames")
    if request.image_height not in (None, 336) or request.image_width not in (None, 336):
        raise ValueError("llava_next_video requires 336x336 RGB frames")
    if request.max_sequence_length not in (None, 512):
        raise ValueError("llava_next_video requires a 512-token profile")
    quantization = request.quantization or "none"
    if quantization not in ("none", *QUANTIZATIONS):
        raise ValueError("llava_next_video quantization must be none or fp8")
    if quantization != "none" and request.precision != "fp16":
        raise ValueError("llava_next_video quantization requires precision fp16")
    from transformers import LlavaNextVideoConfig, AutoTokenizer

    root = Path(request.model_dir)
    c = LlavaNextVideoConfig.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "llava_next_video"
        or c["spatial_pool_mode"] != "average"
        or c["spatial_pool_stride"] != 2
        or c["vision_feature_layer"] != -2
        or c["vision_feature_select_strategy"] != "default"
        or c["vision_config"]["image_size"] != 336
        or c["vision_config"]["patch_size"] != 14
        or c["vision_config"]["hidden_act"] != "quick_gelu"
        or c["projector_hidden_act"] != "gelu"
        or c["text_config"]["hidden_act"] != "silu"
        or c["text_config"].get("eos_token_id") != 2
    ):
        raise ValueError("llava_next_video unsupported visual or text topology")
    tokenizer = AutoTokenizer.from_pretrained(
        root, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    description = json.loads(tokenizer.backend_tokenizer.to_str())
    if description["normalizer"] is not None or description["pre_tokenizer"] != {
        "type": "Metaspace",
        "replacement": "▁",
        "prepend_scheme": "first",
        "split": False,
    }:
        raise ValueError("llava_next_video requires the published Metaspace tokenizer")
    template = json.loads((root / "chat_template.json").read_text())["chat_template"]
    probe = tokenizer.apply_chat_template(
        [dict(role="user", content=[dict(type="video"), dict(type="text", text="PROFILE_PROMPT")])],
        chat_template=template,
        tokenize=False,
        add_generation_prompt=True,
    )
    if probe != "USER: <video>\nPROFILE_PROMPT ASSISTANT:":
        raise ValueError("llava_next_video unsupported chat template")
    vc = json.loads((root / "video_preprocessor_config.json").read_text())
    if (
        vc["crop_size"] != {"height": 336, "width": 336}
        or vc["do_sample_frames"]
        or not vc["do_rescale"]
        or not vc["do_normalize"]
        or vc["rescale_factor"] != 1 / 255
    ):
        raise ValueError("llava_next_video unsupported video preprocessing")
    weights = load_weights(root)
    quant = None
    if quantization != "none":
        if c.get("quantization_config") or c["text_config"].get("quantization_config"):
            raise ValueError("llava_next_video checkpoint is already quantized")
        quant = text_quantization(
            c["text_config"], weights["model.language_model.norm.weight"], quantization
        )
    half = request.precision == "fp16"
    writer.set_header(family="llava_next_video", task=request.task, backend=request.backend)
    for mode in ("vision", "text"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(weights, c, mode, verbose=request.verbose, half=half, quant=quant),
        )
    writer.add_bytes("tokenizer.model", tokenizer_model(root))
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=2,
            capacity=512,
            num_frames=2,
            image_size=336,
            video_tokens=288,
            hidden_size=c["text_config"]["hidden_size"],
            vocab_size=c["text_config"]["vocab_size"],
            video_token_id=c["video_token_index"],
            eos_token_id=c["text_config"]["eos_token_id"],
            mean=vc["image_mean"],
            std=vc["image_std"],
        ),
    )
