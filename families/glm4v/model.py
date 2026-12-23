# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Family-owned GLM-4.1V image encoder and partially rotary causal decoder."""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

from .graph import Graph
from .quantization import QUANTIZATIONS, text_quantization


def coordinates(side, merge):
    y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    return [
        a.reshape(side // merge, merge, side // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
        for a in (y, x)
    ]


def interpolated_positions(weight, side, ys, xs):
    """Bicubic border sampling of fixed learned positions at half-pixel centers."""
    original = int(np.sqrt(weight.shape[0]))
    table = weight.reshape(original, original, -1)
    points = (np.arange(side, dtype=np.float32) + np.float32(0.5)) / np.float32(side)
    points = (points * np.float32(2) - np.float32(1) + np.float32(1)) * np.float32(
        original / 2
    ) - np.float32(0.5)
    start = np.floor(points).astype(np.int32)
    fraction = points - start

    def cubic1(t):
        return ((np.float32(1.25) * t - np.float32(2.25)) * t) * t + np.float32(1)

    def cubic2(t):
        return ((np.float32(-0.75) * t + np.float32(3.75)) * t - np.float32(6)) * t + np.float32(3)

    coeff = np.stack(
        [cubic2(fraction + 1), cubic1(fraction), cubic1(1 - fraction), cubic2(2 - fraction)], 1
    ).astype(np.float32)
    output = np.zeros((side, side, weight.shape[1]), np.float32)
    for row in range(side):
        for col in range(side):
            vertical = []
            for j in range(4):
                iy = np.clip(start[row] + j - 1, 0, original - 1)
                ix = np.clip(start[col] + np.arange(4) - 1, 0, original - 1)
                v = table[iy, ix]
                horizontal = (
                    (v[0] * coeff[col, 0] + v[1] * coeff[col, 1]) + v[2] * coeff[col, 2]
                ) + v[3] * coeff[col, 3]
                vertical.append(horizontal * coeff[row, j])
            output[row, col] = ((vertical[0] + vertical[1]) + vertical[2]) + vertical[3]
    return output[ys, xs][None]


def vision(g, config, size, debug):
    c, p = config["vision_config"], "model.visual"
    h, heads = c["hidden_size"], c["num_heads"]
    patch, temporal, merge = c["patch_size"], c["temporal_patch_size"], c["spatial_merge_size"]
    side, dim = size // patch, h // heads
    count = side * side
    pixels = g.n.add_input(
        "pixel_values", trt.float32, (count, c.get("in_channels", 3) * temporal * patch * patch)
    )
    pixels = g.cast(pixels, g.work)
    w = g.weight(p + ".patch_embed.proj.weight").reshape(h, -1)
    x = g.n.add_matrix_multiply(
        pixels, trt.MatrixOperation.NONE, g.constant(w), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    x = g.add(x, g.constant(g.weight(p + ".patch_embed.proj.bias")[None]))
    x = g.reshape(x, (1, count, h))
    x = g.rms(x, p + ".post_conv_layernorm", c["rms_norm_eps"])
    ys, xs = coordinates(side, merge)
    positions = interpolated_positions(
        g.weight(p + ".embeddings.position_embedding.weight"), side, ys, xs
    )
    x = g.add(x, g.constant(positions))
    if debug:
        g.output(x, "vision_embedding")
    inv = 1 / (np.float32(10000) ** (np.arange(0, dim // 2, 2, dtype=np.float32) / (dim // 2)))
    freqs = np.concatenate([ys[:, None] * inv[None], xs[:, None] * inv[None]], -1).astype(
        np.float32
    )
    angles = np.concatenate([freqs, freqs], -1)[None, :, None]
    cos, sin = g.constant(np.cos(angles)), g.constant(np.sin(angles))

    def rotate(q):
        q = g.reshape(q, (1, count, heads, dim))
        first = g.slice(q, (0, 0, 0, 0), (1, count, heads, dim // 2))
        second = g.slice(q, (0, 0, 0, dim // 2), (1, count, heads, dim // 2))
        return g.reshape(
            g.add(g.mul(q, cos), g.mul(g.cat([g.mul(second, -1), first], 3), sin)), (1, count, h)
        )

    for i in range(c["depth"]):
        b = f"{p}.blocks.{i}"
        qkv = g.linear(
            g.rms(x, b + ".norm1", c["rms_norm_eps"]), b + ".attn.qkv", c["attention_bias"]
        )
        q, k, v = [g.slice(qkv, (0, 0, j * h), (1, count, h)) for j in range(3)]
        out = g.attention(rotate(q), rotate(k), v, heads, heads, dim)
        x = g.add(x, g.linear(out, b + ".attn.proj", False))
        x = g.add(x, g.mlp(g.rms(x, b + ".norm2", c["rms_norm_eps"]), b + ".mlp"))
        if debug:
            g.output(x, f"vision_layer_{i}")
    x = g.rms(x, p + ".post_layernorm", c["rms_norm_eps"])
    x = g.reshape(x, (count // (merge * merge), merge * merge, h), (0, 2, 1))
    x = g.reshape(x, (1, count // (merge * merge), h * merge * merge))
    w = g.weight(p + ".downsample.weight").reshape(c["out_hidden_size"], -1)
    x = g.n.add_matrix_multiply(
        x, trt.MatrixOperation.NONE, g.constant(w[None]), trt.MatrixOperation.TRANSPOSE
    ).get_output(0)
    x = g.add(x, g.constant(g.weight(p + ".downsample.bias")[None, None]))
    if debug:
        g.output(x, "downsampled")
    x = g.linear(x, p + ".merger.proj", False)
    x = g.gelu(g.norm(x, p + ".merger.post_projection_norm", 1e-5))
    g.output(g.mlp(x, p + ".merger"), "image_features")


def text(g, config, capacity, size, debug):
    c, p = config["text_config"], "model.language_model"
    h, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dim = h // heads
    grid = (
        size
        // config["vision_config"]["patch_size"]
        // config["vision_config"]["spatial_merge_size"]
    )
    count = grid * grid
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    indices = g.n.add_input("image_indices", trt.int32, (1, capacity))
    position_ids = g.n.add_input("position_ids", trt.int32, (3, capacity))
    features = g.cast(g.n.add_input("image_features", trt.float32, (1, count, h)), g.work)
    last = g.n.add_input("last_index", trt.int32, (1,))
    embedded = g.n.add_gather(g.constant(g.weight(p + ".embed_tokens.weight")), ids, 0).get_output(
        0
    )
    visual = g.n.add_gather(g.reshape(features, (count, h)), indices, 0).get_output(0)
    mask = g.n.add_elementwise(
        ids, g.constant([[config["image_token_id"]]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    x = g.n.add_select(g.reshape(mask, (1, capacity, 1)), visual, embedded).get_output(0)
    if debug:
        g.output(x, "text_embedding")
    rope = c["rope_parameters"]
    rot = int(dim * rope["partial_rotary_factor"])
    inv = 1 / (np.float32(rope["rope_theta"]) ** (np.arange(0, rot, 2, dtype=np.float32) / rot))
    sections = rope["mrope_section"]
    offset, cos_parts, sin_parts = 0, [], []
    for i, length in enumerate(sections):
        positions = g.slice(position_ids, (i % 3, 0), (1, capacity))
        angles = (
            np.arange(capacity, dtype=np.float32)[:, None] * inv[None, offset : offset + length]
        )
        cos_parts.append(g.n.add_gather(g.constant(np.cos(angles)), positions, 0).get_output(0))
        sin_parts.append(g.n.add_gather(g.constant(np.sin(angles)), positions, 0).get_output(0))
        offset += length
    if offset != rot // 2:
        raise ValueError("glm4v rotary sections do not cover the rotary dimensions")

    def interleave(parts):
        values = g.reshape(g.cat(parts, 2), (1, capacity, rot // 2, 1))
        values = g.n.add_slice(
            values, (0, 0, 0, 0), (1, capacity, rot // 2, 2), (1, 1, 1, 0)
        ).get_output(0)
        return g.reshape(values, (1, capacity, 1, rot))

    cos, sin = interleave(cos_parts), interleave(sin_parts)
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1), None)

    def rotate(q, n_heads):
        q = g.reshape(q, (1, capacity, n_heads, dim))
        active = g.slice(q, (0, 0, 0, 0), (1, capacity, n_heads, rot))
        pairs = g.reshape(active, (1, capacity, n_heads, rot // 2, 2))
        even = g.slice(pairs, (0, 0, 0, 0, 0), (1, capacity, n_heads, rot // 2, 1))
        odd = g.slice(pairs, (0, 0, 0, 0, 1), (1, capacity, n_heads, rot // 2, 1))
        rotated = g.reshape(g.cat([g.mul(odd, -1), even], 4), (1, capacity, n_heads, rot))
        active = g.add(g.mul(active, cos), g.mul(rotated, sin))
        if rot != dim:
            active = g.cat(
                [active, g.slice(q, (0, 0, 0, rot), (1, capacity, n_heads, dim - rot))], 3
            )
        return g.reshape(active, (1, capacity, n_heads * dim))

    for i in range(c["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        key = f"layer.{i}."
        normed = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = rotate(g.linear(normed, b + ".self_attn.q_proj", key=key + "w_q"), heads)
        k = rotate(g.linear(normed, b + ".self_attn.k_proj", key=key + "w_k"), kv)
        v = g.linear(normed, b + ".self_attn.v_proj", key=key + "w_v")
        y = g.attention(q, k, v, heads, kv, dim, causal)
        y = g.linear(y, b + ".self_attn.o_proj", False, key + "w_o")
        x = g.add(x, g.rms(y, b + ".post_self_attn_layernorm", c["rms_norm_eps"]))
        y = g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"])
        gate_up = g.linear(y, b + ".mlp.gate_up_proj", False, key + "w_gate_up")
        inter = c["intermediate_size"]
        gate = g.slice(gate_up, (0, 0, 0), (1, capacity, inter))
        up = g.slice(gate_up, (0, 0, inter), (1, capacity, inter))
        y = g.linear(g.mul(g.silu(gate), up), b + ".mlp.down_proj", False, key + "w_down")
        x = g.add(x, g.rms(y, b + ".post_mlp_layernorm", c["rms_norm_eps"]))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.rms(x, p + ".norm", c["rms_norm_eps"])
    x = g.n.add_gather(x, last, 1).get_output(0)
    g.output(g.linear(x, "lm_head", False), "logits")


def compile_engine(
    weights,
    config,
    capacity,
    size,
    mode,
    verbose=False,
    debug=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    # The graph keeps the constant buffers alive until the plan is serialized.
    graph = Graph(network, weights, precision, quant if mode == "text" else None)
    if mode == "vision":
        vision(graph, config, size, debug)
    elif mode == "text":
        if quant is not None:
            quant.configure(options)
        text(graph, config, capacity, size, debug)
    else:
        raise ValueError("glm4v unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"glm4v {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weights = {}
    for shard in sorted(set(index["weight_map"].values())):
        if Path(shard).name != shard:
            raise ValueError("glm4v invalid weight shard path")
        with safe_open(root / shard, framework="pt", device="cpu") as source:
            for name in source.keys():
                if name in weights:
                    raise ValueError("glm4v duplicate checkpoint tensor")
                weights[name] = source.get_tensor(name).float().numpy()
    if set(weights) != set(index["weight_map"]):
        raise ValueError("glm4v checkpoint index does not match its shards")
    return weights


def runtime_tokenizer(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "example"}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if (
        rendered
        != "[gMASK]<sop><|user|>\n<|begin_of_image|><|image|><|end_of_image|>example<|assistant|>\n"
    ):
        raise ValueError("glm4v unsupported chat template")
    # Image, video and reasoning markers are added by tokenizer_config.json.
    return json.loads(tokenizer.backend_tokenizer.to_str())


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("glm4v does not support dynamic_kv_cache")
    if (
        request.task != "images_text_to_text"
        or request.backend not in {"trt", "trt_rtx"}
        or request.precision not in {"bf16", "fp32"}
    ):
        raise ValueError("glm4v supports bf16 and FP32 images_text_to_text on TensorRT")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise ValueError("glm4v supports batch one without parallel sharding")
    if (
        request.fp32_layers
        or request.mtp_seq_len is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("glm4v does not support mixed precision, MTP or video")
    quantization = None if request.quantization in {None, "none"} else request.quantization
    if quantization not in {None, *QUANTIZATIONS}:
        raise ValueError(f"glm4v quantization must be none or fp8, not {quantization!r}")
    if quantization is not None and request.precision != "bf16":
        raise ValueError("glm4v quantization requires --precision bf16")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("glm4v does not support max_prefill_tokens")
    if request.image_height not in {None, 224} or request.image_width not in {None, 224}:
        raise ValueError("glm4v builds a 224x224 image profile")
    if request.max_sequence_length not in {None, 256}:
        raise ValueError("glm4v builds a 256-token text profile")
    from transformers import Glm4vConfig

    root = Path(request.model_dir)
    config = Glm4vConfig.from_pretrained(root, local_files_only=True).to_dict()
    if config["model_type"] != "glm4v" or config["image_token_id"] != 151343:
        raise ValueError("glm4v unsupported image-token geometry")
    c, v = config["text_config"], config["vision_config"]
    if (
        c["hidden_act"] != "silu"
        or v["hidden_act"] != "silu"
        or c["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("glm4v unsupported activations or rotary scaling")
    if v["patch_size"] != 14 or v["spatial_merge_size"] != 2 or v["temporal_patch_size"] != 2:
        raise ValueError("glm4v unsupported patch geometry")
    generation = json.loads((root / "generation_config.json").read_text())
    if generation["eos_token_id"] != [151329, 151336, 151338, 151348]:
        raise ValueError("glm4v unsupported EOS configuration")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    expected = {
        "patch_size": 14,
        "temporal_patch_size": 2,
        "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    if any(processor.get(k) != v for k, v in expected.items()) or not all(
        processor.get(k, True) for k in ("do_resize", "do_rescale", "do_normalize")
    ):
        raise ValueError("glm4v unsupported image preprocessing")
    if processor.get("resample", 3) != 3 or processor.get("rescale_factor", 1 / 255) != 1 / 255:
        raise ValueError("glm4v unsupported resize or rescaling")
    weights = load_weights(root)
    quant = None
    if quantization is not None:
        norm = weights["model.language_model.norm.weight"]
        quant = text_quantization(config, norm, quantization)
    writer.set_header(family="glm4v", task=request.task, backend=request.backend)
    for mode in ("vision", "text"):
        plan = compile_engine(
            weights,
            config,
            256,
            224,
            mode,
            request.verbose,
            precision=request.precision,
            quant=quant if mode == "text" else None,
        )
        writer.add_bytes(f"{mode}.plan", plan)
        del plan
    writer.add_json("tokenizer.json", runtime_tokenizer(root))
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 1,
            "capacity": 256,
            "image_size": 224,
            "hidden_size": c["hidden_size"],
            "vocab_size": c["vocab_size"],
            "image_latents": 64,
            "eos_token_ids": generation["eos_token_id"],
        },
    )
