# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ColQwen2 Qwen2-VL vision, causal decoder and normalized token projections."""

from pathlib import Path

import ml_dtypes  # noqa: F401 -- BF16 checkpoint NumPy registration
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import Graph
from .quantization import make_quant_context


def rotate(g, x, cos, sin, tokens, heads, dim):
    x = g.reshape(x, (1, tokens, heads, dim))
    a = g.slice(x, (0, 0, 0, 0), (1, tokens, heads, dim // 2))
    b = g.slice(x, (0, 0, 0, dim // 2), (1, tokens, heads, dim // 2))
    return g.reshape(
        g.add(g.mul(x, cos), g.mul(g.cat([g.mul(b, -1), a], 3), sin)), (1, tokens, heads * dim)
    )


def vision(g, config, image_size, debug=False):
    c = config["vlm_config"]["vision_config"]
    p = "vlm.visual"
    grid = image_size // c["patch_size"]
    count = grid * grid
    h, heads = c["embed_dim"], c["num_heads"]
    dim = h // heads
    merge = c["spatial_merge_size"]
    pixels = g.n.add_input(
        "pixel_values", trt.float32, (count, 3 * c["temporal_patch_size"] * c["patch_size"] ** 2)
    )
    pixels = g.cast(pixels, g.dtype)
    # Processor vectors flatten C,T,H,W within each spatial patch.
    patch_size = c["patch_size"]
    patches = g.reshape(pixels, (count, 3, c["temporal_patch_size"], patch_size, patch_size))
    kernel = g.work(g.weight(p + ".patch_embed.proj.weight"))
    convolution = g.n.add_convolution_nd(
        patches,
        h,
        (c["temporal_patch_size"], patch_size, patch_size),
        trt.Weights(),
        trt.Weights(),
    )
    convolution.set_input(1, kernel)
    convolution.stride_nd = (c["temporal_patch_size"], patch_size, patch_size)
    x = convolution.get_output(0)
    x = g.reshape(x, (1, count, h))
    if debug:
        g.output(x, "patch_embedding")
    coords = np.stack(np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij"), -1)
    coords = (
        coords.reshape(grid // merge, merge, grid // merge, merge, 2)
        .transpose(0, 2, 1, 3, 4)
        .reshape(count, 2)
    )
    inv = 1 / (np.float32(10000) ** (np.arange(0, dim // 2, 2, dtype=np.float32) / (dim // 2)))
    angles = (coords[:, :, None].astype(np.float32) * inv).reshape(count, dim // 2)
    angles = np.tile(angles, (1, 2))[None, :, None]
    cos, sin = g.work(np.cos(angles)), g.work(np.sin(angles))
    for i in range(c["depth"]):
        b = f"{p}.blocks.{i}"
        y = g.norm(x, b + ".norm1", 1e-6)
        qkv = g.linear(y, b + ".attn.qkv")
        q, k, v = [g.slice(qkv, (0, 0, j * h), (1, count, h)) for j in range(3)]
        q, k = [rotate(g, t, cos, sin, count, heads, dim) for t in (q, k)]
        x = g.add(x, g.linear(g.attention(q, k, v, heads, heads, dim), b + ".attn.proj"))
        y = g.norm(x, b + ".norm2", 1e-6)
        y = g.linear(y, b + ".mlp.fc1")
        y = g.mul(y, g.activate(g.mul(y, 1.702), trt.ActivationType.SIGMOID))
        x = g.add(x, g.linear(y, b + ".mlp.fc2"))
        if debug:
            g.output(g.cast(x, trt.float32), f"vision_layer_{i}")
    x = g.norm(x, p + ".merger.ln_q", 1e-6)
    x = g.reshape(x, (1, count // (merge * merge), h * merge * merge))
    x = g.linear(g.gelu(g.linear(x, p + ".merger.mlp.0")), p + ".merger.mlp.2")
    g.output(g.cast(x, trt.float32), "image_features")


def text(g, config, capacity, image_size, debug=False):
    c = config["vlm_config"]["text_config"]
    p = "vlm.language_model"
    h, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dim = h // heads
    vc = config["vlm_config"]["vision_config"]
    count = (image_size // vc["patch_size"] // vc["spatial_merge_size"]) ** 2
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    indices = g.n.add_input("image_indices", trt.int32, (1, capacity))
    features = g.n.add_input("image_features", trt.float32, (count, h))
    observed = g.n.add_input("attention_mask", trt.float32, (1, capacity))
    x = g.n.add_gather(g.work(g.weight(p + ".embed_tokens.weight")), ids, 0).get_output(0)
    image = g.n.add_gather(g.cast(features, g.dtype), indices, 0).get_output(0)
    mask = g.n.add_elementwise(
        ids,
        g.constant([[config["vlm_config"]["image_token_id"]]], np.int32),
        trt.ElementWiseOperation.EQUAL,
    ).get_output(0)
    x = g.n.add_select(g.reshape(mask, (1, capacity, 1)), image, x).get_output(0)
    # The published ColQwen2 forward supplies inputs_embeds to Qwen2-VL and
    # forwards no multimodal layout, so its default positions are one-dimensional.
    rope = c.get("rope_parameters") or {"rope_theta": c.get("rope_theta", 1000000)}
    inv = 1 / (np.float32(rope["rope_theta"]) ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
    angles = np.arange(capacity, dtype=np.float32)[:, None] * inv[None]
    angles = np.tile(angles, (1, 2))[None, :, None]
    cos, sin = g.work(np.cos(angles)), g.work(np.sin(angles))
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1))
    keymask = g.reshape(
        g.mul(g.sub(g.constant(np.ones((1, capacity), np.float32)), observed), -1e30),
        (1, 1, 1, capacity),
    )
    causal = g.add(causal, keymask)
    for i in range(c["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        y = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = rotate(g, g.linear(y, b + ".self_attn.q_proj"), cos, sin, capacity, heads, dim)
        k = rotate(g, g.linear(y, b + ".self_attn.k_proj"), cos, sin, capacity, kv, dim)
        v = g.linear(y, b + ".self_attn.v_proj")
        x = g.add(
            x,
            g.linear(g.attention(q, k, v, heads, kv, dim, causal), b + ".self_attn.o_proj", False),
        )
        x = g.add(
            x, g.mlp(g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"]), b + ".mlp")
        )
        if debug:
            g.output(g.cast(x, trt.float32), f"text_layer_{i}")
    x = g.rms(x, p + ".norm", c["rms_norm_eps"])
    x = g.cast(g.linear(x, "embedding_proj_layer"), trt.float32)
    squared = g.mul(x, x)
    norm = g.unary(
        g.n.add_reduce(squared, trt.ReduceOperation.SUM, 4, True).get_output(0),
        trt.UnaryOperation.SQRT,
    )
    g.output(g.mul(g.div(x, norm), g.reshape(observed, (1, capacity, 1))), "embeddings")


WORK_TYPES = {"fp32": trt.float32, "bf16": trt.bfloat16}


def compile_engine(
    weights,
    config,
    mode,
    capacity=128,
    image_size=224,
    debug=False,
    verbose=False,
    precision="fp32",
    quant=None,
):
    if precision not in WORK_TYPES:
        raise ValueError(f"colqwen2 has no {precision} build")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    n = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    opts = builder.create_builder_config()
    opts.builder_optimization_level = 3
    opts.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        opts.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    g = Graph(n, weights, WORK_TYPES[precision], quant)
    if mode == "vision":
        vision(g, config, image_size, debug)
    elif mode == "text":
        text(g, config, capacity, image_size, debug)
    else:
        raise ValueError("colqwen2 unknown engine")
    plan = builder.build_serialized_network(n, opts)
    if plan is None:
        raise RuntimeError(f"colqwen2 {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    weights = load_file(str(Path(root) / "model.safetensors"))
    return {k.replace("vlm.model.", "vlm."): v for k, v in weights.items()}


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("colqwen2 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("colqwen2 does not support max_prefill_tokens")
    if (
        request.task != "multi_vector_retrieval"
        or request.precision not in WORK_TYPES
        or request.backend != "trt"
    ):
        raise ValueError("colqwen2 requires multi_vector_retrieval, BF16 or FP32 and backend=trt")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"colqwen2 does not support {name}")
    if request.max_sequence_length not in (None, 128):
        raise ValueError("colqwen2 requires a 128-token profile")
    if request.image_height not in (None, 224) or request.image_width not in (None, 224):
        raise ValueError("colqwen2 requires 224x224 images")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("colqwen2 supports quantization fp8 or none")
    if request.quantization == "fp8" and request.precision != "bf16":
        raise NotImplementedError("colqwen2 FP8 builds with precision bf16")
    from transformers import ColQwen2Config, ColQwen2Processor

    root = Path(request.model_dir)
    c = ColQwen2Config.from_pretrained(root, local_files_only=True).to_dict()
    vc = c["vlm_config"]["vision_config"]
    tc = c["vlm_config"]["text_config"]
    if (
        c["model_type"] != "colqwen2"
        or vc["hidden_act"] != "quick_gelu"
        or tc["hidden_act"] != "silu"
        or c["embedding_dim"] != 128
        or vc["patch_size"] != 14
        or vc["spatial_merge_size"] != 2
        or vc["temporal_patch_size"] != 2
    ):
        raise ValueError("colqwen2 unsupported topology")
    processor = ColQwen2Processor.from_pretrained(
        root, local_files_only=True, trust_remote_code=False
    )
    image = processor.image_processor
    if (
        not image.do_rescale
        or not image.do_normalize
        or not image.do_resize
        or image.rescale_factor != 1 / 255
    ):
        raise ValueError("colqwen2 unsupported image processor")
    weights = load_weights(root)
    # fp8: the decoder projections are quantized from the original checkpoint while the graph
    # is built, with the stored activation scales. FP8 weights are never stored.
    quant = make_quant_context(weights, c, "fp8") if request.quantization == "fp8" else None
    writer.set_header(family="colqwen2", task=request.task, backend=request.backend)
    for mode in ("vision", "text"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights,
                c,
                mode,
                verbose=request.verbose,
                precision=request.precision,
                quant=quant,
            ),
        )
    writer.add_bytes("tokenizer.json", processor.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=128,
            image_size=224,
            hidden_size=tc["hidden_size"],
            embedding_dim=c["embedding_dim"],
            image_token_id=c["vlm_config"]["image_token_id"],
            image_tokens=64,
            mean=image.image_mean,
            std=image.image_std,
        ),
    )
