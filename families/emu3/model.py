# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Emu3 VQ image tokenization and causal language TensorRT engines."""

import json
from pathlib import Path
import ml_dtypes  # noqa: F401 -- NumPy checkpoint BF16 registration
import numpy as np
from safetensors.numpy import load_file
import tensorrt as trt
from .graph import Graph
from .quantization import QUANTIZATIONS, text_quantization
from .vision import vision


def text(g, c, capacity=4480, debug=False):
    p = "model.text_model"
    h, heads, kv = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"]
    dim = h // heads
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    last = g.n.add_input("last_index", trt.int32, (1,))
    x = g.n.add_gather(g.constant(g.weight(p + ".embed_tokens.weight")), ids, 0).get_output(0)
    inv = np.float32(1) / (
        np.float32(c["rope_parameters"]["rope_theta"])
        ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    )
    angles = np.tile(np.arange(capacity, dtype=np.float32)[:, None] * inv[None], (1, 2))[
        None, :, None
    ]
    cos, sin = g.constant(np.cos(angles)), g.constant(np.sin(angles))
    # FP32 builds keep the explicit FP32 mask; bf16 builds use the causal attention layer.
    fused = g.work != trt.float32
    if not fused:
        causal = g.constant(
            np.triu(np.full((1, 1, capacity, capacity), -1e30, np.float32), 1), None
        )

    def rotate(value, nheads):
        value = g.reshape(value, (1, capacity, nheads, dim))
        first = g.slice(value, (0, 0, 0, 0), (1, capacity, nheads, dim // 2))
        second = g.slice(value, (0, 0, 0, dim // 2), (1, capacity, nheads, dim // 2))
        return g.reshape(
            g.add(g.mul(value, cos), g.mul(g.cat([g.mul(second, -1), first], 3), sin)),
            (1, capacity, nheads * dim),
        )

    for i in range(c["num_hidden_layers"]):
        b, key = f"{p}.layers.{i}", f"layer.{i}."
        y = g.rms(x, b + ".input_layernorm", c["rms_norm_eps"])
        q = rotate(g.linear(y, b + ".self_attn.q_proj", False), heads)
        k = rotate(g.linear(y, b + ".self_attn.k_proj", False), kv)
        v = g.linear(y, b + ".self_attn.v_proj", False)
        y = g.attention(q, k, v, heads, kv, dim, None if fused else causal, causal=fused)
        x = g.add(x, g.linear(y, b + ".self_attn.o_proj", False))
        y = g.rms(x, b + ".post_attention_layernorm", c["rms_norm_eps"])
        x = g.add(x, g.mlp(y, b + ".mlp", key))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.rms(x, p + ".norm", c["rms_norm_eps"])
    x = g.n.add_gather(x, last, 1).get_output(0)
    # One row: the head runs in FP32 in every precision, so near-equal logits keep their order.
    g.output(g.linear(g.cast(x, trt.float32), "lm_head", False), "logits")


def compile_engine(
    weights,
    config,
    mode,
    capacity=4480,
    size=512,
    debug=False,
    verbose=False,
    precision="fp32",
    quant=None,
):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    # The VQ encoder stays FP32 in every precision: its nearest-code search must match exactly.
    # The graph keeps the constant buffers alive until the plan is serialized.
    if mode == "vision":
        g = Graph(network, weights)
        vision(g, config["vq_config"], size, debug)
    elif mode == "text":
        g = Graph(network, weights, precision, quant)
        if quant is not None:
            quant.configure(options)
        text(g, config["text_config"], capacity, debug)
    else:
        raise ValueError("emu3 unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"emu3 {mode} TensorRT build failed")
    return bytes(plan)


def load_weights(root):
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard:
            raise ValueError("emu3 unsafe checkpoint shard")
        for name, value in load_file(str(root / shard)).items():
            if name in weights:
                raise ValueError("emu3 duplicate checkpoint tensor")
            weights[name] = value
    if weights.keys() != index.keys():
        raise ValueError("emu3 checkpoint index disagrees with shards")
    normalized = {}
    for name, value in weights.items():
        if name.startswith("text_model.model."):
            key = "model.text_model." + name[len("text_model.model.") :]
        elif name.startswith("text_model.lm_head."):
            key = "lm_head." + name[len("text_model.lm_head.") :]
        elif name.startswith("vqmodel."):
            key = "model." + name
        else:
            key = name
        if key in normalized:
            raise ValueError("emu3 duplicate normalized checkpoint tensor")
        normalized[key] = value
    return normalized


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("emu3 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("emu3 does not support max_prefill_tokens")
    if (
        request.task != "images_text_to_text"
        or request.precision not in ("bf16", "fp32")
        or request.backend != "trt"
    ):
        raise ValueError("emu3 requires images_text_to_text, bf16 or FP32 and backend=trt")
    for name, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"emu3 does not support {name}")
    if request.image_height not in (None, 512) or request.image_width not in (None, 512):
        raise ValueError("emu3 requires 512x512 RGB images")
    if request.max_sequence_length not in (None, 4480):
        raise ValueError("emu3 requires a 4480-token profile")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization not in (None, *QUANTIZATIONS):
        raise ValueError(f"emu3 quantization must be none or fp8, not {quantization!r}")
    if quantization is not None and request.precision != "bf16":
        raise ValueError("emu3 quantization requires --precision bf16")
    from transformers import Emu3Config, Emu3Processor

    root = Path(request.model_dir)
    c = Emu3Config.from_pretrained(root, local_files_only=True).to_dict()
    v, t = c["vq_config"], c["text_config"]
    if (
        c["model_type"] != "emu3"
        or v["in_channels"] != 3
        or v["double_latent"]
        or v["temporal_downsample_factor"] != 4
        or v["channel_multiplier"] != [1, 2, 2, 4]
        or v["attn_resolutions"] != [3]
        or v["codebook_size"] != 32768
        or v["embed_dim"] != 4
        or v["latent_channels"] != 4
        or v["base_channels"] != 256
        or v["num_res_blocks"] != 2
        or v["hidden_size"] != 1024
        or v["num_attention_heads"] != 1
        or t["hidden_act"] != "silu"
        or t["rope_parameters"]["rope_type"] != "default"
        or t.get("attention_bias", False)
        or t.get("mlp_bias", False)
        or c["tie_word_embeddings"]
    ):
        raise ValueError("emu3 unsupported visual or causal topology")
    processor = Emu3Processor.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    ic = processor.image_processor.to_dict()
    for name, expected in dict(
        do_convert_rgb=True,
        do_resize=True,
        do_rescale=True,
        do_normalize=True,
        spatial_factor=8,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        min_pixels=262144,
        max_pixels=1048576,
        resample=3,
        rescale_factor=1 / 255,
    ).items():
        if ic.get(name) != expected:
            raise ValueError(f"emu3 unsupported image preprocessing: {name}")
    description = json.loads(processor.tokenizer.backend_tokenizer.to_str())
    if description["normalizer"] is not None or description["pre_tokenizer"] != dict(
        type="ByteLevel", add_prefix_space=False, trim_offsets=True, use_regex=True
    ):
        raise ValueError("emu3 requires the published byte-level tokenizer")
    probe = processor.apply_chat_template(
        [dict(role="user", content=[dict(type="image"), dict(type="text", text="PROFILE_PROMPT")])],
        add_generation_prompt=True,
        tokenize=False,
    )
    if probe != "USER: <image>PROFILE_PROMPT ASSISTANT:":
        raise ValueError("emu3 unsupported chat template")
    vocab = c["vocabulary_map"]
    code_to_token = [vocab[f"<|visual token {i:06d}|>"] for i in range(v["codebook_size"])]
    if code_to_token != list(range(151854, 151854 + v["codebook_size"])):
        raise ValueError("emu3 unsupported visual token mapping")
    if vocab["<|extra_200|>"] != 151846:
        raise ValueError("emu3 unsupported image end-of-line token")
    weights = load_weights(root)
    quant = None
    if quantization is not None:
        quant = text_quantization(c, weights["model.text_model.norm.weight"], quantization)
    writer.set_header(family="emu3", task=request.task, backend=request.backend)
    for mode in ("vision", "text"):
        plan = compile_engine(
            weights,
            c,
            mode,
            verbose=request.verbose,
            precision=request.precision,
            quant=quant if mode == "text" else None,
        )
        writer.add_bytes(mode + ".plan", plan)
        del plan
    writer.add_bytes("tokenizer.json", processor.tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=4480,
            image_size=512,
            image_tokens=4160,
            vocab_size=t["vocab_size"],
            eos_token_id=t["eos_token_id"],
            image_token_id=c["image_token_id"],
            eol_token_id=vocab["<|extra_200|>"],
            code_to_token=code_to_token,
        ),
    )
