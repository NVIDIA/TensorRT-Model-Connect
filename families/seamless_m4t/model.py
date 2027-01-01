# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SeamlessM4T text encoder and causal translation TensorRT engines."""

import json
import math
from pathlib import Path
import numpy as np
import tensorrt as trt
from .graph import WORK_DTYPES, Graph
from .quantization import QUANTIZATIONS, fp8_quantization, reject_quantized_checkpoint

# Additive mask value per work dtype. The runtime sends -1e30 for padding; FP16 graphs clamp it
# to a finite value, as TensorRT can silently mis-handle -inf in FP16 attention.
MASK_VALUES = {"fp32": -1e30, "fp16": -3e4}


def _open_torch_checkpoint(root):
    try:
        import torch
    except ImportError as error:
        raise ImportError("seamless_m4t requires torch to read its checkpoint") from error
    raw = torch.load(root / "pytorch_model.bin", map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise ValueError("seamless_m4t requires a named tensor checkpoint")
    selected = {}
    for name, value in raw.items():
        if (
            name.startswith(("text_encoder.", "text_decoder.", "lm_head."))
            or name == "shared.weight"
        ):
            if not isinstance(value, torch.Tensor):
                raise ValueError("seamless_m4t checkpoint value is not a tensor")
            selected[name] = value.detach().numpy()
    for name in (
        "text_encoder.embed_tokens.weight",
        "text_decoder.embed_tokens.weight",
        "lm_head.weight",
    ):
        if not np.array_equal(selected[name], selected["shared.weight"]):
            raise ValueError("seamless_m4t tied embedding aliases disagree")
    return selected


def positional_table(c, capacity):
    dim = c["hidden_size"]
    half = dim // 2
    inv = np.exp(np.arange(half, dtype=np.float32) * np.float32(-math.log(10000) / (half - 1)))
    angles = np.arange(capacity + 2, dtype=np.float32)[:, None] * inv[None]
    table = np.concatenate([np.sin(angles), np.cos(angles)], -1)
    if dim % 2:
        table = np.concatenate([table, np.zeros((capacity + 2, 1), np.float32)], -1)
    table[c["pad_token_id"]] = 0
    return table


def embedding(g, c, capacity, side):
    ids = g.n.add_input("input_ids", trt.int32, (1, capacity))
    positions = g.n.add_input("position_ids", trt.int32, (1, capacity))
    tokens = g.n.add_gather(g.constant(g.weight(side + ".embed_tokens.weight")), ids, 0).get_output(
        0
    )
    tokens = g.mul(tokens, math.sqrt(c["hidden_size"]) if c["scale_embedding"] else 1)
    positional = g.n.add_gather(g.constant(positional_table(c, capacity)), positions, 0).get_output(
        0
    )
    return g.add(tokens, positional)


def attention(g, c, q, source, p, heads, mask=None):
    q = g.linear(q, p + ".q_proj")
    k = g.linear(source, p + ".k_proj")
    v = g.linear(source, p + ".v_proj")
    return g.linear(
        g.attention(q, k, v, heads, heads, c["hidden_size"] // heads, mask), p + ".out_proj"
    )


def ffn(g, x, p):
    return g.linear(g.relu(g.linear(x, p + ".fc1")), p + ".fc2")


def mask_input(g, capacity, mask_value):
    """The FP32 additive padding mask input in the work dtype, clamped to ``mask_value``."""
    mask = g.n.add_input("attention_mask", trt.float32, (1, 1, 1, capacity))
    if g.dtype == trt.float32:
        return mask
    floor = g.constant(np.full((1, 1, 1, 1), mask_value, np.float32), np.float32)
    mask = g.n.add_elementwise(mask, floor, trt.ElementWiseOperation.MAX).get_output(0)
    return g.cast(mask, g.dtype)


def encoder(g, c, capacity, debug, mask_value):
    p = "text_encoder"
    x = embedding(g, c, capacity, p)
    mask = mask_input(g, capacity, mask_value)
    if debug:
        g.output(x, "encoder_embedding")
    for i in range(c["encoder_layers"]):
        b = f"{p}.layers.{i}"
        y = g.norm(x, b + ".self_attn_layer_norm", 1e-5)
        x = g.add(x, attention(g, c, y, y, b + ".self_attn", c["encoder_attention_heads"], mask))
        x = g.add(x, ffn(g, g.norm(x, b + ".ffn_layer_norm", 1e-5), b + ".ffn"))
        if debug:
            g.output(x, f"encoder_{i}")
    g.output(g.norm(x, p + ".layer_norm", 1e-5), "encoder_hidden")


def decoder(g, c, capacity, debug, mask_value):
    p = "text_decoder"
    x = embedding(g, c, capacity, p)
    memory = g.n.add_input("encoder_hidden", trt.float32, (1, capacity, c["hidden_size"]))
    memory = g.cast(memory, g.dtype)
    mask = mask_input(g, capacity, mask_value)
    last = g.n.add_input("last_index", trt.int32, (1,))
    causal = g.constant(np.triu(np.full((1, 1, capacity, capacity), mask_value, np.float32), 1))
    if debug:
        g.output(x, "decoder_embedding")
    for i in range(c["decoder_layers"]):
        b = f"{p}.layers.{i}"
        y = g.norm(x, b + ".self_attn_layer_norm", 1e-5)
        x = g.add(x, attention(g, c, y, y, b + ".self_attn", c["decoder_attention_heads"], causal))
        y = g.norm(x, b + ".cross_attention_layer_norm", 1e-5)
        x = g.add(
            x,
            attention(g, c, y, memory, b + ".cross_attention", c["decoder_attention_heads"], mask),
        )
        x = g.add(x, ffn(g, g.norm(x, b + ".ffn_layer_norm", 1e-5), b + ".ffn"))
        if debug:
            g.output(x, f"decoder_{i}")
    x = g.norm(x, p + ".layer_norm", 1e-5)
    x = g.n.add_gather(x, last, 1).get_output(0)
    g.output(g.linear(x, "lm_head", False), "logits")


def compile_engine(
    weights, c, mode, capacity=256, verbose=False, debug=False, precision="fp32", quant=None
):
    """Build the encoder or decoder plan in ``precision`` (``fp16`` or ``fp32``).

    Engine inputs and outputs stay FP32 at every precision, so the native runtime is the same.
    ``quant`` (a ``QuantContext``) turns the covered projections into FP8 GEMMs.
    """
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    g = Graph(network, weights, precision, quant)
    if mode == "encoder":
        encoder(g, c, capacity, debug, MASK_VALUES[precision])
    elif mode == "decoder":
        decoder(g, c, capacity, debug, MASK_VALUES[precision])
    else:
        raise ValueError("seamless_m4t unknown engine")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"seamless_m4t {mode} TensorRT build failed")
    return bytes(plan)


def tokenizer_model(root):
    from sentencepiece import sentencepiece_model_pb2

    model = sentencepiece_model_pb2.ModelProto()
    model.ParseFromString((root / "sentencepiece.bpe.model").read_bytes())
    model.normalizer_spec.name = "identity"
    model.normalizer_spec.precompiled_charsmap = b""
    model.normalizer_spec.add_dummy_prefix = False
    model.normalizer_spec.remove_extra_whitespaces = False
    model.normalizer_spec.escape_whitespaces = False
    return model.SerializeToString()


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("seamless_m4t does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("seamless_m4t does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if (
        request.task != "text_generation"
        or precision not in WORK_DTYPES
        or request.backend != "trt"
    ):
        raise ValueError(
            "seamless_m4t requires FP16 (default) or FP32 text_generation with backend=trt"
        )
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("seamless_m4t supports one translation without parallel sharding")
    if (
        request.quantization not in (None, "none", *QUANTIZATIONS)
        or request.fp32_layers
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError(
            "seamless_m4t supports quantization none or fp8, and no precision overrides or MTP"
        )
    if (
        request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
    ):
        raise ValueError("seamless_m4t has no image or video profile")
    if request.max_sequence_length not in (None, 256):
        raise ValueError("seamless_m4t requires a 256-token profile")
    from transformers import SeamlessM4TConfig, AutoTokenizer

    root = Path(request.model_dir)
    c = SeamlessM4TConfig.from_pretrained(root, local_files_only=True).to_dict()
    if (
        c["model_type"] != "seamless_m4t"
        or c["hidden_size"] != 1024
        or c["encoder_layers"] != 12
        or c["decoder_layers"] != 12
        or c["vocab_size"] != 256206
        or c["activation_function"] != "relu"
        or c["pad_token_id"] != 0
        or c["eos_token_id"] != 3
        or not c["scale_embedding"]
    ):
        raise ValueError("seamless_m4t unsupported text translation topology")
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    tokenizer.src_lang = "eng"
    description = json.loads(tokenizer.backend_tokenizer.to_str())
    if description["model"]["type"] != "BPE" or description["pre_tokenizer"] != dict(
        type="Metaspace", replacement="▁", prepend_scheme="first", split=True
    ):
        raise ValueError("seamless_m4t requires the published Metaspace BPE tokenizer")
    generation = json.loads((root / "generation_config.json").read_text())
    languages = generation["text_decoder_lang_to_code_id"]
    source_ids = sorted(
        {
            token["id"]
            for token in description["added_tokens"]
            if token["content"].startswith("__") and token["content"].endswith("__")
        }
    )
    quantized = request.quantization not in (None, "none")
    weights = _open_torch_checkpoint(root)
    if quantized:
        reject_quantized_checkpoint(c, weights)
    quant = fp8_quantization(root, c, weights, request.quantization) if quantized else None
    writer.set_header(family="seamless_m4t", task=request.task, backend=request.backend)
    for mode in ("encoder", "decoder"):
        writer.add_bytes(
            mode + ".plan",
            compile_engine(
                weights, c, mode, verbose=request.verbose, precision=precision, quant=quant
            ),
        )
    writer.add_bytes("tokenizer.model", tokenizer_model(root))
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        dict(
            schema_version=1,
            capacity=256,
            hidden_size=1024,
            vocab_size=256206,
            pad_token_id=0,
            eos_token_id=3,
            decoder_start_token_id=3,
            source_language_token_id=256047,
            target_language_token_id=256057,
            source_language_ids=source_ids,
            target_language_ids=sorted(set(languages.values())),
        ),
    )
