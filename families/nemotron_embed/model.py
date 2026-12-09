# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native bidirectional Ministral text encoder for Nemotron 3.5 embeddings."""

import json
from pathlib import Path
import numpy as np
import tensorrt as trt

from .quantization import (
    FORMATS,
    gemm_input_scales,
    load_activation_scales,
    quantize_fp8_weight,
    reject_quantized_checkpoint,
)


def _validate_tokenizer(tokenizer):
    if any(token.get("single_word", False) for token in tokenizer.get("added_tokens", [])):
        raise ValueError("Nemotron embedding does not support single_word added tokens")
    pretokenizer = tokenizer.get("pre_tokenizer") or {}
    parts = pretokenizer.get("pretokenizers", [])
    if (
        pretokenizer.get("type") != "Sequence"
        or len(parts) != 2
        or parts[0].get("type") != "Split"
        or not isinstance(parts[0].get("pattern", {}).get("Regex"), str)
        or parts[0].get("behavior") != "Isolated"
        or parts[0].get("invert", False)
        or parts[1].get("type") != "ByteLevel"
        or parts[1].get("use_regex", True)
        or parts[1].get("add_prefix_space", True)
    ):
        raise ValueError(
            "Nemotron embedding tokenizer requires Sequence[Split(Regex), ByteLevel] "
            "with behavior=Isolated, invert=false, use_regex=false and add_prefix_space=false; "
            f"got {pretokenizer!r}"
        )


_PRECISIONS = {"fp32": trt.float32, "bf16": trt.bfloat16}


def build_engine(weights, cfg, length, precision="bf16", verbose=False, fp8_scales=None):
    """Serialize the fixed-length encoder plan.

    Linears, rotary embedding, attention and the residual stream run in the
    working precision (bf16 by default, as stored in the checkpoint). bf16 uses
    the fused attention layer with a boolean key mask. RMSNorm
    statistics, SiLU, the final norm, mean pooling and the L2 normalization stay
    in float32, and the embedding output is float32. fp16 is not offered: its
    accuracy changed between builds of the same graph.

    ``fp8_scales`` (bf16 only) maps the first projection name of a GEMM
    (``layers.N.self_attn.q_proj``) to its static FP8 input scale; those GEMMs
    run as FP8 W8A8 (see ``quantization.py``), the others stay bf16.
    """
    from transformers import Ministral3Config
    from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding
    import ml_dtypes
    import torch

    if precision not in _PRECISIONS:
        raise ValueError(f"Nemotron embedding builds fp32 or bf16 engines, got {precision!r}")
    if fp8_scales and precision != "bf16":
        raise ValueError("Nemotron embedding FP8 quantization requires precision bf16")
    fp8_scales = fp8_scales or {}
    work = _PRECISIONS[precision]
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if fp8_scales:
        # Quantized plans keep per-layer details, so the FP8 lowering can be inspected.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    width = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg["num_key_value_heads"]
    dim = cfg["head_dim"]
    keep = []

    def const(value, shape=None, dtype=None):
        dtype = work if dtype is None else dtype
        if dtype == trt.bfloat16:
            array = np.ascontiguousarray(np.asarray(value, np.float32).astype(ml_dtypes.bfloat16))
            data = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            array = np.ascontiguousarray(value, dtype=np.float32)
            data = trt.Weights(array)
        keep.append(array)
        return net.add_constant(tuple(array.shape) if shape is None else shape, data).get_output(0)

    def cast(x, dtype):
        return x if x.dtype == dtype else net.add_cast(x, dtype).get_output(0)

    def op(left, right, kind):
        return net.add_elementwise(left, right, kind).get_output(0)

    def add(left, right):
        return op(left, right, trt.ElementWiseOperation.SUM)

    def mul(left, right):
        return op(left, right, trt.ElementWiseOperation.PROD)

    def linear(x, keys):
        value = np.concatenate([weights[key + ".weight"] for key in keys], axis=0)
        input_scale = fp8_scales.get(keys[0].removeprefix("language_model."))
        if input_scale is None:
            weight = const(value)
        else:
            activation = const(np.array([input_scale]), (1,), trt.float32)
            quantized = net.add_quantize(x, activation, trt.DataType.FP8).get_output(0)
            x = net.add_dequantize(quantized, activation, work).get_output(0)
            packed, scale = quantize_fp8_weight(value)
            keep.append(packed)
            stored = net.add_constant(
                packed.shape, trt.Weights(trt.DataType.FP8, packed.ctypes.data, packed.size)
            ).get_output(0)
            dequantize = net.add_dequantize(stored, const(scale, dtype=trt.float32), work)
            dequantize.axis = 0
            weight = dequantize.get_output(0)
        return net.add_matrix_multiply(
            x, trt.MatrixOperation.NONE, weight, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)

    def columns(x, start, size):
        return net.add_slice(x, (0, start), (length, size), (1, 1)).get_output(0)

    def norm(x, key, dtype):
        x = cast(x, trt.float32)
        mean = net.add_reduce(mul(x, x), trt.ReduceOperation.AVG, 2, True).get_output(0)
        epsilon = const(np.array([[cfg["rms_norm_eps"]]]), dtype=trt.float32)
        rsqrt = net.add_unary(add(mean, epsilon), trt.UnaryOperation.SQRT).get_output(0)
        normalized = cast(op(x, rsqrt, trt.ElementWiseOperation.DIV), dtype)
        return mul(normalized, const(weights[key + ".weight"], (1, width), dtype))

    rotary = Ministral3RotaryEmbedding(Ministral3Config(**cfg))
    with torch.no_grad():
        cosine, sine = rotary(torch.empty(1, length, width), torch.arange(length).reshape(1, -1))
    cosine = const(cosine.numpy(), (1, 1, length, dim))
    sine = const(sine.numpy(), (1, 1, length, dim))
    scale = const(np.array([1 / np.sqrt(dim)]), (1, 1, 1, 1))

    def split(x, nheads):
        layer = net.add_shuffle(x)
        layer.reshape_dims = (1, length, nheads, dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    def rope(x, nheads):
        first = net.add_slice(
            x, (0, 0, 0, 0), (1, nheads, length, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = net.add_slice(
            x, (0, 0, 0, dim // 2), (1, nheads, length, dim // 2), (1, 1, 1, 1)
        ).get_output(0)
        second = net.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = net.add_concatenation([second, first])
        concat.axis = 3
        return add(mul(x, cosine), mul(concat.get_output(0), sine))

    ids = net.add_input("input_ids", trt.int32, (length,))
    valid = net.add_input("attention_mask", trt.int32, (length,))
    hidden = net.add_gather(
        const(weights["language_model.embed_tokens.weight"]), ids, 0
    ).get_output(0)
    valid_float = net.add_cast(valid, trt.float32).get_output(0)
    count = net.add_reduce(valid_float, trt.ReduceOperation.SUM, 1, True).get_output(0)
    # Padded keys are excluded from every query row; padded rows are excluded from pooling.
    if work == trt.float32:
        # The fp32 engine keeps the explicit grouped attention: it is faster than
        # the fused attention layer in fp32 and builds on TensorRT 11.1.
        mask = mul(
            op(const(np.ones(1)), valid_float, trt.ElementWiseOperation.SUB),
            const(np.array([-1e9])),
        )
        reshape = net.add_shuffle(mask)
        reshape.reshape_dims = (1, 1, 1, 1, length)
        mask = reshape.get_output(0)
        kv_lengths = None
    else:
        # Pass the contiguous valid prefix length to padded fused IAttention
        # instead of broadcasting a bool mask (avoids Myelin formats.cpp:2942
        # NVBug 7227494 while preserving O(seq) fused FMHA memory up to 16K).
        mask = None
        kv_lengths = net.add_cast(count, trt.int32).get_output(0)
    q_width = heads * dim

    def grouped(x, groups):
        layer = net.add_shuffle(x)
        layer.reshape_dims = (1, kv_heads, groups, length, dim)
        return layer.get_output(0)

    def attend(query, key, value):
        """Bidirectional attention over the valid keys, returned as ``[length, q_width]`` rows."""
        if work == trt.float32:
            query = grouped(query, heads // kv_heads)
            scores = net.add_matrix_multiply(
                query, trt.MatrixOperation.NONE, grouped(key, 1), trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            scores = add(mul(scores, const(np.array([1 / np.sqrt(dim)]), (1, 1, 1, 1, 1))), mask)
            probability = net.add_softmax(scores)
            probability.axes = 1 << 4
            attended = net.add_matrix_multiply(
                probability.get_output(0),
                trt.MatrixOperation.NONE,
                grouped(value, 1),
                trt.MatrixOperation.NONE,
            ).get_output(0)
            transpose = (0, 3, 1, 2, 4)
        else:
            layer = net.add_attention(
                mul(query, scale), key, value, trt.AttentionNormalizationOp.SOFTMAX, False
            )
            layer.key_value_lengths = kv_lengths
            attended = layer.get_output(0)
            transpose = (0, 2, 1, 3)
        reshape = net.add_shuffle(attended)
        reshape.first_transpose = transpose
        reshape.reshape_dims = (length, q_width)
        return reshape.get_output(0)

    kv_width = kv_heads * dim
    inner = cfg["intermediate_size"]

    for index in range(cfg["num_hidden_layers"]):
        prefix = f"language_model.layers.{index}"
        normalized = norm(hidden, prefix + ".input_layernorm", work)
        qkv = linear(normalized, [f"{prefix}.self_attn.{name}_proj" for name in "qkv"])
        query = rope(split(columns(qkv, 0, q_width), heads), heads)
        key = rope(split(columns(qkv, q_width, kv_width), kv_heads), kv_heads)
        value = split(columns(qkv, q_width + kv_width, kv_width), kv_heads)
        context = attend(query, key, value)
        hidden = add(hidden, linear(context, [prefix + ".self_attn.o_proj"]))
        normalized = norm(hidden, prefix + ".post_attention_layernorm", work)
        gate_up = linear(normalized, [prefix + ".mlp.gate_proj", prefix + ".mlp.up_proj"])
        gate = cast(columns(gate_up, 0, inner), trt.float32)
        gate = cast(
            mul(gate, net.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)), work
        )
        hidden = add(
            hidden,
            linear(mul(gate, columns(gate_up, inner, inner)), [prefix + ".mlp.down_proj"]),
        )
    hidden = norm(hidden, "language_model.norm", trt.float32)
    reshape = net.add_shuffle(valid_float)
    reshape.reshape_dims = (length, 1)
    total = net.add_reduce(
        mul(hidden, reshape.get_output(0)), trt.ReduceOperation.SUM, 1, True
    ).get_output(0)
    reshape = net.add_shuffle(count)
    reshape.reshape_dims = (1, 1)
    mean = op(total, reshape.get_output(0), trt.ElementWiseOperation.DIV)
    norm2 = net.add_reduce(mul(mean, mean), trt.ReduceOperation.SUM, 2, True).get_output(0)
    denominator = net.add_unary(norm2, trt.UnaryOperation.SQRT).get_output(0)
    output = op(mean, denominator, trt.ElementWiseOperation.DIV)
    output.name = "embedding"
    net.mark_output(output)
    plan = builder.build_serialized_network(net, options)
    if plan is None:
        raise RuntimeError("Nemotron embedding engine build failed")
    return bytes(plan)


def build(request, writer):
    if request.task != "text_to_embedding" or request.backend != "trt":
        raise ValueError("Nemotron embedding requires text_to_embedding and backend=trt")
    if request.dynamic_kv_cache:
        raise NotImplementedError("nemotron_embed does not support dynamic_kv_cache")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and quantization not in FORMATS:
        raise NotImplementedError(
            f"nemotron_embed quantization must be one of {('none', *FORMATS)}, got {quantization!r}"
        )
    if quantization is not None and request.precision != "bf16":
        raise ValueError(f"nemotron_embed quantization={quantization} requires precision bf16")
    if (
        request.precision not in _PRECISIONS
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.fp32_layers
        or request.dynamic_kv_cache
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("Nemotron text embedding supports a single fp32 or bf16 sequence")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("nemotron_embed does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    raw = json.loads((directory / "config.json").read_text())
    cfg = raw["text_config"]
    if cfg.get("hidden_act", "silu") != "silu":
        raise ValueError("Nemotron embedding requires hidden_act=silu")
    _validate_tokenizer(json.loads((directory / "tokenizer.json").read_text()))
    if (
        raw.get("model_type") != "mistral3"
        or cfg.get("model_type") != "ministral3"
        or cfg.get("is_causal", True)
    ):
        raise ValueError("Expected the bidirectional Nemotron embedding Ministral3 checkpoint")
    length = request.max_sequence_length or 256
    max_length = min(16384, cfg["rope_parameters"]["original_max_position_embeddings"])
    if not 0 < length <= max_length:
        raise ValueError(f"Nemotron embedding profile must contain 1 to {max_length} tokens")
    pooling = json.loads((directory / "1_Pooling/config.json").read_text())
    enabled_modes = {key for key, value in pooling.items() if key.startswith("pooling_mode_") and value}
    if enabled_modes != {"pooling_mode_mean_tokens"} or not pooling.get("include_prompt"):
        raise ValueError("Nemotron embedding requires mean-only pooling including prompt tokens")
    prompts = json.loads((directory / "config_sentence_transformers.json").read_text()).get("prompts")
    if not isinstance(prompts, dict) or any(
        not isinstance(prompts.get(role), str) for role in ("query", "document")
    ):
        raise ValueError("Nemotron embedding requires string query and document prompts")
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    reject_quantized_checkpoint(raw, directory, index)
    fp8_scales = None
    if quantization is not None:
        fp8_scales = gemm_input_scales(cfg, load_activation_scales(cfg))
    weights = {}
    for filename in sorted(set(index.values())):
        with safe_open(str(directory / filename), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("language_model."):
                    weights[key] = handle.get_tensor(key).float().numpy()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    writer.set_header(family="nemotron_embed", task=request.task, backend=request.backend)
    writer.add_bytes(
        "model.plan",
        build_engine(weights, cfg, length, request.precision, request.verbose, fp8_scales),
    )
    writer.add_bytes("tokenizer.json", tokenizer.backend_tokenizer.to_str().encode())
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            hidden_size=cfg["hidden_size"],
            pad_token_id=cfg["pad_token_id"],
            vocab_size=cfg["vocab_size"],
            precision=request.precision,
            quantization=quantization,
            prompts=prompts,
        ),
    )
