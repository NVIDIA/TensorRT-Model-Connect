# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text-only Qwen2.5 Omni Thinker with family-owned TensorRT graphs and fixed KV storage."""

import json
from pathlib import Path

import numpy as np
import tensorrt as trt

from .plan_stream import PlanWriter

# Engine work precision of each --precision: weights, GEMMs, residual stream and KV cache.
PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}
CACHE_DTYPES = {trt.float32: "float32", trt.float16: "float16", trt.bfloat16: "bfloat16"}


def _validate_tokenizer(tokenizer):
    normalizer = tokenizer.get("normalizer")
    if normalizer is not None and (
        not isinstance(normalizer, dict) or normalizer.get("type") != "NFC"
    ):
        raise ValueError("Qwen2.5 Omni tokenizer supports only NFC normalization")
    pretokenizer = tokenizer.get("pre_tokenizer", {})
    parts = pretokenizer.get("pretokenizers") if isinstance(pretokenizer, dict) else None
    if (
        not isinstance(pretokenizer, dict)
        or pretokenizer.get("type") != "Sequence"
        or not isinstance(parts, list)
        or len(parts) != 2
        or not all(isinstance(part, dict) for part in parts)
        or parts[0].get("type") != "Split"
        or parts[0].get("behavior") != "Isolated"
        or parts[0].get("invert", False) is not False
        or not isinstance(parts[0].get("pattern"), dict)
        or not isinstance(parts[0]["pattern"].get("Regex"), str)
        or not parts[0]["pattern"]["Regex"]
        or parts[1].get("type") != "ByteLevel"
        or parts[1].get("add_prefix_space", True) is not False
        or parts[1].get("use_regex", True) is not False
        or not isinstance(tokenizer.get("decoder"), dict)
        or tokenizer["decoder"].get("type") != "ByteLevel"
    ):
        raise ValueError(
            "Qwen2.5 Omni tokenizer requires regex Split followed by ByteLevel without a prefix space"
        )


def load_weights(directory):
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    selected = {
        key: shard
        for key, shard in index.items()
        if key.startswith("thinker.model.") or key == "thinker.lm_head.weight"
    }
    weights = {}
    for shard in sorted(set(selected.values())):
        with safe_open(str(directory / shard), framework="pt", device="cpu") as handle:
            for key in selected:
                if selected[key] == shard:
                    weights[key.removeprefix("thinker.")] = handle.get_tensor(key).float().numpy()
    return weights


def _refuse_quantized_checkpoint(directory):
    """FP8 quantizes the original BF16 weights; a pre-quantized checkpoint is refused."""
    config = json.loads((directory / "config.json").read_text())
    index = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    packed = ("qweight", "qzeros", "weight_scale", "weight_scale_2", "input_scale")
    if config.get("quantization_config") or any(key.endswith(packed) for key in index):
        raise ValueError(
            "Qwen2.5 Omni FP8 quantizes the original checkpoint; this checkpoint is already "
            "quantized"
        )


def build_engine(weights, cfg, length, stream, verbose=False, quant=None, dtype=trt.float32):
    """Build the one-token Thinker step engine in ``dtype`` (FP32, FP16 or BF16).

    A 16-bit engine keeps FP32 islands where the 16-bit range or rounding is not
    enough: the RMSNorm statistics (the residual stream reaches about 1.1e4, so
    its square overflows FP16), the rotary embedding, the attention softmax and
    the logits output. FP32 builds the same graph as before, all in FP32. With
    ``quant`` the covered projections run as FP8 GEMMs with FP32 accumulation
    and return ``dtype``.
    """
    import torch
    from transformers import Qwen2_5OmniTextConfig
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniRotaryEmbedding

    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    width, heads, kv, dim = (
        cfg[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim")
    )

    half = dtype != trt.float32
    keep_alive = []  # trt.Weights keep raw pointers: the buffers must outlive the build.

    def const(value, kind=trt.float32):
        if kind == trt.float32:
            value = np.ascontiguousarray(value, dtype=np.float32)
            return net.add_constant(value.shape, value).get_output(0)
        if kind == trt.float16:
            value = np.ascontiguousarray(value, dtype=np.float16)
            keep_alive.append(value)
            return net.add_constant(value.shape, value).get_output(0)
        bits = torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(torch.bfloat16)
        bits = np.ascontiguousarray(bits.view(torch.int16).numpy().view(np.uint16))
        keep_alive.append(bits)
        return net.add_constant(
            bits.shape, trt.Weights(trt.bfloat16, bits.ctypes.data, bits.size)
        ).get_output(0)

    def cast(x, kind):
        return x if x.dtype == kind else net.add_cast(x, kind).get_output(0)

    def op(a, b, kind):
        return net.add_elementwise(a, b, kind).get_output(0)

    def add(a, b):
        return op(a, b, trt.ElementWiseOperation.SUM)

    def mul(a, b):
        return op(a, b, trt.ElementWiseOperation.PROD)

    def reshape(x, shape):
        layer = net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def linear(x, key, *, require_bias=False):
        if quant is not None and quant.covers(key):
            # FP8 quantizes the input as it comes (FP32 after a norm) and returns ``dtype``.
            result = quant.matmul(net, x, key, weights[key + ".weight"], dtype)
        else:
            result = net.add_matrix_multiply(
                cast(x, dtype),
                trt.MatrixOperation.NONE,
                const(weights[key + ".weight"], dtype),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        if require_bias or key + ".bias" in weights:
            result = add(result, const(weights[key + ".bias"].reshape(1, -1), dtype))
        return result

    def norm(x, key):
        x = cast(x, trt.float32)
        axis = len(x.shape) - 1
        average = net.add_reduce(mul(x, x), trt.ReduceOperation.AVG, 1 << axis, True).get_output(0)
        ones = (1,) * len(x.shape)
        root = net.add_unary(
            add(average, const(np.full(ones, cfg["rms_norm_eps"]))), trt.UnaryOperation.SQRT
        ).get_output(0)
        gamma_shape = (1,) * axis + (int(x.shape[-1]),)
        return mul(
            op(x, root, trt.ElementWiseOperation.DIV),
            const(weights[key + ".weight"].reshape(gamma_shape)),
        )

    def silu(x):
        return mul(x, net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    token = net.add_input("input_ids", trt.int32, (1,))
    position = net.add_input("position", trt.int32, (1,))
    indices = net.add_constant((length,), np.arange(length, dtype=np.int32)).get_output(0)
    current = op(indices, position, trt.ElementWiseOperation.EQUAL)
    write = reshape(current, (1, 1, length, 1))
    future = op(indices, position, trt.ElementWiseOperation.GREATER)
    mask = reshape(
        mul(net.add_cast(future, trt.float32).get_output(0), const(np.array([-1e9]))),
        (1, 1, 1, 1, length),
    )
    hidden = net.add_gather(
        const(weights["model.embed_tokens.weight"], dtype), token, 0
    ).get_output(0)
    with torch.device("cpu"), torch.no_grad():
        rotary = Qwen2_5OmniRotaryEmbedding(Qwen2_5OmniTextConfig(**cfg))
        cosine, sine = rotary(
            torch.empty(1, length, width, device="cpu", dtype=torch.float32),
            torch.arange(length, device="cpu")[None, :],
        )
    cosine, sine = tuple(
        reshape(net.add_gather(const(x.numpy()[0]), position, 0).get_output(0), (1, 1, 1, dim))
        for x in (cosine, sine)
    )
    for layer in range(cfg["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        normal = norm(hidden, prefix + ".input_layernorm")
        query = reshape(
            linear(normal, prefix + ".self_attn.q_proj", require_bias=True), (1, heads, 1, dim)
        )
        key = reshape(
            linear(normal, prefix + ".self_attn.k_proj", require_bias=True), (1, kv, 1, dim)
        )
        query, key = cast(query, trt.float32), cast(key, trt.float32)
        value = reshape(
            linear(normal, prefix + ".self_attn.v_proj", require_bias=True), (1, kv, 1, dim)
        )

        def rope(x, nheads):
            first = net.add_slice(
                x, (0, 0, 0, 0), (1, nheads, 1, dim // 2), (1, 1, 1, 1)
            ).get_output(0)
            second = net.add_slice(
                x, (0, 0, 0, dim // 2), (1, nheads, 1, dim // 2), (1, 1, 1, 1)
            ).get_output(0)
            second = net.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
            concat = net.add_concatenation([second, first])
            concat.axis = 3
            return add(mul(x, cosine), mul(concat.get_output(0), sine))

        query = rope(query, heads)
        key = cast(rope(key, kv), dtype)
        old_k = net.add_input(f"cache_k_{layer}", dtype, (1, kv, length, dim))
        old_v = net.add_input(f"cache_v_{layer}", dtype, (1, kv, length, dim))
        key = net.add_select(write, key, old_k).get_output(0)
        value = net.add_select(write, value, old_v).get_output(0)
        for tensor, name in ((key, f"present_k_{layer}"), (value, f"present_v_{layer}")):
            tensor.name = name
            net.mark_output(tensor)
        if half:
            # Scale the FP32 query before the 16-bit score GEMM.
            query = mul(query, const(np.full((1, 1, 1, 1), dim**-0.5)))
        query = cast(reshape(query, (1, kv, heads // kv, 1, dim)), dtype)
        grouped_key = reshape(key, (1, kv, 1, length, dim))
        grouped_value = reshape(value, (1, kv, 1, length, dim))
        scores = net.add_matrix_multiply(
            query, trt.MatrixOperation.NONE, grouped_key, trt.MatrixOperation.TRANSPOSE
        ).get_output(0)
        if half:
            scores = add(cast(scores, trt.float32), mask)
        else:
            scores = add(mul(scores, const(np.full((1, 1, 1, 1, 1), dim**-0.5))), mask)
        probability = net.add_softmax(scores)
        probability.axes = 16
        attended = net.add_matrix_multiply(
            cast(probability.get_output(0), dtype),
            trt.MatrixOperation.NONE,
            grouped_value,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        hidden = add(
            hidden, linear(reshape(attended, (1, heads * dim)), prefix + ".self_attn.o_proj")
        )
        normal = norm(hidden, prefix + ".post_attention_layernorm")
        inner = mul(
            silu(linear(normal, prefix + ".mlp.gate_proj")), linear(normal, prefix + ".mlp.up_proj")
        )
        hidden = add(hidden, linear(inner, prefix + ".mlp.down_proj"))
    logits = cast(linear(norm(hidden, "model.norm"), "lm_head"), trt.float32)
    logits.name = "logits"
    net.mark_output(logits)
    if not builder.build_serialized_network_to_stream(net, options, PlanWriter(stream)):
        raise RuntimeError("Qwen2.5 Omni Thinker engine build failed")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("qwen2_5_omni does not support dynamic_kv_cache")
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Qwen2_5Omni requires text_continuation with backend=trt")
    quantized = request.quantization not in (None, "none")
    if quantized and request.quantization != "fp8":
        raise ValueError(
            f"Qwen2.5 Omni quantization must be none or fp8, not {request.quantization!r}"
        )
    if request.precision not in PRECISIONS:
        raise NotImplementedError(
            f"Qwen2.5 Omni precision must be fp16, bf16 or fp32, not {request.precision!r}"
        )
    if quantized and request.precision == "bf16":
        raise NotImplementedError(
            "Qwen2.5 Omni --quantization fp8 builds with --precision fp16 (the default) or fp32, "
            "not bf16 (the BF16 engine alone is 9 times further from FP32 than FP8)"
        )
    if (
        request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.max_batch_size != 1
        or request.fp32_layers
        or request.image_height is not None
        or request.image_width is not None
        or request.video_num_frames is not None
        or request.mtp_seq_len is not None
    ):
        raise NotImplementedError("Qwen2_5Omni supports one sequence with a fixed KV profile")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("qwen2_5_omni does not support max_prefill_tokens")
    directory = Path(request.model_dir)
    if quantized:
        _refuse_quantized_checkpoint(directory)
    from transformers import Qwen2_5OmniConfig

    root_config = Qwen2_5OmniConfig.from_pretrained(directory)
    cfg = root_config.thinker_config.text_config.to_dict()
    cfg["head_dim"] = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    cfg["eos_token_id"] = root_config.thinker_config.eos_token_id
    if type(cfg["eos_token_id"]) is not int or not 0 <= cfg["eos_token_id"] < cfg["vocab_size"]:
        raise ValueError("Qwen2.5 Omni Thinker requires one in-range integer EOS token ID")
    length = request.max_sequence_length or 128
    if (
        cfg["hidden_act"] != "silu"
        or cfg["use_sliding_window"]
        or cfg["tie_word_embeddings"]
        or cfg["rope_parameters"]["rope_type"] != "default"
    ):
        raise ValueError("Unsupported Qwen2.5 Omni Thinker text decoder configuration")
    if not 2 <= length <= min(1024, cfg["max_position_embeddings"]):
        raise ValueError("Qwen2.5 Omni Thinker fixed KV profile must be in [2, 1024]")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(directory)
    tokenizer_json = tokenizer.backend_tokenizer.to_str()
    _validate_tokenizer(json.loads(tokenizer_json))
    writer.set_header(family="qwen2_5_omni", task=request.task, backend=request.backend)
    with writer.open_section("model.plan") as section:
        weights = load_weights(directory)
        quant = None
        if quantized:
            from .quantization import thinker_quantization

            quant = thinker_quantization(cfg, weights, request.quantization)
        dtype = PRECISIONS[request.precision]
        build_engine(weights, cfg, length, section, request.verbose, quant, dtype)
    writer.add_bytes("tokenizer.json", tokenizer_json.encode())
    writer.add_json(
        "runtime.json",
        dict(
            sequence_length=length,
            hidden_size=cfg["hidden_size"],
            layers=cfg["num_hidden_layers"],
            kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg["head_dim"],
            vocab_size=cfg["vocab_size"],
            eos_id=cfg["eos_token_id"],
            cache_dtype=CACHE_DTYPES[dtype],
        ),
    )
