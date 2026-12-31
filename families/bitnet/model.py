# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BitNet's packed ternary matrices, per-token activation quantization, and SubLN.

The default BF16 build stores the ternary weights and the tied embedding in
BF16 and multiplies them with the integer activation codes, which BF16 holds
exactly; norms, attention, cache storage and the per-token rescale stay FP32.
The FP32 build keeps all arithmetic in FP32. Both preserve the checkpoint's
native W1.58A8 quantization semantics. The ``fp8`` quantization of the BF16
build stores the ternary projections as FP8 (exact) and feeds the integer codes
through FP8 GEMMs; codes above 16 round to the E4M3 grid. TensorRT owns all
graph lowering.
"""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
import tensorrt as trt


def geometry(config):
    if config.get("model_type") != "bitnet":
        raise ValueError("bitnet requires model_type=bitnet")
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "num_hidden_layers",
                "vocab_size", "intermediate_size", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"bitnet requires positive integer {key}")
    heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
    dim = config.get("head_dim") or config["hidden_size"] // heads
    if config["hidden_size"] % heads or heads % kv or dim % 2 or dim * heads != config["hidden_size"]:
        raise ValueError("bitnet requires divisible query/KV heads and an even head width")
    if config.get("hidden_act") != "relu2" or config.get("attention_bias", False) or config.get("mlp_bias", False):
        raise NotImplementedError("bitnet requires squared ReLU and unbiased projections")
    rope = config.get("rope_parameters") or config.get("rope_scaling")
    if rope is not None and rope.get("rope_type", rope.get("type", "default")) != "default":
        raise NotImplementedError("bitnet requires unscaled rotary positions")
    quant = config.get("quantization_config", {})
    if quant.get("quant_method") != "bitnet" or quant.get("linear_class") != "autobitlinear" or quant.get("quantization_mode") != "offline" or quant.get("use_rms_norm", False):
        raise NotImplementedError("bitnet requires the checkpoint's offline AutoBitLinear quantization")
    return dim, kv * dim


def rotary_tables(length, dim, theta):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    # Round the power before the reciprocal, preserving the upstream FP32
    # frequency construction instead of accumulating position-dependent error.
    powers = np.power(float(theta), exponents).astype(np.float32)
    inverse = np.float32(1) / powers
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def unpack_ternary(packed, output, source):
    if packed.dtype != np.uint8 or packed.shape != (output // 4, source) or output % 4:
        raise ValueError("bitnet invalid packed ternary matrix shape or dtype")
    parts = [(packed >> (2 * shift)) & 3 for shift in range(4)]
    if any(np.any(part == 3) for part in parts):
        raise ValueError("bitnet packed matrix contains an invalid ternary code")
    return np.concatenate(parts, axis=0).astype(np.float32) - np.float32(1)


def required_shapes(config):
    _, kv_width = geometry(config)
    width, inner = config["hidden_size"], config["intermediate_size"]
    shapes = {"model.embed_tokens.weight": (config["vocab_size"], width), "model.norm.weight": (width,)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        for name, size in (("input_layernorm", width), ("post_attention_layernorm", width),
                           ("self_attn.attn_sub_norm", width), ("mlp.ffn_sub_norm", inner)):
            shapes[prefix + name + ".weight"] = (size,)
        for name, output, source in (("self_attn.q_proj", width, width), ("self_attn.k_proj", kv_width, width),
            ("self_attn.v_proj", kv_width, width), ("self_attn.o_proj", width, width),
            ("mlp.gate_proj", inner, width), ("mlp.up_proj", inner, width), ("mlp.down_proj", width, inner)):
            shapes[prefix + name + ".weight"] = (output, source)
            shapes[prefix + name + ".weight_scale"] = (1,)
    if not config.get("tie_word_embeddings", True):
        raise NotImplementedError("bitnet requires the checkpoint's tied full-precision language head")
    return shapes


def load_weights(root, config):
    shapes, weights = required_shapes(config), {}
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        keys = set(source.keys())
        for name, shape in shapes.items():
            if name not in keys:
                raise ValueError(f"bitnet missing checkpoint tensor: {name}")
            tensor = source.get_tensor(name)
            if name.removesuffix(".weight") + ".weight_scale" in shapes and name.endswith(".weight"):
                tensor = unpack_ternary(tensor, *shape)
            elif tensor.shape != shape:
                raise ValueError(f"bitnet invalid checkpoint tensor: {name}, expected {shape}")
            weights[name] = tensor.astype(np.float32)
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    return weights


PRECISIONS = ("bf16", "fp32")
QUANTIZATIONS = ("fp8",)
# Activation codes are integers in [-128, 127]. One fixed step maps that range
# onto the E4M3 range (448), so FP8 needs no calibrated activation scales.
FP8_CODE_STEP = 128.0 / 448.0


class Graph:
    def __init__(self, network, config, weights, capacity, precision="fp32", quantization=None):
        if precision not in PRECISIONS:
            raise ValueError(f"bitnet precision must be one of {PRECISIONS}")
        if quantization is not None and (quantization not in QUANTIZATIONS or precision != "bf16"):
            raise ValueError("bitnet quantization=fp8 requires precision=bf16")
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.constants = []
        self.dim, _ = geometry(config)
        self.precision, self.quantization = precision, quantization
        self.embedding = None
        # q/k/v and gate/up read one normalized input: quantize it once.
        self.codes = {}

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def typed_constant(self, value, dtype):
        value = np.ascontiguousarray(value, dtype={trt.bfloat16: ml_dtypes.bfloat16,
                                                   trt.fp8: ml_dtypes.float8_e4m3fn}[dtype])
        self.constants.append(value)
        weights = trt.Weights(dtype, value.ctypes.data, value.size)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def activation_codes(self, x):
        """Per-token integer codes in [-128, 127] and the scale that maps them back."""
        if x.name not in self.codes:
            self.codes[x.name] = self.integer_codes(x)
        return self.codes[x.name]

    def integer_codes(self, x):
        absolute = self.n.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        maximum = self.n.add_reduce(absolute, trt.ReduceOperation.MAX, 1 << 1, True).get_output(0)
        maximum = self.binary(maximum, self.constant([[1e-5]]), trt.ElementWiseOperation.MAX)
        scale = self.binary(self.constant([[127.0]]), maximum, trt.ElementWiseOperation.DIV)
        scaled = self.binary(x, scale, trt.ElementWiseOperation.PROD)
        rounded = self.n.add_unary(scaled, trt.UnaryOperation.ROUND).get_output(0)
        rounded = self.binary(rounded, self.constant([[-128.0]]), trt.ElementWiseOperation.MAX)
        rounded = self.binary(rounded, self.constant([[127.0]]), trt.ElementWiseOperation.MIN)
        return rounded, scale

    def activation_quant(self, x):
        rounded, scale = self.activation_codes(x)
        return self.binary(rounded, scale, trt.ElementWiseOperation.DIV)

    def linear(self, x, name):
        if self.precision == "bf16":
            return self.bf16_linear(x, name)
        if name + ".weight_scale" in self.w:
            x = self.activation_quant(x)
        x = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
            self.constant(self.w[name + ".weight"].T), trt.MatrixOperation.NONE).get_output(0)
        if name + ".weight_scale" in self.w:
            x = self.binary(x, self.constant(self.w[name + ".weight_scale"].reshape(1, 1)), trt.ElementWiseOperation.PROD)
        return x

    def bf16_linear(self, x, name):
        """BF16 GEMM on exact integer codes and ternary weights; only its output is rounded."""
        if name == "lm_head":
            # The tied BF16 table serves both the embedding gather and the head.
            logits = self.n.add_matrix_multiply(self.cast(x, trt.bfloat16), trt.MatrixOperation.NONE,
                self.embedding, trt.MatrixOperation.TRANSPOSE).get_output(0)
            return self.cast(logits, trt.float32)
        codes, scale = self.activation_codes(x)
        weight_scale = self.w[name + ".weight_scale"].reshape(1, 1)
        if self.quantization == "fp8":
            # Ternary weights are exact in E4M3; the checkpoint scale is the
            # weight Dequantize scale. BF16 Dequantize outputs keep the GEMM
            # output range (FP16 overflows here).
            step = self.constant([FP8_CODE_STEP])
            codes = self.n.add_quantize(codes, step, trt.fp8).get_output(0)
            codes = self.n.add_dequantize(codes, step, trt.bfloat16).get_output(0)
            weight = self.n.add_dequantize(self.typed_constant(self.w[name + ".weight"], trt.fp8),
                                           self.constant(weight_scale.reshape(1)), trt.bfloat16).get_output(0)
            weight_scale = np.ones((1, 1), dtype=np.float32)
        else:
            codes, weight = self.cast(codes, trt.bfloat16), self.typed_constant(self.w[name + ".weight"], trt.bfloat16)
        out = self.n.add_matrix_multiply(codes, trt.MatrixOperation.NONE, weight,
                                         trt.MatrixOperation.TRANSPOSE).get_output(0)
        out = self.binary(self.cast(out, trt.float32), self.constant(weight_scale), trt.ElementWiseOperation.PROD)
        return self.binary(out, scale, trt.ElementWiseOperation.DIV)

    def norm(self, x, name):
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[self.c["rms_norm_eps"]]]))
        square_root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        root = self.n.add_unary(square_root, trt.UnaryOperation.RECIP).get_output(0)
        normal = self.binary(x, root, trt.ElementWiseOperation.PROD)
        return self.binary(normal, self.constant(self.w[name + ".weight"].reshape(1, -1)), trt.ElementWiseOperation.PROD)

    def rotate(self, x, heads, cos, sin):
        dim = self.dim
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        rotated = self.n.add_concatenation([self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0), first])
        rotated.axis = 2
        out = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                          self.binary(rotated.get_output(0), sin, trt.ElementWiseOperation.PROD))
        return self.reshape(out, (1, heads * dim))

    def build(self):
        heads, kv, dim = self.c["num_attention_heads"], self.c["num_key_value_heads"], self.dim
        groups, kv_width = heads // kv, kv * dim
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        if self.precision == "bf16":
            # The checkpoint stores the tied table in BF16, so this is exact.
            embedding = self.embedding = self.typed_constant(self.w["model.embed_tokens.weight"], trt.bfloat16)
        else:
            embedding = self.constant(self.w["model.embed_tokens.weight"])
        x = self.cast(self.n.add_gather(embedding, ids, 0).get_output(0), trt.float32)
        tables = rotary_tables(self.capacity, dim, (self.c.get("rope_parameters") or {}).get("rope_theta", self.c.get("rope_theta", 10000.0)))
        cos, sin = [self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                 (1, 1, dim)) for table in tables]
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD),
                            (1, 1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            normalized = self.norm(x, prefix + ".input_layernorm")
            query = self.rotate(self.linear(normalized, prefix + ".self_attn.q_proj"), heads, cos, sin)
            key = self.rotate(self.linear(normalized, prefix + ".self_attn.k_proj"), kv, cos, sin)
            value = self.linear(normalized, prefix + ".self_attn.v_proj")
            caches = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, kv_width))
                present = self.n.add_select(insert, current, past).get_output(0)
                present.name = f"present_{component}_{layer}"
                self.n.mark_output(present)
                transposed = self.reshape(present, (self.capacity, kv, dim), (1, 0, 2))
                caches.append(self.reshape(transposed, (kv, 1, self.capacity, dim)))
            query = self.reshape(query, (1, kv, groups, dim), (1, 2, 0, 3))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE,
                        caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[[dim ** -0.5]]]]), trt.ElementWiseOperation.PROD)
            scores = self.binary(scores, mask)
            probabilities = self.n.add_softmax(scores)
            probabilities.axes = 1 << 3
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE,
                        caches[1], trt.MatrixOperation.NONE).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose = (2, 0, 1, 3)
            merged.reshape_dims = (1, heads * dim)
            x = self.binary(x, self.linear(self.norm(merged.get_output(0), prefix + ".self_attn.attn_sub_norm"), prefix + ".self_attn.o_proj"))
            normalized = self.norm(x, prefix + ".post_attention_layernorm")
            gate = self.linear(normalized, prefix + ".mlp.gate_proj")
            relu = self.n.add_activation(gate, trt.ActivationType.RELU).get_output(0)
            gated = self.binary(relu, relu, trt.ElementWiseOperation.PROD)
            up = self.linear(normalized, prefix + ".mlp.up_proj")
            x = self.binary(x, self.linear(self.norm(self.binary(gated, up, trt.ElementWiseOperation.PROD),
                                                      prefix + ".mlp.ffn_sub_norm"), prefix + ".mlp.down_proj"))
        logits = self.linear(self.norm(x, "model.norm"), "lm_head")
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, verbose=False, precision="fp32", quantization=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quantization is not None:
        # Keep kernel names in the plan so FP8 GEMMs can be checked.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, capacity, precision, quantization)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("bitnet TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("bitnet does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("bitnet does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("bitnet requires text_generation, precision=bf16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"bitnet does not support {field}")
    quantization = None if request.quantization in (None, "none") else request.quantization
    if quantization is not None and (quantization not in QUANTIZATIONS or request.precision != "bf16"):
        raise NotImplementedError("bitnet supports quantization=fp8 with precision=bf16 only")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    _, kv_width = geometry(config)
    capacity = request.max_sequence_length or 256
    if capacity > config["max_position_embeddings"]:
        raise ValueError("bitnet sequence capacity exceeds checkpoint positions")
    generation = json.loads((root / "generation_config.json").read_text())
    eos = generation.get("eos_token_id", config["eos_token_id"])
    eos = [eos] if isinstance(eos, int) else eos
    if not eos or any(type(token) is not int or not 0 <= token < config["vocab_size"] for token in eos):
        raise ValueError("bitnet requires valid EOS labels")
    bos = config.get("bos_token_id")
    if type(bos) is not int or not 0 <= bos < config["vocab_size"]:
        raise ValueError("bitnet requires a valid BOS label")
    weights = load_weights(root, config)
    writer.set_header(family="bitnet", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", compile_engine(config, weights, capacity, request.verbose, request.precision,
                                                    quantization))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["num_hidden_layers"], "key_width": kv_width, "value_width": kv_width, "max_sequence_length": capacity,
        "bos_token_id": bos, "eos_token_ids": eos})
