# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ERNIE 4.5 GQA, rotary positions, SwiGLU, and cached TensorRT decoding.

The checkpoint's explicit head_dim controls projection and cache widths. Its
attention width can differ from hidden_size, including in the 0.3B checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
import tensorrt as trt


def geometry(config):
    if config.get("model_type") != "ernie4_5":
        raise ValueError("ernie4_5 requires model_type=ernie4_5")
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                "num_hidden_layers", "vocab_size", "intermediate_size", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"ernie4_5 requires positive integer {key}")
    heads, kv, dim = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    if heads % kv or dim % 2:
        raise ValueError("ernie4_5 requires divisible query/KV heads and an even rotary width")
    if config.get("hidden_act") != "silu" or config.get("use_bias", False):
        raise NotImplementedError("ernie4_5 requires SiLU and unbiased projections")
    if config.get("rope_scaling") is not None:
        raise NotImplementedError("ernie4_5 currently supports unscaled rotary positions")
    return heads * dim, kv * dim


def rotary_tables(length, dim, theta):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    # Round the power before the reciprocal, preserving the upstream FP32
    # frequency construction instead of accumulating position-dependent error.
    powers = np.power(float(theta), exponents).astype(np.float32)
    inverse = np.float32(1) / powers
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


PRECISIONS = ("bf16", "fp32")
# Weights kept as bf16 in a bf16 build; the norms stay fp32.
_BF16_SUFFIXES = (
    ".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight", ".mlp.gate_proj.weight", ".mlp.up_proj.weight", ".mlp.down_proj.weight",
)
_TRT_TYPES = {np.dtype(np.float32): trt.float32, np.dtype(np.float16): trt.float16,
              np.dtype(ml_dtypes.bfloat16): trt.bfloat16, np.dtype(np.int32): trt.int32}


def _is_bf16_weight(name):
    return name in ("model.embed_tokens.weight", "lm_head.weight") or name.endswith(_BF16_SUFFIXES)


def load_weights(root, config, precision="fp32"):
    """Checkpoint tensors by name: bf16 projections, embedding and head in a bf16 build, else fp32."""
    if precision not in PRECISIONS:
        raise ValueError(f"ernie4_5 precision must be one of {PRECISIONS}, not {precision!r}")
    query_width, kv_width = geometry(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {}
        for name in source.keys():
            sixteen = precision == "bf16" and _is_bf16_weight(name)
            weights[name] = source.get_tensor(name).astype(ml_dtypes.bfloat16 if sixteen else np.float32)
    embedding = weights["model.embed_tokens.weight"]
    if embedding.shape != (config["vocab_size"], config["hidden_size"]):
        raise ValueError("ernie4_5 embedding shape disagrees with config")
    if "lm_head.weight" not in weights:
        if not config.get("tie_word_embeddings", False):
            raise ValueError("ernie4_5 checkpoint lacks its untied language head")
        weights["lm_head.weight"] = embedding
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}.self_attn."
        for projection, width in (("q_proj", query_width), ("k_proj", kv_width), ("v_proj", kv_width)):
            if weights[prefix + projection + ".weight"].shape != (width, config["hidden_size"]):
                raise ValueError(f"ernie4_5 invalid {prefix + projection} geometry")
        if weights[prefix + "o_proj.weight"].shape != (config["hidden_size"], query_width):
            raise ValueError("ernie4_5 output projection must consume the explicit attention width")
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.constants = []
        self.shared = {}

    def constant(self, value, dtype=np.float32):
        if not (isinstance(value, np.ndarray) and value.dtype in _TRT_TYPES):
            value = np.asarray(value, dtype=dtype)
        value = np.ascontiguousarray(value)
        self.constants.append(value)
        weights = trt.Weights(_TRT_TYPES[value.dtype], value.ctypes.data, value.size)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def weight(self, name):
        """One constant per checkpoint array; a tied embedding and head share it."""
        value = self.w[name]
        if id(value) not in self.shared:
            self.shared[id(value)] = self.constant(value)
        return self.shared[id(value)]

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

    def linear(self, x, name):
        """``x @ weight.T`` in the weight's type (fp32 or bf16), returned as fp32."""
        weight = self.weight(name + ".weight")
        product = self.n.add_matrix_multiply(self.cast(x, weight.dtype), trt.MatrixOperation.NONE,
                                             weight, trt.MatrixOperation.TRANSPOSE).get_output(0)
        return self.cast(product, trt.float32)

    def norm(self, x, name):
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[self.c["rms_norm_eps"]]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normal = self.binary(x, root, trt.ElementWiseOperation.DIV)
        return self.binary(normal, self.constant(self.w[name + ".weight"].reshape(1, -1)), trt.ElementWiseOperation.PROD)

    def rotate(self, x, heads, cos, sin):
        dim = self.c["head_dim"]
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 2)).get_output(0)
        second = self.n.add_slice(x, (0, 0, 1), (1, heads, dim // 2), (1, 1, 2)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = self.n.add_concatenation([
            self.reshape(negative, (1, heads, dim // 2, 1)),
            self.reshape(first, (1, heads, dim // 2, 1)),
        ])
        concat.axis = 3
        rotated = self.reshape(concat.get_output(0), (1, heads, dim))
        # The upstream table has duplicated halves. ERNIE applies each
        # frequency to one adjacent channel pair in the query and key.
        repeated = []
        for table in (cos, sin):
            half = self.n.add_slice(table, (0, 0, 0), (1, 1, dim // 2), (1, 1, 1)).get_output(0)
            half = self.reshape(half, (1, 1, dim // 2, 1))
            pairs = self.n.add_concatenation([half, half])
            pairs.axis = 3
            repeated.append(self.reshape(pairs.get_output(0), (1, 1, dim)))
        cos, sin = repeated
        out = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                          self.binary(rotated, sin, trt.ElementWiseOperation.PROD))
        return self.reshape(out, (1, heads * dim))

    def build(self):
        heads, kv, dim = self.c["num_attention_heads"], self.c["num_key_value_heads"], self.c["head_dim"]
        groups, kv_width = heads // kv, kv * dim
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        embedding = self.weight("model.embed_tokens.weight")
        x = self.cast(self.n.add_gather(embedding, ids, 0).get_output(0), trt.float32)
        tables = rotary_tables(self.capacity, dim, self.c["rope_theta"])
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
            x = self.binary(x, self.linear(merged.get_output(0), prefix + ".self_attn.o_proj"))
            normalized = self.norm(x, prefix + ".post_attention_layernorm")
            gate = self.linear(normalized, prefix + ".mlp.gate_proj")
            sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            gated = self.binary(gate, sigmoid, trt.ElementWiseOperation.PROD)
            up = self.linear(normalized, prefix + ".mlp.up_proj")
            x = self.binary(x, self.linear(self.binary(gated, up, trt.ElementWiseOperation.PROD),
                                            prefix + ".mlp.down_proj"))
        logits = self.linear(self.norm(x, "model.norm"), "lm_head")
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, verbose=False):
    """One-token decode engine. The weights' types (``load_weights``) pick fp32 or bf16 GEMMs;
    norms, rotary positions, attention, the residual stream, the KV cache and the logits stay fp32.
    """
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, weights, capacity)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("ernie4_5 TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("ernie4_5 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("ernie4_5 does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("ernie4_5 requires text_generation, precision bf16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"ernie4_5 does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("ernie4_5 does not support quantization")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    _, kv_width = geometry(config)
    capacity = request.max_sequence_length or 256
    if capacity > config["max_position_embeddings"]:
        raise ValueError("ernie4_5 sequence capacity exceeds checkpoint positions")
    weights = load_weights(root, config, request.precision)
    writer.set_header(family="ernie4_5", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", compile_engine(config, weights, capacity, request.verbose))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["num_hidden_layers"], "kv_width": kv_width, "max_sequence_length": capacity,
        "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"]})
