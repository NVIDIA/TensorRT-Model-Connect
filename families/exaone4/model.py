# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EXAONE post-normalized blocks, per-head QK norm, and hybrid NoPE/RoPE."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
import tensorrt as trt
import zstandard

PRECISIONS = ("fp32", "bf16")


class Graph:
    def __init__(self, network, config, weights, capacity, precision="fp32"):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.precision = precision
        self.constants = []

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def typed_constant(self, value, dtype):
        value = np.ascontiguousarray(value)
        self.constants.append(value)
        weights = trt.Weights(dtype, value.ctypes.data, value.size)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def cast(self, x, dtype):
        return self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(self, x, name):
        if self.precision == "fp32":
            return self.n.add_matrix_multiply(
                x,
                trt.MatrixOperation.NONE,
                self.constant(self.w[name + ".weight"]),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        # bf16 GEMMs with fp32 accumulation; norms, attention, and the residual stay fp32.
        weight = self.w[name + ".weight"].astype(ml_dtypes.bfloat16, copy=False)
        product = self.n.add_matrix_multiply(
            self.cast(x, trt.bfloat16),
            trt.MatrixOperation.NONE,
            self.typed_constant(weight, trt.bfloat16),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return self.cast(product, trt.float32)

    def norm(self, x, name):
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[self.c["rms_norm_eps"]]]))
        inverse = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(x, inverse, trt.ElementWiseOperation.DIV)
        return self.binary(
            normalized,
            self.constant(self.w[name + ".weight"].reshape(1, -1)),
            trt.ElementWiseOperation.PROD,
        )

    def rotate(self, x, heads, cosine, sine):
        dim = self.c["head_dim"]
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (1, heads, dim // 2), (1, 1, 1)).get_output(
            0
        )
        rotated = self.n.add_concatenation(
            [self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0), first]
        )
        rotated.axis = 2
        hidden = self.binary(
            self.binary(x, cosine, trt.ElementWiseOperation.PROD),
            self.binary(rotated.get_output(0), sine, trt.ElementWiseOperation.PROD),
        )
        return self.reshape(hidden, (1, heads * dim))

    def output(self, tensor, name):
        tensor.name = name
        self.n.mark_output(tensor)

    def embedding(self):
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        table = self.w["model.embed_tokens.weight"]
        if self.precision == "fp32":
            table = self.constant(table)
        else:
            table = self.typed_constant(table.astype(ml_dtypes.bfloat16, copy=False), trt.bfloat16)
        hidden = self.n.add_gather(table, ids, 0).get_output(0)
        if self.precision != "fp32":
            hidden = self.cast(hidden, trt.float32)
        self.output(hidden, "hidden")

    def head(self):
        hidden = self.n.add_input("hidden", trt.float32, (1, self.c["hidden_size"]))
        self.output(self.linear(self.norm(hidden, "model.norm"), "lm_head"), "logits")

    def block(self, first, last):
        c = self.c
        heads, kv, dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        width, kv_width, groups = c["hidden_size"], kv * dim, heads // kv
        hidden = self.n.add_input("hidden", trt.float32, (1, width))
        position = self.n.add_input("position", trt.int32, (1,))
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        stale_position = self.binary(
            position, self.constant([c["sliding_window"]], np.int32), trt.ElementWiseOperation.SUB
        )
        stale = self.binary(indices, stale_position, trt.ElementWiseOperation.LESS)
        stale_equal = self.binary(indices, stale_position, trt.ElementWiseOperation.EQUAL)
        stale = self.binary(stale, stale_equal, trt.ElementWiseOperation.OR)
        sliding = self.binary(future, stale, trt.ElementWiseOperation.OR)
        masks = []
        for mask in (future, sliding):
            mask = self.n.add_cast(mask, trt.float32).get_output(0)
            masks.append(
                self.reshape(
                    self.binary(mask, self.constant([-1e9]), trt.ElementWiseOperation.PROD),
                    (1, 1, 1, self.capacity),
                )
            )
        insert = self.reshape(
            self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1)
        )
        cosine, sine = [
            self.reshape(
                self.n.add_gather(self.constant(table), position, 0).get_output(0), (1, 1, dim)
            )
            for table in rotary_tables(self.capacity, c)
        ]
        for layer in range(first, last):
            prefix = f"model.layers.{layer}"
            query = self.linear(hidden, prefix + ".self_attn.q_proj")
            key = self.linear(hidden, prefix + ".self_attn.k_proj")
            value = self.linear(hidden, prefix + ".self_attn.v_proj")
            query = self.reshape(
                self.norm(self.reshape(query, (heads, dim)), prefix + ".self_attn.q_norm"),
                (1, heads * dim),
            )
            key = self.reshape(
                self.norm(self.reshape(key, (kv, dim)), prefix + ".self_attn.k_norm"), (1, kv_width)
            )
            is_sliding = c["layer_types"][layer] == "sliding_attention"
            # EXAONE uses RoPE on local layers and NoPE on global layers.
            if is_sliding:
                query = self.rotate(query, heads, cosine, sine)
                key = self.rotate(key, kv, cosine, sine)
            caches = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(
                    f"past_{component}_{layer}", trt.float32, (self.capacity, kv_width)
                )
                present = self.n.add_select(insert, current, past).get_output(0)
                self.output(present, f"present_{component}_{layer}")
                transposed = self.reshape(present, (self.capacity, kv, dim), (1, 0, 2))
                caches.append(self.reshape(transposed, (kv, 1, self.capacity, dim)))
            query = self.reshape(query, (1, kv, groups, dim), (1, 2, 0, 3))
            scores = self.n.add_matrix_multiply(
                query, trt.MatrixOperation.NONE, caches[0], trt.MatrixOperation.TRANSPOSE
            ).get_output(0)
            scores = self.binary(
                scores, self.constant([[[[dim**-0.5]]]]), trt.ElementWiseOperation.PROD
            )
            scores = self.binary(scores, masks[1 if is_sliding else 0])
            probabilities = self.n.add_softmax(scores)
            probabilities.axes = 1 << 3
            context = self.n.add_matrix_multiply(
                probabilities.get_output(0),
                trt.MatrixOperation.NONE,
                caches[1],
                trt.MatrixOperation.NONE,
            ).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose = (2, 0, 1, 3)
            merged.reshape_dims = (1, heads * dim)
            branch = self.norm(
                self.linear(merged.get_output(0), prefix + ".self_attn.o_proj"),
                prefix + ".post_attention_layernorm",
            )
            hidden = self.binary(hidden, branch)
            gate = self.linear(hidden, prefix + ".mlp.gate_proj")
            sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            gate = self.binary(gate, sigmoid, trt.ElementWiseOperation.PROD)
            up = self.linear(hidden, prefix + ".mlp.up_proj")
            branch = self.linear(
                self.binary(gate, up, trt.ElementWiseOperation.PROD), prefix + ".mlp.down_proj"
            )
            hidden = self.binary(hidden, self.norm(branch, prefix + ".post_feedforward_layernorm"))
        self.output(hidden, "next_hidden")


def rotary_tables(length, config):
    dim = config["head_dim"]
    theta = config.get("rope_theta", 10000.0)
    parameters = config.get("rope_parameters") or config.get("rope_scaling") or {}
    theta = parameters.get("rope_theta", theta)
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    frequencies = np.float32(1) / np.power(float(theta), exponents).astype(np.float32)
    if parameters.get("rope_type", parameters.get("type", "default")) == "llama3":
        factor = np.float32(parameters["factor"])
        low, high = (
            np.float32(parameters["low_freq_factor"]),
            np.float32(parameters["high_freq_factor"]),
        )
        original = np.float32(parameters["original_max_position_embeddings"])
        wavelength = np.float32(2 * np.pi) / frequencies
        scaled = np.where(wavelength > original / low, frequencies / factor, frequencies)
        smooth = (original / wavelength - low) / (high - low)
        medium = (np.float32(1) - smooth) * scaled / factor + smooth * scaled
        frequencies = np.where(
            (wavelength <= original / low) & (wavelength >= original / high), medium, scaled
        )
    angles = np.arange(length, dtype=np.float32)[:, None] * frequencies[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def compile_engine(
    config,
    weights,
    capacity,
    mode,
    first=0,
    last=0,
    verbose=False,
    precision="fp32",
):
    if precision not in PRECISIONS:
        raise ValueError("exaone4 precision must be fp32 or bf16")
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, weights, capacity, precision)
    if mode == "embedding":
        graph.embedding()
    elif mode == "head":
        graph.head()
    elif mode == "block":
        graph.block(first, last)
    else:
        raise ValueError("exaone4 engine mode must be embedding, block, or head")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"exaone4 TensorRT {mode} build failed")
    del graph, network, options, builder
    gc.collect()
    return bytes(plan)


def validate_config(config):
    if config.get("model_type") != "exaone4":
        raise ValueError("exaone4 requires model_type=exaone4")
    for name in (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "vocab_size",
        "intermediate_size",
        "max_position_embeddings",
        "sliding_window",
    ):
        if type(config.get(name)) is not int or config[name] <= 0:
            raise ValueError(f"exaone4 requires positive integer {name}")
    for name in ("bos_token_id", "eos_token_id"):
        token_id = config.get(name)
        if type(token_id) is not int or not 0 <= token_id < config["vocab_size"]:
            raise ValueError(f"exaone4 requires a scalar {name} in the vocabulary")
    if config["num_attention_heads"] % config["num_key_value_heads"] or config["head_dim"] % 2:
        raise ValueError("exaone4 requires divisible query/KV heads and an even rotary width")
    if config.get("hidden_act") != "silu" or config.get("tie_word_embeddings", False):
        raise NotImplementedError(
            "exaone4 requires SiLU and separate checkpoint embeddings/output weights"
        )
    types = config.get("layer_types", [])
    if len(types) != config["num_hidden_layers"] or any(
        value not in ("sliding_attention", "full_attention") for value in types
    ):
        raise ValueError("exaone4 requires one explicit local/global attention type per layer")
    parameters = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if parameters.get("rope_type", parameters.get("type", "default")) not in ("default", "llama3"):
        raise NotImplementedError("exaone4 supports default and Llama 3 rotary frequencies")
    return config


def required_shapes(config):
    validate_config(config)
    width, inner, dim = config["hidden_size"], config["intermediate_size"], config["head_dim"]
    query, kv = config["num_attention_heads"] * dim, config["num_key_value_heads"] * dim
    shapes = {
        "model.embed_tokens.weight": (config["vocab_size"], width),
        "model.norm.weight": (width,),
        "lm_head.weight": (config["vocab_size"], width),
    }
    for layer in range(config["num_hidden_layers"]):
        p = f"model.layers.{layer}"
        for name in ("post_attention_layernorm", "post_feedforward_layernorm"):
            shapes[p + "." + name + ".weight"] = (width,)
        for name in ("q_norm", "k_norm"):
            shapes[p + ".self_attn." + name + ".weight"] = (dim,)
        for name, shape in (
            ("self_attn.q_proj", (query, width)),
            ("self_attn.k_proj", (kv, width)),
            ("self_attn.v_proj", (kv, width)),
            ("self_attn.o_proj", (width, query)),
            ("mlp.gate_proj", (inner, width)),
            ("mlp.up_proj", (inner, width)),
            ("mlp.down_proj", (width, inner)),
        ):
            shapes[p + "." + name + ".weight"] = shape
    return shapes


def load_weights(root, config, names, dtype=np.float32):
    shapes, weights = required_shapes(config), {}
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    names = set(names)
    for name in names:
        if name not in shapes or name not in index:
            raise ValueError(f"exaone4 checkpoint index omits {name}")
    for shard in sorted({index[name] for name in names}):
        if (
            not isinstance(shard, str)
            or Path(shard).name != shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError("exaone4 checkpoint index contains an unsafe shard path")
        with safe_open(str(root / shard), framework="numpy") as source:
            keys = set(source.keys())
            for name in names:
                if index[name] != shard:
                    continue
                if name not in keys or tuple(source.get_slice(name).get_shape()) != shapes[name]:
                    raise ValueError(
                        f"exaone4 invalid checkpoint tensor {name}, expected {shapes[name]}"
                    )
                weights[name] = source.get_tensor(name).astype(dtype, copy=False)
    return weights


def engine_groups(config):
    yield "embedding.plan", "embedding", 0, 0, {"model.embed_tokens.weight"}
    all_shapes = required_shapes(config)
    for first in range(0, config["num_hidden_layers"], 4):
        last = min(first + 4, config["num_hidden_layers"])
        prefixes = tuple(f"model.layers.{layer}." for layer in range(first, last))
        names = {name for name in all_shapes if name.startswith(prefixes)}
        yield f"block_{first}.plan", "block", first, last, names
    yield "head.plan", "head", 0, 0, {"model.norm.weight", "lm_head.weight"}


def tokenizer_bytes(root):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False)
    return tokenizer.backend_tokenizer.to_str().encode()


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("exaone4 does not support dynamic_kv_cache")
    if (
        request.task != "text_generation"
        or request.precision not in PRECISIONS
        or request.backend != "trt"
    ):
        raise ValueError("exaone4 requires text_generation, precision fp32 or bf16, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None),
        ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"exaone4 does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("exaone4 does not support quantization")
    root = Path(request.model_dir)
    config = validate_config(json.loads((root / "config.json").read_text()))
    capacity = request.max_sequence_length or 128
    if capacity > config["max_position_embeddings"]:
        raise ValueError("exaone4 cache capacity exceeds the checkpoint positions")
    encoded_tokenizer = tokenizer_bytes(root)
    writer.set_header(family="exaone4", task=request.task, backend=request.backend)
    blocks = []
    plan_sizes = {}
    compressor = zstandard.ZstdCompressor(level=3, threads=2, write_checksum=True)
    # Bound build memory while preserving arithmetic, precision, and model state.
    for section, mode, first, last, names in engine_groups(config):
        dtype = np.float32 if request.precision == "fp32" else ml_dtypes.bfloat16
        weights = load_weights(root, config, names, dtype)
        plan = compile_engine(
            config,
            weights,
            capacity,
            mode,
            first,
            last,
            request.verbose,
            request.precision,
        )
        section += ".zst"
        plan_sizes[section] = len(plan)
        writer.add_bytes(section, compressor.compress(plan))
        del weights, plan
        gc.collect()
        if mode == "block":
            blocks.append({"section": section, "first": first, "last": last})
    writer.add_bytes("tokenizer.json", encoded_tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "schema_version": 2,
            "plan_encoding": "zstd",
            "plan_sizes": plan_sizes,
            "blocks": blocks,
            "hidden_size": config["hidden_size"],
            "num_layers": config["num_hidden_layers"],
            "kv_width": config["num_key_value_heads"] * config["head_dim"],
            "vocab_size": config["vocab_size"],
            "max_sequence_length": capacity,
            "bos_token_id": config["bos_token_id"],
            "eos_token_id": config["eos_token_id"],
        },
    )
