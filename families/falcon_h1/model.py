# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Falcon-H1 Mamba-2 state transitions, rotary attention, and MuP scaling."""

import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- registers NumPy BF16 checkpoint storage
import numpy as np
from safetensors import safe_open
import tensorrt as trt


def canonical_config(config):
    result = dict(config)
    result.setdefault("head_dim", config["hidden_size"] // config["num_attention_heads"])
    result["rope_parameters"] = config.get("rope_parameters") or {"rope_type": "default", "rope_theta": config.get("rope_theta", 10000.0)}
    result.setdefault("time_step_limit", (0.0, float("inf")))
    for name in ("embedding_multiplier", "lm_head_multiplier", "attention_in_multiplier", "attention_out_multiplier",
                 "key_multiplier", "ssm_in_multiplier", "ssm_out_multiplier"):
        result.setdefault(name, 1.0)
    result.setdefault("ssm_multipliers", [1.0] * 5)
    result.setdefault("mlp_multipliers", [1.0] * 2)
    return result


def geometry(config):
    if config.get("model_type") != "falcon_h1":
        raise ValueError("falcon_h1 requires model_type=falcon_h1")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "mamba_n_heads", "mamba_n_groups", "mamba_d_head", "mamba_d_state", "mamba_d_conv",
                "vocab_size", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"falcon_h1 requires positive integer {key}")
    value = canonical_config(config)
    dim = value["head_dim"]
    inner = config.get("mamba_d_ssm") or int(config.get("mamba_expand", 2) * config["hidden_size"])
    if type(dim) is not int or dim <= 0 or dim % 2 or config["num_attention_heads"] % config["num_key_value_heads"]:
        raise ValueError("falcon_h1 requires even rotary width and divisible query/KV heads")
    if inner != config["mamba_n_heads"] * config["mamba_d_head"] or config["mamba_n_heads"] % config["mamba_n_groups"]:
        raise ValueError("falcon_h1 Mamba heads and groups must match the explicit SSM width")
    if config.get("mamba_rms_norm", True) or config.get("hidden_act", "silu") != "silu":
        raise NotImplementedError("falcon_h1 currently supports SiLU and the ungated-normalization Tiny profile")
    if any(config.get(name, False) for name in ("attention_bias", "mlp_bias", "mamba_proj_bias", "projectors_bias")) or not config.get("mamba_conv_bias", True):
        raise NotImplementedError("falcon_h1 requires unbiased projections and biased convolution")
    if config.get("sliding_window") is not None or config.get("attn_layer_indices") is not None:
        raise NotImplementedError("falcon_h1 supports full attention at every hybrid layer")
    if value["rope_parameters"].get("rope_type", "default") != "default" or config.get("rope_scaling") is not None:
        raise NotImplementedError("falcon_h1 requires unscaled rotary positions")
    if len(value["ssm_multipliers"]) != 5 or len(value["mlp_multipliers"]) != 2:
        raise ValueError("falcon_h1 requires five SSM multipliers and two MLP multipliers")
    return dim, inner, inner + 2 * config["mamba_n_groups"] * config["mamba_d_state"]


def state_specs(config, capacity):
    dim, inner, conv = geometry(config)
    result = []
    for layer in range(config["num_hidden_layers"]):
        for component, shape in (("conv", [conv, config["mamba_d_conv"]]), ("ssm", [inner, config["mamba_d_state"]]),
                                 ("k", [capacity, config["num_key_value_heads"] * dim]), ("v", [capacity, config["num_key_value_heads"] * dim])):
            result.append({"input": f"past_{component}_{layer}", "output": f"present_{component}_{layer}", "shape": shape})
    return result


def rotary_tables(length, dim, theta):
    exponent = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    inverse = np.float32(1) / np.power(float(theta), exponent).astype(np.float32)
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def load_weights(root, config):
    dim, inner, conv = geometry(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {name: source.get_tensor(name).astype(np.float32) for name in source.keys()}
    if "lm_head.weight" not in weights:
        if not config.get("tie_word_embeddings", False):
            raise ValueError("falcon_h1 checkpoint lacks its untied language head")
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    width, mlp, mh = config["hidden_size"], config["intermediate_size"], config["mamba_n_heads"]
    required = {"model.embed_tokens.weight": (config["vocab_size"], width), "lm_head.weight": (config["vocab_size"], width),
                "model.final_layernorm.weight": (width,)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        for name in ("input_layernorm", "pre_ff_layernorm"):
            required[prefix + "." + name + ".weight"] = (width,)
        for name, shape in (("in_proj.weight", (inner + conv + mh, width)), ("out_proj.weight", (width, inner)),
                            ("conv1d.weight", (conv, 1, config["mamba_d_conv"])), ("conv1d.bias", (conv,)),
                            ("dt_bias", (mh,)), ("A_log", (mh,)), ("D", (mh,))):
            required[prefix + ".mamba." + name] = shape
        for name, shape in (("q_proj.weight", (config["num_attention_heads"] * dim, width)),
                            ("k_proj.weight", (config["num_key_value_heads"] * dim, width)),
                            ("v_proj.weight", (config["num_key_value_heads"] * dim, width)),
                            ("o_proj.weight", (width, config["num_attention_heads"] * dim))):
            required[prefix + ".self_attn." + name] = shape
        for name, shape in (("gate_proj.weight", (mlp, width)), ("up_proj.weight", (mlp, width)), ("down_proj.weight", (width, mlp))):
            required[prefix + ".feed_forward." + name] = shape
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"falcon_h1 missing or invalid checkpoint tensor: {name}, expected {shape}")
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity):
        self.n, self.c, self.w, self.capacity = network, canonical_config(config), weights, capacity
        self.dim, self.inner, self.conv_width = geometry(config)
        self.constants = []

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(self, x, name):
        x = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
            self.constant(self.w[name + ".weight"].T), trt.MatrixOperation.NONE).get_output(0)
        if name + ".bias" in self.w:
            x = self.binary(x, self.constant(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name):
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[self.c.get("rms_norm_eps", 1e-5)]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        normal = self.binary(x, inverse, trt.ElementWiseOperation.PROD)
        return self.binary(self.constant(self.w[name + ".weight"].reshape(1, -1)), normal, trt.ElementWiseOperation.PROD)

    def silu(self, x):
        return self.binary(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0), trt.ElementWiseOperation.PROD)

    def scale(self, x, value):
        return self.binary(x, self.constant(np.full((1,) * len(x.shape), value)), trt.ElementWiseOperation.PROD)

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)
        return x

    def rotate(self, x, heads, cos, sin):
        dim = self.dim
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = self.n.add_concatenation([negative, first])
        concat.axis = 2
        output = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                             self.binary(concat.get_output(0), sin, trt.ElementWiseOperation.PROD))
        return self.reshape(output, (1, heads * dim))

    def mamba(self, x, layer):
        inner, conv, heads, head_dim, state, groups = (self.inner, self.conv_width, self.c["mamba_n_heads"],
            self.c["mamba_d_head"], self.c["mamba_d_state"], self.c["mamba_n_groups"])
        kernel = self.c["mamba_d_conv"]
        prefix = f"model.layers.{layer}.mamba"
        projected = self.linear(self.scale(x, self.c["ssm_in_multiplier"]), prefix + ".in_proj")
        lengths = [inner, inner, groups * state, groups * state, heads]
        mup = np.concatenate([np.full(length, factor, np.float32) for length, factor in zip(lengths, self.c["ssm_multipliers"])])
        projected = self.binary(projected, self.constant(mup.reshape(1, -1)), trt.ElementWiseOperation.PROD)
        gate = self.n.add_slice(projected, (0, 0), (1, inner), (1, 1)).get_output(0)
        current = self.n.add_slice(projected, (0, inner), (1, conv), (1, 1)).get_output(0)
        dt = self.n.add_slice(projected, (0, inner + conv), (1, heads), (1, 1)).get_output(0)
        past_conv = self.n.add_input(f"past_conv_{layer}", trt.float32, (conv, kernel))
        shifted = self.n.add_slice(past_conv, (0, 1), (conv, kernel - 1), (1, 1)).get_output(0)
        concat = self.n.add_concatenation([shifted, self.reshape(current, (conv, 1))])
        concat.axis = 1
        present_conv = self.output(concat.get_output(0), f"present_conv_{layer}")
        product = self.binary(present_conv, self.constant(self.w[prefix + ".conv1d.weight"].reshape(conv, kernel)), trt.ElementWiseOperation.PROD)
        convolved = self.n.add_reduce(product, trt.ReduceOperation.SUM, 1 << 1, False).get_output(0)
        convolved = self.silu(self.binary(convolved, self.constant(self.w[prefix + ".conv1d.bias"])))
        u, b, c = [self.n.add_slice(convolved, (start,), (length,), (1,)).get_output(0)
                   for start, length in ((0, inner), (inner, groups * state), (inner + groups * state, groups * state))]
        dt = self.binary(dt, self.constant(self.w[prefix + ".dt_bias"].reshape(1, heads)))
        dt = self.n.add_activation(dt, trt.ActivationType.SOFTPLUS).get_output(0)
        low, high = self.c["time_step_limit"]
        if low > 0:
            dt = self.binary(dt, self.constant([[low]]), trt.ElementWiseOperation.MAX)
        if np.isfinite(high):
            dt = self.binary(dt, self.constant([[high]]), trt.ElementWiseOperation.MIN)
        dt = self.reshape(dt, (heads, 1, 1))
        a = self.constant(-np.exp(self.w[prefix + ".A_log"]).reshape(heads, 1, 1))
        decay = self.n.add_unary(self.binary(dt, a, trt.ElementWiseOperation.PROD), trt.UnaryOperation.EXP).get_output(0)
        expanded = []
        for values in (b, c):
            values = self.reshape(values, (groups, 1, state))
            values = self.binary(values, self.constant(np.zeros((groups, heads // groups, state))))
            expanded.append(self.reshape(values, (heads, 1, state)))
        b, c = expanded
        u = self.reshape(u, (heads, head_dim, 1))
        delta = self.binary(self.binary(dt, b, trt.ElementWiseOperation.PROD), u, trt.ElementWiseOperation.PROD)
        past_ssm = self.n.add_input(f"past_ssm_{layer}", trt.float32, (inner, state))
        previous = self.reshape(past_ssm, (heads, head_dim, state))
        updated = self.binary(self.binary(previous, decay, trt.ElementWiseOperation.PROD), delta)
        self.output(self.reshape(updated, (inner, state)), f"present_ssm_{layer}")
        scanned = self.n.add_matrix_multiply(updated, trt.MatrixOperation.NONE, c, trt.MatrixOperation.TRANSPOSE).get_output(0)
        skip = self.binary(u, self.constant(self.w[prefix + ".D"].reshape(heads, 1, 1)), trt.ElementWiseOperation.PROD)
        y = self.reshape(self.binary(scanned, skip), (1, inner))
        y = self.binary(y, self.silu(gate), trt.ElementWiseOperation.PROD)
        return self.linear(y, prefix + ".out_proj")

    def attention(self, x, layer, mask, insert, cos, sin):
        heads, kv, dim = self.c["num_attention_heads"], self.c["num_key_value_heads"], self.dim
        groups, width = heads // kv, kv * dim
        prefix = f"model.layers.{layer}.self_attn"
        x = self.scale(x, self.c["attention_in_multiplier"])
        query = self.rotate(self.linear(x, prefix + ".q_proj"), heads, cos, sin)
        key = self.rotate(self.scale(self.linear(x, prefix + ".k_proj"), self.c["key_multiplier"]), kv, cos, sin)
        value = self.linear(x, prefix + ".v_proj")
        caches = []
        for component, current in (("k", key), ("v", value)):
            past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, width))
            output = self.output(self.n.add_select(insert, current, past).get_output(0), f"present_{component}_{layer}")
            transposed = self.reshape(output, (self.capacity, kv, dim), (1, 0, 2))
            caches.append(self.reshape(transposed, (kv, 1, self.capacity, dim)))
        query = self.reshape(query, (1, kv, groups, dim), (1, 2, 0, 3))
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
        scores = self.scale(scores, dim ** -0.5)
        probabilities = self.n.add_softmax(self.binary(scores, mask))
        probabilities.axes = 1 << 3
        context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, caches[1], trt.MatrixOperation.NONE).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (2, 0, 1, 3)
        merged.reshape_dims = (1, heads * dim)
        return self.linear(merged.get_output(0), prefix + ".o_proj")

    def build(self):
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        tables = rotary_tables(self.capacity, self.dim, self.c["rope_parameters"]["rope_theta"])
        cos, sin = [self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                 (1, 1, self.dim)) for table in tables]
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.n.add_cast(self.binary(indices, position, trt.ElementWiseOperation.GREATER), trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        x = self.n.add_gather(self.constant(self.w["model.embed_tokens.weight"]), ids, 0).get_output(0)
        x = self.scale(x, self.c["embedding_multiplier"])
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            normal = self.norm(x, prefix + ".input_layernorm")
            ssm = self.scale(self.mamba(normal, layer), self.c["ssm_out_multiplier"])
            attention = self.scale(self.attention(normal, layer, mask, insert, cos, sin), self.c["attention_out_multiplier"])
            x = self.binary(x, self.binary(ssm, attention))
            normal = self.norm(x, prefix + ".pre_ff_layernorm")
            gate = self.silu(self.scale(self.linear(normal, prefix + ".feed_forward.gate_proj"), self.c["mlp_multipliers"][0]))
            up = self.linear(normal, prefix + ".feed_forward.up_proj")
            feed_forward = self.linear(self.binary(gate, up, trt.ElementWiseOperation.PROD), prefix + ".feed_forward.down_proj")
            x = self.binary(x, self.scale(feed_forward, self.c["mlp_multipliers"][1]))
        logits = self.linear(self.norm(x, "model.final_layernorm"), "lm_head")
        self.output(self.scale(logits, self.c["lm_head_multiplier"]), "logits")


def compile_engine(config, weights, capacity, verbose=False):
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
        raise RuntimeError("falcon_h1 TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("falcon_h1 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("falcon_h1 does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision != "fp32" or request.backend != "trt":
        raise ValueError("falcon_h1 requires text_generation, precision=fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"falcon_h1 does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("falcon_h1 does not support quantization")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    generation_path = root / "generation_config.json"
    generation = json.loads(generation_path.read_text()) if generation_path.is_file() else {}
    eos_ids = generation.get("eos_token_id")
    if eos_ids is None:
        eos_ids = config["eos_token_id"]
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    if not eos_ids or any(type(id_) is not int or not 0 <= id_ < config["vocab_size"] for id_ in eos_ids):
        raise ValueError("falcon_h1 invalid checkpoint EOS IDs")
    capacity = request.max_sequence_length or 256
    if capacity > config["max_position_embeddings"]:
        raise ValueError("falcon_h1 sequence capacity exceeds checkpoint positions")
    weights = load_weights(root, config)
    writer.set_header(family="falcon_h1", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", compile_engine(config, weights, capacity, request.verbose))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "max_sequence_length": capacity, "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"],
        "eos_token_ids": eos_ids, "states": state_specs(config, capacity)})
