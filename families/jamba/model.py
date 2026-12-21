# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Jamba Mamba-1 recurrence, grouped attention, and unnormalized top-k experts."""

import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- registers NumPy BF16 checkpoint storage
import numpy as np
from safetensors import safe_open
import tensorrt as trt


def layout(config):
    return [("attention" if i % config["attn_layer_period"] == config["attn_layer_offset"] else "mamba",
             config["num_experts"] if i % config["expert_layer_period"] == config["expert_layer_offset"] else 1)
            for i in range(config["num_hidden_layers"])]


def geometry(config):
    if config.get("model_type") != "jamba":
        raise ValueError("jamba requires model_type=jamba")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "num_experts", "num_experts_per_tok", "vocab_size", "max_position_embeddings", "attn_layer_period",
                "expert_layer_period", "mamba_expand", "mamba_d_conv", "mamba_d_state", "mamba_dt_rank"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"jamba requires positive integer {key}")
    for side in ("attn", "expert"):
        value = config.get(side + "_layer_offset")
        if type(value) is not int or value < 0 or value >= config[side + "_layer_period"]:
            raise ValueError(f"jamba invalid {side} layer offset")
    if config["hidden_size"] % config["num_attention_heads"] or config["num_attention_heads"] % config["num_key_value_heads"]:
        raise ValueError("jamba requires divisible query and KV head geometry")
    if config["num_experts_per_tok"] > config["num_experts"]:
        raise ValueError("jamba active experts exceed the expert count")
    if config.get("hidden_act", "silu") != "silu" or config.get("mamba_proj_bias", False) or not config.get("mamba_conv_bias", True):
        raise NotImplementedError("jamba requires SiLU, biased convolution, and unbiased Mamba projections")
    if config.get("sliding_window") is not None:
        raise NotImplementedError("jamba supports full-context causal attention")
    if {kind for kind, _ in layout(config)} != {"mamba", "attention"}:
        raise NotImplementedError("jamba requires a hybrid attention/Mamba layer layout")
    default_dim = config["hidden_size"] // config["num_attention_heads"]
    dim = config.get("head_dim", default_dim)
    if type(dim) is not int or dim <= 0:
        raise ValueError("jamba requires a positive attention head dimension")
    return dim


def state_specs(config, capacity):
    dim = geometry(config)
    inner = config["mamba_expand"] * config["hidden_size"]
    result = []
    for layer, (kind, _) in enumerate(layout(config)):
        shapes = (("k", [capacity, config["num_key_value_heads"] * dim]), ("v", [capacity, config["num_key_value_heads"] * dim])) if kind == "attention" else (
            ("conv", [inner, config["mamba_d_conv"]]), ("ssm", [inner, config["mamba_d_state"]]))
        for component, shape in shapes:
            result.append({"input": f"past_{component}_{layer}", "output": f"present_{component}_{layer}", "shape": shape})
    return result


def load_weights(root, config):
    dim = geometry(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {name: source.get_tensor(name).astype(np.float32) for name in source.keys()}
    width, mlp = config["hidden_size"], config["intermediate_size"]
    inner, state, rank, conv = config["mamba_expand"] * width, config["mamba_d_state"], config["mamba_dt_rank"], config["mamba_d_conv"]
    required = {"model.embed_tokens.weight": (config["vocab_size"], width), "lm_head.weight": (config["vocab_size"], width),
                "model.final_layernorm.weight": (width,)}
    for layer, (kind, experts) in enumerate(layout(config)):
        prefix = f"model.layers.{layer}"
        for name in ("input_layernorm", "pre_ff_layernorm"):
            required[prefix + "." + name + ".weight"] = (width,)
        if kind == "attention":
            for name, output in (("q_proj", width), ("k_proj", config["num_key_value_heads"] * dim),
                                 ("v_proj", config["num_key_value_heads"] * dim), ("o_proj", width)):
                required[prefix + ".self_attn." + name + ".weight"] = (output, width)
        else:
            for name, shape in (("in_proj.weight", (2 * inner, width)), ("out_proj.weight", (width, inner)),
                                ("conv1d.weight", (inner, 1, conv)), ("conv1d.bias", (inner,)),
                                ("x_proj.weight", (rank + 2 * state, inner)), ("dt_proj.weight", (inner, rank)),
                                ("dt_proj.bias", (inner,)), ("dt_layernorm.weight", (rank,)),
                                ("b_layernorm.weight", (state,)), ("c_layernorm.weight", (state,)),
                                ("A_log", (inner, state)), ("D", (inner,))):
                required[prefix + ".mamba." + name] = shape
        if experts > 1:
            required[prefix + ".feed_forward.router.weight"] = (experts, width)
        for expert in range(experts):
            base = prefix + ".feed_forward." + (f"experts.{expert}." if experts > 1 else "")
            for name, shape in (("gate_proj.weight", (mlp, width)), ("up_proj.weight", (mlp, width)), ("down_proj.weight", (width, mlp))):
                required[base + name] = shape
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"jamba missing or invalid checkpoint tensor: {name}, expected {shape}")
    for layer, (_, experts) in enumerate(layout(config)):
        if experts == 1:
            continue
        prefix = f"model.layers.{layer}.feed_forward"
        weights[prefix + ".gate_up"] = np.stack([np.concatenate((
            weights[f"{prefix}.experts.{i}.gate_proj.weight"].T,
            weights[f"{prefix}.experts.{i}.up_proj.weight"].T), axis=1) for i in range(experts)])
        weights[prefix + ".down"] = np.stack([weights[f"{prefix}.experts.{i}.down_proj.weight"].T for i in range(experts)])
        for i in range(experts):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                del weights[f"{prefix}.experts.{i}.{projection}.weight"]
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.dim = geometry(config)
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
        variance = self.binary(variance, self.constant([[self.c.get("rms_norm_eps", 1e-6)]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        normal = self.binary(x, inverse, trt.ElementWiseOperation.PROD)
        return self.binary(self.constant(self.w[name + ".weight"].reshape(1, -1)), normal, trt.ElementWiseOperation.PROD)

    def moe(self, x, prefix):
        top_k, inner, width = self.c["num_experts_per_tok"], self.c["intermediate_size"], self.c["hidden_size"]
        probabilities = self.n.add_softmax(self.linear(x, prefix + ".router"))
        probabilities.axes = 1 << 1
        selected = self.n.add_topk(probabilities.get_output(0), trt.TopKOperation.MAX, top_k, 1 << 1).get_output(1)
        # Upstream accumulates experts in ascending expert order.
        selected = self.n.add_topk(selected, trt.TopKOperation.MIN, top_k, 1 << 1).get_output(0)
        selected = self.reshape(selected, (top_k,))
        scores = self.n.add_gather(probabilities.get_output(0), selected, 1).get_output(0)
        up = self.n.add_gather(self.constant(self.w[prefix + ".gate_up"]), selected, 0).get_output(0)
        down = self.n.add_gather(self.constant(self.w[prefix + ".down"]), selected, 0).get_output(0)
        projected = self.n.add_matrix_multiply(self.reshape(x, (1, 1, width)), trt.MatrixOperation.NONE,
                                               up, trt.MatrixOperation.NONE).get_output(0)
        gate = self.n.add_slice(projected, (0, 0, 0), (top_k, 1, inner), (1, 1, 1)).get_output(0)
        value = self.n.add_slice(projected, (0, 0, inner), (top_k, 1, inner), (1, 1, 1)).get_output(0)
        sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        gated = self.binary(self.binary(gate, sigmoid, trt.ElementWiseOperation.PROD), value, trt.ElementWiseOperation.PROD)
        output = self.n.add_matrix_multiply(gated, trt.MatrixOperation.NONE, down, trt.MatrixOperation.NONE).get_output(0)
        weighted = self.binary(output, self.reshape(scores, (top_k, 1, 1)), trt.ElementWiseOperation.PROD)
        reduced = self.n.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 0, False).get_output(0)
        return self.reshape(reduced, (1, width))

    def silu(self, x):
        return self.binary(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0), trt.ElementWiseOperation.PROD)

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)
        return x

    def mamba(self, x, layer):
        inner, state, rank, conv = (self.c["mamba_expand"] * self.c["hidden_size"], self.c["mamba_d_state"],
                                    self.c["mamba_dt_rank"], self.c["mamba_d_conv"])
        prefix = f"model.layers.{layer}.mamba"
        projected = self.linear(x, prefix + ".in_proj")
        current = self.n.add_slice(projected, (0, 0), (1, inner), (1, 1)).get_output(0)
        gate = self.n.add_slice(projected, (0, inner), (1, inner), (1, 1)).get_output(0)
        past_conv = self.n.add_input(f"past_conv_{layer}", trt.float32, (inner, conv))
        shifted = self.n.add_slice(past_conv, (0, 1), (inner, conv - 1), (1, 1)).get_output(0)
        concat = self.n.add_concatenation([shifted, self.reshape(current, (inner, 1))])
        concat.axis = 1
        present_conv = self.output(concat.get_output(0), f"present_conv_{layer}")
        product = self.binary(present_conv, self.constant(self.w[prefix + ".conv1d.weight"].reshape(inner, conv)), trt.ElementWiseOperation.PROD)
        summed = self.n.add_reduce(product, trt.ReduceOperation.SUM, 1 << 1, False).get_output(0)
        summed = self.binary(summed, self.constant(self.w[prefix + ".conv1d.bias"]))
        u = self.reshape(self.silu(summed), (1, inner))
        parameters = self.linear(u, prefix + ".x_proj")
        time, b, c = [self.n.add_slice(parameters, (0, start), (1, width), (1, 1)).get_output(0)
                       for start, width in ((0, rank), (rank, state), (rank + state, state))]
        time = self.norm(time, prefix + ".dt_layernorm")
        b = self.norm(b, prefix + ".b_layernorm")
        c = self.norm(c, prefix + ".c_layernorm")
        softplus = self.n.add_activation(self.linear(time, prefix + ".dt_proj"), trt.ActivationType.SOFTPLUS)
        softplus.alpha = 1.0
        softplus.beta = 1.0
        time = softplus.get_output(0)
        time = self.reshape(time, (inner, 1))
        a = self.constant(-np.exp(self.w[prefix + ".A_log"]))
        decay = self.n.add_unary(self.binary(a, time, trt.ElementWiseOperation.PROD), trt.UnaryOperation.EXP).get_output(0)
        delta_b = self.binary(time, b, trt.ElementWiseOperation.PROD)
        delta_x = self.binary(delta_b, self.reshape(u, (inner, 1)), trt.ElementWiseOperation.PROD)
        past_ssm = self.n.add_input(f"past_ssm_{layer}", trt.float32, (inner, state))
        updated = self.binary(self.binary(decay, past_ssm, trt.ElementWiseOperation.PROD), delta_x)
        present_ssm = self.output(updated, f"present_ssm_{layer}")
        scanned = self.n.add_matrix_multiply(present_ssm, trt.MatrixOperation.NONE, c, trt.MatrixOperation.TRANSPOSE).get_output(0)
        scanned = self.reshape(scanned, (1, inner))
        skip = self.binary(u, self.constant(self.w[prefix + ".D"].reshape(1, inner)), trt.ElementWiseOperation.PROD)
        scanned = self.binary(self.binary(scanned, skip), self.silu(gate), trt.ElementWiseOperation.PROD)
        return self.linear(scanned, prefix + ".out_proj")

    def attention(self, x, layer, position, mask, insert):
        heads, kv, dim = self.c["num_attention_heads"], self.c["num_key_value_heads"], self.dim
        groups, width = heads // kv, kv * dim
        prefix = f"model.layers.{layer}.self_attn"
        query, key, value = [self.linear(x, prefix + "." + name) for name in ("q_proj", "k_proj", "v_proj")]
        caches = []
        for component, current in (("k", key), ("v", value)):
            past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, width))
            output = self.output(self.n.add_select(insert, current, past).get_output(0), f"present_{component}_{layer}")
            transposed = self.reshape(output, (self.capacity, kv, dim), (1, 0, 2))
            caches.append(self.reshape(transposed, (kv, 1, self.capacity, dim)))
        query = self.reshape(query, (1, kv, groups, dim), (1, 2, 0, 3))
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
        scores = self.binary(scores, self.constant([[[[dim ** -0.5]]]]), trt.ElementWiseOperation.PROD)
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
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.n.add_cast(self.binary(indices, position, trt.ElementWiseOperation.GREATER), trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        x = self.n.add_gather(self.constant(self.w["model.embed_tokens.weight"]), ids, 0).get_output(0)
        for layer, (kind, experts) in enumerate(layout(self.c)):
            prefix = f"model.layers.{layer}"
            normal = self.norm(x, prefix + ".input_layernorm")
            mixed = self.mamba(normal, layer) if kind == "mamba" else self.attention(normal, layer, position, mask, insert)
            x = self.binary(x, mixed)
            normal = self.norm(x, prefix + ".pre_ff_layernorm")
            if experts > 1:
                feed_forward = self.moe(normal, prefix + ".feed_forward")
            else:
                gate = self.silu(self.linear(normal, prefix + ".feed_forward.gate_proj"))
                up = self.linear(normal, prefix + ".feed_forward.up_proj")
                feed_forward = self.linear(self.binary(gate, up, trt.ElementWiseOperation.PROD), prefix + ".feed_forward.down_proj")
            x = self.binary(x, feed_forward)
        logits = self.linear(self.norm(x, "model.final_layernorm"), "lm_head")
        self.output(logits, "logits")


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
        raise RuntimeError("jamba TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("jamba does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("jamba does not support max_prefill_tokens")
    if request.task != "text_continuation" or request.precision != "fp32" or request.backend != "trt":
        raise ValueError("jamba requires text_continuation, precision=fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"jamba does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("jamba does not support quantization")
    capacity = request.max_sequence_length or 256
    if capacity < 2:
        raise ValueError("jamba continuation requires at least two sequence slots")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    if capacity > config["max_position_embeddings"]:
        raise ValueError("jamba sequence capacity exceeds checkpoint positions")
    weights = load_weights(root, config)
    writer.set_header(family="jamba", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", compile_engine(config, weights, capacity, request.verbose))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "max_sequence_length": capacity, "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"],
        "states": state_specs(config, capacity)})
