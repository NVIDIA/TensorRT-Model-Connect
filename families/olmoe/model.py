# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OLMoE cached decoding with TensorRT top-k routing and gathered expert banks."""

from contextlib import ExitStack
import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- registers NumPy BF16 checkpoint storage
import numpy as np
from safetensors import safe_open
import tensorrt as trt


def geometry(config):
    if config.get("model_type") != "olmoe":
        raise ValueError("olmoe requires model_type=olmoe")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "num_experts", "num_experts_per_tok", "vocab_size", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"olmoe requires positive integer {key}")
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    if hidden % heads or (hidden // heads) % 2:
        raise ValueError("olmoe requires evenly divided heads with an even rotary width")
    if config["num_key_value_heads"] != heads:
        raise NotImplementedError("olmoe supports equal query and KV head counts")
    if config["num_experts_per_tok"] > config["num_experts"]:
        raise ValueError("olmoe active experts exceed the expert count")
    if config.get("hidden_act", "silu") != "silu" or config.get("attention_bias", False):
        raise NotImplementedError("olmoe requires SiLU and unbiased attention")
    if config.get("clip_qkv") is not None or config.get("rope_scaling") is not None or config.get("sliding_window") is not None:
        raise NotImplementedError("olmoe supports unclipped full-context attention and unscaled rotary positions")
    rope_theta(config)
    return hidden // heads


def rope_theta(config):
    parameters = config.get("rope_parameters")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, dict) or parameters.get("rope_type", "default") != "default":
        raise NotImplementedError("olmoe supports only default rotary parameters")
    theta = parameters.get("rope_theta", config.get("rope_theta", 10000.0))
    if type(theta) not in (int, float) or not np.isfinite(theta) or theta <= 0:
        raise ValueError("olmoe requires a positive finite rotary base")
    return theta


def rotary_tables(length, dim, theta):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    powers = np.power(float(theta), exponents).astype(np.float32)
    inverse = np.float32(1) / powers
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def load_weights(root, config):
    geometry(config)
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"] if index_path.is_file() else None
    names = sorted(set(index.values())) if index is not None else ["model.safetensors"]
    if any(Path(name).name != name or not name.endswith(".safetensors") for name in names):
        raise ValueError("olmoe checkpoint index must name local safetensors shards")
    with ExitStack() as stack:
        readers = {name: stack.enter_context(safe_open(str(root / name), framework="numpy")) for name in names}
        if index is None:
            index = {name: names[0] for name in readers[names[0]].keys()}

        def tensor(name, shape):
            if name not in index:
                raise ValueError(f"olmoe missing checkpoint tensor: {name}")
            reader = readers[index[name]]
            if tuple(reader.get_slice(name).get_shape()) != shape:
                raise ValueError(f"olmoe invalid checkpoint tensor geometry: {name}, expected {shape}")
            return reader.get_tensor(name).astype(np.float32)

        width, inner = config["hidden_size"], config["intermediate_size"]
        experts = config["num_experts"]
        weights = {"model.embed_tokens.weight": tensor("model.embed_tokens.weight", (config["vocab_size"], width)),
                   "lm_head.weight": tensor("lm_head.weight", (config["vocab_size"], width)),
                   "model.norm.weight": tensor("model.norm.weight", (width,))}
        for layer in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            for norm in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
                name = prefix + "." + norm + ".weight"
                weights[name] = tensor(name, (width,))
            for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
                name = prefix + ".self_attn." + projection + ".weight"
                weights[name] = tensor(name, (width, width))
            name = prefix + ".mlp.gate.weight"
            weights[name] = tensor(name, (experts, width))
            gate_up = np.empty((experts, width, 2 * inner), np.float32)
            down = np.empty((experts, inner, width), np.float32)
            for expert in range(experts):
                name = prefix + f".mlp.experts.{expert}."
                gate_up[expert, :, :inner] = tensor(name + "gate_proj.weight", (inner, width)).T
                gate_up[expert, :, inner:] = tensor(name + "up_proj.weight", (inner, width)).T
                down[expert] = tensor(name + "down_proj.weight", (width, inner)).T
            weights[prefix + ".mlp.gate_up"] = gate_up
            weights[prefix + ".mlp.down"] = down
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
        variance = self.binary(variance, self.constant([[self.c.get("rms_norm_eps", 1e-5)]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        normal = self.binary(x, inverse, trt.ElementWiseOperation.PROD)
        return self.binary(self.constant(self.w[name + ".weight"].reshape(1, -1)), normal, trt.ElementWiseOperation.PROD)

    def rotate(self, x, cos, sin):
        heads, dim = self.c["num_attention_heads"], self.dim
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = self.n.add_concatenation([negative, first])
        concat.axis = 2
        output = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                             self.binary(concat.get_output(0), sin, trt.ElementWiseOperation.PROD))
        return self.reshape(output, (1, self.c["hidden_size"]))

    def moe(self, x, prefix):
        top_k, inner, width = self.c["num_experts_per_tok"], self.c["intermediate_size"], self.c["hidden_size"]
        probabilities = self.n.add_softmax(self.linear(x, prefix + ".gate"))
        probabilities.axes = 1 << 1
        selected = self.n.add_topk(probabilities.get_output(0), trt.TopKOperation.MAX, top_k, 1 << 1).get_output(1)
        # Upstream accumulates experts in ascending expert order.
        selected = self.n.add_topk(selected, trt.TopKOperation.MIN, top_k, 1 << 1).get_output(0)
        selected = self.reshape(selected, (top_k,))
        scores = self.n.add_gather(probabilities.get_output(0), selected, 1).get_output(0)
        if self.c.get("norm_topk_prob", False):
            total = self.n.add_reduce(scores, trt.ReduceOperation.SUM, 1 << 1, True).get_output(0)
            scores = self.binary(scores, total, trt.ElementWiseOperation.DIV)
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

    def build(self):
        heads, dim, width = self.c["num_attention_heads"], self.dim, self.c["hidden_size"]
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        x = self.n.add_gather(self.constant(self.w["model.embed_tokens.weight"]), ids, 0).get_output(0)
        cos, sin = [self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                 (1, 1, dim)) for table in rotary_tables(self.capacity, dim, rope_theta(self.c))]
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD),
                            (1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            normalized = self.norm(x, prefix + ".input_layernorm")
            query = self.rotate(self.norm(self.linear(normalized, prefix + ".self_attn.q_proj"), prefix + ".self_attn.q_norm"), cos, sin)
            key = self.rotate(self.norm(self.linear(normalized, prefix + ".self_attn.k_proj"), prefix + ".self_attn.k_norm"), cos, sin)
            value = self.linear(normalized, prefix + ".self_attn.v_proj")
            caches = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, width))
                present = self.n.add_select(insert, current, past).get_output(0)
                present.name = f"present_{component}_{layer}"
                self.n.mark_output(present)
                caches.append(self.reshape(present, (self.capacity, heads, dim), (1, 0, 2)))
            query = self.reshape(query, (heads, 1, dim))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE,
                        caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[dim ** -0.5]]]), trt.ElementWiseOperation.PROD)
            probabilities = self.n.add_softmax(self.binary(scores, mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE,
                        caches[1], trt.MatrixOperation.NONE).get_output(0)
            context = self.reshape(context, (1, width))
            x = self.binary(x, self.linear(context, prefix + ".self_attn.o_proj"))
            x = self.binary(x, self.moe(self.norm(x, prefix + ".post_attention_layernorm"), prefix + ".mlp"))
        logits = self.linear(self.norm(x, "model.norm"), "lm_head")
        logits.name = "logits"
        self.n.mark_output(logits)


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
        raise RuntimeError("olmoe TensorRT decoder build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("olmoe does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("olmoe does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision != "fp32" or request.backend != "trt":
        raise ValueError("olmoe requires text_generation, precision=fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"olmoe does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("olmoe does not support quantization")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    capacity = request.max_sequence_length or 256
    if capacity > config["max_position_embeddings"]:
        raise ValueError("olmoe sequence capacity exceeds checkpoint positions")
    weights = load_weights(root, config)
    writer.set_header(family="olmoe", task=request.task, backend=request.backend)
    writer.add_bytes("decoder.plan", compile_engine(config, weights, capacity, request.verbose))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    bos = config.get("bos_token_id")
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["num_hidden_layers"], "kv_width": config["hidden_size"], "max_sequence_length": capacity,
        "bos_token_id": config["eos_token_id"] if bos is None else bos, "eos_token_id": config["eos_token_id"]})
