# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Moonshine's raw-waveform front end, rotary encoder, and cached speech decoder.

The fixed 16-second input profile uses the checkpoint's zero padding and
attention-mask protocol. TensorRT owns all convolution and attention lowering.
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

MAX_SAMPLES = 256000
SAMPLE_RATE = 16000


def feature_length(samples):
    for kernel, stride in ((127, 64), (7, 3), (3, 2)):
        samples = (samples - kernel) // stride + 1
    return samples


def geometry(config):
    if config.get("model_type") != "moonshine":
        raise ValueError("moonshine requires model_type=moonshine")
    for key in ("hidden_size", "intermediate_size", "vocab_size", "encoder_num_hidden_layers",
                "decoder_num_hidden_layers", "encoder_num_attention_heads", "decoder_num_attention_heads",
                "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"moonshine requires positive integer {key}")
    for side in ("encoder", "decoder"):
        heads = config[side + "_num_attention_heads"]
        if config["hidden_size"] % heads or config.get(side + "_num_key_value_heads", heads) != heads:
            raise NotImplementedError("moonshine requires equal query and KV heads dividing the hidden width")
        dim = config["hidden_size"] // heads
        rotary = int(dim * config.get("partial_rotary_factor", 0.9))
        if rotary <= 0 or rotary > dim or rotary % 2:
            raise ValueError("moonshine requires a positive even rotary width within the attention head")
    if config.get("attention_bias", False) or config.get("rope_scaling") is not None:
        raise NotImplementedError("moonshine requires unbiased attention and unscaled rotary positions")
    if config.get("encoder_hidden_act", "gelu") != "gelu" or config.get("decoder_hidden_act", "silu") != "silu":
        raise NotImplementedError("moonshine requires encoder GELU and decoder gated SiLU")
    return config["hidden_size"]


def rotary_tables(length, dim, theta):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    inverse = np.float32(1) / np.power(float(theta), exponents).astype(np.float32)
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    return tuple(np.repeat(function(angles).astype(np.float32), 2, axis=-1)
                 for function in (np.cos, np.sin))


def load_weights(root, config):
    width = geometry(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {key: source.get_tensor(key).astype(np.float32) for key in source.keys()}
    if "proj_out.weight" not in weights:
        if not config.get("tie_word_embeddings", True):
            raise ValueError("moonshine checkpoint lacks its untied language head")
        weights["proj_out.weight"] = weights["model.decoder.embed_tokens.weight"]
    inner = config["intermediate_size"]
    required = {"model.decoder.embed_tokens.weight": (config["vocab_size"], width),
                "proj_out.weight": (config["vocab_size"], width), "model.decoder.norm.weight": (width,),
                "model.encoder.layer_norm.weight": (width,),
                "model.encoder.conv1.weight": (width, 1, 127),
                "model.encoder.conv2.weight": (2 * width, width, 7), "model.encoder.conv2.bias": (2 * width,),
                "model.encoder.conv3.weight": (width, 2 * width, 3), "model.encoder.conv3.bias": (width,),
                "model.encoder.groupnorm.weight": (width,), "model.encoder.groupnorm.bias": (width,)}
    for side in ("encoder", "decoder"):
        for layer in range(config[side + "_num_hidden_layers"]):
            prefix = f"model.{side}.layers.{layer}."
            norms = ("input_layernorm", "post_attention_layernorm") + (("final_layernorm",) if side == "decoder" else ())
            for name in norms:
                required[prefix + name + ".weight"] = (width,)
            for attention in (("self_attn", "encoder_attn") if side == "decoder" else ("self_attn",)):
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    required[prefix + attention + "." + name + ".weight"] = (width, width)
            size = inner * (2 if side == "decoder" else 1)
            for name, shape in (("fc1.weight", (size, width)), ("fc1.bias", (size,)),
                                ("fc2.weight", (width, inner)), ("fc2.bias", (width,))):
                required[prefix + "mlp." + name] = shape
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"moonshine missing or invalid checkpoint tensor: {name}, expected {shape}")
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, samples):
        self.n, self.c, self.w = network, config, weights
        self.capacity, self.samples = capacity, samples
        self.width = geometry(config)
        self.frames = feature_length(samples)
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
        layer = self.n.add_normalization(x, self.constant(self.w[name + ".weight"].reshape(1, -1)),
                                       self.constant(np.zeros((1, self.width))), 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def rotate(self, x, length, heads, cos, sin):
        dim = self.width // heads
        rotary = int(dim * self.c.get("partial_rotary_factor", 0.9))
        x = self.reshape(x, (length, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (length, heads, rotary // 2), (1, 1, 2)).get_output(0)
        second = self.n.add_slice(x, (0, 0, 1), (length, heads, rotary // 2), (1, 1, 2)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        pair = self.n.add_concatenation([self.reshape(negative, (length, heads, rotary // 2, 1)),
                                        self.reshape(first, (length, heads, rotary // 2, 1))])
        pair.axis = 3
        rotated = self.reshape(pair.get_output(0), (length, heads, rotary))
        source = self.n.add_slice(x, (0, 0, 0), (length, heads, rotary), (1, 1, 1)).get_output(0)
        output = self.binary(self.binary(source, cos, trt.ElementWiseOperation.PROD),
                             self.binary(rotated, sin, trt.ElementWiseOperation.PROD))
        if rotary != dim:
            tail = self.n.add_slice(x, (0, 0, rotary), (length, heads, dim - rotary), (1, 1, 1)).get_output(0)
            concat = self.n.add_concatenation([output, tail])
            concat.axis = 2
            output = concat.get_output(0)
        return self.reshape(output, (length, self.width))

    def attend(self, query, key, value, query_length, key_length, heads, mask, prefix):
        dim = self.width // heads
        query, key, value = [self.reshape(tensor, (length, heads, dim), (1, 0, 2))
                             for tensor, length in ((query, query_length), (key, key_length), (value, key_length))]
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE).get_output(0)
        # Upstream pads head channels with zeros for some backends but retains
        # the original head-width scale. The zeros do not change the dot product.
        scores = self.binary(scores, self.constant([[[dim ** -0.5]]]), trt.ElementWiseOperation.PROD)
        probabilities = self.n.add_softmax(self.binary(scores, mask))
        probabilities.axes = 1 << 2
        context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                             trt.MatrixOperation.NONE).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (1, 0, 2)
        merged.reshape_dims = (query_length, self.width)
        return self.linear(merged.get_output(0), prefix + ".o_proj")

    def tables(self, length, heads, position=None):
        dim = int(self.width // heads * self.c.get("partial_rotary_factor", 0.9))
        tables = rotary_tables(length, dim, self.c.get("rope_theta", 10000.0))
        if position is not None:
            return [self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                 (1, 1, dim)) for table in tables]
        return [self.constant(table.reshape(length, 1, dim)) for table in tables]

    def mlp(self, x, prefix, decoder=False):
        x = self.linear(x, prefix + ".fc1")
        if decoder:
            inner = self.c["intermediate_size"]
            up = self.n.add_slice(x, (0, 0), (1, inner), (1, 1)).get_output(0)
            gate = self.n.add_slice(x, (0, inner), (1, inner), (1, 1)).get_output(0)
            sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            x = self.binary(up, self.binary(gate, sigmoid, trt.ElementWiseOperation.PROD), trt.ElementWiseOperation.PROD)
        else:
            x = self.n.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)
        return self.linear(x, prefix + ".fc2")

    def encoder(self):
        x = self.n.add_input("input_values", trt.float32, (1, 1, self.samples, 1))
        mask = self.n.add_input("encoder_mask", trt.float32, (self.frames,))
        mask = self.reshape(self.binary(self.binary(self.constant(np.ones(self.frames)), mask, trt.ElementWiseOperation.SUB),
                            self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, self.frames))
        for index, stride in ((1, 64), (2, 3), (3, 2)):
            name = f"model.encoder.conv{index}"
            weight = self.w[name + ".weight"]
            bias = self.w.get(name + ".bias")
            self.constants.append(weight)
            if bias is not None:
                self.constants.append(bias)
            conv = self.n.add_convolution_nd(x, weight.shape[0], (weight.shape[2], 1), weight[..., None],
                                             trt.Weights() if bias is None else trt.Weights(bias))
            conv.stride_nd = (stride, 1)
            x = conv.get_output(0)
            if index == 1:
                x = self.n.add_activation(x, trt.ActivationType.TANH).get_output(0)
                mean = self.n.add_reduce(x, trt.ReduceOperation.AVG, (1 << 1) | (1 << 2) | (1 << 3), True).get_output(0)
                centered = self.binary(x, mean, trt.ElementWiseOperation.SUB)
                square = self.binary(centered, centered, trt.ElementWiseOperation.PROD)
                variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, (1 << 1) | (1 << 2) | (1 << 3), True).get_output(0)
                variance = self.binary(variance, self.constant([[[[1e-5]]]]))
                denominator = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
                x = self.binary(centered, denominator, trt.ElementWiseOperation.DIV)
                x = self.binary(x, self.constant(self.w["model.encoder.groupnorm.weight"].reshape(1, -1, 1, 1)),
                                trt.ElementWiseOperation.PROD)
                x = self.binary(x, self.constant(self.w["model.encoder.groupnorm.bias"].reshape(1, -1, 1, 1)))
            else:
                x = self.n.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)
        x = self.reshape(x, (self.width, self.frames), (1, 0))
        heads = self.c["encoder_num_attention_heads"]
        cos, sin = self.tables(self.frames, heads)
        for layer in range(self.c["encoder_num_hidden_layers"]):
            prefix = f"model.encoder.layers.{layer}"
            normal = self.norm(x, prefix + ".input_layernorm")
            query, key = [self.rotate(self.linear(normal, prefix + ".self_attn." + name), self.frames,
                                     heads, cos, sin) for name in ("q_proj", "k_proj")]
            value = self.linear(normal, prefix + ".self_attn.v_proj")
            x = self.binary(x, self.attend(query, key, value, self.frames, self.frames, heads, mask, prefix + ".self_attn"))
            x = self.binary(x, self.mlp(self.norm(x, prefix + ".post_attention_layernorm"), prefix + ".mlp"))
        output = self.norm(x, "model.encoder.layer_norm")
        output.name = "encoder_hidden_states"
        self.n.mark_output(output)

    def decoder(self):
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        encoder = self.n.add_input("encoder_hidden_states", trt.float32, (self.frames, self.width))
        encoder_mask = self.n.add_input("encoder_mask", trt.float32, (self.frames,))
        encoder_mask = self.reshape(self.binary(self.binary(self.constant(np.ones(self.frames)), encoder_mask, trt.ElementWiseOperation.SUB),
                                    self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, self.frames))
        x = self.n.add_gather(self.constant(self.w["model.decoder.embed_tokens.weight"]), ids, 0).get_output(0)
        heads = self.c["decoder_num_attention_heads"]
        cos, sin = self.tables(self.capacity, heads, position)
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.n.add_cast(self.binary(indices, position, trt.ElementWiseOperation.GREATER), trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        for layer in range(self.c["decoder_num_hidden_layers"]):
            prefix = f"model.decoder.layers.{layer}"
            normal = self.norm(x, prefix + ".input_layernorm")
            query, key = [self.rotate(self.linear(normal, prefix + ".self_attn." + name), 1, heads, cos, sin)
                          for name in ("q_proj", "k_proj")]
            value = self.linear(normal, prefix + ".self_attn.v_proj")
            cached = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, self.width))
                output = self.n.add_select(insert, current, past).get_output(0)
                output.name = f"present_{component}_{layer}"
                self.n.mark_output(output)
                cached.append(output)
            x = self.binary(x, self.attend(query, *cached, 1, self.capacity, heads, mask, prefix + ".self_attn"))
            normal = self.norm(x, prefix + ".post_attention_layernorm")
            query = self.linear(normal, prefix + ".encoder_attn.q_proj")
            key = self.linear(encoder, prefix + ".encoder_attn.k_proj")
            value = self.linear(encoder, prefix + ".encoder_attn.v_proj")
            x = self.binary(x, self.attend(query, key, value, 1, self.frames, heads, encoder_mask, prefix + ".encoder_attn"))
            x = self.binary(x, self.mlp(self.norm(x, prefix + ".final_layernorm"), prefix + ".mlp", decoder=True))
        logits = self.linear(self.norm(x, "model.decoder.norm"), "proj_out")
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, component, verbose=False, samples=MAX_SAMPLES):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, weights, capacity, samples)
    getattr(graph, component)()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"moonshine TensorRT {component} build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("moonshine does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("moonshine does not support max_prefill_tokens")
    if request.task != "transcription" or request.precision != "fp32" or request.backend != "trt":
        raise ValueError("moonshine requires transcription, precision=fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"moonshine does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("moonshine does not support quantization")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    capacity = request.max_sequence_length or min(256, config["max_position_embeddings"])
    if capacity > config["max_position_embeddings"]:
        raise ValueError("moonshine sequence capacity exceeds checkpoint positions")
    weights = load_weights(root, config)
    writer.set_header(family="moonshine", task=request.task, backend=request.backend)
    for component in ("encoder", "decoder"):
        writer.add_bytes(component + ".plan", compile_engine(config, weights, capacity, component, request.verbose))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["decoder_num_hidden_layers"], "hidden_size": config["hidden_size"],
        "max_sequence_length": capacity, "max_samples": MAX_SAMPLES, "sample_rate": SAMPLE_RATE,
        "encoder_frames": feature_length(MAX_SAMPLES), "decoder_start_token_id": config["decoder_start_token_id"],
        "eos_token_id": config["eos_token_id"]})
