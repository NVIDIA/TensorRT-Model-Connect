# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed causal audio and audio-conditioned decoder graphs."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt


class Graph:
    def __init__(self, network, weights, quant=None):
        self.n = network
        self.weights = weights
        self.quant = quant
        self.buffers = []

    def weight_buffer(self, value):
        array = np.ascontiguousarray(value, dtype=ml_dtypes.bfloat16)
        self.buffers.append(array)
        return trt.Weights(trt.bfloat16, array.ctypes.data, array.size)

    def const(self, value, dtype=trt.bfloat16):
        if dtype == trt.bfloat16:
            return self.n.add_constant(np.shape(value), self.weight_buffer(value)).get_output(0)
        array = np.ascontiguousarray(value, dtype=np.float32 if dtype == trt.float32 else np.int32)
        self.buffers.append(array)
        return self.n.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def weight(self, name):
        return self.weights.get_tensor(name)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def add(self, x, y):
        return self.n.add_elementwise(x, y, trt.ElementWiseOperation.SUM).get_output(0)

    def mul(self, x, y):
        return self.n.add_elementwise(x, y, trt.ElementWiseOperation.PROD).get_output(0)

    def scalar(self, x, like):
        return self.const(np.full((1,) * len(like.shape), x), like.dtype)

    def reshape(self, x, shape, *, first=None, second=None):
        layer = self.n.add_shuffle(x)
        if first is not None:
            layer.first_transpose = first
        layer.reshape_dims = shape
        if second is not None:
            layer.second_transpose = second
        return layer.get_output(0)

    def product(self, x, y, transpose=False):
        rhs = trt.MatrixOperation.TRANSPOSE if transpose else trt.MatrixOperation.NONE
        return self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE, y, rhs).get_output(0)

    def linear(self, x, prefix, *, bias=False):
        y = self.product(x, self.const(self.weight(prefix + ".weight")), transpose=True)
        if bias:
            y = self.add(y, self.const(self.weight(prefix + ".bias")[None]))
        return y

    def projection(self, x, prefix, name):
        """``linear(x, prefix)``, or an FP8 GEMM when the quantization lists ``name``."""
        if self.quant is not None and self.quant.quantized(name):
            return self.quant.linear(self, x, self.weight(prefix + ".weight"), name)
        return self.linear(x, prefix)

    def gelu(self, x):
        value = self.n.add_activation(self.cast(x, trt.float32), trt.ActivationType.GELU_ERF)
        return self.cast(value.get_output(0), trt.bfloat16)

    def norm(self, x, prefix, eps):
        value = self.cast(x, trt.float32)
        mean = self.n.add_reduce(self.mul(value, value), trt.ReduceOperation.AVG, 2, True)
        variance = self.add(mean.get_output(0), self.scalar(eps, value))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        normalized = self.cast(self.mul(value, inverse), trt.bfloat16)
        return self.mul(normalized, self.const(self.weight(prefix + ".weight")[None]))

    def mlp(self, x, prefix, *, bias=False, layer=None):
        def project(h, stem, name):
            if layer is None:
                return self.linear(h, f"{prefix}.{stem}", bias=bias and stem == "down_proj")
            return self.projection(h, f"{prefix}.{stem}", f"layer.{layer}.{name}")

        gate = self.cast(project(x, "gate_proj", "w_gate"), trt.float32)
        sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        activated = self.cast(self.mul(gate, sigmoid), trt.bfloat16)
        up = project(x, "up_proj", "w_up")
        return project(self.mul(activated, up), "down_proj", "w_down")

    def rotary(self, x, cos, sin, heads, width):
        x = self.reshape(x, (-1, heads, width))
        indices = np.concatenate((np.arange(width // 2, width), np.arange(width // 2)))
        half = self.n.add_gather(x, self.const(indices, trt.int32), 2).get_output(0)
        sign = np.concatenate((-np.ones(width // 2), np.ones(width // 2)))
        rotated = self.mul(half, self.const(sign.reshape(1, 1, width)))
        return self.add(self.mul(x, cos), self.mul(rotated, sin))

    def attention(self, q, k, v, mask, dim):
        scores = self.product(q, k, transpose=True)
        scores = self.add(self.mul(scores, self.scalar(1.0 / math.sqrt(dim), scores)), mask)
        probabilities = self.n.add_softmax(self.cast(scores, trt.float32))
        probabilities.axes = 1 << (len(scores.shape) - 1)
        return self.product(self.cast(probabilities.get_output(0), trt.bfloat16), v)

    def cached_attention(self, q, k, v, mask, dim):
        # Use FP32 for cached score calculation and masking. The fused BF16
        # path diverges after the first cached position on the official model.
        scores = self.product(self.cast(q, trt.float32), self.cast(k, trt.float32), transpose=True)
        scaled = self.mul(scores, self.scalar(1.0 / math.sqrt(dim), scores))
        masked = self.add(scaled, self.cast(mask, trt.float32))
        probabilities = self.n.add_softmax(masked)
        probabilities.axes = 1 << (len(masked.shape) - 1)
        return self.product(self.cast(probabilities.get_output(0), trt.bfloat16), v)

    def mark(self, tensor, name):
        tensor.name = name
        self.n.mark_output(tensor)


def rotary_tables(rows, dim, theta):
    exponent = np.arange(0, dim, 2, dtype=np.float32) / dim
    angles = np.arange(rows, dtype=np.float32)[:, None] / np.power(np.float32(theta), exponent)
    doubled = np.concatenate((angles, angles), axis=1)
    return np.cos(doubled), np.sin(doubled)


def _conv(g, x, prefix, stride):
    kernel = g.weight(prefix + ".weight")
    bias = g.weight(prefix + ".bias")
    conv = g.n.add_convolution_nd(
        x, kernel.shape[0], (1, 3), g.weight_buffer(kernel[:, :, None, :]), g.weight_buffer(bias),
    )
    conv.stride_nd = (1, stride)
    conv.pre_padding = (0, 3 - stride)
    return g.gelu(conv.get_output(0))


def _audio_layer(g, x, prefix, config, cos, sin, mask):
    heads, dim = config["num_attention_heads"], config["head_dim"]
    eps = config["rms_norm_eps"]
    h = g.norm(x, prefix + ".self_attn_layer_norm", eps)
    attn = prefix + ".self_attn"
    q = g.rotary(g.linear(h, attn + ".q_proj", bias=True), cos, sin, heads, dim)
    k = g.rotary(g.linear(h, attn + ".k_proj"), cos, sin, heads, dim)
    v = g.reshape(g.linear(h, attn + ".v_proj", bias=True), (-1, heads, dim))
    q, k, v = (g.reshape(t, (-1, heads, dim), second=(1, 0, 2)) for t in (q, k, v))
    context = g.attention(q, k, v, mask, dim)
    context = g.reshape(context, (-1, heads * dim), first=(1, 0, 2))
    x = g.add(x, g.linear(context, attn + ".o_proj", bias=True))
    return g.add(x, g.mlp(g.norm(x, prefix + ".final_layer_norm", eps), prefix + ".mlp", bias=True))


def audio_encoder(g, config, capacity):
    audio = config["audio_config"]
    frames = capacity * config["downsample_factor"]
    mel_frames = capacity * config["audio_length_per_tok"]
    mels = audio["num_mel_bins"]
    features = g.n.add_input("input_features", trt.float32, (mels, mel_frames))
    x = g.reshape(g.cast(features, trt.bfloat16), (1, mels, 1, mel_frames))
    tower = "audio_tower"
    x = _conv(g, x, tower + ".embedder.conv1", 1)
    x = _conv(g, x, tower + ".embedder.conv2", 2)
    x = g.reshape(x, (audio["hidden_size"], frames), second=(1, 0))
    cos, sin = (g.const(table[:, None, :]) for table in rotary_tables(
        frames, audio["head_dim"], audio["rope_parameters"]["rope_theta"],
    ))
    distance = np.arange(frames)[:, None] - np.arange(frames)
    mask = g.const(np.where((distance >= 0) & (distance < audio["sliding_window"]), 0, -np.inf)[None])
    for layer in range(audio["num_hidden_layers"]):
        x = _audio_layer(g, x, f"{tower}.layers.{layer}", audio, cos, sin, mask)
    x = g.norm(x, tower + ".norm", audio["rms_norm_eps"])
    x = g.reshape(x, (capacity, audio["hidden_size"] * config["downsample_factor"]))
    projector = "multi_modal_projector"
    g.mark(g.linear(g.gelu(g.linear(x, projector + ".linear_1")), projector + ".linear_2"),
           "audio_embeds")


def _cached(g, current, stem, layer, position, capacity, heads, dim):
    current = g.reshape(current, (1, heads * dim))
    g.mark(current, f"present_{stem}_{layer}")
    cache = g.n.add_input(f"cache_{stem}_{layer}", trt.bfloat16, (capacity, heads * dim))
    updated = g.n.add_scatter(cache, position, current, trt.ScatterMode.ND).get_output(0)
    return g.reshape(updated, (capacity, heads, dim), second=(1, 0, 2))


def _text_layer(g, x, layer, config, capacity, position, cos, sin, mask, time):
    prefix = f"language_model.model.layers.{layer}"
    heads, kv, dim = (config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"])
    eps = config["rms_norm_eps"]
    h = g.norm(x, prefix + ".input_layernorm", eps)
    attn = prefix + ".self_attn"
    q = g.rotary(g.projection(h, attn + ".q_proj", f"layer.{layer}.w_q"), cos, sin, heads, dim)
    k = g.rotary(g.projection(h, attn + ".k_proj", f"layer.{layer}.w_k"), cos, sin, kv, dim)
    v = g.projection(h, attn + ".v_proj", f"layer.{layer}.w_v")
    q = g.reshape(q, (kv, heads // kv, dim))
    k = _cached(g, k, "k", layer, position, capacity, kv, dim)
    v = _cached(g, v, "v", layer, position, capacity, kv, dim)
    context = g.reshape(g.cached_attention(q, k, v, mask, dim), (1, heads * dim))
    x = g.add(x, g.projection(context, attn + ".o_proj", f"layer.{layer}.w_o"))
    h = g.norm(x, prefix + ".post_attention_layernorm", eps)
    adapt = prefix + ".ada_rms_norm"
    scale = g.linear(g.gelu(g.linear(time, adapt + ".linear1")), adapt + ".linear2")
    h = g.mul(h, g.add(g.scalar(1, scale), scale))
    return g.add(x, g.mlp(h, prefix + ".mlp", layer=layer))


def _time_embedding(width, delay):
    exponent = np.log(10000.0) * np.arange(width // 2, dtype=np.float32) / (width // 2)
    inv = np.exp(-exponent).astype(ml_dtypes.bfloat16)
    phase = (inv.astype(np.float32) * delay).astype(ml_dtypes.bfloat16).astype(np.float32)
    return np.concatenate((np.cos(phase), np.sin(phase)))[None]


def text_decoder(g, config, capacity):
    text = config["text_config"]
    width = text["hidden_size"]
    dim = text["head_dim"]
    audio_row = g.n.add_input("audio_embed", trt.bfloat16, (1, width))
    token = g.n.add_input("token_id", trt.int32, (1,))
    position = g.n.add_input("position_id", trt.int32, (1,))
    mask = g.reshape(g.n.add_input("attention_mask", trt.bfloat16, (capacity,)), (1, 1, capacity))
    cos, sin = (g.reshape(g.n.add_gather(g.const(table), position, 0).get_output(0), (1, 1, dim))
                for table in rotary_tables(capacity, dim, text["rope_parameters"]["rope_theta"]))
    position = g.reshape(position, (1, 1))
    time = g.const(_time_embedding(width, config["default_num_delay_tokens"]))
    embedding = g.const(g.weight("language_model.model.embed_tokens.weight"))
    x = g.add(g.n.add_gather(embedding, token, 0).get_output(0), audio_row)
    for layer in range(text["num_hidden_layers"]):
        x = _text_layer(g, x, layer, text, capacity, position, cos, sin, mask, time)
    x = g.norm(x, "language_model.model.norm", text["rms_norm_eps"])
    g.mark(g.cast(g.product(x, embedding, transpose=True), trt.float32), "logits")


class _PlanWriter(trt.IStreamWriter):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def write(self, data):
        return self.output.write(data)


def write_plan(output, populate, config, weights, capacity, verbose, quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(settings)
    # TensorRT borrows the constant weight buffers until serialization completes.
    graph = Graph(network, weights, quant)
    populate(graph, config, capacity)
    writer = _PlanWriter(output)
    if not builder.build_serialized_network_to_stream(network, settings, writer):
        raise RuntimeError(f"TensorRT failed to build Voxtral Realtime {populate.__name__}")
