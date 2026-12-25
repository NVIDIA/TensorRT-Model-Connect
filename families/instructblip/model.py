# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""InstructBLIP vision, instruction Q-Former, and encoder-decoder T5 math."""

from __future__ import annotations

import gc
import copy
import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
import tensorrt as trt


def relative_buckets(query_length, key_length, bidirectional, count, maximum):
    relative = np.arange(key_length)[None, :] - np.arange(query_length)[:, None]
    return _bucket_relative_positions(relative, bidirectional, count, maximum)


def _bucket_relative_positions(relative, bidirectional, count, maximum):
    buckets = np.zeros_like(relative)
    if bidirectional:
        count //= 2
        buckets += (relative > 0) * count
        distance = np.abs(relative)
    else:
        distance = -np.minimum(relative, 0)
    exact = count // 2
    large = exact + (np.log(np.maximum(distance, exact) / exact) /
                     np.log(maximum / exact) * (count - exact)).astype(np.int32)
    return buckets + np.where(distance < exact, distance, np.minimum(large, count - 1))


WORK_TYPES = {"fp32": np.float32, "fp16": np.float16, "bf16": ml_dtypes.bfloat16}
# Work precision per part (vision transformer and Q-Former, T5) for each build precision.
PRECISIONS = {"fp32": ("fp32", "fp32"), "bf16": ("bf16", "bf16")}


class Graph:
    """Network helpers. In 16-bit builds the weights, GEMMs and activations inside a
    block are 16-bit; the residual stream, norms, attention scores, masks and softmax
    stay fp32, and the engine inputs and outputs stay fp32."""

    def __init__(self, network, config, weights, precision="fp32", quant=None):
        self.n, self.c, self.w, self.quant = network, config, weights, quant
        self.constants, self.cached = [], {}
        self.parts = PRECISIONS[precision]
        self.use("fp32")

    def use(self, precision):
        self.dtype = WORK_TYPES[precision]
        self.work = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}[precision]

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(np.asarray(value, dtype=np.float32) if dtype == ml_dtypes.bfloat16 else value, dtype=dtype)
        self.constants.append(value)
        if dtype == ml_dtypes.bfloat16:
            weights = trt.Weights(trt.bfloat16, value.ctypes.data, value.size)
        else:
            weights = trt.Weights(value)
        return self.n.add_constant(value.shape, weights).get_output(0)

    def weight(self, name, dtype=None):
        dtype = self.dtype if dtype is None else dtype
        key = (name, np.dtype(dtype).name)
        if key not in self.cached:
            self.cached[key] = self.constant(self.w[name], dtype)
        return self.cached[key]

    def cast(self, x, dtype):
        if x.dtype == dtype:
            return x
        return self.n.add_cast(x, dtype).get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def scale(self, x, value):
        return self.binary(x, self.constant(np.full((1,) * len(x.shape), value)), trt.ElementWiseOperation.PROD)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def slice(self, x, start, size):
        return self.n.add_slice(x, start, size, (1,) * len(size)).get_output(0)

    def concat(self, values, axis=0):
        layer = self.n.add_concatenation(values)
        layer.axis = axis
        return layer.get_output(0)

    def output(self, x, name):
        x = self.cast(x, trt.float32)
        x.name = name
        self.n.mark_output(x)

    def add(self, x, y):
        """Residual add: ``y`` joins the fp32 residual stream ``x``."""
        return self.binary(x, self.cast(y, x.dtype))

    def linear(self, x, name):
        """``x @ W^T + b`` in the work precision; returns the work precision.

        A projection the quantization context has a scale for runs as an FP8 GEMM.
        """
        matmul = None if self.quant is None else self.quant.matmul(name, self.w[name + ".weight"], self.work)
        if matmul is not None:
            result = matmul(self.n, x)
        else:
            result = self.n.add_matrix_multiply(self.cast(x, self.work), trt.MatrixOperation.NONE,
                        self.weight(name + ".weight"), trt.MatrixOperation.TRANSPOSE).get_output(0)
        if name + ".bias" in self.w:
            result = self.binary(result, self.reshape(self.weight(name + ".bias"), (1, -1)))
        return result

    def norm(self, x, name, epsilon, rms=False):
        """Layer or RMS norm in fp32; returns fp32."""
        source = self.cast(x, trt.float32)
        if not rms:
            mean = self.n.add_reduce(source, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
            source = self.binary(source, mean, trt.ElementWiseOperation.SUB)
        squared = self.binary(source, source, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(squared, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[epsilon]]))
        deviation = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(source, deviation, trt.ElementWiseOperation.DIV)
        scaled = self.binary(normalized, self.reshape(self.weight(name + ".weight", np.float32), (1, -1)),
                             trt.ElementWiseOperation.PROD)
        if rms:
            return scaled
        return self.binary(scaled, self.reshape(self.weight(name + ".bias", np.float32), (1, -1)))

    def activation(self, x, name):
        if name == "gelu":
            return self.n.add_activation(x, trt.ActivationType.GELU_ERF).get_output(0)
        if name in ("gelu_new", "gelu_pytorch_tanh"):
            return self.n.add_activation(x, trt.ActivationType.GELU_TANH).get_output(0)
        raise NotImplementedError(f"instructblip unsupported activation: {name}")

    def heads(self, x, heads):
        return self.reshape(x, (int(x.shape[0]), heads, int(x.shape[1]) // heads), (1, 0, 2))

    def attention(self, query, key, value, heads, mask=None, factor=1.0):
        """Scores, mask and softmax in fp32; the context product in the work precision."""
        q, k = [self.heads(self.cast(x, trt.float32), heads) for x in (query, key)]
        v = self.heads(self.cast(value, self.work), heads)
        scores = self.n.add_matrix_multiply(q, trt.MatrixOperation.NONE, k,
                    trt.MatrixOperation.TRANSPOSE).get_output(0)
        if factor != 1:
            scores = self.scale(scores, factor)
        if mask is not None:
            scores = self.binary(scores, mask)
        probabilities = self.n.add_softmax(scores)
        probabilities.axes = 1 << 2
        context = self.n.add_matrix_multiply(self.cast(probabilities.get_output(0), self.work),
                                            trt.MatrixOperation.NONE, v, trt.MatrixOperation.NONE).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (1, 0, 2)
        merged.reshape_dims = (int(query.shape[0]), int(query.shape[1]))
        return merged.get_output(0)

    def key_mask(self, mask):
        invalid = self.binary(self.constant([1]), mask, trt.ElementWiseOperation.SUB)
        return self.reshape(self.scale(invalid, -1e9), (1, 1, int(mask.shape[0])))

    def vision(self, pixels):
        cfg = self.c["vision_config"]
        prefix = "vision_model"
        weight = np.ascontiguousarray(self.w[prefix + ".embeddings.patch_embedding.weight"], np.float32)
        bias = np.ascontiguousarray(self.w[prefix + ".embeddings.patch_embedding.bias"], np.float32)
        self.constants.extend([weight, bias])
        convolution = self.n.add_convolution_nd(pixels, cfg["hidden_size"],
                        (cfg["patch_size"],) * 2, trt.Weights(weight), trt.Weights(bias))
        convolution.stride_nd = (cfg["patch_size"],) * 2
        size = (cfg["image_size"] // cfg["patch_size"]) ** 2
        patches = self.reshape(convolution.get_output(0), (cfg["hidden_size"], size), (1, 0))

        def embedding(name):
            return self.weight(prefix + ".embeddings." + name, np.float32)

        x = self.concat([self.reshape(embedding("class_embedding"), (1, -1)), patches])
        x = self.binary(x, self.reshape(embedding("position_embedding"), (size + 1, -1)))
        width = cfg["hidden_size"]
        for layer in range(cfg["num_hidden_layers"]):
            p = f"{prefix}.encoder.layers.{layer}"
            normalized = self.norm(x, p + ".layer_norm1", cfg["layer_norm_eps"])
            qkv = self.linear(normalized, p + ".self_attn.qkv")
            q, k, v = [self.slice(qkv, (0, index * width), (size + 1, width)) for index in range(3)]
            context = self.attention(q, k, v, cfg["num_attention_heads"],
                                     factor=(width // cfg["num_attention_heads"]) ** -0.5)
            x = self.add(x, self.linear(context, p + ".self_attn.projection"))
            normalized = self.norm(x, p + ".layer_norm2", cfg["layer_norm_eps"])
            hidden = self.activation(self.linear(normalized, p + ".mlp.fc1"), cfg["hidden_act"])
            x = self.add(x, self.linear(hidden, p + ".mlp.fc2"))
        return self.norm(x, prefix + ".post_layernorm", cfg["layer_norm_eps"])

    def qformer(self, image, ids, mask):
        cfg = self.c["qformer_config"]
        queries, words, width = self.c["num_query_tokens"], int(ids.shape[0]), cfg["hidden_size"]

        def table(name):
            return self.weight(f"qformer.embeddings.{name}.weight", np.float32)

        embedded = self.n.add_gather(table("word_embeddings"), ids, 0).get_output(0)
        positions = self.constant(np.arange(words), np.int32)
        position = self.n.add_gather(table("position_embeddings"), positions, 0).get_output(0)
        x = self.concat([self.reshape(self.weight("query_tokens", np.float32), (queries, width)),
                         self.binary(embedded, position)])
        x = self.norm(x, "qformer.embeddings.layernorm", cfg["layer_norm_eps"])
        mask = self.key_mask(self.concat([self.constant(np.ones(queries)), mask]))

        def attention(source, key_source, prefix, additive=None):
            q = self.linear(source, prefix + ".attention.query")
            k = self.linear(key_source, prefix + ".attention.key")
            v = self.linear(key_source, prefix + ".attention.value")
            context = self.attention(q, k, v, cfg["num_attention_heads"], additive,
                                    factor=(width // cfg["num_attention_heads"]) ** -0.5)
            return self.norm(self.add(source, self.linear(context, prefix + ".output.dense")),
                             prefix + ".output.LayerNorm", cfg["layer_norm_eps"])

        def feedforward(source, prefix, suffix):
            hidden = self.activation(self.linear(source, prefix + ".intermediate" + suffix + ".dense"), cfg["hidden_act"])
            hidden = self.linear(hidden, prefix + ".output" + suffix + ".dense")
            return self.norm(self.add(source, hidden), prefix + ".output" + suffix + ".LayerNorm", cfg["layer_norm_eps"])

        for layer in range(cfg["num_hidden_layers"]):
            p = f"qformer.encoder.layer.{layer}"
            x = attention(x, x, p + ".attention", mask)
            query = self.slice(x, (0, 0), (queries, width))
            text = self.slice(x, (queries, 0), (words, width))
            if layer % cfg["cross_attention_frequency"] == 0:
                query = attention(query, image, p + ".crossattention")
            x = self.concat([feedforward(query, p, "_query"), feedforward(text, p, "")])
        query = self.slice(x, (0, 0), (queries, width))
        return self.cast(self.linear(query, "language_projection"), trt.float32)

    def t5_feedforward(self, x, prefix):
        cfg = self.c["text_config"]
        normal = self.norm(x, prefix + ".layer_norm", cfg["layer_norm_epsilon"], rms=True)
        p = prefix + ".DenseReluDense"
        gate = self.activation(self.linear(normal, p + ".wi_0"), cfg["dense_act_fn"])
        hidden = self.binary(gate, self.linear(normal, p + ".wi_1"), trt.ElementWiseOperation.PROD)
        return self.add(x, self.linear(hidden, p + ".wo"))

    def position_bias(self, length, bidirectional):
        cfg = self.c["text_config"]
        mode = "encoder" if bidirectional else "decoder"
        table = self.w[f"language_model.{mode}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
        buckets = relative_buckets(length, length, bidirectional, cfg["relative_attention_num_buckets"],
                                   cfg["relative_attention_max_distance"])
        return table[buckets].transpose(2, 0, 1).copy()

    def encoder(self, source_capacity, qformer_capacity, debug=False):
        vision_cfg, text_cfg = self.c["vision_config"], self.c["text_config"]
        pixels = self.n.add_input("pixel_values", trt.float32, (1, 3, vision_cfg["image_size"], vision_cfg["image_size"]))
        instruction = self.n.add_input("qformer_ids", trt.int32, (qformer_capacity,))
        instruction_mask = self.n.add_input("qformer_mask", trt.float32, (qformer_capacity,))
        words = source_capacity - self.c["num_query_tokens"]
        ids = self.n.add_input("text_ids", trt.int32, (words,))
        source_mask = self.n.add_input("source_mask", trt.float32, (source_capacity,))
        self.use(self.parts[0])
        image = self.vision(pixels)
        projected = self.qformer(image, instruction, instruction_mask)
        self.use(self.parts[1])
        text = self.n.add_gather(self.weight("language_model.shared.weight"), ids, 0).get_output(0)
        x = self.concat([projected, self.cast(text, trt.float32)])
        mask = self.binary(self.constant(self.position_bias(source_capacity, True)), self.key_mask(source_mask))
        for layer in range(text_cfg["num_layers"]):
            p = f"language_model.encoder.block.{layer}.layer"
            normalized = self.norm(x, p + ".0.layer_norm", text_cfg["layer_norm_epsilon"], rms=True)
            q, k, v = [self.linear(normalized, p + ".0.SelfAttention." + name) for name in ("q", "k", "v")]
            x = self.add(x, self.linear(self.attention(q, k, v, text_cfg["num_heads"], mask), p + ".0.SelfAttention.o"))
            x = self.t5_feedforward(x, p + ".1")
        x = self.norm(x, "language_model.encoder.final_layer_norm", text_cfg["layer_norm_epsilon"], rms=True)
        for layer in range(text_cfg["num_decoder_layers"]):
            p = f"language_model.decoder.block.{layer}.layer.1.EncDecAttention"
            for name in ("k", "v"):
                self.output(self.linear(x, p + "." + name), f"cross_{name}_{layer}")
        if debug:
            for tensor, name in [(image, "image_features"), (projected, "query_features"), (x, "encoder_hidden_state")]:
                self.output(tensor, name)

    def decoder(self, source_capacity, capacity):
        cfg = self.c["text_config"]
        self.use(self.parts[1])
        width = cfg["num_heads"] * cfg["d_kv"]
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        source_mask = self.n.add_input("source_mask", trt.float32, (source_capacity,))
        x = self.cast(self.n.add_gather(self.weight("language_model.shared.weight"), ids, 0).get_output(0), trt.float32)
        indices = self.constant(np.arange(capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.scale(future, -1e9), (1, 1, capacity))
        by_distance = self.constant(_bucket_relative_positions(
            -np.arange(capacity), False, cfg["relative_attention_num_buckets"],
            cfg["relative_attention_max_distance"]), np.int32)
        distance = self.binary(position, indices, trt.ElementWiseOperation.SUB)
        distance = self.binary(distance, self.constant([0], np.int32), trt.ElementWiseOperation.MAX)
        buckets = self.n.add_gather(by_distance, distance, 0).get_output(0)
        table = self.weight("language_model.decoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight",
                            np.float32)
        bias = self.n.add_gather(table, buckets, 0).get_output(0)
        bias = self.reshape(bias, (1, capacity, cfg["num_heads"]), (2, 0, 1))
        mask = self.binary(mask, bias)
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (capacity, 1))
        for layer in range(cfg["num_decoder_layers"]):
            p = f"language_model.decoder.block.{layer}.layer"
            normalized = self.norm(x, p + ".0.layer_norm", cfg["layer_norm_epsilon"], rms=True)
            query = self.linear(normalized, p + ".0.SelfAttention.q")
            cache = []
            for name in ("k", "v"):
                current = self.cast(self.linear(normalized, p + ".0.SelfAttention." + name), trt.float32)
                past = self.n.add_input(f"past_{name}_{layer}", trt.float32, (capacity, width))
                present = self.n.add_select(insert, current, past).get_output(0)
                self.output(present, f"present_{name}_{layer}")
                cache.append(present)
            context = self.attention(query, *cache, cfg["num_heads"], mask)
            x = self.add(x, self.linear(context, p + ".0.SelfAttention.o"))
            normal = self.norm(x, p + ".1.layer_norm", cfg["layer_norm_epsilon"], rms=True)
            query = self.linear(normal, p + ".1.EncDecAttention.q")
            cross = [self.n.add_input(f"cross_{name}_{layer}", trt.float32, (source_capacity, width)) for name in ("k", "v")]
            context = self.attention(query, *cross, cfg["num_heads"], self.key_mask(source_mask))
            x = self.add(x, self.linear(context, p + ".1.EncDecAttention.o"))
            x = self.t5_feedforward(x, p + ".2")
        x = self.norm(x, "language_model.decoder.final_layer_norm", cfg["layer_norm_epsilon"], rms=True)
        if cfg.get("scale_decoder_outputs", False):
            x = self.scale(x, cfg["d_model"] ** -0.5)
        self.output(self.linear(x, "language_model.lm_head"), "logits")


def compile_engine(config, weights, source_capacity, qformer_capacity, decoder_capacity,
                   mode, verbose=False, debug=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, config, weights, precision, quant)
    if mode == "encoder":
        graph.encoder(source_capacity, qformer_capacity, debug)
    elif mode == "decoder":
        graph.decoder(source_capacity, decoder_capacity)
    else:
        raise ValueError("instructblip engine must be encoder or decoder")
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError(f"instructblip TensorRT {mode} build failed")
    del graph, network, options, builder
    gc.collect()
    return bytes(plan)


def resolve_config(raw):
    if raw.get("model_type") != "instructblip" or raw.get("text_config", {}).get("model_type") != "t5":
        raise ValueError("instructblip requires the Flan-T5 encoder-decoder checkpoint")
    config = copy.deepcopy(raw)
    defaults = {
        "vision_config": {"hidden_size": 1408, "intermediate_size": 6144, "num_hidden_layers": 39,
            "num_attention_heads": 16, "image_size": 224, "patch_size": 14, "hidden_act": "gelu",
            "layer_norm_eps": 1e-6, "qkv_bias": True},
        "qformer_config": {"hidden_size": 768, "intermediate_size": 3072, "num_hidden_layers": 12,
            "num_attention_heads": 12, "hidden_act": "gelu", "layer_norm_eps": 1e-12,
            "max_position_embeddings": 512, "vocab_size": 30523, "cross_attention_frequency": 2},
        "text_config": {"relative_attention_max_distance": 128, "relative_attention_num_buckets": 32},
    }
    for name, values in defaults.items():
        config[name] = {**values, **config.get(name, {})}
    text = config["text_config"]
    if text.get("feed_forward_proj") != "gated-gelu":
        raise NotImplementedError("instructblip requires the checkpoint gated GELU T5 feed-forward layers")
    text.setdefault("dense_act_fn", "gelu_new")
    text.setdefault("num_decoder_layers", text["num_layers"])
    text.setdefault("scale_decoder_outputs", text.get("tie_word_embeddings", True))
    config["qformer_config"].setdefault("encoder_hidden_size", config["vision_config"]["hidden_size"])
    for name in ("vision_config", "qformer_config"):
        part = config[name]
        if part["hidden_size"] % part["num_attention_heads"] or part["hidden_act"] != "gelu":
            raise ValueError("instructblip requires divisible attention heads and exact GELU")
    if not config["vision_config"]["qkv_bias"]:
        raise NotImplementedError("instructblip requires the checkpoint fused QKV bias")
    return config


def required_shapes(config):
    vision, qformer, text = (config[name] for name in ("vision_config", "qformer_config", "text_config"))
    vh, qh, th = vision["hidden_size"], qformer["hidden_size"], text["d_model"]
    shapes = {"query_tokens": (1, config["num_query_tokens"], qh)}

    def norm(prefix, width, rms=False):
        shapes[prefix + ".weight"] = (width,)
        if not rms:
            shapes[prefix + ".bias"] = (width,)

    def linear(prefix, output, source, bias=True):
        shapes[prefix + ".weight"] = (output, source)
        if bias:
            shapes[prefix + ".bias"] = (output,)

    p = "vision_model.embeddings"
    count = (vision["image_size"] // vision["patch_size"]) ** 2 + 1
    shapes[p + ".class_embedding"] = (1, 1, vh)
    shapes[p + ".position_embedding"] = (1, count, vh)
    shapes[p + ".patch_embedding.weight"] = (vh, 3, vision["patch_size"], vision["patch_size"])
    shapes[p + ".patch_embedding.bias"] = (vh,)
    for index in range(vision["num_hidden_layers"]):
        p = f"vision_model.encoder.layers.{index}"
        norm(p + ".layer_norm1", vh)
        norm(p + ".layer_norm2", vh)
        linear(p + ".self_attn.qkv", 3 * vh, vh)
        linear(p + ".self_attn.projection", vh, vh)
        linear(p + ".mlp.fc1", vision["intermediate_size"], vh)
        linear(p + ".mlp.fc2", vh, vision["intermediate_size"])
    norm("vision_model.post_layernorm", vh)
    shapes["qformer.embeddings.word_embeddings.weight"] = (qformer["vocab_size"], qh)
    shapes["qformer.embeddings.position_embeddings.weight"] = (qformer["max_position_embeddings"], qh)
    norm("qformer.embeddings.layernorm", qh)
    for index in range(qformer["num_hidden_layers"]):
        p = f"qformer.encoder.layer.{index}"
        names = ["attention"] + (["crossattention"] if index % qformer["cross_attention_frequency"] == 0 else [])
        for name in names:
            for projection in ("query", "key", "value"):
                source = vh if name == "crossattention" and projection != "query" else qh
                linear(p + f".{name}.attention.{projection}", qh, source)
            linear(p + f".{name}.output.dense", qh, qh)
            norm(p + f".{name}.output.LayerNorm", qh)
        for suffix in ("", "_query"):
            linear(p + ".intermediate" + suffix + ".dense", qformer["intermediate_size"], qh)
            linear(p + ".output" + suffix + ".dense", qh, qformer["intermediate_size"])
            norm(p + ".output" + suffix + ".LayerNorm", qh)
    linear("language_projection", th, qh)
    shapes["language_model.shared.weight"] = (text["vocab_size"], th)
    shapes["language_model.lm_head.weight"] = (text["vocab_size"], th)
    inner = text["num_heads"] * text["d_kv"]
    for mode, count in (("encoder", text["num_layers"]), ("decoder", text["num_decoder_layers"])):
        for index in range(count):
            p = f"language_model.{mode}.block.{index}.layer"
            for layer, name in [(0, "SelfAttention")] + ([(1, "EncDecAttention")] if mode == "decoder" else []):
                for projection in ("q", "k", "v"):
                    linear(p + f".{layer}.{name}.{projection}", inner, th, False)
                linear(p + f".{layer}.{name}.o", th, inner, False)
                norm(p + f".{layer}.layer_norm", th, True)
            layer = 2 if mode == "decoder" else 1
            norm(p + f".{layer}.layer_norm", th, True)
            for name in ("wi_0", "wi_1"):
                linear(p + f".{layer}.DenseReluDense.{name}", text["d_ff"], th, False)
            linear(p + f".{layer}.DenseReluDense.wo", th, text["d_ff"], False)
        shapes[f"language_model.{mode}.block.0.layer.0.SelfAttention.relative_attention_bias.weight"] = (
            text["relative_attention_num_buckets"], text["num_heads"])
        norm(f"language_model.{mode}.final_layer_norm", th, True)
    return shapes


def load_weights(root, config):
    shapes, weights = required_shapes(config), {}
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tensors_by_shard = {}
    for name, shape in shapes.items():
        if name not in index:
            raise ValueError(f"instructblip checkpoint index omits {name}")
        shard = index[name]
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("instructblip checkpoint index contains an unsafe shard path")
        tensors_by_shard.setdefault(shard, []).append((name, shape))
    for shard, tensors in sorted(tensors_by_shard.items()):
        with safe_open(str(root / shard), framework="numpy") as source:
            keys = set(source.keys())
            for name, shape in tensors:
                if name not in keys or tuple(source.get_slice(name).get_shape()) != shape:
                    raise ValueError(f"instructblip invalid tensor {name}, expected {shape}")
                weights[name] = source.get_tensor(name).astype(np.float32, copy=False)
    return weights


def tokenizer_bytes(root):
    from transformers import AutoProcessor, PreTrainedTokenizerFast

    processor = AutoProcessor.from_pretrained(root, trust_remote_code=False, use_fast=False)
    result = []
    for tokenizer in (processor.tokenizer, processor.qformer_tokenizer):
        if not hasattr(tokenizer, "backend_tokenizer"):
            tokenizer = PreTrainedTokenizerFast(__slow_tokenizer=tokenizer)
        result.append(tokenizer.backend_tokenizer.to_str().encode())
    return tuple(result)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("instructblip does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("instructblip does not support max_prefill_tokens")
    precision = str(request.precision).lower()
    if request.task != "vision_language_generation" or precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("instructblip requires vision_language_generation, BF16 or FP32, and backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1), ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None), ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"instructblip does not support {field}")
    quantization = str(request.quantization or "none").lower()
    if quantization not in ("none", "fp8"):
        raise NotImplementedError("instructblip quantization must be none or fp8")
    if quantization == "fp8" and precision != "bf16":
        raise NotImplementedError("instructblip FP8 requires the bf16 precision")
    root = Path(request.model_dir)
    config = resolve_config(json.loads((root / "config.json").read_text()))
    image_size = config["vision_config"]["image_size"]
    if request.image_height not in (None, image_size) or request.image_width not in (None, image_size):
        raise NotImplementedError("instructblip uses the checkpoint image dimensions")
    processor = json.loads((root / "preprocessor_config.json").read_text())
    if processor["size"] != {"height": image_size, "width": image_size} or processor["resample"] != 3:
        raise NotImplementedError("instructblip requires the checkpoint square bicubic image processor")
    if not all(processor.get(key) for key in ("do_resize", "do_rescale", "do_normalize")) or processor["rescale_factor"] != 1 / 255:
        raise NotImplementedError("instructblip requires checkpoint image rescaling and normalization")
    source_capacity, qformer_capacity = 128, 64
    capacity = request.max_sequence_length or 128
    if config["num_query_tokens"] >= source_capacity or qformer_capacity > config["qformer_config"]["max_position_embeddings"]:
        raise ValueError("instructblip prompt capacities do not match the checkpoint geometry")
    text_tokenizer, qformer_tokenizer = tokenizer_bytes(root)
    weights = load_weights(root, config)
    quant = None
    if quantization == "fp8":
        from .quantization import language_quantization

        quant = language_quantization(config, weights, quantization)
    writer.set_header(family="instructblip", task=request.task, backend=request.backend)
    for mode in ("encoder", "decoder"):
        writer.add_bytes(mode + ".plan", compile_engine(config, weights, source_capacity, qformer_capacity,
                                                        capacity, mode, request.verbose, precision=precision,
                                                        quant=quant))
    writer.add_bytes("tokenizer.json", text_tokenizer)
    writer.add_bytes("qformer_tokenizer.json", qformer_tokenizer)
    text = config["text_config"]
    writer.add_json("runtime.json", {"schema_version": 1, "image_size": image_size,
        "image_mean": processor["image_mean"], "image_std": processor["image_std"],
        "source_capacity": source_capacity, "qformer_capacity": qformer_capacity,
        "decoder_capacity": capacity, "num_queries": config["num_query_tokens"],
        "num_layers": text["num_decoder_layers"], "kv_width": text["num_heads"] * text["d_kv"],
        "vocab_size": text["vocab_size"], "decoder_start_token_id": text["decoder_start_token_id"],
        "eos_token_id": text["eos_token_id"], "pad_token_id": text["pad_token_id"]})
