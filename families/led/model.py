# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LED local windows and a global first source token, lowered entirely by TensorRT.

The projections (including the vocabulary projection), attention and GELU run in the build
precision (fp16 by default, or fp32). The embedding sums, residual stream, layer norms, logits and
every engine input and output stay float32 at both precisions, so the runtime is the same for
every precision.
"""

import json
from pathlib import Path
import zipfile

import numpy as np
import tensorrt as trt

# Work type and numpy storage type of the projections and attention per build precision.
PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}
# Additive mask value of the 16-bit attention; float32 masks use -1e9, which overflows fp16.
_FP16_MASK = -3.0e4


def validate_config(config):
    if config.get("model_type") != "led":
        raise ValueError("led requires model_type=led")
    for key in ("d_model", "vocab_size", "encoder_layers", "decoder_layers", "encoder_attention_heads",
                "decoder_attention_heads", "encoder_ffn_dim", "decoder_ffn_dim", "max_encoder_position_embeddings",
                "max_decoder_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"led requires positive integer {key}")
    for side in ("encoder", "decoder"):
        if config["d_model"] % config[side + "_attention_heads"]:
            raise ValueError("led head counts must divide d_model")
    windows = config.get("attention_window", 512)
    windows = [windows] * config["encoder_layers"] if isinstance(windows, int) else windows
    if len(windows) != config["encoder_layers"] or any(type(x) is not int or x <= 0 or x % 2 for x in windows):
        raise ValueError("led requires a positive even attention window per encoder layer")
    if len(set(windows)) != 1:
        raise NotImplementedError("led currently supports equal encoder attention windows")
    if config.get("activation_function", "gelu") != "gelu":
        raise NotImplementedError("led requires exact GELU")
    return windows


def load_weights(root, config):
    import torch

    validate_config(config)
    path = root / "pytorch_model.bin"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
    weights = {name: tensor.float().numpy() for name, tensor in state.items()}
    width, vocab = config["d_model"], config["vocab_size"]
    if "lm_head.weight" not in weights and config.get("tie_word_embeddings", True):
        weights["lm_head.weight"] = weights["led.shared.weight"]
    required = {"led.shared.weight": (vocab, width), "lm_head.weight": (vocab, width),
                "final_logits_bias": (1, vocab)}
    for side in ("encoder", "decoder"):
        prefix = "led." + side
        required[prefix + ".embed_positions.weight"] = (config["max_" + side + "_position_embeddings"], width)
        for component in ("weight", "bias"):
            required[prefix + ".layernorm_embedding." + component] = (width,)
        inner = config[side + "_ffn_dim"]
        for layer in range(config[side + "_layers"]):
            prefix = f"led.{side}.layers.{layer}"
            norms = ("self_attn_layer_norm", "final_layer_norm") + (("encoder_attn_layer_norm",) if side == "decoder" else ())
            for norm in norms:
                required[prefix + "." + norm + ".weight"] = (width,)
                required[prefix + "." + norm + ".bias"] = (width,)
            projections = (["self_attn.longformer_self_attn." + name for name in
                            ("query", "key", "value", "query_global", "key_global", "value_global")] + ["self_attn.output"]
                           if side == "encoder" else [attention + "." + projection for attention in ("self_attn", "encoder_attn")
                                                      for projection in ("q_proj", "k_proj", "v_proj", "out_proj")])
            for projection in projections:
                required[prefix + "." + projection + ".weight"] = (width, width)
                required[prefix + "." + projection + ".bias"] = (width,)
            for name, shape in (("fc1.weight", (inner, width)), ("fc1.bias", (inner,)),
                                ("fc2.weight", (width, inner)), ("fc2.bias", (width,))):
                required[prefix + "." + name] = shape
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"led missing or invalid checkpoint tensor: {name}, expected {shape}")
    return weights


class Graph:
    def __init__(self, network, config, weights, precision="fp32"):
        self.n, self.c, self.w = network, config, weights
        self.hidden = config["d_model"]
        self.windows = validate_config(config)
        self.work, self.work_numpy = PRECISIONS[precision]
        self.constants = []

    def constant(self, values, dtype=np.float32):
        array = np.ascontiguousarray(values, dtype=dtype)
        self.constants.append(array)
        return self.n.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def work_constant(self, values):
        return self.constant(values, self.work_numpy)

    def cast(self, x, dtype):
        # Always add the cast: TensorRT removes a cast to the same type.
        return self.n.add_cast(x, dtype).get_output(0)

    def work_mask(self, mask):
        """A float32 additive mask in the work type; 16-bit masks saturate at -3e4, not -inf."""
        if self.work == trt.float32:
            return mask
        floor = self.binary(mask, self.constant(np.full((1,) * len(mask.shape), _FP16_MASK)),
                            trt.ElementWiseOperation.MAX)
        return self.cast(floor, self.work)

    def residual(self, x, update):
        """Add a work-type update to the float32 residual stream."""
        return self.binary(x, self.cast(update, trt.float32))

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def linear(self, x, prefix):
        """``x @ weight.T + bias`` in the work type."""
        weight = self.work_constant(self.w[prefix + ".weight"].T)
        out = self.n.add_matrix_multiply(self.cast(x, self.work), trt.MatrixOperation.NONE,
                                          weight, trt.MatrixOperation.NONE).get_output(0)
        return self.binary(out, self.work_constant(self.w[prefix + ".bias"].reshape(1, -1)))

    def norm(self, x, prefix):
        """Float32 layer norm of the float32 residual stream."""
        layer = self.n.add_normalization(
            self.cast(x, trt.float32), self.constant(self.w[prefix + ".weight"].reshape(1, -1)),
            self.constant(self.w[prefix + ".bias"].reshape(1, -1)), 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def embeddings(self, ids, positions, length, side):
        # The tables are stored in the work type; the sum and its norm are float32.
        token = self.n.add_gather(self.work_constant(self.w["led.shared.weight"]), ids, 0).get_output(0)
        position = self.n.add_gather(self.work_constant(self.w[f"led.{side}.embed_positions.weight"]),
                                     positions, 0).get_output(0)
        token, position = self.cast(token, trt.float32), self.cast(position, trt.float32)
        return self.norm(self.binary(self.reshape(token, (length, self.hidden)),
                                     self.reshape(position, (length, self.hidden))), f"led.{side}.layernorm_embedding")

    def heads(self, x, length, count):
        return self.reshape(x, (length, count, self.hidden // count), (1, 0, 2))

    def attention_context(self, query, key, value, mask, heads, query_length, key_length):
        query = self.heads(query, query_length, heads)
        key, value = [self.heads(x, key_length, heads) for x in (key, value)]
        query = self.binary(query, self.work_constant([[[1 / (self.hidden // heads) ** 0.5]]]),
                            trt.ElementWiseOperation.PROD)
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE).get_output(0)
        probabilities = self.n.add_softmax(self.binary(scores, self.work_mask(mask)))
        probabilities.axes = 1 << 2
        context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                             trt.MatrixOperation.NONE).get_output(0)
        merged = self.n.add_shuffle(context)
        merged.first_transpose = (1, 0, 2)
        merged.reshape_dims = (query_length, self.hidden)
        return merged.get_output(0)

    def attention(self, x, key, value, mask, prefix, heads, query_length, key_length):
        query = self.linear(x, prefix + ".q_proj")
        return self.linear(self.attention_context(query, key, value, mask, heads, query_length, key_length), prefix + ".out_proj")

    def feed_forward(self, x, prefix):
        hidden = self.n.add_activation(self.linear(x, prefix + ".fc1"), trt.ActivationType.GELU_ERF).get_output(0)
        return self.norm(self.residual(x, self.linear(hidden, prefix + ".fc2")), prefix + ".final_layer_norm")

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)

    def encoder(self, length):
        ids = self.n.add_input("input_ids", trt.int32, (length,))
        mask = self.n.add_input("attention_mask", trt.float32, (length,))
        key_mask = self.reshape(mask, (1, 1, length))
        valid_query = self.binary(self.reshape(mask, (length, 1)), self.constant([[0]]), trt.ElementWiseOperation.EQUAL)
        first_query = self.constant((np.arange(length) == 0).reshape(length, 1), np.bool_)
        x = self.embeddings(ids, self.constant(np.arange(length), np.int32), length, "encoder")
        heads = self.c["encoder_attention_heads"]
        indices = np.arange(length)
        for layer in range(self.c["encoder_layers"]):
            prefix = f"led.encoder.layers.{layer}"
            attention = prefix + ".self_attn.longformer_self_attn"
            x_work = self.cast(x, self.work)
            # Non-global queries see their local window and the first source token.
            allowed = np.abs(indices[:, None] - indices[None, :]) <= self.windows[layer] // 2
            allowed[:, 0] = True
            band = np.where(allowed, 0, -1e9).astype(np.float32).reshape(1, length, length)
            local_mask = self.binary(self.constant(band), key_mask, trt.ElementWiseOperation.MIN)
            query, key, value = [self.linear(x_work, attention + "." + name) for name in ("query", "key", "value")]
            local = self.attention_context(query, key, value, local_mask, heads, length, length)
            first = self.n.add_slice(x_work, (0, 0), (1, self.hidden), (1, 1)).get_output(0)
            global_context = self.attention_context(self.linear(first, attention + ".query_global"),
                self.linear(x_work, attention + ".key_global"), self.linear(x_work, attention + ".value_global"),
                key_mask, heads, 1, length)
            context = self.n.add_select(first_query, global_context, local).get_output(0)
            context = self.n.add_select(valid_query, context, self.work_constant(np.zeros((1, self.hidden)))).get_output(0)
            x = self.norm(self.residual(x, self.linear(context, prefix + ".self_attn.output")), prefix + ".self_attn_layer_norm")
            x = self.feed_forward(x, prefix)
        self.output(x, "encoder_output")

    def decoder(self, source_length, cache_length):
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        memory = self.cast(self.n.add_input("encoder_output", trt.float32, (source_length, self.hidden)), self.work)
        memory_mask = self.reshape(self.n.add_input("attention_mask", trt.float32, (source_length,)), (1, 1, source_length))
        indices = self.constant(np.arange(cache_length), np.int32)
        future = self.n.add_cast(self.binary(indices, position, trt.ElementWiseOperation.GREATER), trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, cache_length))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (cache_length, 1))
        x = self.embeddings(ids, position, 1, "decoder")
        heads = self.c["decoder_attention_heads"]
        for layer in range(self.c["decoder_layers"]):
            prefix = f"led.decoder.layers.{layer}"
            caches = []
            for component in ("k", "v"):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (cache_length, self.hidden))
                current = self.cast(self.linear(x, prefix + f".self_attn.{component}_proj"), trt.float32)
                cached = self.n.add_select(insert, current, past).get_output(0)
                self.output(cached, f"present_{component}_{layer}")
                caches.append(self.cast(cached, self.work))
            x = self.norm(self.residual(x, self.attention(x, *caches, mask, prefix + ".self_attn", heads, 1, cache_length)),
                          prefix + ".self_attn_layer_norm")
            key, value = [self.linear(memory, prefix + ".encoder_attn." + component + "_proj") for component in ("k", "v")]
            x = self.norm(self.residual(x, self.attention(x, key, value, memory_mask, prefix + ".encoder_attn", heads, 1, source_length)),
                          prefix + ".encoder_attn_layer_norm")
            x = self.feed_forward(x, prefix)
        logits = self.n.add_matrix_multiply(self.cast(x, self.work), trt.MatrixOperation.NONE,
                                            self.work_constant(self.w["lm_head.weight"].T),
                                            trt.MatrixOperation.NONE).get_output(0)
        logits = self.binary(self.cast(logits, trt.float32), self.constant(self.w["final_logits_bias"]))
        self.output(logits, "logits")


def compile_engine(config, weights, length, *, decoder, verbose=False, precision="fp32"):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, weights, precision)
    if decoder:
        graph.decoder(length, min(length, config["max_decoder_position_embeddings"]))
    else:
        graph.encoder(length)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("led TensorRT engine build failed")
    return bytes(plan)


def build(request, writer):
    """Build one family-owned LED bundle, with a fixed source/cache capacity."""
    if request.backend != "trt":
        raise NotImplementedError("led currently supports backend=trt")
    if request.task != "conditional_text_generation" or request.precision not in PRECISIONS:
        raise ValueError("led supports conditional_text_generation with precision fp16 or fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("led does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("led does not support max_prefill_tokens")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None), ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"led does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("led does not support quantization")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    windows = validate_config(config)
    length = request.max_sequence_length or windows[0]
    if length > config["max_encoder_position_embeddings"] or length % windows[0]:
        raise ValueError("led source capacity must be complete attention windows within checkpoint positions")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(root, use_fast=True, trust_remote_code=False)
    tokenizer_bytes = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    weights = load_weights(root, config)
    writer.set_header(family="led", task=request.task, backend=request.backend)
    for decoder, name in ((False, "encoder.plan"), (True, "decoder.plan")):
        writer.add_bytes(name, compile_engine(config, weights, length, decoder=decoder,
                                               verbose=request.verbose, precision=request.precision))
    writer.add_bytes("tokenizer.json", tokenizer_bytes)
    writer.add_json("runtime.json", {
        "schema_version": 1, "hidden_size": config["d_model"], "vocab_size": config["vocab_size"],
        "decoder_layers": config["decoder_layers"], "max_source_length": length,
        "max_decode_length": min(length, config["max_decoder_position_embeddings"]),
        "decoder_start_token_id": config.get("decoder_start_token_id", 0),
        "eos_token_id": config.get("eos_token_id", 1), "pad_token_id": config.get("pad_token_id", 0),
    })
