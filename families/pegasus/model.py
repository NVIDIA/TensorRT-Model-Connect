# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Pegasus encoder and one-token cached decoder with TensorRT.

All engine I/O is FP32, except token IDs and positions. Cache updates are ordinary
TensorRT operations. Each request starts with empty caches; the encoder runs once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorrt as trt


def sinusoidal_positions(length: int, width: int) -> np.ndarray:
    """PegasusSinusoidalPositionalEmbedding uses contiguous sine/cosine halves."""
    positions = np.arange(length, dtype=np.float64)[:, None]
    dimensions = np.arange(width, dtype=np.int64)[None, :]
    angles = positions / np.power(10000, 2 * (dimensions // 2) / width)
    split = (width + 1) // 2
    result = np.empty((length, width), dtype=np.float32)
    result[:, :split] = np.sin(angles[:, 0::2])
    result[:, split:] = np.cos(angles[:, 1::2])
    return result


def validate_config(config: dict) -> dict:
    if config.get("model_type") != "pegasus":
        raise ValueError("pegasus requires model_type=pegasus")
    for key in ("d_model", "vocab_size", "encoder_layers", "decoder_layers",
                "encoder_attention_heads", "decoder_attention_heads", "encoder_ffn_dim",
                "decoder_ffn_dim", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"pegasus requires positive integer {key}")
    for side in ("encoder", "decoder"):
        if config["d_model"] % config[f"{side}_attention_heads"]:
            raise ValueError(f"pegasus {side} heads must divide d_model")
    if config.get("activation_function", "gelu") != "relu":
        raise NotImplementedError("pegasus currently requires activation_function=relu")
    if config.get("scale_embedding", False) is not True:
        raise NotImplementedError("pegasus currently requires scaled token embeddings")
    config = dict(config)
    for field, default in (("decoder_start_token_id", 0), ("eos_token_id", 1), ("pad_token_id", 0)):
        token = config.setdefault(field, default)
        if type(token) is not int or not 0 <= token < min(config["vocab_size"], 2**31):
            raise ValueError(f"pegasus requires {field} to be an integer in the vocabulary")
    return config


def load_weights(model_dir: Path, config: dict) -> dict[str, np.ndarray]:
    """Read safetensors or a legacy state dictionary with the patched weights-only loader."""
    safe = model_dir / "model.safetensors"
    if safe.is_file():
        from safetensors.numpy import load_file
        source = load_file(str(safe))
    else:
        import torch
        from packaging.version import Version

        # GHSA-63cw-57p8-fm3p also affects the weights-only loader.
        if Version(torch.__version__) < Version("2.10.0"):
            raise RuntimeError("pegasus legacy checkpoint loading requires torch>=2.10.0")
        source = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    result = {}
    for name, value in source.items():
        if hasattr(value, "detach"):
            value = value.detach().float().numpy()
        result[name] = np.asarray(value, dtype=np.float32)
    if "model.shared.weight" not in result:
        raise ValueError("pegasus checkpoint lacks model.shared.weight")
    if result["model.shared.weight"].shape != (config["vocab_size"], config["d_model"]):
        raise ValueError("pegasus shared embedding shape disagrees with config")
    # Missing tied aliases are expected in safetensors checkpoints.
    result.setdefault("lm_head.weight", result["model.shared.weight"])
    result.setdefault("final_logits_bias", np.zeros((1, config["vocab_size"]), np.float32))
    return result


class Graph:
    """Static batch-one Pegasus graph; TensorRT owns all GPU lowering."""

    def __init__(self, network, config, weights):
        self.n, self.c, self.w = network, config, weights
        self.hidden = config["d_model"]
        self.constants = []

    def constant(self, values, dtype=np.float32):
        array = np.ascontiguousarray(values, dtype=dtype)
        self.constants.append(array)
        return self.n.add_constant(array.shape, trt.Weights(array)).get_output(0)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def linear(self, x, prefix):
        weight = self.constant(self.w[prefix + ".weight"].T)
        out = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                                          weight, trt.MatrixOperation.NONE).get_output(0)
        return self.binary(out, self.constant(self.w[prefix + ".bias"].reshape(1, -1)))

    def norm(self, x, prefix):
        layer = self.n.add_normalization(
            x, self.constant(self.w[prefix + ".weight"].reshape(1, -1)),
            self.constant(self.w[prefix + ".bias"].reshape(1, -1)), 1 << 1)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def embeddings(self, ids, positions, length, side):
        weight = self.w.get(f"model.{side}.embed_tokens.weight", self.w["model.shared.weight"])
        token = self.n.add_gather(self.constant(weight), ids, 0).get_output(0)
        token = self.binary(token, self.constant([[self.hidden ** 0.5]]),
                            trt.ElementWiseOperation.PROD)
        table = self.w.get(f"model.{side}.embed_positions.weight")
        if table is None:
            table = sinusoidal_positions(self.c["max_position_embeddings"], self.hidden)
        position = self.n.add_gather(self.constant(table), positions, 0).get_output(0)
        return self.binary(self.reshape(token, (length, self.hidden)),
                           self.reshape(position, (length, self.hidden)))

    def heads(self, x, length, count):
        return self.reshape(x, (length, count, self.hidden // count), (1, 0, 2))

    def attention(self, q, k, v, mask, prefix, heads, qlen, klen):
        query = self.heads(self.linear(q, prefix + ".q_proj"), qlen, heads)
        key = self.heads(k, klen, heads)
        value = self.heads(v, klen, heads)
        query = self.binary(query, self.constant([[[1 / (self.hidden // heads) ** 0.5]]]),
                            trt.ElementWiseOperation.PROD)
        scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE,
                                             key, trt.MatrixOperation.TRANSPOSE).get_output(0)
        scores = self.binary(scores, mask)
        softmax = self.n.add_softmax(scores)
        softmax.axes = 1 << 2
        context = self.n.add_matrix_multiply(softmax.get_output(0), trt.MatrixOperation.NONE,
                                              value, trt.MatrixOperation.NONE).get_output(0)
        transposed = self.n.add_shuffle(context)
        transposed.first_transpose = (1, 0, 2)
        transposed.reshape_dims = (qlen, self.hidden)
        return self.linear(transposed.get_output(0), prefix + ".out_proj")

    def feed_forward(self, x, prefix):
        normed = self.norm(x, prefix + ".final_layer_norm")
        hidden = self.linear(normed, prefix + ".fc1")
        hidden = self.n.add_activation(hidden, trt.ActivationType.RELU).get_output(0)
        return self.binary(x, self.linear(hidden, prefix + ".fc2"))

    def output(self, x, name):
        x.name = name
        self.n.mark_output(x)

    def encoder(self, length):
        ids = self.n.add_input("input_ids", trt.int32, (length,))
        mask = self.reshape(self.n.add_input("attention_mask", trt.float32, (length,)), (1, 1, length))
        positions = self.constant(np.arange(length), np.int32)
        x = self.embeddings(ids, positions, length, "encoder")
        heads = self.c["encoder_attention_heads"]
        for layer in range(self.c["encoder_layers"]):
            prefix = f"model.encoder.layers.{layer}"
            normed = self.norm(x, prefix + ".self_attn_layer_norm")
            key = self.linear(normed, prefix + ".self_attn.k_proj")
            value = self.linear(normed, prefix + ".self_attn.v_proj")
            x = self.binary(x, self.attention(normed, key, value, mask,
                                               prefix + ".self_attn", heads, length, length))
            x = self.feed_forward(x, prefix)
        self.output(self.norm(x, "model.encoder.layer_norm"), "encoder_output")

    def decoder(self, length):
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        memory = self.n.add_input("encoder_output", trt.float32, (length, self.hidden))
        memory_mask = self.reshape(self.n.add_input("attention_mask", trt.float32, (length,)),
                                   (1, 1, length))
        positions = self.constant(np.arange(length), np.int32)
        future = self.binary(positions, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD),
                            (1, 1, length))
        insert = self.binary(positions, position, trt.ElementWiseOperation.EQUAL)
        insert = self.reshape(insert, (length, 1))
        x = self.embeddings(ids, position, 1, "decoder")
        heads = self.c["decoder_attention_heads"]
        for layer in range(self.c["decoder_layers"]):
            prefix = f"model.decoder.layers.{layer}"
            normed = self.norm(x, prefix + ".self_attn_layer_norm")
            caches = []
            for component in ("k", "v"):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (length, self.hidden))
                current = self.linear(normed, prefix + f".self_attn.{component}_proj")
                cache = self.n.add_select(insert, current, past).get_output(0)
                self.output(cache, f"present_{component}_{layer}")
                caches.append(cache)
            x = self.binary(x, self.attention(normed, *caches, mask,
                                               prefix + ".self_attn", heads, 1, length))
            normed = self.norm(x, prefix + ".encoder_attn_layer_norm")
            key = self.linear(memory, prefix + ".encoder_attn.k_proj")
            value = self.linear(memory, prefix + ".encoder_attn.v_proj")
            x = self.binary(x, self.attention(normed, key, value, memory_mask,
                                               prefix + ".encoder_attn", heads, 1, length))
            x = self.feed_forward(x, prefix)
        x = self.norm(x, "model.decoder.layer_norm")
        logits = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
                     self.constant(self.w["lm_head.weight"].T), trt.MatrixOperation.NONE).get_output(0)
        self.output(self.binary(logits, self.constant(self.w["final_logits_bias"])), "logits")


def compile_engine(config, weights, length, *, decoder, verbose=False):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    graph = Graph(network, config, weights)
    (graph.decoder if decoder else graph.encoder)(length)
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("pegasus TensorRT engine build failed")
    return bytes(plan)


def build(request, writer):
    """Build one family-owned Pegasus bundle, with a fixed source/cache capacity."""
    if request.backend != "trt":
        raise NotImplementedError("pegasus currently supports backend=trt")
    if request.task != "text_generation" or request.precision != "fp32":
        raise ValueError("pegasus supports text_generation with precision=fp32")
    if request.dynamic_kv_cache:
        raise NotImplementedError("pegasus does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("pegasus does not support max_prefill_tokens")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1),
        ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None),
        ("mtp_seq_len", request.mtp_seq_len, None), ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"pegasus does not support {field}")
    if request.quantization not in (None, "none"):
        raise NotImplementedError("pegasus does not support quantization")
    root = Path(request.model_dir)
    config = validate_config(json.loads((root / "config.json").read_text()))
    length = request.max_sequence_length or min(128, config["max_position_embeddings"])
    if length > config["max_position_embeddings"]:
        raise ValueError("pegasus max_sequence_length exceeds position capacity")
    tokenizer = root / "tokenizer.json"
    if not tokenizer.is_file():
        raise FileNotFoundError("pegasus requires a fast tokenizer.json")
    weights = load_weights(root, config)
    writer.set_header(family="pegasus", task=request.task, backend=request.backend)
    for decoder, name in ((False, "encoder.plan"), (True, "decoder.plan")):
        writer.add_bytes(name, compile_engine(config, weights, length, decoder=decoder,
                                               verbose=request.verbose))
    writer.add_bytes("tokenizer.json", tokenizer.read_bytes())
    writer.add_json("runtime.json", {
        "schema_version": 1, "hidden_size": config["d_model"], "vocab_size": config["vocab_size"],
        "decoder_layers": config["decoder_layers"], "max_sequence_length": length,
        "decoder_start_token_id": config["decoder_start_token_id"],
        "eos_token_id": config["eos_token_id"], "pad_token_id": config["pad_token_id"],
    })
