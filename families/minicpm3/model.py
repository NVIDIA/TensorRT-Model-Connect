# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MiniCPM3 low-rank attention, LongRoPE factors, and scaled residual branches."""

import json
import math
from pathlib import Path
import zipfile

import numpy as np
import tensorrt as trt


def canonical_config(config):
    result = dict(config)
    heads = config["num_attention_heads"]
    result["qk_head_dim"] = config["qk_nope_head_dim"] + config["qk_rope_head_dim"]
    result["v_head_dim"] = config["hidden_size"] // heads
    for name, value in (("rope_theta", 10000.0), ("scale_emb", 1.0), ("scale_depth", 1.0), ("dim_model_base", 1.0)):
        result.setdefault(name, value)
    return result


def geometry(config):
    if config.get("model_type") != "minicpm3":
        raise ValueError("minicpm3 requires model_type=minicpm3")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "max_position_embeddings", "vocab_size"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"minicpm3 requires positive integer {key}")
    if config["hidden_size"] % config["num_attention_heads"] or config["qk_rope_head_dim"] % 2:
        raise ValueError("minicpm3 requires divided value heads and an even rotary width")
    if config["num_key_value_heads"] != config["num_attention_heads"]:
        raise NotImplementedError("minicpm3 requires equal query and expanded KV head counts")
    if config.get("hidden_act", "silu") != "silu" or config.get("attention_bias", False) or config.get("pretraining_tp", 1) != 1:
        raise NotImplementedError("minicpm3 requires SiLU, unbiased attention, and pretraining_tp=1")
    scaling = config.get("rope_scaling", {})
    if not isinstance(scaling, dict) or scaling.get("type") != "longrope":
        raise NotImplementedError("minicpm3 requires its LongRoPE checkpoint factors")
    for name in ("short_factor", "long_factor"):
        values = np.asarray(scaling.get(name, []), dtype=np.float32)
        if values.shape != (config["qk_rope_head_dim"] // 2,) or not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(f"minicpm3 invalid LongRoPE {name}")
    original = scaling.get("original_max_position_embeddings")
    if type(original) is not int or original <= 1 or config["max_position_embeddings"] < original:
        raise ValueError("minicpm3 invalid original LongRoPE position capacity")
    for name in ("scale_emb", "scale_depth", "dim_model_base"):
        if not math.isfinite(config.get(name, 1.0)) or config.get(name, 1.0) <= 0:
            raise ValueError(f"minicpm3 requires positive finite {name}")
    heads = config["num_attention_heads"]
    return heads * (config["qk_nope_head_dim"] + config["qk_rope_head_dim"]), config["hidden_size"]


def rotary_tables(config, length):
    dim, theta = config["qk_rope_head_dim"], config.get("rope_theta", 10000.0)
    scaling = config["rope_scaling"]
    original = scaling["original_max_position_embeddings"]
    # Upstream constructs its initial cache at the checkpoint's full maximum,
    # selecting factors from that length even for a smaller inference profile.
    name = "long_factor" if config["max_position_embeddings"] > original else "short_factor"
    factors = np.asarray(scaling[name], np.float32)
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    inverse = np.float32(1) / np.power(float(theta), exponents).astype(np.float32)
    scaled_positions = np.arange(length, dtype=np.float32)[:, None] * (np.float32(1) / factors)[None, :]
    angles = scaled_positions * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    amplitude = np.float32(math.sqrt(1 + math.log(config["max_position_embeddings"] / original) / math.log(original)))
    return np.cos(angles).astype(np.float32) * amplitude, np.sin(angles).astype(np.float32) * amplitude


def load_weights(root, config):
    key_width, value_width = geometry(config)
    import torch

    path = root / "pytorch_model.bin"
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(path))
    weights = {name: value.float().numpy() for name, value in state.items()}
    if "lm_head.weight" not in weights:
        if not config.get("tie_word_embeddings", True):
            raise ValueError("minicpm3 checkpoint lacks its untied language head")
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    width, inner, q_rank, kv_rank = (config[key] for key in ("hidden_size", "intermediate_size", "q_lora_rank", "kv_lora_rank"))
    heads, nope, rope = (config[key] for key in ("num_attention_heads", "qk_nope_head_dim", "qk_rope_head_dim"))
    required = {"model.embed_tokens.weight": (config["vocab_size"], width), "lm_head.weight": (config["vocab_size"], width),
                "model.norm.weight": (width,)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            required[prefix + name + ".weight"] = (width,)
        for name, shape in (("q_a_proj.weight", (q_rank, width)), ("q_a_layernorm.weight", (q_rank,)),
                            ("q_b_proj.weight", (key_width, q_rank)), ("kv_a_proj_with_mqa.weight", (kv_rank + rope, width)),
                            ("kv_a_layernorm.weight", (kv_rank,)), ("kv_b_proj.weight", (heads * nope + value_width, kv_rank)),
                            ("o_proj.weight", (width, value_width))):
            required[prefix + "self_attn." + name] = shape
        for name, shape in (("gate_proj.weight", (inner, width)), ("up_proj.weight", (inner, width)),
                            ("down_proj.weight", (width, inner))):
            required[prefix + "mlp." + name] = shape
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"minicpm3 missing or invalid checkpoint tensor: {name}, expected {shape}")
    return weights


# Build precision -> TensorRT dtype of the projection, embedding and head weights.
DTYPES = {"fp16": trt.float16, "fp32": trt.float32}
# NumPy storage of each TensorRT weight dtype.
_NUMPY = {trt.float32: np.float32, trt.float16: np.float16}


class Graph:
    """The decoder network. With a 16-bit ``dtype`` the projection, embedding and head weights
    and their GEMMs use that dtype; the residual stream, norms, attention and cache stay float32."""

    def __init__(self, network, config, weights, capacity, dtype=trt.float32, quant=None):
        self.n, self.c, self.w, self.capacity = network, canonical_config(config), weights, capacity
        self.key_width, self.value_width = geometry(config)
        self.dtype, self.quant = dtype, quant
        self.constants = []

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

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
        if self.quant is not None and self.quant.quantized(name):
            if name + ".bias" in self.w:
                raise ValueError(f"minicpm3 quantized projection {name} must be unbiased")
            # FP8 GEMMs dequantize to float32: a float16 Dequantize gives nonfinite logits.
            return self.quant.matmul(self, x, self.w[name + ".weight"], name)
        weight = self.constant(self.w[name + ".weight"].T, _NUMPY[self.dtype])
        x = self.n.add_matrix_multiply(self.cast(x, self.dtype), trt.MatrixOperation.NONE,
            weight, trt.MatrixOperation.NONE).get_output(0)
        x = self.cast(x, trt.float32)
        if name + ".bias" in self.w:
            x = self.binary(x, self.constant(self.w[name + ".bias"].reshape(1, -1)))
        return x

    def norm(self, x, name, epsilon=None):
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        epsilon = self.c["rms_norm_eps"] if epsilon is None else epsilon
        variance = self.binary(variance, self.constant([[epsilon]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        normal = self.binary(x, inverse, trt.ElementWiseOperation.PROD)
        return self.binary(self.constant(self.w[name + ".weight"].reshape(1, -1)), normal, trt.ElementWiseOperation.PROD)

    def rotate(self, x, heads, cos, sin):
        dim = self.c["qk_rope_head_dim"]
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        rotated = self.n.add_concatenation([negative, first])
        rotated.axis = 2
        return self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                           self.binary(rotated.get_output(0), sin, trt.ElementWiseOperation.PROD))

    def slice(self, x, start, shape):
        return self.n.add_slice(x, start, shape, (1,) * len(shape)).get_output(0)

    def build(self):
        heads, qk, nope, rope, value_dim = (self.c[key] for key in
            ("num_attention_heads", "qk_head_dim", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim"))
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        table = self.constant(self.w["model.embed_tokens.weight"], _NUMPY[self.dtype])
        x = self.cast(self.n.add_gather(table, ids, 0).get_output(0), trt.float32)
        x = self.binary(x, self.constant([[self.c["scale_emb"]]]), trt.ElementWiseOperation.PROD)
        tables = rotary_tables(self.c, self.capacity)
        cos, sin = [self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                 (1, 1, rope)) for table in tables]
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.n.add_cast(self.binary(indices, position, trt.ElementWiseOperation.GREATER), trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD), (1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            attention = prefix + ".self_attn"
            normal = self.norm(x, prefix + ".input_layernorm")
            query = self.linear(self.norm(self.linear(normal, attention + ".q_a_proj"), attention + ".q_a_layernorm", 1e-6),
                                attention + ".q_b_proj")
            query = self.reshape(query, (1, heads, qk))
            q_pass = self.slice(query, (0, 0, 0), (1, heads, nope))
            q_rot = self.slice(query, (0, 0, nope), (1, heads, rope))
            latent = self.linear(normal, attention + ".kv_a_proj_with_mqa")
            k_pass = self.slice(latent, (0, 0), (1, self.c["kv_lora_rank"]))
            k_rot = self.reshape(self.slice(latent, (0, self.c["kv_lora_rank"]), (1, rope)), (1, 1, rope))
            expanded = self.linear(self.norm(k_pass, attention + ".kv_a_layernorm", 1e-6), attention + ".kv_b_proj")
            expanded = self.reshape(expanded, (1, heads, nope + value_dim))
            key = self.slice(expanded, (0, 0, 0), (1, heads, nope))
            value = self.reshape(self.slice(expanded, (0, 0, nope), (1, heads, value_dim)), (1, self.value_width))
            q_rot = self.rotate(q_rot, heads, cos, sin)
            k_rot = self.rotate(k_rot, 1, cos, sin)
            k_rot = self.binary(k_rot, self.constant(np.zeros((1, heads, rope))))
            query_concat = self.n.add_concatenation([q_pass, q_rot])
            query_concat.axis = 2
            query = self.reshape(query_concat.get_output(0), (heads, 1, qk))
            key_concat = self.n.add_concatenation([key, k_rot])
            key_concat.axis = 2
            key = self.reshape(key_concat.get_output(0), (1, self.key_width))
            caches = []
            for component, current, width, dim in (("k", key, self.key_width, qk), ("v", value, self.value_width, value_dim)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, width))
                output = self.n.add_select(insert, current, past).get_output(0)
                output.name = f"present_{component}_{layer}"
                self.n.mark_output(output)
                caches.append(self.reshape(output, (self.capacity, heads, dim), (1, 0, 2)))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[qk ** -0.5]]]), trt.ElementWiseOperation.PROD)
            probabilities = self.n.add_softmax(self.binary(scores, mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, caches[1],
                                                 trt.MatrixOperation.NONE).get_output(0)
            context = self.reshape(context, (1, self.value_width))
            attention_out = self.linear(context, attention + ".o_proj")
            multiplier = self.constant([[self.c["scale_depth"] / math.sqrt(self.c["num_hidden_layers"]) ]])
            x = self.binary(x, self.binary(attention_out, multiplier, trt.ElementWiseOperation.PROD))
            normal = self.norm(x, prefix + ".post_attention_layernorm")
            gate = self.linear(normal, prefix + ".mlp.gate_proj")
            sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            up = self.linear(normal, prefix + ".mlp.up_proj")
            activated = self.binary(self.binary(gate, sigmoid, trt.ElementWiseOperation.PROD), up, trt.ElementWiseOperation.PROD)
            feed_forward = self.linear(activated, prefix + ".mlp.down_proj")
            x = self.binary(x, self.binary(feed_forward, multiplier, trt.ElementWiseOperation.PROD))
        normalized = self.norm(x, "model.norm")
        normalized = self.binary(normalized, self.constant([[self.c["hidden_size"] / self.c["dim_model_base"]]]),
                                 trt.ElementWiseOperation.DIV)
        logits = self.linear(normalized, "lm_head")
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, verbose=False, dtype=trt.float32, quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(options)
    graph = Graph(network, config, weights, capacity, dtype, quant)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("minicpm3 TensorRT decoder build failed")
    return plan


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("minicpm3 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("minicpm3 does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision not in DTYPES or request.backend != "trt":
        raise ValueError("minicpm3 requires text_generation, precision fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"minicpm3 does not support {field}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise ValueError(f"minicpm3 quantization must be none or fp8, not {quantization!r}")
    if quantization != "none" and request.precision != "fp16":
        raise ValueError("minicpm3 FP8 quantization requires fp16 precision")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    key_width, value_width = geometry(config)
    capacity = request.max_sequence_length or 256
    if capacity > config["max_position_embeddings"]:
        raise ValueError("minicpm3 sequence capacity exceeds checkpoint positions")
    weights = load_weights(root, config)
    quant = None
    if quantization != "none":
        from .quantization import decoder_quantization

        quant = decoder_quantization(config, weights["model.norm.weight"], quantization)
    writer.set_header(family="minicpm3", task=request.task, backend=request.backend)
    plan = compile_engine(config, weights, capacity, request.verbose, DTYPES[request.precision], quant)
    writer.add_bytes("decoder.plan", memoryview(plan))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["num_hidden_layers"], "key_width": key_width, "value_width": value_width, "max_sequence_length": capacity,
        "bos_token_id": config["bos_token_id"], "eos_token_ids": config["eos_token_id"] if isinstance(config["eos_token_id"], list) else [config["eos_token_id"]]})
