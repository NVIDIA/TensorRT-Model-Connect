# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HyperCLOVAX GQA, post-normalized residual branches, and MuP scaling."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import ml_dtypes
import numpy as np
from safetensors import safe_open
import tensorrt as trt

BF16 = ml_dtypes.bfloat16
PROJECTIONS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def geometry(config):
    if config.get("model_type") != "hyperclovax":
        raise ValueError("hyperclovax requires model_type=hyperclovax")
    for key in ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim",
                "num_hidden_layers", "vocab_size", "intermediate_size", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"hyperclovax requires positive integer {key}")
    heads, kv, dim = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
    if heads % kv or dim % 2:
        raise ValueError("hyperclovax requires divisible query/KV heads and an even rotary width")
    if config.get("hidden_act") != "silu" or (config.get("attention_bias", False) or config.get("mlp_bias", False)):
        raise NotImplementedError("hyperclovax requires SiLU and unbiased projections")
    rope = config.get("rope_parameters") or config.get("rope_scaling")
    if rope is not None and rope.get("rope_type", rope.get("type", "default")) != "default":
        raise NotImplementedError("hyperclovax currently supports unscaled rotary positions")
    if not config.get("use_post_norm", True):
        raise NotImplementedError("hyperclovax requires the checkpoint post-normalized residual branches")
    for name in ("embedding_multiplier", "attention_multiplier", "residual_multiplier", "logits_scaling"):
        if not isinstance(config.get(name), (float, int)) or not np.isfinite(config[name]):
            raise ValueError(f"hyperclovax requires finite {name}")
    return heads * dim, kv * dim


def rotary_tables(length, dim, theta):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    # Round the power before the reciprocal, preserving the upstream FP32
    # frequency construction instead of accumulating position-dependent error.
    powers = np.power(float(theta), exponents).astype(np.float32)
    inverse = np.float32(1) / powers
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def required_shapes(config):
    query_width, kv_width = geometry(config)
    width, inner = config["hidden_size"], config["intermediate_size"]
    shapes = {"model.embed_tokens.weight": (config["vocab_size"], width), "model.norm.weight": (width,),
              "lm_head.weight": (config["vocab_size"], width)}
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        for name in ("input_layernorm", "post_attention_layernorm", "post_norm1", "post_norm2"):
            shapes[prefix + "." + name + ".weight"] = (width,)
        for name, shape in (("self_attn.q_proj", (query_width, width)), ("self_attn.k_proj", (kv_width, width)),
            ("self_attn.v_proj", (kv_width, width)), ("self_attn.o_proj", (width, query_width)),
            ("mlp.gate_proj", (inner, width)), ("mlp.up_proj", (inner, width)), ("mlp.down_proj", (width, inner))):
            shapes[prefix + "." + name + ".weight"] = shape
    return shapes


def bf16_weights(config):
    """Tensors a bf16 build keeps as BF16: the embedding table and the decoder projections."""
    names = {"model.embed_tokens.weight"}
    for layer in range(config["num_hidden_layers"]):
        names.update(f"model.layers.{layer}.{stem}.weight" for stem in PROJECTIONS)
    return names


def load_weights(root, config, bf16=()):
    """Checkpoint tensors as FP32, except the names in ``bf16``, which are rounded to BF16."""
    shapes, weights = required_shapes(config), {}
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    for name in shapes:
        if name not in index:
            raise ValueError(f"hyperclovax checkpoint index omits {name}")
    for shard in sorted({index[name] for name in shapes}):
        if not isinstance(shard, str) or Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("hyperclovax checkpoint index contains an unsafe shard path")
        with safe_open(str(root / shard), framework="numpy") as source:
            keys = set(source.keys())
            for name, shape in shapes.items():
                if index[name] != shard:
                    continue
                if name not in keys or tuple(source.get_slice(name).get_shape()) != shape:
                    raise ValueError(f"hyperclovax missing or invalid checkpoint tensor: {name}, expected {shape}")
                weights[name] = source.get_tensor(name).astype(BF16 if name in bf16 else np.float32, copy=False)
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, quant_ctx=None):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.quant_ctx = quant_ctx
        self.constants = []

    def constant(self, value, dtype=None):
        if dtype is None:
            dtype = value.dtype if isinstance(value, np.ndarray) else np.float32
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        if value.dtype == BF16:
            weights = trt.Weights(trt.DataType.BF16, value.ctypes.data, value.size)
        else:
            weights = trt.Weights(value)
        return self.n.add_constant(value.shape, weights).get_output(0)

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
        quantized = None if self.quant_ctx is None else self.quant_ctx.matmul(name)
        if quantized is not None:
            # FP8 Q/DQ GEMM on the BF16-rounded activation; TensorRT accumulates in FP32.
            return self.cast(quantized(self.n, self.cast(x, trt.bfloat16)), trt.float32)
        weight = self.w[name + ".weight"]
        if weight.dtype == BF16:
            # BF16 operands and output with FP32 accumulation: the GEMM Transformers runs in BF16.
            x = self.cast(x, trt.bfloat16)
        product = self.n.add_matrix_multiply(x, trt.MatrixOperation.NONE,
            self.constant(weight), trt.MatrixOperation.TRANSPOSE).get_output(0)
        return self.cast(product, trt.float32)

    def norm(self, x, name):
        square = self.binary(x, x, trt.ElementWiseOperation.PROD)
        variance = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[self.c["rms_norm_eps"]]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normal = self.binary(x, root, trt.ElementWiseOperation.DIV)
        return self.binary(normal, self.constant(self.w[name + ".weight"].reshape(1, -1)), trt.ElementWiseOperation.PROD)

    def rotate(self, x, heads, cos, sin):
        dim = self.c["head_dim"]
        x = self.reshape(x, (1, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (1, heads, dim // 2), (1, 1, 1)).get_output(0)
        rotated = self.n.add_concatenation([self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0), first])
        rotated.axis = 2
        out = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                          self.binary(rotated.get_output(0), sin, trt.ElementWiseOperation.PROD))
        return self.reshape(out, (1, heads * dim))

    def build(self):
        heads, kv, dim = self.c["num_attention_heads"], self.c["num_key_value_heads"], self.c["head_dim"]
        groups, kv_width = heads // kv, kv * dim
        ids = self.n.add_input("input_ids", trt.int32, (1,))
        position = self.n.add_input("position", trt.int32, (1,))
        embedding = self.constant(self.w["model.embed_tokens.weight"])
        x = self.cast(self.n.add_gather(embedding, ids, 0).get_output(0), trt.float32)
        x = self.binary(x, self.constant([[self.c["embedding_multiplier"]]]), trt.ElementWiseOperation.PROD)
        theta = (self.c.get("rope_parameters") or {}).get("rope_theta", self.c.get("rope_theta", 10000.0))
        tables = rotary_tables(self.capacity, dim, theta)
        cos, sin = [self.reshape(self.n.add_gather(self.constant(table), position, 0).get_output(0),
                                 (1, 1, dim)) for table in tables]
        indices = self.constant(np.arange(self.capacity), np.int32)
        future = self.binary(indices, position, trt.ElementWiseOperation.GREATER)
        future = self.n.add_cast(future, trt.float32).get_output(0)
        mask = self.reshape(self.binary(future, self.constant([-1e9]), trt.ElementWiseOperation.PROD),
                            (1, 1, 1, self.capacity))
        insert = self.reshape(self.binary(indices, position, trt.ElementWiseOperation.EQUAL), (self.capacity, 1))
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            normalized = self.norm(x, prefix + ".input_layernorm")
            query = self.rotate(self.linear(normalized, prefix + ".self_attn.q_proj"), heads, cos, sin)
            key = self.rotate(self.linear(normalized, prefix + ".self_attn.k_proj"), kv, cos, sin)
            value = self.linear(normalized, prefix + ".self_attn.v_proj")
            caches = []
            for component, current in (("k", key), ("v", value)):
                past = self.n.add_input(f"past_{component}_{layer}", trt.float32, (self.capacity, kv_width))
                present = self.n.add_select(insert, current, past).get_output(0)
                present.name = f"present_{component}_{layer}"
                self.n.mark_output(present)
                transposed = self.reshape(present, (self.capacity, kv, dim), (1, 0, 2))
                caches.append(self.reshape(transposed, (kv, 1, self.capacity, dim)))
            query = self.reshape(query, (1, kv, groups, dim), (1, 2, 0, 3))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE,
                        caches[0], trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[[self.c["attention_multiplier"]]]]]), trt.ElementWiseOperation.PROD)
            scores = self.binary(scores, mask)
            probabilities = self.n.add_softmax(scores)
            probabilities.axes = 1 << 3
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE,
                        caches[1], trt.MatrixOperation.NONE).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose = (2, 0, 1, 3)
            merged.reshape_dims = (1, heads * dim)
            branch = self.norm(self.linear(merged.get_output(0), prefix + ".self_attn.o_proj"), prefix + ".post_norm1")
            x = self.binary(x, self.binary(branch, self.constant([[self.c["residual_multiplier"]]]), trt.ElementWiseOperation.PROD))
            normalized = self.norm(x, prefix + ".post_attention_layernorm")
            gate = self.linear(normalized, prefix + ".mlp.gate_proj")
            sigmoid = self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
            gated = self.binary(gate, sigmoid, trt.ElementWiseOperation.PROD)
            up = self.linear(normalized, prefix + ".mlp.up_proj")
            branch = self.norm(self.linear(self.binary(gated, up, trt.ElementWiseOperation.PROD),
                                            prefix + ".mlp.down_proj"), prefix + ".post_norm2")
            x = self.binary(x, self.binary(branch, self.constant([[self.c["residual_multiplier"]]]), trt.ElementWiseOperation.PROD))
        logits = self.linear(self.norm(x, "model.norm"), "lm_head")
        logits = self.binary(logits, self.constant([[self.c["logits_scaling"]]]), trt.ElementWiseOperation.PROD)
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, verbose=False, quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        quant_ctx.configure(options)
    graph = Graph(network, config, weights, capacity, quant_ctx)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("hyperclovax TensorRT decoder build failed")
    # The serialized plan owns its storage. Release build-time graph buffers
    # before creating the bytes passed to the bundle writer.
    del graph, network, options, builder
    gc.collect()
    return bytes(plan)


def tokenizer_bytes(root):
    from transformers import AutoTokenizer

    # Retain preprocessing configured by the selected upstream constructor,
    # including changes it makes beyond the checkpoint's tokenizer JSON.
    tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=False)
    return tokenizer.backend_tokenizer.to_str().encode("utf-8")


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("hyperclovax does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("hyperclovax does not support max_prefill_tokens")
    if request.task != "text_generation" or request.precision not in ("bf16", "fp32") or request.backend != "trt":
        raise ValueError("hyperclovax requires text_generation, precision=bf16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"hyperclovax does not support {field}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError("hyperclovax supports quantization none or fp8")
    if request.quantization == "fp8" and request.precision != "bf16":
        raise ValueError("hyperclovax fp8 quantization requires precision=bf16")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    _, kv_width = geometry(config)
    capacity = request.max_sequence_length or 256
    if capacity > config["max_position_embeddings"]:
        raise ValueError("hyperclovax sequence capacity exceeds checkpoint positions")
    encoded_tokenizer = tokenizer_bytes(root)
    tokenizer = json.loads(encoded_tokenizer)
    special = {item["content"]: item["id"] for item in tokenizer.get("added_tokens", ()) if item.get("special")}
    generation = json.loads((root / "generation_config.json").read_text())
    stop_ids = [config["eos_token_id"]]
    for marker in (generation.get("stop_strings") or ()):
        if marker not in special:
            raise NotImplementedError("hyperclovax requires single reserved-token stop markers")
        stop_ids.append(special[marker])
    # The checkpoint stores BF16 values in FP32. A bf16 build keeps the embedding and the
    # decoder projections as BF16 and runs the projections as BF16 GEMMs; the LM head, the
    # norms, attention and the KV cache stay FP32.
    weights = load_weights(root, config, bf16_weights(config) if request.precision == "bf16" else ())
    writer.set_header(family="hyperclovax", task=request.task, backend=request.backend)
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        # The projections are quantized from the BF16 weights while the graph is built, with
        # the stored activation scales. FP8 weights are never stored.
        quant_ctx = make_quant_context(weights, config, "fp8")
    # quant_ctx owns the FP8 buffers the network points to: keep it until the build ends.
    plan = compile_engine(config, weights, capacity, request.verbose, quant_ctx)
    del quant_ctx
    writer.add_bytes("decoder.plan", plan)
    writer.add_bytes("tokenizer.json", encoded_tokenizer)
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "num_layers": config["num_hidden_layers"], "kv_width": kv_width, "max_sequence_length": capacity,
        "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"],
        "stop_token_ids": list(dict.fromkeys(stop_ids))})
