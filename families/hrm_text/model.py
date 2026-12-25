# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HRM-Text's H/L recurrence, parameterless RMS norms, gated attention, and PrefixLM mask.

The projections, the attention, the gates, the SwiGLU product, the embedding table and the LM head run in the
build precision (fp16 by default, or FP32). The recurrent H/L states, the residual sums, the RMS norms, RoPE and
every engine input and output stay FP32 in every precision.
"""

import json
from pathlib import Path

import ml_dtypes  # noqa: F401 -- registers NumPy BF16 checkpoint storage
import numpy as np
from safetensors import safe_open
import tensorrt as trt

PRECISIONS = {"fp16": (trt.float16, np.float16), "fp32": (trt.float32, np.float32)}

def geometry(config):
    if config.get("model_type") != "hrm_text":
        raise ValueError("hrm_text requires model_type=hrm_text")
    for key in ("hidden_size", "intermediate_size", "num_attention_heads", "head_dim", "num_hidden_layers",
                "H_cycles", "L_cycles", "vocab_size", "max_position_embeddings"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"hrm_text requires positive integer {key}")
    if config["hidden_size"] != config["num_attention_heads"] * config["head_dim"] or config["head_dim"] % 2:
        raise ValueError("hrm_text requires an even head width covering the hidden size")
    if config.get("num_key_value_heads", config["num_attention_heads"]) != config["num_attention_heads"]:
        raise NotImplementedError("hrm_text requires multi-head attention")
    if config.get("hidden_act", "silu") != "silu" or config.get("attention_bias", False) or config.get("mlp_bias", False):
        raise NotImplementedError("hrm_text requires unbiased projections and SiLU")
    if not config.get("prefix_lm", True):
        raise NotImplementedError("hrm_text requires the checkpoint's bidirectional prompt prefix")
    rope = config.get("rope_parameters") or config.get("rope_scaling")
    if rope is not None and rope.get("rope_type", rope.get("type", "default")) != "default":
        raise NotImplementedError("hrm_text requires unscaled rotary positions")
    layers = config.get("num_layers_per_stack")
    if layers is None:
        layers = config["num_hidden_layers"]
    if type(layers) is not int or layers <= 0:
        raise ValueError("hrm_text requires a positive per-stack layer count")
    return layers


def rotary_tables(config, length):
    dim = config["head_dim"]
    theta = (config.get("rope_parameters") or {}).get("rope_theta", config.get("rope_theta", 10000.0))
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    inverse = np.float32(1) / np.power(float(theta), exponents).astype(np.float32)
    angles = np.arange(length, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate([angles, angles], axis=1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def load_weights(root, config):
    layers = geometry(config)
    width, inner = config["hidden_size"], config["intermediate_size"]
    shapes = {"model.embed_tokens.weight": (config["vocab_size"], width), "model.z_L_init": (width,),
              "lm_head.weight": (config["vocab_size"], width)}
    for stack in ("L_module", "H_module"):
        for layer in range(layers):
            prefix = f"model.{stack}.layers.{layer}"
            shapes[prefix + ".attn.gqkv_proj.weight"] = (4 * width, width)
            shapes[prefix + ".attn.o_proj.weight"] = (width, width)
            shapes[prefix + ".mlp.gate_up_proj.weight"] = (2 * inner, width)
            shapes[prefix + ".mlp.down_proj.weight"] = (width, inner)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        keys = set(source.keys())
        weights = {}
        for name, shape in shapes.items():
            if name not in keys or tuple(source.get_slice(name).get_shape()) != shape:
                raise ValueError(f"hrm_text missing or invalid checkpoint tensor: {name}, expected {shape}")
            weights[name] = source.get_tensor(name).astype(np.float32)
    # These contiguous chunks are the published Transformers conversion map.
    for stack in ("L_module", "H_module"):
        for layer in range(layers):
            prefix = f"model.{stack}.layers.{layer}"
            packed = weights.pop(prefix + ".attn.gqkv_proj.weight")
            for component, tensor in zip(("gate_proj", "q_proj", "k_proj", "v_proj"), np.split(packed, 4)):
                weights[prefix + ".self_attn." + component + ".weight"] = tensor
            weights[prefix + ".self_attn.o_proj.weight"] = weights.pop(prefix + ".attn.o_proj.weight")
            packed = weights.pop(prefix + ".mlp.gate_up_proj.weight")
            for component, tensor in zip(("gate_proj", "up_proj"), np.split(packed, 2)):
                weights[prefix + ".mlp." + component + ".weight"] = tensor
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, precision="fp32", quant=None):
        self.n, self.c, self.w, self.capacity = network, config, weights, capacity
        self.dtype, self.np_dtype = PRECISIONS[precision]
        self.quant = quant
        self.layers = geometry(config)
        self.constants, self.weight_tensors = [], {}

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def weight(self, name, transpose=False, dtype=np.float32):
        key = name, transpose, dtype
        if key not in self.weight_tensors:
            self.weight_tensors[key] = self.constant(self.w[name].T if transpose else self.w[name], dtype)
        return self.weight_tensors[key]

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
        """``x @ weight.T`` in the build precision, or FP8 for the projections in ``quant``."""
        if self.quant is not None and name in self.quant.scales:
            return self.quant.linear(self, x, name)
        return self.n.add_matrix_multiply(self.cast(x, self.dtype), trt.MatrixOperation.NONE,
                                          self.weight(name + ".weight", True, self.np_dtype),
                                          trt.MatrixOperation.NONE).get_output(0)

    def norm(self, x):
        x = self.cast(x, trt.float32)
        variance = self.n.add_reduce(self.binary(x, x, trt.ElementWiseOperation.PROD),
                                     trt.ReduceOperation.AVG, 1 << 1, True).get_output(0)
        variance = self.binary(variance, self.constant([[self.c["rms_norm_eps"]]]))
        root = self.n.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        return self.binary(x, inverse, trt.ElementWiseOperation.PROD)

    def rotate(self, x, cos, sin):
        length, heads, dim = self.capacity, self.c["num_attention_heads"], self.c["head_dim"]
        x = self.reshape(self.cast(x, trt.float32), (length, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (length, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (length, heads, dim // 2), (1, 1, 1)).get_output(0)
        rotated = self.n.add_concatenation([self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0), first])
        rotated.axis = 2
        x = self.binary(self.binary(x, cos, trt.ElementWiseOperation.PROD),
                        self.binary(rotated.get_output(0), sin, trt.ElementWiseOperation.PROD))
        return self.cast(self.reshape(x, (length, heads, dim), (1, 0, 2)), self.dtype)

    def stack(self, x, prefix, mask, cos, sin):
        length, width = self.capacity, self.c["hidden_size"]
        heads, dim = self.c["num_attention_heads"], self.c["head_dim"]
        for layer in range(self.layers):
            name = prefix + f".layers.{layer}"
            normal = self.norm(x)
            query, key = [self.rotate(self.linear(normal, name + ".self_attn." + component), cos, sin)
                           for component in ("q_proj", "k_proj")]
            value = self.reshape(self.linear(normal, name + ".self_attn.v_proj"), (length, heads, dim), (1, 0, 2))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key,
                                                trt.MatrixOperation.TRANSPOSE).get_output(0)
            scores = self.binary(scores, self.constant([[[dim ** -0.5]]], self.np_dtype), trt.ElementWiseOperation.PROD)
            probabilities = self.n.add_softmax(self.binary(scores, mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                                 trt.MatrixOperation.NONE).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose, merged.reshape_dims = (1, 0, 2), (length, width)
            gate = self.n.add_activation(self.linear(normal, name + ".self_attn.gate_proj"),
                                         trt.ActivationType.SIGMOID).get_output(0)
            context = self.binary(merged.get_output(0), gate, trt.ElementWiseOperation.PROD)
            x = self.binary(x, self.cast(self.linear(context, name + ".self_attn.o_proj"), trt.float32))
            normal = self.norm(x)
            gate = self.linear(normal, name + ".mlp.gate_proj")
            gate = self.binary(gate, self.n.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0),
                               trt.ElementWiseOperation.PROD)
            up = self.linear(normal, name + ".mlp.up_proj")
            down = self.linear(self.binary(gate, up, trt.ElementWiseOperation.PROD), name + ".mlp.down_proj")
            x = self.binary(x, self.cast(down, trt.float32))
        return self.norm(x)

    def build(self):
        length, width, dim = self.capacity, self.c["hidden_size"], self.c["head_dim"]
        ids = self.n.add_input("input_ids", trt.int32, (length,))
        mask = self.n.add_input("attention_mask", trt.float32, (1, length, length))
        attention_mask = self.cast(mask, self.dtype)
        last = self.n.add_input("last_position", trt.int32, (1,))
        high = self.cast(self.n.add_gather(self.weight("model.embed_tokens.weight", dtype=self.np_dtype), ids, 0)
                         .get_output(0), trt.float32)
        scale = self.c.get("embedding_scale")
        if scale is None:
            scale = 1 / self.c.get("initializer_range", 0.02)
        high = self.binary(high, self.constant([[scale]]), trt.ElementWiseOperation.PROD)
        low = self.reshape(self.weight("model.z_L_init"), (1, width))
        cos, sin = [self.constant(table.reshape(length, 1, dim)) for table in rotary_tables(self.c, length)]
        for _ in range(self.c["H_cycles"]):
            for _ in range(self.c["L_cycles"]):
                low = self.stack(self.binary(low, high), "model.L_module", attention_mask, cos, sin)
            high = self.stack(self.binary(high, low), "model.H_module", attention_mask, cos, sin)
        high.name = "hidden_states"
        self.n.mark_output(high)
        selected = self.n.add_gather(high, last, 0).get_output(0)
        logits = self.cast(self.linear(selected, "lm_head"), trt.float32)
        logits.name = "logits"
        self.n.mark_output(logits)


def compile_engine(config, weights, capacity, verbose=False, precision="fp32", quant=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, capacity, precision, quant)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("hrm_text TensorRT recurrent model build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("hrm_text does not support dynamic_kv_cache")
    if request.task != "text_generation" or request.precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("hrm_text requires text_generation, precision fp16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"hrm_text does not support {field}")
    quantization = request.quantization or "none"
    if quantization not in ("none", "fp8"):
        raise NotImplementedError("hrm_text supports quantization none or fp8")
    if quantization == "fp8" and request.precision != "fp16":
        raise ValueError("hrm_text builds FP8 with precision fp16")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    layers = geometry(config)
    if quantization != "none" and "quantization_config" in config:
        raise ValueError("hrm_text FP8 quantizes the original checkpoint; this checkpoint is already quantized")
    capacity = 128 if request.max_sequence_length is None else request.max_sequence_length
    if not 2 <= capacity <= config["max_position_embeddings"]:
        raise ValueError("hrm_text sequence capacity must allow a prompt token and a continuation")
    weights = load_weights(root, config)
    quant = None
    if quantization == "fp8":
        from .quantization import QuantContext, load_scales
        quant = QuantContext(load_scales(config, layers, weights))
    writer.set_header(family="hrm_text", task=request.task, backend=request.backend)
    writer.add_bytes("model.plan", compile_engine(config, weights, capacity, request.verbose, request.precision, quant))
    writer.add_bytes("tokenizer.json", (root / "tokenizer.json").read_bytes())
    writer.add_json("runtime.json", {"schema_version": 1, "vocab_size": config["vocab_size"],
        "max_sequence_length": capacity, "prefix_lm": True, "pad_token_id": config["pad_token_id"],
        "bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"]})
