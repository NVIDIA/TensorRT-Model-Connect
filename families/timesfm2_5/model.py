# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TimesFM 2.5 median forecasts through a complete TensorRT graph.

The native forecasting Task returns the reference's mean_predictions (the
configured median channel). Continuous quantile corrections leave that channel
unchanged, so its independent quantile head is outside this point-forecast graph.

The projections run in the build precision (fp16 or bf16, or FP32). The input
normalization, the residual stream, the RMS normalization statistics and the
de-normalization of the forecast stay FP32 in every precision. ``--quantization fp8``
routes the transformer projections through FP8 Q/DQ (see quantization.py).
"""

import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import tensorrt as trt

from .quantization import make_quant_context

PRECISIONS = {"fp32": trt.float32, "fp16": trt.float16, "bf16": trt.bfloat16}
# Additive attention mask of the 16-bit engines: finite, so that a fully masked
# (padded) query row stays finite, and far below every reachable score.
_HALF_MASK = -3.0e4


def geometry(config):
    if config.get("model_type") != "timesfm2_5":
        raise ValueError("timesfm2_5 requires model_type=timesfm2_5")
    for key in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                "num_key_value_heads", "head_dim", "patch_length", "horizon_length", "context_length"):
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"timesfm2_5 requires positive integer {key}")
    if config["hidden_size"] != config["num_attention_heads"] * config["head_dim"] or config["head_dim"] % 2:
        raise ValueError("timesfm2_5 requires an even explicit head width matching hidden_size")
    if config["num_key_value_heads"] != config["num_attention_heads"]:
        raise NotImplementedError("timesfm2_5 requires equal query and KV head counts")
    if config.get("activation", "swish") not in ("swish", "silu") or config.get("use_bias", False) or config.get("attention_bias", False):
        raise NotImplementedError("timesfm2_5 requires SiLU and unbiased transformer projections")
    if config.get("quantiles") != [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9] or config.get("decode_index") != 5:
        raise NotImplementedError("timesfm2_5 point forecasts require the checkpoint's median decode channel")
    if config.get("rope_parameters", {}).get("rope_type", "default") != "default":
        raise NotImplementedError("timesfm2_5 requires unscaled rotary positions")
    return config["hidden_size"]


def rotary_tables(patches, dim, theta):
    exponents = (np.arange(0, dim, 2, dtype=np.float32) / dim).astype(np.float64)
    inverse = np.float32(1) / np.power(float(theta), exponents).astype(np.float32)
    angles = np.arange(-patches, patches, dtype=np.float32)[:, None] * inverse[None, :]
    angles = np.concatenate((angles, angles), axis=-1)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def load_weights(root, config):
    width = geometry(config)
    with safe_open(str(root / "model.safetensors"), framework="numpy") as source:
        weights = {key.replace(".mlp.ff0.", ".mlp.fc1.").replace(".mlp.ff1.", ".mlp.fc2."):
                   source.get_tensor(key).astype(np.float32) for key in source.keys()
                   if not key.startswith("output_projection_quantiles.")}
    inner, dim = config["intermediate_size"], config["head_dim"]
    required = {}
    for prefix, source_width, target_width, bias in (
        ("model.input_ff_layer", 2 * config["patch_length"], width, True),
        ("output_projection_point", width, config["horizon_length"] * 10, False),
    ):
        for name, shape in (("input_layer", (width, source_width)), ("output_layer", (target_width, width)),
                            ("residual_layer", (target_width, source_width))):
            required[prefix + "." + name + ".weight"] = shape
            if bias:
                required[prefix + "." + name + ".bias"] = (shape[0],)
    for layer in range(config["num_hidden_layers"]):
        prefix = f"model.layers.{layer}."
        for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            required[prefix + name + ".weight"] = (width,)
        for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
            required[prefix + "self_attn." + projection + ".weight"] = (width, width)
        for name in ("q_norm.weight", "k_norm.weight", "scaling"):
            required[prefix + "self_attn." + name] = (dim,)
        required[prefix + "mlp.fc1.weight"] = (inner, width)
        required[prefix + "mlp.fc2.weight"] = (width, inner)
    for name, shape in required.items():
        if name not in weights or weights[name].shape != shape:
            raise ValueError(f"timesfm2_5 missing or invalid checkpoint tensor: {name}, expected {shape}")
    return weights


class Graph:
    def __init__(self, network, config, weights, capacity, dtype=trt.float32, quant_ctx=None):
        self.n, self.c, self.w, self.capacity, self.dtype = network, config, weights, capacity, dtype
        self.quant = quant_ctx
        self.width = geometry(config)
        self.patch = config["patch_length"]
        self.patches = capacity // self.patch
        self.constants, self.weight_tensors = [], {}

    def constant(self, value, dtype=np.float32):
        value = np.ascontiguousarray(value, dtype=dtype)
        self.constants.append(value)
        return self.n.add_constant(value.shape, trt.Weights(value)).get_output(0)

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.n.add_cast(x, dtype).get_output(0)

    def weight(self, value):
        """A constant in the compute type (bf16 through a cast TensorRT folds at build)."""
        if self.dtype == trt.float16:
            return self.constant(value, np.float16)
        return self.cast(self.constant(value), self.dtype)

    def binary(self, x, y, operation=trt.ElementWiseOperation.SUM):
        return self.n.add_elementwise(x, y, operation).get_output(0)

    def product(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.PROD)

    def subtract(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.SUB)

    def divide(self, x, y):
        return self.binary(x, y, trt.ElementWiseOperation.DIV)

    def reshape(self, x, shape, transpose=None):
        layer = self.n.add_shuffle(x)
        layer.reshape_dims = shape
        if transpose is not None:
            layer.second_transpose = transpose
        return layer.get_output(0)

    def linear(self, x, name):
        if self.quant is not None and self.quant.should_quantize(name):
            return self.quant.matmul(self.n, self.cast(x, self.dtype), name, self.w[name + ".weight"])
        if name not in self.weight_tensors:
            self.weight_tensors[name] = self.weight(self.w[name + ".weight"].T)
        output = self.n.add_matrix_multiply(self.cast(x, self.dtype), trt.MatrixOperation.NONE,
                                            self.weight_tensors[name], trt.MatrixOperation.NONE).get_output(0)
        if name + ".bias" in self.w:
            output = self.binary(output, self.weight(self.w[name + ".bias"].reshape(1, -1)))
        return output

    def silu(self, x):
        return self.product(x, self.n.add_activation(x, trt.ActivationType.SIGMOID).get_output(0))

    def norm(self, x, name, dtype=None):
        """RMS normalization computed in FP32, returned in ``dtype`` (the compute type by default)."""
        x = self.cast(x, trt.float32)
        rank = len(x.shape)
        square = self.product(x, x)
        mean = self.n.add_reduce(square, trt.ReduceOperation.AVG, 1 << (rank - 1), True).get_output(0)
        mean = self.binary(mean, self.constant(np.full((1,) * rank, self.c["rms_norm_eps"])))
        root = self.n.add_unary(mean, trt.UnaryOperation.SQRT).get_output(0)
        inverse = self.n.add_unary(root, trt.UnaryOperation.RECIP).get_output(0)
        weight = self.constant(self.w[name + ".weight"].reshape((1,) * (rank - 1) + (-1,)))
        return self.cast(self.product(weight, self.product(x, inverse)), dtype or self.dtype)

    def residual_block(self, x, name):
        hidden = self.silu(self.linear(x, name + ".input_layer"))
        return self.binary(self.linear(hidden, name + ".output_layer"), self.linear(x, name + ".residual_layer"))

    def sum(self, x):
        return self.n.add_reduce(x, trt.ReduceOperation.SUM, 1, True).get_output(0)

    def positive_root(self, x):
        x = self.binary(x, self.constant([0]), trt.ElementWiseOperation.MAX)
        return self.n.add_unary(x, trt.UnaryOperation.SQRT).get_output(0)

    def safe_count(self, x):
        return self.binary(x, self.constant([1]), trt.ElementWiseOperation.MAX)

    def normalize_patches(self, values, padding):
        count, mean, std = [self.constant([0]) for _ in range(3)]
        rows = []
        for index in range(self.patches):
            start = index * self.patch
            x = self.n.add_slice(values, (start,), (self.patch,), (1,)).get_output(0)
            mask = self.n.add_slice(padding, (start,), (self.patch,), (1,)).get_output(0)
            valid = self.subtract(self.constant(np.ones(self.patch)), mask)
            inc_count = self.sum(valid)
            inc_mean = self.divide(self.sum(self.product(x, valid)), self.safe_count(inc_count))
            centered = self.product(self.subtract(x, inc_mean), valid)
            inc_var = self.divide(self.sum(self.product(centered, centered)), self.safe_count(inc_count))
            inc_std = self.positive_root(inc_var)
            new_count = self.binary(count, inc_count)
            new_mean = self.divide(self.binary(self.product(count, mean), self.product(inc_mean, inc_count)),
                                   self.safe_count(new_count))
            old_delta = self.subtract(mean, new_mean)
            inc_delta = self.subtract(inc_mean, new_mean)
            terms = [self.product(count, self.product(std, std)), self.product(inc_count, self.product(inc_std, inc_std)),
                     self.product(count, self.product(old_delta, old_delta)), self.product(inc_count, self.product(inc_delta, inc_delta))]
            variance = self.divide(self.binary(self.binary(self.binary(terms[0], terms[1]), terms[2]), terms[3]),
                                   self.safe_count(new_count))
            count, mean, std = new_count, new_mean, self.positive_root(variance)
            small = self.binary(std, self.constant([1e-6]), trt.ElementWiseOperation.LESS)
            scale = self.n.add_select(small, self.constant([1]), std).get_output(0)
            normalized = self.product(self.divide(self.subtract(x, mean), scale), valid)
            rows.append(self.reshape(normalized, (1, self.patch)))
        concat = self.n.add_concatenation(rows)
        concat.axis = 0
        return concat.get_output(0), mean, std

    def rotate(self, x, cos, sin):
        heads, dim = self.c["num_attention_heads"], self.c["head_dim"]
        x = self.reshape(x, (self.patches, heads, dim))
        first = self.n.add_slice(x, (0, 0, 0), (self.patches, heads, dim // 2), (1, 1, 1)).get_output(0)
        second = self.n.add_slice(x, (0, 0, dim // 2), (self.patches, heads, dim // 2), (1, 1, 1)).get_output(0)
        negative = self.n.add_unary(second, trt.UnaryOperation.NEG).get_output(0)
        concat = self.n.add_concatenation([negative, first])
        concat.axis = 2
        rotated = self.binary(self.product(x, cos), self.product(concat.get_output(0), sin))
        return self.reshape(rotated, (self.patches, heads, dim), (1, 0, 2))

    def decode(self, normalized, patch_mask, attention_mask, cos, sin):
        concat = self.n.add_concatenation([normalized, patch_mask])
        concat.axis = 1
        x = self.cast(self.residual_block(concat.get_output(0), "model.input_ff_layer"), trt.float32)
        heads, dim = self.c["num_attention_heads"], self.c["head_dim"]
        for layer in range(self.c["num_hidden_layers"]):
            prefix = f"model.layers.{layer}"
            normal = self.norm(x, prefix + ".input_layernorm")
            query, key = [self.rotate(self.linear(normal, prefix + ".self_attn." + projection), cos, sin)
                          for projection in ("q_proj", "k_proj")]
            query = self.norm(query, prefix + ".self_attn.q_norm")
            key = self.norm(key, prefix + ".self_attn.k_norm")
            scale = np.logaddexp(np.float32(0), self.w[prefix + ".self_attn.scaling"])
            scale = scale * np.float32(1.442695041 / np.sqrt(dim))
            query = self.product(query, self.weight(scale.reshape(1, 1, dim)))
            value = self.reshape(self.linear(normal, prefix + ".self_attn.v_proj"), (self.patches, heads, dim), (1, 0, 2))
            scores = self.n.add_matrix_multiply(query, trt.MatrixOperation.NONE, key, trt.MatrixOperation.TRANSPOSE).get_output(0)
            probabilities = self.n.add_softmax(self.binary(scores, attention_mask))
            probabilities.axes = 1 << 2
            context = self.n.add_matrix_multiply(probabilities.get_output(0), trt.MatrixOperation.NONE, value,
                                                 trt.MatrixOperation.NONE).get_output(0)
            merged = self.n.add_shuffle(context)
            merged.first_transpose = (1, 0, 2)
            merged.reshape_dims = (self.patches, self.width)
            attention = self.linear(merged.get_output(0), prefix + ".self_attn.o_proj")
            x = self.binary(self.norm(attention, prefix + ".post_attention_layernorm", trt.float32), x)
            normal = self.norm(x, prefix + ".pre_feedforward_layernorm")
            feed_forward = self.linear(self.silu(self.linear(normal, prefix + ".mlp.fc1")), prefix + ".mlp.fc2")
            x = self.binary(self.norm(feed_forward, prefix + ".post_feedforward_layernorm", trt.float32), x)
        last = self.n.add_slice(x, (self.patches - 1, 0), (1, self.width), (1, 1)).get_output(0)
        output = self.cast(self.residual_block(last, "output_projection_point"), trt.float32)
        output = self.reshape(output, (self.c["horizon_length"], 10))
        median = self.n.add_slice(output, (0, 5), (self.c["horizon_length"], 1), (1, 1)).get_output(0)
        return self.reshape(median, (self.c["horizon_length"],))

    def build(self):
        values = self.n.add_input("past_values", trt.float32, (self.capacity,))
        padding = self.n.add_input("padding", trt.float32, (self.capacity,))
        positive = self.n.add_input("is_positive", trt.float32, (1,))
        global_mean = self.divide(self.sum(values), self.constant([self.capacity]))
        centered = self.subtract(values, global_mean)
        global_std = self.positive_root(self.divide(self.sum(self.product(centered, centered)), self.constant([self.capacity - 1])))
        small = self.binary(global_std, self.constant([1e-6]), trt.ElementWiseOperation.LESS)
        scale = self.n.add_select(small, self.constant([1]), global_std).get_output(0)
        values = self.divide(centered, scale)
        normalized, mean, std = self.normalize_patches(values, padding)
        patch_mask = self.reshape(padding, (self.patches, self.patch))
        last_mask = self.n.add_slice(patch_mask, (0, self.patch - 1), (self.patches, 1), (1, 1)).get_output(0)
        last_mask = self.reshape(last_mask, (self.patches,))
        num_masked = self.n.add_cast(self.sum(last_mask), trt.int32).get_output(0)
        positions = self.subtract(self.constant(np.arange(self.patches) + self.patches, np.int32), num_masked)
        tables = rotary_tables(self.patches, self.c["head_dim"], self.c["rope_parameters"]["rope_theta"])
        cos, sin = [self.cast(self.reshape(self.n.add_gather(self.constant(table), positions, 0).get_output(0),
                                           (self.patches, 1, self.c["head_dim"])), self.dtype) for table in tables]
        future = np.triu(np.ones((self.patches, self.patches), np.float32), 1).reshape(1, self.patches, self.patches)
        invalid = self.binary(self.constant(future), self.reshape(last_mask, (1, 1, self.patches)), trt.ElementWiseOperation.MAX)
        masked = -np.finfo(np.float32).max if self.dtype == trt.float32 else _HALF_MASK
        attention_mask = self.cast(self.product(invalid, self.constant([[[masked]]])), self.dtype)
        forecast = self.binary(self.product(self.decode(normalized, patch_mask, attention_mask, cos, sin), std), mean)
        if self.c.get("force_flip_invariance", True):
            flipped = self.n.add_unary(normalized, trt.UnaryOperation.NEG).get_output(0)
            flipped = self.subtract(self.product(self.decode(flipped, patch_mask, attention_mask, cos, sin), std), mean)
            forecast = self.product(self.subtract(forecast, flipped), self.constant([0.5]))
        forecast = self.binary(self.product(forecast, global_std), global_mean)
        if self.c.get("infer_is_positive", True):
            clamp = self.binary(positive, self.constant([0.5]), trt.ElementWiseOperation.GREATER)
            forecast = self.n.add_select(clamp, self.binary(forecast, self.constant([0]), trt.ElementWiseOperation.MAX), forecast).get_output(0)
        forecast.name = "forecast"
        self.n.mark_output(forecast)


def compile_engine(config, weights, capacity, verbose=False, precision="fp32", quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        options.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    graph = Graph(network, config, weights, capacity, PRECISIONS[precision], quant_ctx)
    graph.build()
    plan = builder.build_serialized_network(network, options)
    if plan is None:
        raise RuntimeError("timesfm2_5 TensorRT forecast build failed")
    return bytes(plan)


def build(request, writer):
    if request.dynamic_kv_cache:
        raise NotImplementedError("timesfm2_5 does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("timesfm2_5 does not support max_prefill_tokens")
    if request.task != "time_series_forecast" or request.precision not in PRECISIONS or request.backend != "trt":
        raise ValueError("timesfm2_5 requires time_series_forecast, precision fp16, bf16 or fp32, backend=trt")
    for field, value, default in (
        ("max_batch_size", request.max_batch_size, 1), ("tensor_parallel_size", request.tensor_parallel_size, 1),
        ("context_parallel_size", request.context_parallel_size, 1),
        ("image_height", request.image_height, None), ("image_width", request.image_width, None),
        ("video_num_frames", request.video_num_frames, None), ("mtp_seq_len", request.mtp_seq_len, None),
        ("fp32_layers", request.fp32_layers, ()),
    ):
        if value != default:
            raise NotImplementedError(f"timesfm2_5 does not support {field}")
    if request.quantization not in (None, "none", "fp8"):
        raise NotImplementedError(f"timesfm2_5 supports quantization fp8 or none; got {request.quantization!r}")
    if request.quantization == "fp8" and request.precision == "fp32":
        raise NotImplementedError("timesfm2_5 fp8 builds need precision fp16 or bf16")
    root = Path(request.model_dir)
    config = json.loads((root / "config.json").read_text())
    geometry(config)
    capacity = request.max_sequence_length or min(512, config["context_length"])
    if capacity < config["patch_length"] or capacity > config["context_length"] or capacity % config["patch_length"]:
        raise ValueError("timesfm2_5 context capacity must contain complete patches within the checkpoint context")
    weights = load_weights(root, config)
    # fp8: the transformer projections are quantized from the original checkpoint while the
    # graph is built, with the stored activation scales. FP8 weights are never stored.
    quant_ctx = make_quant_context(weights, config, "fp8") if request.quantization == "fp8" else None
    writer.set_header(family="timesfm2_5", task=request.task, backend=request.backend)
    writer.add_bytes("forecast.plan", compile_engine(config, weights, capacity, request.verbose, request.precision, quant_ctx))
    writer.add_json("runtime.json", {"schema_version": 1, "context_length": capacity,
        "horizon_length": config["horizon_length"]})
