# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Jais 2 decoder with compact, in-place BF16 KV storage."""

import math

import numpy as np
import tensorrt as trt

from .config import PREFILL_CHUNK, Config
from .rope import rope_tables


_MASKED_SCORE = float("-inf")


class _Network:
    dtype = trt.bfloat16

    def __init__(self, network, quant_ctx=None):
        self.network = network
        self.quant = quant_ctx
        self.arrays = []

    def constant(self, values):
        array = np.asarray(values)
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        self.arrays.append(array)
        weights = (
            trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
            if array.dtype == np.uint16
            else trt.Weights(array)
        )
        return self.network.add_constant(array.shape, weights).get_output(0)

    def scalar(self, value, rank):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, tensor, dtype):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def binary(self, a, b, op):
        return self.network.add_elementwise(a, b, op).get_output(0)

    def mul(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def add(self, a, b):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def reshape(self, tensor, dims):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(self, tensor, weight, bias=None, *, output_dtype=None, name=""):
        """One BF16 GEMM on the checkpoint's BF16 weight; the kernel accumulates in FP32.

        The product is rounded to BF16 once, then the bias is added in FP32. With a
        quantization context, the projection ``name`` is an FP8 GEMM instead.
        """
        tensor = self.cast(tensor, trt.bfloat16)
        if self.quant is not None and self.quant.should_quantize(name):
            result = self.quant.matmul(self.network, tensor, name, weight)
        else:
            result = self.network.add_matrix_multiply(
                tensor,
                trt.MatrixOperation.NONE,
                self.constant(weight),
                trt.MatrixOperation.TRANSPOSE,
            ).get_output(0)
        return self._finish(result, bias, output_dtype)

    def _finish(self, result, bias, output_dtype):
        result = self.cast(result, trt.float32)
        if bias is not None:
            result = self.add(result, self.cast(self.constant(bias.reshape(1, -1)), trt.float32))
        return self.cast(result, self.dtype if output_dtype is None else output_dtype)

    def layer_norm(self, tensor, weight, bias, epsilon):
        x = self.cast(tensor, trt.float32)
        # Scaling before the square keeps even finite extreme BF16 inputs representable.
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        largest = self.network.add_reduce(absolute, trt.ReduceOperation.MAX, 2, True).get_output(0)
        scale = self.binary(largest, self.scalar(1.0, 2), trt.ElementWiseOperation.MAX)
        normed = self.binary(x, scale, trt.ElementWiseOperation.DIV)
        mean = self.network.add_reduce(normed, trt.ReduceOperation.AVG, 2, True).get_output(0)
        centered = self.binary(normed, mean, trt.ElementWiseOperation.SUB)
        variance = self.network.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, 2, True
        ).get_output(0)
        scaled_epsilon = self.binary(
            self.binary(self.scalar(epsilon, 2), scale, trt.ElementWiseOperation.DIV),
            scale,
            trt.ElementWiseOperation.DIV,
        )
        # A constant row can have zero scaled variance and underflowed epsilon.
        # Preserve its zero centered values instead of dividing them by zero.
        safe_variance = self.binary(
            self.add(variance, scaled_epsilon),
            self.scalar(np.finfo(np.float32).tiny, 2),
            trt.ElementWiseOperation.MAX,
        )
        root = self.network.add_unary(safe_variance, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(centered, root, trt.ElementWiseOperation.DIV)
        multiplier = self.cast(self.constant(weight.reshape(1, -1)), trt.float32)
        offset = self.cast(self.constant(bias.reshape(1, -1)), trt.float32)
        affine = self.add(self.mul(normalized, multiplier), offset)
        row_min = self.network.add_reduce(x, trt.ReduceOperation.MIN, 2, True).get_output(0)
        row_max = self.network.add_reduce(x, trt.ReduceOperation.MAX, 2, True).get_output(0)
        uniform = self.binary(row_min, row_max, trt.ElementWiseOperation.EQUAL)
        # Uniform rows have zero centered values exactly. A tiny centering error
        # from fused scaling would otherwise dominate an underflowed epsilon.
        return self.cast(self.network.add_select(uniform, offset, affine).get_output(0), self.dtype)

    def square_relu(self, tensor):
        positive = self.network.add_activation(
            self.cast(tensor, trt.float32), trt.ActivationType.RELU
        ).get_output(0)
        # Round at the activation boundary before accumulating the down projection.
        return self.cast(self.mul(positive, positive), self.dtype)

    def logits(self, tensor, weight):
        """The language head stays an FP32 GEMM; its result is rounded to BF16 once, like the
        checkpoint's BF16 logits, before widening for the host sampler."""
        result = self.network.add_matrix_multiply(
            self.cast(tensor, trt.float32),
            trt.MatrixOperation.NONE,
            self.cast(self.constant(weight), trt.float32),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return self.cast(self._finish(result, None, None), trt.float32)


def _rows_to_heads(net: _Network, tensor: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    """``[Sq, heads * D]`` -> ``[1, heads, Sq, D]``."""
    layer = net.network.add_shuffle(tensor)
    layer.reshape_dims = (1, -1, heads, head_dim)
    layer.second_transpose = (0, 2, 1, 3)
    return layer.get_output(0)


def _heads_to_rows(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    """``[1, heads, Sq, D]`` -> ``[Sq, heads * D]``."""
    layer = net.network.add_shuffle(tensor)
    layer.first_transpose = (0, 2, 1, 3)
    layer.reshape_dims = (-1, width)
    return layer.get_output(0)


def _active_rows(net: _Network, cache: trt.ITensor, key_positions: trt.ITensor) -> trt.ITensor:
    """The first ``len(key_positions)`` rows of a ``[1, Hkv, C, D]`` cache."""
    shape = net.network.add_shape(cache).get_output(0)
    leading = net.network.add_slice(shape, start=(0,), shape=(2,), stride=(1,)).get_output(0)
    trailing = net.network.add_slice(shape, start=(3,), shape=(1,), stride=(1,)).get_output(0)
    rows = net.network.add_shape(key_positions).get_output(0)
    size = net.network.add_concatenation([leading, rows, trailing])
    size.axis = 0
    layer = net.network.add_slice(
        cache, start=(0, 0, 0, 0), shape=(1, 1, 1, 1), stride=(1, 1, 1, 1)
    )
    layer.set_input(2, size.get_output(0))
    return layer.get_output(0)


def _attention_masks(
    net: _Network,
    token_id: trt.ITensor,
    cache_write_indices: trt.ITensor,
    key_value_lengths: trt.ITensor,
    key_positions: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    """BOOL causal mask ``[1, 1, 1, Sq, R]`` and active-row mask ``[1, 1, 1, R, 1]``."""
    network = net.network
    query_count = network.add_shape(token_id).get_output(0)
    query_iota = network.add_fill((1,), trt.FillOperation.LINSPACE, trt.int32)
    query_iota.set_input(0, query_count)
    query_iota.set_input(1, net.constant(np.array(0, dtype=np.int32)))
    query_iota.set_input(2, net.constant(np.array([1], dtype=np.int32)))
    # Query i sits at cache row write_index + i and may read rows <= that row.
    limits = net.add(
        net.add(query_iota.get_output(0), cache_write_indices),
        net.constant(np.array([1], dtype=np.int32)),
    )
    limits = net.reshape(limits, (1, 1, 1, -1, 1))
    keys = net.reshape(key_positions, (1, 1, 1, 1, -1))
    causal = net.binary(keys, limits, trt.ElementWiseOperation.LESS)
    active = net.binary(
        keys, net.reshape(key_value_lengths, (1, 1, 1, 1, 1)), trt.ElementWiseOperation.LESS
    )
    mask = net.binary(causal, active, trt.ElementWiseOperation.AND)
    rows = net.binary(
        net.reshape(key_positions, (1, 1, 1, -1, 1)),
        net.reshape(key_value_lengths, (1, 1, 1, 1, 1)),
        trt.ElementWiseOperation.LESS,
    )
    return mask, rows


def _attention(
    net: _Network,
    config: Config,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
) -> trt.ITensor:
    """Grouped-query attention of ``[1, H, Sq, D]`` queries over ``[1, Hkv, R, D]`` cache rows."""
    kv_heads, head_dim = config.kv_heads, config.head_dim
    groups = config.heads // kv_heads
    mask, active_rows = masks
    zero = net.cast(net.scalar(0.0, 5), net.dtype)
    # Rows past the valid length may hold stale or never-written data; zero them so
    # that masked rows cannot carry NaN into the probability-weighted sum.
    keys = net.network.add_select(
        active_rows, net.reshape(keys, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    values = net.network.add_select(
        active_rows, net.reshape(values, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    grouped = net.reshape(query, (1, kv_heads, groups, -1, head_dim))
    # Bound the operands by power-of-two factors so scaling keeps BF16
    # precision and even the largest FP32 dot-product partial sum fits.
    cap = math.sqrt(float(np.finfo(np.float32).max) / (4 * head_dim))

    def bounded(tensor):
        tensor = net.cast(tensor, trt.float32)
        magnitude = net.network.add_unary(tensor, trt.UnaryOperation.ABS).get_output(0)
        largest = net.network.add_reduce(
            magnitude, trt.ReduceOperation.MAX, 1 << 4, True
        ).get_output(0)
        ratio = net.mul(largest, net.scalar(1.0 / cap, 5))
        ratio = net.binary(ratio, net.scalar(1.0, 5), trt.ElementWiseOperation.MAX)
        logarithm = net.network.add_unary(ratio, trt.UnaryOperation.LOG).get_output(0)
        exponent = net.network.add_unary(
            net.mul(logarithm, net.scalar(1.0 / math.log(2), 5)), trt.UnaryOperation.CEIL
        ).get_output(0)
        factor = net.binary(net.scalar(2.0, 5), exponent, trt.ElementWiseOperation.POW)
        return net.binary(tensor, factor, trt.ElementWiseOperation.DIV), factor

    safe_query, query_factor = bounded(grouped)
    safe_keys, key_factor = bounded(keys)
    scores = net.network.add_matrix_multiply(
        net.mul(safe_query, net.scalar(1.0 / math.sqrt(head_dim), 5)),
        trt.MatrixOperation.NONE,
        safe_keys,
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)

    # Compare scores with a common scale that depends only on keys visible
    # to this query, including during chunked prefill.
    key_factor = net.reshape(key_factor, (1, kv_heads, 1, 1, -1))
    visible_factor = net.network.add_select(mask, key_factor, net.scalar(1.0, 5)).get_output(0)
    row_factor = net.network.add_reduce(
        visible_factor, trt.ReduceOperation.MAX, 1 << 4, True
    ).get_output(0)
    ratio = net.binary(visible_factor, row_factor, trt.ElementWiseOperation.DIV)
    scores = net.mul(scores, ratio)

    masked = net.scalar(_MASKED_SCORE, 5)
    scores = net.network.add_select(mask, scores, masked).get_output(0)
    peak = net.network.add_reduce(scores, trt.ReduceOperation.MAX, 1 << 4, True).get_output(0)
    scores = net.binary(scores, peak, trt.ElementWiseOperation.SUB)
    # Restore magnitude after centering. The maximum stays zero. Clamp tails
    # after each multiplication so two factors are never multiplied together
    # and scores whose FP32 exponential is zero cannot overflow downstream.
    floor = net.scalar(-128.0, 5)
    for factor in (query_factor, row_factor):
        scores = net.binary(net.mul(scores, factor), floor, trt.ElementWiseOperation.MAX)
    scores = net.network.add_select(mask, scores, masked).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 4
    probabilities = softmax.get_output(0)
    context = net.network.add_matrix_multiply(
        probabilities,
        trt.MatrixOperation.NONE,
        net.cast(values, trt.float32),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    return net.reshape(net.cast(context, net.dtype), (1, config.heads, -1, head_dim))


def _rope(
    net: _Network,
    tensor: trt.ITensor,
    cos: trt.ITensor,
    sin: trt.ITensor,
    positions: trt.ITensor,
    head_dim: int,
) -> trt.ITensor:
    layer = net.network.add_rotary_embedding(tensor, cos, sin, False, head_dim)
    layer.set_input(3, positions)
    return layer.get_output(0)


def _decoder_layer(net, cfg, w, hidden, caches, io, prefix=""):
    normed = net.layer_norm(
        hidden, w["input_layernorm.weight"], w["input_layernorm.bias"], cfg.epsilon
    )

    def project(name, heads, rotary):
        stem = "self_attn." + name
        rows = net.linear(normed, w[stem + ".weight"], w[stem + ".bias"], name=prefix + stem)
        rows = _rows_to_heads(net, rows, heads, cfg.head_dim)
        if rotary:
            rows = _rope(
                net, rows, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim
            )
        return rows

    query = project("q_proj", cfg.heads, True)
    key = project("k_proj", cfg.kv_heads, True)
    value = project("v_proj", cfg.kv_heads, False)

    updates = []
    for cache, rows in zip(caches, (key, value), strict=True):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not add the Jais 2 KV-cache update")
        updates.append(update.get_output(0))
    keys, values = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, cfg, query, keys, values, io["masks"])
    attended = _heads_to_rows(net, context, cfg.query_width)
    output = net.linear(
        attended,
        w["self_attn.o_proj.weight"],
        w["self_attn.o_proj.bias"],
        name=prefix + "self_attn.o_proj",
    )
    hidden = net.add(hidden, output)
    normed = net.layer_norm(
        hidden,
        w["post_attention_layernorm.weight"],
        w["post_attention_layernorm.bias"],
        cfg.epsilon,
    )
    up = net.linear(
        normed, w["mlp.up_proj.weight"], w["mlp.up_proj.bias"], name=prefix + "mlp.up_proj"
    )
    down = net.linear(
        net.square_relu(up),
        w["mlp.down_proj.weight"],
        w["mlp.down_proj.bias"],
        name=prefix + "mlp.down_proj",
    )
    hidden = net.add(hidden, down)
    return hidden, updates


def _last_row(net, tensor, width):
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rope_tables(cfg):
    import torch

    return tuple(
        torch.from_numpy(table).to(torch.bfloat16).view(torch.uint16).numpy()
        for table in rope_tables(cfg)
    )


def build_engine(cfg: Config, weights: dict, verbose: bool, quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Keep layer names so the plan inspector shows which kernels run.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    net = _Network(network, quant_ctx)

    token = network.add_input("token_id", trt.int32, (-1,))
    position = network.add_input("position_id", trt.int32, (-1,))
    write_index = network.add_input("cache_write_indices", trt.int32, (1,))
    valid_length = network.add_input("key_value_lengths", trt.int32, (1,))
    key_positions = network.add_input("key_positions", trt.int32, (-1,))
    chunk = min(PREFILL_CHUNK, cfg.capacity)
    for maximum in (chunk, 1):
        profile = builder.create_optimization_profile()
        bounds = {
            "token_id": [(1,), (maximum,), (maximum,)],
            "position_id": [(1,), (maximum,), (maximum,)],
            "key_positions": [(1,), (min(256, cfg.capacity),), (cfg.capacity,)],
        }
        for name, shapes in bounds.items():
            profile.set_shape(name, *shapes)
            if [tuple(shape) for shape in profile.get_shape(name)] != shapes:
                raise RuntimeError(f"Invalid Jais 2 profile for {name}")
        profile.extra_memory_target = 0.0
        if settings.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not register the Jais 2 engine profile")

    cos, sin = _rope_tables(cfg)
    io = {
        "cache_write_indices": write_index,
        "key_positions": key_positions,
        "rope_cos": net.constant(cos),
        "rope_sin": net.constant(sin),
        "rope_positions": net.reshape(position, (1, -1)),
        "masks": _attention_masks(net, token, write_index, valid_length, key_positions),
    }
    embedding = net.constant(weights["model.embed_tokens.weight"])
    hidden = network.add_gather(embedding, token, 0).get_output(0)
    cache_shape = (1, cfg.kv_heads, cfg.capacity, cfg.head_dim)
    for layer in range(cfg.layers):
        caches = tuple(
            network.add_input(f"cache_{kind}_{layer}", net.dtype, cache_shape)
            for kind in ("k", "v")
        )
        prefix = f"model.layers.{layer}."
        layer_weights = {
            key[len(prefix) :]: value for key, value in weights.items() if key.startswith(prefix)
        }
        hidden, presents = _decoder_layer(net, cfg, layer_weights, hidden, caches, io, prefix)
        for kind, present in zip(("k", "v"), presents, strict=True):
            present.name = f"present_{kind}_{layer}"
            network.mark_output(present)

    hidden = net.layer_norm(
        _last_row(net, hidden, cfg.width),
        weights["model.norm.weight"],
        weights["model.norm.bias"],
        cfg.epsilon,
    )
    logits = net.logits(hidden, weights["lm_head.weight"])
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("Jais 2 TensorRT engine build failed")
    return plan
