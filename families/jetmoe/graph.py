# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed JetMoE MoE decoder with in-place KV storage."""

import math

import numpy as np
import tensorrt as trt

from .config import BFLOAT16_MAX, PREFILL_CHUNK, Config


_MASKED_SCORE = float("-inf")


class _Network:
    def __init__(self, network: trt.INetworkDefinition):
        self.network = network
        self.dtype = trt.bfloat16
        self.arrays: list[np.ndarray] = []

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

    def scalar(self, value: float, rank: int):
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType):
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation):
        return self.network.add_elementwise(a, b, op).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor):
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def add(self, a: trt.ITensor, b: trt.ITensor):
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor):
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]):
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray | None = None,
        *,
        kernel: trt.ITensor | None = None,
        exact: bool = False,
    ):
        """``tensor @ weight.T`` as FP32.

        A BF16 GEMM (FP32 accumulation, one BF16 rounding of the result), or with ``exact`` an
        FP32 GEMM, used for the routers and the language head.
        """
        if kernel is None:
            kernel = self.constant(weight)
        dtype = trt.float32 if exact else trt.bfloat16
        product = self.network.add_matrix_multiply(
            self.cast(tensor, dtype),
            trt.MatrixOperation.NONE,
            self.cast(kernel, dtype),
            trt.MatrixOperation.TRANSPOSE,
        ).get_output(0)
        return self.cast(product, trt.float32)

    def rms_norm(self, tensor: trt.ITensor, weight: np.ndarray, epsilon: float):
        # Scaling before squaring keeps even the largest finite BF16 inputs in range.
        x = self.cast(tensor, trt.float32)
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        largest = self.network.add_reduce(absolute, trt.ReduceOperation.MAX, 2, True).get_output(0)
        root_eps = self.scalar(math.sqrt(epsilon), 2)
        scale = self.binary(largest, root_eps, trt.ElementWiseOperation.MAX)
        scaled = self.binary(x, scale, trt.ElementWiseOperation.DIV)
        scaled_eps = self.binary(root_eps, scale, trt.ElementWiseOperation.DIV)
        mean_square = self.network.add_reduce(
            self.mul(scaled, scaled), trt.ReduceOperation.AVG, 2, True
        ).get_output(0)
        variance = self.add(mean_square, self.mul(scaled_eps, scaled_eps))
        root = self.network.add_unary(variance, trt.UnaryOperation.SQRT).get_output(0)
        normalized = self.binary(scaled, root, trt.ElementWiseOperation.DIV)
        gamma = self.cast(self.constant(weight.reshape(1, -1)), trt.float32)
        return self.mul(normalized, gamma)

    def swiglu(self, gate: trt.ITensor, up: trt.ITensor):
        sigmoid = self.network.add_activation(gate, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(self.mul(gate, sigmoid), up)

    def cache_value(self, tensor: trt.ITensor):
        rank = len(tensor.shape)
        bounded = self.binary(tensor, self.scalar(BFLOAT16_MAX, rank), trt.ElementWiseOperation.MIN)
        bounded = self.binary(
            bounded, self.scalar(-BFLOAT16_MAX, rank), trt.ElementWiseOperation.MAX
        )
        return self.cast(bounded, self.dtype)


def _slice_cols(net: _Network, tensor: trt.ITensor, start_col: int, width: int) -> trt.ITensor:
    """Slice ``[Sq, total]`` to ``[Sq, width]`` starting at ``start_col``."""
    shape = net.network.add_shape(tensor).get_output(0)
    rows = net.network.add_slice(shape, start=(0,), shape=(1,), stride=(1,)).get_output(0)
    cols = net.constant(np.array([width], dtype=np.int64))
    size = net.network.add_concatenation([rows, cols])
    size.axis = 0
    layer = net.network.add_slice(tensor, start=(0, start_col), shape=(1, width), stride=(1, 1))
    layer.set_input(2, size.get_output(0))
    return layer.get_output(0)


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
    cfg: Config,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
) -> trt.ITensor:
    """Slot-major attention of ``[1, H, Sq, D]`` queries over ``[1, Hkv, R, D]`` cache rows."""
    kv_heads, head_dim = cfg.kv_n_heads, cfg.head_dim
    groups = cfg.moe_top_k
    mask, active_rows = masks
    zero = net.scalar(0.0, 5)
    keys = net.network.add_select(
        active_rows, net.reshape(net.cast(keys, trt.float32), (1, 1, kv_heads, -1, head_dim)), zero
    ).get_output(0)
    values = net.network.add_select(
        active_rows,
        net.reshape(net.cast(values, trt.float32), (1, 1, kv_heads, -1, head_dim)),
        zero,
    ).get_output(0)
    grouped = net.reshape(query, (1, groups, kv_heads, -1, head_dim))
    divisor = math.sqrt(head_dim)
    scale = net.scalar(1.0 / divisor, 5)
    scaled_query = net.mul(net.cast(grouped, trt.float32), scale)
    # Clamp barrier prevents GEMM fusion from hoisting scaling past the dot product.
    limit = float(np.finfo(np.float32).max) / divisor
    scaled_query = net.binary(scaled_query, net.scalar(limit, 5), trt.ElementWiseOperation.MIN)
    scaled_query = net.binary(scaled_query, net.scalar(-limit, 5), trt.ElementWiseOperation.MAX)
    scores = net.network.add_matrix_multiply(
        scaled_query,
        trt.MatrixOperation.NONE,
        net.cast(keys, trt.float32),
        trt.MatrixOperation.TRANSPOSE,
    ).get_output(0)
    # An overflowing FP32 dot product must not feed infinities to softmax.
    score_limit = float(np.finfo(np.float32).max)
    scores = net.binary(scores, net.scalar(score_limit, 5), trt.ElementWiseOperation.MIN)
    scores = net.binary(scores, net.scalar(-score_limit, 5), trt.ElementWiseOperation.MAX)
    scores = net.network.add_select(mask, scores, net.scalar(_MASKED_SCORE, 5)).get_output(0)
    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 4
    probabilities = softmax.get_output(0)
    context = net.network.add_matrix_multiply(
        probabilities,
        trt.MatrixOperation.NONE,
        net.cast(values, trt.float32),
        trt.MatrixOperation.NONE,
    ).get_output(0)
    return net.reshape(context, (1, cfg.n_heads, -1, head_dim))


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


def _route(net: _Network, hidden: trt.ITensor, weight: np.ndarray, top_k: int):
    logits = net.linear(hidden, weight, exact=True)
    top = net.network.add_topk(logits, trt.TopKOperation.MAX, top_k, 1 << 1)
    softmax = net.network.add_softmax(top.get_output(0))
    softmax.axes = 1 << 1
    return top.get_output(1), softmax.get_output(0)


def _stack_experts(net: _Network, outputs: list, width: int):
    layer = net.network.add_concatenation([net.reshape(out, (-1, 1, width)) for out in outputs])
    layer.axis = 1
    return layer.get_output(0)


def _gather_experts(net: _Network, stacked: trt.ITensor, indices: trt.ITensor):
    gather = net.network.add_gather(stacked, indices, 1)
    gather.num_elementwise_dims = 1
    return gather.get_output(0)


def _weight_and_sum(net: _Network, outputs: trt.ITensor, probabilities: trt.ITensor, top_k: int):
    weights = net.reshape(probabilities, (-1, top_k, 1))
    zero = net.scalar(0.0, 3)
    active = net.binary(weights, zero, trt.ElementWiseOperation.GREATER)
    selected = net.network.add_select(active, outputs, zero).get_output(0)
    return net.network.add_reduce(
        net.mul(selected, weights), trt.ReduceOperation.SUM, 1 << 1, False
    ).get_output(0)


def _moe_ffn(net: _Network, cfg: Config, hidden: trt.ITensor, weights: dict, name: str, quant):
    indices, probabilities = _route(net, hidden, weights["mlp.router.layer.weight"], cfg.moe_top_k)
    quantized = None
    if quant is not None and quant.should_quantize(name):
        # One FP8 input for all experts of the layer: they read the same hidden state.
        quantized = quant.quantize_input(net.network, net.cast(hidden, trt.bfloat16), name)
    outputs = []
    for up, down in zip(
        weights["mlp.input_linear.weight"], weights["mlp.output_linear.weight"], strict=True
    ):
        if quantized is None:
            projected = net.linear(hidden, up)
        else:
            projected = net.cast(quant.matmul(net.network, quantized, up), trt.float32)
        gate = _slice_cols(net, projected, 0, cfg.ffn_hidden_size)
        value = _slice_cols(net, projected, cfg.ffn_hidden_size, cfg.ffn_hidden_size)
        outputs.append(net.linear(net.swiglu(gate, value), down))
    selected = _gather_experts(net, _stack_experts(net, outputs, cfg.d_model), indices)
    mixed = _weight_and_sum(net, selected, probabilities, cfg.moe_top_k)
    bias = net.cast(net.constant(weights["mlp.bias"].reshape(1, -1)), trt.float32)
    return net.add(mixed, bias)


def _attention_output(net: _Network, cfg: Config, context: trt.ITensor, indices, probabilities, w):
    # Compute the selected output projection for each routed slot. Share each expert's
    # constant across the slots so the engine holds only one copy of its weights.
    kernels = [net.constant(expert) for expert in w["self_attention.experts.output_linear.weight"]]
    rows = _heads_to_rows(net, context, cfg.moe_top_k * cfg.kv_width)
    slots = []
    for slot in range(cfg.moe_top_k):
        slot_context = _slice_cols(net, rows, slot * cfg.kv_width, cfg.kv_width)
        outputs = [net.linear(slot_context, kernel=kernel) for kernel in kernels]
        slot_index = _slice_cols(net, indices, slot, 1)
        slots.append(_gather_experts(net, _stack_experts(net, outputs, cfg.d_model), slot_index))
    layer = net.network.add_concatenation(slots)
    layer.axis = 1
    mixed = _weight_and_sum(net, layer.get_output(0), probabilities, cfg.moe_top_k)
    bias = net.cast(net.constant(w["self_attention.experts.bias"].reshape(1, -1)), trt.float32)
    return net.add(mixed, bias)


def _decoder_layer(
    net: _Network, cfg: Config, w: dict, hidden: trt.ITensor, caches, io: dict, prefix, quant
):
    normed = net.rms_norm(hidden, w["input_layernorm.weight"], cfg.rms_norm_eps)
    indices, probabilities = _route(
        net, normed, w["self_attention.experts.router.layer.weight"], cfg.moe_top_k
    )
    queries = [
        net.linear(normed, expert) for expert in w["self_attention.experts.input_linear.weight"]
    ]
    query = _gather_experts(net, _stack_experts(net, queries, cfg.kv_width), indices)
    query = _rows_to_heads(
        net, net.reshape(query, (-1, cfg.moe_top_k * cfg.kv_width)), cfg.n_heads, cfg.head_dim
    )

    kv = net.linear(normed, w["self_attention.kv_proj.weight"])
    key = _rows_to_heads(net, _slice_cols(net, kv, 0, cfg.kv_width), cfg.kv_n_heads, cfg.head_dim)
    value = _rows_to_heads(
        net, _slice_cols(net, kv, cfg.kv_width, cfg.kv_width), cfg.kv_n_heads, cfg.head_dim
    )
    query = _rope(net, query, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)
    key = _rope(net, key, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)

    updates = []
    for cache, rows in zip(caches, (key, value), strict=True):
        update = net.network.add_kv_cache_update(
            cache, net.cache_value(rows), io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not add the JetMoE KV-cache update")
        updates.append(update.get_output(0))
    keys, values = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, cfg, query, keys, values, io["masks"])
    hidden = net.add(hidden, _attention_output(net, cfg, context, indices, probabilities, w))
    normed = net.rms_norm(hidden, w["post_attention_layernorm.weight"], cfg.rms_norm_eps)
    moe = _moe_ffn(net, cfg, normed, w, prefix + "mlp.input_linear", quant)
    return net.add(hidden, moe), updates


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rope_tables(cfg: Config):
    exponents = np.arange(0, cfg.head_dim, 2, dtype=np.float32) / cfg.head_dim
    inverse = np.reciprocal(cfg.rope_theta**exponents)
    angles = np.arange(cfg.capacity, dtype=np.float32)[:, None] * inverse[None, :]
    return np.cos(angles), np.sin(angles)


def build_engine(cfg: Config, weights: dict, verbose: bool, quant_ctx=None):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant_ctx is not None:
        # Per-layer names in the plan, to check which GEMMs run in FP8.
        settings.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    net = _Network(network)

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
                raise RuntimeError(f"Invalid JetMoE profile for {name}")
        profile.extra_memory_target = 0.0
        if settings.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not register the JetMoE engine profile")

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
    hidden = net.cast(network.add_gather(embedding, token, 0).get_output(0), trt.float32)
    cache_shape = (1, cfg.kv_n_heads, cfg.capacity, cfg.head_dim)
    for layer in range(cfg.n_layers):
        caches = tuple(
            network.add_input(f"cache_{kind}_{layer}", net.dtype, cache_shape)
            for kind in ("k", "v")
        )
        prefix = f"model.layers.{layer}."
        layer_weights = {
            key[len(prefix) :]: value for key, value in weights.items() if key.startswith(prefix)
        }
        hidden, presents = _decoder_layer(
            net, cfg, layer_weights, hidden, caches, io, prefix, quant_ctx
        )
        for kind, present in zip(("k", "v"), presents, strict=True):
            present.name = f"present_{kind}_{layer}"
            network.mark_output(present)

    hidden = net.rms_norm(
        _last_row(net, hidden, cfg.d_model), weights["model.norm.weight"], cfg.rms_norm_eps
    )
    logits = net.linear(hidden, kernel=embedding, exact=True)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("JetMoE TensorRT engine build failed")
    return plan
