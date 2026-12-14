# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed DBRX MoE decoder with in-place KV storage."""

import math

import numpy as np
import tensorrt as trt

from .config import BFLOAT16_MAX, LAYERNORM_EPS, PREFILL_CHUNK, Config


_MASKED_SCORE = float("-inf")


class _Network:
    def __init__(self, network: trt.INetworkDefinition, precision: str):
        self.network = network
        self.precision = precision
        self.dtype = trt.bfloat16 if precision == "bf16" else trt.float32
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
        weight: np.ndarray,
        *,
        transpose_rhs: bool = True,
        output_dtype: trt.DataType | None = None,
    ):
        lhs = self.cast(tensor, trt.float32)
        rhs = self.cast(self.constant(weight), trt.float32)
        rhs_op = trt.MatrixOperation.TRANSPOSE if transpose_rhs else trt.MatrixOperation.NONE
        result = self.network.add_matrix_multiply(
            lhs, trt.MatrixOperation.NONE, rhs, rhs_op
        ).get_output(0)
        return self.cast(result, self.dtype if output_dtype is None else output_dtype)

    def layer_norm(self, tensor: trt.ITensor, weight: np.ndarray, epsilon: float = LAYERNORM_EPS):
        """Bias-free LayerNorm in FP32 with pre-scaling so extreme finite inputs never overflow."""
        x = self.cast(tensor, trt.float32)
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        largest = self.network.add_reduce(absolute, trt.ReduceOperation.MAX, 2, True).get_output(0)
        scale = self.binary(largest, self.scalar(1.0, 2), trt.ElementWiseOperation.MAX)
        scaled = self.binary(x, scale, trt.ElementWiseOperation.DIV)
        mean = self.network.add_reduce(scaled, trt.ReduceOperation.AVG, 2, True).get_output(0)
        centered = self.sub(scaled, mean)
        variance = self.network.add_reduce(
            self.mul(centered, centered), trt.ReduceOperation.AVG, 2, True
        ).get_output(0)
        scaled_epsilon = self.binary(
            self.binary(self.scalar(epsilon, 2), scale, trt.ElementWiseOperation.DIV),
            scale,
            trt.ElementWiseOperation.DIV,
        )
        # Keep the denominator strictly positive even if scaled_epsilon underflows for constant
        # extreme finite rows (where centered == 0 and variance == 0).
        denom_sq = self.binary(
            self.add(variance, scaled_epsilon),
            self.scalar(float(np.finfo(np.float32).tiny), 2),
            trt.ElementWiseOperation.MAX,
        )
        root = self.network.add_unary(denom_sq, trt.UnaryOperation.SQRT).get_output(0)
        row_max = self.network.add_reduce(x, trt.ReduceOperation.MAX, 2, True).get_output(0)
        row_min = self.network.add_reduce(x, trt.ReduceOperation.MIN, 2, True).get_output(0)
        is_constant = self.binary(row_max, row_min, trt.ElementWiseOperation.EQUAL)
        normalized = self.network.add_select(
            is_constant,
            self.scalar(0.0, 2),
            self.binary(centered, root, trt.ElementWiseOperation.DIV),
        ).get_output(0)
        gamma = self.cast(self.constant(weight.reshape(1, -1)), trt.float32)
        return self.cast(self.mul(normalized, gamma), self.dtype)

    def swiglu(self, gate: trt.ITensor, up: trt.ITensor):
        gate_f = self.cast(gate, trt.float32)
        sigmoid = self.network.add_activation(gate_f, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(self.mul(gate_f, sigmoid), self.cast(up, trt.float32))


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
    """Grouped-query attention of ``[1, H, Sq, D]`` queries over ``[1, Hkv, R, D]`` cache rows."""
    kv_heads, head_dim = cfg.kv_n_heads, cfg.head_dim
    groups = cfg.n_heads // kv_heads
    mask, active_rows = masks
    zero = net.cast(net.scalar(0.0, 5), net.dtype)
    keys = net.network.add_select(
        active_rows, net.reshape(keys, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    values = net.network.add_select(
        active_rows, net.reshape(values, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    grouped = net.reshape(query, (1, kv_heads, groups, -1, head_dim))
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
    return net.reshape(net.cast(context, net.dtype), (1, cfg.n_heads, -1, head_dim))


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


def _moe_ffn(net: _Network, cfg: Config, normed: trt.ITensor, w: dict) -> trt.ITensor:
    """DBRX MoE FFN with FP32 routing, top-k L1 normalization, and gather-selected experts."""
    num_experts = cfg.moe_num_experts
    top_k = cfg.moe_top_k
    router_logits = net.linear(normed, w["ffn.router.layer.weight"], output_dtype=trt.float32)
    softmax = net.network.add_softmax(router_logits)
    softmax.axes = 1 << 1
    router_probs = softmax.get_output(0)
    topk = net.network.add_topk(router_probs, trt.TopKOperation.MAX, top_k, 1 << 1)
    top_values = topk.get_output(0)
    top_indices = topk.get_output(1)
    if cfg.moe_normalize_expert_weights is not None:
        denom = net.network.add_reduce(
            top_values, trt.ReduceOperation.SUM, 1 << 1, True
        ).get_output(0)
        top_weights = net.binary(top_values, denom, trt.ElementWiseOperation.DIV)
    else:
        top_weights = top_values

    w1 = w["ffn.experts.mlp.w1"].reshape(num_experts, cfg.ffn_hidden_size, cfg.d_model)
    v1 = w["ffn.experts.mlp.v1"].reshape(num_experts, cfg.ffn_hidden_size, cfg.d_model)
    w2 = w["ffn.experts.mlp.w2"].reshape(num_experts, cfg.ffn_hidden_size, cfg.d_model)
    expert_outputs = []
    for expert in range(num_experts):
        gate = net.linear(normed, w1[expert], transpose_rhs=True, output_dtype=trt.float32)
        up = net.linear(normed, v1[expert], transpose_rhs=True, output_dtype=trt.float32)
        activated = net.swiglu(gate, up)
        down = net.linear(activated, w2[expert], transpose_rhs=False, output_dtype=trt.float32)
        expert_outputs.append(net.reshape(down, (-1, 1, cfg.d_model)))

    stacked = net.network.add_concatenation(expert_outputs)
    stacked.axis = 1
    # Gather only the selected top-k experts, and zero out any expert whose softmax weight
    # underflowed to 0.0 before multiplying so 0 * Inf never produces NaN.
    gather = net.network.add_gather(stacked.get_output(0), top_indices, 1)
    gather.num_elementwise_dims = 1
    selected = gather.get_output(0)
    weights_3d = net.reshape(top_weights, (-1, top_k, 1))
    has_weight = net.binary(weights_3d, net.scalar(0.0, 3), trt.ElementWiseOperation.GREATER)
    safe_selected = net.network.add_select(has_weight, selected, net.scalar(0.0, 3)).get_output(0)
    weighted = net.mul(safe_selected, weights_3d)
    return net.network.add_reduce(weighted, trt.ReduceOperation.SUM, 1 << 1, False).get_output(0)


def _decoder_layer(net: _Network, cfg: Config, w: dict, hidden: trt.ITensor, caches, io: dict):
    normed = net.layer_norm(hidden, w["norm_attn_norm.norm_1.weight"])
    qkv = net.linear(normed, w["norm_attn_norm.attn.Wqkv.weight"], output_dtype=trt.float32)
    clip_bound = cfg.clip_qkv
    if net.precision == "bf16":
        clip_bound = BFLOAT16_MAX if clip_bound is None else min(clip_bound, BFLOAT16_MAX)
    if clip_bound is not None:
        qkv = net.binary(qkv, net.scalar(clip_bound, 2), trt.ElementWiseOperation.MIN)
        qkv = net.binary(qkv, net.scalar(-clip_bound, 2), trt.ElementWiseOperation.MAX)
    qkv = net.cast(qkv, net.dtype)

    query = _rows_to_heads(net, _slice_cols(net, qkv, 0, cfg.d_model), cfg.n_heads, cfg.head_dim)
    key = _rows_to_heads(
        net, _slice_cols(net, qkv, cfg.d_model, cfg.kv_width), cfg.kv_n_heads, cfg.head_dim
    )
    value = _rows_to_heads(
        net,
        _slice_cols(net, qkv, cfg.d_model + cfg.kv_width, cfg.kv_width),
        cfg.kv_n_heads,
        cfg.head_dim,
    )
    query = _rope(net, query, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)
    key = _rope(net, key, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)

    updates = []
    for cache, rows in zip(caches, (key, value), strict=True):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not add the DBRX KV-cache update")
        updates.append(update.get_output(0))
    keys, values = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, cfg, query, keys, values, io["masks"])
    attended = _heads_to_rows(net, context, cfg.d_model)
    attn_out = net.linear(
        attended, w["norm_attn_norm.attn.out_proj.weight"], output_dtype=trt.float32
    )
    hidden = net.cast(net.add(net.cast(hidden, trt.float32), attn_out), net.dtype)

    residual = hidden
    normed = net.layer_norm(hidden, w["norm_attn_norm.norm_2.weight"])
    ffn_out = _moe_ffn(net, cfg, normed, w)
    hidden = net.cast(net.add(net.cast(residual, trt.float32), ffn_out), net.dtype)
    return hidden, updates


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.binary(
        shape, net.constant(np.array([1, width], dtype=np.int64)), trt.ElementWiseOperation.SUB
    )
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rope_tables(cfg: Config):
    import torch

    exponents = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim
    inverse = torch.reciprocal(cfg.rope_theta**exponents)
    angles = torch.arange(cfg.capacity, dtype=torch.float32)[:, None] * inverse[None, :]
    if cfg.precision == "bf16":
        return tuple(
            table.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
            for table in (angles.cos(), angles.sin())
        )
    return tuple(table.contiguous().numpy() for table in (angles.cos(), angles.sin()))


def build_engine(cfg: Config, weights: dict, verbose: bool):
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    settings.clear_flag(trt.BuilderFlag.TF32)
    net = _Network(network, cfg.precision)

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
                raise RuntimeError(f"Invalid DBRX profile for {name}")
        profile.extra_memory_target = 0.0
        if settings.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not register the DBRX engine profile")

    cos, sin = _rope_tables(cfg)
    io = {
        "cache_write_indices": write_index,
        "key_positions": key_positions,
        "rope_cos": net.constant(cos),
        "rope_sin": net.constant(sin),
        "rope_positions": net.reshape(position, (1, -1)),
        "masks": _attention_masks(net, token, write_index, valid_length, key_positions),
    }
    embedding = net.cast(net.constant(weights["transformer.wte.weight"]), net.dtype)
    hidden = network.add_gather(embedding, token, 0).get_output(0)
    cache_shape = (1, cfg.kv_n_heads, cfg.capacity, cfg.head_dim)
    for layer in range(cfg.n_layers):
        caches = tuple(
            network.add_input(f"cache_{kind}_{layer}", net.dtype, cache_shape)
            for kind in ("k", "v")
        )
        prefix = f"transformer.blocks.{layer}."
        layer_weights = {
            key[len(prefix) :]: value for key, value in weights.items() if key.startswith(prefix)
        }
        hidden, presents = _decoder_layer(net, cfg, layer_weights, hidden, caches, io)
        for kind, present in zip(("k", "v"), presents, strict=True):
            present.name = f"present_{kind}_{layer}"
            network.mark_output(present)

    hidden = net.layer_norm(
        _last_row(net, hidden, cfg.d_model), weights["transformer.norm_f.weight"]
    )
    logits = net.linear(hidden, weights["lm_head.weight"], output_dtype=trt.float32)
    logits.name = "logits"
    network.mark_output(logits)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("DBRX TensorRT engine build failed")
    return plan
