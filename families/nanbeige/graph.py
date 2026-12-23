# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Nanbeige looped causal transformer TensorRT decoder."""

import math

import numpy as np
import tensorrt as trt

from .config import PREFILL_CHUNK, Config


_MASKED_SCORE = float("-inf")
# Graph key of a decoder projection -> its Hugging Face stem under ``model.layers.N.``.
_HF_PROJECTIONS = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "o_proj": "self_attn.o_proj",
    "gate_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "down_proj": "mlp.down_proj",
}


class _Network:
    dtype = trt.bfloat16

    def __init__(self, network: trt.INetworkDefinition, quant=None):
        self.network = network
        self.quant = quant
        self.arrays: list[np.ndarray] = []

    def constant(self, values: np.ndarray) -> trt.ITensor:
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

    def scalar(self, value: float, rank: int) -> trt.ITensor:
        return self.constant(np.full((1,) * rank, value, dtype=np.float32))

    def i64(self, values) -> trt.ITensor:
        return self.constant(np.asarray(values, dtype=np.int64))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        if tensor.dtype == dtype:
            return tensor
        return self.network.add_cast(tensor, dtype).get_output(0)

    def binary(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.network.add_elementwise(a, b, op).get_output(0)

    def mul(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.PROD)

    def add(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUM)

    def sub(self, a: trt.ITensor, b: trt.ITensor) -> trt.ITensor:
        return self.binary(a, b, trt.ElementWiseOperation.SUB)

    def reshape(self, tensor: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def shuffle(
        self,
        tensor: trt.ITensor,
        *,
        reshape: tuple[int, ...] | None = None,
        transpose: tuple[int, ...] | None = None,
        second_transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.network.add_shuffle(tensor)
        if transpose is not None:
            layer.first_transpose = transpose
        if reshape is not None:
            layer.reshape_dims = reshape
        if second_transpose is not None:
            layer.second_transpose = second_transpose
        return layer.get_output(0)

    def matmul(
        self,
        lhs: trt.ITensor,
        rhs: trt.ITensor,
        *,
        transpose_a: bool = False,
        transpose_b: bool = False,
    ) -> trt.ITensor:
        op_a = trt.MatrixOperation.TRANSPOSE if transpose_a else trt.MatrixOperation.NONE
        op_b = trt.MatrixOperation.TRANSPOSE if transpose_b else trt.MatrixOperation.NONE
        return self.network.add_matrix_multiply(lhs, op_a, rhs, op_b).get_output(0)

    def linear_const(
        self,
        tensor: trt.ITensor,
        weight_const: trt.ITensor,
        *,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        lhs = self.cast(tensor, self.dtype)
        rhs = self.cast(weight_const, self.dtype)
        result = self.matmul(lhs, rhs, transpose_b=True)
        return self.cast(result, self.dtype if output_dtype is None else output_dtype)

    def projection(
        self,
        tensor: trt.ITensor,
        layer_consts: dict,
        key: str,
        loop_idx: int,
        layer_idx: int,
    ) -> trt.ITensor:
        """``tensor @ W.T`` of projection ``key``, FP8 when the quantization lists this pass."""
        if self.quant is not None:
            from .quantization import STEMS, scale_name

            stem = STEMS.get(_HF_PROJECTIONS[key])
            name = None if stem is None else scale_name(loop_idx, layer_idx, stem)
            if name is not None and self.quant.quantized(name):
                physical = f"model.layers.{layer_idx}.{_HF_PROJECTIONS[key]}"
                result = self.quant.linear(
                    self.network,
                    self.cast(tensor, self.dtype),
                    layer_consts["weights"][key],
                    physical,
                    name,
                )
                return self.cast(result, self.dtype)
        return self.linear_const(tensor, layer_consts[key])

    def rms_norm_const(
        self,
        tensor: trt.ITensor,
        weight_const: trt.ITensor,
        epsilon: float,
    ) -> trt.ITensor:
        x = self.cast(tensor, trt.float32)
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        largest = self.network.add_reduce(
            absolute, trt.ReduceOperation.MAX, 1 << 1, True
        ).get_output(0)
        scale = self.binary(largest, self.scalar(1.0, 2), trt.ElementWiseOperation.MAX)
        normed = self.binary(x, scale, trt.ElementWiseOperation.DIV)
        mean = self.network.add_reduce(
            self.mul(normed, normed), trt.ReduceOperation.AVG, 1 << 1, True
        ).get_output(0)
        scaled_epsilon = self.binary(
            self.binary(self.scalar(epsilon, 2), scale, trt.ElementWiseOperation.DIV),
            scale,
            trt.ElementWiseOperation.DIV,
        )
        root = self.network.add_unary(
            self.add(mean, scaled_epsilon), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = self.binary(normed, root, trt.ElementWiseOperation.DIV)
        return self.mul(self.cast(normalized, self.dtype), weight_const)

    def silu_fp32(self, tensor: trt.ITensor) -> trt.ITensor:
        x = self.cast(tensor, trt.float32)
        sig = self.network.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(x, sig)


def _rows_to_heads(net: _Network, tensor: trt.ITensor, heads: int, head_dim: int) -> trt.ITensor:
    return net.shuffle(tensor, reshape=(1, -1, heads, head_dim), second_transpose=(0, 2, 1, 3))


def _heads_to_rows(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    return net.shuffle(tensor, transpose=(0, 2, 1, 3), reshape=(-1, width))


def _active_rows(net: _Network, cache: trt.ITensor, key_positions: trt.ITensor) -> trt.ITensor:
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
    kv_heads, head_dim = cfg.kv_heads, cfg.head_dim
    groups = cfg.heads // kv_heads
    mask, active_rows = masks
    zero = net.cast(net.scalar(0.0, 5), net.dtype)
    keys = net.network.add_select(
        active_rows, net.reshape(keys, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    values = net.network.add_select(
        active_rows, net.reshape(values, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    grouped = net.reshape(query, (1, kv_heads, groups, -1, head_dim))

    q_fp32 = net.cast(grouped, trt.float32)
    k_fp32 = net.cast(keys, trt.float32)
    q_max = net.network.add_reduce(
        net.network.add_unary(q_fp32, trt.UnaryOperation.ABS).get_output(0),
        trt.ReduceOperation.MAX,
        1 << 4,
        True,
    ).get_output(0)
    k_max_pos = net.network.add_reduce(
        net.network.add_unary(k_fp32, trt.UnaryOperation.ABS).get_output(0),
        trt.ReduceOperation.MAX,
        1 << 4,
        True,
    ).get_output(0)
    one5 = net.scalar(1.0, 5)
    q_scale = net.binary(q_max, one5, trt.ElementWiseOperation.MAX)
    k_scale_pos = net.binary(k_max_pos, one5, trt.ElementWiseOperation.MAX)
    q_norm = net.binary(q_fp32, q_scale, trt.ElementWiseOperation.DIV)
    k_norm = net.binary(k_fp32, k_scale_pos, trt.ElementWiseOperation.DIV)

    k_scale_t = net.shuffle(k_scale_pos, transpose=(0, 1, 2, 4, 3))
    visible_k_scales = net.network.add_select(mask, k_scale_t, one5).get_output(0)
    visible_k_scale = net.network.add_reduce(
        visible_k_scales, trt.ReduceOperation.MAX, 1 << 4, True
    ).get_output(0)
    rel_k_scale = net.binary(k_scale_t, visible_k_scale, trt.ElementWiseOperation.DIV)

    divisor = math.sqrt(float(head_dim))
    unit_scores = net.mul(
        net.matmul(q_norm, k_norm, transpose_b=True), net.scalar(1.0 / divisor, 5)
    )

    score_cap = net.scalar(1.0e30, 5)
    score_floor = net.scalar(-1.0e30, 5)
    s_q = net.binary(
        net.binary(net.mul(unit_scores, q_scale), score_cap, trt.ElementWiseOperation.MIN),
        score_floor,
        trt.ElementWiseOperation.MAX,
    )
    finite_raw = net.binary(
        net.binary(net.mul(s_q, k_scale_t), score_cap, trt.ElementWiseOperation.MIN),
        score_floor,
        trt.ElementWiseOperation.MAX,
    )
    finite_masked = net.network.add_select(
        mask, finite_raw, net.scalar(_MASKED_SCORE, 5)
    ).get_output(0)
    row_max_finite = net.network.add_reduce(
        finite_masked, trt.ReduceOperation.MAX, 1 << 4, True
    ).get_output(0)

    scaled_scores = net.mul(unit_scores, rel_k_scale)
    masked_scaled = net.network.add_select(
        mask, scaled_scores, net.scalar(_MASKED_SCORE, 5)
    ).get_output(0)
    row_max_scaled = net.network.add_reduce(
        masked_scaled, trt.ReduceOperation.MAX, 1 << 4, True
    ).get_output(0)
    diff = net.binary(masked_scaled, row_max_scaled, trt.ElementWiseOperation.SUB)
    diff = net.binary(net.mul(diff, q_scale), score_floor, trt.ElementWiseOperation.MAX)
    diff = net.binary(net.mul(diff, visible_k_scale), score_floor, trt.ElementWiseOperation.MAX)

    use_huge = net.binary(
        net.network.add_unary(row_max_finite, trt.UnaryOperation.ABS).get_output(0),
        net.scalar(1.0e28, 5),
        trt.ElementWiseOperation.GREATER,
    )
    chosen = net.network.add_select(use_huge, diff, finite_raw).get_output(0)
    scores = net.network.add_select(mask, chosen, net.scalar(_MASKED_SCORE, 5)).get_output(0)

    softmax = net.network.add_softmax(scores)
    softmax.axes = 1 << 4
    probabilities = net.cast(softmax.get_output(0), net.dtype)
    context = net.matmul(probabilities, values)
    return net.reshape(context, (1, cfg.heads, -1, head_dim))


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


def _decoder_layer(
    net: _Network,
    cfg: Config,
    layer_consts: dict[str, trt.ITensor],
    hidden: trt.ITensor,
    caches: tuple[trt.ITensor, trt.ITensor],
    io: dict,
    loop_idx: int = 0,
    layer_idx: int = 0,
) -> tuple[trt.ITensor, list[trt.ITensor]]:
    def project(tensor: trt.ITensor, key: str) -> trt.ITensor:
        return net.projection(tensor, layer_consts, key, loop_idx, layer_idx)

    normed = net.rms_norm_const(hidden, layer_consts["input_layernorm"], cfg.epsilon)

    query = _rows_to_heads(net, project(normed, "q_proj"), cfg.heads, cfg.head_dim)
    key = _rows_to_heads(net, project(normed, "k_proj"), cfg.kv_heads, cfg.head_dim)
    value = _rows_to_heads(net, project(normed, "v_proj"), cfg.kv_heads, cfg.head_dim)
    query = _rope(net, query, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)
    key = _rope(net, key, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)

    updates = []
    for cache, rows in zip(caches, (key, value), strict=True):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not add the Nanbeige KV-cache update")
        updates.append(update.get_output(0))

    keys, values = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, cfg, query, keys, values, io["masks"])
    attended = _heads_to_rows(net, context, cfg.query_width)
    attn_out = project(attended, "o_proj")
    hidden = net.cast(
        net.add(net.cast(hidden, trt.float32), net.cast(attn_out, trt.float32)),
        net.dtype,
    )

    mlp_in = net.rms_norm_const(hidden, layer_consts["post_attention_layernorm"], cfg.epsilon)
    gate = project(mlp_in, "gate_proj")
    up = project(mlp_in, "up_proj")
    activated = net.mul(net.cast(net.silu_fp32(gate), net.dtype), up)
    mlp_out = project(activated, "down_proj")
    hidden = net.cast(
        net.add(net.cast(hidden, trt.float32), net.cast(mlp_out, trt.float32)),
        net.dtype,
    )
    return hidden, updates


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.sub(shape, net.i64([1, width]))
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rope_tables(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    import ml_dtypes

    exponents = np.arange(0, cfg.head_dim, 2, dtype=np.int64).astype(np.float32) / np.float32(
        cfg.head_dim
    )
    inverse = (np.float32(1.0) / (np.float32(cfg.theta) ** exponents)).astype(np.float32)
    angles = np.arange(cfg.capacity, dtype=np.float32)[:, None] * inverse[None, :]
    cos = np.cos(angles).astype(ml_dtypes.bfloat16).view(np.uint16)
    sin = np.sin(angles).astype(ml_dtypes.bfloat16).view(np.uint16)
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


def build_engine(cfg: Config, weights: dict, verbose: bool, quant=None) -> bytes:
    """Serialized plan; ``quant`` (a ``quantization.QuantContext``) makes the listed passes FP8."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 1
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    settings.clear_flag(trt.BuilderFlag.TF32)
    if quant is not None:
        quant.configure(settings)
    net = _Network(network, quant)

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
                raise RuntimeError(f"Invalid Nanbeige profile for {name}")
        profile.extra_memory_target = 0.0
        if settings.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not register the Nanbeige engine profile")

    cos, sin = _rope_tables(cfg)
    io: dict = {
        "cache_write_indices": write_index,
        "key_positions": key_positions,
        "masks": _attention_masks(net, token, write_index, valid_length, key_positions),
        "rope_cos": net.constant(cos),
        "rope_sin": net.constant(sin),
        "rope_positions": net.reshape(position, (1, -1)),
    }

    physical_layers: list[dict] = []
    for layer_idx in range(cfg.layers):
        prefix = f"model.layers.{layer_idx}."
        consts: dict = {
            "input_layernorm": net.constant(
                weights[prefix + "input_layernorm.weight"].reshape(1, -1)
            ),
            "weights": {},
        }
        for key, stem in _HF_PROJECTIONS.items():
            if key == "gate_proj":
                consts["post_attention_layernorm"] = net.constant(
                    weights[prefix + "post_attention_layernorm.weight"].reshape(1, -1)
                )
            weight = weights[prefix + stem + ".weight"]
            if quant is not None:
                from .quantization import STEMS

                consts["weights"][key] = weight
                if stem in STEMS and quant.every_pass_quantized(layer_idx, STEMS[stem]):
                    continue
            consts[key] = net.constant(weight)
        physical_layers.append(consts)

    embed_const = net.constant(weights["model.embed_tokens.weight"])
    norm_const = net.constant(weights["model.norm.weight"].reshape(1, -1))
    hidden = network.add_gather(embed_const, token, 0).get_output(0)

    kv_shape = (1, cfg.kv_heads, cfg.capacity, cfg.head_dim)
    for loop_idx in range(cfg.num_loops):
        for layer_idx in range(cfg.layers):
            kv_idx = loop_idx * cfg.layers + layer_idx
            caches = (
                network.add_input(f"cache_k_{kv_idx}", net.dtype, kv_shape),
                network.add_input(f"cache_v_{kv_idx}", net.dtype, kv_shape),
            )
            hidden, presents = _decoder_layer(
                net, cfg, physical_layers[layer_idx], hidden, caches, io, loop_idx, layer_idx
            )
            for kv_name, present in zip(("k", "v"), presents, strict=True):
                present.name = f"present_{kv_name}_{kv_idx}"
                network.mark_output(present)
        if not cfg.skip_loop_final_norm and loop_idx + 1 < cfg.num_loops:
            hidden = net.rms_norm_const(hidden, norm_const, cfg.epsilon)

    final_hidden = net.rms_norm_const(_last_row(net, hidden, cfg.width), norm_const, cfg.epsilon)
    lm_head_const = (
        embed_const if cfg.tie_word_embeddings else net.constant(weights["lm_head.weight"])
    )
    logits = net.linear_const(final_hidden, lm_head_const, output_dtype=trt.float32)
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("Nanbeige TensorRT engine build failed")
    return bytes(plan)
