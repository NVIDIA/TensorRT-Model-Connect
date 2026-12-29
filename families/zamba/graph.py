# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Zamba v1 recurrent TensorRT decoder."""

import math

import numpy as np
import tensorrt as trt

from .config import Config


_MASKED_SCORE = float("-inf")
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


class _Network:
    dtype = trt.bfloat16

    def __init__(self, network: trt.INetworkDefinition, quant=None):
        self.network = network
        self.arrays: list[np.ndarray] = []
        # quantization.QuantContext (or None): projections it lists run as FP8 GEMMs.
        self.quant = quant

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
        lhs = self.cast(tensor, trt.float32)
        rhs = self.cast(weight_const, trt.float32)
        result = self.matmul(lhs, rhs, transpose_b=True)
        return self.cast(result, self.dtype if output_dtype is None else output_dtype)

    def linear(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        *,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        return self.linear_const(tensor, self.constant(weight), output_dtype=output_dtype)

    def projection(
        self,
        tensor: trt.ITensor,
        weight: np.ndarray,
        physical: str,
        scale_name: str,
        weight_const: trt.ITensor | None = None,
    ) -> trt.ITensor:
        """``tensor @ weight.T`` in BF16; FP8 when the quantization lists ``scale_name``."""
        if self.quant is not None and self.quant.quantized(scale_name):
            x = self.cast(tensor, self.dtype)
            return self.quant.linear(self.network, x, weight, physical, scale_name)
        if weight_const is None:
            return self.linear(tensor, weight)
        return self.linear_const(tensor, weight_const)

    def rms_norm_const(
        self,
        tensor: trt.ITensor,
        weight_const: trt.ITensor,
        epsilon: float,
    ) -> trt.ITensor:
        x = self.cast(tensor, trt.float32)
        # Scale by max(|x|, 1.0) before squaring to prevent FP32 overflow on extreme finite inputs.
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

    def rms_norm(self, tensor: trt.ITensor, weight: np.ndarray, epsilon: float) -> trt.ITensor:
        return self.rms_norm_const(tensor, self.constant(weight.reshape(1, -1)), epsilon)

    def silu_fp32(self, tensor: trt.ITensor) -> trt.ITensor:
        x = self.cast(tensor, trt.float32)
        sig = self.network.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)
        return self.mul(x, sig)

    def gelu_erf_fp32(self, tensor: trt.ITensor) -> trt.ITensor:
        x = self.cast(tensor, trt.float32)
        scaled = self.mul(x, self.scalar(_INV_SQRT2, len(tuple(x.shape))))
        erf_val = self.network.add_unary(scaled, trt.UnaryOperation.ERF).get_output(0)
        one_plus = self.add(erf_val, self.scalar(1.0, len(tuple(x.shape))))
        return self.mul(self.mul(x, self.scalar(0.5, len(tuple(x.shape)))), one_plus)

    def stable_softplus_fp32(self, x: trt.ITensor) -> trt.ITensor:
        """Overflow-free FP32 softplus with cancellation-safe log1p across all x."""
        rank = len(tuple(x.shape))
        zero = self.scalar(0.0, rank)
        one = self.scalar(1.0, rank)
        pos = self.binary(x, zero, trt.ElementWiseOperation.MAX)
        abs_x = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        neg_abs = self.network.add_unary(abs_x, trt.UnaryOperation.NEG).get_output(0)
        u = self.network.add_unary(neg_abs, trt.UnaryOperation.EXP).get_output(0)
        # Higham's log1p(u): when 1 + u == 1 in FP32, log1p(u) == u; otherwise u * log(1+u) / ((1+u) - 1).
        y = self.add(one, u)
        dy = self.binary(y, one, trt.ElementWiseOperation.SUB)
        exact_one = self.binary(y, one, trt.ElementWiseOperation.EQUAL)
        safe_dy = self.network.add_select(exact_one, one, dy).get_output(0)
        log_y = self.network.add_unary(y, trt.UnaryOperation.LOG).get_output(0)
        log1p = self.network.add_select(
            exact_one,
            u,
            self.binary(self.mul(u, log_y), safe_dy, trt.ElementWiseOperation.DIV),
        ).get_output(0)
        return self.add(pos, log1p)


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


def _attention(
    net: _Network,
    cfg: Config,
    query: trt.ITensor,
    keys: trt.ITensor,
    values: trt.ITensor,
    masks: tuple[trt.ITensor, trt.ITensor],
) -> trt.ITensor:
    kv_heads, head_dim = cfg.heads, cfg.head_dim
    groups = 1
    mask, active_rows = masks
    zero = net.cast(net.scalar(0.0, 5), net.dtype)
    keys = net.network.add_select(
        active_rows, net.reshape(keys, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    values = net.network.add_select(
        active_rows, net.reshape(values, (1, kv_heads, 1, -1, head_dim)), zero
    ).get_output(0)
    grouped = net.reshape(query, (1, kv_heads, groups, -1, head_dim))

    # Rescale Q and K rows by max(|x|, 1.0) before matmul so extreme finite BF16 operands
    # cannot overflow FP32 dot products to +/-inf or produce inf - inf = NaN.
    q_fp32 = net.cast(grouped, trt.float32)
    k_fp32 = net.cast(keys, trt.float32)
    q_max = net.network.add_reduce(
        net.network.add_unary(q_fp32, trt.UnaryOperation.ABS).get_output(0),
        trt.ReduceOperation.MAX,
        1 << 4,
        True,
    ).get_output(0)
    # Normalize each key position independently, then scale each query row only by the max
    # key scale over keys visible to that query so causally masked future keys cannot affect
    # earlier queries' scaling or scores.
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

    # Zamba scales attention by (attention_head_dim / 2) ** -0.5 because input width is 2 * hidden_size.
    divisor = math.sqrt(head_dim / 2.0)
    unit_scores = net.mul(
        net.matmul(q_norm, k_norm, transpose_b=True), net.scalar(1.0 / divisor, 5)
    )

    # Recover finite scores directly when normalization would erase small products
    # between otherwise large, non-overlapping vectors. Out-of-range direct scores
    # still use the rescaled paths below.
    direct_scores = net.mul(
        net.matmul(q_fp32, k_fp32, transpose_b=True), net.scalar(1.0 / divisor, 5)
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
    direct_in_range = net.binary(
        net.network.add_unary(direct_scores, trt.UnaryOperation.ABS).get_output(0),
        score_cap,
        trt.ElementWiseOperation.LESS,
    )
    finite_raw = net.network.add_select(direct_in_range, direct_scores, finite_raw).get_output(0)
    finite_masked = net.network.add_select(
        mask, finite_raw, net.scalar(_MASKED_SCORE, 5)
    ).get_output(0)
    row_max_finite = net.network.add_reduce(
        finite_masked, trt.ReduceOperation.MAX, 1 << 4, True
    ).get_output(0)

    # Path 2: when the winning visible score itself saturates (|row_max_finite| >= 1e28),
    # compare scores in the query-visible common scale before restoring scale so unequal
    # overflowing scores (e.g. 1.6e41 vs 3.2e41) never collapse into a saturation tie.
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
    probabilities = softmax.get_output(0)
    # Clamp V to finite BF16 range so an overflowing future token cannot create 0 * inf = NaN
    # when multiplied by zero probability on causally earlier query rows.
    bf16_max = net.scalar(3.38953138e38, 5)
    bf16_min = net.scalar(-3.38953138e38, 5)
    v_fp32 = net.binary(
        net.binary(net.cast(values, trt.float32), bf16_max, trt.ElementWiseOperation.MIN),
        bf16_min,
        trt.ElementWiseOperation.MAX,
    )
    context = net.matmul(probabilities, v_fp32)
    return net.reshape(net.cast(context, net.dtype), (1, cfg.heads, -1, head_dim))


def _slice(net, tensor, start, size):
    return net.network.add_slice(tensor, start, size, (1,) * len(start)).get_output(0)


def _concat(net, values, axis):
    concatenation = net.network.add_concatenation(values)
    concatenation.axis = axis
    return concatenation.get_output(0)


def _sum(net, tensor, axis):
    return net.network.add_reduce(tensor, trt.ReduceOperation.SUM, 1 << axis, True).get_output(0)


def _add_bf16(net, left, right):
    return net.cast(net.add(net.cast(left, trt.float32), net.cast(right, trt.float32)), net.dtype)


def _recurrent_state(net, x, dt, b, c, a_log, skip, previous, gate):
    """One selective Mamba v1 update, with FP32 state and reduction."""
    # Combining log(dt) and A_log first avoids 0 * inf for extreme decay rates.
    log_dt = net.network.add_unary(dt, trt.UnaryOperation.LOG).get_output(0)
    exponent = net.network.add_unary(net.add(log_dt, a_log), trt.UnaryOperation.EXP).get_output(0)
    neg_exponent = net.network.add_unary(exponent, trt.UnaryOperation.NEG).get_output(0)
    decay = net.network.add_unary(neg_exponent, trt.UnaryOperation.EXP).get_output(0)
    # Match the reference discretization and preserve exact zero factors even
    # if the product of the other factors overflows.
    zero = net.scalar(0.0, 3)
    eq = trt.ElementWiseOperation.EQUAL
    has_zero = net.binary(
        net.binary(net.binary(dt, zero, eq), net.binary(b, zero, eq), trt.ElementWiseOperation.OR),
        net.binary(x, zero, eq),
        trt.ElementWiseOperation.OR,
    )
    drive = net.network.add_select(has_zero, zero, net.mul(net.mul(dt, b), x)).get_output(0)
    present = net.add(net.mul(decay, previous), drive)
    readout = net.add(_sum(net, net.mul(present, c), 2), net.mul(x, skip))
    return net.mul(readout, net.silu_fp32(gate)), present


def _mamba(net, cfg, weights, prefix, hidden, conv_in, ssm_in, layer):
    inner, kernel = cfg.conv_dim, cfg.d_conv
    heads, channels, state, rank = cfg.mamba_heads, cfg.mamba_head_dim, cfg.d_state, cfg.dt_rank

    def weight(name):
        return weights[prefix + name]

    def project(tensor, stem):
        name = f"{stem}.weight"
        return net.projection(tensor, weight(name), prefix + name, f"layer.{layer}.{stem}")

    # Each channel has an adjacent input/gate pair in the checkpoint.
    projected = net.reshape(project(hidden, "in_proj"), (inner, 2))
    x = _slice(net, projected, (0, 0), (inner, 1))
    gate = _slice(net, projected, (0, 1), (inner, 1))
    history = _slice(net, conv_in, (0, 1), (inner, kernel - 1))
    conv_out = _concat(net, [history, x], 1)
    kernel_weights = net.constant(weight("conv1d.weight").reshape(inner, kernel))
    convolution = _sum(
        net,
        net.mul(net.cast(conv_out, trt.float32), net.cast(kernel_weights, trt.float32)),
        1,
    )
    conv_bias = net.constant(weight("conv1d.bias").reshape(inner, 1))
    convolved = net.add(convolution, net.cast(conv_bias, trt.float32))
    x = net.reshape(net.cast(net.silu_fp32(convolved), net.dtype), (heads, 1, channels))

    params = net.linear(x, weight("x_proj_weight"))
    dt_input = _slice(net, params, (0, 0, 0), (heads, 1, rank))
    b = _slice(net, params, (0, 0, rank), (heads, 1, state))
    c = _slice(net, params, (0, 0, rank + state), (heads, 1, state))
    dt_base = net.reshape(net.linear(dt_input, weight("dt_proj_weight")), (heads, channels, 1))
    dt_bias = net.constant(weight("dt_proj_bias").reshape(heads, channels, 1))
    dt = net.stable_softplus_fp32(
        net.add(net.cast(dt_base, trt.float32), net.cast(dt_bias, trt.float32))
    )

    a_log = net.cast(net.constant(weight("A_log")), trt.float32)
    d = net.constant(weight("D").reshape(heads, channels, 1))
    y, ssm_out = _recurrent_state(
        net,
        net.reshape(net.cast(x, trt.float32), (heads, channels, 1)),
        dt,
        net.cast(b, trt.float32),
        net.cast(c, trt.float32),
        a_log,
        net.cast(d, trt.float32),
        ssm_in,
        net.reshape(gate, (heads, channels, 1)),
    )
    out = project(net.cast(net.reshape(y, (1, inner)), net.dtype), "out_proj")
    return out, conv_out, ssm_out


def _shared_transformer(
    net, cfg, shared, hidden, original, caches, write_index, positions, mask, project
):
    """One run of the shared transformer; ``project(tensor, module)`` applies one of its linears."""
    normed = net.rms_norm_const(
        _concat(net, [hidden, original], 1), shared["input_layernorm.weight"], cfg.epsilon
    )
    query, key, value = (
        _rows_to_heads(
            net,
            project(normed, f"self_attn.{name}_proj"),
            cfg.heads,
            cfg.head_dim,
        )
        for name in ("q", "k", "v")
    )
    updates = []
    for cache, projection in zip(caches, (key, value), strict=True):
        update = net.network.add_kv_cache_update(
            cache, projection, write_index, trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not add the Zamba KV cache update")
        updates.append(update.get_output(0))

    keys, values = [_active_rows(net, cache, positions) for cache in updates]
    context = _attention(net, cfg, query, keys, values, mask)
    attended = project(_heads_to_rows(net, context, 2 * cfg.width), "self_attn.o_proj")
    ff_in = net.rms_norm_const(attended, shared["pre_ff_layernorm.weight"], cfg.epsilon)
    gate = project(ff_in, "feed_forward.gate_proj")
    up = project(ff_in, "feed_forward.up_proj")
    activated = net.cast(net.gelu_erf_fp32(gate), net.dtype)
    geglu = net.cast(
        net.mul(net.cast(activated, trt.float32), net.cast(up, trt.float32)), net.dtype
    )
    return project(geglu, "feed_forward.down_proj"), updates


def _mark_output(network, tensor, name):
    tensor.name = name
    network.mark_output(tensor)


def _add_graph(net, cfg, weights):
    network = net.network
    token = network.add_input("token_id", trt.int32, (1,))
    write_index = network.add_input("cache_write_indices", trt.int32, (1,))
    valid_length = network.add_input("key_value_lengths", trt.int32, (1,))
    positions = network.add_input("key_positions", trt.int32, (-1,))
    valid = net.binary(positions, valid_length, trt.ElementWiseOperation.LESS)
    mask = net.reshape(valid, (1, 1, 1, 1, -1)), net.reshape(valid, (1, 1, 1, -1, 1))

    owner = f"model.layers.{cfg.hybrid_layer_ids[0]}.shared_transf."
    shared = {
        name[len(owner) :]: net.constant(array.reshape(1, -1) if array.ndim == 1 else array)
        for name, array in weights.items()
        if name.startswith(owner)
    }
    embedding = net.constant(weights["model.embed_tokens.weight"])
    original = network.add_gather(embedding, token, 0).get_output(0)
    hidden = original
    kv_shape = (1, cfg.heads, cfg.capacity, cfg.head_dim)
    conv_shape = (cfg.conv_dim, cfg.d_conv)
    ssm_shape = (cfg.mamba_heads, cfg.mamba_head_dim, cfg.d_state)
    hybrid = 0

    for index, kind in enumerate(cfg.block_types):
        prefix = f"model.layers.{index}."
        mamba_input = hidden
        if kind == "hybrid":
            caches = tuple(
                network.add_input(f"cache_{name}_{hybrid}", net.dtype, kv_shape)
                for name in ("k", "v")
            )

            def project(tensor, module, run=hybrid):
                name = f"{module}.weight"
                return net.projection(
                    tensor,
                    weights[owner + name],
                    owner + name,
                    f"hybrid.{run}.{module.rsplit('.', 1)[-1]}",
                    shared[name],
                )

            ff, updates = _shared_transformer(
                net, cfg, shared, hidden, original, caches, write_index, positions, mask, project
            )
            for name, present in zip(("k", "v"), updates, strict=True):
                _mark_output(network, present, f"present_{name}_{hybrid}")
            transformer_hidden = net.projection(
                ff,
                weights[prefix + "linear.weight"],
                prefix + "linear.weight",
                f"layer.{index}.linear",
            )
            mamba_input = _add_bf16(net, hidden, transformer_hidden)
            prefix += "mamba_decoder."
            hybrid += 1

        normed = net.rms_norm(mamba_input, weights[prefix + "input_layernorm.weight"], cfg.epsilon)
        conv = network.add_input(f"conv_state_{index}", net.dtype, conv_shape)
        ssm = network.add_input(f"ssm_state_{index}", trt.float32, ssm_shape)
        out, conv_out, ssm_out = _mamba(
            net, cfg, weights, prefix + "mamba.", normed, conv, ssm, index
        )
        _mark_output(network, conv_out, f"present_conv_{index}")
        _mark_output(network, ssm_out, f"present_ssm_{index}")
        hidden = _add_bf16(net, hidden, out)

    final = net.rms_norm(hidden, weights["model.final_layernorm.weight"], cfg.epsilon)
    logits = net.linear_const(final, embedding, output_dtype=trt.float32)
    _mark_output(network, logits, "logits")


def build_engine(cfg: Config, weights: dict, verbose: bool, quant=None) -> bytes:
    """Serialized plan; ``quant`` (a ``quantization.QuantContext``) makes the listed projections FP8."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
    settings.clear_flag(trt.BuilderFlag.TF32)
    settings.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    profile = builder.create_optimization_profile()
    bounds = [(1,), (min(256, cfg.capacity),), (cfg.capacity,)]
    profile.set_shape("key_positions", *bounds)
    if [tuple(shape) for shape in profile.get_shape("key_positions")] != bounds:
        raise RuntimeError("Invalid Zamba attention profile")
    if settings.add_optimization_profile(profile) < 0:
        raise RuntimeError("Could not register the Zamba engine profile")
    if quant is not None:
        quant.configure(settings)
    net = _Network(network, quant)
    _add_graph(net, cfg, weights)
    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("Zamba TensorRT engine build failed")
    return bytes(plan)
