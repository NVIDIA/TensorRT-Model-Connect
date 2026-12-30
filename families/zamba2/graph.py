# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed Zamba2 hybrid Mamba-2 + shared-transformer TensorRT decoder."""

import math

import ml_dtypes
import numpy as np
import tensorrt as trt

from .config import PREFILL_CHUNK, Config


_MASKED_SCORE = float("-inf")
_LOG_DECAY_FLOOR = -1.0e6
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint16).view(ml_dtypes.bfloat16).astype(np.float32)


class _Network:
    dtype = trt.bfloat16

    def __init__(self, network: trt.INetworkDefinition, quant=None):
        self.network = network
        self.arrays: list[np.ndarray] = []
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
        """``tensor @ weight.T`` as a BF16 GEMM; TensorRT accumulates in FP32."""
        lhs = self.cast(tensor, trt.bfloat16)
        result = self.matmul(lhs, self.cast(weight_const, trt.bfloat16), transpose_b=True)
        return self.cast(result, self.dtype if output_dtype is None else output_dtype)

    def linear_const_fp32(
        self,
        tensor: trt.ITensor,
        weight_const: trt.ITensor,
        *,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """``tensor @ weight.T`` with FP32 inputs and output rounding (the language-model head)."""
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
        *,
        weight_const: trt.ITensor | None = None,
        output_dtype: trt.DataType | None = None,
    ) -> trt.ITensor:
        """A checkpoint projection: an FP8 GEMM when the recipe quantizes ``scale_name``."""
        if self.quant is not None and self.quant.quantized(scale_name):
            x = self.cast(tensor, trt.bfloat16)
            result = self.quant.linear(self.network, x, weight, physical, scale_name)
            return self.cast(result, self.dtype if output_dtype is None else output_dtype)
        if weight_const is None:
            return self.linear(tensor, weight, output_dtype=output_dtype)
        return self.linear_const(tensor, weight_const, output_dtype=output_dtype)

    def rms_norm_const(
        self,
        tensor: trt.ITensor,
        weight_const: trt.ITensor,
        epsilon: float,
    ) -> trt.ITensor:
        x = self.cast(tensor, trt.float32)
        # Scale by max(|x|, 1.0) before squaring to prevent FP32 overflow on extreme finite inputs.
        absolute = self.network.add_unary(x, trt.UnaryOperation.ABS).get_output(0)
        largest = self.network.add_reduce(absolute, trt.ReduceOperation.MAX, 1 << 1, True).get_output(0)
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

    def gated_group_rms_norm(
        self,
        y_fp32: trt.ITensor,
        gate: trt.ITensor,
        weight: np.ndarray,
        n_groups: int,
        group_size: int,
        epsilon: float,
    ) -> trt.ITensor:
        """Zamba2RMSNormGated: weight * group_rms_norm(y * silu(gate))."""
        # Signed log-magnitudes shifted by per-group M = max(max_{nz}(log|y| + log|silu(g)|), 0)
        # using log|silu(g)| = log|g| - softplus(-g) so neither huge products, disjoint zeros,
        # subnormal inputs, nor large negative gates (-120) can overflow, underflow, or divide 0/0.
        y_grp = self.reshape(y_fp32, (-1, n_groups, group_size))
        g_raw = self.reshape(self.cast(gate, trt.float32), (-1, n_groups, group_size))
        zero = self.scalar(0.0, 3)
        one = self.scalar(1.0, 3)
        neg_one = self.scalar(-1.0, 3)
        tiny = self.scalar(1.0e-38, 3)
        sub_thresh = self.scalar(1.0e-30, 3)
        sub_boost = self.scalar(1.0e30, 3)
        log_boost = self.scalar(math.log(1.0e30), 3)
        y_abs = self.network.add_unary(y_grp, trt.UnaryOperation.ABS).get_output(0)
        g_abs = self.network.add_unary(g_raw, trt.UnaryOperation.ABS).get_output(0)
        nz_y = self.binary(y_abs, zero, trt.ElementWiseOperation.GREATER)
        nz_g = self.binary(g_abs, zero, trt.ElementWiseOperation.GREATER)
        nz = self.binary(nz_y, nz_g, trt.ElementWiseOperation.AND)

        # Boost subnormal inputs (<1e-30) by 1e30 before log, then subtract log(1e30).
        sub_y = self.binary(y_abs, sub_thresh, trt.ElementWiseOperation.LESS)
        y_shifted = self.network.add_select(sub_y, self.mul(y_abs, sub_boost), y_abs).get_output(0)
        log_y = self.binary(
            self.network.add_unary(
                self.binary(y_shifted, tiny, trt.ElementWiseOperation.MAX), trt.UnaryOperation.LOG
            ).get_output(0),
            self.network.add_select(sub_y, log_boost, zero).get_output(0),
            trt.ElementWiseOperation.SUB,
        )
        sub_g = self.binary(g_abs, sub_thresh, trt.ElementWiseOperation.LESS)
        g_shifted = self.network.add_select(sub_g, self.mul(g_abs, sub_boost), g_abs).get_output(0)
        log_g_abs = self.binary(
            self.network.add_unary(
                self.binary(g_shifted, tiny, trt.ElementWiseOperation.MAX), trt.UnaryOperation.LOG
            ).get_output(0),
            self.network.add_select(sub_g, log_boost, zero).get_output(0),
            trt.ElementWiseOperation.SUB,
        )
        neg_g = self.network.add_unary(g_raw, trt.UnaryOperation.NEG).get_output(0)
        log_g = self.binary(log_g_abs, self.stable_softplus_fp32(neg_g), trt.ElementWiseOperation.SUB)
        log_sum = self.add(log_y, log_g)
        log_prod_for_max = self.network.add_select(
            nz, log_sum, self.scalar(-200.0, 3)
        ).get_output(0)
        max_log = self.network.add_reduce(
            log_prod_for_max, trt.ReduceOperation.MAX, 1 << 2, True
        ).get_output(0)
        clamped_log = self.binary(max_log, zero, trt.ElementWiseOperation.MAX)

        shifted = self.binary(
            self.binary(log_sum, clamped_log, trt.ElementWiseOperation.SUB),
            self.scalar(-88.0, 3),
            trt.ElementWiseOperation.MAX,
        )
        mag = self.network.add_unary(shifted, trt.UnaryOperation.EXP).get_output(0)
        y_sign = self.network.add_select(
            self.binary(y_grp, zero, trt.ElementWiseOperation.LESS), neg_one, one
        ).get_output(0)
        g_sign = self.network.add_select(
            self.binary(g_raw, zero, trt.ElementWiseOperation.LESS), neg_one, one
        ).get_output(0)
        sign = self.mul(y_sign, g_sign)
        normed = self.network.add_select(nz, self.mul(sign, mag), zero).get_output(0)

        mean = self.network.add_reduce(
            self.mul(normed, normed), trt.ReduceOperation.AVG, 1 << 2, True
        ).get_output(0)
        eps_exp = self.binary(
            self.mul(clamped_log, self.scalar(-2.0, 3)),
            self.scalar(-88.0, 3),
            trt.ElementWiseOperation.MAX,
        )
        scaled_eps = self.mul(
            self.scalar(epsilon, 3),
            self.network.add_unary(eps_exp, trt.UnaryOperation.EXP).get_output(0),
        )
        root = self.network.add_unary(
            self.add(mean, scaled_eps), trt.UnaryOperation.SQRT
        ).get_output(0)
        normalized = self.binary(normed, root, trt.ElementWiseOperation.DIV)
        flat = self.reshape(normalized, (-1, n_groups * group_size))
        return self.mul(self.cast(flat, self.dtype), self.constant(weight.reshape(1, -1)))

    def row_count(self, tensor: trt.ITensor) -> trt.ITensor:
        shape = self.network.add_shape(tensor).get_output(0)
        return self.network.add_slice(shape, (0,), (1,), (1,)).get_output(0)

    def _dims(self, parts) -> trt.ITensor:
        tensors = [p if isinstance(p, trt.ITensor) else self.i64([p]) for p in parts]
        joined = self.network.add_concatenation(tensors)
        joined.axis = 0
        return joined.get_output(0)

    def dynamic_slice(self, tensor: trt.ITensor, start, size) -> trt.ITensor:
        rank = len(start)
        layer = self.network.add_slice(tensor, (0,) * rank, (1,) * rank, (1,) * rank)
        if any(isinstance(s, trt.ITensor) for s in start):
            layer.set_input(1, self._dims(start))
        else:
            layer.start = tuple(start)
        layer.set_input(2, self._dims(size))
        return layer.get_output(0)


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

    # Zamba2 scales attention by (attention_head_dim / 2) ** -0.5 because input width is 2 * hidden_size.
    divisor = math.sqrt(head_dim / 2.0)
    unit_scores = net.mul(net.matmul(q_norm, k_norm, transpose_b=True), net.scalar(1.0 / divisor, 5))

    # Path 1: restore each key's own scale (unit_scores * q_scale) * k_scale_t directly so large
    # scale ratios between keys (e.g. Q=[1e25,2,0,0], K0=[0,2,0,0], K1=[0,0,1e25,0]) never
    # underflow finite scores before restoration.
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


def _short_conv_rows(
    net: _Network,
    rows: trt.ITensor,
    conv_state: trt.ITensor,
    weight_bits: np.ndarray,
    bias_bits: np.ndarray,
    channels: int,
    kernel: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Causal depthwise conv1d over ``rows`` ``[S, C]`` with FP32 tap accumulation."""
    count = net.row_count(rows)
    past = net.network.add_slice(conv_state, (0, 1), (channels, kernel - 1), (1, 1)).get_output(0)
    window = net.network.add_concatenation([net.shuffle(past, transpose=(1, 0)), rows])
    window.axis = 0
    window_t = window.get_output(0)

    last = net.sub(count, net.i64([1]))
    history = net.dynamic_slice(window_t, (last, 0), (kernel, channels))
    present_conv = net.shuffle(history, transpose=(1, 0))

    window_fp32 = net.cast(window_t, trt.float32)
    weight_f32 = _bf16_bits_to_f32(weight_bits).reshape(channels, kernel)
    taps_const = net.constant(np.ascontiguousarray(weight_f32.T))
    total = None
    for tap in range(kernel):
        tap_w = net.network.add_slice(taps_const, (tap, 0), (1, channels), (1, 1)).get_output(0)
        shifted = net.dynamic_slice(window_fp32, (tap, 0), (count, channels))
        term = net.mul(shifted, tap_w)
        total = term if total is None else net.add(total, term)

    bias_const = net.constant(_bf16_bits_to_f32(bias_bits).reshape(1, channels))
    total = net.add(total, bias_const)
    return net.silu_fp32(total), present_conv


def _rescaled_matmul_3d(
    net: _Network,
    lhs: trt.ITensor,
    rhs: trt.ITensor,
    *,
    transpose_a: bool = False,
    transpose_b: bool = False,
    cap: float = 1.0e30,
) -> trt.ITensor:
    """FP32 batched 3D matmul with per-row/column max-abs rescaling and finite clamping."""
    lhs_axis = 1 if transpose_a else 2
    rhs_axis = 2 if transpose_b else 1
    one = net.scalar(1.0, 3)
    lhs_max = net.network.add_reduce(
        net.network.add_unary(lhs, trt.UnaryOperation.ABS).get_output(0),
        trt.ReduceOperation.MAX,
        1 << lhs_axis,
        True,
    ).get_output(0)
    rhs_max = net.network.add_reduce(
        net.network.add_unary(rhs, trt.UnaryOperation.ABS).get_output(0),
        trt.ReduceOperation.MAX,
        1 << rhs_axis,
        True,
    ).get_output(0)
    lhs_scale = net.binary(lhs_max, one, trt.ElementWiseOperation.MAX)
    rhs_scale = net.binary(rhs_max, one, trt.ElementWiseOperation.MAX)
    prod = net.matmul(
        net.binary(lhs, lhs_scale, trt.ElementWiseOperation.DIV),
        net.binary(rhs, rhs_scale, trt.ElementWiseOperation.DIV),
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    lhs_out_scale = net.shuffle(lhs_scale, transpose=(0, 2, 1)) if transpose_a else lhs_scale
    rhs_out_scale = net.shuffle(rhs_scale, transpose=(0, 2, 1)) if transpose_b else rhs_scale
    hi = net.scalar(cap, 3)
    lo = net.scalar(-cap, 3)
    out = net.binary(
        net.binary(net.mul(prod, lhs_out_scale), hi, trt.ElementWiseOperation.MIN),
        lo,
        trt.ElementWiseOperation.MAX,
    )
    return net.binary(
        net.binary(net.mul(out, rhs_out_scale), hi, trt.ElementWiseOperation.MIN),
        lo,
        trt.ElementWiseOperation.MAX,
    )


def _chunked_ssd(
    net: _Network,
    *,
    x: trt.ITensor,
    b: trt.ITensor,
    c: trt.ITensor,
    dt: trt.ITensor,
    a_values: np.ndarray,
    d_values: np.ndarray,
    state: trt.ITensor,
    causal_tril: trt.ITensor,
    strict_tril: trt.ITensor,
    num_heads: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Chunked FP32 Mamba-2 SSD using direct masked-cumsum segment sums and rescaled matmuls."""
    rows = net.row_count(net.shuffle(dt, transpose=(1, 0)))
    a_const = net.constant(np.asarray(a_values, dtype=np.float32).reshape(num_heads, 1))
    log_decay = net.mul(dt, a_const)
    log_decay = net.binary(log_decay, net.scalar(_LOG_DECAY_FLOOR, 2), trt.ElementWiseOperation.MAX)
    log_decay = net.binary(log_decay, net.scalar(0.0, 2), trt.ElementWiseOperation.MIN)

    axis1 = net.constant(np.array(1, dtype=np.int32))
    gamma = net.network.add_cumulative(
        log_decay, axis1, trt.CumulativeOperation.SUM, False, False
    ).get_output(0)
    gamma_rows = net.reshape(gamma, (num_heads, -1, 1))

    strict_mask = net.dynamic_slice(strict_tril, (0, 0, 0), (1, rows, rows))
    masked_decay = net.mul(net.reshape(log_decay, (num_heads, -1, 1)), strict_mask)
    segsum = net.network.add_cumulative(
        masked_decay, axis1, trt.CumulativeOperation.SUM, False, False
    ).get_output(0)
    segsum = net.binary(segsum, net.scalar(0.0, 3), trt.ElementWiseOperation.MIN)

    causal_bool = net.binary(
        net.dynamic_slice(causal_tril, (0, 0, 0), (1, rows, rows)),
        net.scalar(0.5, 3),
        trt.ElementWiseOperation.GREATER,
    )
    decay = net.network.add_select(
        causal_bool,
        net.network.add_unary(segsum, trt.UnaryOperation.EXP).get_output(0),
        net.scalar(0.0, 3),
    ).get_output(0)

    cb = _rescaled_matmul_3d(net, c, b, transpose_b=True)
    cb_masked = net.network.add_select(causal_bool, cb, net.scalar(0.0, 3)).get_output(0)
    cap_hi = net.scalar(1.0e30, 3)
    cap_lo = net.scalar(-1.0e30, 3)
    # Form dt * x without clipping dt so finite products like dt=1e16, x=1e-16 stay exact,
    # while bounding only truly overflowing dt * x products to [-1e30, 1e30].
    dt_3d = net.reshape(dt, (num_heads, -1, 1))
    dt_scale = net.binary(dt_3d, net.scalar(1.0, 3), trt.ElementWiseOperation.MAX)
    dt_unit = net.binary(dt_3d, dt_scale, trt.ElementWiseOperation.DIV)
    x_dt_unit = net.mul(x, dt_unit)
    limit = net.binary(cap_hi, dt_scale, trt.ElementWiseOperation.DIV)
    neg_limit = net.network.add_unary(limit, trt.UnaryOperation.NEG).get_output(0)
    dt_x = net.mul(
        net.binary(
            net.binary(x_dt_unit, limit, trt.ElementWiseOperation.MIN),
            neg_limit,
            trt.ElementWiseOperation.MAX,
        ),
        dt_scale,
    )

    scores = net.mul(decay, cb_masked)
    skip = net.constant(np.asarray(d_values, dtype=np.float32).reshape(num_heads, 1, 1))
    c_state = _rescaled_matmul_3d(net, c, state, transpose_b=True)
    state_out = net.mul(
        net.network.add_unary(gamma_rows, trt.UnaryOperation.EXP).get_output(0),
        c_state,
    )
    scores_x = _rescaled_matmul_3d(net, scores, dt_x)
    skip_x = net.binary(
        net.binary(net.mul(skip, x), cap_hi, trt.ElementWiseOperation.MIN),
        cap_lo,
        trt.ElementWiseOperation.MAX,
    )
    y = net.add(net.add(state_out, scores_x), skip_x)

    last = net.sub(rows, net.i64([1]))
    total = net.dynamic_slice(gamma, (0, last), (num_heads, 1))
    tail = net.reshape(
        net.dynamic_slice(segsum, (0, last, 0), (num_heads, 1, rows)), (num_heads, -1)
    )
    tail_decay = net.reshape(
        net.network.add_unary(tail, trt.UnaryOperation.EXP).get_output(0),
        (num_heads, -1, 1),
    )
    carried = net.mul(
        net.network.add_unary(net.reshape(total, (num_heads, 1, 1)), trt.UnaryOperation.EXP).get_output(0),
        net.binary(
            net.binary(state, cap_hi, trt.ElementWiseOperation.MIN),
            cap_lo,
            trt.ElementWiseOperation.MAX,
        ),
    )
    weighted_b = net.binary(
        net.binary(net.mul(b, tail_decay), cap_hi, trt.ElementWiseOperation.MIN),
        cap_lo,
        trt.ElementWiseOperation.MAX,
    )
    delta_state = _rescaled_matmul_3d(net, dt_x, weighted_b, transpose_a=True)
    final_state = net.binary(
        net.binary(net.add(carried, delta_state), cap_hi, trt.ElementWiseOperation.MIN),
        cap_lo,
        trt.ElementWiseOperation.MAX,
    )
    return y, final_state


def _mamba_mixer(
    net: _Network,
    cfg: Config,
    weights: dict,
    prefix: str,
    normed: trt.ITensor,
    conv_state: trt.ITensor,
    ssm_state: trt.ITensor,
    causal_tril: trt.ITensor,
    strict_tril: trt.ITensor,
    apply_dt_floor: trt.ITensor,
    layer: int,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    def project(tensor: trt.ITensor, stem: str) -> trt.ITensor:
        name = f"{prefix}mamba.{stem}.weight"
        return net.projection(tensor, weights[name], name, f"layer.{layer}.{stem}")

    rows = net.row_count(normed)
    projected = project(normed, "in_proj")

    d_inner = cfg.mamba_inner
    conv_dim = cfg.conv_dim
    n_heads = cfg.n_mamba_heads
    n_groups = cfg.mamba_ngroups
    d_state = cfg.mamba_d_state
    groups_state = n_groups * d_state

    gate = net.dynamic_slice(projected, (0, 0), (rows, d_inner))
    hbc = net.dynamic_slice(projected, (0, d_inner), (rows, conv_dim))
    dt_raw = net.dynamic_slice(projected, (0, d_inner + conv_dim), (rows, n_heads))

    hbc_act, present_conv = _short_conv_rows(
        net,
        hbc,
        conv_state,
        weights[prefix + "mamba.conv1d.weight"],
        weights[prefix + "mamba.conv1d.bias"],
        conv_dim,
        cfg.mamba_d_conv,
    )

    hidden_x = net.dynamic_slice(hbc_act, (0, 0), (rows, d_inner))
    b_raw = net.dynamic_slice(hbc_act, (0, d_inner), (rows, groups_state))
    c_raw = net.dynamic_slice(hbc_act, (0, d_inner + groups_state), (rows, groups_state))

    heads_per_group = n_heads // n_groups

    def _expand_groups(tensor: trt.ITensor) -> trt.ITensor:
        grouped = net.reshape(tensor, (-1, n_groups, 1, d_state))
        if heads_per_group > 1:
            tile = net.constant(np.ones((1, 1, heads_per_group, 1), dtype=np.float32))
            grouped = net.mul(grouped, tile)
        heads = net.reshape(grouped, (-1, n_heads, d_state))
        return net.shuffle(heads, transpose=(1, 0, 2))

    b_heads = _expand_groups(b_raw)
    c_heads = _expand_groups(c_raw)
    x_heads = net.shuffle(
        net.reshape(hidden_x, (-1, n_heads, cfg.mamba_headdim)), transpose=(1, 0, 2)
    )

    dt_bias = net.constant(_bf16_bits_to_f32(weights[prefix + "mamba.dt_bias"]).reshape(1, n_heads))
    dt_in = net.add(net.cast(dt_raw, trt.float32), dt_bias)
    dt = net.stable_softplus_fp32(dt_in)
    if cfg.time_step_min > 0.0:
        dt_floored = net.binary(dt, net.scalar(cfg.time_step_min, 2), trt.ElementWiseOperation.MAX)
        dt = net.network.add_select(apply_dt_floor, dt_floored, dt).get_output(0)

    a_log_f64 = _bf16_bits_to_f32(weights[prefix + "mamba.A_log"]).astype(np.float64)
    a_values = (-np.exp(a_log_f64)).astype(np.float32)
    if not np.all(np.isfinite(a_values)):
        raise ValueError(f"Non-finite exp(A_log) in {prefix}mamba.A_log")
    d_values = _bf16_bits_to_f32(weights[prefix + "mamba.D"])

    y_heads, present_ssm = _chunked_ssd(
        net,
        x=x_heads,
        b=b_heads,
        c=c_heads,
        dt=net.shuffle(dt, transpose=(1, 0)),
        a_values=a_values,
        d_values=d_values,
        state=ssm_state,
        causal_tril=causal_tril,
        strict_tril=strict_tril,
        num_heads=n_heads,
    )
    y_flat = net.shuffle(y_heads, transpose=(1, 0, 2), reshape=(-1, d_inner))
    gated = net.gated_group_rms_norm(
        y_flat,
        gate,
        weights[prefix + "mamba.norm.weight"],
        n_groups,
        d_inner // n_groups,
        1e-5,
    )
    out = project(gated, "out_proj")
    return out, present_conv, present_ssm


def _shared_transformer_layer(
    net: _Network,
    cfg: Config,
    shared_consts: dict[str, trt.ITensor],
    adapter_0: np.ndarray,
    adapter_1: np.ndarray,
    hidden: trt.ITensor,
    original_hidden: trt.ITensor,
    caches: tuple[trt.ITensor, trt.ITensor],
    io: dict,
    project,
) -> tuple[trt.ITensor, list[trt.ITensor]]:
    concat = net.network.add_concatenation([hidden, original_hidden])
    concat.axis = 1
    normed = net.rms_norm_const(concat.get_output(0), shared_consts["input_layernorm"], cfg.epsilon)

    query = _rows_to_heads(net, project(normed, "q_proj"), cfg.heads, cfg.head_dim)
    key = _rows_to_heads(net, project(normed, "k_proj"), cfg.kv_heads, cfg.head_dim)
    value = _rows_to_heads(net, project(normed, "v_proj"), cfg.kv_heads, cfg.head_dim)
    if cfg.use_mem_rope:
        query = _rope(net, query, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)
        key = _rope(net, key, io["rope_cos"], io["rope_sin"], io["rope_positions"], cfg.head_dim)

    updates = []
    for cache, rows in zip(caches, (key, value), strict=True):
        update = net.network.add_kv_cache_update(
            cache, rows, io["cache_write_indices"], trt.KVCacheMode.LINEAR
        )
        if update is None:
            raise RuntimeError("TensorRT could not add the Zamba2 KV-cache update")
        updates.append(update.get_output(0))

    keys, values = [_active_rows(net, cache, io["key_positions"]) for cache in updates]
    context = _attention(net, cfg, query, keys, values, io["masks"])
    attended = _heads_to_rows(net, context, cfg.query_width)
    attn_out = project(attended, "o_proj")

    ff_in = net.rms_norm_const(attn_out, shared_consts["pre_ff_layernorm"], cfg.epsilon)
    base_gate_up = project(ff_in, "gate_up_proj", trt.float32)
    adapter_mid = net.linear(ff_in, adapter_0, output_dtype=trt.float32)
    adapter_out = net.linear(adapter_mid, adapter_1, output_dtype=trt.float32)
    gate_up = net.add(base_gate_up, adapter_out)

    rows_count = net.row_count(gate_up)
    gate = net.dynamic_slice(gate_up, (0, 0), (rows_count, cfg.intermediate))
    up = net.dynamic_slice(gate_up, (0, cfg.intermediate), (rows_count, cfg.intermediate))
    geglu = net.mul(net.gelu_erf_fp32(gate), up)
    ff_out = project(geglu, "down_proj")
    return ff_out, updates


def _last_row(net: _Network, tensor: trt.ITensor, width: int) -> trt.ITensor:
    shape = net.network.add_shape(tensor).get_output(0)
    start = net.sub(shape, net.i64([1, width]))
    layer = net.network.add_slice(tensor, start=(0, 0), shape=(1, width), stride=(1, 1))
    layer.set_input(1, start)
    return layer.get_output(0)


def _rope_tables(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    import torch

    exponents = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / float(cfg.head_dim)
    inverse = 1.0 / (float(cfg.theta) ** exponents)
    angles = torch.arange(cfg.capacity, dtype=torch.float32)[:, None] * inverse[None, :]
    cos = angles.cos().to(torch.bfloat16).view(torch.uint16).numpy()
    sin = angles.sin().to(torch.bfloat16).view(torch.uint16).numpy()
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


def build_engine(cfg: Config, weights: dict, verbose: bool, quant=None) -> bytes:
    """Build the engine; ``quant`` (a ``quantization.QuantContext``) adds the FP8 projections."""
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    settings = builder.create_builder_config()
    settings.builder_optimization_level = 3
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
    is_cached_decode = network.add_input("is_cached_decode", trt.int32, (1,))
    # Apply time_step_min floor on chunk-scan prefill (is_cached_decode == 0), not cached decode (1).
    apply_dt_floor = net.reshape(
        net.binary(
            is_cached_decode,
            net.constant(np.array([0], dtype=np.int32)),
            trt.ElementWiseOperation.EQUAL,
        ),
        (1, 1),
    )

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
                raise RuntimeError(f"Invalid Zamba2 profile for {name}")
        profile.extra_memory_target = 0.0
        if settings.add_optimization_profile(profile) < 0:
            raise RuntimeError("Could not register the Zamba2 engine profile")

    io: dict = {
        "cache_write_indices": write_index,
        "key_positions": key_positions,
        "masks": _attention_masks(net, token, write_index, valid_length, key_positions),
    }
    if cfg.use_mem_rope:
        cos, sin = _rope_tables(cfg)
        io["rope_cos"] = net.constant(cos)
        io["rope_sin"] = net.constant(sin)
        io["rope_positions"] = net.reshape(position, (1, -1))

    # Create shared transformer weight constants once per unique block to avoid duplicating weights.
    shared_blocks: list[dict[str, trt.ITensor]] = []
    shared_names: list[dict[str, str]] = []
    for block_id in range(cfg.num_mem_blocks):
        owner = cfg.hybrid_layer_ids[block_id]
        st = f"model.layers.{owner}.shared_transformer."
        attention = {stem: f"{st}self_attn.{stem}.weight" for stem in ("q_proj", "k_proj", "v_proj", "o_proj")}
        mlp = {stem: f"{st}feed_forward.{stem}.weight" for stem in ("gate_up_proj", "down_proj")}
        shared_names.append({**attention, **mlp})
        shared_blocks.append(
            {
                "input_layernorm": net.constant(weights[st + "input_layernorm.weight"].reshape(1, -1)),
                "pre_ff_layernorm": net.constant(weights[st + "pre_ff_layernorm.weight"].reshape(1, -1)),
                "q_proj": net.constant(weights[st + "self_attn.q_proj.weight"]),
                "k_proj": net.constant(weights[st + "self_attn.k_proj.weight"]),
                "v_proj": net.constant(weights[st + "self_attn.v_proj.weight"]),
                "o_proj": net.constant(weights[st + "self_attn.o_proj.weight"]),
                "gate_up_proj": net.constant(weights[st + "feed_forward.gate_up_proj.weight"]),
                "down_proj": net.constant(weights[st + "feed_forward.down_proj.weight"]),
            }
        )

    causal_tril = net.constant(np.tril(np.ones((chunk, chunk), dtype=np.float32))[None])
    strict_tril = net.constant(np.tril(np.ones((chunk, chunk), dtype=np.float32), k=-1)[None])
    embed_const = net.constant(weights["model.embed_tokens.weight"])
    original_hidden = network.add_gather(embed_const, token, 0).get_output(0)
    hidden = original_hidden

    kv_shape = (1, cfg.kv_heads, cfg.capacity, cfg.head_dim)
    conv_shape = (cfg.conv_dim, cfg.mamba_d_conv)
    ssm_shape = (cfg.n_mamba_heads, cfg.mamba_headdim, cfg.mamba_d_state)

    hybrid_idx = 0
    for layer_idx, kind in enumerate(cfg.layers_block_type):
        residual = hidden
        if kind == "hybrid":
            block_id = hybrid_idx % cfg.num_mem_blocks
            owner = cfg.hybrid_layer_ids[block_id]
            adapter_prefix = (
                f"model.layers.{owner}.shared_transformer.feed_forward."
                f"gate_up_proj_adapter_list.{hybrid_idx}."
            )
            caches = (
                network.add_input(f"cache_k_{hybrid_idx}", net.dtype, kv_shape),
                network.add_input(f"cache_v_{hybrid_idx}", net.dtype, kv_shape),
            )

            def project(
                tensor,
                stem,
                output_dtype=None,
                consts=shared_blocks[block_id],
                names=shared_names[block_id],
                run=hybrid_idx,
            ):
                # Every run of a shared block reads the same weight with its own activation scale.
                return net.projection(
                    tensor,
                    weights[names[stem]],
                    names[stem],
                    f"hybrid.{run}.{stem}",
                    weight_const=consts[stem],
                    output_dtype=output_dtype,
                )

            ff_out, presents = _shared_transformer_layer(
                net,
                cfg,
                shared_blocks[block_id],
                weights[adapter_prefix + "0.weight"],
                weights[adapter_prefix + "1.weight"],
                hidden,
                original_hidden,
                caches,
                io,
                project,
            )
            for kv_name, present in zip(("k", "v"), presents, strict=True):
                present.name = f"present_{kv_name}_{hybrid_idx}"
                network.mark_output(present)
            hybrid_idx += 1

            linear_name = f"model.layers.{layer_idx}.linear.weight"
            transformer_hidden = net.projection(
                ff_out, weights[linear_name], linear_name, f"layer.{layer_idx}.linear"
            )
            mamba_in = net.cast(
                net.add(net.cast(hidden, trt.float32), net.cast(transformer_hidden, trt.float32)),
                net.dtype,
            )
            mamba_prefix = f"model.layers.{layer_idx}.mamba_decoder."
        else:
            mamba_in = hidden
            mamba_prefix = f"model.layers.{layer_idx}."

        normed = net.rms_norm(mamba_in, weights[mamba_prefix + "input_layernorm.weight"], cfg.epsilon)
        conv_in = network.add_input(f"conv_state_{layer_idx}", net.dtype, conv_shape)
        ssm_in = network.add_input(f"ssm_state_{layer_idx}", trt.float32, ssm_shape)
        mamba_out, present_conv, present_ssm = _mamba_mixer(
            net,
            cfg,
            weights,
            mamba_prefix,
            normed,
            conv_in,
            ssm_in,
            causal_tril,
            strict_tril,
            apply_dt_floor,
            layer_idx,
        )
        present_conv.name = f"present_conv_{layer_idx}"
        network.mark_output(present_conv)
        present_ssm.name = f"present_ssm_{layer_idx}"
        network.mark_output(present_ssm)

        hidden = net.cast(
            net.add(net.cast(residual, trt.float32), net.cast(mamba_out, trt.float32)),
            net.dtype,
        )

    final_hidden = net.rms_norm(
        _last_row(net, hidden, cfg.width),
        weights["model.final_layernorm.weight"],
        cfg.epsilon,
    )
    lm_head_const = embed_const if cfg.tie_word_embeddings else net.constant(weights["lm_head.weight"])
    logits = net.linear_const_fp32(final_hidden, lm_head_const, output_dtype=trt.float32)
    logits.name = "logits"
    network.mark_output(logits)

    plan = builder.build_serialized_network(network, settings)
    if plan is None:
        raise RuntimeError("Zamba2 TensorRT engine build failed")
    return bytes(plan)
