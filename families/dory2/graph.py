# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed TensorRT graphs for Dory2.0's three modular dual-profile engines."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16
from .config import FULL_ATTENTION, LINEAR_ATTENTION, Dory2Config
from .native_kernels import add_gdp_forward


_EW = trt.ElementWiseOperation
_U = trt.UnaryOperation
_F32 = trt.float32
_BF16 = trt.bfloat16
_I32 = trt.int32
_I64 = trt.int64
_NONE = trt.MatrixOperation.NONE
_TRANSPOSE = trt.MatrixOperation.TRANSPOSE


@dataclass(frozen=True)
class LayerConditioningTable:
    scale: np.ndarray
    shift: np.ndarray
    gate: np.ndarray
    adapter_gate: np.ndarray | None


@dataclass(frozen=True)
class LoopTables:
    seam_entry_scale: np.ndarray
    seam_entry_shift: np.ndarray
    seam_input_mix: np.ndarray | None
    seam_exit_gate: np.ndarray
    base_alpha: np.ndarray
    recurrent_layers: dict[int, LayerConditioningTable]
    output_layers: dict[int, LayerConditioningTable]


def _bf16_round(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr.astype(BF16))


def _bf16_linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Compute a small conditioning linear layer matching BF16 PyTorch semantics."""
    xf = x.astype(BF16).astype(np.float32)
    wf = weight.astype(BF16).astype(np.float32)
    bf = bias.astype(BF16).astype(np.float32)
    return _bf16_round(xf @ wf.T + bf)


def _silu_bf16(x: np.ndarray) -> np.ndarray:
    xf = x.astype(BF16).astype(np.float32)
    return _bf16_round(xf / (1.0 + np.exp(-xf)))


def _softplus_bf16(x: np.ndarray) -> np.ndarray:
    xf = x.astype(BF16).astype(np.float32)
    sp = np.where(xf > 20.0, xf, np.log1p(np.exp(np.minimum(xf, 20.0))))
    return _bf16_round(sp)


def _sinusoidal(values: np.ndarray, dim: int) -> np.ndarray:
    half = dim // 2
    freqs = np.exp(-math.log(100.0) * np.arange(half, dtype=np.float32) / float(half))
    args = values[:, None].astype(np.float32) * freqs[None, :] * 100.0
    return np.concatenate([np.cos(args), np.sin(args)], axis=-1).astype(np.float32)


def precompute_loop_tables(cfg: Dory2Config, weights: dict[str, np.ndarray]) -> LoopTables:
    """Precompute loop-conditioning modulation vectors for every valid (num_loops, loop).

    Recurrent table row index for ``(num_loops, loop)`` with ``1 <= num_loops <= n_recurrent_loops``
    and ``0 <= loop < num_loops`` is ``num_loops * (num_loops - 1) // 2 + loop``.
    Output table row index for ``num_loops`` is ``num_loops - 1``.
    """
    max_loops = cfg.n_recurrent_loops
    cond_max = cfg.loop_conditioning_max_loops
    cond_dim = cfg.loop_conditioning_hidden_size

    rec_progress: list[float] = []
    rec_budget: list[float] = []
    rec_is_first: list[bool] = []
    out_progress: list[float] = []
    out_budget: list[float] = []

    for num_loops in range(1, max_loops + 1):
        budget = min(num_loops, cond_max) / float(cond_max)
        for loop in range(num_loops):
            rec_progress.append((loop + 1) / float(num_loops))
            rec_budget.append(budget)
            rec_is_first.append(loop == 0)
        out_progress.append(1.0)
        out_budget.append(budget)

    def run_conditioner(progress: list[float], budget: list[float]) -> np.ndarray:
        emb = np.concatenate(
            [
                _sinusoidal(np.array(progress, dtype=np.float32), cond_dim),
                _sinusoidal(np.array(budget, dtype=np.float32), cond_dim),
            ],
            axis=-1,
        )
        h0 = _bf16_linear(
            emb,
            weights["model.loop_conditioner.mlp.0.weight"],
            weights["model.loop_conditioner.mlp.0.bias"],
        )
        h1 = _silu_bf16(h0)
        return _bf16_linear(
            h1,
            weights["model.loop_conditioner.mlp.2.weight"],
            weights["model.loop_conditioner.mlp.2.bias"],
        )

    rec_conds = run_conditioner(rec_progress, rec_budget)
    out_conds = run_conditioner(out_progress, out_budget)

    seam_entry_scale = _bf16_round(
        1.0
        + _bf16_linear(
            rec_conds,
            weights["model.loop_seam.entry_gamma.weight"],
            weights["model.loop_seam.entry_gamma.bias"],
        ).astype(np.float32)
    )
    seam_entry_shift = _bf16_linear(
        rec_conds,
        weights["model.loop_seam.entry_beta.weight"],
        weights["model.loop_seam.entry_beta.bias"],
    )
    seam_input_mix = (
        _bf16_linear(
            rec_conds,
            weights["model.loop_seam.input_mix.weight"],
            weights["model.loop_seam.input_mix.bias"],
        )
        if cfg.loop_input_mixing
        else None
    )
    exit_bias = np.array([1.0 if first else 0.0 for first in rec_is_first], dtype=np.float32)[:, None]
    seam_exit_gate = _bf16_round(
        exit_bias
        + _bf16_linear(
            rec_conds,
            weights["model.loop_seam.exit_gate.weight"],
            weights["model.loop_seam.exit_gate.bias"],
        ).astype(np.float32)
    )
    base_alpha = _softplus_bf16(weights["model.state_update.base_alpha_raw"])

    def build_layer_table(layer_idx: int, conds: np.ndarray) -> LayerConditioningTable:
        p = f"model.layers.{layer_idx}.loop_conditioning"
        scale = _bf16_round(
            1.0 + _bf16_linear(conds, weights[f"{p}.gamma_head.weight"], weights[f"{p}.gamma_head.bias"]).astype(np.float32)
        )
        shift = _bf16_linear(conds, weights[f"{p}.beta_head.weight"], weights[f"{p}.beta_head.bias"])
        gate = _bf16_round(
            1.0 + _bf16_linear(conds, weights[f"{p}.gate_head.weight"], weights[f"{p}.gate_head.bias"]).astype(np.float32)
        )
        adapter_gate = (
            _bf16_linear(conds, weights[f"{p}.adapter_gate.weight"], weights[f"{p}.adapter_gate.bias"])
            if cfg.loop_adapter_rank > 0
            else None
        )
        return LayerConditioningTable(scale=scale, shift=shift, gate=gate, adapter_gate=adapter_gate)

    recurrent_layers = {i: build_layer_table(i, rec_conds) for i in cfg.recurrent_layer_range}
    output_layers = {i: build_layer_table(i, out_conds) for i in cfg.output_layer_range}

    return LoopTables(
        seam_entry_scale=seam_entry_scale,
        seam_entry_shift=seam_entry_shift,
        seam_input_mix=seam_input_mix,
        seam_exit_gate=seam_exit_gate,
        base_alpha=base_alpha,
        recurrent_layers=recurrent_layers,
        output_layers=output_layers,
    )


class Graph:
    def __init__(self, network: trt.INetworkDefinition, quant=None) -> None:
        self.net = network
        self.constants: list[np.ndarray] = []
        self.quant = quant

    def const(self, values: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.ascontiguousarray(values)
        self.constants.append(array)
        if array.dtype == BF16:
            weights = trt.Weights(_BF16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.net.add_constant(array.shape if shape is None else shape, weights).get_output(0)

    def scalar(self, value: float, rank: int) -> trt.ITensor:
        return self.const(np.full((1,) * rank, value, dtype=np.float32))

    def cast(self, tensor: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return tensor if tensor.dtype == dtype else self.net.add_cast(tensor, dtype).get_output(0)

    def ew(self, lhs: trt.ITensor, rhs: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(lhs, rhs, op).get_output(0)

    def unary(self, tensor: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(tensor, op).get_output(0)

    def reshape(
        self,
        tensor: trt.ITensor,
        shape: tuple[int, ...],
        transpose: tuple[int, ...] | None = None,
    ) -> trt.ITensor:
        layer = self.net.add_shuffle(tensor)
        if transpose is not None:
            layer.first_transpose = transpose
        layer.reshape_dims = shape
        return layer.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def mm(
        self,
        lhs: trt.ITensor,
        rhs: trt.ITensor,
        rhs_op: trt.MatrixOperation = _NONE,
    ) -> trt.ITensor:
        return self.net.add_matrix_multiply(lhs, _NONE, rhs, rhs_op).get_output(0)

    def linear(
        self,
        x: trt.ITensor,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> trt.ITensor:
        out = self.mm(x, self.const(weight), _TRANSPOSE)
        if bias is not None:
            out = self.ew(out, self.const(bias, (1, bias.shape[0])), _EW.SUM)
        return out

    def projection(
        self, x: trt.ITensor, weights: dict[str, np.ndarray], module: str
    ) -> trt.ITensor:
        """A checkpoint projection ``module``: an FP8 GEMM when the recipe quantizes it."""
        weight = weights[f"{module}.weight"]
        if self.quant is not None and self.quant.quantized(module):
            return self.quant.linear(self.net, x, weight, module)
        return self.linear(x, weight)

    def gather_row(self, table: np.ndarray, row_idx: trt.ITensor) -> trt.ITensor:
        return self.net.add_gather(self.const(table), row_idx, 0).get_output(0)

    def reduce(
        self,
        x: trt.ITensor,
        op: trt.ReduceOperation,
        axis: int,
        keep_dims: bool = True,
    ) -> trt.ITensor:
        return self.net.add_reduce(x, op, 1 << axis, keep_dims).get_output(0)

    def rms_norm(self, x: trt.ITensor, gamma: np.ndarray, eps: float) -> trt.ITensor:
        """Dory2RMSNorm: FP32 normalize, cast to BF16, then multiply by BF16 weight."""
        rank = len(x.shape)
        xf = self.cast(x, _F32)
        maximum = self.reduce(self.unary(xf, _U.ABS), trt.ReduceOperation.MAX, rank - 1)
        scale = self.ew(maximum, self.scalar(1.0, rank), _EW.MAX)
        scaled = self.ew(xf, scale, _EW.DIV)
        mean_sq = self.reduce(self.ew(scaled, scaled, _EW.PROD), trt.ReduceOperation.AVG, rank - 1)
        root_eps = self.ew(self.scalar(math.sqrt(eps), rank), scale, _EW.DIV)
        denom = self.unary(self.ew(mean_sq, self.ew(root_eps, root_eps, _EW.PROD), _EW.SUM), _U.SQRT)
        normalized = self.cast(self.ew(scaled, denom, _EW.DIV), x.dtype)
        weight_shape = (1,) * (rank - 1) + gamma.shape
        return self.ew(normalized, self.const(gamma, weight_shape), _EW.PROD)

    def output(self, name: str, tensor: trt.ITensor) -> None:
        tensor.name = name
        self.net.mark_output(tensor)


def _native_kv_attention_masks(
    g: Graph,
    query_len_1d: trt.ITensor,
    cache_write_idx: trt.ITensor,
    kv_len: trt.ITensor,
    max_cache: int,
) -> tuple[trt.ITensor, trt.ITensor]:
    """Build BOOL causal attention [1, 1, T, C] and active-prefix [1, 1, C, 1] masks."""
    net = g.net
    zero_i32 = g.const(np.array(0, dtype=np.int32), ())
    one_i32 = g.const(np.array([1], dtype=np.int32), (1,))
    query_iota = net.add_fill((1,), trt.FillOperation.LINSPACE, _I32)
    query_iota.set_input(0, query_len_1d)
    query_iota.set_input(1, zero_i32)
    query_iota.set_input(2, one_i32)
    query_positions = g.ew(query_iota.get_output(0), cache_write_idx, _EW.SUM)
    query_limits = g.ew(query_positions, one_i32, _EW.SUM)
    one_i64 = g.const(np.array([1], dtype=np.int64), (1,))
    qlim_shape = g.concat([query_len_1d, one_i64], 0)
    qlim_2d = net.add_shuffle(query_limits)
    qlim_2d.set_input(1, qlim_shape)

    key_positions = g.const(np.arange(max_cache, dtype=np.int32).reshape(1, max_cache))
    active_len = g.reshape(kv_len, (1, 1))
    causal = g.ew(key_positions, qlim_2d.get_output(0), _EW.LESS)
    active = g.ew(key_positions, active_len, _EW.LESS)
    valid = g.ew(causal, active, _EW.AND)

    valid_shape = net.add_shape(valid).get_output(0)
    leading_ones = g.const(np.array([1, 1], dtype=np.int64), (2,))
    mask_shape = g.concat([leading_ones, valid_shape], 0)
    attn_mask = net.add_shuffle(valid)
    attn_mask.set_input(1, mask_shape)
    active_prefix = g.reshape(active, (1, 1, max_cache, 1))
    return attn_mask.get_output(0), active_prefix


def _attention_dynamic(
    g: Graph,
    cfg: Dory2Config,
    weights: dict[str, np.ndarray],
    prefix: str,
    hidden: trt.ITensor,
    cache_k: trt.ITensor,
    cache_v: trt.ITensor,
    cache_write_idx: trt.ITensor,
    attn_mask: trt.ITensor,
    active_prefix: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """NoPE GQA attention with native TensorRT KV cache update and compact KV heads."""

    def project(tensor: trt.ITensor, name: str) -> trt.ITensor:
        return g.projection(tensor, weights, f"{prefix}.{name}")

    def heads_4d(tensor: trt.ITensor, num_heads: int) -> trt.ITensor:
        layer = g.net.add_shuffle(tensor)
        layer.reshape_dims = (1, -1, num_heads, cfg.head_dim)
        layer.second_transpose = (0, 2, 1, 3)
        return layer.get_output(0)

    q_4d = heads_4d(project(hidden, "q_proj"), cfg.num_attention_heads)
    k_4d = heads_4d(project(hidden, "k_proj"), cfg.num_key_value_heads)
    v_4d = heads_4d(project(hidden, "v_proj"), cfg.num_key_value_heads)

    update_k = g.net.add_kv_cache_update(cache_k, k_4d, cache_write_idx, trt.KVCacheMode.LINEAR)
    update_v = g.net.add_kv_cache_update(cache_v, v_4d, cache_write_idx, trt.KVCacheMode.LINEAR)
    if update_k is None or update_v is None:
        raise RuntimeError("Dory2: TensorRT failed to create KV cache update layers")
    cache_k_out = update_k.get_output(0)
    cache_v_out = update_v.get_output(0)

    zero_bf16 = g.cast(g.scalar(0.0, 4), _BF16)
    safe_k = g.net.add_select(active_prefix, cache_k_out, zero_bf16).get_output(0)
    safe_v = g.net.add_select(active_prefix, cache_v_out, zero_bf16).get_output(0)

    # Keep score scaling, causal masking, softmax, and value weighting in FP32 so BF16 Q is not
    # pre-quantized after scaling before the attention dot product.
    groups = cfg.num_attention_heads // cfg.num_key_value_heads
    q_5d = g.cast(g.reshape(q_4d, (1, cfg.num_key_value_heads, groups, -1, cfg.head_dim)), _F32)
    k_5d = g.cast(g.reshape(safe_k, (1, cfg.num_key_value_heads, 1, -1, cfg.head_dim)), _F32)
    v_5d = g.cast(g.reshape(safe_v, (1, cfg.num_key_value_heads, 1, -1, cfg.head_dim)), _F32)
    scores = g.ew(
        g.mm(q_5d, k_5d, _TRANSPOSE), g.scalar(1.0 / math.sqrt(cfg.head_dim), 5), _EW.PROD
    )
    mask_5d = g.reshape(attn_mask, (1, 1, 1, -1, cache_k_out.shape[2]))
    masked = g.net.add_select(mask_5d, scores, g.scalar(-1.0e30, 5)).get_output(0)
    softmax = g.net.add_softmax(masked)
    softmax.axes = 1 << 4
    attended = g.cast(g.mm(softmax.get_output(0), v_5d), _BF16)
    mixed = g.reshape(attended, (-1, cfg.q_width), (0, 3, 1, 2, 4))
    return project(mixed, "o_proj"), cache_k_out, cache_v_out


def _linear_attention_dynamic(
    g: Graph,
    cfg: Dory2Config,
    weights: dict[str, np.ndarray],
    prefix: str,
    hidden: trt.ITensor,
    conv: trt.ITensor,
    state: trt.ITensor,
    max_chunk: int,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """Gated DeltaProduct mixer backed by the family's TVM-FFI BYOK CUDA kernel."""

    def weight(name: str) -> np.ndarray:
        return weights[f"{prefix}.{name}"]

    gate = g.projection(hidden, weights, f"{prefix}.z_proj")
    v_raw = g.projection(hidden, weights, f"{prefix}.v_proj")
    k_raw = g.projection(hidden, weights, f"{prefix}.k_proj")
    q_raw = g.projection(hidden, weights, f"{prefix}.q_proj")
    mixed = g.concat([v_raw, k_raw, q_raw], 1)
    b_raw = g.linear(hidden, weight("b_proj.weight"))
    a_raw = g.linear(hidden, weight("a_proj.weight"))

    # Checkpoint conv1d.weight is [conv_width, 1, kernel_size]; transpose to [kernel_size, conv_width].
    conv_w = g.const(np.ascontiguousarray(weight("conv1d.weight")[:, 0, :].T))
    a_log = g.const(np.ascontiguousarray(weight("A_log").astype(np.float32)))
    dt_bias = g.const(np.ascontiguousarray(weight("dt_bias").astype(np.float32)))
    norm_w = g.const(np.ascontiguousarray(weight("norm.weight").astype(np.float32)))

    gated, conv_out, state_out = add_gdp_forward(
        g.net,
        mixed=mixed,
        gate=gate,
        a_raw=a_raw,
        b_raw=b_raw,
        conv_state_in=conv,
        conv_w=conv_w,
        a_log=a_log,
        dt_bias=dt_bias,
        norm_w=norm_w,
        state_in=state,
        num_key_heads=cfg.linear_num_key_heads,
        num_value_heads=cfg.linear_num_value_heads,
        key_dim=cfg.linear_key_head_dim,
        value_dim=cfg.linear_value_head_dim,
        kernel_size=cfg.linear_conv_kernel_dim,
        num_householder=cfg.linear_num_householder,
        max_tokens=max_chunk,
        norm_eps=cfg.rms_norm_eps,
    )
    return g.projection(gated, weights, f"{prefix}.out_proj"), conv_out, state_out


def _mlp(g: Graph, weights: dict[str, np.ndarray], prefix: str, hidden: trt.ITensor) -> trt.ITensor:
    """Squared-ReLU MLP: down_proj(relu(up_proj(x)) ** 2)."""
    up = g.projection(hidden, weights, f"{prefix}.up_proj")
    act = g.net.add_activation(up, trt.ActivationType.RELU).get_output(0)
    squared = g.ew(act, act, _EW.PROD)
    return g.projection(squared, weights, f"{prefix}.down_proj")


def _run_segment(
    g: Graph,
    cfg: Dory2Config,
    weights: dict[str, np.ndarray],
    layer_range: range,
    hidden: trt.ITensor,
    max_cache: int,
    max_chunk: int,
    cache_write_idx: trt.ITensor | None,
    attn_mask: trt.ITensor | None,
    active_prefix: trt.ITensor | None,
    cond_row: trt.ITensor | None,
    layer_tables: dict[int, LayerConditioningTable] | None,
) -> trt.ITensor:
    kv_shape = (1, cfg.num_key_value_heads, max_cache, cfg.head_dim)
    conv_shape = (cfg.linear_conv_kernel_dim - 1, cfg.conv_width)

    for layer in layer_range:
        kind = cfg.layer_types[layer]
        prefix = f"model.layers.{layer}"
        normed = g.rms_norm(hidden, weights[f"{prefix}.norm.weight"], cfg.rms_norm_eps)
        gate = None
        if cond_row is not None and layer_tables is not None:
            table = layer_tables[layer]
            scale = g.gather_row(table.scale, cond_row)
            shift = g.gather_row(table.shift, cond_row)
            normed = g.ew(g.ew(scale, normed, _EW.PROD), shift, _EW.SUM)
            if table.adapter_gate is not None:
                ag = g.gather_row(table.adapter_gate, cond_row)
                down = g.linear(normed, weights[f"{prefix}.loop_conditioning.down_proj.weight"])
                adapted = g.linear(
                    g.ew(ag, down, _EW.PROD),
                    weights[f"{prefix}.loop_conditioning.up_proj.weight"],
                )
                normed = g.ew(normed, adapted, _EW.SUM)
            gate = g.gather_row(table.gate, cond_row)

        if kind == FULL_ATTENTION:
            assert cache_write_idx is not None and attn_mask is not None and active_prefix is not None
            k = g.net.add_input(f"cache_k_{layer}", _BF16, kv_shape)
            v = g.net.add_input(f"cache_v_{layer}", _BF16, kv_shape)
            mixed, k_out, v_out = _attention_dynamic(
                g,
                cfg,
                weights,
                f"{prefix}.mixer",
                normed,
                k,
                v,
                cache_write_idx,
                attn_mask,
                active_prefix,
            )
            g.output(f"cache_k_out_{layer}", k_out)
            g.output(f"cache_v_out_{layer}", v_out)
        elif kind == LINEAR_ATTENTION:
            conv = g.net.add_input(f"cache_conv_{layer}", _BF16, conv_shape)
            state = g.net.add_input(f"cache_state_{layer}", _F32, cfg.recurrent_shape)
            mixed, conv_out, state_out = _linear_attention_dynamic(
                g, cfg, weights, f"{prefix}.mixer", normed, conv, state, max_chunk
            )
            g.output(f"present_conv_{layer}", conv_out)
            g.output(f"present_state_{layer}", state_out)
        else:
            mixed = _mlp(g, weights, f"{prefix}.mixer", normed)

        if gate is not None:
            mixed = g.ew(mixed, gate, _EW.PROD)
        hidden = g.ew(hidden, mixed, _EW.SUM)
    return hidden


def _has_full_attention(cfg: Dory2Config, layer_range: range) -> bool:
    return any(cfg.layer_types[layer] == FULL_ATTENTION for layer in layer_range)


def _seq_len_from_2d(g: Graph, tensor: trt.ITensor) -> trt.ITensor:
    shape = g.net.add_shape(tensor).get_output(0)
    return g.net.add_slice(shape, (0,), (1,), (1,)).get_output(0)


def define_input_network(
    network: trt.INetworkDefinition,
    cfg: Dory2Config,
    weights: dict[str, np.ndarray],
    max_cache: int,
    max_chunk: int,
    quant=None,
) -> Graph:
    """Build the input block network: embed_tokens + layers 0..n_input_layers-1."""
    g = Graph(network, quant)
    token = network.add_input("token_id", _I32, (-1,))
    has_attn = _has_full_attention(cfg, cfg.input_layer_range)
    cache_write_idx = network.add_input("cache_write_idx", _I32, (1,)) if has_attn else None
    kv_len = network.add_input("kv_len", _I32, (1,)) if has_attn else None
    hidden = network.add_gather(g.const(weights["model.embed_tokens.weight"]), token, 0).get_output(0)

    attn_mask = None
    active_prefix = None
    if has_attn:
        assert cache_write_idx is not None and kv_len is not None
        query_len_1d = network.add_shape(token).get_output(0)
        attn_mask, active_prefix = _native_kv_attention_masks(
            g, query_len_1d, cache_write_idx, kv_len, max_cache
        )

    input_h = _run_segment(
        g,
        cfg,
        weights,
        cfg.input_layer_range,
        hidden,
        max_cache,
        max_chunk,
        cache_write_idx,
        attn_mask,
        active_prefix,
        cond_row=None,
        layer_tables=None,
    )
    g.output("input_h", input_h)
    return g


def define_recurrent_network(
    network: trt.INetworkDefinition,
    cfg: Dory2Config,
    weights: dict[str, np.ndarray],
    max_cache: int,
    max_chunk: int,
    tables: LoopTables,
    quant=None,
) -> Graph:
    """Build the shared recurrent-loop network executed 1..n_recurrent_loops times per step."""
    g = Graph(network, quant)
    state = network.add_input("state", _BF16, (-1, cfg.hidden_size))
    input_h = network.add_input("input_h", _BF16, (-1, cfg.hidden_size))
    cond_row = network.add_input("cond_row", _I32, (1,))
    is_reentry = network.add_input("is_reentry", _I32, (1,))

    has_attn = _has_full_attention(cfg, cfg.recurrent_layer_range)
    cache_write_idx = network.add_input("cache_write_idx", _I32, (1,)) if has_attn else None
    kv_len = network.add_input("kv_len", _I32, (1,)) if has_attn else None

    attn_mask = None
    active_prefix = None
    if has_attn:
        assert cache_write_idx is not None and kv_len is not None
        query_len_1d = _seq_len_from_2d(g, state)
        attn_mask, active_prefix = _native_kv_attention_masks(
            g, query_len_1d, cache_write_idx, kv_len, max_cache
        )

    loop_input = g.ew(state, input_h, _EW.SUM)

    normed_entry = g.rms_norm(
        loop_input, weights["model.loop_seam.entry_norm.weight"], cfg.rms_norm_eps
    )
    entry_scale = g.gather_row(tables.seam_entry_scale, cond_row)
    entry_shift = g.gather_row(tables.seam_entry_shift, cond_row)
    seam_entry = g.ew(g.ew(entry_scale, normed_entry, _EW.PROD), entry_shift, _EW.SUM)
    if tables.seam_input_mix is not None:
        input_mix = g.gather_row(tables.seam_input_mix, cond_row)
        seam_entry = g.ew(seam_entry, g.ew(input_mix, input_h, _EW.PROD), _EW.SUM)

    zero_i32 = g.const(np.array([0], dtype=np.int32), (1,))
    reentry_bool = g.reshape(g.ew(is_reentry, zero_i32, _EW.GREATER), (1, 1))
    x = network.add_select(reentry_bool, seam_entry, loop_input).get_output(0)

    x = _run_segment(
        g,
        cfg,
        weights,
        cfg.recurrent_layer_range,
        x,
        max_cache,
        max_chunk,
        cache_write_idx,
        attn_mask,
        active_prefix,
        cond_row=cond_row,
        layer_tables=tables.recurrent_layers,
    )

    # Dory2StateUpdate: state + sigmoid(proj(loop_input)) * softplus(base_alpha_raw) * (x - state)
    proj = g.linear(
        loop_input,
        weights["model.state_update.proj.weight"],
        weights["model.state_update.proj.bias"],
    )
    sig = g.cast(
        network.add_activation(g.cast(proj, _F32), trt.ActivationType.SIGMOID).get_output(0),
        _BF16,
    )
    step = g.ew(sig, g.const(tables.base_alpha, (1, cfg.hidden_size)), _EW.PROD)
    updated = g.ew(state, g.ew(step, g.ew(x, state, _EW.SUB), _EW.PROD), _EW.SUM)

    # Dory2LoopSeam.exit: state + exit_gate * (updated - state)
    exit_gate = g.gather_row(tables.seam_exit_gate, cond_row)
    new_state = g.ew(state, g.ew(exit_gate, g.ew(updated, state, _EW.SUB), _EW.PROD), _EW.SUM)
    g.output("new_state", new_state)
    return g


def define_output_network(
    network: trt.INetworkDefinition,
    cfg: Dory2Config,
    weights: dict[str, np.ndarray],
    max_cache: int,
    max_chunk: int,
    tables: LoopTables,
    quant=None,
) -> Graph:
    """Build the output block network: output layers + final RMSNorm + last-token LM head."""
    g = Graph(network, quant)
    state = network.add_input("state", _BF16, (-1, cfg.hidden_size))
    cond_row = network.add_input("cond_row", _I32, (1,))

    has_attn = _has_full_attention(cfg, cfg.output_layer_range)
    cache_write_idx = network.add_input("cache_write_idx", _I32, (1,)) if has_attn else None
    kv_len = network.add_input("kv_len", _I32, (1,)) if has_attn else None

    query_len_1d = _seq_len_from_2d(g, state)
    attn_mask = None
    active_prefix = None
    if has_attn:
        assert cache_write_idx is not None and kv_len is not None
        attn_mask, active_prefix = _native_kv_attention_masks(
            g, query_len_1d, cache_write_idx, kv_len, max_cache
        )

    hidden = _run_segment(
        g,
        cfg,
        weights,
        cfg.output_layer_range,
        state,
        max_cache,
        max_chunk,
        cache_write_idx,
        attn_mask,
        active_prefix,
        cond_row=cond_row,
        layer_tables=tables.output_layers,
    )

    last_idx = g.ew(g.cast(query_len_1d, _I32), g.const(np.array([1], dtype=np.int32)), _EW.SUB)
    last_hidden = network.add_gather(hidden, last_idx, 0).get_output(0)
    final = g.rms_norm(last_hidden, weights["model.norm_f.weight"], cfg.rms_norm_eps)
    g.output("logits", g.cast(g.linear(final, weights["lm_head.weight"]), _F32))
    return g
