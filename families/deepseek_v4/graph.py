# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strongly typed single-token multi-stage TensorRT graph for DeepSeek-V4."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .checkpoint import BF16, DeepseekV4Checkpoint, MXFP4ExpertStack
from .config import (
    COMPRESSED_SPARSE_ATTENTION,
    HASH_MOE,
    HEAVILY_COMPRESSED_ATTENTION,
    DeepseekV4Config,
    RopeConfig,
)
from .quantization import (
    BlockFP8Weight,
    block_fp8_weight_bf16,
    e2m1_byte_lut,
    e8m0_scale_lut,
    gather_mxfp4_experts_bf16,
    linear_bf16_or_fp8,
    make_runtime_one,
)

_NONE = trt.MatrixOperation.NONE
_TRANS = trt.MatrixOperation.TRANSPOSE
_EW = trt.ElementWiseOperation


def layer_name(stem: str, layer: int) -> str:
    return f"{stem}_{layer}"


def compute_rope_tables(
    rope: RopeConfig, rope_dim: int, max_seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute [max_seq_len, rope_dim // 2] BF16 cos/sin tables matching DeepseekV4RotaryEmbedding."""
    inv_freq = 1.0 / (rope.rope_theta ** (np.arange(0, rope_dim, 2, dtype=np.float64) / rope_dim))
    if rope.rope_type == "yarn":
        orig = float(rope.original_max_position_embeddings)

        def _corr_dim(rot: float) -> float:
            return (
                rope_dim
                * (math.log(orig) - math.log(rot) - math.log(2.0 * math.pi))
                / (2.0 * math.log(rope.rope_theta))
            )

        low = max(math.floor(_corr_dim(rope.beta_fast)), 0)
        high = min(math.ceil(_corr_dim(rope.beta_slow)), rope_dim - 1)
        if low == high:
            high_f = float(high) + 0.001
        else:
            high_f = float(high)
        ramp = np.clip((np.arange(rope_dim // 2, dtype=np.float64) - low) / (high_f - low), 0.0, 1.0)
        smooth = 1.0 - ramp
        inv_freq = (inv_freq / rope.factor) * (1.0 - smooth) + inv_freq * smooth
    inv_f32 = inv_freq.astype(np.float32)
    positions = np.arange(max_seq_len, dtype=np.float32)[:, None]
    freqs = positions * inv_f32[None, :]
    cos = (np.cos(freqs) * np.float32(rope.attention_factor)).astype(BF16)
    sin = (np.sin(freqs) * np.float32(rope.attention_factor)).astype(BF16)
    return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


class _Graph:
    """TensorRT network wrapper keeping host buffers alive until serialization completes."""

    def __init__(self, network: trt.INetworkDefinition) -> None:
        self.net = network
        self._keep: list[np.ndarray] = []

    def const(self, array: np.ndarray, shape: tuple[int, ...] | None = None) -> trt.ITensor:
        array = np.ascontiguousarray(array)
        shape = tuple(array.shape) if shape is None else shape
        self._keep.append(array)
        if array.dtype == BF16:
            weights = trt.Weights(trt.bfloat16, array.ctypes.data, array.size)
        else:
            weights = trt.Weights(array)
        return self.net.add_constant(shape, weights).get_output(0)

    def scalar(self, value: float, rank: int, dtype: trt.DataType = trt.float32) -> trt.ITensor:
        t = self.const(np.full((1,) * rank, value, dtype=np.float32))
        return self.cast(t, dtype)

    def cast(self, x: trt.ITensor, dtype: trt.DataType) -> trt.ITensor:
        return x if x.dtype == dtype else self.net.add_cast(x, dtype).get_output(0)

    def ew(self, a: trt.ITensor, b: trt.ITensor, op: trt.ElementWiseOperation) -> trt.ITensor:
        return self.net.add_elementwise(a, b, op).get_output(0)

    def unary(self, x: trt.ITensor, op: trt.UnaryOperation) -> trt.ITensor:
        return self.net.add_unary(x, op).get_output(0)

    def reshape(self, x: trt.ITensor, dims: tuple[int, ...]) -> trt.ITensor:
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = dims
        return layer.get_output(0)

    def transpose(self, x: trt.ITensor, perm: list[int]) -> trt.ITensor:
        layer = self.net.add_shuffle(x)
        layer.first_transpose = trt.Permutation(perm)
        return layer.get_output(0)

    def concat(self, tensors: list[trt.ITensor], axis: int) -> trt.ITensor:
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def reduce(self, x: trt.ITensor, op: trt.ReduceOperation, axis: int, keep: bool) -> trt.ITensor:
        return self.net.add_reduce(x, op, 1 << axis, keep).get_output(0)

    def softmax(self, x: trt.ITensor, axis: int) -> trt.ITensor:
        layer = self.net.add_softmax(x)
        layer.axes = 1 << axis
        return layer.get_output(0)

    def sigmoid(self, x: trt.ITensor) -> trt.ITensor:
        return self.net.add_activation(x, trt.ActivationType.SIGMOID).get_output(0)

    def relu(self, x: trt.ITensor) -> trt.ITensor:
        return self.net.add_activation(x, trt.ActivationType.RELU).get_output(0)

    def output(self, x: trt.ITensor, name: str) -> None:
        x.name = name
        self.net.mark_output(x)

    def rms_norm(
        self, x: trt.ITensor, gamma: np.ndarray | None, eps: float, axis: int
    ) -> trt.ITensor:
        """FP32 RMSNorm with max-abs scaling to prevent square overflow on extreme inputs."""
        rank = len(x.shape)
        xf = self.cast(x, trt.float32)
        mag = self.unary(xf, trt.UnaryOperation.ABS)
        amax = self.reduce(mag, trt.ReduceOperation.MAX, axis, True)
        eps_root = self.scalar(math.sqrt(eps), rank, trt.float32)
        scale = self.ew(amax, eps_root, _EW.MAX)
        scaled = self.ew(xf, scale, _EW.DIV)
        scaled_eps = self.ew(eps_root, scale, _EW.DIV)
        mean_sq = self.reduce(self.ew(scaled, scaled, _EW.PROD), trt.ReduceOperation.AVG, axis, True)
        var = self.ew(mean_sq, self.ew(scaled_eps, scaled_eps, _EW.PROD), _EW.SUM)
        normed = self.ew(scaled, self.unary(var, trt.UnaryOperation.SQRT), _EW.DIV)
        if gamma is not None:
            w_shape = [1] * rank
            w_shape[axis] = gamma.shape[0]
            w = self.const(np.asarray(gamma, dtype=np.float32).reshape(tuple(w_shape)))
            normed = self.ew(normed, w, _EW.PROD)
        return self.cast(normed, x.dtype)


def _apply_interleaved_trailing_rope(
    g: _Graph,
    x: trt.ITensor,
    cos_table: trt.ITensor,
    sin_table: trt.ITensor,
    pos_id: trt.ITensor,
    rope_dim: int,
    *,
    inverse: bool = False,
) -> trt.ITensor:
    """Apply interleaved RoPE on the trailing ``rope_dim`` channels of 2D ``[H, D]`` tensor."""
    heads, head_dim = int(x.shape[0]), int(x.shape[1])
    nope_dim = head_dim - rope_dim
    half = rope_dim // 2

    cos_row = g.cast(g.net.add_gather(cos_table, pos_id, 0).get_output(0), trt.float32)  # [1, half]
    sin_row = g.cast(g.net.add_gather(sin_table, pos_id, 0).get_output(0), trt.float32)
    if inverse:
        sin_row = g.unary(sin_row, trt.UnaryOperation.NEG)
    # Repeat-interleave pairs: [1, half] -> [1, half, 1] -> cat -> [1, rope_dim]
    cos_rep = g.reshape(g.concat([g.reshape(cos_row, (1, half, 1))] * 2, 2), (1, rope_dim))
    sin_rep = g.reshape(g.concat([g.reshape(sin_row, (1, half, 1))] * 2, 2), (1, rope_dim))

    rope = g.cast(
        g.net.add_slice(x, (0, nope_dim), (heads, rope_dim), (1, 1)).get_output(0), trt.float32
    )
    x_even = g.net.add_slice(rope, (0, 0), (heads, half), (1, 2)).get_output(0)
    x_odd = g.net.add_slice(rope, (0, 1), (heads, half), (1, 2)).get_output(0)
    rot_half = g.reshape(
        g.concat(
            [
                g.reshape(g.unary(x_odd, trt.UnaryOperation.NEG), (heads, half, 1)),
                g.reshape(x_even, (heads, half, 1)),
            ],
            2,
        ),
        (heads, rope_dim),
    )
    rotated = g.cast(
        g.ew(g.ew(rope, cos_rep, _EW.PROD), g.ew(rot_half, sin_rep, _EW.PROD), _EW.SUM),
        x.dtype,
    )
    if nope_dim == 0:
        return rotated
    nope = g.net.add_slice(x, (0, 0), (heads, nope_dim), (1, 1)).get_output(0)
    return g.concat([nope, rotated], 1)


def _hc_pre(
    g: _Graph,
    streams: trt.ITensor,
    fn_w: np.ndarray,
    base: np.ndarray,
    scale: np.ndarray,
    cfg: DeepseekV4Config,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor]:
    """Manifold-Constrained Hyper-Connection pre-collapse & Sinkhorn-Knopp mixing."""
    hc = cfg.hc_mult
    h = cfg.hidden_size
    flat = g.cast(g.reshape(streams, (1, hc * h)), trt.float32)
    flat_norm = g.rms_norm(flat, None, cfg.rms_norm_eps, 1)
    mixes = g.net.add_matrix_multiply(
        flat_norm, _NONE, g.const(fn_w.astype(np.float32)), _TRANS
    ).get_output(0)

    pre_w = g.net.add_slice(mixes, (0, 0), (1, hc), (1, 1)).get_output(0)
    post_w = g.net.add_slice(mixes, (0, hc), (1, hc), (1, 1)).get_output(0)
    comb_w = g.reshape(
        g.net.add_slice(mixes, (0, 2 * hc), (1, hc * hc), (1, 1)).get_output(0), (hc, hc)
    )

    pre_b = g.const(base[:hc].astype(np.float32).reshape(1, hc))
    post_b = g.const(base[hc : 2 * hc].astype(np.float32).reshape(1, hc))
    comb_b = g.const(base[2 * hc :].astype(np.float32).reshape(hc, hc))

    s0 = g.scalar(float(scale[0]), 2)
    s1 = g.scalar(float(scale[1]), 2)
    s2 = g.scalar(float(scale[2]), 2)
    eps2 = g.scalar(cfg.hc_eps, 2)

    pre = g.ew(g.sigmoid(g.ew(g.ew(pre_w, s0, _EW.PROD), pre_b, _EW.SUM)), eps2, _EW.SUM)
    post = g.ew(
        g.scalar(2.0, 2),
        g.sigmoid(g.ew(g.ew(post_w, s1, _EW.PROD), post_b, _EW.SUM)),
        _EW.PROD,
    )
    comb = g.ew(g.softmax(g.ew(g.ew(comb_w, s2, _EW.PROD), comb_b, _EW.SUM), 1), eps2, _EW.SUM)

    # Sinkhorn-Knopp projection onto doubly-stochastic matrices.
    # Insert a bit-exact FP32 1x1 identity convolution every 2 iterations to bound
    # Myelin's fusion region across alternating row/column reductions (otherwise
    # compiling 20 chained reductions explodes exponentially).
    comb = g.ew(comb, g.ew(g.reduce(comb, trt.ReduceOperation.SUM, 0, True), eps2, _EW.SUM), _EW.DIV)
    eye_1x1 = np.ones((1, 1, 1, 1), dtype=np.float32)
    g._keep.append(eye_1x1)
    for step in range(cfg.hc_sinkhorn_iters - 1):
        comb = g.ew(
            comb, g.ew(g.reduce(comb, trt.ReduceOperation.SUM, 1, True), eps2, _EW.SUM), _EW.DIV
        )
        comb = g.ew(
            comb, g.ew(g.reduce(comb, trt.ReduceOperation.SUM, 0, True), eps2, _EW.SUM), _EW.DIV
        )
        if (step + 1) % 2 == 0 and step + 2 < cfg.hc_sinkhorn_iters:
            c4 = g.reshape(comb, (1, 1, hc, hc))
            conv = g.net.add_convolution_nd(
                c4, 1, (1, 1), trt.Weights(eye_1x1), trt.Weights()
            ).get_output(0)
            comb = g.reshape(conv, (hc, hc))

    # Collapse: sum_c pre[c] * streams[c, :] in FP32 -> BF16 [1, h]
    collapsed = g.reduce(
        g.ew(g.reshape(pre, (1, hc, 1)), g.cast(streams, trt.float32), _EW.PROD),
        trt.ReduceOperation.SUM,
        1,
        False,
    )
    return g.cast(collapsed, trt.bfloat16), post, comb


def _hc_post(
    g: _Graph,
    sublayer_out: trt.ITensor,
    residual: trt.ITensor,
    post: trt.ITensor,
    comb: trt.ITensor,
    cfg: DeepseekV4Config,
) -> trt.ITensor:
    """Expand sublayer output [1, h] and mix with residual [1, hc, h] via comb^T @ residual."""
    hc = cfg.hc_mult
    h = cfg.hidden_size
    post_bf = g.reshape(g.cast(post, trt.bfloat16), (1, hc, 1))
    expanded = g.ew(post_bf, g.reshape(sublayer_out, (1, 1, h)), _EW.PROD)
    comb_bf = g.cast(comb, trt.bfloat16)
    res_2d = g.reshape(residual, (hc, h))
    mixed = g.reshape(g.net.add_matrix_multiply(comb_bf, _TRANS, res_2d, _NONE).get_output(0), (1, hc, h))
    return g.ew(expanded, mixed, _EW.SUM)


def _hc_head(
    g: _Graph,
    streams: trt.ITensor,
    fn_w: np.ndarray,
    base: np.ndarray,
    scale: np.ndarray,
    cfg: DeepseekV4Config,
) -> trt.ITensor:
    hc, h = cfg.hc_mult, cfg.hidden_size
    flat = g.rms_norm(g.cast(g.reshape(streams, (1, hc * h)), trt.float32), None, cfg.rms_norm_eps, 1)
    mixes = g.net.add_matrix_multiply(
        flat, _NONE, g.const(fn_w.astype(np.float32)), _TRANS
    ).get_output(0)
    pre = g.ew(
        g.sigmoid(
            g.ew(
                g.ew(mixes, g.scalar(float(scale.reshape(-1)[0]), 2), _EW.PROD),
                g.const(base.astype(np.float32).reshape(1, hc)),
                _EW.SUM,
            )
        ),
        g.scalar(cfg.hc_eps, 2),
        _EW.SUM,
    )
    collapsed = g.reduce(
        g.ew(g.reshape(pre, (1, hc, 1)), g.cast(streams, trt.float32), _EW.PROD),
        trt.ReduceOperation.SUM,
        1,
        False,
    )
    return g.cast(collapsed, trt.bfloat16)


def _hca_branch(
    g: _Graph,
    ckpt: DeepseekV4Checkpoint,
    cfg: DeepseekV4Config,
    layer: int,
    normed: trt.ITensor,
    hca_mask: trt.ITensor,
    hca_emit_pos: trt.ITensor,
    comp_tables: tuple[trt.ITensor, trt.ITensor],
    max_hca: int,
    runtime_one: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    r = cfg.hca_compress_rate
    d = cfg.head_dim
    rp, hp = f"layers.{layer}.attn.compressor", f"model.layers.{layer}.self_attn.compressor"

    cache_kv = g.net.add_input(layer_name("comp_cache", layer), trt.bfloat16, (max_hca, d))
    buf_kv = g.net.add_input(layer_name("comp_buf_kv", layer), trt.bfloat16, (r - 1, d))
    buf_gate = g.net.add_input(layer_name("comp_buf_gate", layer), trt.bfloat16, (r - 1, d))

    c_kv = linear_bf16_or_fp8(
        g, normed, ckpt.get_bf16(f"{rp}.wkv.weight", f"{hp}.kv_proj.weight"), runtime_one
    )
    c_gate = linear_bf16_or_fp8(
        g, normed, ckpt.get_bf16(f"{rp}.wgate.weight", f"{hp}.gate_proj.weight"), runtime_one
    )
    g.output(c_kv, layer_name("comp_step_kv", layer))
    g.output(c_gate, layer_name("comp_step_gate", layer))

    win_kv = g.concat([buf_kv, c_kv], 0)  # [r, d]
    ape = g.const(ckpt.get_f32(f"{rp}.ape", f"{hp}.position_bias"))
    win_gate = g.ew(g.cast(g.concat([buf_gate, c_gate], 0), trt.float32), ape, _EW.SUM)
    weights = g.cast(g.softmax(win_gate, 0), trt.bfloat16)
    pooled = g.reduce(
        g.cast(g.ew(win_kv, weights, _EW.PROD), trt.float32), trt.ReduceOperation.SUM, 0, True
    )
    norm_w = ckpt.get_f32(f"{rp}.norm.weight", f"{hp}.kv_norm.weight")
    emitted = g.rms_norm(g.cast(pooled, trt.bfloat16), norm_w, cfg.rms_norm_eps, 1)
    emitted = _apply_interleaved_trailing_rope(
        g, emitted, comp_tables[0], comp_tables[1], hca_emit_pos, cfg.qk_rope_head_dim
    )
    g.output(emitted, layer_name("comp_emitted_kv", layer))
    return g.concat([cache_kv, emitted], 0), hca_mask


def _overlap_compress(
    g: _Graph,
    normed: trt.ITensor,
    wkv: np.ndarray,
    wgate: np.ndarray,
    ape: np.ndarray,
    norm_w: np.ndarray,
    buf_kv: trt.ITensor,
    buf_gate: trt.ITensor,
    prior_kv: trt.ITensor,
    prior_gate: trt.ITensor,
    emit_pos: trt.ITensor,
    comp_tables: tuple[trt.ITensor, trt.ITensor],
    cfg: DeepseekV4Config,
    dim: int,
    ratio: int,
    runtime_one: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor, trt.ITensor, trt.ITensor, trt.ITensor]:
    c_kv = linear_bf16_or_fp8(g, normed, wkv, runtime_one)  # [1, 2*dim]
    c_gate = linear_bf16_or_fp8(g, normed, wgate, runtime_one)

    cur_kv = g.concat([buf_kv, c_kv], 0)  # [ratio, 2*dim]
    cur_gate = g.ew(
        g.cast(g.concat([buf_gate, c_gate], 0), trt.float32), g.const(ape), _EW.SUM
    )
    ca_kv = g.net.add_slice(cur_kv, (0, 0), (ratio, dim), (1, 1)).get_output(0)
    cb_kv = g.net.add_slice(cur_kv, (0, dim), (ratio, dim), (1, 1)).get_output(0)
    ca_gate = g.net.add_slice(cur_gate, (0, 0), (ratio, dim), (1, 1)).get_output(0)
    cb_gate = g.net.add_slice(cur_gate, (0, dim), (ratio, dim), (1, 1)).get_output(0)

    full_kv = g.concat([prior_kv, cb_kv], 0)  # [2*ratio, dim]
    full_gate = g.concat([prior_gate, cb_gate], 0)
    weights = g.cast(g.softmax(full_gate, 0), trt.bfloat16)
    pooled = g.reduce(
        g.cast(g.ew(full_kv, weights, _EW.PROD), trt.float32), trt.ReduceOperation.SUM, 0, True
    )
    emitted = g.rms_norm(g.cast(pooled, trt.bfloat16), norm_w, cfg.rms_norm_eps, 1)
    emitted = _apply_interleaved_trailing_rope(
        g, emitted, comp_tables[0], comp_tables[1], emit_pos, cfg.qk_rope_head_dim
    )
    return c_kv, c_gate, emitted, ca_kv, ca_gate


def _csa_branch(
    g: _Graph,
    ckpt: DeepseekV4Checkpoint,
    cfg: DeepseekV4Config,
    layer: int,
    normed: trt.ITensor,
    q_residual: trt.ITensor,
    position_id: trt.ITensor,
    csa_mask: trt.ITensor,
    csa_emit_pos: trt.ITensor,
    comp_tables: tuple[trt.ITensor, trt.ITensor],
    max_csa: int,
    runtime_one: trt.ITensor,
) -> tuple[trt.ITensor, trt.ITensor]:
    r = cfg.csa_compress_rate
    d = cfg.head_dim
    idim = cfg.index_head_dim
    iheads = cfg.index_n_heads
    rp_c, hp_c = f"layers.{layer}.attn.compressor", f"model.layers.{layer}.self_attn.compressor"
    rp_i, hp_i = f"layers.{layer}.attn.indexer", f"model.layers.{layer}.self_attn.compressor.indexer"

    cache_kv = g.net.add_input(layer_name("comp_cache", layer), trt.bfloat16, (max_csa, d))
    buf_kv = g.net.add_input(layer_name("comp_buf_kv", layer), trt.bfloat16, (r - 1, 2 * d))
    buf_gate = g.net.add_input(layer_name("comp_buf_gate", layer), trt.bfloat16, (r - 1, 2 * d))
    prior_kv = g.net.add_input(layer_name("comp_prior_kv", layer), trt.bfloat16, (r, d))
    prior_gate = g.net.add_input(layer_name("comp_prior_gate", layer), trt.float32, (r, d))

    c_kv, c_gate, emitted, ca_kv, ca_gate = _overlap_compress(
        g,
        normed,
        ckpt.get_bf16(f"{rp_c}.wkv.weight", f"{hp_c}.kv_proj.weight"),
        ckpt.get_bf16(f"{rp_c}.wgate.weight", f"{hp_c}.gate_proj.weight"),
        ckpt.get_f32(f"{rp_c}.ape", f"{hp_c}.position_bias"),
        ckpt.get_f32(f"{rp_c}.norm.weight", f"{hp_c}.kv_norm.weight"),
        buf_kv,
        buf_gate,
        prior_kv,
        prior_gate,
        csa_emit_pos,
        comp_tables,
        cfg,
        d,
        r,
        runtime_one,
    )
    g.output(c_kv, layer_name("comp_step_kv", layer))
    g.output(c_gate, layer_name("comp_step_gate", layer))
    g.output(emitted, layer_name("comp_emitted_kv", layer))
    g.output(ca_kv, layer_name("comp_emitted_ca_kv", layer))
    g.output(ca_gate, layer_name("comp_emitted_ca_gate", layer))
    comp_all = g.concat([cache_kv, emitted], 0)  # [max_csa + 1, d]

    idx_cache = g.net.add_input(layer_name("idx_cache", layer), trt.bfloat16, (max_csa, idim))
    idx_buf_kv = g.net.add_input(layer_name("idx_buf_kv", layer), trt.bfloat16, (r - 1, 2 * idim))
    idx_buf_gate = g.net.add_input(layer_name("idx_buf_gate", layer), trt.bfloat16, (r - 1, 2 * idim))
    idx_prior_kv = g.net.add_input(layer_name("idx_prior_kv", layer), trt.bfloat16, (r, idim))
    idx_prior_gate = g.net.add_input(layer_name("idx_prior_gate", layer), trt.float32, (r, idim))

    ikv, igate, iemitted, ica_kv, ica_gate = _overlap_compress(
        g,
        normed,
        ckpt.get_bf16(f"{rp_i}.compressor.wkv.weight", f"{hp_i}.kv_proj.weight"),
        ckpt.get_bf16(f"{rp_i}.compressor.wgate.weight", f"{hp_i}.gate_proj.weight"),
        ckpt.get_f32(f"{rp_i}.compressor.ape", f"{hp_i}.position_bias"),
        ckpt.get_f32(f"{rp_i}.compressor.norm.weight", f"{hp_i}.kv_norm.weight"),
        idx_buf_kv,
        idx_buf_gate,
        idx_prior_kv,
        idx_prior_gate,
        csa_emit_pos,
        comp_tables,
        cfg,
        idim,
        r,
        runtime_one,
    )
    g.output(ikv, layer_name("idx_step_kv", layer))
    g.output(igate, layer_name("idx_step_gate", layer))
    g.output(iemitted, layer_name("idx_emitted_kv", layer))
    g.output(ica_kv, layer_name("idx_emitted_ca_kv", layer))
    g.output(ica_gate, layer_name("idx_emitted_ca_gate", layer))
    idx_all = g.concat([idx_cache, iemitted], 0)  # [max_csa + 1, idim]

    # Lightning Indexer scoring: sum_h (w_h * ReLU(q_h . k_t) * idim^-0.5)
    q_idx = linear_bf16_or_fp8(
        g, q_residual, ckpt.get_linear(f"{rp_i}.wq_b", f"{hp_i}.q_b_proj"), runtime_one
    )
    q_idx = _apply_interleaved_trailing_rope(
        g, g.reshape(q_idx, (iheads, idim)), comp_tables[0], comp_tables[1], position_id, cfg.qk_rope_head_dim
    )
    # Pre-scale indexer Q by idim^-0.5 (runtime-gated so TensorRT does not hoist the scalar into a
    # post-GEMM alpha) before the matmul so large finite Q/K cannot overflow FP32.
    idx_scale = g.ew(g.scalar(idim**-0.5, 2), g.reshape(runtime_one, (1, 1)), _EW.PROD)
    q_idx_scaled = g.ew(g.cast(q_idx, trt.float32), idx_scale, _EW.PROD)
    scores = g.net.add_matrix_multiply(
        q_idx_scaled, _NONE, g.cast(idx_all, trt.float32), _TRANS
    ).get_output(0)  # [iheads, max_csa + 1]
    scores = g.relu(scores)
    w_idx = linear_bf16_or_fp8(
        g,
        normed,
        ckpt.get_bf16(f"{rp_i}.weights_proj.weight", f"{hp_i}.scorer.weights_proj.weight"),
        runtime_one,
        trt.float32,
    )  # [1, iheads]
    w_idx = g.ew(g.reshape(w_idx, (iheads, 1)), g.scalar(iheads**-0.5, 2), _EW.PROD)
    idx_scores = g.reduce(g.ew(scores, w_idx, _EW.PROD), trt.ReduceOperation.SUM, 0, True)  # [1, L]

    total_slots = max_csa + 1
    k = min(cfg.index_topk, total_slots)
    if k >= total_slots:
        return comp_all, csa_mask
    neg_one = g.scalar(-1.0, 2)
    neg_inf_s = g.scalar(-math.inf, 2)
    valid_csa = g.ew(csa_mask, neg_one, _EW.GREATER)
    masked_scores = g.net.add_select(valid_csa, idx_scores, neg_inf_s).get_output(0)
    topk_idxs = g.net.add_topk(masked_scores, trt.TopKOperation.MAX, k, 1 << 1).get_output(1)
    neg_inf = g.const(np.full((1, total_slots), -np.inf, dtype=np.float32))
    zeros_k = g.const(np.zeros((1, k), dtype=np.float32))
    scatter = g.net.add_scatter(neg_inf, topk_idxs, zeros_k, trt.ScatterMode.ELEMENT)
    scatter.axis = 1
    block_bias = g.net.add_select(valid_csa, scatter.get_output(0), neg_inf_s).get_output(0)
    return comp_all, block_bias


def _grouped_o_proj(
    g: _Graph,
    attn_out: trt.ITensor,
    wo_a: np.ndarray | BlockFP8Weight,
    cfg: DeepseekV4Config,
    runtime_one: trt.ITensor,
) -> trt.ITensor:
    groups = cfg.o_groups
    group_in = cfg.num_attention_heads * cfg.head_dim // groups
    group_out = cfg.o_lora_rank
    x = g.reshape(attn_out, (groups, 1, group_in))
    if isinstance(wo_a, BlockFP8Weight):
        w = block_fp8_weight_bf16(g, wo_a, runtime_one)
    else:
        w = g.const(np.asarray(wo_a, dtype=BF16))
    w = g.reshape(w, (groups, group_out, group_in))
    y = g.net.add_matrix_multiply(g.cast(x, trt.bfloat16), _NONE, w, _TRANS).get_output(0)
    return g.reshape(y, (1, groups * group_out))


def _attention(
    g: _Graph,
    ckpt: DeepseekV4Checkpoint,
    cfg: DeepseekV4Config,
    layer: int,
    normed: trt.ITensor,
    position_id: trt.ITensor,
    sliding_mask: trt.ITensor,
    csa_mask: trt.ITensor | None,
    csa_emit_pos: trt.ITensor | None,
    hca_mask: trt.ITensor | None,
    hca_emit_pos: trt.ITensor | None,
    main_tables: tuple[trt.ITensor, trt.ITensor],
    comp_tables: tuple[trt.ITensor, trt.ITensor],
    max_csa: int,
    max_hca: int,
    runtime_one: trt.ITensor,
) -> trt.ITensor:
    rp, hp = f"layers.{layer}.attn", f"model.layers.{layer}.self_attn"
    kind = cfg.layer_types[layer]
    tables = main_tables if kind == "sliding_attention" else comp_tables
    h_heads, d = cfg.num_attention_heads, cfg.head_dim

    q_a = linear_bf16_or_fp8(g, normed, ckpt.get_linear(f"{rp}.wq_a", f"{hp}.q_a_proj"), runtime_one)
    q_res = g.rms_norm(q_a, ckpt.get_f32(f"{rp}.q_norm.weight", f"{hp}.q_a_norm.weight"), cfg.rms_norm_eps, 1)
    q_b = linear_bf16_or_fp8(g, q_res, ckpt.get_linear(f"{rp}.wq_b", f"{hp}.q_b_proj"), runtime_one)
    q = g.rms_norm(g.reshape(q_b, (h_heads, d)), None, cfg.rms_norm_eps, 1)
    q = _apply_interleaved_trailing_rope(g, q, tables[0], tables[1], position_id, cfg.qk_rope_head_dim)

    kv_raw = linear_bf16_or_fp8(g, normed, ckpt.get_linear(f"{rp}.wkv", f"{hp}.kv_proj"), runtime_one)
    kv_cur = g.rms_norm(kv_raw, ckpt.get_f32(f"{rp}.kv_norm.weight", f"{hp}.kv_norm.weight"), cfg.rms_norm_eps, 1)
    kv_cur = _apply_interleaved_trailing_rope(g, kv_cur, tables[0], tables[1], position_id, cfg.qk_rope_head_dim)
    g.output(kv_cur, layer_name("present_kv", layer))

    win_cache = g.net.add_input(
        layer_name("sliding_kv", layer), trt.bfloat16, (cfg.sliding_window - 1, d)
    )
    kv_all = g.concat([win_cache, kv_cur], 0)
    mask_all = sliding_mask

    if kind == COMPRESSED_SPARSE_ATTENTION:
        assert csa_mask is not None and csa_emit_pos is not None
        comp_kv, comp_bias = _csa_branch(
            g, ckpt, cfg, layer, normed, q_res, position_id, csa_mask, csa_emit_pos, comp_tables, max_csa, runtime_one
        )
        kv_all = g.concat([kv_all, comp_kv], 0)
        mask_all = g.concat([mask_all, comp_bias], 1)
    elif kind == HEAVILY_COMPRESSED_ATTENTION:
        assert hca_mask is not None and hca_emit_pos is not None
        comp_kv, comp_bias = _hca_branch(
            g, ckpt, cfg, layer, normed, hca_mask, hca_emit_pos, comp_tables, max_hca, runtime_one
        )
        kv_all = g.concat([kv_all, comp_kv], 0)
        mask_all = g.concat([mask_all, comp_bias], 1)

    # Explicit FP32 attention with learnable per-head sinks (avoids FP16 score accumulation at d=512).
    # Pre-scale Q by d^-0.5 (runtime-gated so TensorRT does not hoist the scalar into a post-GEMM
    # alpha) before the matmul so 512-wide dot products cannot overflow FP32; select-mask scores
    # and KV rows to avoid 0 * inf.
    q_scale = g.ew(g.scalar(d**-0.5, 2), g.reshape(runtime_one, (1, 1)), _EW.PROD)
    qf = g.ew(g.cast(q, trt.float32), q_scale, _EW.PROD)
    kvf = g.cast(kv_all, trt.float32)
    zero_2 = g.scalar(0.0, 2)
    valid_kv = g.ew(mask_all, g.scalar(-1.0, 2), _EW.GREATER)  # [1, kv_len]
    logits = g.net.add_matrix_multiply(qf, _NONE, kvf, _TRANS).get_output(0)
    logits = g.net.add_select(valid_kv, logits, g.scalar(-math.inf, 2)).get_output(0)
    sinks = g.const(ckpt.get_f32(f"{rp}.attn_sink", f"{hp}.sinks").reshape(h_heads, 1))
    probs = g.softmax(g.concat([logits, sinks], 1), 1)
    kv_len = int(kv_all.shape[0])
    scores = g.cast(
        g.cast(g.net.add_slice(probs, (0, 0), (h_heads, kv_len), (1, 1)).get_output(0), trt.bfloat16),
        trt.float32,
    )
    safe_kvf = g.net.add_select(g.reshape(valid_kv, (kv_len, 1)), kvf, zero_2).get_output(0)
    attn_out = g.cast(g.net.add_matrix_multiply(scores, _NONE, safe_kvf, _NONE).get_output(0), trt.bfloat16)
    attn_out = _apply_interleaved_trailing_rope(
        g, attn_out, tables[0], tables[1], position_id, cfg.qk_rope_head_dim, inverse=True
    )
    grouped = _grouped_o_proj(
        g, attn_out, ckpt.get_linear(f"{rp}.wo_a", f"{hp}.o_a_proj"), cfg, runtime_one
    )
    return linear_bf16_or_fp8(
        g, grouped, ckpt.get_linear(f"{rp}.wo_b", f"{hp}.o_b_proj"), runtime_one
    )


def _stable_sqrt_softplus(g: _Graph, logits: trt.ITensor) -> trt.ITensor:
    """Overflow- and cancellation-safe ``sqrt(log(1 + exp(x)))`` in FP32.

    For ``x <= -8``, ``1 + exp(x)`` loses mantissa precision in FP32 (and collapses near ``-15``).
    Using ``exp(0.5 * x) * sqrt(1 - 0.5 * exp(x))`` for ``x <= -8`` (error < 1.3e-11) and
    Higham's compensated ``log1p(u) = log(1+u) * u / ((1+u) - 1)`` above ``-8`` preserves
    full FP32 precision and strict monotonicity across the entire range.
    """
    zero = g.scalar(0.0, 2)
    one = g.scalar(1.0, 2)
    half = g.scalar(0.5, 2)
    thresh = g.scalar(-8.0, 2)
    pos = g.ew(logits, zero, _EW.MAX)
    neg_abs = g.unary(g.unary(logits, trt.UnaryOperation.ABS), trt.UnaryOperation.NEG)
    u = g.unary(neg_abs, trt.UnaryOperation.EXP)
    w = g.ew(one, u, _EW.SUM)
    w_minus_1 = g.ew(w, one, _EW.SUB)
    # Compensated log1p(u): exact to FP32 ULP where w > 1 (guaranteed for x > -8).
    log1p_u = g.ew(
        g.unary(w, trt.UnaryOperation.LOG),
        g.ew(u, g.ew(w_minus_1, g.scalar(1e-30, 2), _EW.MAX), _EW.DIV),
        _EW.PROD,
    )
    main = g.unary(g.ew(pos, log1p_u, _EW.SUM), trt.UnaryOperation.SQRT)
    # Negative tail (x <= -8): sqrt(u * (1 - 0.5*u)) = exp(0.5*x) * sqrt(1 - 0.5*exp(x)).
    u_tail = g.unary(g.ew(logits, thresh, _EW.MIN), trt.UnaryOperation.EXP)
    corr = g.unary(
        g.ew(g.ew(one, g.ew(half, u_tail, _EW.PROD), _EW.SUB), half, _EW.MAX),
        trt.UnaryOperation.SQRT,
    )
    tail = g.ew(g.unary(g.ew(logits, half, _EW.PROD), trt.UnaryOperation.EXP), corr, _EW.PROD)
    is_tail = g.ew(logits, thresh, _EW.LESS)
    return g.net.add_select(is_tail, tail, main).get_output(0)


def _clamped_swiglu(
    g: _Graph, gate: trt.ITensor, up: trt.ITensor, limit: float, *, fp32_out: bool = False
) -> trt.ITensor:
    rank = len(gate.shape)
    gf = g.cast(gate, trt.float32)
    uf = g.cast(up, trt.float32)
    # Guard negative overflow (-inf * sigmoid(-inf) = -inf * 0 = NaN); silu(-80) = -1.4e-33 ~ 0.
    gf = g.ew(gf, g.scalar(-80.0, rank), _EW.MAX)
    if limit >= 0.0:
        gf = g.ew(gf, g.scalar(limit, rank), _EW.MIN)
        uf = g.ew(g.ew(uf, g.scalar(limit, rank), _EW.MIN), g.scalar(-limit, rank), _EW.MAX)
    act = g.ew(g.ew(gf, g.sigmoid(gf), _EW.PROD), uf, _EW.PROD)
    return act if fp32_out else g.cast(act, trt.bfloat16)


def _moe(
    g: _Graph,
    ckpt: DeepseekV4Checkpoint,
    cfg: DeepseekV4Config,
    layer: int,
    normed: trt.ITensor,
    byte_lut: trt.ITensor | None,
    e8m0_lut: trt.ITensor | None,
    runtime_one: trt.ITensor,
) -> trt.ITensor:
    rp, hp = f"layers.{layer}.ffn", f"model.layers.{layer}.mlp"
    top_k = cfg.num_experts_per_tok
    h = cfg.hidden_size

    gate_w = ckpt.get_f32(f"{rp}.gate.weight", f"{hp}.gate.weight")
    logits = g.net.add_matrix_multiply(
        g.cast(normed, trt.float32), _NONE, g.const(gate_w), _TRANS
    ).get_output(0)  # [1, E]
    if cfg.scoring_func == "sqrtsoftplus":
        scores = _stable_sqrt_softplus(g, logits)
    elif cfg.scoring_func == "sigmoid":
        scores = g.sigmoid(logits)
    else:
        scores = g.softmax(logits, 1)

    if cfg.mlp_layer_types[layer] == HASH_MOE:
        indices = g.net.add_input(layer_name("hash_experts", layer), trt.int32, (top_k,))
    else:
        bias = g.const(
            ckpt.get_f32(f"{rp}.gate.bias", f"{hp}.gate.e_score_correction_bias").reshape(1, -1)
        )
        sel = g.ew(scores, bias, _EW.SUM)
        indices = g.reshape(
            g.net.add_topk(sel, trt.TopKOperation.MAX, top_k, 1 << 1).get_output(1), (top_k,)
        )

    picked = g.net.add_gather(g.reshape(scores, (cfg.n_routed_experts,)), indices, 0).get_output(0)
    # Match Transformers DeepseekV4TopKRouter / DeepseekV4HashRouter: always normalize selected weights.
    denom = g.ew(
        g.reduce(picked, trt.ReduceOperation.SUM, 0, True), g.scalar(1e-20, 1), _EW.SUM
    )
    picked = g.ew(picked, denom, _EW.DIV)
    weights = g.ew(picked, g.scalar(cfg.routed_scaling_factor, 1), _EW.PROD)  # [top_k] FP32

    w1, w3, w2 = ckpt.get_routed_experts(layer)
    if isinstance(w1, MXFP4ExpertStack):
        assert byte_lut is not None and e8m0_lut is not None
        assert isinstance(w3, MXFP4ExpertStack) and isinstance(w2, MXFP4ExpertStack)
        w1_sel = gather_mxfp4_experts_bf16(g, w1, indices, byte_lut, e8m0_lut)
        w3_sel = gather_mxfp4_experts_bf16(g, w3, indices, byte_lut, e8m0_lut)
        w2_sel = gather_mxfp4_experts_bf16(g, w2, indices, byte_lut, e8m0_lut)
    else:
        assert isinstance(w3, np.ndarray) and isinstance(w2, np.ndarray)
        w1_sel = g.net.add_gather(g.const(w1), indices, 0).get_output(0)
        w3_sel = g.net.add_gather(g.const(w3), indices, 0).get_output(0)
        w2_sel = g.net.add_gather(g.const(w2), indices, 0).get_output(0)

    x_exp = g.reshape(normed, (1, 1, h))
    e_gate = g.net.add_matrix_multiply(x_exp, _NONE, w1_sel, _TRANS).get_output(0)
    e_up = g.net.add_matrix_multiply(x_exp, _NONE, w3_sel, _TRANS).get_output(0)
    # Keep routed SwiGLU activation, routing weight scaling, and down projection in FP32 and apply
    # routing weights BEFORE down_proj so a zero-weighted expert cannot inject 0 * Inf = NaN.
    e_act_f32 = _clamped_swiglu(g, e_gate, e_up, cfg.swiglu_limit, fp32_out=True)
    e_weighted_act = g.ew(e_act_f32, g.reshape(weights, (top_k, 1, 1)), _EW.PROD)
    e_down_f32 = g.net.add_matrix_multiply(
        e_weighted_act, _NONE, g.cast(w2_sel, trt.float32), _TRANS
    ).get_output(0)  # [top_k, 1, h] FP32
    routed = g.reduce(e_down_f32, trt.ReduceOperation.SUM, 0, False)

    # Shared expert
    s_gate = linear_bf16_or_fp8(
        g, normed, ckpt.get_linear(f"{rp}.shared_experts.w1", f"{hp}.shared_experts.gate_proj"), runtime_one
    )
    s_up = linear_bf16_or_fp8(
        g, normed, ckpt.get_linear(f"{rp}.shared_experts.w3", f"{hp}.shared_experts.up_proj"), runtime_one
    )
    s_act = _clamped_swiglu(g, s_gate, s_up, cfg.swiglu_limit)
    shared = linear_bf16_or_fp8(
        g, s_act, ckpt.get_linear(f"{rp}.shared_experts.w2", f"{hp}.shared_experts.down_proj"), runtime_one
    )
    return g.ew(g.cast(routed, trt.bfloat16), shared, _EW.SUM)


def define_stage(
    network: trt.INetworkDefinition,
    cfg: DeepseekV4Config,
    ckpt: DeepseekV4Checkpoint,
    start_layer: int,
    end_layer: int,
    max_seq_len: int,
) -> _Graph:
    """Build one sequential single-token stage covering ``[start_layer, end_layer)``."""
    g = _Graph(network)
    hidden = network.add_input("hidden", trt.bfloat16, (1, cfg.hc_mult, cfg.hidden_size))
    position_id = network.add_input("position_id", trt.int32, (1,))
    sliding_mask = network.add_input("sliding_mask", trt.float32, (1, cfg.sliding_window))
    runtime_one = make_runtime_one(g, position_id)

    stage_types = cfg.layer_types[start_layer:end_layer]
    has_csa = COMPRESSED_SPARSE_ATTENTION in stage_types
    has_hca = HEAVILY_COMPRESSED_ATTENTION in stage_types
    max_csa = max(1, max_seq_len // cfg.csa_compress_rate)
    max_hca = max(1, max_seq_len // cfg.hca_compress_rate)

    csa_mask = (
        network.add_input("csa_mask", trt.float32, (1, max_csa + 1)) if has_csa else None
    )
    csa_emit_pos = network.add_input("csa_emit_pos", trt.int32, (1,)) if has_csa else None
    hca_mask = (
        network.add_input("hca_mask", trt.float32, (1, max_hca + 1)) if has_hca else None
    )
    hca_emit_pos = network.add_input("hca_emit_pos", trt.int32, (1,)) if has_hca else None

    main_cos, main_sin = compute_rope_tables(cfg.main_rope, cfg.qk_rope_head_dim, max_seq_len)
    comp_cos, comp_sin = compute_rope_tables(cfg.compress_rope, cfg.qk_rope_head_dim, max_seq_len)
    main_tables = (g.const(main_cos), g.const(main_sin))
    comp_tables = (g.const(comp_cos), g.const(comp_sin))

    byte_lut = g.const(e2m1_byte_lut()) if cfg.quantized else None
    e8m0_lut = g.const(e8m0_scale_lut()) if cfg.quantized else None

    for layer in range(start_layer, end_layer):
        rp, hp = f"layers.{layer}", f"model.layers.{layer}"
        res = hidden
        collapsed, post, comb = _hc_pre(
            g,
            hidden,
            ckpt.get_f32(f"{rp}.hc_attn_fn", f"{hp}.attn_hc.fn"),
            ckpt.get_f32(f"{rp}.hc_attn_base", f"{hp}.attn_hc.base"),
            ckpt.get_f32(f"{rp}.hc_attn_scale", f"{hp}.attn_hc.scale"),
            cfg,
        )
        normed = g.rms_norm(
            collapsed,
            ckpt.get_f32(f"{rp}.attn_norm.weight", f"{hp}.input_layernorm.weight"),
            cfg.rms_norm_eps,
            1,
        )
        attn_out = _attention(
            g,
            ckpt,
            cfg,
            layer,
            normed,
            position_id,
            sliding_mask,
            csa_mask,
            csa_emit_pos,
            hca_mask,
            hca_emit_pos,
            main_tables,
            comp_tables,
            max_csa,
            max_hca,
            runtime_one,
        )
        hidden = _hc_post(g, attn_out, res, post, comb, cfg)

        res = hidden
        collapsed, post, comb = _hc_pre(
            g,
            hidden,
            ckpt.get_f32(f"{rp}.hc_ffn_fn", f"{hp}.ffn_hc.fn"),
            ckpt.get_f32(f"{rp}.hc_ffn_base", f"{hp}.ffn_hc.base"),
            ckpt.get_f32(f"{rp}.hc_ffn_scale", f"{hp}.ffn_hc.scale"),
            cfg,
        )
        normed = g.rms_norm(
            collapsed,
            ckpt.get_f32(f"{rp}.ffn_norm.weight", f"{hp}.post_attention_layernorm.weight"),
            cfg.rms_norm_eps,
            1,
        )
        mlp_out = _moe(g, ckpt, cfg, layer, normed, byte_lut, e8m0_lut, runtime_one)
        hidden = _hc_post(g, mlp_out, res, post, comb, cfg)

    if end_layer == cfg.num_hidden_layers:
        collapsed = _hc_head(
            g,
            hidden,
            ckpt.get_f32("hc_head_fn", "model.hc_head.hc_fn"),
            ckpt.get_f32("hc_head_base", "model.hc_head.hc_base"),
            ckpt.get_f32("hc_head_scale", "model.hc_head.hc_scale"),
            cfg,
        )
        normed = g.rms_norm(
            collapsed, ckpt.get_f32("norm.weight", "model.norm.weight"), cfg.rms_norm_eps, 1
        )
        head_w = ckpt.get_bf16("head.weight", "lm_head.weight")
        # Run LM head matmul in FP32 so distinct logits do not collapse into BF16 ties.
        logits = g.net.add_matrix_multiply(
            g.cast(normed, trt.float32),
            _NONE,
            g.cast(g.const(head_w), trt.float32),
            _TRANS,
        ).get_output(0)
        g.output(logits, "logits")
    else:
        g.output(hidden, "next_hidden")
    return g
