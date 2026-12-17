# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4-MoE Gated DeltaNet linear attention sublayer in strongly-typed TensorRT."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import SafetensorsCheckpoint
from .config import Qwen4MoeTextConfig
from .native_kernels import add_gdn_forward, gdn_kernels_available
from .residual import gated_sublayer
from .trt_ops import TrtGraph


def compute_deltanet_decay(
    g: TrtGraph,
    a_raw: trt.ITensor,
    a_log: np.ndarray,
    v_heads: int,
    *,
    prefix: str = "linear_attn",
) -> trt.ITensor:
    """Compute stable FP32 Gated DeltaNet decay ``exp(-exp(clamp(A_log)) * softplus(a_raw))``."""
    abs_a = g.unary(a_raw, trt.UnaryOperation.ABS)
    exp_neg_abs = g.unary(g.unary(abs_a, trt.UnaryOperation.NEG), trt.UnaryOperation.EXP)
    pos_a = g.n.add_activation(a_raw, trt.ActivationType.RELU).get_output(0)
    softplus = g.add(
        pos_a,
        g.unary(g.add(g.scalar(1.0, 2, np.float32), exp_neg_abs), trt.UnaryOperation.LOG),
    )
    a_log_f64 = np.asarray(a_log, dtype=np.float64)
    if not np.isfinite(a_log_f64).all():
        raise ValueError(f"Non-finite A_log values in {prefix}")
    # Clamp exp(A_log) to finite FP32 so softplus=0 * (-inf) can never produce NaN decay.
    exp_a = np.exp(np.clip(a_log_f64, -80.0, 80.0))
    neg_a = (-exp_a).astype(np.float32)
    return g.unary(g.mul(softplus, g.const(neg_a.reshape(1, v_heads))), trt.UnaryOperation.EXP)


def delta_attention(
    g: TrtGraph,
    hidden: trt.ITensor,
    history: trt.ITensor,
    state: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    prefix: str,
    config: Qwen4MoeTextConfig,
    max_chunk_tokens: int,
    *,
    use_byok: bool | None = None,
) -> tuple[trt.ITensor, tuple[trt.ITensor, trt.ITensor]]:
    """Run Gated DeltaNet over ``[T, hidden]`` with exact per-token FP32 state recurrence."""
    h_size = config.hidden_size
    k_heads = config.linear_num_key_heads
    v_heads = config.linear_num_value_heads
    k_dim = config.linear_key_head_dim
    v_dim = config.linear_value_head_dim
    key_total = config.linear_key_dim
    val_total = config.linear_value_dim
    channels = config.linear_conv_dim
    kernel_size = config.linear_conv_kernel_dim
    hist_len = kernel_size - 1

    if (
        hidden.dtype != trt.bfloat16
        or tuple(hidden.shape)[1:] != (h_size,)
        or history.dtype != trt.bfloat16
        or tuple(history.shape) != (hist_len, channels)
        or state.dtype != trt.float32
        or tuple(state.shape) != (v_heads, k_dim, v_dim)
        or max_chunk_tokens < 1
    ):
        raise ValueError("Invalid Qwen4-MoE Gated DeltaNet tensor shapes or dtypes")

    qkv_w = checkpoint.bf16(f"{prefix}.in_proj_qkv.weight", (channels, h_size))
    qkv = g.linear(hidden, qkv_w, out_dtype=trt.bfloat16, fp32_accum=True)

    conv_w = checkpoint.bf16(f"{prefix}.conv1d.weight", (channels, 1, kernel_size), fp32=True)
    b_w = checkpoint.bf16(f"{prefix}.in_proj_b.weight", (v_heads, h_size))
    a_w = checkpoint.bf16(f"{prefix}.in_proj_a.weight", (v_heads, h_size))
    dt_bias = checkpoint.bf16(f"{prefix}.dt_bias", (v_heads,), fp32=True)
    a_log = checkpoint.bf16(f"{prefix}.A_log", (v_heads,), fp32=True)
    norm_w = checkpoint.bf16(f"{prefix}.norm.weight", (v_dim,), fp32=True)
    z_w = checkpoint.bf16(f"{prefix}.in_proj_z.weight", (val_total, h_size))
    out_w = checkpoint.bf16(f"{prefix}.out_proj.weight", (h_size, val_total))

    use_dynamic_byok = gdn_kernels_available() if use_byok is None else bool(use_byok)
    if use_dynamic_byok:
        a_log_f64 = np.asarray(a_log, dtype=np.float64)
        if not np.isfinite(a_log_f64).all():
            raise ValueError(f"Non-finite A_log values in {prefix}")
        neg_exp_a = (-np.exp(np.clip(a_log_f64, -80.0, 80.0))).astype(np.float32)
        b_raw = g.linear(hidden, b_w, out_dtype=trt.float32, fp32_accum=True)
        a_proj = g.linear(hidden, a_w, out_dtype=trt.float32, fp32_accum=True)
        z = g.linear(hidden, z_w, out_dtype=trt.float32, fp32_accum=True)
        conv_w_2d = np.ascontiguousarray(conv_w.reshape(channels, kernel_size), dtype=np.float32)
        gated, new_history, new_state = add_gdn_forward(
            g.n,
            qkv=qkv,
            z=z,
            a_proj=a_proj,
            b_raw=b_raw,
            history=history,
            conv_w=g.const(conv_w_2d),
            neg_exp_a=g.const(neg_exp_a),
            dt_bias=g.const(np.ascontiguousarray(dt_bias, dtype=np.float32)),
            norm_w=g.const(np.ascontiguousarray(norm_w, dtype=np.float32)),
            state=state,
            k_heads=k_heads,
            v_heads=v_heads,
            k_dim=k_dim,
            v_dim=v_dim,
            gate_type=config.output_gate_type,
            eps=config.rms_norm_eps,
        )
        output = g.linear(gated, out_w, out_dtype=trt.bfloat16, fp32_accum=True)
        return output, (new_history, new_state)

    size = g.n.add_shape(qkv).get_output(0)
    tokens = g.n.add_slice(size, (0,), (1,), (1,)).get_output(0)
    coord_dtype = np.int64 if size.dtype == trt.int64 else np.int32

    seq = g.concat([history, qkv], axis=0)
    conv_kernel = g.retain(np.ascontiguousarray(conv_w[..., None]))
    layout = g.n.add_shuffle(g.cast(seq, trt.float32))
    layout.first_transpose = (1, 0)
    layout.reshape_dims = (1, channels, -1, 1)
    conv_layer = g.n.add_convolution_nd(
        layout.get_output(0),
        channels,
        (kernel_size, 1),
        trt.Weights(conv_kernel),
        trt.Weights(trt.float32),
    )
    conv_layer.num_groups = channels
    flatten = g.n.add_shuffle(conv_layer.get_output(0))
    flatten.reshape_dims = (channels, -1)
    flatten.second_transpose = (1, 0)

    indices = g.add(tokens, g.const(np.arange(hist_len, dtype=coord_dtype)))
    new_history = g.gather(seq, indices, 0)

    conv_bf16 = g.cast(flatten.get_output(0), trt.bfloat16)
    act = g.silu(conv_bf16, out_dtype=trt.bfloat16)

    head_map = g.const(np.repeat(np.arange(k_heads, dtype=np.int32), v_heads // k_heads))

    def _norm_and_repeat(part: trt.ITensor) -> trt.ITensor:
        reshaped = g.reshape(part, (0, k_heads, k_dim))
        normed = g.l2_norm_fp32(reshaped, k_dim, eps=1e-6)
        return g.gather(normed, head_map, 1)

    q_part = g.columns(act, 0, key_total)
    k_part = g.columns(act, key_total, 2 * key_total)
    v_part = g.columns(act, 2 * key_total, channels)

    q = g.mul(_norm_and_repeat(q_part), g.scalar(k_dim**-0.5, 3, np.float32))
    k = _norm_and_repeat(k_part)
    v = g.reshape(g.cast(v_part, trt.float32), (0, v_heads, v_dim))

    beta = g.sigmoid(g.linear(hidden, b_w, out_dtype=trt.float32, fp32_accum=True))
    a_raw = g.add(
        g.linear(hidden, a_w, out_dtype=trt.float32, fp32_accum=True),
        g.const(dt_bias.reshape(1, v_heads)),
    )
    decay = compute_deltanet_decay(g, a_raw, a_log, v_heads, prefix=prefix)

    # Pad chunk to max_chunk_tokens with neutral steps (decay=1, beta=q=k=v=0).
    def _pad(tensor: trt.ITensor, tail_shape: tuple[int, ...], fill_value: float = 0.0) -> trt.ITensor:
        fill = g.const(np.full((max_chunk_tokens, *tail_shape), fill_value, dtype=np.float32))
        joined = g.concat([tensor, fill], axis=0)
        dims = (max_chunk_tokens, *tail_shape)
        return g.n.add_slice(joined, (0,) * len(dims), dims, (1,) * len(dims)).get_output(0)

    q_pad = _pad(q, (v_heads, k_dim))
    k_pad = _pad(k, (v_heads, k_dim))
    v_pad = _pad(v, (v_heads, v_dim))
    beta_pad = _pad(beta, (v_heads,))
    decay_pad = _pad(decay, (v_heads,), fill_value=1.0)

    outputs: list[trt.ITensor] = []
    cur_state = state
    for step in range(max_chunk_tokens):
        idx = g.const(np.array(step, dtype=np.int32))
        q_t = g.reshape(g.gather(q_pad, idx, 0), (v_heads, 1, k_dim))
        k_t = g.gather(k_pad, idx, 0)
        v_t = g.gather(v_pad, idx, 0)
        beta_t = g.reshape(g.gather(beta_pad, idx, 0), (v_heads, 1))
        decay_t = g.reshape(g.gather(decay_pad, idx, 0), (v_heads, 1, 1))

        faded = g.mul(cur_state, decay_t)
        prev = g.n.add_matrix_multiply(
            g.reshape(k_t, (v_heads, 1, k_dim)),
            trt.MatrixOperation.NONE,
            faded,
            trt.MatrixOperation.NONE,
        ).get_output(0)
        delta = g.mul(g.sub(v_t, g.reshape(prev, (v_heads, v_dim))), beta_t)
        cur_state = g.add(
            faded,
            g.mul(g.reshape(k_t, (v_heads, k_dim, 1)), g.reshape(delta, (v_heads, 1, v_dim))),
        )
        read = g.n.add_matrix_multiply(
            q_t, trt.MatrixOperation.NONE, cur_state, trt.MatrixOperation.NONE
        ).get_output(0)
        outputs.append(g.reshape(read, (1, v_heads, v_dim)))

    stacked = g.concat(outputs, axis=0)
    extent = g.concat([tokens, g.const(np.array([v_heads, v_dim], dtype=coord_dtype))], axis=0)
    valid = g.n.add_slice(stacked, (0, 0, 0), (max_chunk_tokens, v_heads, v_dim), (1, 1, 1))
    valid.set_input(2, extent)

    # Gated RMSNorm: weight is standard (not 1+weight), gate uses output_gate_type (sigmoid/silu).
    y_fp32 = g.cast(g.cast(valid.get_output(0), trt.bfloat16), trt.float32)
    factor = g._safe_scale_factor(y_fp32, v_dim, 2)
    scaled_y = g.mul(y_fp32, factor)
    var = g.n.add_reduce(
        g.mul(scaled_y, scaled_y), trt.ReduceOperation.AVG, 1 << 2, keep_dims=True
    ).get_output(0)
    scaled_eps = g.mul(g.mul(g.scalar(config.rms_norm_eps, 3), factor), factor)
    denom = g.unary(g.add(var, scaled_eps), trt.UnaryOperation.SQRT)
    normed = g.mul(
        g.cast(g.div(scaled_y, denom), trt.float32),
        g.const(norm_w.reshape(1, 1, v_dim)),
    )

    z = g.reshape(
        g.linear(hidden, z_w, out_dtype=trt.float32, fp32_accum=True), (0, v_heads, v_dim)
    )
    gate_act = g.sigmoid(z) if config.output_gate_type == "sigmoid" else g.silu(z, trt.float32)
    gated = g.cast(g.mul(normed, gate_act), trt.bfloat16)

    output = g.linear(g.reshape(gated, (0, val_total)), out_w, out_dtype=trt.bfloat16, fp32_accum=True)
    return output, (new_history, cur_state)


def delta_attention_sublayer(
    g: TrtGraph,
    hyper: trt.ITensor,
    history: trt.ITensor,
    state: trt.ITensor,
    checkpoint: SafetensorsCheckpoint,
    layer_idx: int,
    config: Qwen4MoeTextConfig,
    max_chunk_tokens: int,
    *,
    use_byok: bool | None = None,
):
    prefix = f"model.language_model.layers.{layer_idx}"

    def _block(hidden: trt.ITensor):
        return delta_attention(
            g,
            hidden,
            history,
            state,
            checkpoint,
            prefix + ".linear_attn",
            config,
            max_chunk_tokens,
            use_byok=use_byok,
        )

    return gated_sublayer(
        g, hyper, checkpoint, prefix + ".attn_hyper_connection", config, _block
    )
