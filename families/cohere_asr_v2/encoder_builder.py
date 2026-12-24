# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""TensorRT builder for the Cohere ASR v2 Conformer encoder + cross-attention K/V projection."""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from .config import ModelSpec
from .trt_ops import (
    BF16,
    FP32,
    I32,
    MASKED_SCORE,
    Graph,
    apply_rope,
    arange_dynamic,
    cast,
    concat,
    constant,
    constant_fp32,
    conv2d,
    create_graph,
    dimension,
    elementwise,
    linear,
    reshape,
    rms_norm,
    rope_tables,
    scalar_compute,
    scalar_fp32,
    scaled_dot_product_attention,
    select,
    serialize,
    silu,
    slice_axis_static,
    slice_prefix_dynamic,
    swiglu_mlp,
    transpose,
)
from .weights import fold_batchnorm1d

_ENCODER_WORKSPACE_BYTES = 4 << 30
_MIN_MEL_FRAMES = 3


def _subsample_step_length(
    graph: Graph, length: trt.ITensor, kernel_size: int, stride: int
) -> trt.ITensor:
    """Compute ``(length + 2*pad - kernel_size) // stride + 1`` for int32 [1] length."""
    pad = (kernel_size - 1) // 2
    add_pad = 2 * pad - kernel_size
    num = elementwise(
        graph,
        trt.ElementWiseOperation.SUM,
        length,
        constant(graph, np.array([add_pad], dtype=np.int32)),
    )
    quot = elementwise(
        graph,
        trt.ElementWiseOperation.FLOOR_DIV,
        num,
        constant(graph, np.array([stride], dtype=np.int32)),
    )
    return elementwise(
        graph, trt.ElementWiseOperation.SUM, quot, constant(graph, np.array([1], dtype=np.int32))
    )


def _mask_conv2d_time(
    graph: Graph,
    hidden: trt.ITensor,
    valid_len: trt.ITensor,
    max_time: int,
) -> trt.ITensor:
    """Zero padded frames along dim 2 of [1, C, T, F]."""
    t_idx = reshape(
        graph, arange_dynamic(graph, dimension(graph, hidden, 2), max_time), (1, 1, -1, 1)
    )
    keep = elementwise(
        graph, trt.ElementWiseOperation.LESS, t_idx, reshape(graph, valid_len, (1, 1, 1, 1))
    )
    return select(graph, keep, hidden, scalar_compute(graph, 0.0, 4))


def _build_subsampler(
    graph: Graph,
    input_features: trt.ITensor,
    mel_length: trt.ITensor,
    spec: ModelSpec,
    weights: dict[str, np.ndarray],
) -> tuple[trt.ITensor, trt.ITensor]:
    enc = spec.encoder
    max_mel = spec.frontend.max_mel_frames
    k = enc.subsampling_conv_kernel_size
    s = enc.subsampling_conv_stride
    pad = (k - 1) // 2
    num_sub_layers = int(round(math.log2(enc.subsampling_factor)))

    # Mask padded mel frames before the first convolution.
    x = cast(graph, input_features, graph.compute)
    t_idx = reshape(graph, arange_dynamic(graph, dimension(graph, x, 1), max_mel), (1, -1, 1))
    keep0 = elementwise(
        graph, trt.ElementWiseOperation.LESS, t_idx, reshape(graph, mel_length, (1, 1, 1))
    )
    x = select(graph, keep0, x, scalar_compute(graph, 0.0, 3))
    x = reshape(graph, x, (1, 1, -1, enc.num_mel_bins))

    cur_len = mel_length
    cur_max_t = max_mel

    x = conv2d(
        graph,
        x,
        weights["encoder.pre_encode.conv.0.weight"],
        weights["encoder.pre_encode.conv.0.bias"],
        stride=(s, s),
        padding=(pad, pad),
    )
    cur_len = _subsample_step_length(graph, cur_len, k, s)
    cur_max_t = (cur_max_t + 2 * pad - k) // s + 1
    x = _mask_conv2d_time(graph, x, cur_len, cur_max_t)
    x = silu(graph, x)

    conv_idx = 2
    for _ in range(num_sub_layers - 1):
        # Depthwise stride-2 conv
        x = conv2d(
            graph,
            x,
            weights[f"encoder.pre_encode.conv.{conv_idx}.weight"],
            weights[f"encoder.pre_encode.conv.{conv_idx}.bias"],
            stride=(s, s),
            padding=(pad, pad),
            groups=enc.subsampling_conv_channels,
        )
        cur_len = _subsample_step_length(graph, cur_len, k, s)
        cur_max_t = (cur_max_t + 2 * pad - k) // s + 1
        x = _mask_conv2d_time(graph, x, cur_len, cur_max_t)

        # Pointwise conv (also masked in reference to zero bias on padded frames)
        x = conv2d(
            graph,
            x,
            weights[f"encoder.pre_encode.conv.{conv_idx + 1}.weight"],
            weights[f"encoder.pre_encode.conv.{conv_idx + 1}.bias"],
        )
        x = _mask_conv2d_time(graph, x, cur_len, cur_max_t)
        x = silu(graph, x)
        conv_idx += 3

    out_mel = enc.num_mel_bins // enc.subsampling_factor
    x = transpose(graph, x, (0, 2, 1, 3))
    x = reshape(graph, x, (1, -1, enc.subsampling_conv_channels * out_mel))
    x = linear(
        graph, x, weights["encoder.pre_encode.out.weight"], weights["encoder.pre_encode.out.bias"]
    )
    return x, cur_len


def _build_conv_module(
    graph: Graph,
    x: trt.ITensor,
    conv_keep_4d: trt.ITensor,
    prefix: str,
    spec: ModelSpec,
    weights: dict[str, np.ndarray],
) -> trt.ITensor:
    enc = spec.encoder
    c = enc.hidden_size
    k = enc.conv_kernel_size
    pad = (k - 1) // 2

    pw1 = f"{prefix}.conv.pointwise_conv1"
    pw2 = f"{prefix}.conv.pointwise_conv2"
    quant = graph.quant
    if quant is not None and quant.should_quantize(pw1):
        # An FP8 pointwise convolution is the same product as an FP8 linear over [1, T, C].
        h = linear(
            graph,
            x,
            weights[f"{pw1}.weight"].reshape(2 * c, c),
            weights[f"{pw1}.bias"],
            name=pw1,
        )
        h = reshape(graph, transpose(graph, h, (0, 2, 1)), (1, 2 * c, 1, -1))
    else:
        # [1, T, C] -> [1, C, 1, T]
        h = reshape(graph, transpose(graph, x, (0, 2, 1)), (1, c, 1, -1))
        pw1_w = weights[f"{pw1}.weight"].reshape(2 * c, c, 1, 1)
        h = conv2d(graph, h, pw1_w, weights[f"{pw1}.bias"])

    # GLU(dim=1) in FP32
    a = cast(graph, slice_axis_static(graph, h, axis=1, start=0, size=c), FP32)
    b = cast(graph, slice_axis_static(graph, h, axis=1, start=c, size=c), FP32)
    b_sig = graph.network.add_activation(b, trt.ActivationType.SIGMOID).get_output(0)
    h = cast(graph, elementwise(graph, trt.ElementWiseOperation.PROD, a, b_sig), graph.compute)

    # Zero padded frames before depthwise convolution
    h = select(graph, conv_keep_4d, h, scalar_compute(graph, 0.0, 4))

    dw_w = weights[f"{prefix}.conv.depthwise_conv.weight"].reshape(c, 1, 1, k)
    h = conv2d(
        graph,
        h,
        dw_w,
        weights[f"{prefix}.conv.depthwise_conv.bias"],
        padding=(0, pad),
        groups=c,
    )

    # Folded eval BatchNorm1d + SiLU in FP32
    bn_scale, bn_shift = fold_batchnorm1d(
        weights[f"{prefix}.conv.batch_norm.weight"],
        weights[f"{prefix}.conv.batch_norm.bias"],
        weights[f"{prefix}.conv.batch_norm.running_mean"],
        weights[f"{prefix}.conv.batch_norm.running_var"],
    )
    h_fp32 = cast(graph, h, FP32)
    h_fp32 = elementwise(
        graph,
        trt.ElementWiseOperation.SUM,
        elementwise(
            graph,
            trt.ElementWiseOperation.PROD,
            h_fp32,
            constant_fp32(graph, bn_scale.reshape(1, c, 1, 1)),
        ),
        constant_fp32(graph, bn_shift.reshape(1, c, 1, 1)),
    )
    h_sig = graph.network.add_activation(h_fp32, trt.ActivationType.SIGMOID).get_output(0)
    h = cast(graph, elementwise(graph, trt.ElementWiseOperation.PROD, h_fp32, h_sig), graph.compute)

    if quant is not None and quant.should_quantize(pw2):
        h = transpose(graph, reshape(graph, h, (1, c, -1)), (0, 2, 1))
        return linear(
            graph, h, weights[f"{pw2}.weight"].reshape(c, c), weights[f"{pw2}.bias"], name=pw2
        )
    pw2_w = weights[f"{pw2}.weight"].reshape(c, c, 1, 1)
    h = conv2d(graph, h, pw2_w, weights[f"{pw2}.bias"])
    return transpose(graph, reshape(graph, h, (1, c, -1)), (0, 2, 1))


def build_encoder_engine(
    spec: ModelSpec,
    weights: dict[str, np.ndarray],
    *,
    compute: trt.DataType = BF16,
    verbose: bool = False,
    optimization_level: int = 3,
    workspace_bytes: int = _ENCODER_WORKSPACE_BYTES,
    quant: object | None = None,
) -> trt.IHostMemory:
    """Build ``encoder.plan`` producing precomputed decoder cross-attention K/V states.

    ``quant`` (a ``quantization.CohereAsrV2QuantContext``) makes the listed projections FP8.
    """
    enc = spec.encoder
    dec = spec.decoder
    max_mel = spec.frontend.max_mel_frames
    opt_mel = min(1001, max_mel)
    if opt_mel < _MIN_MEL_FRAMES:
        opt_mel = _MIN_MEL_FRAMES

    graph = create_graph(
        verbose=verbose,
        workspace_bytes=workspace_bytes,
        optimization_level=optimization_level,
        compute=compute,
        quant=quant,
    )
    input_features = graph.network.add_input("input_features", FP32, (1, -1, enc.num_mel_bins))
    mel_length = graph.network.add_input("mel_length", I32, (1,))

    profile = graph.builder.create_optimization_profile()
    profile.set_shape(
        "input_features",
        (1, _MIN_MEL_FRAMES, enc.num_mel_bins),
        (1, opt_mel, enc.num_mel_bins),
        (1, max_mel, enc.num_mel_bins),
    )
    profile.set_shape("mel_length", (1,), (1,), (1,))
    graph.config.add_optimization_profile(profile)

    x, enc_length = _build_subsampler(graph, input_features, mel_length, spec, weights)

    t_enc_dim = dimension(graph, x, 1)
    enc_idx = arange_dynamic(graph, t_enc_dim, spec.max_enc_frames)
    enc_keep_4d = elementwise(
        graph,
        trt.ElementWiseOperation.LESS,
        reshape(graph, enc_idx, (1, 1, 1, -1)),
        reshape(graph, enc_length, (1, 1, 1, 1)),
    )
    enc_attn_mask = select(
        graph,
        enc_keep_4d,
        scalar_fp32(graph, 0.0, 4),
        scalar_fp32(graph, MASKED_SCORE, 4),
    )

    cos_np, sin_np = rope_tables(spec.max_enc_frames, enc.head_dim, enc.rope_theta)
    cos = reshape(
        graph,
        slice_prefix_dynamic(graph, constant_fp32(graph, cos_np), 0, t_enc_dim),
        (1, 1, -1, enc.head_dim),
    )
    sin = reshape(
        graph,
        slice_prefix_dynamic(graph, constant_fp32(graph, sin_np), 0, t_enc_dim),
        (1, 1, -1, enc.head_dim),
    )
    half_scale = scalar_compute(graph, 0.5, 3)

    for layer_idx in range(enc.num_hidden_layers):
        p = f"encoder.layers.{layer_idx}"

        # Macaron FFN 1
        h = rms_norm(graph, x, weights[f"{p}.norm_feed_forward1.weight"], enc.rms_norm_eps)
        ff1 = swiglu_mlp(
            graph,
            h,
            weights[f"{p}.feed_forward1.gate_proj.weight"],
            weights[f"{p}.feed_forward1.up_proj.weight"],
            weights[f"{p}.feed_forward1.down_proj.weight"],
            gate_bias=weights.get(f"{p}.feed_forward1.gate_proj.bias"),
            up_bias=weights.get(f"{p}.feed_forward1.up_proj.bias"),
            down_bias=weights.get(f"{p}.feed_forward1.down_proj.bias"),
            prefix=f"{p}.feed_forward1",
        )
        x = elementwise(
            graph,
            trt.ElementWiseOperation.SUM,
            x,
            elementwise(graph, trt.ElementWiseOperation.PROD, half_scale, ff1),
        )

        # Bidirectional self-attention with per-head QK RMSNorm before RoPE
        h = rms_norm(graph, x, weights[f"{p}.norm_self_att.weight"], enc.rms_norm_eps)
        q = linear(
            graph, h, weights[f"{p}.self_attn.linear_q.weight"], name=f"{p}.self_attn.linear_q"
        )
        k = linear(
            graph, h, weights[f"{p}.self_attn.linear_k.weight"], name=f"{p}.self_attn.linear_k"
        )
        v = linear(
            graph, h, weights[f"{p}.self_attn.linear_v.weight"], name=f"{p}.self_attn.linear_v"
        )
        q = rms_norm(
            graph,
            reshape(graph, q, (1, -1, enc.num_attention_heads, enc.head_dim)),
            weights[f"{p}.self_attn.q_norm.weight"],
            enc.rms_norm_eps,
        )
        k = rms_norm(
            graph,
            reshape(graph, k, (1, -1, enc.num_key_value_heads, enc.head_dim)),
            weights[f"{p}.self_attn.k_norm.weight"],
            enc.rms_norm_eps,
        )
        v = reshape(graph, v, (1, -1, enc.num_key_value_heads, enc.head_dim))
        q = apply_rope(graph, transpose(graph, q, (0, 2, 1, 3)), cos, sin, enc.head_dim)
        k = apply_rope(graph, transpose(graph, k, (0, 2, 1, 3)), cos, sin, enc.head_dim)
        v = transpose(graph, v, (0, 2, 1, 3))
        attn = scaled_dot_product_attention(graph, q, k, v, enc_attn_mask, enc.head_dim)
        attn = reshape(graph, transpose(graph, attn, (0, 2, 1, 3)), (1, -1, enc.hidden_size))
        attn = linear(
            graph,
            attn,
            weights[f"{p}.self_attn.linear_out.weight"],
            weights[f"{p}.self_attn.linear_out.bias"],
            name=f"{p}.self_attn.linear_out",
        )
        x = elementwise(graph, trt.ElementWiseOperation.SUM, x, attn)

        # Conformer convolution module
        h = rms_norm(graph, x, weights[f"{p}.norm_conv.weight"], enc.rms_norm_eps)
        conv_out = _build_conv_module(graph, h, enc_keep_4d, p, spec, weights)
        x = elementwise(graph, trt.ElementWiseOperation.SUM, x, conv_out)

        # Macaron FFN 2
        h = rms_norm(graph, x, weights[f"{p}.norm_feed_forward2.weight"], enc.rms_norm_eps)
        ff2 = swiglu_mlp(
            graph,
            h,
            weights[f"{p}.feed_forward2.gate_proj.weight"],
            weights[f"{p}.feed_forward2.up_proj.weight"],
            weights[f"{p}.feed_forward2.down_proj.weight"],
            gate_bias=weights.get(f"{p}.feed_forward2.gate_proj.bias"),
            up_bias=weights.get(f"{p}.feed_forward2.up_proj.bias"),
            down_bias=weights.get(f"{p}.feed_forward2.down_proj.bias"),
            prefix=f"{p}.feed_forward2",
        )
        x = elementwise(
            graph,
            trt.ElementWiseOperation.SUM,
            x,
            elementwise(graph, trt.ElementWiseOperation.PROD, half_scale, ff2),
        )

    x = rms_norm(graph, x, weights["encoder.final_norm.weight"], enc.rms_norm_eps)

    # Multi-modal bridge projector (1280 -> 1024) + decoder cross-attention K/V precomputation
    dp = "transf_decoder._decoder"
    enc_proj = linear(graph, x, weights[f"{dp}.encoder_bridge.weight"])

    cross_k_layers: list[trt.ITensor] = []
    cross_v_layers: list[trt.ITensor] = []
    for layer_idx in range(dec.num_hidden_layers):
        lp = f"{dp}.layers.{layer_idx}.cross_attention"
        ck = linear(graph, enc_proj, weights[f"{lp}.k_proj.weight"], name=f"{lp}.k_proj")
        ck = rms_norm(
            graph,
            reshape(graph, ck, (1, -1, dec.num_attention_heads, dec.head_dim)),
            weights[f"{lp}.k_norm.weight"],
            dec.rms_norm_eps,
        )
        ck = transpose(graph, ck, (0, 2, 1, 3))
        cv = linear(graph, enc_proj, weights[f"{lp}.v_proj.weight"], name=f"{lp}.v_proj")
        cv = transpose(
            graph, reshape(graph, cv, (1, -1, dec.num_attention_heads, dec.head_dim)), (0, 2, 1, 3)
        )
        cross_k_layers.append(ck)
        cross_v_layers.append(cv)

    cross_k = concat(graph, cross_k_layers, axis=0)
    cross_v = concat(graph, cross_v_layers, axis=0)

    cross_k.name = "cross_k"
    cross_v.name = "cross_v"
    enc_length.name = "enc_length"
    graph.network.mark_output(cross_k)
    graph.network.mark_output(cross_v)
    graph.network.mark_output(enc_length)
    return serialize(graph, "encoder")
