# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MOSSImageTransformer BF16 denoiser graph with FP32 boundaries and block-22 skip."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .checkpoint import (
    DIT_DEFAULT_SKIP_LAYER,
    DIT_DIM,
    DIT_FFN_DIM,
    DIT_FREQ_DIM,
    DIT_HEAD_DIM,
    DIT_NUM_HEADS,
    DIT_NUM_LAYERS,
    DIT_RMS_EPS,
    LATENT_CHANNELS,
    LATENT_SIZE,
    MAX_TEXT_LENGTH,
    TEXT_WIDTH,
)

_IMAGE_TOKENS = LATENT_SIZE * LATENT_SIZE
_ROPE_HALF = DIT_HEAD_DIM // 2
_OPT_TEXT = 32


def _rotate(g, x: trt.ITensor, rope: trt.ITensor, scale: float = 1.0) -> trt.ITensor:
    """Half-split rotary embedding matching ``_rotate`` in ``pipeline_moss_image.py``.

    ``x`` is ``[1, L, heads, head_dim]`` and ``rope`` is ``[1, L, head_dim]``
    holding ``[sin_half, cos_half]``. ``scale`` multiplies the FP32 result before
    the single rounding back to ``x.dtype``.
    """
    length = g.dim_size(x, 1)
    rope_fp32 = g.cast(rope, trt.float32)
    sin_half = g.dynamic_slice(rope_fp32, (0, 0, 0), (1, length, _ROPE_HALF))
    cos_half = g.dynamic_slice(rope_fp32, (0, 0, _ROPE_HALF), (1, length, _ROPE_HALF))
    sin_full = g.reshape(g.concat((sin_half, sin_half), axis=2), (1, -1, 1, DIT_HEAD_DIM))
    cos_full = g.reshape(g.concat((cos_half, cos_half), axis=2), (1, -1, 1, DIT_HEAD_DIM))

    x_fp32 = g.cast(x, trt.float32)
    a = g.dynamic_slice(x_fp32, (0, 0, 0, 0), (1, length, DIT_NUM_HEADS, _ROPE_HALF))
    b = g.dynamic_slice(x_fp32, (0, 0, 0, _ROPE_HALF), (1, length, DIT_NUM_HEADS, _ROPE_HALF))
    rot_half = g.concat((g.unary(b, trt.UnaryOperation.NEG), a), axis=3)
    rotated = g.add(g.mul(x_fp32, cos_full), g.mul(rot_half, sin_full))
    if scale != 1.0:
        rotated = g.mul(rotated, g.scalar(scale, rotated))
    return g.cast(rotated, x.dtype)


def _self_attention(
    g, q: trt.ITensor, k: trt.ITensor, v: trt.ITensor, rope: trt.ITensor, fused: bool = True
) -> trt.ITensor:
    """Fused BF16 softmax attention, as the reference's BF16 ``scaled_dot_product_attention``.

    The softmax scale is applied to the FP32 rotated query before its rounding to BF16.
    ``fused=False`` keeps the FP32 matmul-softmax-matmul graph: TensorRT 11.5 cannot build
    the attention layer inside the conditional block 22.
    """
    if not fused:
        q = g.transpose(_rotate(g, q, rope), (0, 2, 1, 3))
        k = g.transpose(_rotate(g, k, rope), (0, 2, 1, 3))
        v = g.transpose(v, (0, 2, 1, 3))
        context = g.attention(q, k, v)
        return g.reshape(g.transpose(g.cast(context, v.dtype), (0, 2, 1, 3)), (1, -1, DIT_DIM))
    q = g.transpose(_rotate(g, q, rope, DIT_HEAD_DIM**-0.5), (0, 2, 1, 3))
    k = g.transpose(_rotate(g, k, rope), (0, 2, 1, 3))
    v = g.transpose(v, (0, 2, 1, 3))
    layer = g.network.add_attention(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, False)
    layer.decomposable = True
    context = layer.get_output(0)
    return g.reshape(g.transpose(context, (0, 2, 1, 3)), (1, -1, DIT_DIM))


def _text_block(g, x: trt.ITensor, rope: trt.ITensor, weights, prefix: str) -> trt.ITensor:
    length = g.dim_size(x, 1)
    y = g.norm(x, weights, f"{prefix}.norm1", DIT_RMS_EPS, offset=False)
    qkv = g.project(y, weights, f"{prefix}.qkv", 3 * DIT_DIM, bias=True)
    q_raw = g.dynamic_slice(qkv, (0, 0, 0), (1, length, DIT_DIM))
    k_raw = g.dynamic_slice(qkv, (0, 0, DIT_DIM), (1, length, DIT_DIM))
    v_raw = g.dynamic_slice(qkv, (0, 0, 2 * DIT_DIM), (1, length, DIT_DIM))

    q = g.norm(
        g.reshape(q_raw, (1, -1, DIT_NUM_HEADS, DIT_HEAD_DIM)),
        weights,
        f"{prefix}.q_norm",
        DIT_RMS_EPS,
        offset=False,
    )
    k = g.norm(
        g.reshape(k_raw, (1, -1, DIT_NUM_HEADS, DIT_HEAD_DIM)),
        weights,
        f"{prefix}.k_norm",
        DIT_RMS_EPS,
        offset=False,
    )
    v = g.reshape(v_raw, (1, -1, DIT_NUM_HEADS, DIT_HEAD_DIM))
    x = g.add(
        x,
        g.project(_self_attention(g, q, k, v, rope), weights, f"{prefix}.proj", DIT_DIM, bias=True),
    )

    y = g.norm(x, weights, f"{prefix}.norm2", DIT_RMS_EPS, offset=False)
    hidden = g.project(y, weights, f"{prefix}.ffn_up", DIT_FFN_DIM, bias=True)
    gate = g.project(y, weights, f"{prefix}.ffn_gate", DIT_FFN_DIM, bias=True)
    ffn = g.project(g.situ(hidden, gate), weights, f"{prefix}.ffn_down", DIT_DIM, bias=True)
    return g.add(x, ffn)


def _dit_block(
    g,
    x: trt.ITensor,
    rope: trt.ITensor,
    modulation: tuple[trt.ITensor, ...],
    weights,
    prefix: str,
    fused: bool = True,
) -> trt.ITensor:
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation
    one = g.scalar(1.0, scale_a)
    y = g.add(
        g.mul(
            g.norm(x, weights, f"{prefix}.norm1", DIT_RMS_EPS, offset=False), g.add(one, scale_a)
        ),
        shift_a,
    )

    q = g.norm(
        g.reshape(
            g.project(y, weights, f"{prefix}.proj.q", DIT_DIM), (1, -1, DIT_NUM_HEADS, DIT_HEAD_DIM)
        ),
        weights,
        f"{prefix}.q_norm",
        DIT_RMS_EPS,
        offset=False,
    )
    k = g.norm(
        g.reshape(
            g.project(y, weights, f"{prefix}.proj.k", DIT_DIM), (1, -1, DIT_NUM_HEADS, DIT_HEAD_DIM)
        ),
        weights,
        f"{prefix}.k_norm",
        DIT_RMS_EPS,
        offset=False,
    )
    v = g.reshape(
        g.project(y, weights, f"{prefix}.proj.v", DIT_DIM), (1, -1, DIT_NUM_HEADS, DIT_HEAD_DIM)
    )
    attn = g.project(_self_attention(g, q, k, v, rope, fused), weights, f"{prefix}.proj.o", DIT_DIM)
    x = g.add(x, g.mul(attn, gate_a))

    y = g.add(
        g.mul(
            g.norm(x, weights, f"{prefix}.norm2", DIT_RMS_EPS, offset=False), g.add(one, scale_f)
        ),
        shift_f,
    )
    up_gate = g.project(y, weights, f"{prefix}.proj.ffn_up_gate", 2 * DIT_FFN_DIM)
    length = g.dim_size(y, 1)
    hidden = g.dynamic_slice(up_gate, (0, 0, 0), (1, length, DIT_FFN_DIM))
    gate = g.dynamic_slice(up_gate, (0, 0, DIT_FFN_DIM), (1, length, DIT_FFN_DIM))
    ffn = g.project(g.situ(hidden, gate), weights, f"{prefix}.proj.ffn_down", DIT_DIM)
    return g.add(x, g.mul(ffn, gate_f))


def apply_optional_skip_layer(
    g,
    layer_idx: int,
    x: trt.ITensor,
    skip_cond: trt.ITensor,
    extra_inputs: tuple[trt.ITensor, ...],
    run_block,
) -> trt.ITensor:
    """Apply ``run_block`` unconditionally except on ``DIT_DEFAULT_SKIP_LAYER``, where ``skip_cond`` bypasses it."""
    if layer_idx != DIT_DEFAULT_SKIP_LAYER:
        return run_block(x, *extra_inputs)
    conditional = g.network.add_if_conditional()
    conditional.set_condition(skip_cond)
    x_in = conditional.add_input(x).get_output(0)
    scoped = tuple(conditional.add_input(item).get_output(0) for item in extra_inputs)
    ran = run_block(x_in, *scoped)
    return conditional.add_output(x_in, ran).get_output(0)


def build_transformer(g, weights, builder: trt.Builder, config: trt.IBuilderConfig) -> None:
    profile = builder.create_optimization_profile()
    latents = g.network.add_input(
        "latents", trt.float32, (1, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
    )
    text_embeddings = g.network.add_input("text_embeddings", trt.float32, (1, -1, TEXT_WIDTH))
    time_sinusoid = g.network.add_input("time_sinusoid", trt.float32, (1, DIT_FREQ_DIM))
    rope = g.network.add_input("rope", trt.float32, (1, -1, DIT_HEAD_DIM))
    skip_layer_22 = g.network.add_input("skip_layer_22", trt.int32, (1,))

    profile.set_shape(
        "text_embeddings",
        (1, 1, TEXT_WIDTH),
        (1, _OPT_TEXT, TEXT_WIDTH),
        (1, MAX_TEXT_LENGTH, TEXT_WIDTH),
    )
    profile.set_shape(
        "rope",
        (1, _IMAGE_TOKENS + 1, DIT_HEAD_DIM),
        (1, _IMAGE_TOKENS + _OPT_TEXT, DIT_HEAD_DIM),
        (1, _IMAGE_TOKENS + MAX_TEXT_LENGTH, DIT_HEAD_DIM),
    )
    config.add_optimization_profile(profile)

    # Validate checkpoint RoPE bands buffer presence and shape.
    weights.get("rope.bands", (DIT_HEAD_DIM // 8,), expected_dtype="F32")

    time = g.project(
        g.cast(time_sinusoid, g.dtype), weights, "time_embedding.0", DIT_DIM, bias=True
    )
    time = g.project(g.silu(time), weights, "time_embedding.2", DIT_DIM, bias=True)

    mod_flat = g.project(time, weights, "shared_block_modulation", 6 * DIT_DIM, bias=True)
    mod = tuple(
        g.reshape(g.slice(mod_flat, (0, i * DIT_DIM), (1, DIT_DIM)), (1, 1, DIT_DIM))
        for i in range(6)
    )
    head_flat = g.project(time, weights, "video_head_modulation", 2 * DIT_DIM, bias=True)
    head_shift = g.reshape(g.slice(head_flat, (0, 0), (1, DIT_DIM)), (1, 1, DIT_DIM))
    head_scale = g.reshape(g.slice(head_flat, (0, DIT_DIM), (1, DIT_DIM)), (1, 1, DIT_DIM))

    video = g.transpose(g.reshape(latents, (1, LATENT_CHANNELS, _IMAGE_TOKENS)), (0, 2, 1))
    video = g.project(g.cast(video, g.dtype), weights, "video_embedder", DIT_DIM, bias=True)

    rope_bf16 = g.cast(rope, g.dtype)
    text_len = g.dim_size(text_embeddings, 1)
    text_rope = g.dynamic_slice(rope_bf16, (0, _IMAGE_TOKENS, 0), (1, text_len, DIT_HEAD_DIM))

    text = g.project(
        g.cast(text_embeddings, g.dtype), weights, "text_embedder.proj", DIT_DIM, bias=True
    )
    for block_idx in range(2):
        text = _text_block(g, text, text_rope, weights, f"text_embedder.blocks.{block_idx}")

    x = g.concat((video, text), axis=1)

    zero_i32 = g.constant(np.array([0], dtype=np.int32), trt.int32)
    skip_cond = g.reshape(
        g.network.add_elementwise(
            skip_layer_22, zero_i32, trt.ElementWiseOperation.GREATER
        ).get_output(0),
        (),
    )

    for layer_idx in range(DIT_NUM_LAYERS):
        prefix = f"layers.{layer_idx}"
        x = apply_optional_skip_layer(
            g,
            layer_idx,
            x,
            skip_cond,
            (rope_bf16, *mod),
            lambda cur, r, *m, p=prefix, f=layer_idx != DIT_DEFAULT_SKIP_LAYER: _dit_block(
                g, cur, r, m, weights, p, f
            ),
        )

    video_out = g.slice(x, (0, 0, 0), (1, _IMAGE_TOKENS, DIT_DIM))
    video_out = g.norm(video_out, weights, "final_norm_video", DIT_RMS_EPS, offset=False)
    video_out = g.add(g.mul(video_out, g.add(g.scalar(1.0, head_scale), head_scale)), head_shift)
    video_out = g.project(video_out, weights, "final_linear_video", LATENT_CHANNELS)
    velocity = g.reshape(
        g.transpose(video_out, (0, 2, 1)), (1, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
    )
    g.output(velocity, "velocity")
