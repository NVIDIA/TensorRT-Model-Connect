# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dual-stream and single-stream Hunyuan Video transformer graph."""

import math
import numpy as np
import tensorrt as trt


def exponent_inputs(c):
    time = np.arange(128, dtype=np.float32) * np.float32(-math.log(10000.0)) / np.float32(128)
    rope = np.concatenate(
        [np.arange(0, d, 2, dtype=np.float32) / np.float32(d) for d in c["rope_axes_dim"]]
    )
    return time.reshape(1, 128), rope.reshape(1, 1, 1, -1)


def norm(g, x, eps=1e-6):
    shape = (1,) * (len(x.shape) - 1) + (x.shape[-1],)
    layer = g.n.add_normalization(
        x, g.constant(np.ones(shape)), g.constant(np.zeros(shape)), 1 << (len(x.shape) - 1)
    )
    layer.epsilon = eps
    return layer.get_output(0)


def chunks(g, x, count):
    b, width = x.shape
    return [g.slice(x, (0, i * (width // count)), (b, width // count)) for i in range(count)]


def broadcast(g, x):
    return g.reshape(x, (x.shape[0], 1, x.shape[-1]))


def modulate(g, x, shift, scale):
    return g.add(g.mul(x, g.add(broadcast(g, scale), 1)), broadcast(g, shift))


def time_features(g, t, exponents):
    argument = g.mul(g.reshape(t, (1, 1)), g.unary(exponents, trt.UnaryOperation.EXP))
    return g.cat(
        [g.unary(argument, trt.UnaryOperation.COS), g.unary(argument, trt.UnaryOperation.SIN)], 1
    )


def time_text(g, time, pooled, p):
    a = g.linear(
        g.silu(g.linear(time, p + ".timestep_embedder.linear_1")), p + ".timestep_embedder.linear_2"
    )
    b = g.linear(
        g.silu(g.linear(pooled, p + ".text_embedder.linear_1")), p + ".text_embedder.linear_2"
    )
    return g.add(a, b)


def feed_forward(g, x, p, activation):
    x = g.linear(x, p + ".net.0.proj")
    x = g.silu(x) if activation == "silu" else g.gelu_tanh(x)
    return g.linear(x, p + ".net.2")


def rms_heads(g, x, p, heads, dim):
    b, length, _ = x.shape
    return g.rms(g.reshape(x, (b, length, heads, dim)), p, 1e-6)


def flattened(g, x):
    return g.reshape(x, (x.shape[0], x.shape[1], x.shape[2] * x.shape[3]))


def image_rope(g, x, cos, sin):
    b, n, h, d = x.shape
    pairs = g.reshape(x, (b, n, h, d // 2, 2))
    a = g.slice(pairs, (0, 0, 0, 0, 0), (b, n, h, d // 2, 1))
    z = g.slice(pairs, (0, 0, 0, 0, 1), (b, n, h, d // 2, 1))
    rotated = g.reshape(g.cat([g.mul(z, -1), a], 4), (b, n, h, d))
    return g.add(g.mul(x, cos), g.mul(rotated, sin))


def text_refiner(g, x, mask, time, c, debug):
    h = c["num_attention_heads"] * c["attention_head_dim"]
    heads, dim = c["num_attention_heads"], c["attention_head_dim"]
    expanded = g.reshape(mask, (1, x.shape[1], 1))
    pooled = g.n.add_reduce(g.mul(x, expanded), trt.ReduceOperation.SUM, 2, False).get_output(0)
    total = g.n.add_reduce(mask, trt.ReduceOperation.SUM, 2, True).get_output(0)
    temb = time_text(g, time, g.div(pooled, total), "context_embedder.time_text_embed")
    x = g.linear(x, "context_embedder.proj_in")
    # Refiner padded queries retain the first key, as in the original implementation.
    valid = g.n.add_elementwise(
        mask, g.constant([[0.0]]), trt.ElementWiseOperation.GREATER
    ).get_output(0)
    query = g.reshape(valid, (1, 1, x.shape[1], 1))
    key = g.reshape(valid, (1, 1, 1, x.shape[1]))
    both = g.n.add_elementwise(query, key, trt.ElementWiseOperation.AND).get_output(0)
    first = g.constant((np.arange(x.shape[1]) == 0).reshape(1, 1, 1, -1), np.bool_)
    allow = g.n.add_elementwise(both, first, trt.ElementWiseOperation.OR).get_output(0)
    bias = g.n.add_select(allow, g.constant([[[[0.0]]]]), g.constant([[[[-1e30]]]])).get_output(0)
    for i in range(c["num_refiner_layers"]):
        p = f"context_embedder.token_refiner.refiner_blocks.{i}"
        y = g.norm(x, p + ".norm1", 1e-6)
        q, k, v = [g.linear(y, p + ".attn." + name) for name in ("to_q", "to_k", "to_v")]
        attended = g.linear(g.attention(q, k, v, heads, heads, dim, bias), p + ".attn.to_out.0")
        gate_a, gate_m = chunks(g, g.linear(g.silu(temb), p + ".norm_out.linear"), 2)
        x = g.add(x, g.mul(attended, broadcast(g, gate_a)))
        y = feed_forward(g, g.norm(x, p + ".norm2", 1e-6), p + ".ff", "silu")
        x = g.add(x, g.mul(y, broadcast(g, gate_m)))
        if debug:
            g.output(x, f"refiner_{i}")
    assert x.shape[-1] == h
    return x


def adaptive(g, x, temb, p, count):
    values = chunks(g, g.linear(g.silu(temb), p + ".linear"), count)
    return modulate(g, norm(g, x), values[0], values[1]), values[2:]


def joint_attention(g, x, context, p, c, cos, sin, bias, queries, single=False):
    heads, dim = c["num_attention_heads"], c["attention_head_dim"]
    count = x.shape[1]
    if single:
        combined = g.cat([x, context], 1)
        q, k, v = [g.linear(combined, p + "." + name) for name in ("to_q", "to_k", "to_v")]
        q, k = (
            rms_heads(g, q, p + ".norm_q", heads, dim),
            rms_heads(g, k, p + ".norm_k", heads, dim),
        )
        qv, kv = [g.slice(t, (0, 0, 0, 0), (1, count, heads, dim)) for t in (q, k)]
        qc, kc = [g.slice(t, (0, count, 0, 0), (1, context.shape[1], heads, dim)) for t in (q, k)]
        q = g.cat([image_rope(g, qv, cos, sin), qc], 1)
        k = g.cat([image_rope(g, kv, cos, sin), kc], 1)
    else:
        q, k, v = [g.linear(x, p + "." + name) for name in ("to_q", "to_k", "to_v")]
        q, k = (
            rms_heads(g, q, p + ".norm_q", heads, dim),
            rms_heads(g, k, p + ".norm_k", heads, dim),
        )
        q, k = image_rope(g, q, cos, sin), image_rope(g, k, cos, sin)
        cq, ck, cv = [
            g.linear(context, p + "." + name) for name in ("add_q_proj", "add_k_proj", "add_v_proj")
        ]
        cq, ck = (
            rms_heads(g, cq, p + ".norm_added_q", heads, dim),
            rms_heads(g, ck, p + ".norm_added_k", heads, dim),
        )
        q, k = g.cat([q, cq], 1), g.cat([k, ck], 1)
        v = g.cat([v, cv], 1)
    y = g.attention(flattened(g, q), flattened(g, k), v, heads, heads, dim, bias)
    # Math SDPA returns zero for an entirely masked query, before output biases.
    y = g.mul(y, queries)
    a = g.slice(y, (0, 0, 0), (1, count, heads * dim))
    b = g.slice(y, (0, count, 0), (1, context.shape[1], heads * dim))
    if not single:
        a, b = g.linear(a, p + ".to_out.0"), g.linear(b, p + ".to_add_out")
    return a, b


def transformer(g, c, height=8, frames=2, capacity=16, debug=False):
    channels = c["in_channels"]
    heads = c["num_attention_heads"]
    dim = c["attention_head_dim"]
    h = heads * dim
    sample = g.n.add_input("sample", trt.float32, (1, channels, frames, height, height))
    context = g.n.add_input("text_hidden", trt.float32, (1, capacity, c["text_embed_dim"]))
    mask = g.n.add_input("text_mask", trt.float32, (1, capacity))
    pooled = g.n.add_input("pooled_projection", trt.float32, (1, c["pooled_projection_dim"]))
    timestep = g.n.add_input("timestep", trt.float32, (1,))
    guidance = g.n.add_input("guidance", trt.float32, (1,))
    exponents = g.n.add_input("time_exponents", trt.float32, (1, 128))
    rope_exponents = g.n.add_input("rope_exponents", trt.float32, (1, 1, 1, dim // 2))
    tf = time_features(g, timestep, exponents)
    gf = time_features(g, guidance, exponents)
    time_embed = g.linear(
        g.silu(g.linear(tf, "time_text_embed.timestep_embedder.linear_1")),
        "time_text_embed.timestep_embedder.linear_2",
    )
    guidance_embed = g.linear(
        g.silu(g.linear(gf, "time_text_embed.guidance_embedder.linear_1")),
        "time_text_embed.guidance_embedder.linear_2",
    )
    pooled_embed = g.linear(
        g.silu(g.linear(pooled, "time_text_embed.text_embedder.linear_1")),
        "time_text_embed.text_embedder.linear_2",
    )
    temb = g.add(g.add(time_embed, guidance_embed), pooled_embed)
    weight = g.weight("x_embedder.proj.weight")
    bias = g.weight("x_embedder.proj.bias")
    layer = g.n.add_convolution_nd(sample, h, weight.shape[2:], weight, bias)
    layer.stride_nd = tuple(weight.shape[2:])
    x = layer.get_output(0)
    t, ph, pw = x.shape[2:]
    count = t * ph * pw
    x = g.transpose(g.reshape(x, (1, h, count)), (0, 2, 1))
    if debug:
        g.output(x, "patch_embedding")
        g.output(temb, "conditioning")
    context = text_refiner(g, context, mask, tf, c, debug)
    # Preserve the original prefix-square mask and zero fully masked query rows.
    valid_count = g.add(g.n.add_reduce(mask, trt.ReduceOperation.SUM, 2, True).get_output(0), count)
    pos = g.constant(np.arange(count + capacity, dtype=np.float32).reshape(1, -1))
    valid = g.n.add_elementwise(pos, valid_count, trt.ElementWiseOperation.LESS).get_output(0)
    qvalid = g.reshape(valid, (1, 1, count + capacity, 1))
    kvalid = g.reshape(valid, (1, 1, 1, count + capacity))
    allowed = g.n.add_elementwise(qvalid, kvalid, trt.ElementWiseOperation.AND).get_output(0)
    attention_bias = g.n.add_select(
        allowed, g.constant([[[[0.0]]]]), g.constant([[[[-1e30]]]])
    ).get_output(0)
    query_weights = g.reshape(
        g.n.add_cast(valid, trt.float32).get_output(0), (1, count + capacity, 1)
    )
    grids = np.meshgrid(np.arange(t), np.arange(ph), np.arange(pw), indexing="ij")
    grid = np.concatenate(
        [
            np.repeat(a.reshape(-1, 1), d // 2, axis=1)
            for a, d in zip(grids, c["rope_axes_dim"], strict=True)
        ],
        axis=1,
    )
    powers = g.binary(
        g.constant([[[[c["rope_theta"]]]]]), rope_exponents, trt.ElementWiseOperation.POW
    )
    inverse = g.div(g.constant([[[[1.0]]]]), powers)
    angles = g.mul(g.constant(grid.reshape(1, count, 1, dim // 2)), inverse)
    cos, sin = g.unary(angles, trt.UnaryOperation.COS), g.unary(angles, trt.UnaryOperation.SIN)
    repeat = g.constant(np.repeat(np.arange(dim // 2), 2), np.int32)
    cos, sin = [g.n.add_gather(y, repeat, 3).get_output(0) for y in (cos, sin)]
    for i in range(c["num_layers"]):
        p = f"transformer_blocks.{i}"
        a, av = adaptive(g, x, temb, p + ".norm1", 6)
        b, bv = adaptive(g, context, temb, p + ".norm1_context", 6)
        y, z = joint_attention(g, a, b, p + ".attn", c, cos, sin, attention_bias, query_weights)
        x = g.add(x, g.mul(y, broadcast(g, av[0])))
        context = g.add(context, g.mul(z, broadcast(g, bv[0])))
        y = feed_forward(g, modulate(g, norm(g, x), av[1], av[2]), p + ".ff", "gelu")
        z = feed_forward(g, modulate(g, norm(g, context), bv[1], bv[2]), p + ".ff_context", "gelu")
        x = g.add(x, g.mul(y, broadcast(g, av[3])))
        context = g.add(context, g.mul(z, broadcast(g, bv[3])))
        if debug:
            g.output(x, f"dual_{i}")
            g.output(context, f"dual_context_{i}")
    for i in range(c["num_single_layers"]):
        p = f"single_transformer_blocks.{i}"
        combined = g.cat([x, context], 1)
        normalized, values = adaptive(g, combined, temb, p + ".norm", 3)
        a = g.slice(normalized, (0, 0, 0), (1, count, h))
        b = g.slice(normalized, (0, count, 0), (1, capacity, h))
        y, z = joint_attention(
            g, a, b, p + ".attn", c, cos, sin, attention_bias, query_weights, True
        )
        mlp = g.gelu_tanh(g.linear(normalized, p + ".proj_mlp"))
        out = g.linear(g.cat([g.cat([y, z], 1), mlp], 2), p + ".proj_out")
        combined = g.add(combined, g.mul(out, broadcast(g, values[0])))
        x = g.slice(combined, (0, 0, 0), (1, count, h))
        context = g.slice(combined, (0, count, 0), (1, capacity, h))
        if debug:
            g.output(x, f"single_{i}")
            g.output(context, f"single_context_{i}")
    scale, shift = chunks(g, g.linear(g.silu(temb), "norm_out.linear"), 2)
    x = g.linear(modulate(g, norm(g, x), shift, scale), "proj_out")
    pt, p = c["patch_size_t"], c["patch_size"]
    x = g.reshape(x, (1, t, ph, pw, c["out_channels"], pt, p, p))
    x = g.transpose(x, (0, 4, 1, 5, 2, 6, 3, 7))
    g.output(g.reshape(x, (1, c["out_channels"], frames, height, height)), "noise")
