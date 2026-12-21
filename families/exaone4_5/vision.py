# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EXAONE's grouped-query vision tower and spatial merger."""

import tensorrt as trt

from .checkpoint import VISION
from .graph import attention, build_plan, heads_to_rows, record_output, rows_to_heads, swiglu


def _rotate(net, tensor, cos, sin, dim):
    wide = net.cast(tensor, trt.float32)
    half = dim // 2
    front = net.network.add_slice(wide, (0, 0, 0), (1, 1, half), (1, 1, 1))
    back = net.network.add_slice(wide, (0, 0, half), (1, 1, half), (1, 1, 1))
    shape = net.network.add_shape(wide).get_output(0)
    leading = net.network.add_slice(shape, (0,), (2,), (1,)).get_output(0)
    tail = net.network.add_shape(cos).get_output(0)
    half_shape = net.network.add_slice(tail, (2,), (1,), (1,)).get_output(0)
    size = net.network.add_concatenation([leading, half_shape])
    size.axis = 0
    for layer in (front, back):
        layer.set_input(2, size.get_output(0))
    first, second = front.get_output(0), back.get_output(0)
    joined = net.network.add_concatenation(
        [
            net.binary(net.mul(first, cos), net.mul(second, sin), trt.ElementWiseOperation.SUB),
            net.add(net.mul(second, cos), net.mul(first, sin)),
        ]
    )
    joined.axis = 2
    return net.cast(joined.get_output(0), trt.bfloat16)


def _fused_projection(net, projected, sizes):
    rows = net.network.add_shape(projected).get_output(0)
    rows = net.network.add_slice(rows, (0,), (1,), (1,)).get_output(0)
    offset = 0
    import numpy as np

    for width in sizes:
        size = net.network.add_concatenation(
            [rows, net.constant(np.array([width], dtype=np.int64))]
        )
        size.axis = 0
        part = net.network.add_slice(projected, (0, offset), (1, width), (1, 1))
        part.set_input(2, size.get_output(0))
        yield part.get_output(0)
        offset += width


def _layer(net, ck, config, index, hidden, cos, sin, mask):
    prefix = f"{VISION}.blocks.{index}"
    width, dim = config.hidden_size, config.head_dim
    kv_width = config.kv_heads * dim

    def norm(x, name):
        return net.rms_norm(x, ck.get(f"{prefix}.{name}.weight"), 1e-6, axis=1)

    def linear(x, name):
        return net.linear(x, ck.get(f"{prefix}.{name}.weight"), ck.get(f"{prefix}.{name}.bias"))

    projected = linear(norm(hidden, "norm1"), "attn.qkv")
    q, k, v = _fused_projection(net, projected, (width, kv_width, kv_width))
    q = _rotate(net, net.reshape(q, (0, config.heads, dim)), cos, sin, dim)
    k = _rotate(net, net.reshape(k, (0, config.kv_heads, dim)), cos, sin, dim)
    context = attention(
        net,
        rows_to_heads(net, q, config.heads, dim),
        rows_to_heads(net, k, config.kv_heads, dim),
        rows_to_heads(net, v, config.kv_heads, dim),
        config.heads,
        config.kv_heads,
        dim,
        None if index in config.full_attention else mask,
    )
    hidden = net.add(hidden, linear(heads_to_rows(net, context, width), "attn.proj"))
    normed = norm(hidden, "norm2")
    activated = swiglu(net, linear(normed, "mlp.gate_proj"), linear(normed, "mlp.up_proj"))
    return net.add(hidden, linear(activated, "mlp.down_proj"))


def build_vision(ck, config, min_patches, max_patches, verbose):
    dim, width = config.head_dim, config.hidden_size

    def populate(net):
        network = net.network
        patches = network.add_input("patches", trt.bfloat16, (-1, config.patch_values))
        cos = network.add_input("vision_cos", trt.float32, (-1, dim // 2))
        sin = network.add_input("vision_sin", trt.float32, (-1, dim // 2))
        windows = network.add_input("window_ids", trt.int32, (-1,))
        mask = net.binary(
            net.reshape(windows, (1, 1, 1, -1, 1)),
            net.reshape(windows, (1, 1, 1, 1, -1)),
            trt.ElementWiseOperation.EQUAL,
        )
        cos = net.reshape(cos, (0, 1, dim // 2))
        sin = net.reshape(sin, (0, 1, dim // 2))
        patch_weight = ck.get(f"{VISION}.patch_embed.proj.weight").reshape(
            width, config.patch_values
        )
        hidden = net.linear(patches, patch_weight)
        for index in range(config.depth):
            hidden = _layer(net, ck, config, index, hidden, cos, sin, mask)
        prefix = f"{VISION}.merger"
        hidden = net.rms_norm(hidden, ck.get(f"{prefix}.ln_q.weight"), 1e-6, axis=1)
        hidden = net.reshape(hidden, (-1, width * config.merge_size**2))
        hidden = net.linear(
            hidden, ck.get(f"{prefix}.mlp.0.weight"), ck.get(f"{prefix}.mlp.0.bias")
        )
        activated = network.add_activation(
            net.cast(hidden, trt.float32), trt.ActivationType.GELU_ERF
        )
        hidden = net.linear(
            net.cast(activated.get_output(0), trt.bfloat16),
            ck.get(f"{prefix}.mlp.2.weight"),
            ck.get(f"{prefix}.mlp.2.bias"),
        )
        record_output(network, "image_embeds", hidden)

    optimum = min(max(1, 256 // min_patches) * min_patches, max_patches)
    bounds = (min_patches, optimum, max_patches)
    return build_plan(
        populate,
        {
            "patches": tuple((rows, config.patch_values) for rows in bounds),
            "vision_cos": tuple((rows, dim // 2) for rows in bounds),
            "vision_sin": tuple((rows, dim // 2) for rows in bounds),
            "window_ids": tuple((rows,) for rows in bounds),
        },
        verbose,
    )
