# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single Mistral plan for batched prompt processing and token-by-token decoding."""

import numpy as np
import tensorrt as trt

from . import graph as g
from .quantization import STEMS


def build_decoder(checkpoint, cfg, length, verbose, quant=None):
    """``quant`` (a ``quantization.QuantContext``) makes the listed projections FP8."""
    logger, builder, net, options = g.network_builder(verbose)
    if quant is not None:
        quant.configure(options)
    profile = builder.create_optimization_profile()
    width, dim, heads, kv_heads = cfg.hidden, cfg.dim, cfg.heads, cfg.kv_heads
    kv_width = kv_heads * dim
    groups = heads // kv_heads
    opt_rows = min(1600, length)

    def dynamic(name, dtype, minimum, optimal, maximum):
        shape = tuple(lo if lo == hi else -1 for lo, hi in zip(minimum, maximum))
        value = net.add_input(name, dtype, shape)
        if shape != minimum:
            profile.set_shape(name, minimum, optimal, maximum)
        return value

    ids = dynamic("ids", trt.int32, (1,), (opt_rows,), (length,))
    pos = dynamic("positions", trt.int32, (1,), (opt_rows,), (length,))
    mask = dynamic(
        "attention_mask", trt.float32, (1, 2), (opt_rows, opt_rows + 1), (length, 2 * length)
    )
    external = dynamic("image_rows", trt.float32, (1, width), (opt_rows, width), (length, width))
    image_mask = dynamic("image_mask", trt.int32, (1, 1), (opt_rows, 1), (length, 1))
    selector = net.add_elementwise(
        image_mask, g.constant(net, [[1]], np.int32), trt.ElementWiseOperation.EQUAL
    ).get_output(0)
    embeddings = checkpoint.tensor("language_model.model.embed_tokens.weight", (cfg.vocab, width))
    token_rows = net.add_gather(g.constant(net, embeddings), ids, 0).get_output(0)
    hidden = net.add_select(selector, g.f16(net, external), token_rows).get_output(0)

    frequency = 1.0 / np.power(cfg.rope_theta, np.arange(0, dim, 2, dtype=np.float32) / dim)
    phase = np.arange(length, dtype=np.float32)[:, None] * frequency
    cos = g.constant(net, np.cos(phase), np.float16)
    sin = g.constant(net, np.sin(phase), np.float16)
    position = g.reshape(net, pos, (1, -1))
    # Copy the two input dimensions after inserting the leading batch dimensions.
    mask_dims = net.add_shape(mask).get_output(0)
    mask_shape = g.join(net, [g.constant(net, [1, 1], np.int64), mask_dims], 0)
    mask_reshape = net.add_shuffle(mask)
    mask_reshape.set_input(1, mask_shape)
    attn_mask = mask_reshape.get_output(0)

    def rotate(rows, count):
        head_rows = g.reshape(net, rows, (-1, count, dim), transpose=(1, 0, 2))
        batch = g.reshape(net, head_rows, (1, count, -1, dim))
        rotary = net.add_rotary_embedding(batch, cos, sin, False, dim)
        rotary.set_input(3, position)
        return rotary.get_output(0)

    def row_major(rotated, features):
        transposed = g.permute(net, rotated, (0, 2, 1, 3))
        return g.reshape(net, transposed, (-1, features))

    for layer in range(cfg.layers):
        prefix = f"language_model.model.layers.{layer}"

        def weight(key, shape):
            return checkpoint.tensor(f"{prefix}.{key}.weight", shape)

        def project(x, key, shape, output=trt.float16):
            name = f"layer.{layer}.{STEMS[key]}"
            if quant is None or not quant.quantized(name):
                return g.project(net, x, weight(key, shape), output=output)
            # The FP16 weight is only read to quantize it; the plan holds FP8 bytes.
            source = checkpoint.tensor(f"{prefix}.{key}.weight", shape, keep=False)
            return quant.project(net, x, source, name, output)

        x = g.rms_norm(net, hidden, weight("input_layernorm", (width,)), cfg.rms_eps)
        q = rotate(project(x, "self_attn.q_proj", (width, width)), heads)
        k = rotate(project(x, "self_attn.k_proj", (kv_width, width)), kv_heads)
        v = project(x, "self_attn.v_proj", (kv_width, width))
        present_k = row_major(k, kv_width)
        for name, tensor in (("k", present_k), ("v", v)):
            tensor.name = f"present_{name}_{layer}"
            net.mark_output(tensor)

        def extend(name, row):
            cached = dynamic(
                f"cache_{name}_{layer}",
                trt.float16,
                (1, kv_width),
                (1, kv_width),
                (length, kv_width),
            )
            combined = g.join(net, [cached, row], 0)
            rows = g.reshape(net, combined, (-1, kv_heads, dim), transpose=(1, 0, 2))
            return g.reshape(net, rows, (kv_heads, 1, -1, dim))

        q = g.reshape(net, q, (kv_heads, groups, -1, dim))
        context = g.attention(net, q, extend("k", present_k), extend("v", v), dim, attn_mask)
        context = g.reshape(net, context, (1, heads, -1, dim))
        projected = project(row_major(context, width), "self_attn.o_proj", (width, width))
        residual = g.add(net, hidden, projected)
        x = g.rms_norm(net, residual, weight("post_attention_layernorm", (width,)), cfg.rms_eps)
        if quant is None:
            gate = weight("mlp.gate_proj", (cfg.intermediate, width))
            up = weight("mlp.up_proj", (cfg.intermediate, width))
            down = weight("mlp.down_proj", (width, cfg.intermediate))
            hidden = g.add(net, residual, g.swiglu(net, x, gate, up, down))
        else:
            shapes = {
                "mlp.gate_proj": (cfg.intermediate, width),
                "mlp.up_proj": (cfg.intermediate, width),
                "mlp.down_proj": (width, cfg.intermediate),
            }

            def projector(net, x, key, output):
                return project(x, key, shapes[key], output)

            mlp = g.swiglu(net, x, *shapes, projector=projector)
            hidden = g.add(net, residual, mlp)

    shape = net.add_shape(hidden).get_output(0)
    start = net.add_elementwise(
        shape, g.constant(net, [1, width], np.int64), trt.ElementWiseOperation.SUB
    ).get_output(0)
    slice_last = net.add_slice(hidden, (0, 0), (1, width), (1, 1))
    slice_last.set_input(1, start)
    last = g.rms_norm(
        net,
        slice_last.get_output(0),
        checkpoint.tensor("language_model.model.norm.weight", (width,)),
        cfg.rms_eps,
    )
    logits = g.project_fp32(
        net, last, checkpoint.tensor("language_model.lm_head.weight", (cfg.vocab, width))
    )
    logits.name = "logits"
    net.mark_output(logits)
    options.add_optimization_profile(profile)
    return g.serialize(builder, net, options, "Mistral decoder")
