# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lumina 2 context refinement, noise refinement, and joint NextDiT blocks."""

import numpy as np

from .geometry import caption_rope, image_rope, timestep_basis


_WIDTH = 2304
_INNER = 4 * _WIDTH
_HEAD = 96
_HEADS = 24
_KV_HEADS = 8
_EMBED = 1024
_PATCH_WIDTH = 64


def _affine_shapes(shapes, name, output, input_width):
    shapes[f"{name}.weight"] = (output, input_width)
    shapes[f"{name}.bias"] = (output,)


def denoiser_shapes():
    shapes = {"time_caption_embed.caption_embedder.0.weight": (_WIDTH,)}
    _affine_shapes(shapes, "time_caption_embed.caption_embedder.1", _WIDTH, _WIDTH)
    _affine_shapes(shapes, "time_caption_embed.timestep_embedder.linear_1", _EMBED, 256)
    _affine_shapes(shapes, "time_caption_embed.timestep_embedder.linear_2", _EMBED, _EMBED)
    _affine_shapes(shapes, "x_embedder", _WIDTH, _PATCH_WIDTH)
    _affine_shapes(shapes, "norm_out.linear_1", _WIDTH, _EMBED)
    _affine_shapes(shapes, "norm_out.linear_2", _PATCH_WIDTH, _WIDTH)
    for group, count in (("context_refiner", 2), ("noise_refiner", 2), ("layers", 26)):
        for index in range(count):
            block = f"{group}.{index}"
            norm1 = "norm1" if group == "context_refiner" else "norm1.norm"
            for norm in (norm1, "norm2", "ffn_norm1", "ffn_norm2"):
                shapes[f"{block}.{norm}.weight"] = (_WIDTH,)
            if group != "context_refiner":
                _affine_shapes(shapes, f"{block}.norm1.linear", 4 * _WIDTH, _EMBED)
            for key, heads in (("q", _HEADS), ("k", _KV_HEADS), ("v", _KV_HEADS)):
                shapes[f"{block}.attn.to_{key}.weight"] = (heads * _HEAD, _WIDTH)
            for key in ("q", "k"):
                shapes[f"{block}.attn.norm_{key}.weight"] = (_HEAD,)
            shapes[f"{block}.attn.to_out.0.weight"] = (_WIDTH, _WIDTH)
            shapes[f"{block}.feed_forward.linear_1.weight"] = (_INNER, _WIDTH)
            shapes[f"{block}.feed_forward.linear_2.weight"] = (_WIDTH, _INNER)
            shapes[f"{block}.feed_forward.linear_3.weight"] = (_INNER, _WIDTH)
    return shapes


def _affine(g, weights, x, name):
    return g.linear(x, weights[f"{name}.weight"], weights[f"{name}.bias"])


def _linear(g, weights, x, name, quant):
    """A bias-free projection, FP8 when ``quant`` lists it."""
    if quant is not None and quant.quantized(name):
        return quant.linear(g, x, weights[f"{name}.weight"], name)
    return g.linear(x, weights[f"{name}.weight"])


def _attention(g, weights, x, phases, mask, name, quant):
    length = x.shape[1]
    qkv = []
    for proj, heads in (("q", _HEADS), ("k", _KV_HEADS), ("v", _KV_HEADS)):
        vector = g.reshape(_linear(g, weights, x, f"{name}.to_{proj}", quant), (1, length, heads, _HEAD))
        if proj != "v":
            vector = g.rms(vector, weights[f"{name}.norm_{proj}.weight"], 1e-5)
            vector = g.rope(vector, *phases, interleaved=True)
        vector = g.transpose(vector, (0, 2, 1, 3))
        qkv.append(vector if proj == "q" else g.repeat_heads(vector, _HEADS))
    out = g.attention(*qkv, scale=_HEAD ** -0.5, mask=mask)
    out = g.reshape(g.transpose(out, (0, 2, 1, 3)), (1, length, _WIDTH))
    return g.linear(out, weights[f"{name}.to_out.0.weight"])


def _modulate(g, x, scale):
    return g.mul(x, g.add(g.scalar(1.0, scale), scale))


def _gated(g, x, gate):
    import tensorrt as trt

    return x if gate is None else g.mul(x, g.act(gate, trt.ActivationType.TANH))


def _block(g, weights, x, phases, mask, time_condition, name, quant=None):
    norm = "norm1" if time_condition is None else "norm1.norm"
    h = g.rms(x, weights[f"{name}.{norm}.weight"], 1e-5)
    attn_gate = ff_scale = ff_gate = None
    if time_condition is not None:
        condition = _affine(g, weights, time_condition, f"{name}.norm1.linear")
        attn_scale, attn_gate, ff_scale, ff_gate = (g.slice(condition, 2, i * _WIDTH, _WIDTH) for i in range(4))
        h = _modulate(g, h, attn_scale)
    h = _attention(g, weights, h, phases, mask, f"{name}.attn", quant)
    x = g.add(x, _gated(g, g.rms(h, weights[f"{name}.norm2.weight"], 1e-5), attn_gate))
    h = g.rms(x, weights[f"{name}.ffn_norm1.weight"], 1e-5)
    if ff_scale is not None:
        h = _modulate(g, h, ff_scale)
    ff = f"{name}.feed_forward"
    h = g.mul(g.silu(_linear(g, weights, h, f"{ff}.linear_1", quant)),
              _linear(g, weights, h, f"{ff}.linear_3", quant))
    h = _linear(g, weights, h, f"{ff}.linear_2", quant)
    return g.add(x, _gated(g, g.rms(h, weights[f"{name}.ffn_norm2.weight"], 1e-5), ff_gate))


def _time_condition(g, weights, timestep):
    import tensorrt as trt

    omega = g.mul(timestep, g.constant(timestep_basis()))
    embedding = g.concat([g.unary(omega, trt.UnaryOperation.COS), g.unary(omega, trt.UnaryOperation.SIN)], axis=2)
    name = "time_caption_embed.timestep_embedder"
    return g.silu(_affine(g, weights, g.silu(_affine(g, weights, embedding, f"{name}.linear_1")),
                          f"{name}.linear_2"))


def _position_inputs(g, rows, cols, text_length, caption_length):
    import tensorrt as trt

    caption = caption_rope(257)
    spatial = image_rope(rows, cols, 0)
    text_phases = tuple(g.constant(p[:, :text_length]) for p in caption)
    image_phases = []
    image_tokens = rows * cols
    for table, grid in zip(caption, spatial, strict=True):
        phases = g.constant(table[0, :, 0, :16])
        time_phase = g.net.add_gather(phases, caption_length, 0).get_output(0)
        time_phase = g.reshape(time_phase, (1, 1, 1, 16))
        time_phase = g.add(time_phase, g.constant(np.zeros((1, image_tokens, 1, 1), dtype=np.float32)))
        image_phases.append(g.concat([time_phase, g.constant(grid[..., 16:])], 3))
    indices = g.int_constant(np.arange(text_length, dtype=np.int32).reshape(1, 1, 1, -1))
    length = g.reshape(caption_length, (1, 1, 1, 1))
    live = g.net.add_elementwise(indices, length, trt.ElementWiseOperation.LESS).get_output(0)
    keep = g.scalar(0.0, live)
    drop = g.scalar(-np.inf, live)
    text_mask = g.net.add_select(live, keep, drop).get_output(0)
    joint_mask = g.concat([text_mask, g.constant(np.zeros((1, 1, 1, image_tokens), dtype=np.float32))], 3)
    joint_phases = tuple(g.concat([a, b], 1) for a, b in zip(text_phases, image_phases, strict=True))
    return text_phases, image_phases, joint_phases, text_mask, joint_mask


def build_denoiser(g, weights, height, width, text_length, quant=None):
    """Define the denoiser; ``quant`` (a ``quantization.QuantContext``) makes its projections FP8."""
    import tensorrt as trt

    rows, cols = height // 2, width // 2
    tokens = rows * cols
    latent = g.net.add_input("latents", trt.float32, (1, 16, height, width))
    text = g.net.add_input("text_embeddings", trt.float32, (1, text_length, _WIDTH))
    timestep = g.net.add_input("timestep", trt.float32, (1, 1, 1))
    caption_length = g.net.add_input("caption_length", trt.int32, (1,))
    text_phases, image_phases, joint_phases, text_mask, joint_mask = _position_inputs(
        g, rows, cols, text_length, caption_length,
    )
    temb = _time_condition(g, weights, timestep)
    patch = g.reshape(latent, (1, 16, rows, 2, cols, 2))
    patch = g.reshape(g.transpose(patch, (0, 2, 4, 3, 5, 1)), (1, tokens, _PATCH_WIDTH))
    image = _affine(g, weights, patch, "x_embedder")
    caption = g.rms(text, weights["time_caption_embed.caption_embedder.0.weight"], 1e-5)
    caption = _affine(g, weights, caption, "time_caption_embed.caption_embedder.1")
    for index in range(2):
        caption = _block(g, weights, caption, text_phases, text_mask, None, f"context_refiner.{index}", quant)
        image = _block(g, weights, image, image_phases, None, temb, f"noise_refiner.{index}", quant)
    hidden = g.concat([caption, image], 1)
    for index in range(26):
        hidden = _block(g, weights, hidden, joint_phases, joint_mask, temb, f"layers.{index}", quant)
    hidden = g.slice(hidden, 1, text_length, tokens)
    hidden = g.cast(g.normalize(hidden, 1e-6, center=True), hidden.dtype)
    hidden = _modulate(g, hidden, _affine(g, weights, temb, "norm_out.linear_1"))
    hidden = _affine(g, weights, hidden, "norm_out.linear_2")
    patch = g.reshape(hidden, (1, rows, cols, 2, 2, 16))
    latent = g.reshape(g.transpose(patch, (0, 5, 1, 3, 2, 4)), (1, 16, height, width))
    g.output(latent, "noise_prediction")
