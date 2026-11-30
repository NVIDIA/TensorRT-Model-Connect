# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the Latent Consistency Model UNet denoiser.

The UNet residual skip stack follows the upstream Diffusers implementation:

* ``conv_in``'s output is pushed as the **first** skip, before any block runs.
* each down block pushes one skip per resnet, and one more after its downsampler.
* each up block pops exactly ``len(resnets)`` skips, and inside the block pops
  them **from the end**, concatenating on the channel axis before each resnet.

For SD 1.5 that is 1 + 3 + 3 + 3 + 2 = 12 pushed and 4 x 3 = 12 popped. The
builder asserts that balance rather than trusting it.
"""

from __future__ import annotations

import math

import numpy as np
import tensorrt as trt

from . import graph as g


def _linear(network, x, weights, name, dtype, quant):
    """Linear layer ``name``; FP8 through ``quant`` when it selects the layer."""
    weight, bias = weights[f"{name}.weight"], weights.get(f"{name}.bias")
    if quant is not None and quant.should_quantize(name):
        return quant.linear(network, x, weight, bias, name, dtype=dtype)
    return g.add_linear(network, x, weight, bias, dtype=dtype)


def _conv(network, x, weights, name, dtype, quant, stride=(1, 1), padding=(0, 0)):
    """Conv2d layer ``name``; FP8 through ``quant`` when it selects the layer."""
    weight, bias = weights[f"{name}.weight"], weights.get(f"{name}.bias")
    if quant is not None and quant.should_quantize(name):
        return quant.conv2d(
            network, x, weight, bias, name, stride=stride, padding=padding, dtype=dtype
        )
    return g.add_conv2d(network, x, weight, bias, stride=stride, padding=padding, dtype=dtype)


def _timestep_embedding(
    network,
    timestep,
    channels: int,
    max_period: float = 10000.0,
    dtype=np.float32,
    freq_shift: float = 0.0,
    flip_sin_to_cos: bool = True,
):
    """Sinusoidal embedding, cos first then sin, matching diffusers' flip_sin_to_cos."""
    half = channels // 2
    denominator = half - freq_shift
    if not math.isfinite(denominator) or denominator <= 0:
        raise ValueError("Invalid LCM UNet timestep frequency shift")
    frequencies = np.exp(
        -math.log(max_period) * np.arange(half, dtype=np.float32) / denominator
    ).reshape(1, half)
    table = g.add_constant(network, (1, half), frequencies, dtype=dtype)
    angles = network.add_elementwise(
        timestep, g._retype(network, table, timestep.dtype), trt.ElementWiseOperation.PROD
    ).get_output(0)
    cos = network.add_unary(angles, trt.UnaryOperation.COS).get_output(0)
    sin = network.add_unary(angles, trt.UnaryOperation.SIN).get_output(0)
    ordered = [cos, sin] if flip_sin_to_cos else [sin, cos]
    if channels % 2:
        ordered.append(g.add_constant(network, (1, 1), np.zeros((1, 1)), dtype=dtype))
    return g.concat(network, ordered, axis=1)


def _added_conditioning(network, pooled, time_ids, weights, cfg, dtype, quant=None):
    """SDXL's "text_time" embedding, added to the timestep embedding.

    The six micro-conditioning values are (original_h, original_w, crop_top,
    crop_left, target_h, target_w). Each is embedded with the same sinusoid the
    timestep uses, the six are flattened, and the pooled text vector goes in
    front: 1280 + 6 * 256 = 2816, exactly
    ``projection_class_embeddings_input_dim``.
    """
    width = cfg["addition_time_embed_dim"]
    count = cfg["addition_time_ids"]
    flat = network.add_shuffle(time_ids)
    flat.reshape_dims = (count, 1)
    embedded = _timestep_embedding(network, flat.get_output(0), width, dtype=dtype)
    merged = network.add_shuffle(embedded)
    merged.reshape_dims = (1, count * width)
    combined = g.concat(network, [pooled, merged.get_output(0)], axis=1)

    expected = cfg["projection_class_embeddings_input_dim"]
    actual = int(np.asarray(weights["add_embedding.linear_1.weight"]).shape[1])
    if actual != expected:
        raise ValueError(f"add_embedding expects {actual} inputs but the config says {expected}")

    out = _linear(network, combined, weights, "add_embedding.linear_1", dtype, quant)
    out = g.add_silu(network, out)
    return _linear(network, out, weights, "add_embedding.linear_2", dtype, quant)


def _resnet(network, x, temb, weights, prefix, groups, eps, dtype, quant=None):
    """ResnetBlock2D, including the timestep term a VAE resnet does not have."""
    residual = x
    h = g.add_group_norm(
        network,
        x,
        weights[f"{prefix}.norm1.weight"],
        weights[f"{prefix}.norm1.bias"],
        groups,
        eps,
        dtype=dtype,
    )
    h = g.add_silu(network, h)
    h = _conv(network, h, weights, f"{prefix}.conv1", dtype, quant, padding=(1, 1))

    # The time embedding enters here, broadcast over height and width.
    scale = _linear(
        network, g.add_silu(network, temb), weights, f"{prefix}.time_emb_proj", dtype, quant
    )
    channels = int(np.asarray(weights[f"{prefix}.time_emb_proj.weight"]).shape[0])
    reshaped = network.add_shuffle(scale)
    reshaped.reshape_dims = (1, channels, 1, 1)
    h = g.add_sum(network, h, reshaped.get_output(0))

    h = g.add_group_norm(
        network,
        h,
        weights[f"{prefix}.norm2.weight"],
        weights[f"{prefix}.norm2.bias"],
        groups,
        eps,
        dtype=dtype,
    )
    h = g.add_silu(network, h)
    h = _conv(network, h, weights, f"{prefix}.conv2", dtype, quant, padding=(1, 1))

    if f"{prefix}.conv_shortcut.weight" in weights:
        residual = _conv(network, residual, weights, f"{prefix}.conv_shortcut", dtype, quant)
    return g.add_sum(network, h, residual)


def _attention(
    network,
    x,
    context,
    weights,
    prefix,
    heads,
    groups,
    eps,
    dtype,
    linear_projection=False,
    quant=None,
):
    """Transformer2DModel: GroupNorm, in-projection, blocks, out-projection, residual.

    ``linear_projection`` swaps the 1x1 convolutions for linear layers, which
    also moves them to the other side of the reshape: SD 1.5 projects while
    still spatial, SDXL projects after the tokens are laid out.
    """
    residual = x
    shape = tuple(int(v) for v in x.shape)
    height, width = shape[2], shape[3]

    h = g.add_group_norm(
        network,
        x,
        weights[f"{prefix}.norm.weight"],
        weights[f"{prefix}.norm.bias"],
        groups,
        eps,
        dtype=dtype,
    )
    if linear_projection:
        h = g.spatial_to_tokens(network, h)
        h = _linear(network, h, weights, f"{prefix}.proj_in", dtype, quant)
    else:
        h = _conv(network, h, weights, f"{prefix}.proj_in", dtype, quant)
        h = g.spatial_to_tokens(network, h)

    index = 0
    while f"{prefix}.transformer_blocks.{index}.norm1.weight" in weights:
        block = f"{prefix}.transformer_blocks.{index}"
        channels = int(np.asarray(weights[f"{block}.attn1.to_q.weight"]).shape[0])
        head_dim = channels // heads
        tokens = height * width

        normed = g.add_layer_norm(
            network,
            h,
            weights[f"{block}.norm1.weight"],
            weights[f"{block}.norm1.bias"],
            1e-5,
            dtype=dtype,
        )
        h = g.add_sum(
            network,
            _cross_attention(
                network,
                normed,
                normed,
                weights,
                f"{block}.attn1",
                heads,
                head_dim,
                tokens,
                tokens,
                dtype,
                quant,
            ),
            h,
        )

        normed = g.add_layer_norm(
            network,
            h,
            weights[f"{block}.norm2.weight"],
            weights[f"{block}.norm2.bias"],
            1e-5,
            dtype=dtype,
        )
        context_len = int(tuple(context.shape)[1])
        h = g.add_sum(
            network,
            _cross_attention(
                network,
                normed,
                context,
                weights,
                f"{block}.attn2",
                heads,
                head_dim,
                tokens,
                context_len,
                dtype,
                quant,
            ),
            h,
        )

        normed = g.add_layer_norm(
            network,
            h,
            weights[f"{block}.norm3.weight"],
            weights[f"{block}.norm3.bias"],
            1e-5,
            dtype=dtype,
        )
        inner = g.gate_projection(
            network, _linear(network, normed, weights, f"{block}.ff.net.0.proj", dtype, quant)
        )
        h = g.add_sum(
            network, _linear(network, inner, weights, f"{block}.ff.net.2", dtype, quant), h
        )
        index += 1

    if linear_projection:
        h = _linear(network, h, weights, f"{prefix}.proj_out", dtype, quant)
        h = g.tokens_to_spatial(network, h, height, width)
    else:
        h = g.tokens_to_spatial(network, h, height, width)
        h = _conv(network, h, weights, f"{prefix}.proj_out", dtype, quant)
    return g.add_sum(network, h, residual)


def _cross_attention(
    network,
    query_source,
    kv_source,
    weights,
    prefix,
    heads,
    head_dim,
    query_len,
    kv_len,
    dtype,
    quant=None,
):
    """attn1 passes the same tensor twice; attn2 keys and values on the text context."""
    query = g.split_heads(
        network,
        _linear(network, query_source, weights, f"{prefix}.to_q", dtype, quant),
        query_len,
        heads,
        head_dim,
    )
    key = g.split_heads(
        network,
        _linear(network, kv_source, weights, f"{prefix}.to_k", dtype, quant),
        kv_len,
        heads,
        head_dim,
    )
    value = g.split_heads(
        network,
        _linear(network, kv_source, weights, f"{prefix}.to_v", dtype, quant),
        kv_len,
        heads,
        head_dim,
    )
    context = g.merge_heads(
        network,
        g.add_attention(network, query, key, value, 1.0 / math.sqrt(head_dim)),
        query_len,
        heads * head_dim,
    )
    return _linear(network, context, weights, f"{prefix}.to_out.0", dtype, quant)


def _has(weights, prefix: str) -> bool:
    return any(key.startswith(prefix) for key in weights)


def build_unet(network, weights, cfg, dtype, work_trt, quant=None):
    """Assemble the denoiser and return its output tensor.

    ``quant`` is an optional FP8 context (see ``quantization``) that takes over the
    Conv2d and Linear layers it selects; without it every layer is built in ``dtype``.
    """
    groups = cfg["norm_num_groups"]
    eps = 1e-5
    channels = cfg["block_out_channels"]
    linear_projection = bool(cfg.get("use_linear_projection", False))
    # SD 1.5 states one head count for the whole model; SDXL states one per
    # level and mirrors the list on the way up, the way diffusers does.
    head_counts = cfg["attention_head_dim"]
    if not isinstance(head_counts, (list, tuple)):
        head_counts = [head_counts] * len(channels)
    head_counts = list(head_counts)
    up_head_counts = list(reversed(head_counts))
    layers = cfg["layers_per_block"]
    latent = cfg["sample_size"]

    sample = network.add_input("sample", trt.float32, (1, cfg["in_channels"], latent, latent))
    timestep = network.add_input("timestep", trt.float32, (1, 1))
    context = network.add_input(
        "encoder_hidden_states", trt.float32, (1, cfg["context_length"], cfg["cross_attention_dim"])
    )
    pooled = time_ids = None
    if cfg.get("addition_embed_type") == "text_time":
        pooled = network.add_input("text_embeds", trt.float32, (1, cfg["pooled_projection_dim"]))
        time_ids = network.add_input("time_ids", trt.float32, (1, cfg["addition_time_ids"]))
    x = sample if sample.dtype == work_trt else network.add_cast(sample, work_trt).get_output(0)
    ctx = (
        context if context.dtype == work_trt else network.add_cast(context, work_trt).get_output(0)
    )
    t = (
        timestep
        if timestep.dtype == work_trt
        else network.add_cast(timestep, work_trt).get_output(0)
    )

    temb = _timestep_embedding(
        network,
        t,
        channels[0],
        dtype=dtype,
        freq_shift=cfg.get("freq_shift", 0),
        flip_sin_to_cos=cfg.get("flip_sin_to_cos", True),
    )
    condition = network.add_input("timestep_cond", trt.float32, (1, cfg["time_cond_proj_dim"]))
    if condition.dtype != work_trt:
        condition = network.add_cast(condition, work_trt).get_output(0)
    projected = g.add_linear(
        network, condition, weights["time_embedding.cond_proj.weight"], None, dtype=dtype
    )
    temb = g.add_sum(network, temb, projected)
    temb = _linear(network, temb, weights, "time_embedding.linear_1", dtype, quant)
    temb = g.add_silu(network, temb)
    temb = _linear(network, temb, weights, "time_embedding.linear_2", dtype, quant)
    if pooled is not None:
        pooled_w = (
            pooled if pooled.dtype == work_trt else network.add_cast(pooled, work_trt).get_output(0)
        )
        ids_w = (
            time_ids
            if time_ids.dtype == work_trt
            else network.add_cast(time_ids, work_trt).get_output(0)
        )
        temb = g.add_sum(
            network, temb, _added_conditioning(network, pooled_w, ids_w, weights, cfg, dtype, quant)
        )

    h = _conv(network, x, weights, "conv_in", dtype, quant, padding=(1, 1))
    # conv_in's output is the first skip, before any block runs.
    skips = [h]

    for block in range(len(channels)):
        for layer in range(layers):
            h = _resnet(
                network,
                h,
                temb,
                weights,
                f"down_blocks.{block}.resnets.{layer}",
                groups,
                eps,
                dtype,
                quant,
            )
            if _has(weights, f"down_blocks.{block}.attentions.{layer}."):
                h = _attention(
                    network,
                    h,
                    ctx,
                    weights,
                    f"down_blocks.{block}.attentions.{layer}",
                    head_counts[block],
                    groups,
                    eps,
                    dtype,
                    linear_projection=linear_projection,
                    quant=quant,
                )
            skips.append(h)
        if _has(weights, f"down_blocks.{block}.downsamplers.0."):
            h = _conv(
                network,
                h,
                weights,
                f"down_blocks.{block}.downsamplers.0.conv",
                dtype,
                quant,
                stride=(2, 2),
                padding=(1, 1),
            )
            skips.append(h)

    h = _resnet(network, h, temb, weights, "mid_block.resnets.0", groups, eps, dtype, quant)
    h = _attention(
        network,
        h,
        ctx,
        weights,
        "mid_block.attentions.0",
        head_counts[-1],
        groups,
        eps,
        dtype,
        linear_projection=linear_projection,
        quant=quant,
    )
    h = _resnet(network, h, temb, weights, "mid_block.resnets.1", groups, eps, dtype, quant)

    pushed = len(skips)
    popped = 0
    for block in range(len(channels)):
        take = layers + 1
        available = skips[-take:]
        skips = skips[:-take]
        popped += take
        for layer in range(take):
            # Inside the block the skips are consumed from the end.
            h = g.concat(network, [h, available.pop()], axis=1)
            h = _resnet(
                network,
                h,
                temb,
                weights,
                f"up_blocks.{block}.resnets.{layer}",
                groups,
                eps,
                dtype,
                quant,
            )
            if _has(weights, f"up_blocks.{block}.attentions.{layer}."):
                h = _attention(
                    network,
                    h,
                    ctx,
                    weights,
                    f"up_blocks.{block}.attentions.{layer}",
                    up_head_counts[block],
                    groups,
                    eps,
                    dtype,
                    linear_projection=linear_projection,
                    quant=quant,
                )
        if _has(weights, f"up_blocks.{block}.upsamplers.0."):
            target = tuple(int(v) for v in skips[-1].shape)
            # Diffusers uses the next skip size, including odd spatial dimensions.
            h = g.add_resize_nearest(network, h, (target[2], target[3]))
            h = _conv(
                network,
                h,
                weights,
                f"up_blocks.{block}.upsamplers.0.conv",
                dtype,
                quant,
                padding=(1, 1),
            )
    if skips or popped != pushed:
        raise ValueError(
            f"UNet skip stack did not balance: pushed {pushed}, popped {popped}, "
            f"{len(skips)} left over"
        )

    h = g.add_group_norm(
        network,
        h,
        weights["conv_norm_out.weight"],
        weights["conv_norm_out.bias"],
        groups,
        eps,
        dtype=dtype,
    )
    h = g.add_silu(network, h)
    h = _conv(network, h, weights, "conv_out", dtype, quant, padding=(1, 1))
    if h.dtype != trt.float32:
        h = network.add_cast(h, trt.float32).get_output(0)
    h.name = "out_sample"
    network.mark_output(h)
    return h
