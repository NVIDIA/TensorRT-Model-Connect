# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard SkyReels V2 text-to-video diffusion transformer."""

import tensorrt as trt

from .checkpoint import BLOCKS, FREQ_DIM, HEAD_DIM, HEADS, HIDDEN, NORM_EPS, TEXT_DIM
from .graph import Graph
from .position import rotary_tables
from .precision import add_precision_layer
from .profile import TEXT_LENGTH
from .weights import dit_shapes, open_shards


def _heads(graph, tensor, length):
    return graph.reshape(tensor, (1, length, HEADS, HEAD_DIM), after=[0, 2, 1, 3])


def _rope(graph, tensor, coefficients, name):
    # Preserve both FP32 products before adding or subtracting a rotary pair.
    values = graph.cast(tensor, trt.bfloat16)
    return add_precision_layer(graph, "rotary", [values, *coefficients], name)


def _attention(graph, weights, prefix, hidden, context, rope=None, quant=None):
    query_length = hidden.shape[0]
    context_length = context.shape[0]

    query = _linear(graph, weights, f"{prefix}.to_q", hidden, quant=quant)
    key = _linear(graph, weights, f"{prefix}.to_k", context, quant=quant)
    value = _linear(graph, weights, f"{prefix}.to_v", context, quant=quant)
    query = _heads(
        graph,
        graph.rms_norm(
            query, weights(f"{prefix}.norm_q.weight"), NORM_EPS, round_before_affine=False
        ),
        query_length,
    )
    key = _heads(
        graph,
        graph.rms_norm(
            key, weights(f"{prefix}.norm_k.weight"), NORM_EPS, round_before_affine=False
        ),
        context_length,
    )
    value = _heads(graph, value, context_length)
    if rope is not None:
        query = _rope(graph, query, rope, f"{prefix}.rope_query")
        key = _rope(graph, key, rope, f"{prefix}.rope_key")
    # cuDNN applies logit scaling inside memory-bounded SDPA, using FP32
    # without rounding a pre-scaled query to BF16.
    output = add_precision_layer(graph, "attention", [query, key, value], f"{prefix}.sdpa")
    rows = graph.reshape(output, (query_length, HIDDEN), before=[0, 2, 1, 3])
    return _linear(graph, weights, f"{prefix}.to_out.0", rows, quant=quant)


def _linear(graph, weights, prefix, tensor, *, dtype=trt.bfloat16, quant=None):
    weight, bias = weights(f"{prefix}.weight"), weights(f"{prefix}.bias")
    if quant is not None and quant.quantized(prefix):
        return quant.linear(graph, tensor, weight, bias, prefix)
    return graph.linear(tensor, weight, bias, dtype=dtype)


def _modulation(graph, value, table, rows):
    expanded = graph.add(
        graph.reshape(graph.cast(value, trt.float32), (rows, HIDDEN)),
        graph.constant(table.reshape(rows, HIDDEN)),
    )
    return [
        graph.net.add_slice(expanded, (row, 0), (1, HIDDEN), (1, 1)).get_output(0)
        for row in range(rows)
    ]


def _adaptive_norm(graph, hidden, shift, scale):
    normed = graph.layer_norm(hidden, HIDDEN, NORM_EPS)
    return graph.add(graph.product(normed, graph.add(graph.scalar(1.0, 2), scale)), shift)


def _residual(graph, hidden, update, gate=None):
    update = graph.cast(update, trt.float32)
    if gate is not None:
        update = graph.product(update, gate)
    return graph.cast(graph.add(graph.cast(hidden, trt.float32), update), trt.bfloat16)


def _block(graph, weights, index, hidden, context, modulation, rope, quant=None):
    prefix = f"blocks.{index}"
    shift1, scale1, gate1, shift2, scale2, gate2 = _modulation(
        graph, modulation, weights(f"{prefix}.scale_shift_table"), 6
    )
    normalized = _adaptive_norm(graph, hidden, shift1, scale1)
    self_attn_input = graph.cast(normalized, trt.bfloat16)
    update = _attention(
        graph, weights, f"{prefix}.attn1", self_attn_input, self_attn_input, rope, quant
    )
    hidden = _residual(graph, hidden, update, gate1)

    normalized = graph.layer_norm(
        hidden, HIDDEN, NORM_EPS, weights(f"{prefix}.norm2.weight"), weights(f"{prefix}.norm2.bias")
    )
    hidden = _residual(
        graph,
        hidden,
        _attention(graph, weights, f"{prefix}.attn2", normalized, context, quant=quant),
    )
    normalized = _adaptive_norm(graph, hidden, shift2, scale2)
    projected = _linear(graph, weights, f"{prefix}.ffn.net.0.proj", normalized, quant=quant)
    activated = graph.activate(projected, trt.ActivationType.GELU_TANH)
    return _residual(
        graph,
        hidden,
        _linear(graph, weights, f"{prefix}.ffn.net.2", activated, quant=quant),
        gate2,
    )


def _patch_projection(graph, patches, weight, bias):
    # The reference Conv3d stores the BF16 convolution result before adding
    # bias. Other projections follow the fused linear bias contract.
    projected = graph.linear(patches, weight)
    offset = graph.constant(bias.reshape(1, -1), trt.bfloat16)
    return add_precision_layer(graph, "patch_bias", [projected, offset], "patch_embedding.bias")


def _build(weights, profile, verbose, quant=None):
    graph = Graph(verbose=verbose)
    latent = graph.net.add_input("latents", trt.float32, profile.latent_shape)
    time = graph.net.add_input("time_features", trt.float32, (1, FREQ_DIM))
    text = graph.net.add_input("encoder_hidden_states", trt.float32, (1, TEXT_LENGTH, TEXT_DIM))
    _, _, frames, h, w = profile.latent_shape
    tokens = profile.token_count

    patch = graph.reshape(latent, (16, frames, h // 2, 2, w // 2, 2), after=[1, 2, 4, 0, 3, 5])
    patch = graph.reshape(patch, (tokens, 64))
    hidden = _patch_projection(
        graph,
        patch,
        weights("patch_embedding.weight").reshape(HIDDEN, 64),
        weights("patch_embedding.bias"),
    )
    cosine, sine = rotary_tables(profile)
    rope = (graph.constant(cosine[None, :, :]), graph.constant(sine[None, :, :]))

    prefix = "condition_embedder"
    time = _linear(graph, weights, f"{prefix}.time_embedder.linear_1", time, dtype=trt.float32)
    time = _linear(
        graph, weights, f"{prefix}.time_embedder.linear_2", graph.silu(time), dtype=trt.float32
    )
    time = graph.cast(time, trt.bfloat16)
    modulation = _linear(graph, weights, f"{prefix}.time_proj", graph.silu(time))
    text = graph.reshape(text, (TEXT_LENGTH, TEXT_DIM))
    text = _linear(graph, weights, f"{prefix}.text_embedder.linear_1", text)
    text = _linear(
        graph,
        weights,
        f"{prefix}.text_embedder.linear_2",
        graph.activate(text, trt.ActivationType.GELU_TANH),
    )
    for index in range(BLOCKS):
        hidden = _block(graph, weights, index, hidden, text, modulation, rope, quant)

    final_time = graph.net.add_concatenation([time, time])
    final_time.axis = 0
    shift, scale = _modulation(graph, final_time.get_output(0), weights("scale_shift_table"), 2)
    rows = _linear(graph, weights, "proj_out", _adaptive_norm(graph, hidden, shift, scale))
    rows = graph.reshape(rows, (frames, h // 2, w // 2, 2, 2, 16), after=[5, 0, 1, 3, 2, 4])
    graph.mark(graph.reshape(rows, profile.latent_shape), "noise_prediction")
    return graph.serialize("denoiser", 32, detailed=quant is not None)


def build_denoiser(directory, profile, verbose=False, quant=None):
    with open_shards(
        directory, "diffusion_pytorch_model.safetensors.index.json", dit_shapes()
    ) as shards:
        return _build(lambda name: shards[name].get_tensor(name), profile, verbose, quant)
