# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MobileCLIP token embeddings, RepMixer blocks and bidirectional attention."""

import numpy as np
import tensorrt as trt
from .quantization import configure_fp8_build
from .text_graph import Graph


def compile_text(weights, config, verbose=False, debug=False, length=32, quant_ctx=None):
    c = config["text_config"]
    hidden = c["hidden_size"]
    p = "text_encoder"
    logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(logger)
    n = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    options = builder.create_builder_config()
    options.builder_optimization_level = 3
    options.clear_flag(trt.BuilderFlag.TF32)
    configure_fp8_build(options, quant_ctx)
    g = Graph(n, weights)
    ids = n.add_input("input_ids", trt.int32, (1, length))
    mask = n.add_input("attention_mask", trt.int32, (1, length))
    x = n.add_gather(
        g.constant(g.weight(p + ".embeddings.token_embedding.weight")), ids, 0
    ).get_output(0)
    position = g.constant(g.weight(p + ".embeddings.position_embedding.position_embedding"))
    if length != c["max_position_embeddings"]:
        interpolation = n.add_resize(position)
        interpolation.resize_mode = trt.InterpolationMode.LINEAR
        interpolation.coordinate_transformation = trt.ResizeCoordinateTransformation.HALF_PIXEL
        interpolation.shape = (1, 1, length, hidden)
        position = interpolation.get_output(0)
    x = g.add(x, g.reshape(position, (1, length, hidden)))
    observed = n.add_cast(mask, trt.float32).get_output(0)
    additive = g.reshape(
        g.mul(g.sub(g.constant(np.ones((1, length), np.float32)), observed), -1e30),
        (1, 1, 1, length),
    )

    def conv(value, name, groups=1):
        w = g.weight(name + ".weight")
        bias = trt.Weights(g.weight(name + ".bias")) if name + ".bias" in weights else trt.Weights()
        layer = n.add_convolution_nd(value, w.shape[0], w.shape[-2:], trt.Weights(w), bias)
        layer.num_groups = groups
        layer.padding_nd = (0, w.shape[-1] // 2)
        return layer.get_output(0)

    def batch_norm(value, name):
        scale = g.weight(name + ".weight") / np.sqrt(
            g.weight(name + ".running_var") + np.float32(1e-5)
        )
        shift = g.weight(name + ".bias") - g.weight(name + ".running_mean") * scale
        return g.add(
            g.mul(value, g.constant(scale[None, :, None, None])),
            g.constant(shift[None, :, None, None]),
        )

    for i in range(c["num_hidden_layers"]):
        b = f"{p}.layers.{i}"
        if c["use_repmixer_blocks"] and i in (0, c["num_hidden_layers"] - 1):
            x = g.reshape(g.transpose(x, (0, 2, 1)), (1, hidden, 1, length))
            a = b + ".token_mixer"
            mixed = batch_norm(conv(x, a + ".mixer.conv", hidden), a + ".mixer.batchnorm_conv")
            mixed = g.add(mixed, batch_norm(x, a + ".mixer.batchnorm_skip"))
            update = g.sub(mixed, batch_norm(x, a + ".reference_batchnorm"))
            x = g.add(x, g.mul(update, g.constant(g.weight(a + ".layer_scale")[None])))
            a = b + ".conv_feed_forward"
            y = batch_norm(conv(x, a + ".depthwise_conv", hidden), a + ".depthwise_batchnorm")
            y = conv(g.gelu(conv(y, a + ".mlp.fc1")), a + ".mlp.fc2")
            x = g.add(x, g.mul(y, g.constant(g.weight(b + ".layer_scale")[None])))
            x = g.transpose(g.reshape(x, (1, hidden, length)), (0, 2, 1))
        else:
            y = g.norm(x, b + ".layer_norm1", c["layer_norm_eps"])
            # q, k and v read one layer-norm output: in FP8 they share one Quantize and one
            # input scale (module ``self_attn.qkv``), each with its own weight scale.
            qkv = b + ".self_attn.qkv"
            q, k, v = [
                g.linear(y, f"{b}.self_attn.{name}", quant=quant_ctx, module=qkv, part=part)
                for part, name in enumerate(("q_proj", "k_proj", "v_proj"))
            ]
            y = g.attention(
                q,
                k,
                v,
                c["num_attention_heads"],
                c["num_attention_heads"],
                hidden // c["num_attention_heads"],
                additive,
            )
            x = g.add(x, g.linear(y, b + ".self_attn.out_proj", quant=quant_ctx))
            y = g.norm(x, b + ".layer_norm2", c["layer_norm_eps"])
            inner = g.gelu(g.linear(y, b + ".mlp.fc1", quant=quant_ctx))
            x = g.add(x, g.linear(inner, b + ".mlp.fc2", quant=quant_ctx))
        if debug:
            g.output(x, f"text_layer_{i}")
    x = g.norm(x, p + ".final_layer_norm", c["layer_norm_eps"])
    if debug:
        g.output(x, "text_hidden")
    g.output(g.linear(x, "text_projection"), "sam3_text_features")
    plan = builder.build_serialized_network(n, options)
    if plan is None:
        raise RuntimeError("sam3_lite_text text TensorRT build failed")
    return bytes(plan)
