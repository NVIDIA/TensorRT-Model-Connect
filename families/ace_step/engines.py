# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption conditioning, flow matching, and Oobleck decoding graphs."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .graph import BF16, FP32, Graph, read_weights
from .precision import blocked_attention, normalized_kernel
from .support import transformer_shards

ACOUSTIC_CHANNELS = 64
LATENT_FRAMES = 750
SAMPLE_RATE = 48000
SAMPLES_PER_LATENT = 1920
MAX_PROMPT = 256


def _rotary(g, length, *, qwen=False):
    inv = np.float32(1) / np.power(np.float32(1e6), np.arange(0, 128, 2, dtype=np.float32) / 128)
    phase = np.arange(length, dtype=np.float32)[:, None] * inv
    phase = np.concatenate([phase, phase], axis=-1)[None, None, :, :]
    if qwen:
        return g.const(np.cos(phase), BF16), g.const(np.sin(phase), BF16)
    # The reference rounds cos/sin to BF16 before widening the rotary products.
    return tuple(g.cast(g.const(f(phase), BF16), FP32) for f in (np.cos, np.sin))


def _mask(g, length, *, causal=False, window=None):
    blocked = blocked_attention(length, causal=causal, window=window)
    return g.const(np.where(blocked, -1e30, 0)[None, None, None, :, :])


def _encoder(g, x, prefix, length, layers, heads, *, qwen=False):
    rotation = _rotary(g, length, qwen=qwen)
    causal_mask = _mask(g, length, causal=True) if qwen else None
    sliding_mask = _mask(g, length, window=128) if not qwen and length > 128 else None
    for index in range(layers):
        layer = f"{prefix}layers.{index}"
        h = g.rms(x, layer + ".input_layernorm")
        mask = causal_mask if qwen else sliding_mask if index % 2 == 0 else None
        x = g.add(
            x,
            g.attention(
                h, h, layer + ".self_attn", heads, 8, rotation=rotation, mask=mask, qwen=qwen
            ),
        )
        h = g.rms(x, layer + ".post_attention_layernorm")
        x = g.add(x, g.swiglu(h, layer + ".mlp"))
    return g.rms(x, prefix + "norm")


def _silence_latent(weights):
    latent = weights["silence_latent"]
    if (
        latent.ndim != 3
        or latent.shape[0] != 1
        or latent.shape[1] < LATENT_FRAMES
        or latent.shape[2] != ACOUSTIC_CHANNELS
    ):
        raise ValueError("ACE-Step silence_latent must contain at least 750 frames of 64 channels")
    return latent[:, :LATENT_FRAMES, :]


def build_conditioner(root, section, lyric_ids, verbose):
    weights = read_weights(
        root / "text_encoder/model.safetensors",
        root / "condition_encoder/diffusion_pytorch_model.safetensors",
    )
    embedding = weights["embed_tokens.weight"]
    if embedding.shape != (151669, 1024):
        raise ValueError("ACE-Step text embedding must have shape (151669, 1024)")
    silence_latent = _silence_latent(weights)
    g = Graph(weights, verbose)
    vocab = g.const(embedding, BF16)
    ids = g.net.add_input("prompt_ids", trt.int32, (1, MAX_PROMPT))
    prompt = g.gather_embedding(ids, vocab)
    prompt = _encoder(g, prompt, "", MAX_PROMPT, 28, 16, qwen=True)
    prompt = g.linear(prompt, "text_projector")
    lyric = g.gather_embedding(g.const(np.array([lyric_ids]), trt.int32), vocab)
    lyric = g.linear(lyric, "lyric_encoder.embed_tokens", bias=True)
    lyric = _encoder(g, lyric, "lyric_encoder.", len(lyric_ids), 8, 16)
    silence = g.const(silence_latent, BF16)
    timbre = g.linear(silence, "timbre_encoder.embed_tokens", bias=True)
    timbre = _encoder(g, timbre, "timbre_encoder.", LATENT_FRAMES, 4, 16)
    timbre = g.slice(timbre, 1, 0, 1)
    g.write(g.concat([lyric, timbre, prompt], 1), "condition", section)


def _timestep(g, t, name):
    frequency = np.exp(-np.log(10000.0) * np.arange(128) / 128).astype(np.float32)
    phase = g.mul(g.cast(g.mul(t, g.scalar(t, 1000)), FP32), g.const(frequency[None, :]))
    sine = g.unary(phase, trt.UnaryOperation.SIN)
    cosine = g.unary(phase, trt.UnaryOperation.COS)
    h = g.linear(g.cast(g.concat([cosine, sine], 1), BF16), name + ".linear_1", bias=True)
    h = g.linear(g.silu(h), name + ".linear_2", bias=True)
    projected = g.linear(g.silu(h), name + ".time_proj", bias=True)
    return g.reshape(h, (1, 1, 2560)), g.reshape(projected, (1, 6, 2560))


def _modulate(g, h, scale, shift):
    return g.add(g.mul(h, g.add(g.scalar(scale, 1), scale)), shift)


def build_flow(root, section, lyric_length, verbose, fp8_scales=None):
    weights = read_weights(*transformer_shards(root))
    condition_weights = read_weights(root / "condition_encoder/diffusion_pytorch_model.safetensors")
    silence = _silence_latent(condition_weights)
    g = Graph(weights, verbose, fp8_scales)
    # The FP32 attention matmuls run as TF32: the DiT step is about 1.2x faster, and the
    # reference itself computes attention in BF16.
    g.config.set_flag(trt.BuilderFlag.TF32)
    latent = g.net.add_input("latents", FP32, (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))
    sigma = g.net.add_input("sigma", FP32, (1, 1))
    delta = g.net.add_input("delta", FP32, (1, 1, 1))
    context_length = lyric_length + 1 + MAX_PROMPT
    condition = g.net.add_input("condition", FP32, (1, context_length, 2048))
    condition_mask = g.net.add_input("condition_mask", FP32, (1, 1, 1, 1, context_length))
    condition = g.linear(g.cast(condition, BF16), "condition_embedder", bias=True)
    # With no source audio, the reference uses encoded silence and an all-ones chunk mask.
    source = g.const(
        np.concatenate([silence, np.ones(silence.shape, dtype=np.float32)], axis=-1), BF16
    )
    noise = g.cast(latent, BF16)
    h = g.concat([source, noise], 2)
    h = g.reshape(h, (1, LATENT_FRAMES // 2, 2, 192))
    h = g.reshape(g.transpose(h, (0, 1, 3, 2)), (1, LATENT_FRAMES // 2, 384))
    weights["patch.weight"] = weights["proj_in_conv.weight"].reshape(2560, 384)
    weights["patch.bias"] = weights["proj_in_conv.bias"]
    h = g.linear(h, "patch", bias=True)

    time, modulation = _timestep(g, g.cast(sigma, BF16), "time_embed")
    reference_time, reference_modulation = _timestep(g, g.const([[0]], BF16), "time_embed_r")
    time = g.add(time, reference_time)
    modulation = g.add(modulation, reference_modulation)
    positions = LATENT_FRAMES // 2
    rotation = _rotary(g, positions)
    sliding = _mask(g, positions, window=128)
    for index in range(32):
        layer = f"layers.{index}"
        params = g.add(g.const(weights[layer + ".scale_shift_table"], BF16), modulation)
        s_attn, a_attn, g_attn, s_ffn, a_ffn, g_ffn = (g.slice(params, 1, i, 1) for i in range(6))
        x = _modulate(g, g.rms(h, layer + ".self_attn_norm"), a_attn, s_attn)
        x = g.attention(
            x,
            x,
            layer + ".self_attn",
            32,
            8,
            rotation=rotation,
            mask=sliding if index % 2 == 0 else None,
        )
        h = g.add(h, g.mul(x, g_attn))
        x = g.rms(h, layer + ".cross_attn_norm")
        h = g.add(h, g.attention(x, condition, layer + ".cross_attn", 32, 8, mask=condition_mask))
        x = _modulate(g, g.rms(h, layer + ".mlp_norm"), a_ffn, s_ffn)
        h = g.add(h, g.mul(g.swiglu(x, layer + ".mlp"), g_ffn))

    params = g.add(g.const(weights["scale_shift_table"], BF16), time)
    h = _modulate(g, g.rms(h, "norm_out"), g.slice(params, 1, 1, 1), g.slice(params, 1, 0, 1))
    # ConvTranspose with kernel == stride is a linear map to two consecutive frames.
    weights["unpatch.weight"] = (
        weights["proj_out_conv.weight"].transpose(2, 1, 0).reshape(128, 2560)
    )
    weights["unpatch.bias"] = np.tile(weights["proj_out_conv.bias"], 2)
    velocity = g.reshape(g.linear(h, "unpatch", bias=True), (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))
    # The scheduler updates in FP32, then returns the model's BF16 dtype.
    displacement = g.cast(g.mul(delta, g.cast(velocity, FP32)), BF16)
    next_latent = g.add(g.cast(noise, FP32), g.cast(displacement, FP32))
    g.write(g.cast(next_latent, BF16), "next_latents", section)


def _convolve(g, x, name, *, stride=1, pad=0, dilation=1, transpose=False):
    weight = normalized_kernel(g.weights[name + ".weight_g"], g.weights[name + ".weight_v"])
    channels = weight.shape[1 if transpose else 0]
    kernel = (1, weight.shape[-1])
    bias = g.weights.get(name + ".bias")
    weight = np.ascontiguousarray(weight)
    g.anchors.append(weight)
    trt_weight = trt.Weights(weight)
    if bias is not None:
        bias = np.ascontiguousarray(bias, dtype=np.float32)
        g.anchors.append(bias)
    trt_bias = trt.Weights(bias) if bias is not None else trt.Weights(FP32)
    if transpose:
        layer = g.net.add_deconvolution_nd(x, channels, kernel, trt_weight, trt_bias)
    else:
        layer = g.net.add_convolution_nd(x, channels, kernel, trt_weight, trt_bias)
        layer.dilation_nd = (1, dilation)
    layer.stride_nd = (1, stride)
    layer.padding_nd = (0, pad)
    return layer.get_output(0)


def _snake(g, x, name):
    alpha = np.exp(g.weights[name + ".alpha"].astype(np.float32))[:, :, None, :]
    beta = np.exp(g.weights[name + ".beta"].astype(np.float32))[:, :, None, :]
    arg = g.mul(x, g.const(alpha))
    periodic = g.unary(arg, trt.UnaryOperation.SIN)
    return g.add(x, g.mul(g.mul(periodic, periodic), g.const(1 / (beta + 1e-9))))


def build_decoder(root, section, verbose):
    weights = read_weights(root / "vae/diffusion_pytorch_model.safetensors")
    g = Graph(weights, verbose)
    # TF32 convolutions: about 5x faster than strict FP32, and the waveform stays within
    # cosine 0.9999997 of it.
    g.config.set_flag(trt.BuilderFlag.TF32)
    latents = g.net.add_input("latents", FP32, (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))
    x = g.reshape(g.transpose(latents, (0, 2, 1)), (1, ACOUSTIC_CHANNELS, 1, LATENT_FRAMES))
    x = _convolve(g, x, "decoder.conv1", pad=3)
    for index, stride in enumerate((10, 6, 4, 4, 2)):
        block = f"decoder.block.{index}"
        x = _snake(g, x, block + ".snake1")
        x = _convolve(g, x, block + ".conv_t1", stride=stride, pad=stride // 2, transpose=True)
        for stage, dilation in enumerate((1, 3, 9), start=1):
            residual = f"{block}.res_unit{stage}"
            y = _snake(g, x, residual + ".snake1")
            y = _convolve(g, y, residual + ".conv1", pad=3 * dilation, dilation=dilation)
            y = _snake(g, y, residual + ".snake2")
            y = _convolve(g, y, residual + ".conv2")
            x = g.add(x, y)
    x = _convolve(g, _snake(g, x, "decoder.snake1"), "decoder.conv2", pad=3)
    g.write(g.reshape(x, (2, LATENT_FRAMES * SAMPLES_PER_LATENT)), "pcm", section)
