# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Caption conditioning, 2B Turbo flow matching, and Oobleck decoding graphs."""

from __future__ import annotations

import numpy as np
import tensorrt as trt

from .graph import BF16, FP32, Graph, read_silence_latent, read_weights
from .model import (
    condition_encoder_shapes,
    decoder_shapes,
    flow_shapes,
    text_encoder_shapes,
)
from .precision import blocked_attention, normalized_kernel

ACOUSTIC_CHANNELS = 64
LATENT_FRAMES = 750
SAMPLE_RATE = 48000
SAMPLES_PER_LATENT = 1920
MAX_PROMPT = 256
HIDDEN_SIZE = 2048
SLIDING_WINDOW = 128


def _rotary(g: Graph, length: int):
    inv = np.float32(1) / np.power(np.float32(1e6), np.arange(0, 128, 2, dtype=np.float32) / 128)
    phase = np.arange(length, dtype=np.float32)[:, None] * inv
    phase = np.concatenate([phase, phase], axis=-1)[None, None, :, :]
    return g.const(np.cos(phase), BF16), g.const(np.sin(phase), BF16)


def _mask(g: Graph, length: int, *, causal: bool = False, window: int | None = None):
    blocked = blocked_attention(length, causal=causal, window=window)
    return g.const(np.where(blocked, -1e30, 0)[None, None, None, :, :])


def _sliding_mask(g: Graph, length: int):
    return _mask(g, length, window=SLIDING_WINDOW)


def _encoder(g: Graph, x, prefix: str, length: int, layers: int, heads: int, *, causal: bool):
    rotation = _rotary(g, length)
    causal_mask = _mask(g, length, causal=True) if causal else None
    sliding_mask = _sliding_mask(g, length) if not causal and length > SLIDING_WINDOW else None
    for index in range(layers):
        layer = f"{prefix}layers.{index}"
        h = g.rms(x, layer + ".input_layernorm")
        mask = causal_mask if causal else sliding_mask if index % 2 == 0 else None
        x = g.add(
            x, g.attention(h, h, layer + ".self_attn", heads, 8, rotation=rotation, mask=mask)
        )
        h = g.rms(x, layer + ".post_attention_layernorm")
        x = g.add(x, g.swiglu(h, layer + ".mlp"))
    return g.rms(x, prefix + "norm")


def build_conditioner(root, section, lyric_ids, verbose: bool) -> None:
    text_weights = read_weights(
        root / "Qwen3-Embedding-0.6B/model.safetensors", text_encoder_shapes()
    )
    encoder_weights = read_weights(
        root / "acestep-v15-turbo/model.safetensors", condition_encoder_shapes()
    )
    overlap = set(text_weights).intersection(encoder_weights)
    if overlap:
        raise ValueError(f"duplicate ACE-Step 1.5 conditioner tensor: {sorted(overlap)[0]}")
    weights = {**text_weights, **encoder_weights}
    embedding = weights["embed_tokens.weight"]
    silence_latent = read_silence_latent(
        root / "acestep-v15-turbo/silence_latent.pt", LATENT_FRAMES, ACOUSTIC_CHANNELS
    )
    g = Graph(weights, verbose)
    vocab = g.const(embedding, BF16)
    ids = g.net.add_input("prompt_ids", trt.int32, (1, MAX_PROMPT))
    prompt = g.gather_embedding(ids, vocab)
    prompt = _encoder(g, prompt, "", MAX_PROMPT, 28, 16, causal=True)
    prompt = g.linear(prompt, "encoder.text_projector")

    lyric = g.gather_embedding(g.const(np.array([lyric_ids]), trt.int32), vocab)
    lyric = g.linear(lyric, "encoder.lyric_encoder.embed_tokens", bias=True)
    lyric = _encoder(g, lyric, "encoder.lyric_encoder.", len(lyric_ids), 8, 16, causal=False)

    silence = g.const(silence_latent, BF16)
    timbre = g.linear(silence, "encoder.timbre_encoder.embed_tokens", bias=True)
    timbre = _encoder(g, timbre, "encoder.timbre_encoder.", LATENT_FRAMES, 4, 16, causal=False)
    timbre = g.slice(timbre, 1, 0, 1)
    condition_length = len(lyric_ids) + 1 + MAX_PROMPT
    g.write(
        g.concat([lyric, timbre, prompt], 1),
        "condition",
        section,
        expected_inputs={"prompt_ids": (trt.int32, (1, MAX_PROMPT))},
        expected_outputs={"condition": (FP32, (1, condition_length, HIDDEN_SIZE))},
    )


def _timestep(g: Graph, t, name: str):
    frequency = np.exp(-np.log(10000.0) * np.arange(128) / 128).astype(np.float32)
    phase = g.mul(g.cast(g.mul(t, g.scalar(t, 1000)), FP32), g.const(frequency[None, :]))
    sine = g.unary(phase, trt.UnaryOperation.SIN)
    cosine = g.unary(phase, trt.UnaryOperation.COS)
    h = g.linear(g.cast(g.concat([cosine, sine], 1), BF16), name + ".linear_1", bias=True)
    h = g.linear(g.silu(h), name + ".linear_2", bias=True)
    projected = g.linear(g.silu(h), name + ".time_proj", bias=True)
    return g.reshape(h, (1, 1, HIDDEN_SIZE)), g.reshape(projected, (1, 6, HIDDEN_SIZE))


def _modulate(g: Graph, h, scale, shift):
    return g.add(g.mul(h, g.add(g.scalar(scale, 1), scale)), shift)


def build_flow(
    root, section, lyric_length: int, verbose: bool, fp8_scales: dict[str, float] | None = None
) -> None:
    weights = read_weights(root / "acestep-v15-turbo/model.safetensors", flow_shapes())
    silence = read_silence_latent(
        root / "acestep-v15-turbo/silence_latent.pt", LATENT_FRAMES, ACOUSTIC_CHANNELS
    )
    patch_weight = weights["decoder.proj_in.1.weight"]
    patch_bias = weights["decoder.proj_in.1.bias"]
    unpatch_weight = weights["decoder.proj_out.1.weight"]
    unpatch_bias = weights["decoder.proj_out.1.bias"]
    out_table = weights["decoder.scale_shift_table"]

    g = Graph(weights, verbose, fp8_scales)
    latent = g.net.add_input("latents", FP32, (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))
    sigma = g.net.add_input("sigma", FP32, (1, 1))
    delta = g.net.add_input("delta", FP32, (1, 1, 1))
    context_length = lyric_length + 1 + MAX_PROMPT
    condition = g.net.add_input("condition", FP32, (1, context_length, HIDDEN_SIZE))
    condition_mask = g.net.add_input("condition_mask", FP32, (1, 1, 1, 1, context_length))

    condition = g.linear(g.cast(condition, BF16), "decoder.condition_embedder", bias=True)
    source = g.const(
        np.concatenate([silence, np.ones(silence.shape, dtype=np.float32)], axis=-1), BF16
    )
    noise = g.cast(latent, BF16)
    h = g.concat([source, noise], 2)
    h = g.reshape(h, (1, LATENT_FRAMES // 2, 2, 192))
    h = g.reshape(g.transpose(h, (0, 1, 3, 2)), (1, LATENT_FRAMES // 2, 384))
    weights["patch.weight"] = patch_weight.reshape(HIDDEN_SIZE, 384)
    weights["patch.bias"] = patch_bias
    h = g.linear(h, "patch", bias=True)

    time, modulation = _timestep(g, g.cast(sigma, BF16), "decoder.time_embed")
    reference_time, reference_modulation = _timestep(
        g, g.const([[0]], BF16), "decoder.time_embed_r"
    )
    time = g.add(time, reference_time)
    modulation = g.add(modulation, reference_modulation)

    positions = LATENT_FRAMES // 2
    rotation = _rotary(g, positions)
    sliding = _sliding_mask(g, positions)
    for index in range(24):
        layer = f"decoder.layers.{index}"
        table = weights[layer + ".scale_shift_table"]
        if table.shape != (1, 6, HIDDEN_SIZE):
            raise ValueError(f"invalid ACE-Step 1.5 scale_shift_table shape: {layer}")
        params = g.add(g.const(table, BF16), modulation)
        s_attn, a_attn, g_attn, s_ffn, a_ffn, g_ffn = (g.slice(params, 1, i, 1) for i in range(6))
        x = _modulate(g, g.rms(h, layer + ".self_attn_norm"), a_attn, s_attn)
        x = g.attention(
            x,
            x,
            layer + ".self_attn",
            16,
            8,
            rotation=rotation,
            mask=sliding if index % 2 == 0 else None,
        )
        h = g.add(h, g.mul(x, g_attn))
        x = g.rms(h, layer + ".cross_attn_norm")
        h = g.add(h, g.attention(x, condition, layer + ".cross_attn", 16, 8, mask=condition_mask))
        x = _modulate(g, g.rms(h, layer + ".mlp_norm"), a_ffn, s_ffn)
        h = g.add(h, g.mul(g.swiglu(x, layer + ".mlp"), g_ffn))

    params = g.add(g.const(out_table, BF16), time)
    h = _modulate(
        g, g.rms(h, "decoder.norm_out"), g.slice(params, 1, 1, 1), g.slice(params, 1, 0, 1)
    )
    weights["unpatch.weight"] = unpatch_weight.transpose(2, 1, 0).reshape(
        2 * ACOUSTIC_CHANNELS, HIDDEN_SIZE
    )
    weights["unpatch.bias"] = np.tile(unpatch_bias, 2)
    velocity = g.reshape(g.linear(h, "unpatch", bias=True), (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))
    displacement = g.mul(g.cast(delta, BF16), velocity)
    next_latent = g.add(noise, displacement)
    condition_length = lyric_length + 1 + MAX_PROMPT
    g.write(
        next_latent,
        "next_latents",
        section,
        expected_inputs={
            "latents": (FP32, (1, LATENT_FRAMES, ACOUSTIC_CHANNELS)),
            "condition": (FP32, (1, condition_length, HIDDEN_SIZE)),
            "condition_mask": (FP32, (1, 1, 1, 1, condition_length)),
            "sigma": (FP32, (1, 1)),
            "delta": (FP32, (1, 1, 1)),
        },
        expected_outputs={"next_latents": (FP32, (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))},
    )


def _convolve(g: Graph, x, name: str, *, stride=1, pad=0, dilation=1, transpose=False):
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


def _snake(g: Graph, x, name: str):
    alpha = np.exp(g.weights[name + ".alpha"].astype(np.float32))[:, :, None, :]
    beta = np.exp(g.weights[name + ".beta"].astype(np.float32))[:, :, None, :]
    arg = g.mul(x, g.const(alpha))
    periodic = g.unary(arg, trt.UnaryOperation.SIN)
    return g.add(x, g.mul(g.mul(periodic, periodic), g.const(1 / (beta + 1e-9))))


def build_decoder(root, section, verbose: bool) -> None:
    weights = read_weights(root / "vae/diffusion_pytorch_model.safetensors", decoder_shapes())
    g = Graph(weights, verbose)
    # TF32 convolutions: 5x faster than strict FP32 and the waveform stays within cosine
    # 0.9999998 of it (an FP16 decoder was faster still but only within 0.99997).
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
    g.write(
        g.reshape(x, (2, LATENT_FRAMES * SAMPLES_PER_LATENT)),
        "pcm",
        section,
        expected_inputs={"latents": (FP32, (1, LATENT_FRAMES, ACOUSTIC_CHANNELS))},
        expected_outputs={"pcm": (FP32, (2, LATENT_FRAMES * SAMPLES_PER_LATENT))},
    )
