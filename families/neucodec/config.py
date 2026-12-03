# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeuCodec decoder configuration, FSQ vocabulary, and ISTFT constants."""

from dataclasses import dataclass
from math import prod

import numpy as np


@dataclass(frozen=True)
class DecoderConfig:
    hidden: int
    intermediate: int
    layers: int
    heads: int
    head_dim: int
    quantization_dim: int
    levels: tuple[int, ...]
    epsilon: float
    rope_theta: float
    max_frames: int
    hop: int = 480
    n_fft: int = 1920
    sample_rate: int = 24000

    @property
    def vocabulary(self):
        return prod(self.levels)


def parse_config(raw):
    if raw.get("model_type") != "neucodec":
        raise ValueError("Expected a Transformers-format NeuCodec checkpoint")

    def integer(name, default, minimum=1):
        value = raw.get(name, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"NeuCodec {name} must be an integer >= {minimum}")
        return value

    hidden = integer("hidden_size", 1024)
    heads = integer("num_attention_heads", 16)
    head_dim = integer("head_dim", hidden // heads)
    if hidden % 32 or hidden != heads * head_dim or head_dim % 2:
        raise ValueError("NeuCodec requires 32-group ResNets and even, equal-width attention heads")
    if (
        integer("num_key_value_heads", heads) != heads
        or raw.get("attention_bias", False) is not False
    ):
        raise ValueError("NeuCodec decoder supports unbiased multi-head attention only")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError("NeuCodec decoder requires SiLU")
    levels = raw.get("quantization_levels", [4] * 8)
    if (
        not isinstance(levels, (list, tuple))
        or not levels
        or any(type(level) is not int or level < 2 for level in levels)
    ):
        raise ValueError("NeuCodec FSQ levels must be integers >= 2")
    if prod(levels) > 65536:
        raise ValueError("NeuCodec supports FSQ vocabularies up to 65536")
    semantic = raw.get("semantic_model_config") or {}
    if not isinstance(semantic, dict):
        raise ValueError("NeuCodec semantic_model_config must be an object")
    semantic_hidden = semantic.get("hidden_size", 1024)
    if type(semantic_hidden) is not int or semantic_hidden < 1:
        raise ValueError("NeuCodec semantic hidden size must be positive")
    quantization_dim = integer("quantization_dim", 2048)
    if quantization_dim != hidden + semantic_hidden:
        raise ValueError("NeuCodec quantization width must match the decoder input projection")
    ratios = raw.get("downsampling_ratios", [2, 2, 4, 4, 5])
    if not isinstance(ratios, (list, tuple)) or any(type(r) is not int or r < 1 for r in ratios):
        raise ValueError("NeuCodec downsampling ratios must be positive integers")
    if (
        prod(ratios) != 320
        or raw.get("input_sampling_rate", 16000) != 16000
        or raw.get("output_sampling_rate", 24000) != 24000
    ):
        raise ValueError("NeuCodec supports 50 Hz codes and 24000 Hz output only")
    epsilon = raw.get("rms_norm_eps", 1e-6)
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, (int, float))
        or not np.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("NeuCodec RMSNorm epsilon must be finite and positive")
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
        raise ValueError("NeuCodec supports default rotary embeddings only")
    theta = rope.get("rope_theta", raw.get("rope_theta", 10000.0))
    if (
        isinstance(theta, bool)
        or not isinstance(theta, (int, float))
        or not np.isfinite(theta)
        or theta <= 0
    ):
        raise ValueError("NeuCodec rotary base must be finite and positive")
    return DecoderConfig(
        hidden,
        integer("intermediate_size", 4096),
        integer("num_hidden_layers", 12),
        heads,
        head_dim,
        quantization_dim,
        tuple(levels),
        float(epsilon),
        float(theta),
        integer("max_position_embeddings", 4096),
    )


def fsq_codebook(levels):
    """Decode mixed-radix FSQ IDs, including the asymmetric even-level range."""
    levels = np.asarray(levels, dtype=np.int64)
    basis = np.cumprod(np.concatenate(([1], levels[:-1])), dtype=np.int64)
    digits = (np.arange(int(np.prod(levels)))[:, None] // basis) % levels
    half = levels // 2
    return ((digits - half) / half).astype(np.float32)


def istft_constants(frames, config):
    """Real IRFFT matrix and cropped squared-Hann overlap envelope."""
    n = config.n_fft
    bins = n // 2 + 1
    angles = 2 * np.pi * np.arange(bins)[:, None] * np.arange(n)[None, :] / n
    scale = np.full((bins, 1), 2 / n, dtype=np.float64)
    scale[[0, -1]] = 1 / n
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
    real = (np.cos(angles) * scale).astype(np.float32)
    imag = (-np.sin(angles) * scale).astype(np.float32)
    # Real FFT endpoints have no imaginary component.
    imag[[0, -1]] = 0
    envelope = np.zeros((frames - 1) * config.hop + n, dtype=np.float32)
    for frame in range(frames):
        start = frame * config.hop
        envelope[start : start + n] += window * window
    pad = (n - config.hop) // 2
    envelope = np.maximum(envelope[pad:-pad], np.float32(1e-11))
    return real, imag, window, envelope


def expected_weights(config):
    """Every learned tensor consumed by the decoder; encoder tensors are out of scope."""
    h, q, d = config.hidden, config.quantization_dim, len(config.levels)
    shapes = {
        "quantizer.project_out.weight": (q, d),
        "quantizer.project_out.bias": (q,),
        "acoustic_decoder.fc.weight": (h, q),
        "acoustic_decoder.fc.bias": (h,),
        "acoustic_decoder.embed.weight": (h, h, 7),
        "acoustic_decoder.embed.bias": (h,),
        "acoustic_decoder.norm.weight": (h,),
        "acoustic_decoder.norm.bias": (h,),
        "acoustic_decoder.head.linear.weight": (config.n_fft + 2, h),
        "acoustic_decoder.head.linear.bias": (config.n_fft + 2,),
    }
    for stage in ("prior_net", "post_net"):
        for block in range(2):
            prefix = f"acoustic_decoder.{stage}.{block}"
            for index in (1, 2):
                for suffix in ("weight", "bias"):
                    shapes[f"{prefix}.norm{index}.{suffix}"] = (h,)
                shapes[f"{prefix}.conv{index}.weight"] = (h, h, 3)
                shapes[f"{prefix}.conv{index}.bias"] = (h,)
    for index in range(config.layers):
        prefix = f"acoustic_decoder.layers.{index}"
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"{prefix}.self_attn.{name}.weight"] = (h, h)
        shapes[f"{prefix}.input_layernorm.weight"] = (h,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (h,)
        shapes[f"{prefix}.mlp.fc1.weight"] = (config.intermediate, h)
        shapes[f"{prefix}.mlp.fc2.weight"] = (h, config.intermediate)
    return shapes
