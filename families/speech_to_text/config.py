# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np


MAX_SAMPLES = 480000
SAMPLE_RATE = 16000
MEL_BINS = 80
ANALYSIS_WINDOW = 400
FRAME_SHIFT = 160
FFT_SIZE = 512
MAX_FRAMES = 1 + (MAX_SAMPLES - ANALYSIS_WINDOW) // FRAME_SHIFT
ENCODER_FRAMES = (MAX_FRAMES + 3) // 4


def read_json(path):
    def unique_object(entries):
        result = {}
        for key, value in entries:
            if key in result:
                raise ValueError(f"Duplicate JSON member: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    value = json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=reject_constant,
    )
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def check_values(data, expected, defaults=()):
    for field, expected_value in expected.items():
        default = expected_value if field in defaults else None
        value = data.get(field, default)
        if type(value) is not type(expected_value) or value != expected_value:
            raise ValueError(f"Speech2Text requires {field}={expected_value!r}")
        if type(value) is list and any(type(item) is not int for item in value):
            raise ValueError(f"Speech2Text requires integer values in {field}")


def checkpoint_config(data):
    # The supported LibriSpeech topology is the two-layer GLU subsampler
    # followed by the small pre-normalized Speech2Text encoder and decoder.
    expected = {
        "model_type": "speech_to_text",
        "d_model": 256,
        "conv_channels": 1024,
        "conv_kernel_sizes": [5, 5],
        "num_conv_layers": 2,
        "input_feat_per_channel": MEL_BINS,
        "input_channels": 1,
        "encoder_layers": 12,
        "decoder_layers": 6,
        "encoder_ffn_dim": 2048,
        "decoder_ffn_dim": 2048,
        "encoder_attention_heads": 4,
        "decoder_attention_heads": 4,
        "max_source_positions": 6000,
        "max_target_positions": 1024,
        "activation_function": "relu",
        "scale_embedding": True,
        "vocab_size": 10000,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
        "decoder_start_token_id": 2,
        "is_encoder_decoder": True,
        "tie_word_embeddings": True,
    }
    check_values(data, expected, defaults=expected.keys() - {"model_type"})
    return {**expected, **data}


def positions(count, width, pad):
    half = width // 2
    log_step = np.float32(-np.log(10000.0) / (half - 1))
    exponents = np.arange(half, dtype=np.float32) * log_step
    # Round the exponent inputs and results to FP32, while avoiding the
    # platform-dependent approximations in NumPy's float32 exp kernel.
    frequencies = np.exp(exponents.astype(np.float64)).astype(np.float32)
    phase = np.arange(count + pad + 1, dtype=np.float32)[:, None] * frequencies
    table = np.concatenate((np.sin(phase), np.cos(phase)), axis=1)
    table[pad] = 0
    return table


def required_weights(config):
    width = config["d_model"]
    intermediate = config["conv_channels"]
    embeddings = (config["vocab_size"], width)
    required = {"model.decoder.embed_tokens.weight": embeddings}
    conv = "model.encoder.conv.conv_layers."
    for index, (outputs, inputs) in enumerate(
        ((intermediate, MEL_BINS), (2 * width, intermediate // 2))
    ):
        required[f"{conv}{index}.weight"] = (outputs, inputs, config["conv_kernel_sizes"][index])
        required[f"{conv}{index}.bias"] = (outputs,)
    for side in ("encoder", "decoder"):
        stack = f"model.{side}"
        for suffix in ("weight", "bias"):
            required[f"{stack}.layer_norm.{suffix}"] = (width,)
        for layer in range(config[f"{side}_layers"]):
            prefix = f"{stack}.layers.{layer}"
            attention = ("self_attn", "encoder_attn") if side == "decoder" else ("self_attn",)
            for norm in ("final_layer_norm", *(f"{part}_layer_norm" for part in attention)):
                for suffix in ("weight", "bias"):
                    required[f"{prefix}.{norm}.{suffix}"] = (width,)
            for part in attention:
                for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    required[f"{prefix}.{part}.{proj}.weight"] = (width, width)
                    required[f"{prefix}.{part}.{proj}.bias"] = (width,)
            inner = config[f"{side}_ffn_dim"]
            required[f"{prefix}.fc1.weight"] = (inner, width)
            required[f"{prefix}.fc1.bias"] = (inner,)
            required[f"{prefix}.fc2.weight"] = (width, inner)
            required[f"{prefix}.fc2.bias"] = (width,)
    return required
