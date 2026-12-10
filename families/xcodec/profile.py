# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Geometry and checkpoint validation for the HuBERT General profile."""

import json

import numpy as np

SAMPLE_RATE = 16000
HOP = 320
MAX_SAMPLES = 65536
CODEBOOKS = 8
CODEBOOK_SIZE = 1024
ACOUSTIC_STRIDES = (8, 5, 4, 2)
FEATURE_KERNELS = (10, 3, 3, 3, 3, 2, 2)
FEATURE_STRIDES = (5, 2, 2, 2, 2, 2, 2)
HIDDEN_SIZE = 768
ACOUSTIC_SIZE = 256
LAYER_COUNT = 12
HEAD_COUNT = 12
NORM_EPS = 1e-5
_HUBERT_NORM_DEFAULTS = {
    "conv_pos_batch_norm": False,
    "do_stable_layer_norm": False,
    "feat_proj_layer_norm": True,
}


def read_json(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def _validate_fields(values, expected, section, *, defaults=None):
    if not isinstance(values, dict):
        raise ValueError(f"X-Codec requires a {section} object")
    resolved = {**(defaults or {}), **values}
    for key, target in expected.items():
        actual = resolved.get(key)
        if type(actual) is not type(target) or actual != target:
            raise ValueError(f"Unsupported X-Codec {section}.{key}: expected {target!r}")
        if isinstance(target, list) and any(
            type(item) is not type(required) for item, required in zip(actual, target, strict=True)
        ):
            raise ValueError(f"Unsupported element type in X-Codec {section}.{key}")


def validate_config(config, processor):
    _validate_fields(
        config,
        {
            "model_type": "xcodec",
            "architectures": ["XcodecModel"],
            "sample_rate": SAMPLE_RATE,
            "kernel_size": 3,
            "unit_kernel_size": 3,
            "block_dilations": [1, 1],
            "strides": [1, 1],
            "channel_ratios": [1, 1],
            "codebook_dim": CODEBOOK_SIZE,
            "codebook_size": CODEBOOK_SIZE,
        },
        "config",
    )
    bandwidths = config.get("target_bandwidths")
    if (
        not isinstance(bandwidths, list)
        or any(type(x) not in {int, float} for x in bandwidths)
        or bandwidths != [0.5, 1, 1.5, 2, 4]
    ):
        raise ValueError("Unsupported X-Codec bandwidths")
    _validate_fields(
        config.get("semantic_model_config"),
        {
            "model_type": "hubert",
            "conv_dim": [512] * 7,
            "conv_bias": False,
            "conv_kernel": list(FEATURE_KERNELS),
            "conv_stride": list(FEATURE_STRIDES),
            "feat_extract_norm": "group",
            "feat_extract_activation": "gelu",
            "feat_proj_layer_norm": True,
            "hidden_act": "gelu",
            "hidden_size": HIDDEN_SIZE,
            "intermediate_size": 3072,
            "num_attention_heads": HEAD_COUNT,
            "num_hidden_layers": LAYER_COUNT,
            "num_feat_extract_layers": 7,
            "num_conv_pos_embeddings": 128,
            "num_conv_pos_embedding_groups": 16,
            "conv_pos_batch_norm": False,
            "do_stable_layer_norm": False,
            "layer_norm_eps": NORM_EPS,
        },
        "semantic_model_config",
        defaults=_HUBERT_NORM_DEFAULTS,
    )
    _validate_fields(
        config.get("acoustic_model_config"),
        {
            "model_type": "dac",
            "sampling_rate": SAMPLE_RATE,
            "hop_length": HOP,
            "downsampling_ratios": list(ACOUSTIC_STRIDES),
            "upsampling_ratios": list(ACOUSTIC_STRIDES),
            "hidden_size": ACOUSTIC_SIZE,
            "encoder_hidden_size": 64,
            "decoder_hidden_size": 1024,
        },
        "acoustic_model_config",
    )
    _validate_fields(
        processor,
        {
            "feature_extractor_type": "DacFeatureExtractor",
            "feature_size": 1,
            "hop_length": HOP,
            "padding_side": "right",
            "padding_value": 0.0,
            "sampling_rate": SAMPLE_RATE,
        },
        "preprocessor_config",
    )


def read_tensor(weights, name, shape):
    value = weights.get(name)
    if value is None:
        raise ValueError(f"X-Codec checkpoint is missing {name}")
    if value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f"X-Codec requires finite F32 {name} with shape {shape}")
    return np.ascontiguousarray(value)


def weight_normalized_kernel(scale, direction, axis):
    axes = tuple(i for i in range(direction.ndim) if i != axis)
    direction = direction.astype(np.float64)
    length = np.sqrt(np.sum(np.square(direction), axis=axes, keepdims=True))
    if np.any(length == 0):
        raise ValueError("X-Codec weight normalization requires a nonzero direction")
    kernel = np.asarray(direction / length * scale, dtype=np.float32)
    if not np.isfinite(kernel).all():
        raise ValueError("X-Codec normalized kernel contains nonfinite values")
    return np.ascontiguousarray(kernel)
