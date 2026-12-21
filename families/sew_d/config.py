# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration and weight layout for the SEW-D Tiny CTC topology."""

import json
from pathlib import Path

import numpy as np

MIN_SAMPLES = 4000
OPT_SAMPLES = 80000
MAX_SAMPLES = 960000
SAMPLE_RATE = 16000
WIDTH = 384
HEADS = 6
LAYERS = 12
INNER = 1536
SQUEEZE = 2
POSITION_BUCKETS = 256
MAX_POSITION = 512
POSITION_KERNEL = 31
POSITION_GROUPS = 16
VOCAB_SIZE = 32
CONV_WIDTHS = (64, 128, 128, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512)
CONV_KERNELS = (10, 3, 1, 3, 1, 3, 1, 3, 1, 2, 1, 2, 1)
CONV_STRIDES = (5, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1)
ENCODER = "sew_d.encoder.encoder."
POSITION = "sew_d.encoder.pos_conv_embed.conv."
UPSAMPLE = "sew_d.encoder.upsample.projection"
FEATURE_PROJECTION = "sew_d.feature_projection"
FEATURE_NORM = "sew_d.layer_norm"


def feature_frames(samples, kernels=CONV_KERNELS, strides=CONV_STRIDES):
    for kernel, stride in zip(kernels, strides, strict=True):
        if samples < kernel:
            return 0
        samples = (samples - kernel) // stride + 1
    return samples


def relative_indices(length, buckets, max_position):
    """Map signed query-minus-key distances to SEW-D embedding rows."""
    positions = np.arange(length, dtype=np.int32)
    distance = positions[:, None] - positions[None, :]
    midpoint = buckets // 2
    absolute = np.abs(distance)
    scaled = np.log(np.maximum(absolute, midpoint) / midpoint)
    compressed = np.ceil(scaled / np.log((max_position - 1) / midpoint) * (midpoint - 1))
    offset = np.where(absolute <= midpoint, distance, np.sign(distance) * (compressed + midpoint))
    return np.clip(offset + buckets, 0, 2 * buckets - 1).astype(np.int32)


def weight_normed_kernel(scale, direction):
    wide = direction.astype(np.float64)
    norm = np.sqrt(np.sum(wide * wide, axis=(0, 1), keepdims=True))
    if np.any(norm == 0):
        raise ValueError("zero positional convolution weight norm")
    normalized = wide / norm * scale
    if np.any(np.abs(normalized) > np.finfo(np.float32).max):
        raise ValueError("positional convolution weight exceeds FP32 range")
    return normalized.astype(np.float32)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate SEW-D JSON key: {key}")
        result[key] = value
    return result


def _object(path):
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return value


def _matches(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(
            _matches(actual, wanted) for actual, wanted in zip(value, expected, strict=True)
        )
    return value == expected


def _expect(data, fields):
    for key, expected in fields.items():
        value = data.get(key)
        if not _matches(value, expected):
            raise ValueError(f"SEW-D requires {key}={expected!r}, got {value!r}")


def _preprocessing(pre):
    defaults = {"sampling_rate": SAMPLE_RATE, "feature_size": 1, "return_attention_mask": False}
    _expect(defaults | pre, defaults)
    normalize = pre.get("do_normalize", True)
    if type(normalize) is not bool:
        raise ValueError("SEW-D do_normalize must be boolean")
    return normalize


def _epsilons(model):
    values = model.get("layer_norm_eps", 1e-7), model.get("feature_layer_norm_eps", 1e-5)
    for value in values:
        if type(value) is not float or not 1e-12 <= value <= 1:
            raise ValueError("SEW-D requires finite normalization epsilons in [1e-12, 1]")
    return values


def resolve(model_dir: Path):
    model = _object(model_dir / "config.json")
    _expect(
        model,
        {
            "model_type": "sew-d",
            "architectures": ["SEWDForCTC"],
            "hidden_size": WIDTH,
            "intermediate_size": INNER,
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "conv_dim": list(CONV_WIDTHS),
            "conv_kernel": list(CONV_KERNELS),
            "conv_stride": list(CONV_STRIDES),
            "num_feat_extract_layers": len(CONV_WIDTHS),
            "conv_bias": False,
            "feat_extract_norm": "group",
            "feat_extract_activation": "gelu",
            "hidden_act": "gelu_python",
            "squeeze_factor": SQUEEZE,
            "num_conv_pos_embeddings": POSITION_KERNEL,
            "num_conv_pos_embedding_groups": POSITION_GROUPS,
            "relative_attention": True,
            "share_att_key": True,
            "pos_att_type": ["p2c", "c2p"],
            "position_buckets": POSITION_BUCKETS,
            "max_position_embeddings": MAX_POSITION,
            "norm_rel_ebd": "layer_norm",
            "vocab_size": VOCAB_SIZE,
        },
    )
    for option, default in {
        "attention_head_size": WIDTH // HEADS,
        "conv_kernel_size": 0,
        "max_relative_positions": -1,
    }.items():
        _expect({option: model.get(option, default)}, {option: default})
    eps, feature_eps = _epsilons(model)
    normalize = _preprocessing(_object(model_dir / "preprocessor_config.json"))

    tokenizer = _object(model_dir / "tokenizer_config.json")
    _expect(
        tokenizer,
        {
            "tokenizer_class": "Wav2Vec2CTCTokenizer",
            "do_lower_case": False,
            "pad_token": "<pad>",
            "word_delimiter_token": "|",
        },
    )
    vocab = _object(model_dir / "vocab.json")
    if len(vocab) != VOCAB_SIZE or any(type(index) is not int for index in vocab.values()):
        raise ValueError("SEW-D requires one integer ID per vocabulary token")
    if set(vocab.values()) != set(range(VOCAB_SIZE)) or not all(vocab):
        raise ValueError(
            "SEW-D vocabulary requires distinct contiguous token IDs and non-empty tokens"
        )
    blank = vocab.get("<pad>")
    if (
        blank is None
        or "|" not in vocab
        or type(model.get("pad_token_id")) is not int
        or blank != model["pad_token_id"]
    ):
        raise ValueError("SEW-D CTC blank and word delimiter must match the checkpoint")
    tokens = sorted(vocab, key=vocab.__getitem__)
    return eps, feature_eps, normalize, tokens, blank


def weight_shapes():
    shapes = {}

    def affine(name, output, input_width=None):
        shapes[name + ".weight"] = (output,) if input_width is None else (output, input_width)
        shapes[name + ".bias"] = (output,)

    in_channels = 1
    for index, (channels, kernel) in enumerate(zip(CONV_WIDTHS, CONV_KERNELS, strict=True)):
        prefix = f"sew_d.feature_extractor.conv_layers.{index}."
        shapes[prefix + "conv.weight"] = (channels, in_channels, kernel)
        if index == 0:
            affine(prefix + "layer_norm", channels)
        in_channels = channels
    affine(FEATURE_NORM, in_channels)
    affine(FEATURE_PROJECTION, WIDTH, in_channels)
    shapes[POSITION + "weight_g"] = (1, 1, POSITION_KERNEL)
    shapes[POSITION + "weight_v"] = (WIDTH, WIDTH // POSITION_GROUPS, POSITION_KERNEL)
    shapes[POSITION + "bias"] = (WIDTH,)
    shapes[ENCODER + "rel_embeddings.weight"] = (2 * POSITION_BUCKETS, WIDTH)
    affine(ENCODER + "LayerNorm", WIDTH)
    for index in range(LAYERS):
        prefix = f"{ENCODER}layer.{index}."
        for projection in ("query_proj", "key_proj", "value_proj"):
            affine(prefix + "attention.self." + projection, WIDTH, WIDTH)
        affine(prefix + "attention.output.dense", WIDTH, WIDTH)
        affine(prefix + "attention.output.LayerNorm", WIDTH)
        affine(prefix + "intermediate.dense", INNER, WIDTH)
        affine(prefix + "output.dense", WIDTH, INNER)
        affine(prefix + "output.LayerNorm", WIDTH)
    affine(UPSAMPLE, WIDTH * SQUEEZE, WIDTH)
    affine("lm_head", VOCAB_SIZE, WIDTH)
    return shapes
