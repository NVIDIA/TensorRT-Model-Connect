# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the MM Grounding DINO config the builders need.

The Swin-L backbone emits strides 4, 8, 16 and 32. A strided convolution
on its final feature creates the fifth pyramid level. Every shape is fixed at build time
because shifted-window attention needs a static partition, so the bundle
declares one input size and the runtime resizes to it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

_BACKBONE_STRIDES = (4, 8, 16, 32)


def feature_shapes(image_size: int) -> list[tuple[int, int]]:
    """The pyramid the encoder flattens, as (height, width) per level."""
    shapes = [((image_size + stride - 1) // stride,) * 2 for stride in _BACKBONE_STRIDES]
    height, width = shapes[-1]
    return [*shapes, ((height + 1) // 2, (width + 1) // 2)]


def _positive_int(value, label):
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError(f"{label} must be a positive 32-bit integer")
    return value


def _positive_ints(values, label):
    if not isinstance(values, list):
        raise ValueError(f"{label} must be an array")
    return [_positive_int(value, label) for value in values]


def _triple(values, label):
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"{label} must have three entries")
    limit = float(np.finfo(np.float32).max)
    if any(type(value) not in (int, float) or not -limit <= value <= limit for value in values):
        raise ValueError(f"{label} must contain finite numbers in FP32 range")
    return [float(value) for value in values]


def _read_json(path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate MM Grounding DINO metadata key: {key}")
            result[key] = value
        return result
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def _require_defaults(raw, expected):
    for key, value in expected.items():
        actual = raw.get(key, value)
        if type(actual) is not type(value) or actual != value:
            raise ValueError(f"{key} disagrees with the supported Large All topology")


def resolve(model_dir: str | Path, *, image_size: int) -> dict:
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing mm_grounding_dino config: {path}")
    raw = _read_json(path)
    _require_defaults(raw, {"layer_norm_eps": 1e-5, "decoder_cls_embed_share": False})

    if raw.get("model_type") != "mm-grounding-dino":
        raise ValueError("Expected mm-grounding-dino model metadata")
    if raw.get("two_stage", True) is not True:
        raise NotImplementedError("mm_grounding_dino supports only two-stage checkpoints")
    if raw.get("position_embedding_type", "sine") != "sine":
        raise NotImplementedError("mm_grounding_dino supports only sine position embeddings")
    if raw.get("embedding_init_target", True) is not True:
        raise NotImplementedError(
            "mm_grounding_dino expects the learned query table, not gathered proposals")
    if str(raw.get("activation_function", "relu")) != "relu":
        raise NotImplementedError("mm_grounding_dino supports only the relu activation")

    backbone = raw.get("backbone_config") or {}
    if str(backbone.get("model_type", "swin")) != "swin":
        raise NotImplementedError("mm_grounding_dino supports only the Swin backbone")
    _require_defaults(backbone, {"layer_norm_eps": 1e-5, "hidden_act": "gelu", "mlp_ratio": 4})
    depths = _positive_ints(backbone["depths"], "depths")
    heads = _positive_ints(backbone["num_heads"], "num_heads")
    out_indices = _positive_ints(backbone["out_indices"], "out_indices")
    patch_size = _positive_int(backbone["patch_size"], "patch_size")
    if (
        depths != [2, 2, 18, 2] or heads != [6, 12, 24, 48]
        or out_indices != [1, 2, 3, 4] or patch_size != 4
    ):
        raise ValueError("Expected a four-stage Swin pyramid with patch size four")

    text = raw.get("text_config") or {}
    _require_defaults(text, {"layer_norm_eps": 1e-12, "hidden_act": "gelu", "hidden_size": 768})
    if (_positive_int(text.get("num_attention_heads", 12), "num_attention_heads") != 12):
        raise ValueError("Expected twelve BERT attention heads")
    for key, expected in (
        ("encoder_attention_heads", 8), ("decoder_attention_heads", 8),
        ("encoder_n_points", 4), ("decoder_n_points", 4),
    ):
        if _positive_int(raw.get(key, expected), key) != expected:
            raise ValueError(f"{key} disagrees with the supported Large All topology")
    levels = _positive_int(raw["num_feature_levels"], "num_feature_levels")
    if levels != 5 or _positive_int(raw["d_model"], "d_model") != 256:
        raise ValueError("Expected five 256-channel detector feature levels")

    shared_bbox = raw["decoder_bbox_embed_share"]
    if type(shared_bbox) is not bool:
        raise ValueError("decoder_bbox_embed_share must be a boolean")
    temperature = raw["positional_embedding_temperature"]
    if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("positional_embedding_temperature must be positive and finite")

    processor = Path(model_dir) / "preprocessor_config.json"
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if processor.is_file():
        payload = _read_json(processor)
        _require_defaults(payload, {"rescale_factor": 1.0 / 255.0})
        mean = _triple(payload.get("image_mean", mean), "image_mean")
        std = _triple(payload.get("image_std", std), "image_std")
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            means, deviations = np.asarray([mean, std], dtype=np.float32)
            endpoints = (np.array([[0.0], [1.0]], dtype=np.float32) - means) / deviations
        if not np.isfinite(means).all():
            raise ValueError("image_mean must be finite in FP32")
        if not np.isfinite(deviations).all() or (deviations <= 0).any() or not np.isfinite(endpoints).all():
            raise ValueError("image_std must give finite FP32 normalization")
        if payload.get("do_rescale", True) is not True:
            raise NotImplementedError("mm_grounding_dino requires rescaling source RGB")
        if payload.get("do_normalize", True) is not True:
            raise NotImplementedError("mm_grounding_dino requires a normalising preprocessor")

    max_text_len = _positive_int(raw.get("max_text_len", 256), "max_text_len")
    # CLS, a prompt token, its delimiter, and SEP.
    if max_text_len < 4:
        raise ValueError("max_text_len must fit a framed prompt")

    return {
        "image_size": int(image_size),
        "num_feature_levels": levels,
        "shapes": feature_shapes(image_size),
        "position_temperature": float(temperature),
        "decoder_bbox_embed_share": shared_bbox,
        "swin": {
            "patch_size": patch_size,
            "window_size": _positive_int(backbone["window_size"], "window_size"),
            "depths": depths,
            "num_heads": heads,
            "out_indices": out_indices,
        },
        "text": {
            "num_hidden_layers": _positive_int(text.get("num_hidden_layers", 12), "num_hidden_layers"),
            "num_attention_heads": _positive_int(text.get("num_attention_heads", 12), "num_attention_heads"),
        },
        "d_model": _positive_int(raw.get("d_model", 256), "d_model"),
        "encoder_layers": _positive_int(raw.get("encoder_layers", 6), "encoder_layers"),
        "encoder_attention_heads": _positive_int(raw.get("encoder_attention_heads", 8), "encoder_attention_heads"),
        "encoder_n_points": _positive_int(raw.get("encoder_n_points", 4), "encoder_n_points"),
        "decoder_layers": _positive_int(raw.get("decoder_layers", 6), "decoder_layers"),
        "decoder_attention_heads": _positive_int(raw.get("decoder_attention_heads", 8), "decoder_attention_heads"),
        "decoder_n_points": _positive_int(raw.get("decoder_n_points", 4), "decoder_n_points"),
        # Both fusion blocks run four heads; the field is not in the config.
        "fusion_attention_heads": 4,
        "text_enhancer_heads": 4,
        "num_queries": _positive_int(raw.get("num_queries", 900), "num_queries"),
        "max_text_len": max_text_len,
        # The box head is a fixed three-layer MLP, not a config field.
        "box_head_layers": 3,
        "image_mean": mean,
        "image_std": std,
    }
