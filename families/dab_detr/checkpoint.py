# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the original timm-backed DAB-DETR detection checkpoint."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .support import supports_config


@dataclass(frozen=True)
class ModelConfig:
    num_classes: int
    num_queries: int
    hidden: int
    encoder_layers: int
    decoder_layers: int
    encoder_ffn: int
    decoder_ffn: int
    encoder_heads: int
    decoder_heads: int
    temperature_height: int
    temperature_width: int
    position_scale: float
    preprocessing: dict


def _positive_int(config, name, default=None):
    value = config.get(name, default)
    if type(value) is not int or not 1 <= value < 2**31:
        raise ValueError(f"DAB-DETR requires a positive integer {name}")
    return value


def _normalization(config, name, default):
    values = config.get(name, default)
    limit = float(np.finfo(np.float32).max)
    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(type(value) not in (int, float) or not -limit <= value <= limit for value in values)
        or (name == "image_std" and any(value <= 0 for value in values))
    ):
        raise ValueError(f"Invalid DAB-DETR {name}")
    with np.errstate(over="ignore", under="ignore"):
        stored = np.asarray(values, dtype=np.float32)
    if not np.isfinite(stored).all() or (name == "image_std" and np.any(stored <= 0)):
        raise ValueError(f"Invalid DAB-DETR FP32 {name}")
    return stored


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"DAB-DETR metadata contains duplicate key {key!r}")
        result[key] = value
    return result


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def read_config(model_dir: Path) -> ModelConfig:
    config = _read_json(model_dir / "config.json")
    if not supports_config(config):
        raise ValueError("Expected a DAB-DETR detection checkpoint with a timm ResNet-50")
    labels = config.get("id2label")
    if (
        not isinstance(labels, dict)
        or not labels
        or set(labels) != {str(index) for index in range(len(labels))}
        or any(not isinstance(label, str) or not label for label in labels.values())
    ):
        raise ValueError("DAB-DETR requires contiguous detection labels")
    num_classes = _positive_int(config, "num_labels", len(labels))
    if num_classes != len(labels):
        raise ValueError("DAB-DETR num_labels does not match id2label")
    hidden = _positive_int(config, "hidden_size", 256)
    encoder_heads = _positive_int(config, "encoder_attention_heads", 8)
    decoder_heads = _positive_int(config, "decoder_attention_heads", 8)
    if hidden % 4 or hidden % encoder_heads or hidden % decoder_heads:
        raise ValueError("Invalid DAB-DETR embedding or attention head dimensions")
    processor = _read_json(model_dir / "preprocessor_config.json")
    resample = processor.get("resample", 2)
    if (
        not all(
            processor.get(key, True) is True for key in ("do_resize", "do_normalize", "do_rescale")
        )
        or type(resample) is not int
        or resample != 2
        or processor.get("rescale_factor", 1 / 255) != 1 / 255
        or processor.get("pad_size") is not None
    ):
        raise ValueError("Expected unpadded, bilinearly resized and normalized RGB input")
    size = processor.get("size", {"shortest_edge": 800, "longest_edge": 1333})
    if not isinstance(size, dict) or set(size) != {"shortest_edge", "longest_edge"}:
        raise ValueError("DAB-DETR size requires shortest_edge and longest_edge")
    shortest_edge = _positive_int(size, "shortest_edge")
    longest_edge = _positive_int(size, "longest_edge")
    if not shortest_edge <= longest_edge <= 1333:
        raise ValueError("DAB-DETR requires shortest_edge <= longest_edge <= 1333")
    mean = _normalization(processor, "image_mean", [0.485, 0.456, 0.406])
    std = _normalization(processor, "image_std", [0.229, 0.224, 0.225])
    with np.errstate(over="ignore", under="ignore"):
        endpoints = (np.asarray([[0.0], [1.0]], dtype=np.float32) - mean) / std
    if not np.isfinite(endpoints).all():
        raise ValueError("DAB-DETR input normalization exceeds the float32 range")
    scale = config.get("sine_position_embedding_scale")
    if scale is None:
        scale = 2 * np.pi
    if type(scale) not in (float, int) or not 0 < scale <= np.finfo(np.float32).max:
        raise ValueError("Invalid DAB-DETR spatial position scale")
    return ModelConfig(
        num_classes=num_classes,
        num_queries=_positive_int(config, "num_queries", 300),
        hidden=hidden,
        encoder_layers=_positive_int(config, "encoder_layers", 6),
        decoder_layers=_positive_int(config, "decoder_layers", 6),
        encoder_ffn=_positive_int(config, "encoder_ffn_dim", 2048),
        decoder_ffn=_positive_int(config, "decoder_ffn_dim", 2048),
        encoder_heads=encoder_heads,
        decoder_heads=decoder_heads,
        temperature_height=_positive_int(config, "temperature_height", 20),
        temperature_width=_positive_int(config, "temperature_width", 20),
        position_scale=float(scale),
        preprocessing={
            "shortest_edge": shortest_edge,
            "longest_edge": longest_edge,
            "image_mean": mean.tolist(),
            "image_std": std.tolist(),
        },
    )
