# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the SigLIP and Qwen2 LLaVA-OneVision checkpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


def _object(value, name):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")
    return value


def _int(document, name, low, high, *, default=None):
    value = document.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _positive(document, name, default):
    value = document.get(name, default)
    if type(value) not in (float, int) or not 1e-30 <= value <= 1e30:
        raise ValueError(f"{name} must be a finite positive number in [1e-30, 1e30]")
    return float(value)


def _require(document, name, expected, *, default=None):
    value = document.get(name, default)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"{name} must be {expected!r}")


def _unique_items(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate JSON member {key!r}")
        result[key] = value
    return result


def parse_json(content, name):
    return _object(json.loads(content, object_pairs_hook=_unique_items), name)


def read_json(path: Path) -> dict:
    return parse_json(path.read_bytes(), path.name)


@dataclass(frozen=True)
class VisionConfig:
    image_size: int
    patch_size: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    layer_norm_eps: float

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    num_hidden_layers: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass(frozen=True)
class ModelConfig:
    vision: VisionConfig
    text: TextConfig
    grid_pinpoints: tuple[tuple[int, int], ...]
    image_token_id: int
    video_token_id: int
    eos_token_id: int

    @classmethod
    def from_dir(cls, root: Path) -> ModelConfig:
        return cls.parse(read_json(root / "config.json"), read_json(root / "generation_config.json"))

    @classmethod
    def parse(cls, document: dict, generation: dict) -> ModelConfig:
        _require(document, "model_type", "llava_onevision")
        _require(document, "vision_feature_layer", -1)
        _require(document, "vision_feature_select_strategy", "full")
        _require(document, "vision_aspect_ratio", "anyres_max_9")
        _require(document, "projector_hidden_act", "gelu")
        _require(document, "use_image_newline_parameter", True)
        if document.get("quantization_config") is not None:
            raise ValueError("LLaVA-OneVision requires unquantized checkpoint weights")
        vision_doc = _object(document.get("vision_config"), "vision_config")
        _require(vision_doc, "model_type", "siglip_vision_model")
        _require(vision_doc, "vision_use_head", False)
        _require(vision_doc, "hidden_act", "gelu_pytorch_tanh", default="gelu_pytorch_tanh")
        _require(vision_doc, "num_channels", 3, default=3)
        vision_heads = _int(vision_doc, "num_attention_heads", 1, 32)
        vision = VisionConfig(
            image_size=_int(vision_doc, "image_size", 8, 512),
            patch_size=_int(vision_doc, "patch_size", 1, 64),
            hidden_size=_int(vision_doc, "hidden_size", vision_heads, 4096),
            intermediate_size=_int(vision_doc, "intermediate_size", 1, 32768),
            num_attention_heads=vision_heads,
            num_hidden_layers=_int(vision_doc, "num_hidden_layers", 1, 64),
            layer_norm_eps=_positive(vision_doc, "layer_norm_eps", 1e-6),
        )
        if vision.hidden_size % vision_heads:
            raise ValueError("Vision hidden_size must be divisible by num_attention_heads")
        if not 1 <= vision.patches_per_side <= 32:
            raise ValueError("Vision image_size and patch_size must give 1–32 patches per side")

        text_doc = _object(document.get("text_config"), "text_config")
        _require(text_doc, "model_type", "qwen2")
        _require(text_doc, "tie_word_embeddings", True)
        _require(text_doc, "use_sliding_window", False, default=False)
        _require(text_doc, "hidden_act", "silu", default="silu")
        if text_doc.get("quantization_config") is not None or text_doc.get("rope_scaling") is not None:
            raise ValueError("Only unquantized Qwen2 with default RoPE is supported")
        text_heads = _int(text_doc, "num_attention_heads", 1, 64)
        rope_doc = _object(text_doc.get("rope_parameters", {}), "rope_parameters")
        _require(rope_doc, "rope_type", "default", default="default")
        text = TextConfig(
            hidden_size=_int(text_doc, "hidden_size", text_heads, 4096),
            intermediate_size=_int(text_doc, "intermediate_size", 1, 32768),
            num_attention_heads=text_heads,
            num_key_value_heads=_int(text_doc, "num_key_value_heads", 1, text_heads),
            num_hidden_layers=_int(text_doc, "num_hidden_layers", 1, 64),
            vocab_size=_int(text_doc, "vocab_size", 1, 262144),
            max_position_embeddings=_int(text_doc, "max_position_embeddings", 1, 32768, default=32768),
            rms_norm_eps=_positive(text_doc, "rms_norm_eps", 1e-6),
            rope_theta=_positive(rope_doc, "rope_theta", _positive(text_doc, "rope_theta", 10000.0)),
        )
        if text.hidden_size % (2 * text_heads):
            raise ValueError("Text hidden_size must give an even attention head width")
        if text_heads % text.num_key_value_heads:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        _require(text_doc, "head_dim", text.head_dim, default=text.head_dim)
        _require(text_doc, "layer_types", ["full_attention"] * text.num_hidden_layers,
                 default=["full_attention"] * text.num_hidden_layers)
        grid = document.get("image_grid_pinpoints")
        if not isinstance(grid, list) or not 1 <= len(grid) <= 36 or any(
            not isinstance(pair, list) or len(pair) != 2 or any(
                type(value) is not int or value not in range(vision.image_size, 7 * vision.image_size,
                                                            vision.image_size)
                for value in pair)
            for pair in grid
        ):
            raise ValueError("image_grid_pinpoints must be valid tile-aligned resolutions")
        points = tuple((height, width) for height, width in grid)
        if len(set(points)) != len(points):
            raise ValueError("image_grid_pinpoints contains a repeated resolution")
        image = _int(document, "image_token_index", 0, text.vocab_size - 1)
        video = _int(document, "video_token_index", 0, text.vocab_size - 1)
        eos = _int(generation, "eos_token_id", 0, text.vocab_size - 1)
        if len({image, video, eos}) != 3:
            raise ValueError("Image, video and EOS ids must be distinct")
        return cls(vision, text, points, image, video, eos)
