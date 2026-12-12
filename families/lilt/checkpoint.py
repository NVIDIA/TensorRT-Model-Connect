# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Configuration and safetensors schema for the base LiLT encoder."""

import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    hidden_size: int
    num_attention_heads: int
    num_hidden_layers: int
    channel_shrink_ratio: int
    intermediate_size: int
    max_position_embeddings: int
    max_2d_position_embeddings: int
    vocab_size: int
    layer_norm_eps: float

    @property
    def layout_width(self):
        return self.hidden_size // self.channel_shrink_ratio


def unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate LiLT JSON key: {key}")
        result[key] = value
    return result


def load_config(path):
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_json_object)
    required = {
        "architectures": ["LiltModel"],
        "model_type": "lilt",
        "hidden_act": "gelu",
        "position_embedding_type": "absolute",
        "type_vocab_size": 1,
        "bos_token_id": 0,
        "pad_token_id": 1,
        "eos_token_id": 2,
    }
    for key, expected in required.items():
        value = raw.get(key)
        if type(value) is not type(expected) or value != expected:
            raise ValueError(f"Unsupported LiLT {key}: {value!r}")
    bounds = {
        "hidden_size": (6, 1024),
        "num_attention_heads": (1, 32),
        "num_hidden_layers": (1, 24),
        "channel_shrink_ratio": (1, 16),
        "intermediate_size": (1, 4096),
        "max_position_embeddings": (6, 514),
        "max_2d_position_embeddings": (1001, 1024),
        "vocab_size": (5, 50265),
    }
    dimensions = {}
    for key, (minimum, maximum) in bounds.items():
        value = raw.get(key)
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"Invalid LiLT {key}: {value!r}")
        dimensions[key] = value
    cfg = Config(**dimensions, layer_norm_eps=raw.get("layer_norm_eps"))
    if (
        cfg.hidden_size % 6
        or cfg.hidden_size % (cfg.num_attention_heads * cfg.channel_shrink_ratio)
        or cfg.intermediate_size % cfg.channel_shrink_ratio
    ):
        raise ValueError("Incompatible LiLT text and layout widths")
    eps = cfg.layer_norm_eps
    if type(eps) not in (int, float) or not 2**-126 <= eps <= 1 or not math.isfinite(eps):
        raise ValueError("LiLT layer_norm_eps must be positive and normal in FP32")
    return cfg


def weight_shapes(cfg):
    width, layout = cfg.hidden_size, cfg.layout_width
    shapes = {
        "embeddings.word_embeddings.weight": (cfg.vocab_size, width),
        "embeddings.position_embeddings.weight": (cfg.max_position_embeddings, width),
        "embeddings.token_type_embeddings.weight": (1, width),
        "layout_embeddings.box_position_embeddings.weight": (cfg.max_position_embeddings, layout),
    }

    def affine(name, size):
        shapes[f"{name}.weight"] = (size,)
        shapes[f"{name}.bias"] = (size,)

    def linear(name, inputs, outputs):
        shapes[f"{name}.weight"] = (outputs, inputs)
        shapes[f"{name}.bias"] = (outputs,)

    for axis in "xyhw":
        shapes[f"layout_embeddings.{axis}_position_embeddings.weight"] = (
            cfg.max_2d_position_embeddings,
            width // 6,
        )
    linear("layout_embeddings.box_linear_embeddings", width, layout)
    affine("embeddings.LayerNorm", width)
    affine("layout_embeddings.LayerNorm", layout)

    for index in range(cfg.num_hidden_layers):
        layer = f"encoder.layer.{index}"
        for prefix, channels in (("", width), ("layout_", layout)):
            intermediate = cfg.intermediate_size * channels // width
            output = f"{layer}.{prefix}output"
            attention_output = f"{layer}.attention.{prefix}output"
            for field in ("query", "key", "value"):
                linear(f"{layer}.attention.self.{prefix}{field}", channels, channels)
            linear(f"{attention_output}.dense", channels, channels)
            affine(f"{attention_output}.LayerNorm", channels)
            linear(f"{layer}.{prefix}intermediate.dense", channels, intermediate)
            linear(f"{output}.dense", intermediate, channels)
            affine(f"{output}.LayerNorm", channels)
    return shapes


def load_weights(path, cfg):
    import numpy as np
    from safetensors import safe_open

    shapes = weight_shapes(cfg)
    with safe_open(str(path), framework="np") as reader:
        keys = set(reader.keys())
        for name, shape in shapes.items():
            if name not in keys:
                raise ValueError(f"Missing LiLT tensor: {name}")
            tensor = reader.get_slice(name)
            if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != "F32":
                raise ValueError(f"Invalid FP32 LiLT tensor shape or dtype: {name}")
        weights = {name: reader.get_tensor(name) for name in shapes}
    for name, value in weights.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Nonfinite LiLT weight: {name}")
    return weights
