# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint configuration for the DeepSeek-VL 1.3B chat topology."""

from dataclasses import dataclass
import json


def _object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate DeepSeek-VL configuration key {name!r}")
        result[name] = value
    return result


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=_object)
    if not isinstance(result, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return result


def _verify(source, required, defaults):
    if not isinstance(source, dict):
        raise ValueError("expected a DeepSeek-VL configuration object")
    settings = {**defaults, **source}
    for name, expected in (required | defaults).items():
        actual = settings.get(name)
        valid_type = type(actual) is type(expected)
        if isinstance(expected, float):
            valid_type = type(actual) in (int, float)
        if not valid_type or actual != expected:
            raise ValueError(f"DeepSeek-VL requires {name}={expected!r}, got {actual!r}")
    return settings


@dataclass(frozen=True)
class Config:
    text: dict
    vision: dict
    image_token_id: int

    @property
    def image_token_count(self):
        return (self.vision["image_size"] // self.vision["patch_size"]) ** 2

    @classmethod
    def from_dir(cls, directory):
        root = read_json(directory / "config.json")
        _verify(root, {"model_type": "deepseek_vl", "image_token_id": 100015},
                {"architectures": ["DeepseekVLForConditionalGeneration"]})
        text = _verify(root.get("text_config"), {
            "model_type": "llama",
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "vocab_size": 102400,
            "max_position_embeddings": 16384,
        }, {
            "num_key_value_heads": 16,
            "head_dim": 128,
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": False,
            "rope_scaling": None,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-6,
        })
        vision = _verify(root.get("vision_config"), {
            "model_type": "siglip_vision_model",
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "image_size": 384,
            "patch_size": 16,
            "hidden_act": "gelu",
            "vision_use_head": False,
        }, {
            "num_channels": 3,
            "layer_norm_eps": 1e-6,
        })
        return cls(text=text, vision=vision, image_token_id=root["image_token_id"])
