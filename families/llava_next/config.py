# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated LLaVA-NeXT Mistral and CLIP configuration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

from tensorrt_model_connect.model_support import ModelMetadata

from .support import describe


GRID = ((336, 672), (672, 336), (672, 672), (1008, 336), (336, 1008))
IMAGE_SIZE = 336
PATCH = 14
IMAGE_MEAN = [0.48145466, 0.4578275, 0.40821073]
IMAGE_STD = [0.26862954, 0.26130258, 0.27577711]


def _distinct_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate checkpoint configuration key {key!r}")
        result[key] = value
    return result


def read_config(path: Path):
    result = json.loads(path.read_text(), object_pairs_hook=_distinct_pairs)
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return result


def _integer(config, name, default, low, high):
    value = config.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"LLaVA-NeXT {name} must be an integer in [{low}, {high}]")
    return value


def _float(config, name, default, low, high):
    value = config.get(name, default)
    if type(value) not in (float, int) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"LLaVA-NeXT {name} is out of range")
    return float(value)


def _matches(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _matches(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _matches(a, b) for a, b in zip(actual, expected)
        )
    return actual == expected


def _require(config, expected, label):
    for name, value in expected.items():
        actual = config.get(name, value)
        if not _matches(actual, value):
            raise ValueError(f"Unsupported LLaVA-NeXT {label} value for {name}")


def _rope_base(text):
    bases = []
    if "rope_theta" in text:
        bases.append(_float(text, "rope_theta", None, 1.0, 1e9))
    for name in ("rope_parameters", "rope_scaling"):
        rope = text.get(name)
        if rope is None:
            continue
        if (
            not isinstance(rope, dict)
            or rope.get("rope_type", "default") != "default"
            or rope.get("type", "default") != "default"
            or set(rope) - {"rope_type", "type", "rope_theta"}
        ):
            raise ValueError("LLaVA-NeXT requires unscaled RoPE")
        if "rope_theta" in rope:
            bases.append(_float(rope, "rope_theta", None, 1.0, 1e9))
    if len(set(bases)) > 1:
        raise ValueError("Conflicting LLaVA-NeXT RoPE bases")
    return bases[0] if bases else 10000.0


def check_preprocessor(config):
    expected = {
        "size": {"shortest_edge": IMAGE_SIZE},
        "crop_size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
        "image_grid_pinpoints": [list(size) for size in GRID],
        "image_mean": IMAGE_MEAN,
        "image_std": IMAGE_STD,
        "resample": 3,
        "rescale_factor": 1 / 255,
        "do_resize": True,
        "do_center_crop": True,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_pad": True,
    }
    missing = expected.keys() - config.keys()
    if missing:
        raise ValueError(f"Missing LLaVA-NeXT processor fields: {', '.join(sorted(missing))}")
    _require(config, expected, "image processor")


def check_processor(config):
    expected = {
        "processor_class": "LlavaNextProcessor",
        "patch_size": PATCH,
        "num_additional_image_tokens": 1,
        "vision_feature_select_strategy": "default",
        "image_token": "<image>",
    }
    missing = expected.keys() - config.keys()
    if missing:
        raise ValueError(
            f"Missing LLaVA-NeXT prompt processor fields: {', '.join(sorted(missing))}"
        )
    _require(config, expected, "prompt processor")


@dataclass(frozen=True)
class ModelConfig:
    hidden: int
    intermediate: int
    layers: int
    heads: int
    kv_heads: int
    dim: int
    vocab: int
    max_position: int
    rms_eps: float
    rope_theta: float
    eos: int
    image_id: int
    vision_eps: float

    @property
    def maximum_image_tokens(self):
        side = IMAGE_SIZE // PATCH
        return side**2 + max((h // PATCH) * (w // PATCH + 1) for h, w in GRID)

    @classmethod
    def parse(cls, raw):
        if describe(ModelMetadata(config=raw, model_index={})) is None:
            raise ValueError("LLaVA-NeXT requires a CLIP tower and a Mistral decoder")
        text, vision = raw["text_config"], raw["vision_config"]
        if text.get("sliding_window", 4096) is not None:
            raise ValueError("LLaVA-NeXT requires full-context Mistral attention")
        if "quantization_config" in raw or "quantization_config" in text:
            raise ValueError("LLaVA-NeXT requires an unquantized checkpoint")
        _require(
            raw,
            {
                "image_grid_pinpoints": [list(size) for size in GRID],
                "use_image_newline_parameter": True,
                "vision_feature_layer": -2,
                "vision_feature_select_strategy": "default",
                "projector_hidden_act": "gelu",
                "multimodal_projector_bias": True,
            },
            "connector",
        )
        for name in (
            "hidden_size",
            "intermediate_size",
            "num_attention_heads",
            "num_hidden_layers",
            "image_size",
            "patch_size",
        ):
            if name not in vision:
                raise ValueError(f"Missing LLaVA-NeXT CLIP field {name}")
        _require(
            vision,
            {
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_attention_heads": 16,
                "num_hidden_layers": 24,
                "num_channels": 3,
                "image_size": IMAGE_SIZE,
                "patch_size": PATCH,
                "hidden_act": "quick_gelu",
            },
            "CLIP",
        )
        _require(
            text,
            {
                "attention_bias": False,
                "mlp_bias": False,
                "hidden_act": "silu",
                "tie_word_embeddings": False,
            },
            "decoder",
        )
        theta = _rope_base(text)
        hidden = _integer(text, "hidden_size", 4096, 2, 4096)
        heads = _integer(text, "num_attention_heads", 32, 1, 32)
        kv_heads = _integer(text, "num_key_value_heads", 8, 1, 32)
        dim = _integer(text, "head_dim", hidden // heads, 2, 128)
        if heads % kv_heads or heads * dim != hidden or dim % 2 or (kv_heads * dim) % 128:
            raise ValueError("Invalid LLaVA-NeXT attention dimensions")
        vocab = _integer(text, "vocab_size", 32000, 4, 32064)
        return cls(
            hidden,
            _integer(text, "intermediate_size", 14336, 1, 14336),
            _integer(text, "num_hidden_layers", 32, 1, 32),
            heads,
            kv_heads,
            dim,
            vocab,
            _integer(text, "max_position_embeddings", 32768, 2, 32768),
            _float(text, "rms_norm_eps", 1e-6, 1e-15, 1.0),
            theta,
            _integer(text, "eos_token_id", 2, 0, vocab - 1),
            _integer(raw, "image_token_index", 32000, 0, vocab - 1),
            _float(vision, "layer_norm_eps", 1e-5, 1e-15, 1.0),
        )
