# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fuyu's Persimmon topology and processor configuration."""

import json
import math
from dataclasses import dataclass
from pathlib import Path


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _integer(config, key, default, minimum, maximum):
    value = config.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"Invalid Fuyu {key}: {value!r}")
    return value


def _positive(config, key, default, minimum, maximum):
    value = config.get(key, default)
    if type(value) not in (int, float) or not minimum <= value <= maximum:
        raise ValueError(f"Invalid Fuyu {key}: {value!r}")
    return float(value)


def _fixed(config, key, expected):
    value = config.get(key, expected)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"Unsupported Fuyu {key}: {value!r}")


@dataclass(frozen=True)
class FuyuConfig:
    width: int
    intermediate: int
    heads: int
    layers: int
    vocab: int
    capacity: int
    patch_size: int
    bos: int
    eos: int
    image_id: int
    eps: float
    theta: float
    rotary_width: int

    @property
    def head_dim(self):
        return self.width // self.heads

    @property
    def patch_values(self):
        return self.patch_size * self.patch_size * 3

    @classmethod
    def from_json(cls, root):
        _fixed(root, "model_type", "fuyu")
        _fixed(root, "num_channels", 3)
        decoder = root.get("text_config", {})
        if not isinstance(decoder, dict):
            raise ValueError("Fuyu text_config must be an object")
        _fixed(decoder, "model_type", "persimmon")

        # The published config duplicates Persimmon defaults at the root.
        # Explicit nested overrides must agree with the outer topology.
        settings = {name: val for name, val in root.items() if name != "model_type"}
        for name, value in decoder.items():
            if name == "model_type":
                continue
            if name in settings and (type(settings[name]) is not type(value) or settings[name] != value):
                raise ValueError(f"Inconsistent Fuyu text_config.{name}")
            settings[name] = value
        for key, expected in (
            ("hidden_act", "relu2"),
            ("qk_layernorm", True),
            ("tie_word_embeddings", False),
            ("use_cache", True),
            ("rope_scaling", None),
            ("rope_parameters", None),
        ):
            _fixed(settings, key, expected)
        width = _integer(settings, "hidden_size", 4096, 4, 8192)
        heads = _integer(settings, "num_attention_heads", 64, 1, width)
        _fixed(settings, "num_key_value_heads", heads)
        factor = _positive(settings, "partial_rotary_factor", 0.5, 0.01, 1.0)
        rotary_width = math.floor(width // heads * factor)
        if width % heads or rotary_width == 0 or rotary_width % 2:
            raise ValueError("Fuyu requires whole attention heads and a positive even rotary width")
        vocab = _integer(settings, "vocab_size", 262144, 1, 262144)
        return cls(
            width=width,
            intermediate=_integer(settings, "intermediate_size", 16384, 1, 32768),
            heads=heads,
            layers=_integer(settings, "num_hidden_layers", 36, 1, 64),
            vocab=vocab,
            capacity=_integer(settings, "max_position_embeddings", 16384, 4, 16384),
            patch_size=_integer(root, "patch_size", 30, 1, 30),
            bos=_integer(root, "bos_token_id", 1, 1, vocab - 1),
            eos=_integer(root, "eos_token_id", 2, 1, vocab - 1),
            image_id=_integer(root, "image_token_id", 71011, 1, vocab - 1),
            eps=_positive(settings, "layer_norm_eps", 1e-5, 1e-30, 1.0),
            theta=_positive(settings, "rope_theta", 10000.0, 1.0, 1e12),
            rotary_width=rotary_width,
        )


def processor_shape(root: dict, patch_size: int) -> tuple[int, int]:
    """Accept the published Fuyu RGB, bilinear, byte-rescale processor."""
    for key, expected in (
        ("image_processor_type", "FuyuImageProcessor"),
        ("padding_mode", "constant"),
        ("do_resize", True),
        ("do_pad", True),
        ("do_rescale", True),
        ("do_normalize", True),
        ("resample", 2),
    ):
        _fixed(root, key, expected)
    for key, expected in (
        ("padding_value", 1.0),
        ("rescale_factor", 1.0 / 255.0),
        ("image_mean", 0.5),
        ("image_std", 0.5),
    ):
        value = root.get(key, expected)
        if type(value) not in (int, float) or value != expected:
            raise ValueError(f"Unsupported Fuyu processor {key}: {value!r}")
    size = root.get("size", {})
    if not isinstance(size, dict) or ("size" in root and size.keys() != {"height", "width"}):
        raise ValueError("Fuyu processor size must contain height and width")
    height = _integer(size, "height", 1080, patch_size, 1080)
    width = _integer(size, "width", 1920, patch_size, 1920)
    target_height = _integer(root, "target_height", height, patch_size, 1080)
    target_width = _integer(root, "target_width", width, patch_size, 1920)
    if size and (height, width) != (target_height, target_width):
        raise ValueError("Fuyu processor size differs from the target dimensions")
    height, width = target_height, target_width
    processor_patch = root.get("patch_size", {"height": 30, "width": 30})
    if not isinstance(processor_patch, dict) or processor_patch.keys() != {"height", "width"}:
        raise ValueError("Fuyu processor patch size must contain height and width")
    if any(type(value) is not int or value != patch_size for value in processor_patch.values()):
        raise ValueError("Fuyu processor patch size differs from the model")
    if height % patch_size or width % patch_size:
        raise ValueError("Fuyu processor target dimensions must be a multiple of patch_size")
    return height, width


def validate_generation_config(
    generation: dict, config: FuyuConfig, *, from_model_config: bool = False,
) -> None:
    """The native Task implements greedy generation and the model's stop token."""
    if from_model_config:
        from transformers import GenerationConfig

        # use_cache is already validated as part of the decoder topology.
        generation_keys = GenerationConfig().to_dict().keys() - {"use_cache"}
        nested = generation.get("text_config", {})
        inherited = {key: nested[key] for key in generation_keys & nested.keys()}
        inherited.update({key: generation[key] for key in generation_keys & generation.keys()})
        generation = inherited
    supported = {
        "bos_token_id", "eos_token_id", "pad_token_id", "do_sample",
        "_from_model_config", "transformers_version",
    }
    if unsupported := generation.keys() - supported:
        raise ValueError(f"Unsupported Fuyu generation options: {sorted(unsupported)}")
    _fixed(generation, "eos_token_id", config.eos)
    _fixed(generation, "bos_token_id", config.bos)
    _fixed(generation, "do_sample", False)
    # The single unpadded request has no pad tokens. Reject invalid metadata.
    if generation.get("pad_token_id") is not None:
        _integer(generation, "pad_token_id", None, 0, config.vocab - 1)
    if "_from_model_config" in generation and type(generation["_from_model_config"]) is not bool:
        raise ValueError("Invalid Fuyu _from_model_config flag")
    if "transformers_version" in generation and not isinstance(generation["transformers_version"], str):
        raise ValueError("Invalid Fuyu transformers_version")
