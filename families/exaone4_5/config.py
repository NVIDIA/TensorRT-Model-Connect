# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint geometry for the native BF16 EXAONE 4.5 graph."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

MODEL_TYPE = "exaone4_5"
ARCHITECTURE = "Exaone4_5_ForConditionalGeneration"


def _object(data: dict, key: str) -> dict:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return value


def _int(data: dict, key: str, minimum: int = 1, maximum: int = 2**31 - 1) -> int:
    value = data.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
    return value


def _number(data: dict, key: str) -> float:
    value = data.get(key)
    if (
        type(value) not in (int, float)
        or not 2**-126 <= value <= 3.402823466e38
        or not isfinite(value)
    ):
        raise ValueError(f"{key} must be positive and normal in FP32")
    return float(value)


def _require(data: dict, key: str, expected: object) -> None:
    actual = data.get(key)
    if type(actual) is not type(expected) or actual != expected:
        raise ValueError(f"unsupported {key} ({actual!r}), expected {expected!r}")


@dataclass(frozen=True)
class RopeConfig:
    theta: float
    factor: float
    high_freq_factor: float
    low_freq_factor: float
    original_context: int

    @classmethod
    def from_dict(cls, data: dict) -> RopeConfig:
        _require(data, "rope_type", "llama3")
        config = cls(
            _number(data, "rope_theta"),
            _number(data, "factor"),
            _number(data, "high_freq_factor"),
            _number(data, "low_freq_factor"),
            _int(data, "original_max_position_embeddings"),
        )
        if (
            config.theta <= 1
            or config.factor < 1
            or config.high_freq_factor <= config.low_freq_factor
        ):
            raise ValueError("invalid llama3 rope_scaling parameters")
        return config


@dataclass(frozen=True)
class TextConfig:
    hidden_size: int
    intermediate_size: int
    heads: int
    kv_heads: int
    local_attention: tuple[bool, ...]
    sliding_window: int
    max_context: int
    rms_eps: float
    rope: RopeConfig

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.heads

    @classmethod
    def from_dict(cls, data: dict) -> TextConfig:
        _require(data, "model_type", "exaone4_5_text")
        _require(data, "hidden_act", "silu")
        hidden = _int(data, "hidden_size", maximum=16384)
        heads = _int(data, "num_attention_heads")
        kv_heads = _int(data, "num_key_value_heads", maximum=128)
        if hidden % heads or (hidden // heads) % 2 or hidden // heads > 256:
            raise ValueError(
                "num_attention_heads must partition hidden_size into even heads of width at most 256"
            )
        if heads % kv_heads:
            raise ValueError("num_key_value_heads must divide num_attention_heads")
        if "head_dim" in data:
            _require(data, "head_dim", hidden // heads)
        layer_types = data.get("layer_types")
        if (
            not isinstance(layer_types, list)
            or len(layer_types) != _int(data, "num_hidden_layers", maximum=128)
            or any(kind not in ("sliding_attention", "full_attention") for kind in layer_types)
        ):
            raise ValueError(
                "layer_types must specify sliding_attention or full_attention for every layer"
            )
        max_context = _int(data, "max_position_embeddings")
        sliding_window = _int(data, "sliding_window")
        if sliding_window > max_context:
            raise ValueError("sliding_window must fit max_position_embeddings")
        return cls(
            hidden,
            _int(data, "intermediate_size"),
            heads,
            kv_heads,
            tuple(kind == "sliding_attention" for kind in layer_types),
            sliding_window,
            max_context,
            _number(data, "rms_norm_eps"),
            RopeConfig.from_dict(_object(data, "rope_scaling")),
        )


@dataclass(frozen=True)
class VisionConfig:
    hidden_size: int
    intermediate_size: int
    depth: int
    heads: int
    kv_heads: int
    full_attention: frozenset[int]
    window_merge_cells: int
    patch_size: int
    temporal_patch_size: int
    merge_size: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.heads

    @property
    def patch_values(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size**2

    @classmethod
    def from_dict(cls, data: dict, text_hidden_size: int) -> VisionConfig:
        _require(data, "model_type", "exaone4_5_vision")
        _require(data, "out_hidden_size", text_hidden_size)
        _require(data, "hidden_act", "silu")
        _require(data, "in_channels", 3)
        hidden = _int(data, "hidden_size", maximum=16384)
        heads = _int(data, "num_heads")
        kv_heads = _int(data, "num_key_value_heads", maximum=128)
        if hidden % heads or (hidden // heads) % 4 or hidden // heads > 256:
            raise ValueError(
                "num_heads must partition hidden_size into heads of width divisible by four and at most 256"
            )
        if heads % kv_heads:
            raise ValueError("num_key_value_heads must divide num_heads")
        depth = _int(data, "depth", maximum=128)
        full = data.get("fullatt_block_indexes")
        if (
            not isinstance(full, list)
            or any(type(index) is not int or not 0 <= index < depth for index in full)
            or len(full) != len(set(full))
        ):
            raise ValueError("fullatt_block_indexes must contain distinct vision layer indices")
        patch_size = _int(data, "patch_size", maximum=32)
        merge_size = _int(data, "spatial_merge_size", maximum=8)
        window_size = _int(data, "window_size")
        if (
            window_size % (patch_size * merge_size)
            or window_size // (patch_size * merge_size) > 128
        ):
            raise ValueError("window_size must span an integral number of merge cells, at most 128")
        return cls(
            hidden,
            _int(data, "intermediate_size"),
            depth,
            heads,
            kv_heads,
            frozenset(full),
            window_size // (patch_size * merge_size),
            patch_size,
            _int(data, "temporal_patch_size", maximum=4),
            merge_size,
        )


@dataclass(frozen=True)
class ModelConfig:
    text: TextConfig
    vision: VisionConfig
    vocab_size: int
    eos_token_id: int
    image_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    video_token_id: int

    @classmethod
    def from_dict(cls, data: dict) -> ModelConfig:
        _require(data, "model_type", MODEL_TYPE)
        _require(data, "architectures", [ARCHITECTURE])
        _require(data, "tie_word_embeddings", False)
        text = _object(data, "text_config")
        text_config = TextConfig.from_dict(text)
        vision_config = VisionConfig.from_dict(
            _object(data, "vision_config"), text_config.hidden_size
        )
        vocab = _int(data, "vocab_size", maximum=1048576)
        _require(text, "vocab_size", vocab)
        tokens = (
            _int(text, "eos_token_id"),
            *(
                _int(data, key)
                for key in (
                    "image_token_id",
                    "vision_start_token_id",
                    "vision_end_token_id",
                    "video_token_id",
                )
            ),
        )
        if max(tokens) >= vocab or len(set(tokens)) != len(tokens):
            raise ValueError("EOS and vision token IDs must be distinct members of the vocabulary")
        return cls(text_config, vision_config, vocab, *tokens)
