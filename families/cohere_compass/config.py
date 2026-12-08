# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint topology for Cohere Compass vision and text generation."""

from dataclasses import dataclass
import json
from math import isqrt


MODEL_TYPE = "cohere_compass"
ARCHITECTURE = "CohereCompassForConditionalGeneration"


def _expect(raw, expected):
    for key, value in expected.items():
        actual = raw.get(key)
        if json.dumps(actual, sort_keys=True) != json.dumps(value, sort_keys=True):
            raise ValueError(f"{key} must be {value!r}")


def _object(raw, key):
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be an object")
    return value


def _integer(raw, key, minimum=1, maximum=2**31 - 1):
    value = raw.get(key)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} must be an integer in [{minimum}, {maximum}]")
    return value


def _positive(raw, key):
    value = raw.get(key)
    if type(value) not in (int, float) or not 2**-126 <= value <= 3.4028234663852886e38:
        raise ValueError(f"{key} must be a finite positive normal FP32 number")
    return float(value)


@dataclass(frozen=True)
class TextConfig:
    width: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    vocab_size: int
    sliding_layers: tuple[bool, ...]
    rope_theta: float
    rope_axes: tuple[int, ...]
    sliding_window: int
    max_positions: int
    norm_epsilon: float
    logit_scale: float
    bos_token_id: int
    eos_token_id: int


@dataclass(frozen=True)
class VisionConfig:
    width: int
    intermediate: int
    heads: int
    position_side: int
    depth: int
    deepstack_layers: tuple[int, ...]
    patch_size: int
    temporal_patch_size: int
    merge_size: int


@dataclass(frozen=True)
class CompassConfig:
    text: TextConfig
    vision: VisionConfig
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int


def _rope_axes(rope, head_dim):
    sections = rope.get("mrope_section")
    if (
        not isinstance(sections, list)
        or len(sections) != 3
        or any(type(section) is not int or section <= 0 for section in sections)
        or sum(sections) != head_dim // 2
        or 3 * max(sections[1:]) > head_dim // 2
    ):
        raise ValueError("mrope_section must cover the rotary frequencies")
    axes = [0] * (head_dim // 2)
    for axis in (1, 2):
        for index in range(axis, sections[axis] * 3, 3):
            axes[index] = axis
    return tuple(axes)


def _text_config(raw):
    _expect(
        raw,
        {
            "model_type": "cohere_compass_text",
            "hidden_act": "silu",
            "attention_bias": False,
            "tie_word_embeddings": True,
        },
    )
    layers = _integer(raw, "num_hidden_layers")
    layer_types = raw.get("layer_types")
    if (
        not isinstance(layer_types, list)
        or len(layer_types) != layers
        or "sliding_attention" not in layer_types
        or any(layer not in ("sliding_attention", "full_attention") for layer in layer_types)
    ):
        raise ValueError("layer_types must identify each decoder layer")
    width = _integer(raw, "hidden_size", 1, 8192)
    heads = _integer(raw, "num_attention_heads")
    kv_heads = _integer(raw, "num_key_value_heads")
    head_dim = _integer(raw, "head_dim", 2, 256)
    if heads % kv_heads:
        raise ValueError("num_key_value_heads must divide num_attention_heads")
    if head_dim % 2 or heads * head_dim != width:
        raise ValueError("head_dim must be even and heads × head_dim must match hidden_size")
    rope_params = _object(raw, "rope_parameters")
    if rope_params.get("full_attention") is not None:
        raise ValueError("full_attention must have no rotary embeddings")
    rope = _object(rope_params, "sliding_attention")
    _expect(rope, {"rope_type": "default", "mrope_interleaved": True})
    theta = _positive(rope, "rope_theta")
    if theta < 1:
        raise ValueError("rope_theta must be at least 1")
    vocab_size = _integer(raw, "vocab_size", 256, 1 << 20)
    return TextConfig(
        width=width,
        intermediate=_integer(raw, "intermediate_size"),
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        sliding_layers=tuple(layer == "sliding_attention" for layer in layer_types),
        rope_theta=theta,
        rope_axes=_rope_axes(rope, head_dim),
        sliding_window=_integer(raw, "sliding_window", 1, 524288),
        max_positions=_integer(raw, "max_position_embeddings"),
        norm_epsilon=_positive(raw, "layer_norm_eps"),
        logit_scale=_positive(raw, "logit_scale"),
        bos_token_id=_integer(raw, "bos_token_id", 0, vocab_size - 1),
        eos_token_id=_integer(raw, "eos_token_id", 0, vocab_size - 1),
    )


def _vision_config(raw, text):
    _expect(
        raw,
        {
            "model_type": "cohere_compass_vision",
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": 3,
            "out_hidden_size": text.width,
        },
    )
    width = _integer(raw, "hidden_size")
    heads = _integer(raw, "num_heads")
    if width % (4 * heads) or width // heads > 256:
        raise ValueError("vision hidden_size must give a supported head width divisible by four")
    positions = _integer(raw, "num_position_embeddings", 1, 512**2)
    position_side = isqrt(positions)
    if position_side**2 != positions:
        raise ValueError("num_position_embeddings must be a square grid")
    depth = _integer(raw, "depth")
    indices = raw.get("deepstack_visual_indexes")
    if (
        not isinstance(indices, list)
        or not 0 < len(indices) <= min(8, len(text.sliding_layers))
        or any(type(index) is not int or not 0 <= index < depth for index in indices)
        or sorted(set(indices)) != indices
    ):
        raise ValueError("deepstack_visual_indexes must be unique, sorted vision layer indices")
    return VisionConfig(
        width=width,
        intermediate=_integer(raw, "intermediate_size"),
        heads=heads,
        position_side=position_side,
        depth=depth,
        deepstack_layers=tuple(indices),
        patch_size=_integer(raw, "patch_size", 1, 64),
        temporal_patch_size=_integer(raw, "temporal_patch_size", 1, 8),
        merge_size=_integer(raw, "spatial_merge_size", 1, 8),
    )


def parse_config(raw: dict) -> CompassConfig:
    _expect(
        raw,
        {
            "model_type": MODEL_TYPE,
            "architectures": [ARCHITECTURE],
            "tie_word_embeddings": True,
            "fusion_config": {"patch_embeddings": True},
        },
    )
    if raw.get("quantization_config") is not None:
        raise ValueError("quantized Cohere Compass checkpoints are unsupported")
    text = _text_config(_object(raw, "text_config"))
    vision = _vision_config(_object(raw, "vision_config"), text)
    media_ids = {
        key: _integer(raw, key, 0, text.vocab_size - 1)
        for key in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        )
    }
    if len({text.bos_token_id, text.eos_token_id, *media_ids.values()}) != len(media_ids) + 2:
        raise ValueError("BOS, EOS and media token IDs must be distinct")
    return CompassConfig(text=text, vision=vision, **media_ids)
