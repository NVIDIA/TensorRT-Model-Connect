# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reformer checkpoint configuration, validated against the native TensorRT graph.

Hugging Face ``ReformerModelWithLMHead`` pairs two-stream reversible residual layers
(``Y_1 = X_1 + Attn(X_2)``, ``Y_2 = X_2 + FFN(Y_1)``) with local sliding-chunk and
LSH shared-QK self-attention, axial or standard positional embeddings, a final
``2 * hidden_size`` LayerNorm, and a biasless LM head. Every field that sizes or
alters that graph is checked against the pinned ``ReformerConfig`` defaults and the
supported topology.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCHITECTURE = "ReformerModelWithLMHead"
MODEL_TYPE = "reformer"
_INT32_MAX = (1 << 31) - 1
_FLOAT32_TINY = float(np.finfo(np.float32).tiny)
_FLOAT32_MAX = float(np.finfo(np.float32).max)
_FLOAT32_MAX_INT = int(np.finfo(np.float32).max)

_DEFAULT_ATTN_LAYERS = ("local", "lsh", "local", "lsh", "local", "lsh")
_DEFAULT_AXIAL_POS_SHAPE = (64, 64)
_DEFAULT_AXIAL_POS_EMBDS_DIM = (64, 192)


@dataclass(frozen=True)
class ReformerConfig:
    vocab_size: int
    hidden_size: int
    num_attention_heads: int
    attention_head_size: int
    feed_forward_size: int
    attn_layers: tuple[str, ...]
    max_position_embeddings: int
    axial_pos_embds: bool
    axial_pos_shape: tuple[int, int]
    axial_pos_embds_dim: tuple[int, int]
    local_attn_chunk_length: int
    local_num_chunks_before: int
    lsh_attn_chunk_length: int
    lsh_num_chunks_before: int
    layer_norm_eps: float
    eos_token_ids: tuple[int, ...]

    @property
    def num_hidden_layers(self) -> int:
        return len(self.attn_layers)

    @property
    def all_head_size(self) -> int:
        return self.num_attention_heads * self.attention_head_size

    @property
    def has_lsh(self) -> bool:
        return "lsh" in self.attn_layers

    @property
    def max_supported_sequence_length(self) -> int:
        if "local" in self.attn_layers and "lsh" in self.attn_layers:
            lcm = math.lcm(self.local_attn_chunk_length, self.lsh_attn_chunk_length)
            min_chunk = min(self.local_attn_chunk_length, self.lsh_attn_chunk_length)
            cap = min(self.max_position_embeddings, self.lsh_attn_chunk_length)
        elif "lsh" in self.attn_layers:
            lcm = self.lsh_attn_chunk_length
            min_chunk = self.lsh_attn_chunk_length
            cap = min(self.max_position_embeddings, self.lsh_attn_chunk_length)
        else:
            lcm = self.local_attn_chunk_length
            min_chunk = self.local_attn_chunk_length
            cap = self.max_position_embeddings
        # ReformerModel.forward pads lengths above min_chunk up to a multiple of lcm, which must
        # stay within both max_position_embeddings and lsh_attn_chunk_length (when LSH is present).
        if cap <= min_chunk:
            return cap
        return max(min_chunk, (cap // lcm) * lcm)


def _int_field(raw: dict, name: str, default: int, *, low: int = 1, high: int = _INT32_MAX) -> int:
    value = raw[name] if name in raw else default
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"Reformer config field {name!r} must be an integer in [{low}, {high}]")
    return value


def _bool_field(raw: dict, name: str, default: bool) -> bool:
    value = raw[name] if name in raw else default
    if not isinstance(value, bool):
        raise ValueError(f"Reformer config field {name!r} must be a boolean")
    return value


def _positive_float32(raw: dict, name: str, default: float) -> float:
    value = raw[name] if name in raw else default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Reformer config field {name!r} must be a number")
    if isinstance(value, int):
        if value <= 0 or value > _FLOAT32_MAX_INT:
            raise ValueError(
                f"Reformer config field {name!r} must be a positive, normal float32 value"
            )
        as_float = float(value)
    else:
        as_float = value
        if not math.isfinite(as_float) or as_float < _FLOAT32_TINY or as_float > _FLOAT32_MAX:
            raise ValueError(
                f"Reformer config field {name!r} must be a positive, normal float32 value"
            )
    with np.errstate(over="ignore"):
        stored = np.float32(as_float)
    if not np.isfinite(stored) or float(stored) < _FLOAT32_TINY:
        raise ValueError(
            f"Reformer config field {name!r} must be a positive, normal float32 value"
        )
    return float(stored)


def _pair_of_positive_ints(raw: dict, name: str, default: tuple[int, int]) -> tuple[int, int]:
    value = raw[name] if name in raw else list(default)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"Reformer config field {name!r} must be a 2-element integer list")
    items = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= _INT32_MAX:
            raise ValueError(
                f"Reformer config field {name!r} entries must be integers in [1, {_INT32_MAX}]"
            )
        items.append(item)
    return (items[0], items[1])


def _attn_layers(raw: dict) -> tuple[str, ...]:
    value = raw["attn_layers"] if "attn_layers" in raw else list(_DEFAULT_ATTN_LAYERS)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("Reformer config field 'attn_layers' must be a non-empty list")
    layers = []
    for item in value:
        if not isinstance(item, str) or item not in ("local", "lsh"):
            raise ValueError(
                f"Reformer attn_layers entries must be 'local' or 'lsh', got {item!r}"
            )
        layers.append(item)
    return tuple(layers)


def _eos_token_ids(raw: dict, generation: dict | None, vocab_size: int) -> tuple[int, ...]:
    if generation is not None:
        if "eos_token_id" not in generation:
            return ()
        value = generation["eos_token_id"]
    elif "eos_token_id" in raw:
        value = raw["eos_token_id"]
    else:
        value = 2
    if value is None:
        return ()
    values = value if isinstance(value, list) else [value]
    if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
        raise ValueError("Reformer eos_token_id must be an integer or a list of integers")
    if any(not 0 <= item < vocab_size for item in values):
        raise ValueError(f"Reformer eos_token_id must be inside the vocabulary [0, {vocab_size})")
    return tuple(dict.fromkeys(values))


def parse_config(raw: dict, generation: dict | None) -> ReformerConfig:
    """Validate ``config.json`` and optional ``generation_config.json``."""
    if raw.get("model_type") != MODEL_TYPE:
        raise ValueError(f"Reformer requires model_type={MODEL_TYPE!r}, got {raw.get('model_type')!r}")
    if raw.get("architectures") != [ARCHITECTURE]:
        raise ValueError(f"Reformer requires architectures=[{ARCHITECTURE!r}]")
    if _bool_field(raw, "is_decoder", False) is not True:
        raise ValueError("ReformerModelWithLMHead requires is_decoder=True")
    if _bool_field(raw, "tie_word_embeddings", False) is not False:
        raise ValueError("Reformer supports only tie_word_embeddings=False")
    hidden_act = raw["hidden_act"] if "hidden_act" in raw else "relu"
    if hidden_act != "relu":
        raise ValueError(f"Reformer supports only hidden_act='relu', got {hidden_act!r}")

    vocab_size = _int_field(raw, "vocab_size", 320)
    hidden_size = _int_field(raw, "hidden_size", 256)
    if 2 * hidden_size > _INT32_MAX:
        raise ValueError("Reformer hidden_size overflows 2 * hidden_size int32 width")
    num_heads = _int_field(raw, "num_attention_heads", 12)
    head_size = _int_field(raw, "attention_head_size", 64)
    if num_heads * head_size > _INT32_MAX:
        raise ValueError("Reformer num_attention_heads * attention_head_size exceeds int32")
    feed_forward_size = _int_field(raw, "feed_forward_size", 512)
    max_position_embeddings = _int_field(raw, "max_position_embeddings", 4096)
    layers = _attn_layers(raw)

    local_chunk = _int_field(raw, "local_attn_chunk_length", 64)
    local_before = _int_field(raw, "local_num_chunks_before", 1, low=0)
    local_after = _int_field(raw, "local_num_chunks_after", 0, low=0)
    if "local" in layers:
        if local_after != 0:
            raise ValueError("Causal Reformer local attention requires local_num_chunks_after=0")
        if local_before > 1:
            raise ValueError(
                "Reformer local attention supports local_num_chunks_before in {0, 1}; "
                "values >= 2 repeat keys circularly on two-chunk sequences in the reference"
            )

    lsh_chunk = _int_field(raw, "lsh_attn_chunk_length", 64)
    lsh_before = _int_field(raw, "lsh_num_chunks_before", 1, low=0)
    lsh_after = _int_field(raw, "lsh_num_chunks_after", 0, low=0)
    if "lsh" in layers and lsh_after != 0:
        raise ValueError("Causal Reformer LSH attention requires lsh_num_chunks_after=0")

    axial = _bool_field(raw, "axial_pos_embds", True)
    axial_shape = _pair_of_positive_ints(raw, "axial_pos_shape", _DEFAULT_AXIAL_POS_SHAPE)
    axial_dims = _pair_of_positive_ints(raw, "axial_pos_embds_dim", _DEFAULT_AXIAL_POS_EMBDS_DIM)
    if axial:
        if axial_dims[0] + axial_dims[1] != hidden_size:
            raise ValueError(
                f"Reformer axial_pos_embds_dim {axial_dims} must sum to hidden_size {hidden_size}"
            )
        if axial_shape[0] * axial_shape[1] < max_position_embeddings:
            raise ValueError(
                f"Reformer axial_pos_shape product {axial_shape[0] * axial_shape[1]} "
                f"must cover max_position_embeddings {max_position_embeddings}"
            )

    return ReformerConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        attention_head_size=head_size,
        feed_forward_size=feed_forward_size,
        attn_layers=layers,
        max_position_embeddings=max_position_embeddings,
        axial_pos_embds=axial,
        axial_pos_shape=axial_shape,
        axial_pos_embds_dim=axial_dims,
        local_attn_chunk_length=local_chunk,
        local_num_chunks_before=local_before,
        lsh_attn_chunk_length=lsh_chunk,
        lsh_num_chunks_before=lsh_before,
        layer_norm_eps=_positive_float32(raw, "layer_norm_eps", 1e-12),
        eos_token_ids=_eos_token_ids(raw, generation, vocab_size),
    )


def parse_json_object(data: bytes | str, name: str) -> dict:
    """Parse one standard JSON object, rejecting duplicate keys, NaN/Inf, and lone surrogates."""

    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Reformer {name} repeats the key {key!r}")
            result[key] = value
        return result

    def reject_non_standard(constant: str) -> float:
        raise ValueError(f"Reformer {name} holds non-standard JSON constant {constant}")

    if isinstance(data, bytes):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"Reformer {name} is not valid UTF-8") from error
    parsed = json.loads(data, object_pairs_hook=unique, parse_constant=reject_non_standard)
    if not isinstance(parsed, dict):
        raise ValueError(f"Reformer {name} must contain a JSON object")
    pending: list[object] = [parsed]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and any(0xD800 <= ord(ch) <= 0xDFFF for ch in item):
            raise ValueError(f"Reformer {name} holds a lone surrogate")
        elif isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"Reformer {name} holds a number outside the finite double range")
    return parsed


def load_config(model_dir: Path) -> ReformerConfig:
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Reformer requires config.json in {model_dir}")
    generation_path = model_dir / "generation_config.json"
    generation = (
        parse_json_object(generation_path.read_bytes(), generation_path.name)
        if generation_path.is_file()
        else None
    )
    return parse_config(parse_json_object(config_path.read_bytes(), config_path.name), generation)
