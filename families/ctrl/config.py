# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for a causal CTRL decoder with a tied output projection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

# TensorRT dimensions and token IDs are represented as signed 32-bit integers.
_INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class CtrlConfig:
    vocab_size: int
    n_positions: int
    n_embd: int
    n_layer: int
    n_head: int
    dff: int
    layer_norm_epsilon: float
    eos_token_ids: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def _dimension(raw: dict, name: str, default: int) -> int:
    value = raw.get(name, default)
    if type(value) is not int or not 1 <= value <= _INT32_MAX:
        raise ValueError(f"CTRL {name} must be a positive int32 dimension")
    return value


def parse_config(raw: dict, generation: dict | None) -> CtrlConfig:
    if raw.get("model_type") != "ctrl":
        raise ValueError("CTRL requires model_type='ctrl'")
    if raw.get("architectures", ["CTRLLMHeadModel"]) != ["CTRLLMHeadModel"]:
        raise ValueError("CTRL requires the CTRLLMHeadModel architecture")
    if raw.get("tie_word_embeddings", True) is not True:
        raise ValueError("CTRL requires tied word embeddings")
    if raw.get("pruned_heads", {}) != {}:
        raise ValueError("CTRL does not support pruned attention heads")
    if raw.get("use_cache", True) is not True:
        raise ValueError("CTRL requires use_cache=True")

    width = _dimension(raw, "n_embd", 1280)
    heads = _dimension(raw, "n_head", 16)
    if width % 2 or width % heads:
        raise ValueError("CTRL n_embd must be even and divisible by n_head")
    vocab_size = _dimension(raw, "vocab_size", 246534)
    eps = raw.get("layer_norm_epsilon", 1e-6)
    if type(eps) not in (int, float) or not 2**-126 <= eps <= 3.4028234663852886e38:
        raise ValueError("CTRL layer_norm_epsilon must be a positive, normal float32 value")
    source = raw if generation is None else generation
    eos = source.get("eos_token_id")
    ids = [] if eos is None else eos if isinstance(eos, list) else [eos]
    if any(type(token) is not int or not 0 <= token < vocab_size for token in ids):
        raise ValueError("CTRL EOS IDs must be integers in the vocabulary")
    if len(set(ids)) != len(ids):
        raise ValueError("CTRL EOS IDs must be unique")

    return CtrlConfig(
        vocab_size=vocab_size,
        n_positions=_dimension(raw, "n_positions", 256),
        n_embd=width,
        n_layer=_dimension(raw, "n_layer", 48),
        n_head=heads,
        dff=_dimension(raw, "dff", 8192),
        layer_norm_epsilon=float(eps),
        eos_token_ids=tuple(ids),
    )


def parse_json_object(data: bytes, name: str) -> dict:
    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"CTRL {name} repeats the key {key!r}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ValueError(f"CTRL {name} contains invalid JSON constant {value!r}")

    result = json.loads(
        data.decode("utf-8"), object_pairs_hook=unique, parse_constant=reject_constant
    )
    if not isinstance(result, dict):
        raise ValueError(f"CTRL {name} must be a JSON object")
    return result


def load_config(model_dir: Path) -> CtrlConfig:
    config = parse_json_object((model_dir / "config.json").read_bytes(), "config.json")
    gen_file = model_dir / "generation_config.json"
    try:
        generation = parse_json_object(gen_file.read_bytes(), gen_file.name)
    except FileNotFoundError:
        generation = None
    return parse_config(config, generation)
