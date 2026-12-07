# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate PLBART checkpoint, generation, and tokenizer configuration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate PLBART JSON key: {key}")
        result[key] = value
    return result


def read_object(path: Path) -> dict[str, object]:
    raw = path.read_text(encoding="utf-8")
    if "\x00" in raw:
        raise ValueError(f"Raw NUL in PLBART JSON file: {path.name}")
    data = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def _integer(settings: dict[str, object], key: str, default: int, low: int, high: int) -> int:
    value = settings[key] if key in settings else default
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"PLBART {key} must be an integer in [{low}, {high}]")
    return value


def _optional_integer(
    settings: dict[str, object], key: str, default: int | None, low: int, high: int
) -> int | None:
    value = settings[key] if key in settings else default
    if value is None:
        return None
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"PLBART {key} must be null or an integer in [{low}, {high}]")
    return value


def _boolean(settings: dict[str, object], key: str, default: bool) -> bool:
    value = settings[key] if key in settings else default
    if type(value) is not bool:
        raise ValueError(f"PLBART {key} must be a boolean")
    return value


def _require(settings: dict[str, object], key: str, default: object, expected: object) -> None:
    value = settings[key] if key in settings else default
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"PLBART {key} must be {expected!r}")


def _finite_number(settings: dict[str, object], key: str, default: float) -> float:
    value = settings[key] if key in settings else default
    if type(value) not in (int, float) or not math.isfinite(float(value)):
        raise ValueError(f"PLBART {key} must be a finite number")
    return float(value)


_MODEL_FIELDS = frozenset(
    {
        "model_type",
        "architectures",
        "activation_function",
        "is_encoder_decoder",
        "is_decoder",
        "scale_embedding",
        "tie_word_embeddings",
        "d_model",
        "encoder_attention_heads",
        "decoder_attention_heads",
        "vocab_size",
        "max_position_embeddings",
        "encoder_layers",
        "decoder_layers",
        "encoder_ffn_dim",
        "decoder_ffn_dim",
        "activation_dropout",
        "attention_dropout",
        "dropout",
        "classifier_dropout",
        "init_std",
        "encoder_layerdrop",
        "decoder_layerdrop",
        "num_hidden_layers",
        "torch_dtype",
        "dtype",
        "_name_or_path",
    }
)

_GENERATION_FIELDS = frozenset(
    {
        "_from_model_config",
        "transformers_version",
        "bos_token_id",
        "pad_token_id",
        "eos_token_id",
        "decoder_start_token_id",
        "forced_eos_token_id",
        "do_sample",
        "num_return_sequences",
        "early_stopping",
        "length_penalty",
        "num_beams",
        "max_length",
        "use_cache",
    }
)


@dataclass(frozen=True)
class Config:
    d_model: int
    encoder_layers: int
    decoder_layers: int
    encoder_heads: int
    decoder_heads: int
    encoder_ffn: int
    decoder_ffn: int
    max_position_embeddings: int
    vocab_size: int
    scale_embedding: bool
    tie_word_embeddings: bool
    bos_token_id: int
    pad_token_id: int
    eos_token_id: int
    decoder_start_token_id: int
    forced_eos_token_id: int | None
    capacity: int
    default_new_tokens: int

    @classmethod
    def from_directory(cls, directory: Path, capacity: int | None) -> Config:
        generation_path = directory / "generation_config.json"
        generation = read_object(generation_path) if generation_path.exists() else None
        return cls.parse(read_object(directory / "config.json"), generation, capacity)

    @classmethod
    def parse(
        cls,
        model: dict[str, object],
        generation: dict[str, object] | None,
        capacity: int | None,
    ) -> Config:
        _require(model, "model_type", None, "plbart")
        _require(model, "architectures", None, ["PLBartForConditionalGeneration"])
        _require(model, "activation_function", "gelu", "gelu")
        _require(model, "is_encoder_decoder", True, True)
        _require(model, "is_decoder", False, False)

        unknown = set(model.keys()) - _MODEL_FIELDS - _GENERATION_FIELDS
        if generation is None:
            effective = model
        else:
            effective = generation
            unknown |= set(generation.keys()) - _GENERATION_FIELDS
        if unknown:
            raise ValueError(f"Unsupported PLBART configuration options: {sorted(unknown)}")

        for key in (
            "dropout",
            "attention_dropout",
            "activation_dropout",
            "classifier_dropout",
            "encoder_layerdrop",
            "decoder_layerdrop",
            "init_std",
        ):
            if key in model:
                _finite_number(model, key, 0.0)

        scale_embedding = _boolean(model, "scale_embedding", True)
        tie_word_embeddings = _boolean(model, "tie_word_embeddings", True)

        d_model = _integer(model, "d_model", 768, 4, 4096)
        encoder_heads = _integer(model, "encoder_attention_heads", 12, 1, d_model)
        decoder_heads = _integer(model, "decoder_attention_heads", 12, 1, d_model)
        if d_model % encoder_heads != 0 or d_model % decoder_heads != 0:
            raise ValueError("PLBART d_model must be divisible by both attention head counts")

        encoder_layers = _integer(model, "encoder_layers", 6, 1, 24)
        decoder_layers = _integer(model, "decoder_layers", 6, 1, 24)
        if "num_hidden_layers" in model:
            num_hidden = _integer(model, "num_hidden_layers", encoder_layers, 1, 24)
            if num_hidden != encoder_layers:
                raise ValueError("PLBART num_hidden_layers must match encoder_layers")

        encoder_ffn = _integer(model, "encoder_ffn_dim", 3072, 1, 16384)
        decoder_ffn = _integer(model, "decoder_ffn_dim", 3072, 1, 16384)
        vocab_size = _integer(model, "vocab_size", 50005, 8, 250000)
        max_positions = _integer(model, "max_position_embeddings", 1024, 2, 4096)

        if capacity is None:
            resolved_capacity = max_positions
        elif type(capacity) is not int or not 2 <= capacity <= max_positions:
            raise ValueError(f"PLBART max_sequence_length must be in [2, {max_positions}]")
        else:
            resolved_capacity = capacity

        bos_token_id = _integer(model, "bos_token_id", 0, 0, vocab_size - 1)
        pad_token_id = _integer(model, "pad_token_id", 1, 0, vocab_size - 1)
        eos_token_id = _integer(model, "eos_token_id", 2, 0, vocab_size - 1)
        if len({bos_token_id, pad_token_id, eos_token_id}) != 3:
            raise ValueError("PLBART bos_token_id, pad_token_id, and eos_token_id must be distinct")

        if generation is not None:
            for key, expected in (
                ("bos_token_id", bos_token_id),
                ("pad_token_id", pad_token_id),
                ("eos_token_id", eos_token_id),
            ):
                if key in generation:
                    _require(generation, key, expected, expected)

        decoder_start_raw = _optional_integer(
            effective, "decoder_start_token_id", None, 0, vocab_size - 1
        )
        decoder_start_token_id = (
            bos_token_id if decoder_start_raw is None else decoder_start_raw
        )

        # PLBartConfig defaults forced_eos_token_id to 2 when omitted in config.json;
        # an explicit generation_config.json without forced_eos_token_id defaults to None.
        default_forced_eos = 2 if generation is None else None
        forced_eos_token_id = _optional_integer(
            effective, "forced_eos_token_id", default_forced_eos, 0, vocab_size - 1
        )

        _require(effective, "do_sample", False, False)
        _require(effective, "num_return_sequences", 1, 1)
        _require(effective, "num_beams", 1, 1)
        _require(effective, "early_stopping", False, False)
        _require(effective, "use_cache", True, True)
        if _finite_number(effective, "length_penalty", 1.0) != 1.0:
            raise ValueError("PLBART length_penalty must be 1.0")

        max_length = _integer(effective, "max_length", 20, 2, max_positions + 1)
        default_new_tokens = min(resolved_capacity, max_length, max_positions - 1)

        return cls(
            d_model=d_model,
            encoder_layers=encoder_layers,
            decoder_layers=decoder_layers,
            encoder_heads=encoder_heads,
            decoder_heads=decoder_heads,
            encoder_ffn=encoder_ffn,
            decoder_ffn=decoder_ffn,
            max_position_embeddings=max_positions,
            vocab_size=vocab_size,
            scale_embedding=scale_embedding,
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            decoder_start_token_id=decoder_start_token_id,
            forced_eos_token_id=forced_eos_token_id,
            capacity=resolved_capacity,
            default_new_tokens=default_new_tokens,
        )
