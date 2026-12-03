# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the English-to-German FSMT checkpoint and generation contracts."""

import json
from dataclasses import dataclass
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate FSMT JSON key: {key}")
        result[key] = value
    return result


def read_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def integer(settings, key, default, low, high):
    value = settings.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"FSMT {key} must be an integer in [{low}, {high}]")
    return value


def require(settings, key, default, expected):
    value = settings.get(key, default)
    if type(value) is not type(expected) or value != expected:
        raise ValueError(f"FSMT {key} must be {expected!r}")


@dataclass(frozen=True)
class Config:
    width: int
    encoder_layers: int
    decoder_layers: int
    encoder_heads: int
    decoder_heads: int
    encoder_ffn: int
    decoder_ffn: int
    positions: int
    source_vocab: int
    target_vocab: int
    capacity: int
    default_new_tokens: int
    beams: int

    @classmethod
    def from_directory(cls, directory: Path, capacity: int | None):
        generation = directory / "generation_config.json"
        return cls.parse(
            read_object(directory / "config.json"),
            read_object(generation) if generation.exists() else None,
            capacity,
        )

    @classmethod
    def parse(cls, model: dict, generation: dict | None, capacity: int | None):
        require(model, "model_type", None, "fsmt")
        require(model, "architectures", None, ["FSMTForConditionalGeneration"])
        require(model, "langs", ["en", "de"], ["en", "de"])
        require(model, "activation_function", "relu", "relu")
        require(model, "is_encoder_decoder", True, True)
        require(model, "scale_embedding", True, True)
        require(model, "tie_word_embeddings", False, True)
        model_fields = {
            "model_type", "architectures", "langs", "activation_function", "is_encoder_decoder",
            "scale_embedding", "tie_word_embeddings", "d_model", "encoder_attention_heads",
            "decoder_attention_heads", "src_vocab_size", "tgt_vocab_size", "max_position_embeddings",
            "encoder_layers", "decoder_layers", "encoder_ffn_dim", "decoder_ffn_dim",
            "activation_dropout", "attention_dropout", "dropout", "init_std", "encoder_layerdrop",
            "decoder_layerdrop", "num_hidden_layers", "torch_dtype", "dtype", "_name_or_path",
        }
        generation_fields = {
            "_from_model_config", "transformers_version", "bos_token_id", "pad_token_id",
            "eos_token_id", "decoder_start_token_id", "forced_eos_token_id", "do_sample",
            "num_return_sequences", "early_stopping", "length_penalty", "num_beams", "max_length",
            "use_cache",
        }
        unknown = model.keys() - model_fields - generation_fields
        if generation is None:
            effective = model
        else:
            effective = generation
            unknown |= generation.keys() - generation_fields
        if unknown:
            raise ValueError(f"Unsupported FSMT configuration options: {sorted(unknown)}")
        for key, token in (
            ("decoder_start_token_id", 2),
            ("forced_eos_token_id", 2),
            ("bos_token_id", 0),
            ("pad_token_id", 1),
            ("eos_token_id", 2),
        ):
            require(model, key, token, token)
            require(effective, key, None, token)
        require(effective, "do_sample", False, False)
        require(effective, "num_return_sequences", 1, 1)
        require(effective, "early_stopping", False, False)
        require(effective, "use_cache", True, True)
        penalty = effective.get("length_penalty", 1.0)
        if type(penalty) not in (int, float) or penalty != 1.0:
            raise ValueError("FSMT length_penalty must be 1")

        width = integer(model, "d_model", 1024, 4, 1024)
        encoder_heads = integer(model, "encoder_attention_heads", 16, 1, width)
        decoder_heads = integer(model, "decoder_attention_heads", 16, 1, width)
        if width % 2 or width % encoder_heads or width % decoder_heads:
            raise ValueError("FSMT d_model must be even and divisible by both attention head counts")
        src_vocab = integer(model, "src_vocab_size", 42024, 4, 42024)
        tgt_vocab = integer(model, "tgt_vocab_size", 42024, 4, 42024)
        if src_vocab != tgt_vocab:
            raise ValueError("FSMT tied embeddings require tgt_vocab_size to equal src_vocab_size")
        positions = integer(model, "max_position_embeddings", 1024, 2, 1024)
        if capacity is None:
            capacity = positions
        if type(capacity) is not int or not 2 <= capacity <= positions:
            raise ValueError(f"FSMT max_sequence_length must be in [2, {positions}]")
        beams = integer(effective, "num_beams", 1, 1, min(5, tgt_vocab))
        max_length = integer(effective, "max_length", 20, 2, 1025)
        generation_limit = min(20, positions - 1) if max_length == 20 else max_length - 1
        return cls(
            width,
            integer(model, "encoder_layers", 12, 1, 12),
            integer(model, "decoder_layers", 12, 1, 12),
            encoder_heads,
            decoder_heads,
            integer(model, "encoder_ffn_dim", 4096, 1, 8192),
            integer(model, "decoder_ffn_dim", 4096, 1, 8192),
            positions,
            src_vocab,
            tgt_vocab,
            capacity,
            min(capacity, generation_limit),
            beams,
        )
