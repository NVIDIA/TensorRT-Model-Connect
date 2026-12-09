# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the BlenderBot Small encoder and decoder."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


def read_object(path: Path) -> dict:
    def unique_object(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path.name}")
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return value


def _integer(data: dict, name: str, low: int, high: int, default=None) -> int:
    value = data.get(name, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"BlenderBot Small {name} must be an integer in [{low}, {high}]")
    return value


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
    bos_token_id: int
    pad_token_id: int
    eos_token_id: int
    unk_token_id: int
    decoder_start_token_id: int
    forced_eos_token_id: int | None
    capacity: int
    default_new_tokens: int
    min_length: int
    no_repeat_ngram_size: int

    @classmethod
    def from_directory(cls, directory: Path, capacity: int | None) -> Config:
        model = read_object(directory / "config.json")
        generation_path = directory / "generation_config.json"
        generation = read_object(generation_path) if generation_path.is_file() else None
        return cls.parse(model, generation, capacity)

    @classmethod
    def parse(cls, model: dict, generation: dict | None, capacity: int | None) -> Config:
        if model.get("model_type") != "blenderbot-small" or model.get("architectures") != [
            "BlenderbotSmallForConditionalGeneration"
        ]:
            raise ValueError("Expected BlenderBot Small conditional generation metadata")

        topology = {
            "activation_function": "gelu",
            "is_encoder_decoder": True,
            "normalize_before": False,
            "normalize_embedding": True,
            "do_blenderbot_90_layernorm": True,
            "add_final_layer_norm": False,
            "static_position_embeddings": False,
            "extra_pos_embeddings": 0,
        }
        for name, expected in topology.items():
            actual = model.get(name, expected)
            if type(actual) is not type(expected) or actual != expected:
                raise ValueError(f"BlenderBot Small requires {name}={expected!r}")

        d_model = _integer(model, "d_model", 4, 4096)
        encoder_heads = _integer(model, "encoder_attention_heads", 1, d_model)
        decoder_heads = _integer(model, "decoder_attention_heads", 1, d_model)
        if d_model % encoder_heads or d_model % decoder_heads:
            raise ValueError("BlenderBot Small width must divide evenly into attention heads")
        max_positions = _integer(model, "max_position_embeddings", 2, 4096)
        capacity = _integer(
            {"capacity": max_positions if capacity is None else capacity},
            "capacity",
            2,
            max_positions,
        )
        vocab = _integer(model, "vocab_size", 4, 250000)
        bos, pad, eos, unk = (
            _integer(model, name, 0, vocab - 1, default)
            for name, default in (
                ("bos_token_id", 1),
                ("pad_token_id", 0),
                ("eos_token_id", 2),
                ("unk_token_id", 3),
            )
        )
        if len({bos, pad, eos, unk}) != 4:
            raise ValueError("BlenderBot Small special token IDs must be distinct")
        policy = model if generation is None else generation
        for name, expected in (("bos_token_id", bos), ("eos_token_id", eos), ("pad_token_id", pad)):
            if name in policy and _integer(policy, name, 0, vocab - 1) != expected:
                raise ValueError(f"BlenderBot Small generation config conflicts on {name}")

        scale = model.get("scale_embedding", False)
        tied = model.get("tie_word_embeddings", True)
        if type(scale) is not bool or tied is not True:
            raise ValueError("BlenderBot Small requires boolean embedding scale and tied weights")
        if generation is not None and "eos_token_id" not in generation:
            raise ValueError("BlenderBot Small generation config must define eos_token_id")
        if generation is not None and not (
            "decoder_start_token_id" in policy or "bos_token_id" in policy
        ):
            raise ValueError("BlenderBot Small generation config must define a decoder start token")
        neutral_options = {
            "do_sample": False,
            "num_return_sequences": 1,
            "repetition_penalty": 1.0,
            "encoder_repetition_penalty": 1.0,
            "encoder_no_repeat_ngram_size": 0,
            "forced_bos_token_id": None,
            "bad_words_ids": None,
            "suppress_tokens": None,
            "begin_suppress_tokens": None,
            "exponential_decay_length_penalty": None,
            "sequence_bias": None,
            "max_new_tokens": None,
            "min_new_tokens": None,
            "stop_strings": None,
            "max_time": None,
            "forced_decoder_ids": None,
            "force_bos_token_to_be_generated": False,
            "watermarking_config": None,
            "num_beam_groups": 1,
            "diversity_penalty": 0.0,
            "renormalize_logits": False,
            "remove_invalid_values": False,
            "token_healing": False,
            "guidance_scale": None,
            "constraints": None,
            "force_words_ids": None,
            "penalty_alpha": None,
            "dola_layers": None,
            "is_assistant": False,
            "prompt_lookup_num_tokens": None,
            "assistant_early_exit": None,
        }
        if generation is not None:
            supported = {
                "bos_token_id",
                "decoder_start_token_id",
                "eos_token_id",
                "forced_eos_token_id",
                "max_length",
                "min_length",
                "no_repeat_ngram_size",
                "pad_token_id",
                "_commit_hash",
                "_from_model_config",
                "transformers_version",
                # The family explicitly selects greedy decoding, independent of the
                # checkpoint's beam-search defaults.
                "num_beams",
                "length_penalty",
            }
            unknown = generation.keys() - supported - neutral_options.keys()
            if unknown:
                names = ", ".join(sorted(unknown))
                raise ValueError(f"Unsupported BlenderBot Small generation option(s): {names}")
        beams = policy.get("num_beams", 1)
        if type(beams) is not int or beams < 1:
            raise ValueError("BlenderBot Small num_beams must be a positive integer")
        penalty = policy.get("length_penalty", 1.0)
        if type(penalty) not in (int, float) or (
            type(penalty) is float and not math.isfinite(penalty)
        ):
            raise ValueError("BlenderBot Small length_penalty must be a finite number")
        for name, default in neutral_options.items():
            if name not in policy:
                continue
            value = policy[name]
            # An integer is also a JSON number; a boolean is a distinct type.
            allowed_types = (int, float) if type(default) is float else (type(default),)
            if type(value) not in allowed_types or value != default:
                raise ValueError(f"Unsupported BlenderBot Small generation option {name}")
        decoder_start = _integer(policy, "decoder_start_token_id", 0, vocab - 1, bos)
        forced_eos = policy.get("forced_eos_token_id")
        if forced_eos is not None:
            forced_eos = _integer(policy, "forced_eos_token_id", 0, vocab - 1)
        max_length = _integer(policy, "max_length", 2, 4097, 20)
        return cls(
            d_model=d_model,
            encoder_layers=_integer(model, "encoder_layers", 1, 32),
            decoder_layers=_integer(model, "decoder_layers", 1, 32),
            encoder_heads=encoder_heads,
            decoder_heads=decoder_heads,
            encoder_ffn=_integer(model, "encoder_ffn_dim", 1, 16384),
            decoder_ffn=_integer(model, "decoder_ffn_dim", 1, 16384),
            max_position_embeddings=max_positions,
            vocab_size=vocab,
            scale_embedding=scale,
            bos_token_id=bos,
            pad_token_id=pad,
            eos_token_id=eos,
            unk_token_id=unk,
            decoder_start_token_id=decoder_start,
            forced_eos_token_id=forced_eos,
            capacity=capacity,
            default_new_tokens=min(capacity, max_length - 1),
            min_length=_integer(policy, "min_length", 0, max_positions + 1, 0),
            no_repeat_ngram_size=_integer(policy, "no_repeat_ngram_size", 0, max_positions + 1, 0),
        )
