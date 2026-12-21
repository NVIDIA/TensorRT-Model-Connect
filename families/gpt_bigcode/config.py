# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the GPTBigCode checkpoint fields used by the native graph."""

from __future__ import annotations

from collections.abc import Callable

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCHITECTURE = "GPTBigCodeForCausalLM"
MODEL_TYPE = "gpt_bigcode"
_INT32_MAX = (1 << 31) - 1
# The smallest normal float32. A smaller value becomes zero or a subnormal (which the GPU may
# flush to zero) in the engine; a larger one than float32 can hold becomes infinity.
_FLOAT32_TINY = float(np.finfo(np.float32).tiny)
_FLOAT32_MAX = float(np.finfo(np.float32).max)


# The Task takes an explicit prefix and request-level decoding controls. BOS
# and padding have no effect on that single, unpadded sequence.
_GENERATION_METADATA = {
    "_from_model_config",
    "transformers_version",
    "bos_token_id",
    "pad_token_id",
    "eos_token_id",
}
_NEUTRAL_GENERATION = {
    "do_sample": False,
    "num_beams": 1,
    "num_beam_groups": 1,
    "num_return_sequences": 1,
    "early_stopping": False,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 50,
    "min_p": None,
    "top_h": None,
    "typical_p": 1.0,
    "epsilon_cutoff": 0.0,
    "eta_cutoff": 0.0,
    "max_length": 20,
    "max_new_tokens": None,
    "min_length": 0,
    "min_new_tokens": None,
    "max_time": None,
    "stop_strings": None,
    "repetition_penalty": 1.0,
    "encoder_repetition_penalty": 1.0,
    "length_penalty": 1.0,
    "diversity_penalty": 0.0,
    "no_repeat_ngram_size": 0,
    "encoder_no_repeat_ngram_size": 0,
    "bad_words_ids": None,
    "suppress_tokens": None,
    "begin_suppress_tokens": None,
    "forced_bos_token_id": None,
    "forced_eos_token_id": None,
    "forced_decoder_ids": None,
    "exponential_decay_length_penalty": None,
    "sequence_bias": None,
    "renormalize_logits": False,
    "remove_invalid_values": False,
    "token_healing": False,
    "penalty_alpha": None,
    "dola_layers": None,
    "constraints": None,
    "force_words_ids": None,
    "guidance_scale": None,
    "watermarking_config": None,
}


@dataclass(frozen=True)
class GPTBigCodeConfig:
    vocab_size: int
    n_positions: int
    n_embd: int
    n_layer: int
    inner_size: int
    n_head: int
    layer_norm_epsilon: float
    # Generation stops at any of these IDs.
    eos_token_ids: tuple[int, ...]

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


def _integer(raw: dict, name: str) -> int:
    if name not in raw:
        raise ValueError(f"GPTBigCode config.json must declare {name!r}")
    value = raw[name]
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= _INT32_MAX:
        raise ValueError(
            f"GPTBigCode config field {name!r} must be an integer in [1, {_INT32_MAX}]"
        )
    return value


def _positive_float32(raw: dict, name: str) -> float:
    """A positive number that stays a normal, finite float32: the engine stores it as one."""
    if name not in raw:
        raise ValueError(f"GPTBigCode config.json must declare {name!r}")
    value = raw[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"GPTBigCode config field {name!r} must be a number")
    if not _FLOAT32_TINY <= value <= _FLOAT32_MAX:
        raise ValueError(
            f"GPTBigCode config field {name!r} must be a positive, normal float32 value"
        )
    stored = np.float32(value)
    if not np.isfinite(stored) or stored < _FLOAT32_TINY:
        raise ValueError(
            f"GPTBigCode config field {name!r} must be a positive, normal float32 value"
        )
    return float(stored)


def _check_generation_options(options: dict) -> None:
    for key, value in options.items():
        if key in _GENERATION_METADATA:
            continue
        if key not in _NEUTRAL_GENERATION:
            raise ValueError(f"GPTBigCode does not support generation option {key!r}")
        neutral = _NEUTRAL_GENERATION[key]
        allowed_types = (int, float) if type(neutral) is float else (type(neutral),)
        if type(value) not in allowed_types or value != neutral:
            raise ValueError(f"GPTBigCode requires generation option {key!r} to retain its default")


def _eos_token_ids(raw: dict, generation: dict | None, vocab_size: int) -> tuple[int, ...]:
    # transformers generates with generation_config.json when the checkpoint has one (a key
    # missing there means no EOS) and reads config.json only when that file is missing.
    source = raw if generation is None else generation
    value = source.get("eos_token_id")
    if value is None:
        return ()
    values = value if isinstance(value, list) else [value]
    if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
        raise ValueError("GPTBigCode eos_token_id must be an integer or a list of integers")
    if any(not 0 <= item < vocab_size for item in values):
        raise ValueError(f"GPTBigCode eos_token_id must be inside the vocabulary [0, {vocab_size})")
    if len(values) != len(set(values)):
        raise ValueError("GPTBigCode eos_token_id contains duplicate IDs")
    return tuple(values)


def parse_config(raw: dict, generation: dict | None) -> GPTBigCodeConfig:
    """Validate ``config.json`` and ``generation_config.json`` (``None`` when the checkpoint has
    none) for the native graph."""
    if raw.get("model_type") != MODEL_TYPE:
        raise ValueError(
            f"GPTBigCode requires model_type={MODEL_TYPE!r}, got {raw.get('model_type')!r}"
        )
    if raw.get("architectures") != [ARCHITECTURE]:
        raise ValueError(f"GPTBigCode requires architectures=[{ARCHITECTURE!r}]")
    if raw.get("activation_function") != "gelu_pytorch_tanh":
        raise ValueError("GPTBigCode requires activation_function='gelu_pytorch_tanh'")
    for name, expected, default in (
        ("multi_query", True, True),
        ("add_cross_attention", False, False),
        ("tie_word_embeddings", True, True),
        ("scale_attn_weights", True, True),
    ):
        if raw.get(name, default) is not expected:
            raise ValueError(f"GPTBigCode requires {name}={expected}")
    # Transformers rejects generation overrides left in the model config,
    # independently of whether a dedicated generation file was loaded.
    _check_generation_options({key: raw[key] for key in _NEUTRAL_GENERATION if key in raw})
    if generation is not None:
        _check_generation_options(generation)
    embd = _integer(raw, "n_embd")
    heads = _integer(raw, "n_head")
    if embd % heads:
        raise ValueError("GPTBigCode n_embd must be divisible by n_head")
    if embd + 2 * (embd // heads) > _INT32_MAX:
        raise ValueError("GPTBigCode n_embd is too large for the fused MQA projection")
    vocab = _integer(raw, "vocab_size")
    return GPTBigCodeConfig(
        vocab_size=vocab,
        n_positions=_integer(raw, "n_positions"),
        n_embd=embd,
        n_layer=_integer(raw, "n_layer"),
        inner_size=_integer(raw, "n_inner"),
        n_head=heads,
        layer_norm_epsilon=_positive_float32(raw, "layer_norm_epsilon"),
        eos_token_ids=_eos_token_ids(raw, generation, vocab),
    )


def parse_json_object(
    data: bytes | str, name: str, *, parse_int: Callable[[str], int | float] = int
) -> dict:
    """One standard JSON object of valid Unicode text: a repeated key, which the parser would
    silently collapse, NaN or Infinity, which are not JSON, a number past the double range and a
    lone surrogate are refused."""

    def unique(pairs: list[tuple[str, object]]) -> dict:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"GPTBigCode {name} repeats the key {key!r}")
            result[key] = value
        return result

    def standard(constant: str) -> float:
        # NaN and Infinity are not JSON; the runtime's parser refuses them.
        raise ValueError(f"GPTBigCode {name} holds the non-standard constant {constant}")

    if isinstance(data, bytes):
        # The bundle keeps the file's bytes, and the runtime parses them as UTF-8.
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"GPTBigCode {name} is not UTF-8 text") from error
    value = json.loads(data, object_pairs_hook=unique, parse_constant=standard, parse_int=parse_int)
    if not isinstance(value, dict):
        raise ValueError(f"GPTBigCode {name} must contain one JSON object")
    pending: list[object] = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and any(0xD800 <= ord(char) <= 0xDFFF for char in item):
            # An escaped lone surrogate is not text; the runtime's parser refuses it.
            raise ValueError(f"GPTBigCode {name} holds a string that is not valid Unicode")
        elif isinstance(item, float) and not math.isfinite(item):
            # A literal past the double range (1e400) parses as infinity here; the runtime's
            # parser refuses it.
            raise ValueError(f"GPTBigCode {name} holds a number outside the double range")
    return value


def _read_object(path: Path) -> dict:
    return parse_json_object(path.read_bytes(), path.name)


def load_config(model_dir: Path) -> GPTBigCodeConfig:
    generation_path = model_dir / "generation_config.json"
    generation = _read_object(generation_path) if generation_path.exists() else None
    return parse_config(_read_object(model_dir / "config.json"), generation)
