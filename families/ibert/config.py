# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and tokenizer JSON validation for I-BERT."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any

MAX_CONFIG_BYTES = 1 * 1024 * 1024
MAX_TOKENIZER_BYTES = 16 * 1024 * 1024
_SUPPORTED_FORCE_DEQUANT = frozenset({"none", "gelu", "softmax", "layernorm", "nonlinear"})


def read_bounded_bytes(path: Path, max_bytes: int, label: str) -> bytes:
    """Read a file while enforcing a strict upper bound before allocating memory."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    size = path.stat().st_size
    if size == 0 or size > max_bytes:
        raise ValueError(f"{label} size must be in (0, {max_bytes}] bytes, got {size}")
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if not data or len(data) > max_bytes:
        raise ValueError(f"{label} size must be in (0, {max_bytes}] bytes")
    return data


@dataclass(frozen=True)
class IBertConfig:
    """Validated subset of IBertConfig used by the builder and runtime."""

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int
    type_vocab_size: int
    layer_norm_eps: float
    pad_token_id: int
    bos_token_id: int
    eos_token_id: int
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def max_usable_sequence_length(self) -> int:
        # Position IDs start at pad_token_id + 1 for non-padding tokens, so k non-pad
        # tokens index up to pad_token_id + k < max_position_embeddings.
        return self.max_position_embeddings - self.pad_token_id - 1


@dataclass(frozen=True)
class TokenizerSummary:
    """Validated ByteLevel BPE metadata extracted from tokenizer.json."""

    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    mask_token_id: int


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token!r}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float is not allowed: {token!r}")
    return value


def parse_json_object(raw: bytes | str, label: str) -> dict[str, Any]:
    """Parse a JSON object while rejecting duplicate keys and non-finite numbers."""
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"{label} is not valid UTF-8") from error
    else:
        text = raw
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
        )
    except json.JSONDecodeError as error:
        raise ValueError(f"{label} is not valid JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise ValueError(f"{label} must be a JSON object")
    return parsed


def _strict_int(obj: dict[str, Any], key: str, default: int, *, minimum: int, maximum: int | None = None) -> int:
    if key not in obj:
        value = default
    else:
        value = obj[key]
    if type(value) is not int:
        raise ValueError(f"I-BERT config {key!r} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"I-BERT config {key!r} must be in {bound}, got {value}")
    return value


def _strict_bool(obj: dict[str, Any], key: str, default: bool) -> bool:
    if key not in obj:
        return default
    value = obj[key]
    if type(value) is not bool:
        raise ValueError(f"I-BERT config {key!r} must be a boolean")
    return value


def _strict_float(obj: dict[str, Any], key: str, default: float) -> float:
    if key not in obj:
        value: int | float = default
    else:
        value = obj[key]
    if type(value) not in (int, float):
        raise ValueError(f"I-BERT config {key!r} must be a finite number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"I-BERT config {key!r} must be finite and positive, got {value!r}")
    try:
        as_f32 = struct.unpack("<f", struct.pack("<f", result))[0]
    except OverflowError as error:
        raise ValueError(f"I-BERT config {key!r} overflows float32: {value!r}") from error
    if not math.isfinite(as_f32) or as_f32 <= 0.0:
        raise ValueError(f"I-BERT config {key!r} underflows to zero in float32: {value!r}")
    return as_f32


def load_config(model_dir: str | Path) -> IBertConfig:
    """Load and strictly validate config.json for an IBertForMaskedLM checkpoint."""
    path = Path(model_dir) / "config.json"
    raw = parse_json_object(
        read_bounded_bytes(path, MAX_CONFIG_BYTES, "I-BERT config.json"),
        "I-BERT config.json",
    )

    if raw.get("model_type") != "ibert":
        raise ValueError(f"Expected model_type 'ibert', got {raw.get('model_type')!r}")
    architectures = raw.get("architectures")
    if (
        not isinstance(architectures, list)
        or not architectures
        or not all(isinstance(item, str) for item in architectures)
        or "IBertForMaskedLM" not in architectures
    ):
        raise ValueError(f"I-BERT config architectures must contain 'IBertForMaskedLM', got {architectures!r}")

    hidden_act = raw.get("hidden_act", "gelu")
    if hidden_act != "gelu":
        raise ValueError(f"I-BERT only supports hidden_act='gelu', got {hidden_act!r}")

    quant_mode = _strict_bool(raw, "quant_mode", False)
    if quant_mode:
        raise ValueError("I-BERT integer-only quant_mode=true checkpoints are not supported")

    force_dequant = raw.get("force_dequant", "none")
    if type(force_dequant) is not str or force_dequant not in _SUPPORTED_FORCE_DEQUANT:
        raise ValueError(f"Unsupported I-BERT force_dequant: {force_dequant!r}")

    position_embedding_type = raw.get("position_embedding_type", "absolute")
    if position_embedding_type != "absolute":
        raise ValueError(f"Unsupported I-BERT position_embedding_type: {position_embedding_type!r}")

    vocab_size = _strict_int(raw, "vocab_size", 30522, minimum=1, maximum=1_000_000)
    hidden_size = _strict_int(raw, "hidden_size", 768, minimum=1, maximum=65_536)
    num_hidden_layers = _strict_int(raw, "num_hidden_layers", 12, minimum=1, maximum=512)
    num_attention_heads = _strict_int(raw, "num_attention_heads", 12, minimum=1, maximum=hidden_size)
    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            f"I-BERT hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        )
    intermediate_size = _strict_int(raw, "intermediate_size", 3072, minimum=1, maximum=262_144)
    max_position_embeddings = _strict_int(raw, "max_position_embeddings", 512, minimum=3, maximum=65_536)
    type_vocab_size = _strict_int(raw, "type_vocab_size", 2, minimum=1, maximum=65_536)
    layer_norm_eps = _strict_float(raw, "layer_norm_eps", 1e-12)
    pad_token_id = _strict_int(raw, "pad_token_id", 1, minimum=0, maximum=vocab_size - 1)
    bos_token_id = _strict_int(raw, "bos_token_id", 0, minimum=0, maximum=vocab_size - 1)
    eos_token_id = _strict_int(raw, "eos_token_id", 2, minimum=0, maximum=vocab_size - 1)
    tie_word_embeddings = _strict_bool(raw, "tie_word_embeddings", True)

    config = IBertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=type_vocab_size,
        layer_norm_eps=layer_norm_eps,
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        tie_word_embeddings=tie_word_embeddings,
    )
    if config.max_usable_sequence_length < 2:
        raise ValueError(
            "I-BERT usable sequence capacity (max_position_embeddings - pad_token_id - 1) "
            f"must be >= 2, got {config.max_usable_sequence_length}"
        )
    return config


def gpt2_byte_symbols() -> tuple[str, ...]:
    """Return the 256 GPT-2 ByteLevel Unicode symbols (adapted from openai/gpt-2; see NOTICE)."""
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    next_cp = 256
    symbols: list[str] = []
    for byte in range(256):
        if byte in direct:
            symbols.append(chr(byte))
        else:
            symbols.append(chr(next_cp))
            next_cp += 1
    return tuple(symbols)


def _validate_added_tokens(
    raw_added: Any, vocab: dict[str, int], base_ids: set[int], vocab_size: int
) -> int:
    if not isinstance(raw_added, list):
        raise ValueError("I-BERT tokenizer.json 'added_tokens' must be a list")
    seen_contents: set[str] = set()
    seen_ids: set[int] = set()
    mask_token_id: int | None = None
    for entry in raw_added:
        if not isinstance(entry, dict):
            raise ValueError("I-BERT tokenizer.json added_tokens entry must be an object")
        token_id = entry.get("id")
        content = entry.get("content")
        if type(token_id) is not int or not (0 <= token_id < vocab_size):
            raise ValueError(f"I-BERT tokenizer.json added token has invalid id: {token_id!r}")
        if type(content) is not str or not content:
            raise ValueError("I-BERT tokenizer.json added token must have non-empty string content")
        if content in seen_contents:
            raise ValueError(f"I-BERT tokenizer.json repeats added token content: {content!r}")
        if token_id in seen_ids:
            raise ValueError(f"I-BERT tokenizer.json repeats added token id: {token_id}")
        seen_contents.add(content)
        seen_ids.add(token_id)
        for flag in ("single_word", "lstrip", "rstrip", "normalized", "special"):
            if flag in entry and type(entry[flag]) is not bool:
                raise ValueError(
                    f"I-BERT tokenizer.json added token {content!r} flag {flag!r} must be bool"
                )
        if content in vocab:
            if vocab[content] != token_id:
                raise ValueError(
                    f"I-BERT tokenizer.json added token {content!r} id conflicts with vocab"
                )
        elif token_id in base_ids:
            raise ValueError(
                f"I-BERT tokenizer.json added token {content!r} id {token_id} collides with base vocab"
            )
        if content == "<mask>":
            mask_token_id = token_id
    if mask_token_id is None:
        raise ValueError("I-BERT tokenizer.json must declare a '<mask>' added token")
    return mask_token_id


def _validate_merges(raw_merges: Any, vocab: dict[str, int]) -> None:
    if not isinstance(raw_merges, list):
        raise ValueError("I-BERT tokenizer.json 'model.merges' must be a list")
    seen_pairs: set[tuple[str, str]] = set()
    kind: type | None = None
    for index, rule in enumerate(raw_merges):
        if isinstance(rule, str):
            if index == 0 and rule.startswith("#version"):
                continue
            if kind is list:
                raise ValueError("I-BERT tokenizer.json mixes string and pair merges")
            kind = str
            parts = rule.split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"Invalid I-BERT BPE merge rule: {rule!r}")
            left, right = parts[0], parts[1]
        elif isinstance(rule, list):
            if kind is str:
                raise ValueError("I-BERT tokenizer.json mixes string and pair merges")
            kind = list
            if len(rule) != 2 or type(rule[0]) is not str or type(rule[1]) is not str or not rule[0] or not rule[1]:
                raise ValueError(f"Invalid I-BERT BPE pair merge rule: {rule!r}")
            left, right = rule[0], rule[1]
        else:
            raise ValueError(f"Unsupported I-BERT BPE merge entry type at index {index}")
        if left not in vocab or right not in vocab or (left + right) not in vocab:
            raise ValueError(f"I-BERT BPE merge references unknown token: {left!r}, {right!r}")
        pair = (left, right)
        if pair in seen_pairs:
            raise ValueError(f"I-BERT tokenizer.json repeats BPE merge: {pair!r}")
        seen_pairs.add(pair)


def validate_tokenizer_json(raw: bytes, config: IBertConfig) -> TokenizerSummary:
    """Validate tokenizer.json against the exact C++ ByteLevel BPE runtime contract."""
    if not raw or len(raw) > MAX_TOKENIZER_BYTES:
        raise ValueError(f"I-BERT tokenizer.json size must be in (0, {MAX_TOKENIZER_BYTES}] bytes")
    data = parse_json_object(raw, "I-BERT tokenizer.json")

    if data.get("version") != "1.0":
        raise ValueError(f"I-BERT tokenizer.json version must be '1.0', got {data.get('version')!r}")
    if data.get("normalizer") is not None:
        raise ValueError(f"I-BERT tokenizer.json normalizer must be null, got {data.get('normalizer')!r}")

    pre = data.get("pre_tokenizer")
    if not isinstance(pre, dict) or pre.get("type") != "ByteLevel":
        raise ValueError("I-BERT tokenizer.json pre_tokenizer must have type 'ByteLevel'")
    for flag in ("add_prefix_space", "trim_offsets", "use_regex"):
        if flag in pre and type(pre[flag]) is not bool:
            raise ValueError(f"I-BERT tokenizer.json pre_tokenizer.{flag} must be a boolean")

    post = data.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "RobertaProcessing":
        raise ValueError("I-BERT tokenizer.json post_processor must have type 'RobertaProcessing'")
    cls_entry = post.get("cls")
    sep_entry = post.get("sep")
    if (
        not isinstance(cls_entry, list)
        or len(cls_entry) != 2
        or type(cls_entry[0]) is not str
        or type(cls_entry[1]) is not int
        or not isinstance(sep_entry, list)
        or len(sep_entry) != 2
        or type(sep_entry[0]) is not str
        or type(sep_entry[1]) is not int
    ):
        raise ValueError("I-BERT tokenizer.json RobertaProcessing cls/sep must be [token, int_id]")
    bos_id = cls_entry[1]
    eos_id = sep_entry[1]
    if bos_id != config.bos_token_id or eos_id != config.eos_token_id:
        raise ValueError(
            f"I-BERT tokenizer.json cls/sep IDs ({bos_id}, {eos_id}) do not match "
            f"config bos/eos ({config.bos_token_id}, {config.eos_token_id})"
        )

    model = data.get("model")
    if not isinstance(model, dict):
        raise ValueError("I-BERT tokenizer.json 'model' must be an object")
    if "type" in model and model["type"] != "BPE":
        raise ValueError(f"I-BERT tokenizer.json model.type must be 'BPE' when present, got {model['type']!r}")
    if model.get("dropout") is not None:
        raise ValueError("I-BERT tokenizer.json model.dropout must be null")
    for empty_field in ("continuing_subword_prefix", "end_of_word_suffix"):
        if empty_field in model and model[empty_field] is not None:
            val = model[empty_field]
            if type(val) is not str or val != "":
                raise ValueError(f"I-BERT tokenizer.json {empty_field} must be empty string or null")
    for false_field in ("fuse_unk", "byte_fallback", "ignore_merges"):
        if false_field in model and model[false_field] is not None:
            if model[false_field] is not False:
                raise ValueError(f"I-BERT tokenizer.json {false_field} must be boolean false or null")

    raw_vocab = model.get("vocab")
    if not isinstance(raw_vocab, dict) or not (1 <= len(raw_vocab) <= config.vocab_size):
        raise ValueError(
            f"I-BERT tokenizer.json base vocab size must be in [1, {config.vocab_size}]"
        )
    base_size = len(raw_vocab)
    seen_ids: set[int] = set()
    vocab: dict[str, int] = {}
    for token, token_id in raw_vocab.items():
        if not isinstance(token, str) or not token:
            raise ValueError("I-BERT tokenizer.json vocab keys must be non-empty strings")
        if type(token_id) is not int or not (0 <= token_id < base_size):
            raise ValueError(
                f"I-BERT tokenizer.json base vocab id out of contiguous range [0, {base_size}) "
                f"for {token!r}: {token_id!r}"
            )
        if token_id in seen_ids:
            raise ValueError(f"I-BERT tokenizer.json repeats vocab id {token_id}")
        seen_ids.add(token_id)
        vocab[token] = token_id

    for symbol in gpt2_byte_symbols():
        if symbol not in vocab:
            raise ValueError(f"I-BERT tokenizer.json vocab is missing GPT-2 byte token {symbol!r}")

    _validate_merges(model.get("merges"), vocab)
    raw_added = data.get("added_tokens", [])
    mask_token_id = _validate_added_tokens(raw_added, vocab, seen_ids, config.vocab_size)
    combined_tokens = dict(vocab)
    combined_ids = set(seen_ids)
    for entry in raw_added:
        combined_tokens[entry["content"]] = entry["id"]
        combined_ids.add(entry["id"])
    if len(combined_ids) != config.vocab_size:
        raise ValueError(
            "I-BERT tokenizer.json base vocab plus added_tokens must cover contiguous IDs "
            f"0..{config.vocab_size - 1} without gaps"
        )
    if combined_tokens.get(cls_entry[0]) != bos_id or combined_tokens.get(sep_entry[0]) != eos_id:
        raise ValueError("I-BERT tokenizer.json cls/sep tokens do not match vocab/added_tokens entries")
    return TokenizerSummary(
        vocab_size=config.vocab_size,
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        mask_token_id=mask_token_id,
    )
