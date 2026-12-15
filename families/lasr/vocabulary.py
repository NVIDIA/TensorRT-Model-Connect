# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# _resolve_special_state() adapts special-token merge precedence from Hugging Face Transformers
# v5.2.0 src/transformers/tokenization_utils_base.py:
# Copyright 2020 The HuggingFace Inc. team.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
# Modifications: read-only validation of CTC special-token compatibility without mutating tokenizers.

"""CTC vocabulary and Metaspace decoding for LASR (Unigram tokenizer.json).

Matches ``LasrTokenizer.decode(frame_ids, skip_special_tokens=True)``: consecutive duplicate
frame IDs collapse to one, ``blank_id`` (``pad_token_id``) is dropped, special tokens are
skipped, ``▁`` is replaced by ``' '``, pieces are joined, and one leading space is stripped.
"""

from __future__ import annotations

import json
import math
import operator
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from .config import read_json

SKIP, TEXT = 0, 1
SPACE_MARK = "\u2581"
DECODER = {
    "type": "Metaspace",
    "replacement": SPACE_MARK,
    "prepend_scheme": "always",
    "split": True,
}
_NAMED_SPECIAL = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
_ADDED_TOKEN_FIELDS = ("content", "single_word", "lstrip", "rstrip", "normalized", "special")


@dataclass(frozen=True)
class Vocabulary:
    entries: tuple[tuple[int, str], ...]
    blank_id: int

    def to_json(self) -> dict:
        return {"blank_id": self.blank_id, "entries": [list(entry) for entry in self.entries]}


def _read_tokenizer_settings(model_dir: Path) -> tuple[dict, dict | None, dict]:
    """Read tokenizer_config.json and active special_tokens_map.json sidecar (ignored with added_tokens_decoder)."""
    model_dir = Path(model_dir)
    config_path = model_dir / "tokenizer_config.json"
    config = read_json(config_path) if config_path.is_file() else {}
    legacy_path = model_dir / "special_tokens_map.json"
    legacy = read_json(legacy_path) if "added_tokens_decoder" not in config and legacy_path.is_file() else None
    effective = {**config, **legacy} if legacy is not None else config
    return config, legacy, effective


def _check_fast_tokenizer_files(section: dict, where: str) -> None:
    if "fast_tokenizer_files" not in section:
        return
    value = section["fast_tokenizer_files"]
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"lasr {where}.fast_tokenizer_files must be a list of strings, not {value!r}")
    if value:
        raise NotImplementedError(
            f"lasr reads tokenizer.json; {where}.fast_tokenizer_files would select another file")


def _tokenizer(model_dir: Path) -> dict:
    config, _, _ = _read_tokenizer_settings(model_dir)
    _check_fast_tokenizer_files(config, "tokenizer_config.json")
    tokenizer = read_json(Path(model_dir) / "tokenizer.json")
    if tokenizer.get("version") != "1.0":
        raise NotImplementedError(f"lasr requires tokenizer.json version '1.0', not {tokenizer.get('version')!r}")
    model = tokenizer.get("model")
    if not isinstance(model, dict) or model.get("type") != "Unigram" or not isinstance(model.get("vocab"), list):
        raise NotImplementedError("lasr decodes a Unigram tokenizer.json with a vocab list")
    if model.get("byte_fallback"):
        raise NotImplementedError("lasr does not enable Unigram byte_fallback")
    if tokenizer.get("decoder") != DECODER:
        raise NotImplementedError(
            f"lasr decodes only the Metaspace decoder {DECODER!r}, not {tokenizer.get('decoder')!r}")
    return tokenizer


def _added_tokens(tokenizer: dict) -> list[tuple[int, str, bool]]:
    raw = tokenizer.get("added_tokens", [])
    if not isinstance(raw, list):
        raise ValueError("lasr tokenizer.json added_tokens must be a list")
    result: list[tuple[int, str, bool]] = []
    contents: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(f"lasr tokenizer.json added token {item!r} is not an object")
        token_id, content, special = item.get("id"), item.get("content"), item.get("special")
        if not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0:
            raise ValueError(f"lasr added token {content!r} has invalid id {token_id!r}")
        if not isinstance(content, str) or not content or not isinstance(special, bool):
            raise ValueError(f"lasr added token {token_id} needs non-empty content and a boolean special flag")
        if content in contents:
            raise ValueError(f"lasr tokenizer.json repeats the added token {content!r}")
        contents.add(content)
        result.append((token_id, content, special))
    return result


def _token_table(tokenizer: dict) -> tuple[dict[int, str], dict[str, int], set[str]]:
    """Build id -> piece, piece -> id and special token strings from Unigram vocab + added_tokens."""
    vocab = tokenizer["model"]["vocab"]
    by_id: dict[int, str] = {}
    pieces: dict[str, int] = {}
    for index, pair in enumerate(vocab):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"lasr tokenizer.json vocab[{index}] must be [piece, score], not {pair!r}")
        piece, score = pair
        if not isinstance(piece, str):
            raise ValueError(f"lasr tokenizer.json vocab[{index}] piece must be a string, not {piece!r}")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
            raise ValueError(f"lasr tokenizer.json vocab[{index}] score must be a finite number, not {score!r}")
        if piece in pieces:
            raise ValueError(f"lasr tokenizer.json repeats the piece {piece!r}")
        by_id[index] = piece
        pieces[piece] = index
    size = len(vocab)
    top: int | None = None
    special: set[str] = set()
    for stored, content, is_special in _added_tokens(tokenizer):
        if content in pieces:
            resolved = pieces[content]
        else:
            resolved = size if top is None or (top < size and size > 0) else top + 1
            if resolved in by_id:
                raise ValueError(
                    f"lasr added token {content!r} would collide with id {resolved} ({by_id[resolved]!r})")
        if resolved != stored:
            raise ValueError(
                f"lasr tokenizer.json stores added token {content!r} with id {stored}, expected {resolved}")
        top = resolved if top is None else max(top, resolved)
        by_id[resolved] = content
        pieces[content] = resolved
        if is_special:
            special.add(content)
    return by_id, pieces, special


def read_pieces(model_dir: Path) -> dict[str, int]:
    """Token string -> id from tokenizer.json."""
    return _token_table(_tokenizer(model_dir))[1]


def _library(model_dir: Path):
    """Load tokenizer.json via the tokenizers library; refuse anything the reference refuses."""
    from tokenizers import Tokenizer

    try:
        return Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"lasr tokenizer.json failed to load in tokenizers: {error}") from error


def _is_token(value) -> bool:
    return isinstance(value, str) or (isinstance(value, dict) and value.get("__type") == "AddedToken")


def _content(value, where: str) -> str:
    if isinstance(value, dict) and value.get("__type") == "AddedToken":
        for flag in ("single_word", "lstrip", "rstrip", "normalized", "special"):
            if flag in value and not isinstance(value[flag], bool):
                raise ValueError(f"lasr {where}.{flag} must be a boolean, not {value[flag]!r}")
        value = value.get("content")
    if not isinstance(value, str) or not value:
        raise ValueError(f"lasr {where} is not a valid token: {value!r}")
    return str(value)


def _deserialize_shadowed(value: object, where: str) -> object:
    """Recursively validate tagged AddedToken objects inside a shadowed entry, matching Transformers 5.2.0."""
    if isinstance(value, dict):
        if value.get("__type") == "AddedToken":
            return _content(value, where)
        return {k: _deserialize_shadowed(v, where) for k, v in value.items()}
    if isinstance(value, list):
        return [_deserialize_shadowed(v, where) for v in value]
    return value


def _extra_id_index(token: str) -> int | None:
    if not token.startswith("<extra_id_") or not token.endswith(">"):
        return None
    digits = token[len("<extra_id_") : -1]
    if not digits or not digits.isascii() or not digits.isdigit() or (digits != "0" and digits.startswith("0")):
        return None
    return int(digits)


_LEGACY_BOOL_FLAGS = ("single_word", "lstrip", "rstrip", "normalized")


def _normalize_legacy_token(value, where: str):
    """Normalize a special_tokens_map.json token object (which omits __type) as Transformers 5.2.0 does."""
    if not isinstance(value, dict):
        return value
    if "special" in value:
        # Transformers calls AddedToken(**value, special=True) and rejects a duplicate special key.
        raise ValueError(f"lasr {where} sets special itself (Transformers refuses it): {value!r}")
    content = value.get("content")
    if not isinstance(content, str) or not content:
        raise ValueError(f"lasr {where} is not a valid legacy token object: {value!r}")
    for flag in _LEGACY_BOOL_FLAGS:
        if flag in value and not isinstance(value[flag], bool):
            raise ValueError(f"lasr {where}.{flag} must be a boolean, not {value[flag]!r}")
    return {"__type": "AddedToken", "content": content, "special": True}


def _is_effective_special(value: object) -> bool:
    """Whether a token spec marks its token special in Transformers (plain strings or AddedToken(special=True))."""
    return not isinstance(value, dict) or value.get("special", False) is True


_MAX_EXTRA_IDS = 100_000


def _resolve_special_state(config: dict, legacy: dict | None,
                           ctc_tokens: set[str]) -> tuple[set[str], set[str], str | None, set[str]]:
    """Resolve special tokens and effective pad_token content with Transformers 5.2.0 LasrTokenizer precedence."""
    kwargs = dict(config)
    if "additional_special_tokens" in kwargs:
        alias_extra = kwargs.pop("additional_special_tokens")
        kwargs.setdefault("extra_special_tokens", alias_extra)
    specific = {
        key: kwargs.pop(key) for key in list(kwargs)
        if key not in _NAMED_SPECIAL and key.endswith("_token") and isinstance(kwargs[key], str)
    }
    if isinstance(kwargs.get("extra_special_tokens"), dict):
        specific.update(kwargs.pop("extra_special_tokens"))
    if specific:
        kwargs["model_specific_special_tokens"] = specific
    legacy_named_keys: set[str] = set()
    legacy_extra_contents: set[str] = set()
    if legacy is not None:
        for key, value in legacy.items():
            if key == "extra_special_tokens" and isinstance(value, list):
                existing_raw = kwargs.get("extra_special_tokens")
                if existing_raw is not None and not isinstance(existing_raw, list):
                    raise ValueError(f"lasr extra_special_tokens must be a list or object, not {existing_raw!r}")
                existing = list(existing_raw) if existing_raw is not None else []
                normalized = [_normalize_legacy_token(item, f"special_tokens_map.{key}") for item in value]
                for item in normalized:
                    if isinstance(item, str):
                        legacy_extra_contents.add(item)
                    elif isinstance(item, dict) and isinstance(item.get("content"), str):
                        legacy_extra_contents.add(item["content"])
                seen_extra: set[str] = set()
                merged_extra: list[object] = []
                for item in existing + normalized:
                    marker = json.dumps(item, sort_keys=True)
                    if marker not in seen_extra:
                        seen_extra.add(marker)
                        merged_extra.append(item)
                kwargs["extra_special_tokens"] = merged_extra
            elif key == "additional_special_tokens" and isinstance(value, list):
                # Legacy additional_special_tokens passes through un-normalized to LasrTokenizer.__init__;
                # untagged dicts are not converted to AddedToken and fail validation below.
                kwargs["additional_special_tokens"] = list(value)
            elif key == "extra_special_tokens" and isinstance(value, dict):
                kwargs.pop("extra_special_tokens", None)
                raw_existing_specific = kwargs.get("model_specific_special_tokens")
                if raw_existing_specific is not None and not isinstance(raw_existing_specific, dict):
                    raise ValueError(
                        f"lasr model_specific_special_tokens must be an object, not {raw_existing_specific!r}")
                existing_specific = dict(raw_existing_specific or {})
                for k, v in value.items():
                    existing_specific[k] = v
                kwargs["model_specific_special_tokens"] = existing_specific
            elif key == "additional_special_tokens" and isinstance(value, dict):
                raise ValueError(
                    f"lasr special_tokens_map.json additional_special_tokens must be a list, not {value!r}")
            elif value is not None:
                kwargs[key] = _normalize_legacy_token(value, f"special_tokens_map.{key}")
                if key in _NAMED_SPECIAL:
                    legacy_named_keys.add(key)
            else:
                kwargs[key] = None
    # Capture legacy added_tokens.json special membership from explicit config/sidecar entries
    # BEFORE LasrTokenizer.__init__ inserts constructor defaults and BEFORE tagged AddedToken dicts deserialize.
    pre_override_named: set[str] = set(legacy_extra_contents)
    for key in _NAMED_SPECIAL:
        value = kwargs.get(key)
        if value is not None:
            if not _is_token(value):
                raise ValueError(f"lasr {key} must be a token, not {value!r}")
            content = _content(value, key)
            if isinstance(value, str) or key in legacy_named_keys:
                pre_override_named.add(content)
    raw_pre_extra = kwargs.get("extra_special_tokens")
    if isinstance(raw_pre_extra, list):
        for item in raw_pre_extra:
            if isinstance(item, str):
                pre_override_named.add(item)
    raw_pre_specific = kwargs.get("model_specific_special_tokens")
    if isinstance(raw_pre_specific, dict):
        for item in raw_pre_specific.values():
            if isinstance(item, str):
                pre_override_named.add(item)
    # Apply LasrTokenizer.__init__ defaults for omitted special tokens.
    kwargs.setdefault("eos_token", "</s>")
    kwargs.setdefault("unk_token", "<unk>")
    kwargs.setdefault("pad_token", "<pad>")
    raw_extra_ids = kwargs.get("extra_ids", 100)
    if not isinstance(raw_extra_ids, int) or isinstance(raw_extra_ids, bool) or raw_extra_ids < 0:
        raise ValueError(f"lasr tokenizer_config.json extra_ids must be a non-negative integer, not {raw_extra_ids!r}")
    if raw_extra_ids > _MAX_EXTRA_IDS:
        raise ValueError(
            f"lasr tokenizer_config.json extra_ids {raw_extra_ids} exceeds maximum supported {_MAX_EXTRA_IDS}")
    explicit = kwargs.pop("model_specific_special_tokens", None)
    if explicit is not None:
        if not isinstance(explicit, dict):
            raise ValueError("lasr model_specific_special_tokens must be an object")
        for key, value in explicit.items():
            if not _is_token(value):
                raise ValueError(f"lasr model_specific_special_tokens.{key} must be a token, not {value!r}")
        for key in list(explicit):
            if key in _NAMED_SPECIAL:
                kwargs[key] = explicit.pop(key)
    if kwargs.get("eos_token") is None:
        raise ValueError("lasr tokenizer_config.json eos_token must not be null")
    explicit_extra_present = "extra_special_tokens" in kwargs
    registered_named: set[str] = set()
    registered_extra: set[str] = set()
    automatic: dict[str, object] = {}
    legacy_additional_tokens: list[str] = []
    for key, value in kwargs.items():
        if key in _NAMED_SPECIAL and value is not None:
            if not _is_token(value):
                raise ValueError(f"lasr {key} must be a token, not {value!r}")
            # Transformers 5.2.0 promotes named special tokens even when AddedToken carries special=False.
            registered_named.add(_content(value, key))
        elif key in ("extra_special_tokens", "additional_special_tokens") and value is not None:
            if not isinstance(value, (list, dict)):
                raise ValueError(f"lasr {key} must be a list or object, not {value!r}")
            if key == "additional_special_tokens" and isinstance(value, list) and explicit_extra_present:
                # Shadowed legacy additional_special_tokens is validated by LasrTokenizer's constructor
                # but does not override an explicit extra_special_tokens field (list or null) in Transformers 5.2.0.
                for item in value:
                    legacy_additional_tokens.append(str(_deserialize_shadowed(item, key)))
                continue
            items = list(value.values()) if isinstance(value, dict) else value
            tokens = [_content(item, key) for item in items]
            special_tokens = (
                tokens
                if isinstance(value, dict)
                else [tok for item, tok in zip(items, tokens) if _is_effective_special(item)]
            )
            if key == "additional_special_tokens" and isinstance(value, list):
                legacy_additional_tokens.extend(tokens)
            registered_extra.update(special_tokens)
        elif key not in _NAMED_SPECIAL and key.endswith("_token") and _is_token(value):
            _content(value, key)
            automatic[key] = value
    merged_specific = {**automatic, **(explicit or {})}
    for key, value in merged_specific.items():
        if not _is_token(value):
            raise ValueError(f"lasr model_specific_special_tokens.{key} must be a token, not {value!r}")
        registered_named.add(_content(value, f"model_specific_special_tokens.{key}"))
    declared_legacy_extra = [token for token in legacy_additional_tokens if "<extra_id_" in token]
    if raw_extra_ids > 0:
        if declared_legacy_extra:
            if len(declared_legacy_extra) != raw_extra_ids:
                raise ValueError(
                    f"lasr special_tokens_map.json declares {len(declared_legacy_extra)} <extra_id_*> tokens "
                    f"for extra_ids={raw_extra_ids} (LasrTokenizer refuses a mismatch)")
        elif not explicit_extra_present:
            # Check only sentinel tokens actually present in the CTC vocabulary (O(|ctc_tokens|) memory).
            for token in ctc_tokens:
                idx = _extra_id_index(token)
                if idx is not None and idx < raw_extra_ids:
                    registered_extra.add(token)
    raw_pad = kwargs.get("pad_token")
    pad_content = None if raw_pad is None else _content(raw_pad, "pad_token")
    return registered_named, registered_extra, pad_content, pre_override_named


def effective_pad_token(model_dir: Path, ctc_tokens: set[str]) -> str | None:
    """Resolve the effective pad_token string using LasrTokenizer's special-token precedence."""
    model_dir = Path(model_dir)
    config = read_json(model_dir / "tokenizer_config.json")
    legacy_path = model_dir / "special_tokens_map.json"
    legacy = read_json(legacy_path) if "added_tokens_decoder" not in config and legacy_path.is_file() else None
    _, _, pad_content, _ = _resolve_special_state(config, legacy, ctc_tokens)
    return pad_content


def _check_added_tokens_json(model_dir: Path, by_id: dict[int, str], special: set[str],
                             added_by_id: dict[int, dict], pre_override_named: set[str], vocab_size: int) -> set[str]:
    """Allow added_tokens.json only when it cannot alter, shadow, or re-flag any CTC head id in [0, vocab_size).

    Returns CTC token strings registered as non-special by added_tokens.json.
    """
    path = Path(model_dir) / "added_tokens.json"
    if not path.is_file():
        return set()
    data = read_json(path)
    ctc_tokens = {by_id[i] for i in range(vocab_size) if i in by_id}
    surviving_non_special: set[str] = set()
    seen_ids: dict[int, str] = {}
    for content, token_id in data.items():
        if not isinstance(content, str) or not content:
            raise ValueError(f"lasr added_tokens.json contains empty or non-string token {content!r}")
        if not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0:
            raise ValueError(f"lasr added_tokens.json gives {content!r} invalid id {token_id!r}")
        if token_id in seen_ids:
            raise ValueError(
                f"lasr added_tokens.json assigns duplicate id {token_id} to {seen_ids[token_id]!r} and {content!r}")
        seen_ids[token_id] = content
    for content, token_id in data.items():
        if token_id in added_by_id:
            # tokenizer.json's added_tokens entry at this ID overwrites added_tokens.json in Transformers 5.2.0.
            continue
        if token_id < vocab_size:
            if by_id.get(token_id) != content:
                raise NotImplementedError(
                    f"lasr added_tokens.json maps {content!r} to CTC id {token_id} "
                    f"(tokenizer.json has {by_id.get(token_id)!r})")
            if content in pre_override_named and content not in special:
                raise NotImplementedError(
                    f"lasr added_tokens.json promotes CTC token {content!r} to special before overrides")
            if content not in special and content not in pre_override_named:
                surviving_non_special.add(content)
        elif content in ctc_tokens:
            raise NotImplementedError(
                f"lasr added_tokens.json remaps CTC token {content!r} to id {token_id}")
    return surviving_non_special


def _check_init_inputs(section: dict, where: str) -> None:
    if "init_inputs" not in section:
        return
    value = section["init_inputs"]
    if not isinstance(value, list):
        raise ValueError(f"lasr {where}.init_inputs must be a list, not {value!r}")
    if value:
        raise NotImplementedError(f"lasr does not support non-empty {where}.init_inputs {value!r}")


def _check_tokenizer_file_override(config: dict, legacy: dict | None, effective: dict) -> None:
    if "tokenizer_file" in config and config["tokenizer_file"] is not None:
        tf = config["tokenizer_file"]
        if not isinstance(tf, str) or not tf:
            raise ValueError(f"lasr tokenizer_config.json tokenizer_file must be a non-empty string, not {tf!r}")
        raise NotImplementedError(f"lasr does not support tokenizer_config.json tokenizer_file override {tf!r}")
    if legacy is not None and "tokenizer_file" in legacy:
        tf = legacy["tokenizer_file"]
        if tf is None:
            raise NotImplementedError("lasr does not support special_tokens_map.json tokenizer_file=null override")
        if not isinstance(tf, str) or not tf:
            raise ValueError(f"lasr special_tokens_map.json tokenizer_file must be a non-empty string, not {tf!r}")
        raise NotImplementedError(f"lasr does not support special_tokens_map.json tokenizer_file override {tf!r}")
    if "gguf_file" in effective and effective["gguf_file"] is not None:
        gf = effective["gguf_file"]
        if not isinstance(gf, str) or not gf:
            raise ValueError(f"lasr tokenizer settings gguf_file must be a non-empty string, not {gf!r}")
        raise NotImplementedError(f"lasr does not support tokenizer settings gguf_file override {gf!r}")


def check_tokenizer_config(model_dir: Path, tokenizer: dict, by_id: dict[int, str], special: set[str],
                           vocab_size: int) -> None:
    """Refuse tokenizer_config.json / legacy sidecar metadata that would alter CTC decoding."""
    model_dir = Path(model_dir)
    config, legacy, effective = _read_tokenizer_settings(model_dir)
    has_modern_decoder = "added_tokens_decoder" in config
    _check_tokenizer_file_override(config, legacy, effective)
    _check_init_inputs(config, "tokenizer_config.json")
    if not isinstance(tokenizer.get("added_tokens"), list):
        raise ValueError("lasr tokenizer.json must include an added_tokens list")
    cleanup = effective.get("clean_up_tokenization_spaces", False)
    if not isinstance(cleanup, bool):
        raise ValueError(
            f"lasr tokenizer settings clean_up_tokenization_spaces must be a boolean, not {cleanup!r}")
    if cleanup:
        raise NotImplementedError("lasr does not support clean_up_tokenization_spaces=true")
    ctc_tokens = {by_id[i] for i in range(vocab_size) if i in by_id}
    registered_named, registered_extra, _, pre_override_named = _resolve_special_state(config, legacy, ctc_tokens)
    decoder_non_special: set[str] = set()
    if has_modern_decoder:
        entries = config["added_tokens_decoder"]
        if not isinstance(entries, dict):
            raise ValueError("lasr tokenizer_config.json added_tokens_decoder must be an object")
        for entry in entries.values():
            if isinstance(entry, dict) and entry.get("special") is False and isinstance(entry.get("content"), str):
                decoder_non_special.add(entry["content"])
    else:
        # Transformers 5.2.0 only applies added_tokens.json when added_tokens_decoder is absent;
        # non-special entries from tokenizer.json and added_tokens.json take precedence over extra_special_tokens.
        added_by_id = {item["id"]: item for item in tokenizer.get("added_tokens", [])}
        decoder_non_special = {
            item["content"] for item in tokenizer.get("added_tokens", []) if item.get("special") is False
        }
        decoder_non_special |= _check_added_tokens_json(
            model_dir, by_id, special, added_by_id, pre_override_named, vocab_size
        )
    registered = registered_named | (registered_extra - decoder_non_special)
    extra = (registered & ctc_tokens) - special
    if extra:
        raise NotImplementedError(
            f"lasr tokenizer configuration marks CTC tokens {sorted(extra)} special, which tokenizer.json does not")
    if not has_modern_decoder:
        return
    entries = config["added_tokens_decoder"]
    added = {item["content"]: item for item in tokenizer.get("added_tokens", [])}
    seen_ctc_special: set[str] = set()
    seen_ctc_added_ids: set[int] = set()
    for key, entry in entries.items():
        if not (key.isascii() and key.isdigit() and (key == "0" or not key.startswith("0"))):
            raise ValueError(f"lasr tokenizer_config.json added_tokens_decoder key {key!r} is not a canonical decimal id")
        if not isinstance(entry, dict):
            raise ValueError(f"lasr tokenizer_config.json added_tokens_decoder[{key}] must be an object")
        content = entry.get("content")
        if not isinstance(content, str) or not content:
            raise ValueError(f"lasr tokenizer_config.json added_tokens_decoder[{key}] content must be a non-empty string")
        for flag in ("single_word", "lstrip", "rstrip", "normalized", "special"):
            if flag in entry and not isinstance(entry[flag], bool):
                raise ValueError(f"lasr tokenizer_config.json added_tokens_decoder[{key}].{flag} must be a boolean")
        token_id = int(key)
        if token_id >= vocab_size:
            if content in ctc_tokens:
                raise NotImplementedError(
                    f"lasr tokenizer_config.json added_tokens_decoder entry {key} collides with CTC token {content!r}")
            continue
        stored = added.get(content)
        expected = None if stored is None else {field: stored.get(field) for field in _ADDED_TOKEN_FIELDS}
        if expected is None or entry != expected or token_id != stored["id"]:
            raise NotImplementedError(
                f"lasr tokenizer_config.json added_tokens_decoder entry {key} disagrees with tokenizer.json")
        seen_ctc_added_ids.add(token_id)
        if stored["special"]:
            seen_ctc_special.add(stored["content"])
    # Transformers 5.2.0 rebuilds from model.vocab + added_tokens_decoder: any added-only CTC token
    # (id >= len(model.vocab)) omitted from added_tokens_decoder is dropped or reassigned.
    base_vocab_len = len(tokenizer["model"]["vocab"])
    missing_added_ids = sorted(
        item["id"] for item in tokenizer.get("added_tokens", [])
        if base_vocab_len <= item["id"] < vocab_size and item["id"] not in seen_ctc_added_ids
    )
    if missing_added_ids:
        raise NotImplementedError(
            f"lasr tokenizer_config.json added_tokens_decoder omits added-only CTC ids {missing_added_ids}")
    # When added_tokens_decoder is present, Transformers 5.2.0 only marks a CTC token special if it is
    # either registered via special-token settings or listed with special=True in added_tokens_decoder.
    effective_ctc_special = seen_ctc_special | (registered & ctc_tokens)
    missing_special = (special & ctc_tokens) - effective_ctc_special
    if missing_special:
        raise NotImplementedError(
            f"lasr tokenizer_config.json added_tokens_decoder omits CTC special tokens {sorted(missing_special)}")


def _check_against_library(library, vocabulary: Vocabulary, by_id: dict[int, str], special: set[str]) -> None:
    """Cross-check every CTC token id [0, vocab_size) and decode behavior against tokenizers."""
    vocab_size = len(vocabulary.entries)
    lib_special_in_ctc = {
        tok.content for tok_id, tok in library.get_added_tokens_decoder().items()
        if tok_id < vocab_size and tok.special
    }
    own_special_in_ctc = {by_id[i] for i in range(vocab_size) if by_id[i] in special}
    if lib_special_in_ctc != own_special_in_ctc:
        raise ValueError("lasr special tokens in [0, vocab_size) differ from tokenizers library")
    first_space_id = None
    first_plain_id = None
    for token_id, (kind, value) in enumerate(vocabulary.entries):
        if library.id_to_token(token_id) != by_id[token_id]:
            raise ValueError(
                f"lasr token {token_id} differs from tokenizers ({by_id[token_id]!r} != {library.id_to_token(token_id)!r})")
        if library.decode([token_id], skip_special_tokens=True) != decode(vocabulary, [token_id]):
            raise ValueError(f"lasr decodes token {token_id} ({by_id[token_id]!r}) differently from tokenizers")
        if kind == TEXT and value.startswith(" ") and first_space_id is None:
            first_space_id = token_id
        if kind == TEXT and not value.startswith(" ") and first_plain_id is None:
            first_plain_id = token_id
    if first_space_id is not None and first_plain_id is not None:
        for pair in ([first_space_id, first_space_id], [first_plain_id, first_space_id]):
            if library.decode(pair, skip_special_tokens=True) != decode(vocabulary, pair):
                raise ValueError(f"lasr decodes pair {pair} differently from tokenizers")


def read_vocabulary(model_dir: Path, vocab_size: int, blank_id: int) -> Vocabulary:
    """Build and verify one decoding entry per CTC logit index [0, vocab_size)."""
    vocab_size = _strict_int(vocab_size, "vocab_size")
    if vocab_size <= 0:
        raise ValueError(f"lasr vocab_size must be positive, got {vocab_size}")
    tokenizer = _tokenizer(model_dir)
    library = _library(model_dir)
    by_id, _, special = _token_table(tokenizer)
    if len(by_id) < vocab_size:
        raise ValueError(f"lasr tokenizer.json has {len(by_id)} tokens, fewer than vocab_size {vocab_size}")
    missing = [i for i in range(vocab_size) if i not in by_id]
    if missing:
        raise ValueError(f"lasr tokenizer.json is missing CTC ids {missing[:8]}")
    check_tokenizer_config(model_dir, tokenizer, by_id, special, vocab_size)
    entries: list[tuple[int, str]] = []
    for token_id in range(vocab_size):
        token = by_id[token_id]
        if token in special:
            entries.append((SKIP, ""))
        else:
            if not token:
                raise NotImplementedError(
                    f"lasr vocabulary does not support empty non-special piece at id {token_id}")
            entries.append((TEXT, token.replace(SPACE_MARK, " ")))
    blank_id = _strict_int(blank_id, "blank_id")
    if not 0 <= blank_id < vocab_size:
        raise ValueError(f"lasr blank_id {blank_id} is outside [0, {vocab_size})")
    vocabulary = Vocabulary(entries=tuple(entries), blank_id=blank_id)
    _check_against_library(library, vocabulary, by_id, special)
    return vocabulary


def _strict_int(value, label: str = "token_id") -> int:
    if isinstance(value, bool) or type(value).__name__ == "bool_":
        raise TypeError(f"lasr {label} must be an integer, not bool {value!r}")
    return operator.index(value)


def collapse(frame_ids, blank_id: int) -> list[int]:
    """Greedy CTC collapse: deduplicate consecutive equal frame ids, then drop blank_id."""
    blank = _strict_int(blank_id, "blank_id")
    return [token_id for token_id, _ in groupby(_strict_int(value, "frame_id") for value in frame_ids)
            if token_id != blank]


def decode(vocabulary: Vocabulary, token_ids) -> str:
    """Decode collapsed CTC token ids with special tokens skipped (matching runtime & LasrTokenizer)."""
    parts: list[str] = []
    vocab_size = len(vocabulary.entries)
    for token_id in token_ids:
        idx = _strict_int(token_id)
        if not (0 <= idx < vocab_size):
            raise ValueError(f"lasr token_id {idx} is out of range [0, {vocab_size})")
        kind, value = vocabulary.entries[idx]
        if kind == SKIP:
            continue
        parts.append(value)
    text = "".join(parts)
    return text[1:] if text.startswith(" ") else text
