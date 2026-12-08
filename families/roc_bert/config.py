# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Strict configuration and multimodal tokenizer parsing for RoCBert."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .support import ARCHITECTURE, is_roc_bert_config

_INT32_MAX = (1 << 31) - 1
_MAX_LAYERS = 64
_MAX_POSITIONS = 65536
_MAX_SPECIAL_BYTES = 64
_MAX_JSON_BYTES = 32 * 1024 * 1024
_MAX_VOCAB_BYTES = 32 * 1024 * 1024
_SPECIAL_DEFAULTS = {
    "pad_token": "[PAD]",
    "unk_token": "[UNK]",
    "cls_token": "[CLS]",
    "sep_token": "[SEP]",
    "mask_token": "[MASK]",
}


@dataclass(frozen=True)
class RoCBertConfig:
    """Validated RoCBert architecture settings."""

    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    intermediate_size: int
    max_position_embeddings: int
    type_vocab_size: int
    pad_token_id: int
    layer_norm_eps: float
    enable_pronunciation: bool
    enable_shape: bool
    pronunciation_embed_dim: int
    pronunciation_vocab_size: int
    shape_embed_dim: int
    shape_vocab_size: int
    concat_input: bool
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def concat_dim(self) -> int:
        width = self.hidden_size
        if self.enable_shape:
            width += self.shape_embed_dim
        if self.enable_pronunciation:
            width += self.pronunciation_embed_dim
        return width

    def validate_profile_volumes(self, max_sequence_length: int) -> None:
        """Reject static constant and maximum-profile tensor volumes exceeding TensorRT INT32 limits."""
        volumes = {
            "word_embeddings_table": self.vocab_size * self.hidden_size,
            "position_embeddings_table": self.max_position_embeddings * self.hidden_size,
            "type_embeddings_table": self.type_vocab_size * self.hidden_size,
            "hidden_projection": self.hidden_size * self.hidden_size,
            "ffn_weight": self.hidden_size * self.intermediate_size,
            "concat_embeddings": max_sequence_length * self.concat_dim,
            "hidden_states": max_sequence_length * self.hidden_size,
            "ffn_intermediate": max_sequence_length * self.intermediate_size,
            "prediction_logits": max_sequence_length * self.vocab_size,
            "attention_scores": self.num_attention_heads
            * max_sequence_length
            * max_sequence_length,
        }
        if self.enable_shape:
            volumes["shape_embeddings_table"] = self.shape_vocab_size * self.shape_embed_dim
        if self.enable_pronunciation:
            volumes["pronunciation_embeddings_table"] = (
                self.pronunciation_vocab_size * self.pronunciation_embed_dim
            )
        if self.concat_input:
            volumes["map_inputs_weight"] = self.hidden_size * self.concat_dim
        for name, count in volumes.items():
            if count > _INT32_MAX:
                raise ValueError(
                    f"RoCBert {name} volume ({count}) at max_sequence_length={max_sequence_length} "
                    f"exceeds TensorRT int32 limit ({_INT32_MAX})"
                )


@dataclass(frozen=True)
class RoCBertTokenizerBundle:
    """Validated RoCBert WordPiece + shape + pronunciation tokenizer tables."""

    vocab: tuple[str, ...]
    word_shape: dict[str, int]
    word_pronunciation: dict[str, int]
    do_basic_tokenize: bool
    do_lower_case: bool
    tokenize_chinese_chars: bool
    strip_accents: bool | None
    special_tokens: tuple[str, ...]
    never_split: tuple[str, ...]
    pad_token_id: int
    unk_token_id: int
    cls_token_id: int
    sep_token_id: int
    mask_token_id: int
    shape_unk_id: int
    pronunciation_unk_id: int
    shape_vocab_size: int
    pronunciation_vocab_size: int

    def to_json_bytes(self) -> bytes:
        payload = {
            "version": 1,
            "vocab": list(self.vocab),
            "word_shape": self.word_shape,
            "word_pronunciation": self.word_pronunciation,
            "do_basic_tokenize": self.do_basic_tokenize,
            "do_lower_case": self.do_lower_case,
            "tokenize_chinese_chars": self.tokenize_chinese_chars,
            "strip_accents": self.strip_accents,
            "special_tokens": list(self.special_tokens),
            "never_split": list(self.never_split),
            "pad_token_id": self.pad_token_id,
            "unk_token_id": self.unk_token_id,
            "cls_token_id": self.cls_token_id,
            "sep_token_id": self.sep_token_id,
            "mask_token_id": self.mask_token_id,
            "shape_unk_id": self.shape_unk_id,
            "pronunciation_unk_id": self.pronunciation_unk_id,
            "shape_vocab_size": self.shape_vocab_size,
            "pronunciation_vocab_size": self.pronunciation_vocab_size,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate RoCBert JSON key: {key}")
        result[key] = value
    return result


def _reject_lone_surrogates(value: object, label: str) -> None:
    if isinstance(value, str):
        if any(0xD800 <= ord(ch) <= 0xDFFF for ch in value):
            raise ValueError(f"RoCBert {label} contains isolated Unicode surrogate")
    elif isinstance(value, list):
        for item in value:
            _reject_lone_surrogates(item, label)
    elif isinstance(value, dict):
        for k, v in value.items():
            _reject_lone_surrogates(k, label)
            _reject_lone_surrogates(v, label)


def _reject_json_constant(token: str) -> object:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted in RoCBert metadata")


def _parse_finite_json_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"Overflowing JSON float {token!r} is not permitted in RoCBert metadata")
    return val


def load_json_object(path: Path, label: str) -> dict[str, object]:
    """Load a UTF-8 JSON object rejecting missing/oversized files, raw NULs, surrogates, NaN/Inf, and duplicate keys."""
    if not path.is_file():
        raise FileNotFoundError(f"RoCBert checkpoint lacks {label}: {path}")
    if path.stat().st_size > _MAX_JSON_BYTES:
        raise ValueError(f"RoCBert {label} exceeds {_MAX_JSON_BYTES}-byte limit: {path}")
    with path.open("rb") as handle:
        raw = handle.read(_MAX_JSON_BYTES + 1)
    if len(raw) > _MAX_JSON_BYTES:
        raise ValueError(f"RoCBert {label} exceeds {_MAX_JSON_BYTES}-byte limit: {path}")
    if b"\x00" in raw:
        raise ValueError(f"RoCBert {label} contains raw NUL byte")
    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_pairs,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_json_float,
    )
    if not isinstance(data, dict):
        raise ValueError(f"RoCBert {label} must be a JSON object")
    _reject_lone_surrogates(data, label)
    return data


def _require_int(
    obj: dict[str, object],
    key: str,
    *,
    default: int | None = None,
    minimum: int,
    maximum: int = _INT32_MAX,
) -> int:
    if key not in obj:
        if default is None:
            raise ValueError(f"RoCBert config requires integer {key}")
        value: object = default
    else:
        value = obj[key]
    if type(value) is not int or not (minimum <= value <= maximum):
        raise ValueError(
            f"RoCBert config requires integer {key} in [{minimum}, {maximum}], got {value!r}"
        )
    return value


def _require_bool(obj: dict[str, object], key: str, *, default: bool | None = None) -> bool:
    if key not in obj:
        if default is None:
            raise ValueError(f"RoCBert config requires boolean {key}")
        return default
    value = obj[key]
    if type(value) is not bool:
        raise ValueError(f"RoCBert config requires boolean {key}, got {value!r}")
    return value


def _require_eps(obj: dict[str, object], key: str, *, default: float = 1e-12) -> float:
    value = obj.get(key, default) if key not in obj else obj[key]
    if type(value) not in (int, float):
        raise ValueError(f"RoCBert config requires numeric {key}, got {value!r}")
    if type(value) is int and (value <= 0 or value > 1):
        raise ValueError(f"RoCBert config requires {key} in (0, 1], got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0 or numeric > 1.0:
        raise ValueError(f"RoCBert config requires {key} in (0, 1], got {value!r}")
    f32 = float(np.float32(numeric))
    if not math.isfinite(f32) or f32 < float(np.finfo(np.float32).tiny):
        raise ValueError(f"RoCBert config {key} underflows normal float32: {value!r}")
    return f32


def load_config(model_dir: Path) -> RoCBertConfig:
    """Parse and validate config.json against RoCBertConfig defaults and topology limits."""
    raw = load_json_object(Path(model_dir) / "config.json", "config.json")
    if not is_roc_bert_config(raw):
        raise ValueError(
            f"RoCBert requires model_type='roc_bert' and architectures=['{ARCHITECTURE}'], "
            f"got model_type={raw.get('model_type')!r}, architectures={raw.get('architectures')!r}"
        )
    hidden_act = raw.get("hidden_act", "gelu") if "hidden_act" in raw else "gelu"
    if type(hidden_act) is not str or hidden_act != "gelu":
        raise ValueError(f"RoCBert requires hidden_act='gelu', got {hidden_act!r}")

    pos_type = (
        raw.get("position_embedding_type", "absolute")
        if "position_embedding_type" in raw
        else "absolute"
    )
    if type(pos_type) is not str or pos_type != "absolute":
        raise ValueError(f"RoCBert requires position_embedding_type='absolute', got {pos_type!r}")

    if _require_bool(raw, "is_decoder", default=False):
        raise ValueError("RoCBert supports encoder checkpoints only (is_decoder=false)")
    if _require_bool(raw, "add_cross_attention", default=False):
        raise ValueError("RoCBert does not support cross-attention")
    if _require_int(raw, "chunk_size_feed_forward", default=0, minimum=0) != 0:
        raise ValueError("RoCBert requires chunk_size_feed_forward=0")

    vocab_size = _require_int(raw, "vocab_size", default=30522, minimum=5)
    hidden_size = _require_int(raw, "hidden_size", default=768, minimum=1)
    num_hidden_layers = _require_int(
        raw, "num_hidden_layers", default=12, minimum=1, maximum=_MAX_LAYERS
    )
    num_attention_heads = _require_int(
        raw, "num_attention_heads", default=12, minimum=1, maximum=hidden_size
    )
    if hidden_size % num_attention_heads != 0:
        raise ValueError(
            f"RoCBert hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_attention_heads})"
        )
    intermediate_size = _require_int(raw, "intermediate_size", default=3072, minimum=1)
    max_position_embeddings = _require_int(
        raw, "max_position_embeddings", default=512, minimum=3, maximum=_MAX_POSITIONS
    )
    type_vocab_size = _require_int(raw, "type_vocab_size", default=2, minimum=1)
    pad_token_id = _require_int(raw, "pad_token_id", default=0, minimum=0, maximum=vocab_size - 1)
    layer_norm_eps = _require_eps(raw, "layer_norm_eps", default=1e-12)

    enable_pronunciation = _require_bool(raw, "enable_pronunciation", default=True)
    enable_shape = _require_bool(raw, "enable_shape", default=True)
    pronunciation_embed_dim = _require_int(raw, "pronunciation_embed_dim", default=768, minimum=1)
    pronunciation_vocab_size = _require_int(raw, "pronunciation_vocab_size", default=910, minimum=1)
    shape_embed_dim = _require_int(raw, "shape_embed_dim", default=512, minimum=1)
    shape_vocab_size = _require_int(raw, "shape_vocab_size", default=24858, minimum=1)
    concat_input = _require_bool(raw, "concat_input", default=True)
    tie_word_embeddings = _require_bool(raw, "tie_word_embeddings", default=True)

    if pad_token_id >= shape_vocab_size:
        raise ValueError(
            f"RoCBert pad_token_id ({pad_token_id}) must fit shape_vocab_size ({shape_vocab_size})"
        )
    if pad_token_id >= pronunciation_vocab_size:
        raise ValueError(
            f"RoCBert pad_token_id ({pad_token_id}) must fit pronunciation_vocab_size ({pronunciation_vocab_size})"
        )
    if not concat_input:
        if enable_shape and shape_embed_dim != hidden_size:
            raise ValueError(
                f"RoCBert concat_input=false requires shape_embed_dim == hidden_size ({hidden_size}), "
                f"got {shape_embed_dim}"
            )
        if enable_pronunciation and pronunciation_embed_dim != hidden_size:
            raise ValueError(
                f"RoCBert concat_input=false requires pronunciation_embed_dim == hidden_size ({hidden_size}), "
                f"got {pronunciation_embed_dim}"
            )

    cfg = RoCBertConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        intermediate_size=intermediate_size,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=type_vocab_size,
        pad_token_id=pad_token_id,
        layer_norm_eps=layer_norm_eps,
        enable_pronunciation=enable_pronunciation,
        enable_shape=enable_shape,
        pronunciation_embed_dim=pronunciation_embed_dim,
        pronunciation_vocab_size=pronunciation_vocab_size,
        shape_embed_dim=shape_embed_dim,
        shape_vocab_size=shape_vocab_size,
        concat_input=concat_input,
        tie_word_embeddings=tie_word_embeddings,
    )
    if cfg.concat_dim > _INT32_MAX:
        raise ValueError(f"RoCBert concat_dim ({cfg.concat_dim}) overflows int32")
    cfg.validate_profile_volumes(3)
    return cfg


def _extract_special_token(
    entry: object, name: str, *, require_added_token_type: bool = False
) -> str:
    if isinstance(entry, str):
        if not entry:
            raise ValueError(f"RoCBert {name} must be non-empty")
        return entry
    if isinstance(entry, dict):
        if require_added_token_type and entry.get("__type") != "AddedToken":
            raise ValueError(
                f"RoCBert tokenizer_config.json {name} dict requires '__type': 'AddedToken'"
            )
        if not require_added_token_type and "special" in entry:
            raise ValueError(
                f"RoCBert special_tokens_map.json {name} dict must not specify 'special'"
            )
        content = entry.get("content")
        if not isinstance(content, str) or not content:
            raise ValueError(f"RoCBert {name} AddedToken requires non-empty string content")
        for flag in ("single_word", "lstrip", "rstrip", "normalized"):
            if flag in entry and entry[flag] is not False:
                raise ValueError(f"RoCBert {name} does not support {flag}={entry[flag]!r}")
        return content
    raise ValueError(f"RoCBert {name} must be a string or AddedToken object, got {entry!r}")


def _load_vocab_txt(path: Path, expected_size: int) -> tuple[list[str], dict[str, int]]:
    if not path.is_file():
        raise FileNotFoundError(f"RoCBert checkpoint lacks vocab.txt: {path}")
    if path.stat().st_size > _MAX_VOCAB_BYTES:
        raise ValueError(f"RoCBert vocab.txt exceeds {_MAX_VOCAB_BYTES}-byte limit: {path}")
    # Size-bounded readline pass matching RoCBertTokenizer load_vocab (preserving U+2028/U+2029)
    # while rejecting raw NULs, overlong lines, oversized files, and excess entries.
    tokens: list[str] = []
    vocab_map: dict[str, int] = {}
    idx = 0
    total_bytes = 0
    try:
        with open(path, encoding="utf-8", newline="") as reader:
            while True:
                line = reader.readline(4098)
                if not line:
                    break
                total_bytes += len(line.encode("utf-8"))
                if total_bytes > _MAX_VOCAB_BYTES:
                    raise ValueError(
                        f"RoCBert vocab.txt exceeds {_MAX_VOCAB_BYTES}-byte limit: {path}"
                    )
                if "\x00" in line:
                    raise ValueError("RoCBert vocab.txt contains raw NUL byte")
                # Match universal-newline translation (`\r\n` and `\r` -> `\n`) after raw-byte
                # accounting so LF and CRLF vocabularies produce identical line lengths & token IDs.
                if line.endswith("\r\n"):
                    norm_line = line[:-2] + "\n"
                elif line.endswith("\r"):
                    norm_line = line[:-1] + "\n"
                else:
                    norm_line = line
                if len(norm_line) > 4096:
                    raise ValueError(f"RoCBert vocab.txt line {idx} exceeds 4096 characters")
                if len(tokens) >= expected_size:
                    raise ValueError(f"RoCBert vocab.txt exceeds vocab_size={expected_size}")
                token = norm_line.rstrip("\n")
                if not token:
                    raise ValueError(f"RoCBert vocab.txt has empty token at line {idx}")
                if token in vocab_map:
                    raise ValueError(f"RoCBert vocab.txt has duplicate token {token!r}")
                vocab_map[token] = idx
                tokens.append(token)
                idx += 1
    except UnicodeDecodeError as error:
        raise ValueError(f"Invalid UTF-8 in vocab.txt: {error}") from error
    if len(tokens) != expected_size:
        raise ValueError(
            f"RoCBert vocab.txt has {len(tokens)} entries, expected vocab_size={expected_size}"
        )
    return tokens, vocab_map


def _load_id_table(path: Path, label: str, limit: int) -> dict[str, int]:
    raw = load_json_object(path, label)
    if not raw:
        raise ValueError(f"RoCBert {label} cannot be empty")
    table: dict[str, int] = {}
    for token, idx in raw.items():
        if type(idx) is not int or not (0 <= idx < limit):
            raise ValueError(f"RoCBert {label} maps {token!r} to {idx!r}, outside [0, {limit - 1}]")
        table[token] = idx
    return table


def _parse_never_split(value: object, label: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise ValueError(f"RoCBert {label} must be null or a list of non-empty strings")
    return list(value)


def load_tokenizer(model_dir: Path, cfg: RoCBertConfig) -> RoCBertTokenizerBundle:
    """Load and validate vocab.txt, word_shape.json, word_pronunciation.json, and tokenizer config."""
    root = Path(model_dir)
    if (root / "added_tokens.json").is_file():
        added = load_json_object(root / "added_tokens.json", "added_tokens.json")
        if added:
            raise ValueError("RoCBert does not support external added_tokens.json entries")

    tok_cfg: dict[str, object] = {}
    if (root / "tokenizer_config.json").is_file():
        tok_cfg = load_json_object(root / "tokenizer_config.json", "tokenizer_config.json")
    tok_class = tok_cfg.get("tokenizer_class", "RoCBertTokenizer")
    if tok_class != "RoCBertTokenizer":
        raise ValueError(f"RoCBert requires tokenizer_class='RoCBertTokenizer', got {tok_class!r}")
    for file_key, canonical_name in (
        ("vocab_file", "vocab.txt"),
        ("word_shape_file", "word_shape.json"),
        ("word_pronunciation_file", "word_pronunciation.json"),
        ("special_tokens_map_file", "special_tokens_map.json"),
    ):
        override = tok_cfg.get(file_key)
        if override is not None:
            raise ValueError(
                f"RoCBert does not support non-null {file_key}={override!r} override in "
                f"tokenizer_config.json (expected null; canonical asset is {canonical_name})"
            )

    tokens, vocab_map = _load_vocab_txt(root / "vocab.txt", cfg.vocab_size)
    word_shape = _load_id_table(root / "word_shape.json", "word_shape.json", cfg.shape_vocab_size)
    word_pron = _load_id_table(
        root / "word_pronunciation.json", "word_pronunciation.json", cfg.pronunciation_vocab_size
    )

    do_basic_tokenize = _require_bool(tok_cfg, "do_basic_tokenize", default=True)
    do_lower_case = _require_bool(tok_cfg, "do_lower_case", default=True)
    tokenize_chinese_chars = _require_bool(tok_cfg, "tokenize_chinese_chars", default=True)
    if _require_bool(tok_cfg, "split_special_tokens", default=False):
        raise ValueError("RoCBert does not support split_special_tokens=true")
    if not _require_bool(tok_cfg, "do_split_on_punc", default=True):
        raise ValueError("RoCBert does not support do_split_on_punc=false")
    if "strip_accents" not in tok_cfg or tok_cfg["strip_accents"] is None:
        strip_accents: bool | None = None
    elif type(tok_cfg["strip_accents"]) is bool:
        strip_accents = tok_cfg["strip_accents"]
    else:
        raise ValueError("RoCBert tokenizer_config strip_accents must be boolean or null")

    never_split = _parse_never_split(tok_cfg.get("never_split"), "never_split")

    # In Transformers >= 5, `special_tokens_map.json` is skipped when `tokenizer_config.json`
    # already defines `added_tokens_decoder`.
    special_map: dict[str, object] = {}
    if "added_tokens_decoder" not in tok_cfg and (root / "special_tokens_map.json").is_file():
        special_map = load_json_object(root / "special_tokens_map.json", "special_tokens_map.json")
        non_role_keys = sorted(set(special_map) - set(_SPECIAL_DEFAULTS))
        if non_role_keys:
            raise ValueError(
                f"RoCBert special_tokens_map.json contains unsupported non-role keys: {non_role_keys}"
            )

    special_strings: dict[str, str] = {}
    for key, default_tok in _SPECIAL_DEFAULTS.items():
        if key in special_map:
            chosen = _extract_special_token(special_map[key], key, require_added_token_type=False)
        elif key in tok_cfg:
            chosen = _extract_special_token(tok_cfg[key], key, require_added_token_type=True)
        else:
            chosen = default_tok
        special_strings[key] = chosen

    allowed_special_keys = set(_SPECIAL_DEFAULTS)
    for source_name, source_obj in (
        ("special_tokens_map.json", special_map),
        ("tokenizer_config.json", tok_cfg),
    ):
        for extra_key in (
            "additional_special_tokens",
            "extra_special_tokens",
            "model_specific_tokens",
            "model_specific_special_tokens",
            "fast_tokenizer_files",
        ):
            if extra_key in source_obj and source_obj[extra_key] not in (None, [], {}):
                raise ValueError(f"RoCBert does not support {extra_key} in {source_name}")
        for key, val in source_obj.items():
            if (
                key not in allowed_special_keys
                and key
                not in {
                    "additional_special_tokens",
                    "extra_special_tokens",
                    "model_specific_tokens",
                    "model_specific_special_tokens",
                    "fast_tokenizer_files",
                    "special_tokens_map_file",
                    "added_tokens_decoder",
                    "split_special_tokens",
                }
                and (key.endswith("_token") or key.endswith("_tokens"))
                and val not in (None, [], {})
            ):
                raise ValueError(
                    f"RoCBert does not support custom special token field {key} in {source_name}"
                )
    known_special = set(special_strings.values())

    def _validate_added_token_spec(spec: object, idx: int, label: str) -> None:
        if not isinstance(spec, dict):
            raise ValueError(f"RoCBert {label} must be an AddedToken object")
        content = spec.get("content")
        if not isinstance(content, str) or not content:
            raise ValueError(f"RoCBert {label} requires non-empty string 'content'")
        for flag in ("lstrip", "rstrip", "single_word", "normalized"):
            if flag in spec and spec[flag] is not False:
                raise ValueError(f"RoCBert {label} does not support {flag}={spec[flag]!r}")
        if "special" in spec and spec["special"] is not True:
            raise ValueError(f"RoCBert {label} requires special=true, got {spec['special']!r}")
        if content not in known_special or vocab_map.get(content) != idx:
            raise ValueError(f"RoCBert {label}={content!r} outside standard special tokens")

    if "added_tokens_decoder" in tok_cfg:
        decoder_obj = tok_cfg["added_tokens_decoder"]
        if not isinstance(decoder_obj, dict):
            raise ValueError("RoCBert added_tokens_decoder must be a mapping of AddedToken objects")
        for idx_str, spec in decoder_obj.items():
            if (
                not idx_str.isascii()
                or not idx_str.isdigit()
                or (len(idx_str) > 1 and idx_str[0] == "0")
            ):
                raise ValueError(
                    f"RoCBert added_tokens_decoder key is not canonical decimal: {idx_str!r}"
                )
            _validate_added_token_spec(spec, int(idx_str), f"added_tokens_decoder[{idx_str}]")
    else:
        for entry in root.iterdir():
            if (
                entry.is_file()
                and entry.name.startswith("tokenizer")
                and entry.suffix == ".json"
                and entry.name not in ("tokenizer_config.json", "tokenizer.json")
            ):
                raise ValueError(
                    f"RoCBert does not support versioned fast tokenizer file: {entry.name}"
                )
        if (root / "tokenizer.json").is_file():
            fast_tok = load_json_object(root / "tokenizer.json", "tokenizer.json")
            if "added_tokens" not in fast_tok or not isinstance(fast_tok["added_tokens"], list):
                raise ValueError("RoCBert tokenizer.json requires an 'added_tokens' list")
            seen_added_ids: set[int] = set()
            for pos, spec in enumerate(fast_tok["added_tokens"]):
                if not isinstance(spec, dict) or type(spec.get("id")) is not int:
                    raise ValueError(
                        f"RoCBert tokenizer.json added_tokens[{pos}] requires integer id"
                    )
                tok_id = spec["id"]
                if tok_id in seen_added_ids:
                    raise ValueError(f"RoCBert tokenizer.json added_tokens repeats id {tok_id}")
                seen_added_ids.add(tok_id)
                _validate_added_token_spec(spec, tok_id, f"tokenizer.json added_tokens[{pos}]")

    if special_strings["unk_token"] != "[UNK]":
        raise ValueError(
            f"RoCBert requires unk_token='[UNK]' (used by shape/pronunciation framing), "
            f"got {special_strings['unk_token']!r}"
        )

    for name, tok_str in special_strings.items():
        if len(tok_str.encode("utf-8")) > _MAX_SPECIAL_BYTES:
            raise ValueError(f"RoCBert {name} exceeds {_MAX_SPECIAL_BYTES}-byte limit")
        if tok_str not in vocab_map:
            raise ValueError(f"RoCBert {name}={tok_str!r} is missing from vocab.txt")

    if vocab_map[special_strings["pad_token"]] != cfg.pad_token_id:
        raise ValueError(
            f"RoCBert pad_token {special_strings['pad_token']!r} has vocab id "
            f"{vocab_map[special_strings['pad_token']]}, expected config.pad_token_id={cfg.pad_token_id}"
        )
    if "[UNK]" not in word_shape:
        raise ValueError("RoCBert word_shape.json lacks required '[UNK]' entry")
    if "[UNK]" not in word_pron:
        raise ValueError("RoCBert word_pronunciation.json lacks required '[UNK]' entry")

    role_ids = [
        vocab_map[special_strings["pad_token"]],
        vocab_map[special_strings["unk_token"]],
        vocab_map[special_strings["cls_token"]],
        vocab_map[special_strings["sep_token"]],
        vocab_map[special_strings["mask_token"]],
    ]
    if len(set(role_ids)) != 5:
        raise ValueError("RoCBert special role tokens (pad, unk, cls, sep, mask) must be distinct")

    # Preserve PreTrainedTokenizer.all_special_tokens order: unk, sep, pad, cls, mask.
    ordered_special = [
        special_strings[key]
        for key in ("unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
    ]

    return RoCBertTokenizerBundle(
        vocab=tuple(tokens),
        word_shape=word_shape,
        word_pronunciation=word_pron,
        do_basic_tokenize=do_basic_tokenize,
        do_lower_case=do_lower_case,
        tokenize_chinese_chars=tokenize_chinese_chars,
        strip_accents=strip_accents,
        special_tokens=tuple(ordered_special),
        never_split=tuple(dict.fromkeys(never_split)),
        pad_token_id=vocab_map[special_strings["pad_token"]],
        unk_token_id=vocab_map[special_strings["unk_token"]],
        cls_token_id=vocab_map[special_strings["cls_token"]],
        sep_token_id=vocab_map[special_strings["sep_token"]],
        mask_token_id=vocab_map[special_strings["mask_token"]],
        shape_unk_id=word_shape["[UNK]"],
        pronunciation_unk_id=word_pron["[UNK]"],
        shape_vocab_size=cfg.shape_vocab_size,
        pronunciation_vocab_size=cfg.pronunciation_vocab_size,
    )
