# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert the Lumina-Next SentencePiece BPE model for the native Lumina-Next runtime.

The source file is the checkpoint's build-time-only SentencePiece protobuf
(``tokenizer.model``).  The resulting ``TRTMCBPE`` asset contains only the data
consumed by the dependency-free C++ runtime in ``runtime/tokenizer.{h,cpp}``.

Lumina-Next uses SentencePiece's score-ordered BPE model with byte fallback.  It
does not use the SentencePiece Unigram model.  The pinned tokenizer has an
identity normalizer with no precompiled character map.  Version 1 refuses
non-identity normalizers because silently dropping their rules would change
token IDs.
"""

from __future__ import annotations

import math
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


ASSET_MAGIC = b"TRTMCBPE"
ASSET_VERSION = 1

_FLAG_DUMMY_PREFIX = 1 << 0
_FLAG_REMOVE_EXTRA_WHITESPACES = 1 << 1
_FLAG_ESCAPE_WHITESPACES = 1 << 2
_FLAG_BYTE_FALLBACK = 1 << 3
_FLAG_WHITESPACE_AS_SUFFIX = 1 << 4
_KNOWN_FLAGS = (
    _FLAG_DUMMY_PREFIX
    | _FLAG_REMOVE_EXTRA_WHITESPACES
    | _FLAG_ESCAPE_WHITESPACES
    | _FLAG_BYTE_FALLBACK
    | _FLAG_WHITESPACE_AS_SUFFIX
)

_HEADER = struct.Struct("<IIiiiiII")
_PIECE_HEADER = struct.Struct("<BfI")
_RULE_HEADER = struct.Struct("<II")
_MAX_RECORDS = 1_000_000

_NORMAL = 1
_UNKNOWN = 2
_CONTROL = 3
_USER_DEFINED = 4
_UNUSED = 5
_BYTE = 6
_VALID_PIECE_TYPES = frozenset({_NORMAL, _UNKNOWN, _CONTROL, _USER_DEFINED, _UNUSED, _BYTE})


class TokenizerExportError(ValueError):
    """Raised when an input tokenizer cannot be represented exactly."""


class TokenizerExportDependencyError(RuntimeError):
    """Raised when build-time protobuf support is unavailable."""


@dataclass(frozen=True)
class FlatBpePiece:
    """One vocabulary entry in source ID order."""

    text: str
    score: float
    piece_type: int


@dataclass(frozen=True)
class FlatBpeAsset:
    """Parsed ``TRTMCBPE`` v1 data used for build-time verification."""

    version: int
    add_dummy_prefix: bool
    remove_extra_whitespaces: bool
    escape_whitespaces: bool
    byte_fallback: bool
    treat_whitespace_as_suffix: bool
    unknown_id: int
    bos_id: int
    eos_id: int
    pad_id: int
    pieces: tuple[FlatBpePiece, ...]
    normalization_rules: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class TokenizerExportMetadata:
    """Facts about one converted tokenizer, returned with the asset."""

    schema_version: int
    source_model_type: str
    asset_size: int
    piece_count: int
    piece_type_counts: dict[str, int]
    normalization_name: str
    normalization_rule_count: int
    add_dummy_prefix: bool
    remove_extra_whitespaces: bool
    escape_whitespaces: bool
    byte_fallback: bool
    treat_whitespace_as_suffix: bool
    unknown_id: int
    bos_id: int
    eos_id: int
    pad_id: int


def _load_sentencepiece_proto_module():
    """Load the build-only protobuf bindings without adding a runtime import."""

    try:
        from sentencepiece import sentencepiece_model_pb2
    except (ImportError, ModuleNotFoundError) as exc:
        raise TokenizerExportDependencyError(
            "Lumina-Next tokenizer export requires build-time SentencePiece protobuf bindings; "
            "install both 'sentencepiece' and 'protobuf' in the builder environment"
        ) from exc
    return sentencepiece_model_pb2


def _special_piece(
    pieces: Sequence[FlatBpePiece],
    token_id: int,
    *,
    expected_type: int,
    name: str,
    required: bool,
) -> None:
    if token_id < 0:
        if required:
            raise TokenizerExportError(f"Lumina-Next tokenizer is missing its {name}")
        return
    if token_id >= len(pieces) or pieces[token_id].piece_type != expected_type:
        raise TokenizerExportError(
            f"Lumina-Next tokenizer {name} {token_id} does not reference the required piece type"
        )


def _validate_piece_inventory(
    pieces: Sequence[FlatBpePiece],
    *,
    unknown_id: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    byte_fallback: bool,
) -> None:
    if not pieces:
        raise TokenizerExportError("Lumina-Next tokenizer contains no pieces")
    if len(pieces) > _MAX_RECORDS:
        raise TokenizerExportError(
            f"Lumina-Next tokenizer exceeds the TRTMCBPE v1 limit of {_MAX_RECORDS} pieces"
        )

    seen: set[str] = set()
    unknown_count = 0
    byte_pieces: set[str] = set()
    for token_id, piece in enumerate(pieces):
        if not piece.text:
            raise TokenizerExportError(f"Lumina-Next tokenizer piece {token_id} is empty")
        if piece.text in seen:
            raise TokenizerExportError(
                f"Lumina-Next tokenizer piece {token_id} duplicates {piece.text!r}"
            )
        seen.add(piece.text)
        if not math.isfinite(piece.score):
            raise TokenizerExportError(
                f"Lumina-Next tokenizer piece {token_id} has a non-finite score"
            )
        if piece.piece_type not in _VALID_PIECE_TYPES:
            raise TokenizerExportError(
                f"Lumina-Next tokenizer piece {token_id} has unsupported type {piece.piece_type}"
            )
        if piece.piece_type == _CONTROL and token_id not in (pad_id, bos_id, eos_id):
            raise TokenizerExportError(f"unsupported Gemma control piece at id {token_id}")
        encoded = piece.text.encode("utf-8")
        if len(encoded) > 0xFFFFFFFF:
            raise TokenizerExportError(
                f"Lumina-Next tokenizer piece {token_id} exceeds the TRTMCBPE string limit"
            )
        if piece.piece_type == _UNKNOWN:
            unknown_count += 1
        elif piece.piece_type == _BYTE:
            byte_pieces.add(piece.text)

    if unknown_count != 1:
        raise TokenizerExportError(
            f"Lumina-Next tokenizer must have exactly one unknown piece, found {unknown_count}"
        )
    _special_piece(
        pieces,
        unknown_id,
        expected_type=_UNKNOWN,
        name="unknown id",
        required=True,
    )
    _special_piece(
        pieces,
        bos_id,
        expected_type=_CONTROL,
        name="BOS id",
        required=True,
    )
    _special_piece(
        pieces,
        eos_id,
        expected_type=_CONTROL,
        name="EOS id",
        required=True,
    )
    _special_piece(
        pieces,
        pad_id,
        expected_type=_CONTROL,
        name="padding id",
        required=True,
    )
    enabled_special_ids = [
        token_id for token_id in (unknown_id, bos_id, eos_id, pad_id) if token_id >= 0
    ]
    if len(enabled_special_ids) != len(set(enabled_special_ids)):
        raise TokenizerExportError("Lumina-Next tokenizer special token ids are not distinct")

    if byte_fallback:
        expected_bytes = {f"<0x{value:02X}>" for value in range(256)}
        missing = sorted(expected_bytes - byte_pieces)
        unexpected = sorted(byte_pieces - expected_bytes)
        if missing or unexpected or len(byte_pieces) != 256:
            raise TokenizerExportError(
                "Lumina-Next byte fallback table is not exact: "
                f"missing={missing[:4]}, unexpected={unexpected[:4]}"
            )
    elif byte_pieces:
        raise TokenizerExportError(
            "Lumina-Next tokenizer contains byte pieces while byte_fallback is disabled"
        )


def _flags(
    *,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
    byte_fallback: bool,
    treat_whitespace_as_suffix: bool,
) -> int:
    return (
        (_FLAG_DUMMY_PREFIX if add_dummy_prefix else 0)
        | (_FLAG_REMOVE_EXTRA_WHITESPACES if remove_extra_whitespaces else 0)
        | (_FLAG_ESCAPE_WHITESPACES if escape_whitespaces else 0)
        | (_FLAG_BYTE_FALLBACK if byte_fallback else 0)
        | (_FLAG_WHITESPACE_AS_SUFFIX if treat_whitespace_as_suffix else 0)
    )


def _serialize_asset(
    pieces: Sequence[FlatBpePiece],
    *,
    flags: int,
    unknown_id: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    normalization_rules: Sequence[tuple[str, str]] = (),
) -> bytes:
    if flags & ~_KNOWN_FLAGS:
        raise TokenizerExportError(f"TRTMCBPE flags contain unknown bits: {flags:#x}")
    if len(normalization_rules) > _MAX_RECORDS:
        raise TokenizerExportError(
            f"TRTMCBPE v1 exceeds its limit of {_MAX_RECORDS} normalization rules"
        )

    output = bytearray(ASSET_MAGIC)
    output.extend(
        _HEADER.pack(
            ASSET_VERSION,
            flags,
            unknown_id,
            bos_id,
            eos_id,
            pad_id,
            len(pieces),
            len(normalization_rules),
        )
    )
    for piece in pieces:
        encoded = piece.text.encode("utf-8")
        output.extend(_PIECE_HEADER.pack(piece.piece_type, piece.score, len(encoded)))
        output.extend(encoded)
    for source, replacement in normalization_rules:
        source_bytes = source.encode("utf-8")
        replacement_bytes = replacement.encode("utf-8")
        if not source_bytes:
            raise TokenizerExportError("TRTMCBPE normalization rule source cannot be empty")
        if len(source_bytes) > 0xFFFFFFFF or len(replacement_bytes) > 0xFFFFFFFF:
            raise TokenizerExportError("TRTMCBPE normalization rule exceeds uint32 string size")
        output.extend(_RULE_HEADER.pack(len(source_bytes), len(replacement_bytes)))
        output.extend(source_bytes)
        output.extend(replacement_bytes)
    return bytes(output)


class _AssetReader:
    def __init__(self, data: bytes) -> None:
        self._data = memoryview(data)
        self._offset = 0

    def read(self, size: int) -> bytes:
        if size < 0 or self._offset + size > len(self._data):
            raise TokenizerExportError("truncated TRTMCBPE asset")
        value = bytes(self._data[self._offset : self._offset + size])
        self._offset += size
        return value

    def unpack(self, layout: struct.Struct) -> tuple[Any, ...]:
        return layout.unpack(self.read(layout.size))

    @property
    def at_end(self) -> bool:
        return self._offset == len(self._data)


def parse_trtmcbpe_asset(data: bytes) -> FlatBpeAsset:
    """Parse and validate bytes using the C++ runtime's exact v1 layout."""

    reader = _AssetReader(data)
    if reader.read(len(ASSET_MAGIC)) != ASSET_MAGIC:
        raise TokenizerExportError("invalid TRTMCBPE asset magic")
    (
        version,
        flags,
        unknown_id,
        bos_id,
        eos_id,
        pad_id,
        piece_count,
        rule_count,
    ) = reader.unpack(_HEADER)
    if version != ASSET_VERSION:
        raise TokenizerExportError(f"unsupported TRTMCBPE asset version {version}")
    if flags & ~_KNOWN_FLAGS:
        raise TokenizerExportError(f"TRTMCBPE asset contains unknown flags {flags:#x}")
    if piece_count > _MAX_RECORDS or rule_count > _MAX_RECORDS:
        raise TokenizerExportError("TRTMCBPE asset record count exceeds its limit")

    pieces: list[FlatBpePiece] = []
    for token_id in range(piece_count):
        piece_type, score, byte_length = reader.unpack(_PIECE_HEADER)
        try:
            text = reader.read(byte_length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TokenizerExportError(f"TRTMCBPE piece {token_id} is not valid UTF-8") from exc
        pieces.append(FlatBpePiece(text=text, score=score, piece_type=piece_type))

    rules: list[tuple[str, str]] = []
    for rule_index in range(rule_count):
        source_length, replacement_length = reader.unpack(_RULE_HEADER)
        try:
            source = reader.read(source_length).decode("utf-8")
            replacement = reader.read(replacement_length).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TokenizerExportError(
                f"TRTMCBPE normalization rule {rule_index} is not valid UTF-8"
            ) from exc
        rules.append((source, replacement))
    if not reader.at_end:
        raise TokenizerExportError("TRTMCBPE asset contains trailing bytes")

    byte_fallback = bool(flags & _FLAG_BYTE_FALLBACK)
    _validate_piece_inventory(
        pieces,
        unknown_id=unknown_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        byte_fallback=byte_fallback,
    )
    if any(not source for source, _ in rules):
        raise TokenizerExportError("TRTMCBPE asset contains an empty normalization source")
    if len({source for source, _ in rules}) != len(rules):
        raise TokenizerExportError("TRTMCBPE asset contains duplicate normalization sources")

    return FlatBpeAsset(
        version=version,
        add_dummy_prefix=bool(flags & _FLAG_DUMMY_PREFIX),
        remove_extra_whitespaces=bool(flags & _FLAG_REMOVE_EXTRA_WHITESPACES),
        escape_whitespaces=bool(flags & _FLAG_ESCAPE_WHITESPACES),
        byte_fallback=byte_fallback,
        treat_whitespace_as_suffix=bool(flags & _FLAG_WHITESPACE_AS_SUFFIX),
        unknown_id=unknown_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        pieces=tuple(pieces),
        normalization_rules=tuple(rules),
    )


def convert_lumina_tokenizer_model(
    model_bytes: bytes,
) -> tuple[bytes, TokenizerExportMetadata]:
    """Convert one raw SentencePiece BPE protobuf to ``TRTMCBPE`` v1 bytes."""

    if not model_bytes:
        raise TokenizerExportError("Lumina-Next SentencePiece model is empty")
    sentencepiece_model_pb2 = _load_sentencepiece_proto_module()
    model = sentencepiece_model_pb2.ModelProto()
    try:
        model.ParseFromString(model_bytes)
    except Exception as exc:
        raise TokenizerExportError("Lumina-Next tokenizer is not a valid ModelProto") from exc

    trainer = model.trainer_spec
    bpe_model_type = int(sentencepiece_model_pb2.TrainerSpec.BPE)
    if int(trainer.model_type) != bpe_model_type:
        raise TokenizerExportError(
            "Lumina-Next requires its SentencePiece BPE model; "
            f"source model_type={int(trainer.model_type)} is not BPE ({bpe_model_type})"
        )

    normalizer = model.normalizer_spec
    if normalizer.name != "identity":
        raise TokenizerExportError(
            "TRTMCBPE v1 only supports the pinned Lumina-Next identity normalizer; "
            f"source normalizer is {normalizer.name!r}"
        )
    if normalizer.precompiled_charsmap:
        raise TokenizerExportError(
            "TRTMCBPE v1 cannot safely flatten a non-empty precompiled_charsmap; "
            "refusing to drop tokenizer normalization semantics"
        )
    if normalizer.normalization_rule_tsv:
        raise TokenizerExportError("TRTMCBPE v1 does not accept an external normalization_rule_tsv")
    if model.HasField("denormalizer_spec"):
        raise TokenizerExportError(
            "TRTMCBPE v1 does not represent a SentencePiece denormalizer_spec"
        )

    pieces = tuple(
        FlatBpePiece(
            text=piece.piece,
            score=float(piece.score),
            piece_type=int(piece.type),
        )
        for piece in model.pieces
    )
    unknown_id = int(trainer.unk_id)
    bos_id = int(trainer.bos_id)
    eos_id = int(trainer.eos_id)
    pad_id = int(trainer.pad_id)
    byte_fallback = bool(trainer.byte_fallback)
    _validate_piece_inventory(
        pieces,
        unknown_id=unknown_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        byte_fallback=byte_fallback,
    )

    add_dummy_prefix = bool(normalizer.add_dummy_prefix)
    remove_extra_whitespaces = bool(normalizer.remove_extra_whitespaces)
    escape_whitespaces = bool(normalizer.escape_whitespaces)
    treat_whitespace_as_suffix = bool(trainer.treat_whitespace_as_suffix)
    flags = _flags(
        add_dummy_prefix=add_dummy_prefix,
        remove_extra_whitespaces=remove_extra_whitespaces,
        escape_whitespaces=escape_whitespaces,
        byte_fallback=byte_fallback,
        treat_whitespace_as_suffix=treat_whitespace_as_suffix,
    )
    # The pinned tokenizer's normalizer is identity and has no rules.  Keep the
    # v1 rule count explicit so a future non-identity model cannot be mistaken
    # for an exact conversion.
    normalization_rules: tuple[tuple[str, str], ...] = ()
    asset_bytes = _serialize_asset(
        pieces,
        flags=flags,
        unknown_id=unknown_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
        normalization_rules=normalization_rules,
    )

    parsed = parse_trtmcbpe_asset(asset_bytes)
    if parsed.pieces != pieces:
        raise TokenizerExportError("TRTMCBPE serializer failed its piece round-trip check")

    type_names = {
        _NORMAL: "normal",
        _UNKNOWN: "unknown",
        _CONTROL: "control",
        _USER_DEFINED: "user_defined",
        _UNUSED: "unused",
        _BYTE: "byte",
    }
    counts = Counter(piece.piece_type for piece in pieces)
    metadata = TokenizerExportMetadata(
        schema_version=ASSET_VERSION,
        source_model_type="BPE",
        asset_size=len(asset_bytes),
        piece_count=len(pieces),
        piece_type_counts={type_names[kind]: counts.get(kind, 0) for kind in sorted(type_names)},
        normalization_name=normalizer.name,
        normalization_rule_count=0,
        add_dummy_prefix=add_dummy_prefix,
        remove_extra_whitespaces=remove_extra_whitespaces,
        escape_whitespaces=escape_whitespaces,
        byte_fallback=byte_fallback,
        treat_whitespace_as_suffix=treat_whitespace_as_suffix,
        unknown_id=unknown_id,
        bos_id=bos_id,
        eos_id=eos_id,
        pad_id=pad_id,
    )
    return asset_bytes, metadata


def _validate_fast_model(fast, pieces):
    """Check the pinned fast tokenizer's conversion from the SentencePiece inventory."""
    from .checkpoint import _matches

    model = fast["model"]
    settings = {
        "type": "BPE",
        "unk_token": "<unk>",
        "dropout": None,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": True,
        "byte_fallback": True,
        "ignore_merges": False,
    }
    if any(not _matches(model.get(key), value) for key, value in settings.items()):
        raise TokenizerExportError("unexpected fast Gemma BPE settings")
    if (
        fast["normalizer"] != {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        or fast["pre_tokenizer"] is not None
    ):
        raise TokenizerExportError("unexpected fast Gemma normalization")
    post = fast["post_processor"]
    caption_template = [
        {"SpecialToken": {"id": "<bos>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "<eos>", "type_id": 0}},
    ]
    special_tokens = {
        "<bos>": {"id": "<bos>", "ids": [2], "tokens": ["<bos>"]},
        "<eos>": {"id": "<eos>", "ids": [1], "tokens": ["<eos>"]},
    }
    if (
        post["type"] != "TemplateProcessing"
        or not _matches(post["single"], caption_template)
        or not _matches(post["special_tokens"], special_tokens)
    ):
        raise TokenizerExportError("unexpected fast Gemma caption template")

    vocab = {piece.piece: index for index, piece in enumerate(pieces)}
    scores = {piece.piece: piece.score for piece in pieces}
    # Gemma's fast conversion gives the tab byte piece its literal name.
    if "\t" not in vocab and "<0x09>" in vocab:
        vocab["\t"] = vocab.pop("<0x09>")
        scores["\t"] = scores.pop("<0x09>")
    if not _matches(model["vocab"], vocab):
        raise TokenizerExportError("fast Gemma vocabulary disagrees with the SentencePiece model")

    merges = []
    for piece, score in scores.items():
        for boundary in range(1, len(piece)):
            left, right = piece[:boundary], piece[boundary:]
            if left in vocab and right in vocab:
                priority = (-score, vocab[piece], vocab[left], vocab[right])
                merges.append((priority, left, right))
    merges.sort()
    if model["merges"] != [f"{left} {right}" for _, left, right in merges]:
        raise TokenizerExportError("fast Gemma merges disagree with the SentencePiece model")


def _added_token_ids(tokens, pieces):
    added_ids = set()
    for token in tokens:
        token_id = token["id"]
        if (
            type(token_id) is not int
            or token_id in added_ids
            or not 0 <= token_id < len(pieces)
            or token["content"] != pieces[token_id].piece
            or pieces[token_id].type not in (_CONTROL, _UNKNOWN, _USER_DEFINED)
            or (pieces[token_id].type == _CONTROL and token_id not in (0, 1, 2))
            or any(
                token[flag] is not False
                for flag in ("single_word", "lstrip", "rstrip", "normalized")
            )
        ):
            raise TokenizerExportError("unexpected Gemma added token")
        added_ids.add(token_id)
    if not {0, 1, 2, 3} <= added_ids:
        raise TokenizerExportError("missing Gemma special tokens")
    return added_ids


def _validate_fast_normalization(metadata):
    if (
        metadata.add_dummy_prefix
        or metadata.remove_extra_whitespaces
        or not metadata.escape_whitespaces
        or metadata.treat_whitespace_as_suffix
    ):
        raise TokenizerExportError("SentencePiece normalization disagrees with fast Gemma")


def tokenizer_asset(tokenizer_dir):
    """Validate the tokenizer and template expected by the Gemma encoder."""
    from .checkpoint import read_config

    config = read_config(
        tokenizer_dir / "tokenizer_config.json",
        {"add_bos_token": True, "add_eos_token": True, "padding_side": "right"},
    )
    if config.get("truncation_side", "right") != "right":
        raise TokenizerExportError("Lumina-Next requires right truncation")
    fast = read_config(tokenizer_dir / "tokenizer.json", {})
    model_bytes = (tokenizer_dir / "tokenizer.model").read_bytes()
    proto = _load_sentencepiece_proto_module()
    model = proto.ModelProto.FromString(model_bytes)
    _validate_fast_model(fast, model.pieces)
    added_ids = _added_token_ids(fast["added_tokens"], model.pieces)
    for token_id, piece in enumerate(model.pieces):
        if piece.type == _USER_DEFINED and token_id not in added_ids:
            piece.type = _NORMAL
    raw, metadata = convert_lumina_tokenizer_model(model.SerializeToString())
    _validate_fast_normalization(metadata)
    if (metadata.pad_id, metadata.eos_id, metadata.bos_id, metadata.unknown_id) != (0, 1, 2, 3):
        raise TokenizerExportError("unexpected Gemma special token IDs")
    if metadata.piece_count != 256000:
        raise TokenizerExportError("unexpected Gemma embedding vocabulary size")
    return raw
