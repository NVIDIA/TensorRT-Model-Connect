# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate tokenizer.json and export the vocabulary consumed by the native Unigram tokenizer."""

import json
import math

from tokenizers import Tokenizer

from .config import read_json

MAX_ASSET_BYTES = 64 * 1024**2

_SPACE = "\u2581"
_NORMALIZER = {
    "type": "Sequence",
    "normalizers": [
        {"type": "Prepend", "prepend": _SPACE},
        {"type": "Replace", "pattern": {"String": " "}, "content": _SPACE},
    ],
}
_DECODER = {
    "type": "Sequence",
    "decoders": [
        {"type": "Replace", "pattern": {"String": _SPACE}, "content": " "},
        {"type": "ByteFallback"},
        {"type": "Fuse"},
        {"type": "Strip", "content": " ", "start": 1, "stop": 0},
    ],
}


def tokenizer_asset(path, config):
    raw = read_json(path)
    if raw.get("version") != "1.0":
        raise ValueError("Unsupported Fuyu tokenizer version")
    try:
        Tokenizer.from_file(str(path))
    except Exception as error:
        raise ValueError("Invalid Fuyu tokenizer schema") from error
    if (
        raw.get("normalizer") != _NORMALIZER
        or raw.get("decoder") != _DECODER
        or raw.get("pre_tokenizer") is not None
        or raw.get("truncation") is not None
        or raw.get("padding") is not None
    ):
        raise ValueError("Unsupported Fuyu tokenizer pipeline")
    processor = raw.get("post_processor")
    if processor is not None:
        # FuyuProcessor encodes a single string without added special tokens.
        # Its template may add special tokens, but must preserve the sequence.
        if not isinstance(processor, dict) or processor.get("type") != "TemplateProcessing":
            raise ValueError("Unsupported Fuyu tokenizer post-processor")
        single = processor.get("single")
        sequence = [item for item in single if "SpecialToken" not in item] if isinstance(single, list) else None
        if sequence != [{"Sequence": {"id": "A", "type_id": 0}}]:
            raise ValueError("Unsupported Fuyu tokenizer post-processor sequence")
    model = raw.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "Unigram"
        or model.get("byte_fallback") is not True
        or type(model.get("unk_id")) is not int
        or model["unk_id"] != 0
    ):
        raise ValueError("Fuyu requires Unigram byte fallback with unknown id 0")
    vocab = model.get("vocab")
    if not isinstance(vocab, list) or len(vocab) != config.vocab:
        raise ValueError("Fuyu tokenizer vocabulary must match the model embedding table")
    ids = {}
    for index, entry in enumerate(vocab):
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError(f"Invalid Fuyu vocabulary entry at id {index}")
        token, score = entry
        if (
            not isinstance(token, str)
            or not token
            or len(token.encode("utf-8")) > 256
            or token in ids
            or type(score) not in (int, float)
            or not -1e6 <= score <= 1e6
            or not math.isfinite(score)
        ):
            raise ValueError(f"Invalid Fuyu vocabulary entry at id {index}")
        ids[token] = index

    special = []
    added = raw.get("added_tokens")
    if not isinstance(added, list) or len(added) != 2:
        raise ValueError("Invalid Fuyu added tokens")
    for entry in added:
        if not isinstance(entry, dict) or entry.get("content") not in ("<unk>", "|ENDOFTEXT|"):
            raise ValueError("Invalid Fuyu added token")
        token_id = ids.get(entry["content"])
        if (
            token_id is None
            or type(entry.get("id")) is not int
            or entry["id"] != token_id
            or entry.get("special") is not True
            or any(entry.get(key) is not False for key in ("lstrip", "rstrip", "normalized", "single_word"))
        ):
            raise ValueError("Invalid Fuyu added token behavior")
        special.append(token_id)
    if (
        ids.get("<unk>") != 0
        or ids.get("<s>") != config.bos
        or ids.get("|SPEAKER|") != config.image_id
        or ids.get("|ENDOFTEXT|") != config.eos
        or sorted(special) != [0, config.eos]
        or _SPACE not in ids
        or "|NEWLINE|" not in ids
        or any(f"<0x{byte:02X}>" not in ids for byte in range(256))
    ):
        raise ValueError("Fuyu tokenizer markers disagree with the model configuration")
    asset = json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(asset) > MAX_ASSET_BYTES:
        raise ValueError("Fuyu tokenizer asset exceeds the native size limit")
    return asset, ids["|NEWLINE|"], ids["<0x04>"]
