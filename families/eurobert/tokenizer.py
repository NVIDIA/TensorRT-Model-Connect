# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the tokenizer contract before the engine build starts."""

from __future__ import annotations

import json
from pathlib import Path

_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_EOS = "<|end_of_text|>"


def load_tokenizer(path: Path, vocab_size: int) -> bytes:
    from tokenizers import Tokenizer

    payload = path.read_bytes()
    try:
        raw = json.loads(payload)
        model = raw["model"]
        # HF validates the BPE format. Check the subset the native implementation accepts.
        tokenizer = Tokenizer.from_str(payload.decode("utf-8"))
        pre = raw["pre_tokenizer"]
        split, byte_level = pre["pretokenizers"]
        if (
            raw.get("version") != "1.0"
            or raw.get("normalizer") is not None
            or pre["type"] != "Sequence"
            or split
            != {
                "type": "Split",
                "pattern": {"Regex": _SPLIT},
                "behavior": "Isolated",
                "invert": False,
            }
            or byte_level.get("type") != "ByteLevel"
            or byte_level.get("add_prefix_space") is not False
            or byte_level.get("use_regex") is not False
        ):
            raise ValueError("expected EuroBERT's byte-level split rule")
        post = raw["post_processor"]
        byte_post, template = post["processors"]
        if (
            post["type"] != "Sequence"
            or byte_post["type"] != "ByteLevel"
            or template["type"] != "TemplateProcessing"
            or template["single"]
            != [
                {"Sequence": {"id": "A", "type_id": 0}},
                {"SpecialToken": {"id": _EOS, "type_id": 0}},
            ]
        ):
            raise ValueError("expected one appended EOS")
        if any(not token or "\0" in token for token in model["vocab"]):
            raise ValueError("invalid base vocabulary entry")
        ids = model["vocab"].values()
        if any(type(index) is not int for index in ids) or set(ids) != set(range(len(ids))):
            raise ValueError("base vocabulary IDs must be unique and contiguous")
        merges = model["merges"]
        if any(not isinstance(merge, list) or len(merge) != 2 for merge in merges):
            raise ValueError("expected an array of BPE merge pairs")
        if len({tuple(merge) for merge in merges}) != len(merges):
            raise ValueError("duplicate BPE merge rule")
        if (
            model["type"] != "BPE"
            or model.get("ignore_merges") is not True
            or any(model.get(key) is not None for key in ("dropout", "unk_token"))
            or any(
                model.get(key)
                for key in (
                    "byte_fallback",
                    "fuse_unk",
                    "continuing_subword_prefix",
                    "end_of_word_suffix",
                )
            )
        ):
            raise ValueError("expected deterministic byte-level BPE")
        added = raw["added_tokens"]
        if (
            tokenizer.get_vocab_size() > vocab_size
            or any(tokenizer.token_to_id(entry["content"]) != entry["id"] for entry in added)
            or any(
                not entry["content"]
                or any(entry.get(key) for key in ("rstrip", "normalized", "single_word"))
                for entry in added
            )
            or len({entry["content"] for entry in added}) != len(added)
        ):
            raise ValueError("invalid EuroBERT added tokens or embedding bounds")
        eos = tokenizer.token_to_id(_EOS)
        if not any(entry["id"] == eos and entry["content"] == _EOS for entry in added) or (
            template["special_tokens"][_EOS] != {"id": _EOS, "tokens": [_EOS], "ids": [eos]}
        ):
            raise ValueError("EOS is missing or inconsistent")
        if any(token not in model["vocab"] for token in _byte_symbols()):
            raise ValueError("a byte-level symbol is missing from the vocabulary")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid EuroBERT tokenizer: {error}") from error
    return payload


def _byte_symbols() -> set[str]:
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    others = 256
    symbols = {chr(byte) for byte in direct}
    for byte in range(256):
        if byte not in direct:
            symbols.add(chr(others))
            others += 1
    return symbols
