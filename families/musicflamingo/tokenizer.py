# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the checkpoint tokenizer and generation stop tokens."""

from pathlib import Path

from .config import MusicFlamingoConfig, load_json


_REQUIRED_TOKENS = ("<sound>", "<|sound_bos|>", "<|sound_eos|>", "<|im_start|>", "<|im_end|>")
_SPLIT_PATTERN = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)
_DIRECT_BYTES = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
_BYTE_ALPHABET = {chr(value) for value in _DIRECT_BYTES} | {
    chr(256 + index) for index in range(256 - len(_DIRECT_BYTES))
}


def _validate_merges(merges, vocab: dict) -> None:
    if not isinstance(merges, list):
        raise ValueError("tokenizer BPE merges must be a list")
    strings = bool(merges) and isinstance(merges[0], str)
    seen = set()
    for entry in merges:
        if strings and isinstance(entry, str):
            if entry.startswith("#version"):
                continue
            parts = entry.split(" ")
        elif not strings and isinstance(entry, list):
            parts = entry
        else:
            raise ValueError("tokenizer BPE merges mix two formats")
        if (len(parts) != 2 or any(not isinstance(token, str) or token not in vocab for token in parts)
                or "".join(parts) not in vocab or tuple(parts) in seen):
            raise ValueError(f"invalid or repeated tokenizer BPE merge {entry!r}")
        seen.add(tuple(parts))


def _validate_layout(tokenizer: dict, vocab_limit: int) -> dict:
    if tokenizer.get("version") != "1.0" or tokenizer.get("normalizer") != {"type": "NFC"}:
        raise ValueError("Music Flamingo tokenizer requires version 1.0 with NFC normalization")
    expected = {
        "type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": _SPLIT_PATTERN}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ],
    }
    if tokenizer.get("pre_tokenizer") != expected:
        raise ValueError("unsupported Music Flamingo tokenizer pre-tokenizer")
    if any(tokenizer.get(key) is not None for key in ("truncation", "padding")):
        raise ValueError("Music Flamingo tokenizer cannot truncate or pad text")
    decoder = tokenizer.get("decoder")
    post_processor = tokenizer.get("post_processor")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("Music Flamingo tokenizer needs a ByteLevel decoder")
    if post_processor is not None and (
        not isinstance(post_processor, dict) or post_processor.get("type") != "ByteLevel"
    ):
        raise ValueError("Music Flamingo tokenizer cannot insert post-processing tokens")
    model = tokenizer.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("Music Flamingo tokenizer needs a BPE model")
    if (any(model.get(flag) is not None and model[flag] is not False for flag in ("byte_fallback", "ignore_merges", "fuse_unk"))
            or any(model.get(field) is not None for field in ("unk_token", "dropout"))
            or any(model.get(field) not in (None, "")
                   for field in ("continuing_subword_prefix", "end_of_word_suffix"))):
        raise ValueError("unsupported tokenizer BPE options")
    vocab = model.get("vocab")
    if (
        not isinstance(vocab, dict)
        or len(vocab) > vocab_limit
        or any(not token or type(index) is not int for token, index in vocab.items())
        or set(vocab.values()) != set(range(len(vocab)))
        or not _BYTE_ALPHABET <= vocab.keys()
    ):
        raise ValueError("Music Flamingo tokenizer needs contiguous IDs and the complete ByteLevel alphabet")
    _validate_merges(model.get("merges"), vocab)
    return vocab


def _validate_added(record: dict, vocab_limit: int) -> None:
    if not isinstance(record, dict):
        raise ValueError("an added token entry must be an object")
    token_id = record.get("id")
    token = record.get("content")
    if (type(token_id) is not int or not 0 <= token_id < vocab_limit
            or not isinstance(token, str) or not token
            or any(record.get(option, False) is not False
                   for option in ("lstrip", "rstrip", "single_word", "normalized"))
            or type(record.get("special")) is not bool):
        raise ValueError(f"invalid Music Flamingo added token {token!r}")


def tokenizer_assets(model_dir: Path, config: MusicFlamingoConfig) -> tuple[dict, list[int]]:
    def read(name: str) -> dict:
        data = load_json((model_dir / name).read_bytes(), name)
        if not isinstance(data, dict):
            raise ValueError(f"{name} must be a JSON object")
        return data

    tokenizer = read("tokenizer.json")
    vocab = _validate_layout(tokenizer, config.text.vocab_size)
    added = tokenizer.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("tokenizer.json added_tokens must be an array")
    for record in added:
        _validate_added(record, config.text.vocab_size)
    existing = {record["id"]: record for record in added}
    if len(existing) != len(added):
        raise ValueError("tokenizer.json repeats an added token ID")
    by_text = {entry["content"]: index for index, entry in existing.items()}
    if (len(by_text) != len(existing) or by_text.get("<sound>") != config.audio_token_id
            or by_text.get("<|sound_bos|>") != config.audio_bos_token_id
            or by_text.get("<|sound_eos|>") != config.audio_eos_token_id
            or any(token not in by_text or not existing[by_text[token]]["special"]
                   for token in _REQUIRED_TOKENS)):
        raise ValueError("added token inventory differs from the audio placeholder configuration")
    next_id = len(vocab)
    tokenizer["added_tokens"] = []
    for index, record in sorted(existing.items()):
        expected = vocab.get(record["content"])
        if expected is None:
            expected = next_id
            next_id += 1
        if index != expected:
            raise ValueError(f"tokenizer assigns a different ID to {record['content']!r}")
        tokenizer["added_tokens"].append(record)

    stops = read("generation_config.json")["eos_token_id"]
    if type(stops) is int:
        stops = [stops]
    if (not isinstance(stops, list) or not 1 <= len(stops) <= 16 or
            any(type(index) is not int or not 0 <= index < next_id or index == config.audio_token_id
                for index in stops) or
            len(set(stops)) != len(stops)):
        raise ValueError("generation_config EOS IDs must be distinct vocabulary tokens")
    return tokenizer, stops
