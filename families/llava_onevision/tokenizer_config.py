# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-time contract for the family-owned native Qwen2 tokenizer."""

from .config import parse_json

_QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
_MODEL_OPTIONS = {
    "type": "BPE", "dropout": None, "unk_token": None, "byte_fallback": False,
    "ignore_merges": False, "fuse_unk": False, "continuing_subword_prefix": "", "end_of_word_suffix": "",
}


def _check_options(document, expected, label):
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a JSON object")
    for name, value in expected.items():
        if name not in document or type(document[name]) is not type(value) or document[name] != value:
            raise ValueError(f"{label} has unsupported {name}")


def _check_vocabulary(vocab, limit):
    if not isinstance(vocab, dict) or not 1 <= len(vocab) <= limit:
        raise ValueError("Invalid tokenizer base vocabulary size")
    ids = set()
    for token, index in vocab.items():
        if not token or type(index) is not int or not 0 <= index < len(vocab) or index in ids:
            raise ValueError("Invalid or duplicate tokenizer base vocabulary id")
        ids.add(index)
    extra = 256
    for byte in range(256):
        literal = 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174
        if chr(byte if literal else extra) not in vocab:
            raise ValueError("Tokenizer must include all 256 byte tokens")
        extra += not literal


def _check_merges(merges, vocab):
    if not isinstance(merges, list) or len(merges) > len(vocab) + 1:
        raise ValueError("Invalid tokenizer merges list")
    seen = set()
    for merge in merges:
        if not isinstance(merge, str):
            raise ValueError("Tokenizer requires string merges")
        if merge.startswith("#version"):
            continue
        parts = merge.split(" ")
        if len(parts) != 2 or not all(parts) or merge in seen:
            raise ValueError("Malformed or duplicate BPE merge")
        left, right = parts
        if left not in vocab or right not in vocab or left + right not in vocab:
            raise ValueError("Tokenizer BPE merge outside the vocabulary")
        seen.add(merge)


def validate_tokenizer(serialized, model):
    document = parse_json(serialized, "tokenizer.json")
    _check_options(document, {"version": "1.0", "truncation": None}, "Tokenizer document")
    _check_options(document.get("normalizer"), {"type": "NFC"}, "Tokenizer normalizer")
    if document["normalizer"] != {"type": "NFC"}:
        raise ValueError("The tokenizer needs the NFC normalizer")
    if "padding" not in document:
        raise ValueError("Tokenizer padding must be declared")
    if document["padding"] is not None:
        _check_options(document["padding"], {"strategy": "BatchLongest", "pad_to_multiple_of": None},
                       "Tokenizer padding")
    for section in ("decoder", "post_processor"):
        _check_options(document.get(section), _BYTE_LEVEL, f"Tokenizer {section}")
        if document[section] != _BYTE_LEVEL:
            raise ValueError(f"Unexpected tokenizer {section} fields")
    pre = document.get("pre_tokenizer")
    _check_options(pre, {"type": "Sequence"}, "Pre-tokenizer")
    expected = [
        {"type": "Split", "behavior": "Isolated", "invert": False, "pattern": {"Regex": _QWEN_SPLIT}},
        _BYTE_LEVEL,
    ]
    parts = pre.get("pretokenizers")
    if parts != expected:
        raise ValueError("The tokenizer needs the pinned Qwen2 Split and ByteLevel pipeline")
    for part, spec in zip(parts, expected, strict=True):
        _check_options(part, spec, "Pre-tokenizer step")

    bpe = document.get("model")
    _check_options(bpe, _MODEL_OPTIONS, "Tokenizer BPE model")
    vocab = bpe.get("vocab")
    limit = model.text.vocab_size
    _check_vocabulary(vocab, limit)
    _check_merges(bpe.get("merges"), vocab)
    added = document.get("added_tokens")
    if not isinstance(added, list) or len(vocab) + len(added) > limit:
        raise ValueError("Invalid tokenizer added-token count")
    literals = {}
    flags = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    for index, item in enumerate(added, start=len(vocab)):
        _check_options(item, {**flags, "id": index}, "Tokenizer added token")
        token = item.get("content")
        if not isinstance(token, str) or not token or token in vocab or token in literals:
            raise ValueError("Empty or duplicate tokenizer added token")
        literals[token] = index
    for token, expected_id in (
        ("<image>", model.image_token_id), ("<video>", model.video_token_id),
        ("<|im_end|>", model.eos_token_id),
    ):
        if literals.get(token) != expected_id:
            raise ValueError(f"Tokenizer id for {token} conflicts with checkpoint metadata")
    if "<|im_start|>" not in literals:
        raise ValueError("Tokenizer lacks the <|im_start|> chat marker")
