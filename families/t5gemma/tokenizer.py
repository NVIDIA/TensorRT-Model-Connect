# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the tokenizer profile before building either TensorRT engine."""

from tokenizers import Tokenizer

from .config import parse_json_object


_SPACE = "▁"
_PIPELINE = {
    "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": _SPACE},
    "pre_tokenizer": {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": False,
    },
    "decoder": {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": _SPACE}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
        ],
    },
    "truncation": None,
    "padding": None,
}
_MODEL_FIELDS = {
    "type": "BPE",
    "byte_fallback": True,
    "dropout": None,
    "continuing_subword_prefix": None,
    "end_of_word_suffix": None,
}
_ADDED_FLAGS = ("single_word", "lstrip", "rstrip", "normalized")


def _validate_pipeline(data):
    if any(key not in data or data[key] != expected for key, expected in _PIPELINE.items()):
        raise ValueError("Unsupported T5Gemma tokenizer processing")
    post = data.get("post_processor")
    if (
        not isinstance(post, dict)
        or post.get("type") != "TemplateProcessing"
        or post.get("single") != [{"Sequence": {"id": "A", "type_id": 0}}]
    ):
        raise ValueError("Unsupported T5Gemma post-processor")


def _validate_model(data, vocab_size):
    model = data.get("model")
    if (
        not isinstance(model, dict)
        or any(key not in model or model[key] != value for key, value in _MODEL_FIELDS.items())
        or model.get("ignore_merges", False) is not False
    ):
        raise ValueError("Unsupported T5Gemma BPE model")
    vocab = model.get("vocab")
    if (
        not isinstance(vocab, dict)
        or len(vocab) != vocab_size
        or any(
            not token or type(id_) is not int or not 0 <= id_ < vocab_size
            for token, id_ in vocab.items()
        )
        or len(set(vocab.values())) != vocab_size
    ):
        raise ValueError("T5Gemma tokenizer vocabulary does not match the model")
    for byte in range(256):
        if f"<0x{byte:02X}>" not in vocab and (byte >= 128 or chr(byte) not in vocab):
            raise ValueError("Incomplete T5Gemma byte-fallback vocabulary")
    _validate_merges(model.get("merges"), vocab)
    return vocab


def _validate_merges(merges, vocab):
    if not isinstance(merges, list):
        raise ValueError("T5Gemma BPE merges must be token pairs")
    seen = set()
    for pair in merges:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(part, str) for part in pair)
        ):
            raise ValueError("T5Gemma BPE merges must be token pairs")
        left, right = pair
        if left not in vocab or right not in vocab or left + right not in vocab:
            raise ValueError("T5Gemma BPE merge refers to an unknown token")
        if (left, right) in seen:
            raise ValueError("Duplicate T5Gemma BPE merge")
        seen.add((left, right))


def _validate_added(data, vocab):
    tokens = data.get("added_tokens")
    if not isinstance(tokens, list):
        raise ValueError("T5Gemma tokenizer requires an added_tokens list")
    for token in tokens:
        if (
            not isinstance(token, dict)
            or any(token.get(flag) is not False for flag in _ADDED_FLAGS)
            or type(token.get("special")) is not bool
            or type(token.get("id")) is not int
            or not isinstance(token.get("content"), str)
            or vocab.get(token["content"]) != token["id"]
        ):
            raise ValueError("Unsupported T5Gemma added token")


def checked_tokenizer_bytes(path, vocab_size):
    raw = path.read_bytes()
    data = parse_json_object(raw)
    _validate_pipeline(data)
    vocab = _validate_model(data, vocab_size)
    _validate_added(data, vocab)
    if Tokenizer.from_str(raw.decode("utf-8")).get_vocab_size() != vocab_size:
        raise ValueError("T5Gemma tokenizer vocabulary size does not match the model")
    return raw
