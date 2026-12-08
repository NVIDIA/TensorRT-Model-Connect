# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate Zaya's byte-fallback BPE tokenizer.json and compile native tables."""

import json

from .config import read_object


SPACE_MARK = "\u2581"
MAX_TOKEN_BYTES = 2048
MAX_ADDED_TOKENS = 16384
MAX_TABLE_BYTES = 64 << 20


def _matches_json(actual, expected) -> bool:
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _require_structure(root: dict) -> dict:
    if root.get("version", "1.0") != "1.0":
        raise ValueError("Zaya requires tokenizer version 1.0")
    if root.get("padding") is not None or root.get("truncation") is not None:
        raise ValueError("Zaya tokenizer does not support padding or truncation")

    expected_normalizer = {
        "type": "Replace",
        "pattern": {"String": " "},
        "content": SPACE_MARK,
    }
    if not _matches_json(root.get("normalizer"), expected_normalizer):
        raise ValueError("Zaya requires Replace(' ' -> U+2581) normalizer")

    expected_pre = {
        "type": "Split",
        "pattern": {"String": " "},
        "behavior": "MergedWithPrevious",
        "invert": False,
    }
    pre = root.get("pre_tokenizer")
    if pre is not None and not _matches_json(pre, expected_pre):
        raise ValueError("unsupported Zaya pre_tokenizer configuration")

    expected_decoder = {
        "type": "Sequence",
        "decoders": [
            {"type": "Replace", "pattern": {"String": SPACE_MARK}, "content": " "},
            {"type": "ByteFallback"},
            {"type": "Fuse"},
        ],
    }
    if not _matches_json(root.get("decoder"), expected_decoder):
        raise ValueError("unsupported Zaya decoder configuration")

    model = root.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("Zaya requires a BPE tokenizer model")
    for key in ("dropout", "continuing_subword_prefix", "end_of_word_suffix"):
        if key not in model or model[key] is not None:
            raise ValueError(f"unsupported BPE option {key!r}")
    if model.get("byte_fallback") is not True:
        raise ValueError("Zaya BPE tokenizer requires byte_fallback=True")
    if model.get("ignore_merges") is not False:
        raise ValueError("Zaya BPE tokenizer requires ignore_merges=False")
    if type(model.get("fuse_unk")) is not bool:
        raise ValueError("Zaya BPE tokenizer requires boolean fuse_unk")
    unk = model.get("unk_token")
    if unk is not None and (type(unk) is not str or not unk):
        raise ValueError("invalid BPE unk_token")
    return model


def _base_vocabulary(vocab, limit: int) -> tuple[list[str], list[int]]:
    if not isinstance(vocab, dict) or not 256 <= len(vocab) <= limit:
        raise ValueError("invalid BPE vocabulary size")
    tokens = [""] * len(vocab)
    for token, index in vocab.items():
        if (
            type(token) is not str
            or not token
            or len(token.encode("utf-8")) > MAX_TOKEN_BYTES
            or type(index) is not int
            or not 0 <= index < len(vocab)
            or tokens[index]
        ):
            raise ValueError("base BPE token IDs must be unique, contiguous, and non-empty")
        tokens[index] = token
    byte_ids: list[int] = []
    for byte in range(256):
        name = f"<0x{byte:02X}>"
        if name not in vocab:
            raise ValueError(f"BPE vocabulary is missing byte-fallback token {name}")
        byte_ids.append(vocab[name])
    return tokens, byte_ids


def _added_tokens(raw, vocab: dict, tokens: list[str], limit: int) -> tuple[list, set[str]]:
    if not isinstance(raw, list) or len(raw) > MAX_ADDED_TOKENS:
        raise ValueError("invalid tokenizer added_tokens")
    byte_names = {f"<0x{b:02X}>" for b in range(256)}
    seen_content: dict[str, tuple[int, bool, bool]] = {}
    seen_raw_keys: set[str] = set()
    seen_norm_keys: set[str] = set()
    used_ids: set[int] = set()
    extra_tokens: dict[int, str] = {}
    special_names: set[str] = set()
    compiled: list[list] = []

    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid added token entry")
        for flag in ("single_word", "lstrip", "rstrip"):
            if item.get(flag) is not False:
                raise ValueError(f"unsupported added-token flag {flag!r}")
        content = item.get("content")
        index = item.get("id")
        special = item.get("special")
        normalized = item.get("normalized")
        if (
            type(content) is not str
            or not content
            or len(content.encode("utf-8")) > MAX_TOKEN_BYTES
            or type(index) is not int
            or not 0 <= index < limit
            or type(special) is not bool
            or type(normalized) is not bool
        ):
            raise ValueError("invalid added token field")
        emitted = content.replace(" ", SPACE_MARK) if normalized else content
        if len(emitted.encode("utf-8")) > MAX_TOKEN_BYTES:
            raise ValueError("normalized added token exceeds maximum byte length")
        if content in byte_names:
            raise ValueError("an added token cannot replace a byte-fallback token")
        if index < len(vocab) or content in vocab:
            if vocab.get(content) != index:
                raise ValueError("added token conflicts with base vocabulary")
        else:
            if index in extra_tokens and extra_tokens[index] != content:
                raise ValueError("conflicting extra added token ID")
            extra_tokens[index] = content

        entry = (index, special, normalized)
        if content in seen_content or index in used_ids:
            raise ValueError(f"duplicate added token {content!r} (id={index})")
        key_set = seen_norm_keys if normalized else seen_raw_keys
        if emitted in key_set:
            raise ValueError(f"colliding added token key after normalization: {emitted!r}")
        key_set.add(emitted)
        seen_content[content] = entry
        used_ids.add(index)
        if special:
            special_names.add(content)
        compiled.append([emitted, index, special, normalized])

    if extra_tokens:
        expected_extra = list(range(len(vocab), len(vocab) + len(extra_tokens)))
        if sorted(extra_tokens) != expected_extra:
            raise ValueError("extra added token IDs must extend the contiguous vocabulary")
        for idx in expected_extra:
            tokens.append(extra_tokens[idx])

    return compiled, special_names


def _merges(raw, vocab: dict, special_names: set[str]) -> list[list[int]]:
    if not isinstance(raw, list):
        raise ValueError("BPE merges must be a list")
    result: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for pair in raw:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(t) is not str for t in pair):
            raise ValueError("each BPE merge must be a two-string pair")
        left, right = pair
        combined = left + right
        if left in special_names or right in special_names or combined in special_names:
            raise ValueError(f"BPE merge cannot reference a special token: {pair!r}")
        a = vocab.get(left)
        b = vocab.get(right)
        c = vocab.get(combined)
        if a is None or b is None or c is None or (a, b) in seen:
            raise ValueError(f"invalid or repeated BPE merge {pair!r}")
        seen.add((a, b))
        result.append([a, b, c])
    return result


def _validate_template_items(items, specials: dict, name: str) -> None:
    if not isinstance(items, list) or not items:
        raise ValueError(f"tokenizer post_processor.{name} must be a non-empty list")
    for item in items:
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(
                f"tokenizer post_processor.{name} entry must hold exactly one operation"
            )
        op, body = next(iter(item.items()))
        if op not in ("SpecialToken", "Sequence") or not isinstance(body, dict):
            raise ValueError(f"unsupported tokenizer post_processor.{name} operation {op!r}")
        if (
            type(body.get("id")) is not str
            or not body["id"]
            or type(body.get("type_id")) is not int
            or not 0 <= body["type_id"] <= 255
        ):
            raise ValueError(f"invalid tokenizer post_processor.{name} operation payload")
        if op == "Sequence" and body["id"] not in ("A", "B"):
            raise ValueError(f"tokenizer post_processor.{name} sequence id must be 'A' or 'B'")
        if op == "SpecialToken" and body["id"] not in specials:
            raise ValueError(f"tokenizer post_processor.{name} references unknown special token")


def _validate_special_tokens_map(specials: dict, tokens: list[str]) -> None:
    for key, entry in specials.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise ValueError("invalid tokenizer post_processor special_tokens entry")
        ids = entry.get("ids")
        toks = entry.get("tokens")
        if (
            entry.get("id") != key
            or not isinstance(ids, list)
            or not ids
            or not isinstance(toks, list)
            or len(toks) != len(ids)
            or any(type(i) is not int or not 0 <= i < len(tokens) for i in ids)
            or any(type(t) is not str or tokens[i] != t for i, t in zip(ids, toks, strict=True))
        ):
            raise ValueError(f"invalid tokenizer post_processor special_tokens[{key!r}]")


def _validate_special_ids(root: dict, tokens: list[str], cfg) -> None:
    if cfg.bos_token_id >= len(tokens) or cfg.eos_token_id >= len(tokens):
        raise ValueError("BOS or EOS token ID is outside the tokenizer vocabulary")
    post = root.get("post_processor")
    if not isinstance(post, dict) or post.get("type") != "TemplateProcessing":
        raise ValueError("Zaya requires a TemplateProcessing tokenizer post_processor")
    specials = post.get("special_tokens")
    if not isinstance(specials, dict):
        raise ValueError("invalid tokenizer post_processor special_tokens")
    _validate_special_tokens_map(specials, tokens)
    if "pair" in post and post["pair"] is not None:
        _validate_template_items(post["pair"], specials, "pair")
    bos_text = tokens[cfg.bos_token_id]
    eos_text = tokens[cfg.eos_token_id]
    bos_only_template = [
        {"SpecialToken": {"id": bos_text, "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
    ]
    bos_eos_template = [
        {"SpecialToken": {"id": bos_text, "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": eos_text, "type_id": 0}},
    ]
    single = post.get("single")
    expected_bos = {"id": bos_text, "ids": [cfg.bos_token_id], "tokens": [bos_text]}
    if _matches_json(single, bos_only_template):
        if not _matches_json(specials.get(bos_text), expected_bos):
            raise ValueError("post_processor BOS token ID disagrees with config.json")
    elif _matches_json(single, bos_eos_template):
        expected_eos = {"id": eos_text, "ids": [cfg.eos_token_id], "tokens": [eos_text]}
        if not _matches_json(specials.get(bos_text), expected_bos):
            raise ValueError("post_processor BOS token ID disagrees with config.json")
        if not _matches_json(specials.get(eos_text), expected_eos):
            raise ValueError("post_processor EOS token ID disagrees with config.json")
    else:
        raise ValueError("tokenizer single-sequence template must prepend the declared BOS token")


def load_tokenizer(path, cfg) -> bytes:
    root = read_object(path)
    model = _require_structure(root)
    vocab = model.get("vocab")
    tokens, byte_ids = _base_vocabulary(vocab, cfg.vocab_size)
    if model.get("unk_token") is not None and model["unk_token"] not in vocab:
        raise ValueError("BPE unk_token is missing from vocabulary")
    added, special_names = _added_tokens(root.get("added_tokens"), vocab, tokens, cfg.vocab_size)
    merges = _merges(model.get("merges"), vocab, special_names)
    _validate_special_ids(root, tokens, cfg)
    tables = json.dumps(
        {
            "base_vocab_size": len(vocab),
            "tokens": tokens,
            "bytes": byte_ids,
            "merges": merges,
            "added": added,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(tables) > MAX_TABLE_BYTES:
        raise ValueError("native tokenizer tables exceed 64 MiB")
    return tables
