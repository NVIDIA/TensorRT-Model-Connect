# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile North Micro Vision's serialized ByteLevel BPE into native tables."""

import json

from .checkpoint import read_object


DIGITS = r"\d{1,3}(?=(?:\d{3})*\b)"
# Each successful match consumes a decimal digit before the boundary. Spell out
# Oniguruma's word characters because ICU's boundary also treats join controls
# as word characters and leaves out some numbers.
NATIVE_DIGITS = r"\d{1,3}(?=(?:\d{3})*(?![\p{L}\p{M}\p{N}\p{Pc}]))"
WORDS = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


MAX_TOKEN_BYTES = 2048
MAX_TABLE_BYTES = 64 << 20


def _matches_json(actual, expected):
    # Python equality coalesces bool, int and float, unlike the tokenizer schema.
    return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)


def _require_structure(root):
    if root.get("version", "1.0") != "1.0":
        raise ValueError("Cohere Compass requires tokenizer version 1.0")
    decoder = root.get("decoder")
    splits = [
        {
            "type": "Split",
            "pattern": {"Regex": expression},
            "behavior": "Isolated",
            "invert": False,
        }
        for expression in (DIGITS, WORDS)
    ]
    splits.append(
        {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        }
    )
    if (
        "normalizer" not in root
        or root["normalizer"] is not None
        or root.get("padding") is not None
        or root.get("truncation") is not None
        or not _matches_json(
            root.get("pre_tokenizer"), {"type": "Sequence", "pretokenizers": splits}
        )
        or not isinstance(decoder, dict)
        or decoder.get("type") != "ByteLevel"
    ):
        raise ValueError("unsupported Cohere Compass tokenizer preprocessing")
    model = root.get("model")
    if not isinstance(model, dict) or model.get("type") != "BPE":
        raise ValueError("Cohere Compass requires a BPE tokenizer")
    for key in (
        "dropout",
        "unk_token",
        "continuing_subword_prefix",
        "end_of_word_suffix",
    ):
        if key not in model or model[key] is not None:
            raise ValueError(f"unsupported BPE option {key}")
    for key in ("fuse_unk", "byte_fallback", "ignore_merges"):
        if model.get(key) is not False:
            raise ValueError(f"unsupported BPE option {key}")
    return model


def _byte_chars():
    extra = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174:
            yield chr(byte)
        else:
            yield chr(extra)
            extra += 1


def _base_vocabulary(vocab, limit):
    if not isinstance(vocab, dict) or not 256 <= len(vocab) <= limit:
        raise ValueError("invalid BPE vocabulary size")
    if any(not token or type(index) is not int for token, index in vocab.items()):
        raise ValueError("invalid BPE vocabulary")
    if set(vocab.values()) != set(range(len(vocab))):
        raise ValueError("base BPE token IDs must be unique and contiguous")
    byte_map = {char: byte for byte, char in enumerate(_byte_chars())}
    if not byte_map.keys() <= vocab.keys():
        raise ValueError("BPE vocabulary is missing a byte token")
    return byte_map


def _merges(raw, vocab, added):
    if not isinstance(raw, list) or len(raw) > len(vocab):
        raise ValueError("invalid BPE merges")
    result = []
    seen = set()
    for pair in raw:
        if not isinstance(pair, list) or len(pair) != 2 or any(type(t) is not str for t in pair):
            raise ValueError("invalid BPE merge")
        left, right = pair
        if any(token in added for token in (left, right, left + right)):
            raise ValueError("BPE merge cannot reference an added token")
        merge_pair = (vocab.get(left), vocab.get(right))
        combined = vocab.get(left + right)
        if None in merge_pair or combined is None or merge_pair in seen:
            raise ValueError(f"invalid or repeated BPE merge {pair!r}")
        seen.add(merge_pair)
        result.append([*merge_pair, combined])
    return result


def _added_tokens(raw, vocab, limit):
    if not isinstance(raw, list) or len(raw) > 512:
        raise ValueError("invalid tokenizer added tokens")
    added = {}
    used = set()
    for item in raw:
        flags = ("normalized", "single_word", "lstrip", "rstrip")
        if not isinstance(item, dict) or any(item.get(key) is not False for key in flags):
            raise ValueError("unsupported added-token matching flags")
        token, index, special = (item.get(key) for key in ("content", "id", "special"))
        if (
            not isinstance(token, str)
            or not 1 <= len(token) <= 128
            or type(index) is not int
            or not 0 <= index < limit
            or type(special) is not bool
            or (index < len(vocab) or token in vocab)
            and vocab.get(token) != index
        ):
            raise ValueError("invalid or repeated added token")
        if token in added and added[token] == [index, special]:
            # The reference tokenizer coalesces identical declarations.
            continue
        if token in added or index in used:
            raise ValueError("conflicting added token")
        added[token] = [index, special]
        used.add(index)
    if sorted(used - set(range(len(vocab)))) != list(
        range(len(vocab), max(len(vocab), max(used, default=-1) + 1))
    ):
        raise ValueError("added token IDs must extend the contiguous vocabulary")
    return added


def _require_bos(root, added, bos):
    post = root.get("post_processor")
    if not isinstance(post, dict) or not isinstance(post.get("special_tokens"), dict):
        raise ValueError("invalid tokenizer post-processor")
    token = "<BOS_TOKEN>"
    sequence_a = {"Sequence": {"id": "A", "type_id": 0}}
    sequence_b = {"Sequence": {"id": "B", "type_id": 1}}
    if (
        post.get("type") != "TemplateProcessing"
        or not _matches_json(post.get("single"), [sequence_a])
        or not _matches_json(post.get("pair"), [sequence_a, sequence_b])
        or post["special_tokens"]
        or added.get(token) != [bos, True]
    ):
        raise ValueError("expected identity tokenization with the declared BOS available")


def _require_chat_tokens(added, cfg):
    media_and_terminator = {
        "<|END_OF_TURN_TOKEN|>": cfg.text.eos_token_id,
        "<|VISION_START|>": cfg.vision_start_token_id,
        "<|VISION_END|>": cfg.vision_end_token_id,
        "<|IMAGE_PAD|>": cfg.image_token_id,
    }
    for token, token_id in media_and_terminator.items():
        if added.get(token) != [token_id, True]:
            raise ValueError(f"tokenizer must map {token} to the configured special token")
    for token in ("<|START_OF_TURN_TOKEN|>", "<|USER_TOKEN|>", "<|CHATBOT_TOKEN|>"):
        if token not in added or added[token][1]:
            raise ValueError(f"tokenizer must provide {token} as an added chat token")


def load_tokenizer(path, cfg):
    root = read_object(path)
    model = _require_structure(root)
    vocab = model.get("vocab")
    byte_map = _base_vocabulary(vocab, cfg.text.vocab_size)
    added = _added_tokens(root.get("added_tokens"), vocab, cfg.text.vocab_size)
    if byte_map.keys() & added.keys():
        raise ValueError("an added token cannot replace a base byte token")
    merges = _merges(model.get("merges"), vocab, added)
    _require_bos(root, added, cfg.text.bos_token_id)
    _require_chat_tokens(added, cfg)
    by_id = [[] for _ in range(len(vocab))]
    for token, index in vocab.items():
        if token in added:
            continue
        if len(token) > MAX_TOKEN_BYTES:
            raise ValueError(f"BPE token exceeds {MAX_TOKEN_BYTES} decoded bytes")
        try:
            by_id[index] = [byte_map[letter] for letter in token]
        except KeyError as error:
            raise ValueError(f"invalid byte-level vocabulary entry {token!r}") from error
    tables = json.dumps(
        {
            "bytes": [vocab[char] for char in byte_map],
            "decode": by_id,
            "merge": merges,
            "added": [[text, index, special] for text, (index, special) in added.items()],
            "split": [NATIVE_DIGITS, WORDS],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(tables) > MAX_TABLE_BYTES:
        raise ValueError("native tokenizer tables exceed 64 MiB")
    return tables
