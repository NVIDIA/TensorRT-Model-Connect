# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed graph and image profile of the supported X-CLIP checkpoint."""

import json
import math

FRAMES = 32
IMAGE = 224
PATCH = 16
PATCHES = (IMAGE // PATCH) ** 2
VISION = 768
TEXT = 512
EMBED = 512
TOKENS = 77
VOCAB = 49408
BOS = 49406
EOS = 49407
MAX_TOKENIZER_BYTES = 4 * 1024 * 1024
LAYERS = 12
PROMPT_LAYERS = 2
EPSILON = 1e-5

MODEL_CONFIG = {
    "model_type": "xclip",
    "architectures": ["XCLIPModel"],
    "projection_dim": EMBED,
    "prompt_layers": PROMPT_LAYERS,
    "prompt_num_attention_heads": 8,
    "prompt_hidden_act": "quick_gelu",
    "text_config": {
        "hidden_size": TEXT, "intermediate_size": 4 * TEXT, "num_attention_heads": 8,
        "num_hidden_layers": LAYERS, "max_position_embeddings": TOKENS, "vocab_size": VOCAB,
        "hidden_act": "quick_gelu", "layer_norm_eps": EPSILON,
    },
    "vision_config": {
        "num_frames": FRAMES, "image_size": IMAGE, "patch_size": PATCH, "num_channels": 3,
        "hidden_size": VISION, "intermediate_size": 4 * VISION, "num_attention_heads": 12,
        "num_hidden_layers": LAYERS, "hidden_act": "quick_gelu", "layer_norm_eps": EPSILON,
        "mit_hidden_size": EMBED, "mit_intermediate_size": 4 * EMBED,
        "mit_num_hidden_layers": 1, "mit_num_attention_heads": 8,
    },
}
PROCESSOR_CONFIG = {
    "do_center_crop": True, "do_normalize": True, "do_resize": True, "resample": 2, "size": IMAGE,
    "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225],
}


def _unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate X-CLIP JSON field {key}")
        fields[key] = value
    return fields


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_fields)


def _validate(actual, expected, prefix):
    if type(actual) is not type(expected):
        raise ValueError(f"invalid X-CLIP configuration {prefix}: expected {type(expected).__name__}")
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise ValueError(f"missing X-CLIP configuration {prefix}.{key}")
            _validate(actual[key], value, f"{prefix}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"invalid X-CLIP configuration {prefix}: wrong list length")
        for index, (left, right) in enumerate(zip(actual, expected, strict=True)):
            _validate(left, right, f"{prefix}[{index}]")
    elif actual != expected or (isinstance(actual, float) and not math.isfinite(actual)):
        raise ValueError(f"unsupported X-CLIP configuration {prefix}: {actual!r}")


def validate_config(model, processor):
    _validate(model, MODEL_CONFIG, "model")
    _validate(processor, PROCESSOR_CONFIG, "processor")
    for key, value in (("do_rescale", True), ("rescale_factor", 1 / 255)):
        if key in processor:
            _validate(processor[key], value, f"processor.{key}")
    if "crop_size" in processor:
        size = processor["crop_size"]
        expected = IMAGE
        if isinstance(size, dict):
            if size.keys() != {"height", "width"}:
                raise ValueError("X-CLIP processor.crop_size requires exactly height and width")
            expected = {"height": IMAGE, "width": IMAGE}
        _validate(size, expected, "processor.crop_size")


def validate_tokenizer(source):
    if not 0 < len(source) <= MAX_TOKENIZER_BYTES:
        raise ValueError("X-CLIP tokenizer has an invalid size")
    tokenizer = json.loads(source, object_pairs_hook=_unique_fields)
    _validate(tokenizer, {
        "version": "1.0",
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "NFC"},
            {"type": "Replace", "pattern": {"Regex": r"\s+"}, "content": " "},
            {"type": "Lowercase"},
        ]},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "behavior": "Removed", "invert": True, "pattern": {
                "Regex": (r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|"
                          r"[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+"),
            }},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True},
        ]},
        "post_processor": {"type": "RobertaProcessing", "cls": ["<|startoftext|>", BOS],
                           "sep": ["<|endoftext|>", EOS], "trim_offsets": False,
                           "add_prefix_space": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": "<|endoftext|>",
                  "continuing_subword_prefix": "", "end_of_word_suffix": "</w>", "fuse_unk": False},
        "added_tokens": [
            {"id": BOS, "content": "<|startoftext|>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": True, "special": True},
            {"id": EOS, "content": "<|endoftext|>", "single_word": False,
             "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
    }, "tokenizer")
    byte_level = tokenizer["pre_tokenizer"]["pretokenizers"][1]
    if byte_level.get("use_regex", True) is not True:
        raise ValueError("X-CLIP tokenizer requires the ByteLevel regex")
    for option in ("byte_fallback", "ignore_merges"):
        if tokenizer["model"].get(option, False) is not False:
            raise ValueError(f"X-CLIP tokenizer has unsupported BPE option {option}")
    validate_tokenizer_vocabulary(tokenizer["model"].get("vocab"), tokenizer["model"].get("merges"))


def byte_symbols():
    """The ByteLevel alphabet before its end-of-word suffix is applied."""
    visible = {*range(33, 127), *range(161, 173), *range(174, 256)}
    next_codepoint = 256
    for byte in range(256):
        if byte in visible:
            yield chr(byte)
        else:
            yield chr(next_codepoint)
            next_codepoint += 1


def validate_tokenizer_vocabulary(vocabulary, rules):
    if not isinstance(vocabulary, dict) or len(vocabulary) != VOCAB:
        raise ValueError("X-CLIP tokenizer has an invalid vocabulary size")
    if any(not token or len(token.encode("utf-8")) > 8192 or type(index) is not int
           or not 0 <= index < VOCAB for token, index in vocabulary.items()):
        raise ValueError("X-CLIP tokenizer has an invalid vocabulary entry")
    if len(set(vocabulary.values())) != VOCAB:
        raise ValueError("X-CLIP tokenizer repeats a vocabulary ID")
    if vocabulary.get("<|startoftext|>") != BOS or vocabulary.get("<|endoftext|>") != EOS:
        raise ValueError("X-CLIP tokenizer boundary IDs do not match the embedding table")
    if any(symbol not in vocabulary or symbol + "</w>" not in vocabulary for symbol in byte_symbols()):
        raise ValueError("X-CLIP tokenizer is missing a ByteLevel symbol")
    if not isinstance(rules, list) or len(rules) > VOCAB:
        raise ValueError("X-CLIP tokenizer has an invalid merge list")
    seen = set()
    for rule in rules:
        if not isinstance(rule, str):
            raise ValueError("X-CLIP tokenizer merge must be a string")
        left, delimiter, right = rule.partition(" ")
        if not delimiter or " " in right or not left or not right:
            raise ValueError("X-CLIP tokenizer has a malformed merge")
        if left not in vocabulary or right not in vocabulary or left + right not in vocabulary:
            raise ValueError("X-CLIP tokenizer merge references an absent vocabulary token")
        if rule in seen:
            raise ValueError("X-CLIP tokenizer repeats a merge")
        seen.add(rule)
