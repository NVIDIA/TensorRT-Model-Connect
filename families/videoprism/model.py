# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build VideoPrism LvT base TensorRT engines and package the tokenizer."""

import base64
import binascii
import json
import math
import struct

from . import contract as c

MAX_CONFIG_BYTES = 32 * 1024
MAX_TOKENIZER_BYTES = 4 * 1024 * 1024


def _read(path, maximum):
    with path.open("rb") as file:
        data = file.read(maximum + 1)
    if not data or len(data) > maximum:
        raise ValueError(f"Invalid VideoPrism file size: {path.name}")
    return data


def parse_json(data):
    def checked_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate VideoPrism metadata key: {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite VideoPrism JSON number: {value}")

    def checked_float(value):
        result = float(value)
        return result if math.isfinite(result) else reject_constant(value)

    return json.loads(
        data,
        object_pairs_hook=checked_object,
        parse_constant=reject_constant,
        parse_float=checked_float,
    )


def _charsmap_offset(unit):
    return (unit >> 10) << ((unit & 512) >> 6)


def _validate_charsmap(encoded):
    if not isinstance(encoded, str):
        raise ValueError("Invalid VideoPrism Precompiled charsmap encoding")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as error:
        raise ValueError("Invalid VideoPrism Precompiled charsmap encoding") from error
    if len(data) <= 4 or base64.b64encode(data).decode("ascii") != encoded:
        raise ValueError("Invalid VideoPrism Precompiled charsmap header")
    (trie_size,) = struct.unpack_from("<I", data)
    if trie_size < 1024 or trie_size % 1024 or trie_size >= len(data) - 4:
        raise ValueError("Invalid VideoPrism Precompiled charsmap trie size")

    units = struct.unpack_from(f"<{trie_size // 4}I", data, 4)
    replacements = data[4 + trie_size :]
    if not replacements.endswith(b"\0"):
        raise ValueError("Invalid VideoPrism Precompiled charsmap string pool")
    replacements.decode("utf-8")
    root = units[0]
    if root & 0x800001FF or not _charsmap_offset(root):
        raise ValueError("Invalid VideoPrism Precompiled charsmap root")
    for index, unit in enumerate(units):
        if unit & 0x80000000:
            replacement = unit & 0x7FFFFFFF
            if replacement >= len(replacements) or replacements[replacement] & 0xC0 == 0x80:
                raise ValueError("Invalid VideoPrism Precompiled charsmap replacement offset")
        else:
            child = index ^ _charsmap_offset(unit)
            if child | 255 >= len(units):
                raise ValueError("Invalid VideoPrism Precompiled charsmap trie offset")
            if unit & 256 and not units[child] & 0x80000000:
                raise ValueError("Invalid VideoPrism Precompiled charsmap leaf")


def _validate_vocabulary(vocab):
    seen = set()
    for entry in vocab:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("Invalid VideoPrism vocabulary entry")
        piece, score = entry
        if not isinstance(piece, str) or not piece or type(score) not in (int, float):
            raise ValueError("Invalid VideoPrism vocabulary piece or score")
        if not math.isfinite(score):
            raise ValueError("Non-finite VideoPrism vocabulary score")
        if piece in seen:
            raise ValueError("Duplicate VideoPrism vocabulary piece")
        seen.add(piece)


def validate_tokenizer(data):
    spec = parse_json(data)
    model = spec["model"]
    padding = spec["padding"]
    fixed = padding["strategy"]["Fixed"]
    pre = spec["pre_tokenizer"]
    vocab = model["vocab"]
    if (
        model["type"] != "Unigram"
        or type(model["unk_id"]) is not int
        or model["unk_id"] != 2
        or model.get("byte_fallback", False)
        or not isinstance(vocab, list)
        or len(vocab) != 32100
        or padding["direction"] != "Right"
        or type(padding["pad_id"]) is not int
        or padding["pad_id"] != 0
        or type(fixed) is not int
        or fixed != c.TOKENS
        or spec["truncation"] is not None
        or spec["post_processor"] is not None
        or spec["normalizer"]["type"] != "Precompiled"
        or pre["type"] != "Sequence"
        or pre["pretokenizers"]
        != [
            {"type": "WhitespaceSplit"},
            {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": True},
        ]
        or not isinstance(spec["added_tokens"], list)
        or len(spec["added_tokens"]) > 128
    ):
        raise ValueError("Invalid VideoPrism tokenizer metadata")
    _validate_vocabulary(vocab)
    _validate_charsmap(spec["normalizer"]["precompiled_charsmap"])
    seen = set()
    for token in spec["added_tokens"]:
        identifier = token["id"]
        value = token["content"]
        if (
            type(identifier) is not int
            or not 0 <= identifier < len(vocab)
            or not isinstance(value, str)
            or not value.startswith("<")
            or value in seen
            or vocab[identifier][0] != value
            or token["normalized"] is not False
            or token["single_word"] is not False
            or token["lstrip"] is not False
            or token["rstrip"] is not False
            or token["special"] is not True
        ):
            raise ValueError("Invalid VideoPrism added token")
        seen.add(value)

    from tokenizers import Tokenizer

    Tokenizer.from_str(data.decode("utf-8"))


def build(request, writer):
    if request.task not in (c.VIDEO_TASK, c.IMAGE_TASK):
        raise ValueError("VideoPrism requires a text-to-video or text-to-image relevance Task")
    if request.backend != "trt" or request.precision.lower() != "fp32":
        raise ValueError("VideoPrism requires the TensorRT backend and FP32")
    for name, value, expected, optional in (
        ("max_batch_size", request.max_batch_size, 1, False),
        ("tensor_parallel_size", request.tensor_parallel_size, 1, False),
        ("context_parallel_size", request.context_parallel_size, 1, False),
        ("video_num_frames", request.video_num_frames, c.FRAMES, True),
        ("image_height", request.image_height, c.IMAGE, True),
        ("image_width", request.image_width, c.IMAGE, True),
        ("max_sequence_length", request.max_sequence_length, c.TOKENS, True),
    ):
        if value is None and optional:
            continue
        if type(value) is not int or value != expected:
            raise ValueError(f"VideoPrism requires {name}={expected}")
    if request.dynamic_kv_cache:
        raise NotImplementedError("videoprism does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("videoprism does not support max_prefill_tokens")
    if (
        request.quantization not in (None, "none")
        or request.fp32_layers
        or request.mtp_seq_len is not None
        or request.graph_transform is not None
    ):
        raise ValueError(
            "VideoPrism does not support quantization, precision overrides or decoder options"
        )
    root = request.model_dir
    c.validate_configs(
        parse_json(_read(root / "config.json", MAX_CONFIG_BYTES)),
        parse_json(_read(root / "processor_config.json", MAX_CONFIG_BYTES)),
    )
    tokenizer = _read(root / "tokenizer.json", MAX_TOKENIZER_BYTES)
    validate_tokenizer(tokenizer)
    from safetensors import safe_open

    from .graph import build_plan, text_encoder, video_encoder

    writer.set_header(family="videoprism", task=request.task, backend=request.backend)
    with safe_open(root / "model.safetensors", framework="np") as weights:
        writer.add_bytes("video.plan", build_plan(weights, video_encoder, request.verbose))
        writer.add_bytes("text.plan", build_plan(weights, text_encoder, request.verbose))
    writer.add_bytes("tokenizer.json", tokenizer)
