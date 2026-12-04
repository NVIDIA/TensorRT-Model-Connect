# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the checkpoint topology and preprocessing before building."""

import base64
import json
import math
import struct
from dataclasses import dataclass


def load_json(path, *, data=None):
    def unique_object(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"duplicate key {name!r} in {path.name}")
            result[name] = value
        return result

    data = json.loads(path.read_bytes() if data is None else data, object_pairs_hook=unique_object)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return data


def integer(config, key, lo, hi):
    value = config[key]
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{key} must be an integer in [{lo}, {hi}]")
    return value


def f32(value, key):
    if type(value) not in (float, int):
        raise ValueError(f"{key} must be a finite float32")
    try:
        rounded = struct.unpack("f", struct.pack("f", value))[0]
    except (OverflowError, struct.error) as error:
        raise ValueError(f"{key} must be a finite float32") from error
    if not math.isfinite(rounded):
        raise ValueError(f"{key} must be a finite float32")
    return rounded


def image_normalization(config, size):
    square = {"height": size, "width": size}
    if (
        config["image_processor_type"] != "CLIPImageProcessor"
        or config["size"] != square
        or config["crop_size"] != square
        or type(config["resample"]) is not int
        or config["resample"] != 3
        or f32(config["rescale_factor"], "rescale_factor") != f32(1 / 255, "rescale_factor")
        or any(
            config[key] is not True
            for key in (
                "do_resize",
                "do_center_crop",
                "do_rescale",
                "do_normalize",
                "do_convert_rgb",
            )
        )
    ):
        raise ValueError("MetaCLIP 2 requires square bicubic RGB preprocessing")
    triples = []
    for key in ("image_mean", "image_std"):
        channels = config[key]
        if not isinstance(channels, list) or len(channels) != 3:
            raise ValueError(f"{key} must contain three channels")
        triples.append(tuple(f32(value, key) for value in channels))
    mean, std = triples
    for offset, divisor in zip(mean, std, strict=True):
        if divisor <= 0:
            raise ValueError("image_std must be positive")
        for pixel in (0.0, 1.0):
            numerator = f32(pixel - offset, "image_std and image_mean")
            f32(numerator / divisor, "image_std and image_mean")
    return mean, std


@dataclass(frozen=True)
class Tower:
    width: int
    layers: int
    heads: int
    intermediate: int
    epsilon: float


def tower(config, kind, expected_projection):
    if config["model_type"] != f"metaclip_2_{kind}_model" or config["hidden_act"] != "gelu":
        raise ValueError(f"unsupported MetaCLIP 2 {kind} tower")
    if integer(config, "projection_dim", 1, 4096) != expected_projection:
        raise ValueError(f"{kind} projection_dim does not match the model")
    width = integer(config, "hidden_size", 1, 4096)
    heads = integer(config, "num_attention_heads", 1, width)
    epsilon = f32(config.get("layer_norm_eps", 1e-5), "layer_norm_eps")
    if width % heads or epsilon <= 0:
        raise ValueError(f"invalid MetaCLIP 2 {kind} head layout or epsilon")
    return Tower(
        width,
        integer(config, "num_hidden_layers", 1, 64),
        heads,
        integer(config, "intermediate_size", 1, 32768),
        epsilon,
    )


def _validate_precompiled_charsmap(encoded):
    """Match the native loader's serialized trie and replacement pool checks."""
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as error:
        raise ValueError("Invalid Precompiled charsmap base64") from error
    if base64.b64encode(data).decode("ascii") != encoded or len(data) <= 4:
        raise ValueError("Invalid Precompiled charsmap header")
    trie_bytes = struct.unpack_from("<I", data)[0]
    if trie_bytes < 1024 or trie_bytes % 1024 or trie_bytes >= len(data) - 4:
        raise ValueError("Invalid Precompiled charsmap trie size")
    pool = data[4 + trie_bytes :]
    if not pool.endswith(b"\0"):
        raise ValueError("Invalid Precompiled charsmap string pool")
    pool.decode("utf-8")
    units = struct.unpack_from(f"<{trie_bytes // 4}I", data, 4)

    def offset(unit):
        return ((unit >> 10) << ((unit & 512) >> 6)) & 0xFFFFFFFF

    if units[0] & 0x800001FF or offset(units[0]) == 0:
        raise ValueError("Invalid Precompiled charsmap root")
    for index, unit in enumerate(units):
        if unit & 0x80000000:
            replacement = unit & 0x7FFFFFFF
            if replacement >= len(pool) or pool[replacement] & 0xC0 == 0x80:
                raise ValueError("Invalid Precompiled charsmap replacement offset")
        else:
            child = index ^ offset(unit)
            if (child | 255) >= len(units):
                raise ValueError("Invalid Precompiled charsmap trie offset")
            if unit & 256 and not units[child] & 0x80000000:
                raise ValueError("Invalid Precompiled charsmap leaf")


def tokenizer_data(path, vocabulary):
    """Check the serialized tokenizer against the native single-query contract."""
    from tokenizers import Tokenizer

    limit = 64 * 1024 * 1024
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("MetaCLIP 2 tokenizer.json exceeds 64 MiB")
    config = load_json(path, data=data)
    for setting in ("truncation", "padding"):
        spec = config.get(setting)
        if spec is not None and (
            not isinstance(spec, dict) or spec.get("direction", "Right") != "Right"
        ):
            raise ValueError(f"MetaCLIP 2 requires right-sided tokenizer {setting}")
    metaspace = config.get("pre_tokenizer")
    if (
        not isinstance(metaspace, dict)
        or metaspace.get("type") != "Metaspace"
        or metaspace.get("replacement") != "▁"
        or metaspace.get("prepend_scheme") != "always"
        or metaspace.get("split") is not True
        or metaspace.get("add_prefix_space", True) is not True
    ):
        raise ValueError("MetaCLIP 2 requires an always-prefixed Metaspace tokenizer")
    normalizer = config.get("normalizer")
    if not isinstance(normalizer, dict) or normalizer.get("type") != "Sequence":
        raise ValueError("MetaCLIP 2 requires the checkpoint's normalizer sequence")
    steps = normalizer.get("normalizers")
    if (
        not isinstance(steps, list)
        or len(steps) != 2
        or not isinstance(steps[0], dict)
        or steps[0].get("type") != "Precompiled"
        or not isinstance(steps[0].get("precompiled_charsmap"), str)
        or steps[1] != {"type": "Replace", "pattern": {"Regex": " {2,}"}, "content": " "}
    ):
        raise ValueError("MetaCLIP 2 requires precompiled normalization and space collapsing")
    _validate_precompiled_charsmap(steps[0]["precompiled_charsmap"])
    frame = [
        {"SpecialToken": {"id": "<s>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
        {"SpecialToken": {"id": "</s>", "type_id": 0}},
    ]
    specials = {
        "<s>": {"id": "<s>", "ids": [0], "tokens": ["<s>"]},
        "</s>": {"id": "</s>", "ids": [2], "tokens": ["</s>"]},
    }
    processor = config.get("post_processor")
    if (
        not isinstance(processor, dict)
        or processor.get("type") != "TemplateProcessing"
        or processor.get("single") != frame
        or processor.get("special_tokens") != specials
    ):
        raise ValueError("MetaCLIP 2 requires the BOS / sequence / EOS token template")
    model = config.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "Unigram"
        or model.get("byte_fallback", False) is not False
        or integer(model, "unk_id", 3, 3) != 3
    ):
        raise ValueError("MetaCLIP 2 requires the checkpoint's Unigram model")
    entries = model.get("vocab")
    if not isinstance(entries, list) or len(entries) != vocabulary:
        raise ValueError("MetaCLIP 2 tokenizer vocabulary must match the embedding table")
    words = set()
    for entry in entries:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not isinstance(entry[0], str)
            or not entry[0]
            or entry[0] in words
            or type(entry[1]) not in (int, float)
            or not math.isfinite(entry[1])
        ):
            raise ValueError("invalid or duplicate MetaCLIP 2 vocabulary entry")
        words.add(entry[0])
    seen = set()
    for token in config.get("added_tokens", []):
        index = integer(token, "id", 0, vocabulary - 1)
        if (
            index in seen
            or entries[index][0] != token.get("content")
            or token.get("single_word", False) is not False
        ):
            raise ValueError("MetaCLIP 2 added token conflicts with the vocabulary")
        seen.add(index)
    try:
        tokenizer = Tokenizer.from_buffer(data)
    except Exception as error:
        raise ValueError("invalid MetaCLIP 2 tokenizer.json") from error
    for token in config.get("added_tokens", []):
        if token.get("normalized", not token.get("special", False)):
            if not tokenizer.normalizer.normalize_str(token["content"]):
                raise ValueError("MetaCLIP 2 added token normalizes to an empty string")
    special_ids = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": vocabulary - 1}
    if any(tokenizer.token_to_id(token) != index for token, index in special_ids.items()):
        raise ValueError("MetaCLIP 2 tokenizer has unexpected special IDs")
    return data
