# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build VideoPrism LvT base TensorRT engines and package the tokenizer."""

import json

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

    return json.loads(data, object_pairs_hook=checked_object)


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
