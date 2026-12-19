# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the bounded, greedy Cohere2 text-continuation bundle."""

import json
from pathlib import Path

from .config import parse_config


def tokenizer_contract(raw: dict, bos: int) -> None:
    post = raw.get("post_processor", {})
    if (
        post.get("type") != "TemplateProcessing"
        or post.get("single")
        != [
            {"SpecialToken": {"id": "<BOS_TOKEN>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}},
        ]
        or post.get("special_tokens", {}).get("<BOS_TOKEN>", {}).get("ids") != [bos]
    ):
        raise ValueError("cohere2 requires the checkpoint's single BOS tokenizer template")


    # Mirror the serialization options supported by the native tokenizer.
    model = raw.get("model")
    if (
        not isinstance(model, dict)
        or model.get("type") != "BPE"
        or raw.get("normalizer") is not None
        or model.get("byte_fallback", False) is not False
        or any(
            model.get(option) is not None
            for option in ("dropout", "continuing_subword_prefix", "end_of_word_suffix")
        )
        or type(model.get("ignore_merges", False)) is not bool
    ):
        raise ValueError("unsupported Cohere2 tokenizer model")

    pre = raw.get("pre_tokenizer")
    parts = pre.get("pretokenizers") if isinstance(pre, dict) else None
    if (
        not isinstance(parts, list)
        or len(parts) < 2
        or pre.get("type") != "Sequence"
        or any(not isinstance(part, dict) for part in parts)
        or parts[-1].get("type") != "ByteLevel"
        or parts[-1].get("add_prefix_space", False) is not False
        or parts[-1].get("use_regex", True) is not False
    ):
        raise ValueError("unsupported Cohere2 pre-tokenizer")
    for split in parts[:-1]:
        pattern = split.get("pattern")
        if (
            split.get("type") != "Split"
            or split.get("behavior") != "Isolated"
            or split.get("invert", False) is not False
            or not isinstance(pattern, dict)
            or not isinstance(pattern.get("Regex"), str)
        ):
            raise ValueError("unsupported Cohere2 split pre-tokenizer")

    decoder = raw.get("decoder")
    if not isinstance(decoder, dict) or decoder.get("type") != "ByteLevel":
        raise ValueError("unsupported Cohere2 tokenizer decoder")

    added = raw.get("added_tokens")
    if not isinstance(added, list):
        raise ValueError("cohere2 tokenizer requires an added_tokens array")
    for item in added:
        if (
            not isinstance(item, dict)
            or type(item.get("id")) is not int
            or not 0 <= item["id"] < 2**31 - 1
            or not isinstance(item.get("content"), str)
            or not item["content"]
            or type(item.get("special", False)) is not bool
        ):
            raise ValueError("invalid Cohere2 added token")
        if any(
            item.get(flag, False) is not False
            for flag in ("single_word", "lstrip", "rstrip", "normalized")
        ):
            raise ValueError("unsupported Cohere2 added-token matching flags")


def build(request, writer) -> None:
    if (
        request.task != "text_continuation"
        or request.backend != "trt"
        or request.precision != "fp32"
    ):
        raise ValueError("cohere2 supports text_continuation with backend=trt and precision=fp32")
    if (
        request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
    ):
        raise NotImplementedError("cohere2 supports batch one on a single GPU")
    if request.dynamic_kv_cache:
        raise NotImplementedError("cohere2 does not support dynamic_kv_cache")
    if request.quantization not in (None, "none") or request.fp32_layers:
        raise NotImplementedError("cohere2 does not implement quantization or layer overrides")
    for name, value in (
        ("image_height", request.image_height),
        ("image_width", request.image_width),
        ("video_num_frames", request.video_num_frames),
        ("mtp_seq_len", request.mtp_seq_len),
    ):
        if value is not None:
            raise NotImplementedError(f"cohere2 does not implement {name}")
    directory = Path(request.model_dir)
    cfg = parse_config(json.loads((directory / "config.json").read_text()))
    length = request.max_sequence_length if request.max_sequence_length is not None else 128
    if type(length) is not int or not 1 <= length <= cfg.max_position_embeddings:
        raise ValueError(
            f"cohere2 max_sequence_length must be in [1, {cfg.max_position_embeddings}]"
        )
    tokenizer = (directory / "tokenizer.json").read_bytes()
    tokenizer_contract(json.loads(tokenizer), cfg.bos_token_id)
    from .graph import build_engine
    from .weights import load_weights

    weights = load_weights(directory, cfg)
    plan = build_engine(cfg, weights, length, bool(request.verbose))
    writer.set_header(family="cohere2", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", plan)
    writer.add_bytes("tokenizer.json", tokenizer)
    writer.add_json(
        "runtime.json",
        {
            "max_sequence_length": length,
            "vocab_size": cfg.vocab_size,
            "bos_token_id": cfg.bos_token_id,
            "eos_token_id": cfg.eos_token_id,
            "pad_token_id": cfg.pad_token_id,
            "precision": "fp32",
        },
    )
