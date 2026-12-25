# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU Seed-OSS text continuation bundle."""

from pathlib import Path

from .config import PREFILL_CHUNK, read_config, read_json, tensor_shapes
from .weights import load_weights


def _check_tokenizer_layout(tokenizer: dict) -> None:
    model = tokenizer["model"]
    split, bytelevel = tokenizer["pre_tokenizer"]["pretokenizers"]
    if (
        model["type"] != "BPE"
        or tokenizer["truncation"] is not None
        or tokenizer["padding"] is not None
        or any(
            model[key] is not None
            for key in (
                "dropout",
                "unk_token",
                "end_of_word_suffix",
                "continuing_subword_prefix",
            )
        )
        or any(model[key] is not False for key in ("byte_fallback", "fuse_unk", "ignore_merges"))
        or tokenizer["normalizer"]["type"] != "NFC"
        or tokenizer["pre_tokenizer"]["type"] != "Sequence"
        or split["type"] != "Split"
        or split["behavior"] != "Isolated"
        or split["invert"] is not False
        or not isinstance(split["pattern"]["Regex"], str)
        or bytelevel["type"] != "ByteLevel"
        or bytelevel["add_prefix_space"] is not False
        or bytelevel["use_regex"] is not False
        or tokenizer["post_processor"]["type"] != "ByteLevel"
        or tokenizer["decoder"]["type"] != "ByteLevel"
    ):
        raise ValueError("Unsupported Seed-OSS tokenizer layout")
    if any(
        item[flag] is not False
        for item in tokenizer["added_tokens"]
        for flag in ("single_word", "lstrip", "rstrip", "normalized")
    ):
        raise ValueError("Unsupported Seed-OSS added-token normalization or matching flags")

    vocab = model["vocab"]
    byte_points = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    byte_points.update(range(256, 512 - len(byte_points)))
    if (
        not isinstance(vocab, dict)
        or "" in vocab
        or any(type(value) is not int for value in vocab.values())
        or set(vocab.values()) != set(range(len(vocab)))
        or any(chr(point) not in vocab for point in byte_points)
    ):
        raise ValueError("Seed-OSS BPE vocabulary must cover all bytes with contiguous IDs")

    merges = model["merges"]
    if not isinstance(merges, list):
        raise ValueError("Seed-OSS BPE merges must be a list of token pairs")
    seen = set()
    for pair in merges:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(token, str) or token not in vocab for token in pair)
            or "".join(pair) not in vocab
            or tuple(pair) in seen
        ):
            raise ValueError("Invalid or repeated Seed-OSS BPE merge")
        seen.add(tuple(pair))

    added_words = set()
    next_id = len(vocab)
    for item in tokenizer["added_tokens"]:
        word, token_id = item["content"], item["id"]
        if (
            not isinstance(word, str)
            or not word
            or word in added_words
            or type(token_id) is not int
            or type(item["special"]) is not bool
            or token_id != vocab.get(word, next_id)
        ):
            raise ValueError("Invalid Seed-OSS added token or noncontiguous added token ID")
        if word not in vocab:
            next_id += 1
        added_words.add(word)


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Seed-OSS requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("seed_oss does not support dynamic_kv_cache")
    if (
        request.precision != "bf16"
        or request.max_batch_size != 1
        or request.tensor_parallel_size != 1
        or request.context_parallel_size != 1
        or request.quantization not in (None, "none", "fp8")
        or request.fp32_layers
        or request.graph_transform is not None
        or request.mtp_seq_len is not None
        or any(
            value is not None
            for value in (
                request.image_height,
                request.image_width,
                request.video_num_frames,
            )
        )
    ):
        raise ValueError("Seed-OSS requires a single BF16 sequence with a fixed KV profile")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("seed_oss does not support max_prefill_tokens")

    from tokenizers import Tokenizer

    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    _check_tokenizer_layout(read_json(directory / "tokenizer.json"))
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    if max(tokenizer.get_vocab().values(), default=-1) >= config.vocab:
        raise ValueError("Seed-OSS tokenizer IDs exceed the embedding vocabulary")
    if tokenizer.id_to_token(config.eos) is None:
        raise ValueError("Seed-OSS EOS is missing in the tokenizer vocabulary")

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        # The projections are quantized from the BF16 checkpoint while the graph is built,
        # with the stored activation scales. FP8 weights are never stored.
        quant_ctx = make_quant_context(weights, config, "fp8")
    plan = build_engine(config, weights, request.verbose, quant_ctx=quant_ctx)
    writer.set_header(family="seed_oss", task=request.task, backend=request.backend)
    writer.add_bytes("engine.plan", memoryview(plan))
    writer.add_json(
        "runtime.json",
        {
            "vocab_size": config.vocab,
            "layers": config.layers,
            "kv_heads": config.kv_heads,
            "head_dim": config.head_dim,
            "capacity": config.capacity,
            "chunk": min(PREFILL_CHUNK, config.capacity),
            "eos": config.eos,
        },
    )
    writer.add_bytes("tokenizer.json", (directory / "tokenizer.json").read_bytes())
