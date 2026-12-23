# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the single-GPU Arcee text continuation bundle."""

from pathlib import Path

from .config import PREFILL_CHUNK, Config, parse_json, read_config, read_json, tensor_shapes
from .weights import load_weights


_SPLIT_PATTERN = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"


def _check_tokenizer_layout(tokenizer: dict, bos: int) -> None:
    if tokenizer.get("version") != "1.0":
        raise ValueError("Arcee requires tokenizer serialization version 1.0")
    postprocessor = tokenizer["post_processor"]
    byte_offsets, template = postprocessor["processors"]
    bos_record, sequence = template["single"]
    bos_token = bos_record["SpecialToken"]["id"]
    if (
        postprocessor["type"] != "Sequence"
        or byte_offsets["type"] != "ByteLevel"
        or template["type"] != "TemplateProcessing"
        or bos_record != {"SpecialToken": {"id": bos_token, "type_id": 0}}
        or sequence != {"Sequence": {"id": "A", "type_id": 0}}
        or template["special_tokens"]
        != {bos_token: {"id": bos_token, "ids": [bos], "tokens": [bos_token]}}
        or not any(
            item["id"] == bos and item["content"] == bos_token and item["special"] is True
            for item in tokenizer["added_tokens"]
        )
    ):
        raise ValueError("Unsupported Arcee tokenizer BOS template")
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
        or any(model[key] is not False for key in ("byte_fallback", "fuse_unk"))
        or model["ignore_merges"] is not True
        or tokenizer["normalizer"] is not None
        or tokenizer["pre_tokenizer"]["type"] != "Sequence"
        or split["type"] != "Split"
        or split["behavior"] != "Isolated"
        or split["invert"] is not False
        or split["pattern"]["Regex"] != _SPLIT_PATTERN
        or bytelevel["type"] != "ByteLevel"
        or bytelevel["add_prefix_space"] is not False
        or bytelevel["use_regex"] is not False
        or tokenizer["decoder"]["type"] != "ByteLevel"
    ):
        raise ValueError("Unsupported Arcee tokenizer layout")
    if any(
        item[flag] is not False
        for item in tokenizer["added_tokens"]
        for flag in ("single_word", "lstrip", "rstrip", "normalized")
    ):
        raise ValueError("Unsupported Arcee added-token normalization or matching flags")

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
        raise ValueError("Arcee BPE vocabulary must cover all bytes with contiguous IDs")

    merges = model["merges"]
    if not isinstance(merges, list):
        raise ValueError("Arcee BPE merges must be a list of token pairs")
    seen = set()
    for pair in merges:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(not isinstance(token, str) or token not in vocab for token in pair)
            or "".join(pair) not in vocab
            or tuple(pair) in seen
        ):
            raise ValueError("Invalid or repeated Arcee BPE merge")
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
            raise ValueError("Invalid Arcee added token or noncontiguous added token ID")
        if word not in vocab:
            next_id += 1
        added_words.add(word)


def _validate_generation_config(generation: dict, config: Config) -> None:
    metadata = {"_from_model_config": bool, "transformers_version": str, "use_cache": bool}
    token_ids = {"bos_token_id": config.bos, "eos_token_id": config.eos}
    for field, value in generation.items():
        if field in token_ids and type(value) is int and value == token_ids[field]:
            continue
        if field in metadata and type(value) is metadata[field]:
            continue
        raise ValueError(f"Arcee does not support generation_config.json field or value: {field}")


def build(request, writer) -> None:
    if request.task != "text_continuation" or request.backend != "trt":
        raise ValueError("Arcee requires the TensorRT backend and text_continuation task")
    if request.dynamic_kv_cache:
        raise NotImplementedError("arcee does not support dynamic_kv_cache")
    if hasattr(request, "max_prefill_tokens") and request.max_prefill_tokens is not None:
        raise NotImplementedError("arcee does not support max_prefill_tokens")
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
        raise ValueError("Arcee requires a single BF16 sequence with a fixed KV profile")

    from tokenizers import Tokenizer

    directory = Path(request.model_dir)
    config = read_config(read_json(directory / "config.json"), request.max_sequence_length)
    tokenizer_data = (directory / "tokenizer.json").read_bytes()
    _check_tokenizer_layout(parse_json(tokenizer_data, "tokenizer.json"), config.bos)
    tokenizer = Tokenizer.from_str(tokenizer_data.decode("utf-8"))
    if tokenizer.get_vocab_size() != config.vocab:
        raise ValueError("Arcee tokenizer vocabulary must cover every embedding row")
    generation_file = directory / "generation_config.json"
    if generation_file.exists():
        _validate_generation_config(read_json(generation_file), config)
    if tokenizer.id_to_token(config.eos) is None:
        raise ValueError("Arcee EOS is missing in the tokenizer vocabulary")

    from .graph import build_engine

    weights = load_weights(directory, tensor_shapes(config))
    quant_ctx = None
    if request.quantization == "fp8":
        from .quantization import make_quant_context

        # The projections are quantized from the BF16 checkpoint while the graph is built,
        # with the stored activation scales. FP8 weights are never stored.
        quant_ctx = make_quant_context(weights, config, "fp8")
    plan = build_engine(config, weights, request.verbose, quant_ctx=quant_ctx)
    writer.set_header(family="arcee", task=request.task, backend=request.backend)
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
            "bos": config.bos,
            "eos": config.eos,
        },
    )
    writer.add_bytes("tokenizer.json", tokenizer_data)
